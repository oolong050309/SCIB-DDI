"""Train SCIB on a fixed DrugBank split."""

import os
import sys
from pathlib import Path
import json
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
)
from config import Config
from dataset import get_dataloader, resolve_project_path
from model import SCIB
from losses import SCIBLoss

TASK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_DIR.parent / 'scripts'))
from paper_variants import MULTICLASS_CONTROLS, configure


MULTICLASS_JSON_METRIC_KEYS = ('acc', 'ap_macro', 'macro_f1')


def _safe_json_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value):
        return None
    return value


def write_metrics_json(path, cfg, metrics):
    data_root = os.path.normpath(cfg.data_root)
    payload = {
        'model': 'SCIB',
        'variant': cfg.variant,
        'dataset_tag': os.path.basename(data_root),
        'seed': int(cfg.seed),
        'task': 'multiclass',
        'num_classes': int(cfg.num_types),
    }
    for key in MULTICLASS_JSON_METRIC_KEYS:
        payload[key] = _safe_json_float(metrics.get(key))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write('\n')


def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def get_temperature(epoch, cfg):
    if epoch >= cfg.temp_anneal_epochs:
        return cfg.temp_end
    ratio = epoch / cfg.temp_anneal_epochs
    return cfg.temp_start + (cfg.temp_end - cfg.temp_start) * ratio


def compute_metrics(y_true, y_pred, y_prob):
    """Average precision is macro-averaged over classes present in the split."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    m = {}
    m['acc'] = accuracy_score(y_true, y_pred)
    m['macro_f1'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
    try:
        present_classes = np.unique(y_true)
        ap_per = []
        for c in present_classes:
            y_bin = (y_true == c).astype(np.int64, copy=False)
            if int(y_bin.sum()) > 0:
                ap_per.append(average_precision_score(y_bin, y_prob[:, int(c)]))
        m['ap_macro'] = float(np.mean(ap_per)) if ap_per else float('nan')
    except ValueError:
        m['ap_macro'] = float('nan')
    return m


def format_metrics_line(prefix, metrics):
    return prefix + ' '.join(f'{key}={metrics[key]:.4f}' for key in MULTICLASS_JSON_METRIC_KEYS)


def train_one_epoch(model, loader, criterion, optimizer, cfg, epoch):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
    all_probs = []
    loss_accum = {'ce': 0, 'kl': 0}
    n_batches = 0

    temperature = get_temperature(epoch, cfg)
    model.temperature = temperature

    for batch_idx, (g1, g2, labels) in enumerate(loader):
        g1 = g1.to(cfg.device)
        g2 = g2.to(cfg.device)
        labels = labels.to(cfg.device)

        optimizer.zero_grad()

        out = model(g1, g2, labels=labels)
        loss, loss_dict = criterion(
            out, labels,
            current_epoch=epoch,
            prior_flow=model.prior_flow,
        )

        loss.backward()
        if cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip,
            )
        optimizer.step()

        total_loss += loss_dict['total']
        for k in loss_accum:
            loss_accum[k] += loss_dict.get(k, 0)
        n_batches += 1

        score_tensor = loss_dict.pop('_scores_override', None)
        if score_tensor is not None:
            probs = F.softmax(score_tensor, dim=-1).cpu().numpy()
            preds = probs.argmax(axis=-1)
        else:
            probs = F.softmax(out['scores'], dim=-1).detach().cpu().numpy()
            preds = probs.argmax(axis=-1)
        all_probs.append(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

        if (batch_idx + 1) % cfg.log_interval == 0:
            avg = total_loss / n_batches
            print(f"  [Batch {batch_idx+1}/{len(loader)}] "
                  f"loss={avg:.4f} temp={temperature:.3f}")

    y_true_arr = np.asarray(all_labels, dtype=np.int64)
    y_pred_arr = np.asarray(all_preds, dtype=np.int64)
    y_prob = np.vstack(all_probs)
    train_metrics = compute_metrics(
        y_true_arr, y_pred_arr, y_prob
    )

    avg_loss = total_loss / max(n_batches, 1)

    log = {k: v / max(n_batches, 1) for k, v in loss_accum.items()}
    log['avg_loss'] = avg_loss
    log['temperature'] = temperature
    log.update(train_metrics)
    return log


@torch.no_grad()
def evaluate(model, loader, criterion, cfg, epoch=0):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    all_probs = []
    n_batches = 0

    for g1, g2, labels in loader:
        g1 = g1.to(cfg.device)
        g2 = g2.to(cfg.device)
        labels = labels.to(cfg.device)

        out = model(g1, g2, labels=labels)
        loss, loss_dict = criterion(
            out, labels, current_epoch=epoch,
            prior_flow=model.prior_flow,
        )

        total_loss += loss_dict['total']
        n_batches += 1

        score_tensor = loss_dict.pop('_scores_override', None)
        if score_tensor is not None:
            probs = F.softmax(score_tensor, dim=-1).cpu().numpy()
        else:
            probs = F.softmax(out['scores'], dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)
        all_probs.append(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    y_true = np.asarray(all_labels, dtype=np.int64)
    y_pred = np.asarray(all_preds, dtype=np.int64)
    y_prob = np.vstack(all_probs)
    metrics = compute_metrics(y_true, y_pred, y_prob)
    metrics['loss'] = total_loss / max(n_batches, 1)
    return metrics


def train(cfg):
    valid_dir = cfg.data_root
    if not os.path.isfile(os.path.join(valid_dir, 'valid.csv')):
        raise FileNotFoundError(f"Validation split required for checkpoint selection: {valid_dir}/valid.csv")
    print(f"\n{'='*60}")
    print(f"  {cfg.variant} on {cfg.data_root}")

    num_motifs = cfg.motif_gw_num_motifs
    train_loader, train_dataset = get_dataloader(
        cfg.data_root, split='train',
        batch_size=cfg.batch_size, num_workers=cfg.num_workers,
        num_motifs=num_motifs,
    )
    shared_graph_cache = train_dataset.graph_cache
    print(f"  [Data] graph_cache: {len(shared_graph_cache)} drugs (shared across splits)")

    test_loader, _ = get_dataloader(
        cfg.data_root, split='test',
        batch_size=cfg.batch_size, num_workers=cfg.num_workers,
        graph_cache=shared_graph_cache,
        num_motifs=num_motifs,
    )

    valid_loader, _ = get_dataloader(
        cfg.data_root, split='valid',
        batch_size=cfg.batch_size, num_workers=cfg.num_workers,
        graph_cache=shared_graph_cache,
        num_motifs=num_motifs,
    )

    # ── 计算类别权重 α / 类别先验 p̂(c) ──
    class_counts = train_dataset.get_class_counts()
    # 与 cfg.num_types 对齐：若某 split 中从未出现最大编号之前的“空洞”类别，
    # dataset 的 num_types 会小于 config（例如 DrugBank 86 类但 train 缺某一类 → 85 维计数）。
    # 缺失类补 0，后续 clamp(min=1) 后与全 C 维模型/损失一致。
    if len(class_counts) < cfg.num_types:
        class_counts = list(class_counts) + [0] * (cfg.num_types - len(class_counts))
    elif len(class_counts) > cfg.num_types:
        class_counts = class_counts[: cfg.num_types]
    counts_raw = torch.tensor(class_counts, dtype=torch.float)
    n_missing = int((counts_raw == 0).sum().item())
    if n_missing > 0:
        print(f"  [Warning] {n_missing}/{cfg.num_types} classes have 0 training samples")

    total_samples = counts_raw.sum().clamp(min=1.0)
    class_priors = (counts_raw / total_samples).to(cfg.device)

    counts_safe = counts_raw.clamp(min=1)
    focal_alpha = None
    if cfg.prediction_mode == 'focal' and cfg.focal_alpha_mode == 'cb':
        beta = cfg.cb_beta
        effective = (1.0 - beta ** counts_safe) / (1.0 - beta)
        alpha = 1.0 / effective
        present_mask = (counts_raw > 0).float()
        alpha = alpha * present_mask
        alpha_sum = alpha.sum().clamp(min=1e-8)
        alpha = alpha * alpha.numel() / alpha_sum
        focal_alpha = alpha.to(cfg.device)

    model = SCIB(
        num_types=cfg.num_types,
        hidden_dim=cfg.hidden_dim,
        temperature=cfg.temperature,
        type_embed_dim=cfg.type_embed_dim,
        dropout=cfg.dropout,
        edge_dim=cfg.edge_dim,
        num_gin_layers=cfg.num_gin_layers,
        set2set_steps=cfg.set2set_steps,
        set2set_layers=cfg.set2set_layers,
        num_flows=cfg.num_flows,
        motif_gw_num_motifs=cfg.motif_gw_num_motifs,
        motif_gw_sinkhorn_iters=cfg.motif_gw_sinkhorn_iters,
        motif_gw_epsilon=cfg.motif_gw_epsilon,
        motif_gw_alpha=cfg.motif_gw_alpha,
        use_type_mask=cfg.use_type_mask,
        prior_mode=cfg.type_prior_mode,
        prediction_mode=cfg.prediction_mode,
        mlp_class_specific=cfg.mlp_class_specific,
    ).to(cfg.device)
    print(f"  [Model] type_mask={cfg.use_type_mask}, prediction={cfg.prediction_mode}")
    print(
        f"  [MotifGW] K={cfg.motif_gw_num_motifs}, "
        f"sinkhorn_iters={cfg.motif_gw_sinkhorn_iters}, "
        f"epsilon={cfg.motif_gw_epsilon}, "
        f"alpha={cfg.motif_gw_alpha}"
    )

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {param_count:,}")

    criterion = SCIBLoss(
        beta=cfg.beta,
        focal_gamma=cfg.focal_gamma,
        label_smoothing=cfg.label_smoothing,
        kl_warmup_epochs=cfg.kl_warmup_epochs,
        focal_alpha=focal_alpha,
        num_classes=cfg.num_types,
        embed_dim=cfg.hidden_dim,
        prediction_mode=cfg.prediction_mode,
        class_priors=class_priors,
        longtail_pred=cfg.longtail_pred,
        logit_adjust_tau=cfg.logit_adjust_tau,
    ).to(cfg.device)
    opt_params = list(model.parameters()) + list(criterion.parameters())
    optimizer = optim.Adam(
        opt_params, lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    if cfg.lr_scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs, eta_min=cfg.min_lr
        )
    elif cfg.lr_scheduler == 'step' and cfg.variant != 'scib':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg.lr_step_size, gamma=cfg.lr_gamma_decay
        )
    else:
        raise ValueError('Use cosine annealing for SCIB. Step decay applies only to controls.')

    best_f1 = -float('inf')
    best_epoch = -1
    best_test_metrics = None

    # ──── 早停（独立追踪器，与 best-checkpoint 选择解耦，确保不影响 best 保存）────
    es_patience = int(cfg.early_stop_patience)
    es_min_epoch = int(cfg.early_stop_min_epoch)
    es_min_delta = float(cfg.early_stop_min_delta)
    es_enabled = es_patience > 0
    es_best = -float('inf')
    es_last_improve_epoch = -1  # 上次（ES 视角）提升的 epoch（0-based）
    es_monitor = 'macro_f1'
    if es_enabled:
        print(
            f"  [EarlyStop] enabled: patience={es_patience}, "
            f"min_epoch={es_min_epoch}, min_delta={es_min_delta}, "
            f"monitor=valid {es_monitor}; "
            f"best-ckpt 也以同指标选择"
        )

    for epoch in range(cfg.epochs):
        t0 = time.time()

        train_log = train_one_epoch(
            model, train_loader, criterion, optimizer, cfg, epoch,
        )

        scheduler.step()

        do_eval = ((epoch + 1) % cfg.eval_every == 0) or (epoch == cfg.epochs - 1)

        # ── 评估 ──
        test_metrics = None
        valid_metrics = None
        if do_eval:
            test_metrics = evaluate(model, test_loader, criterion, cfg, epoch)

            valid_metrics = evaluate(model, valid_loader, criterion, cfg, epoch)

        elapsed = time.time() - t0

        print(
            f"[Epoch {epoch+1:3d}/{cfg.epochs}] "
            f"loss={train_log['avg_loss']:.4f} "
            f"CE={train_log['ce']:.4f} "
            f"KL={train_log['kl']:.4f} | "
            f"({elapsed:.1f}s)"
        )
        print("  " + format_metrics_line("train: ", train_log))
        if do_eval:
            print("  " + format_metrics_line("valid: ", valid_metrics))
            print("  " + format_metrics_line("test:  ", test_metrics))

            select_metrics = valid_metrics
            cur_select = float(select_metrics.get(es_monitor, select_metrics.get('macro_f1', 0.0)))
            if not np.isfinite(cur_select):
                cur_select = -1.0
            if cur_select > best_f1:
                best_f1 = cur_select
                best_epoch = epoch + 1
                best_test_metrics = {k: v for k, v in test_metrics.items() if k != 'loss'}
                os.makedirs(cfg.save_dir, exist_ok=True)
                save_path = os.path.join(cfg.save_dir, 'best_fold0.pt')
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'criterion_state_dict': criterion.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_f1': best_f1,
                    'best_test_metrics': best_test_metrics,
                    'config': cfg,
                }, save_path)
                sel_src = "valid"
                print(
                    f"  >> New best ({sel_src}, monitor={es_monitor})! {es_monitor}={best_f1:.4f} @ epoch {best_epoch} | "
                    f"test: acc={best_test_metrics['acc']:.4f} "
                    f"AP={best_test_metrics['ap_macro']:.4f} "
                    f"macro_F1={best_test_metrics.get('macro_f1', float('nan')):.4f}"
                )

            # ──── 早停判断（独立于 best 保存逻辑）────
            if es_enabled:
                cur_es = float(select_metrics.get(es_monitor, select_metrics.get('macro_f1', 0.0)))
                if cur_es > es_best + es_min_delta:
                    es_best = cur_es
                    es_last_improve_epoch = epoch
                if (epoch + 1) >= es_min_epoch and es_last_improve_epoch >= 0:
                    no_improve = epoch - es_last_improve_epoch
                    if no_improve >= es_patience:
                        print(
                            f"  >> Early stop @ epoch {epoch+1}: "
                            f"{no_improve} epochs without ES-improvement "
                            f"(min_delta={es_min_delta}); best {es_monitor}={best_f1:.4f} @ epoch {best_epoch}"
                        )
                        break

    sel_src = "valid"
    print(f"\n  Training complete. Best {sel_src} {es_monitor}={best_f1:.4f} @ epoch {best_epoch}")
    if best_test_metrics is not None:
        print(f"  [基于 {sel_src} 选择的 best checkpoint 对应 epoch 的 test 指标]")
        print("  " + format_metrics_line("", best_test_metrics))

    ckpt = torch.load(
        os.path.join(cfg.save_dir, 'best_fold0.pt'),
        weights_only=False
    )
    model.load_state_dict(ckpt['model_state_dict'])
    if 'criterion_state_dict' in ckpt:
        criterion.load_state_dict(ckpt['criterion_state_dict'])
    final = evaluate(model, test_loader, criterion, cfg, epoch=ckpt['epoch'])
    print("  [加载 best 权重后在测试集上最终评估]")
    print("  " + format_metrics_line("", final))
    return final


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a single SCIB multiclass configuration.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument('--data_root')
    parser.add_argument('--save_dir')
    parser.add_argument('--metrics_json', default=None)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--seed', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--variant', choices=['scib', *MULTICLASS_CONTROLS], default='scib')
    return parser.parse_args()


def main():
    sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    cfg = configure(Config, MULTICLASS_CONTROLS, args, TASK_DIR)

    if cfg.device == "cuda" and not torch.cuda.is_available():
        print("[Warning] CUDA not available, using CPU")
        cfg.device = 'cpu'

    cfg.data_root = resolve_project_path(cfg.data_root)
    cfg.save_dir = resolve_project_path(cfg.save_dir)

    print(f"[Config] num_types={cfg.num_types}, "
          f"data_root={cfg.data_root}, use_type_mask={cfg.use_type_mask}, "
          f"eval_every={cfg.eval_every}, "
          f"type_prior_mode={cfg.type_prior_mode}, "
          f"longtail_pred={cfg.longtail_pred}")

    set_seed(cfg.seed)

    result = train(cfg)
    if args.metrics_json:
        write_metrics_json(args.metrics_json, cfg, result)


if __name__ == '__main__':
    main()
