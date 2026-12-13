"""
训练脚本 — SCIB-binary（二分类 DDI）
数据目录默认见 config.data_root（datasets/ 下 transductive 或 inductive_s1/s2）。
"""

import os
import sys
from pathlib import Path
import math
import time
import random
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from config import Config
from dataset import get_dataloader, resolve_project_path
from components import build_model, build_criterion

TASK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_DIR.parent / 'scripts'))
from paper_variants import BINARY_CONTROLS, configure


def _safe_json_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def _metrics_for_json(metrics):
    aliases = {
        'accuracy': 'acc',
        'auroc': 'auc',
        'auprc': 'ap',
        'f1': 'f1',
    }
    return {
        out_key: _safe_json_float(metrics.get(in_key))
        for out_key, in_key in aliases.items()
    }


def write_metrics_json(path, cfg, metric_source):
    data_root = os.path.normpath(cfg.data_root)
    payload = {
        'model': 'SCIB',
        'variant': cfg.variant,
        'dataset_tag': os.path.basename(data_root),
        'seed': int(cfg.seed),
    }
    payload.update(_metrics_for_json(metric_source))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write('\n')


def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_temperature(epoch, cfg):
    if epoch >= cfg.temp_anneal_epochs:
        return cfg.temp_end
    ratio = epoch / cfg.temp_anneal_epochs
    return cfg.temp_start + (cfg.temp_end - cfg.temp_start) * ratio


def compute_metrics(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= 0.5).astype(np.int64)

    m = {}
    m['acc'] = accuracy_score(y_true, y_pred)
    m['f1'] = f1_score(y_true, y_pred, zero_division=0)

    try:
        m['auc'] = roc_auc_score(y_true, y_prob)
    except ValueError:
        m['auc'] = float('nan')

    try:
        m['ap'] = average_precision_score(y_true, y_prob)
    except ValueError:
        m['ap'] = float('nan')

    return m


def format_metrics_line(prefix, metrics):
    return (
        f"{prefix}"
        f"acc={metrics['acc']:.4f} "
        f"AUC={metrics['auc']:.4f} "
        f"AP={metrics['ap']:.4f} "
        f"F1={metrics['f1']:.4f} "
    )


def train_one_epoch(model, loader, criterion, optimizer, cfg, epoch):
    model.train()
    total_loss = 0
    all_labels, all_probs = [], []
    loss_accum = {'bce': 0, 'kl': 0}
    n_batches = 0

    temperature = get_temperature(epoch, cfg)
    model.temperature = temperature

    for batch_idx, (g1, g2, labels) in enumerate(loader):
        g1 = g1.to(cfg.device)
        g2 = g2.to(cfg.device)
        labels = labels.to(cfg.device)

        optimizer.zero_grad()

        out = model(g1, g2)
        loss, loss_dict = criterion(
            out, labels,
            current_epoch=epoch,
            prior_flow=getattr(model, 'prior_flow', None),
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

        logit_t = loss_dict.pop('_logit_override', None)
        if logit_t is not None:
            prob = torch.sigmoid(logit_t).cpu().numpy()
        else:
            prob = torch.sigmoid(out['logit']).detach().cpu().numpy()
        all_probs.extend(prob)
        all_labels.extend(labels.cpu().numpy())

        if (batch_idx + 1) % cfg.log_interval == 0:
            avg = total_loss / n_batches
            print(f"  [Batch {batch_idx+1}/{len(loader)}] "
                  f"loss={avg:.4f} temp={temperature:.3f}")

    train_metrics = compute_metrics(all_labels, all_probs)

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
    all_labels, all_probs = [], []
    n_batches = 0

    for g1, g2, labels in loader:
        g1 = g1.to(cfg.device)
        g2 = g2.to(cfg.device)
        labels = labels.to(cfg.device)

        out = model(g1, g2)
        loss, loss_dict = criterion(
            out, labels, current_epoch=epoch,
            prior_flow=getattr(model, 'prior_flow', None),
        )

        total_loss += loss_dict['total']
        n_batches += 1

        logit_t = loss_dict.pop('_logit_override', None)
        if logit_t is not None:
            prob = torch.sigmoid(logit_t).cpu().numpy()
        else:
            prob = torch.sigmoid(out['logit']).cpu().numpy()
        all_probs.extend(prob)
        all_labels.extend(labels.cpu().numpy())

    metrics = compute_metrics(all_labels, all_probs)
    metrics['loss'] = total_loss / max(n_batches, 1)
    return metrics


def train(cfg):
    valid_path = os.path.join(cfg.data_root, 'valid.csv')
    if not os.path.isfile(valid_path):
        raise FileNotFoundError(f"Validation split required for checkpoint selection: {valid_path}")

    print(f"\n{'='*60}", flush=True)
    print(f"  {cfg.variant} on {cfg.data_root}")
    print(
        "  [Data] 正在加载 train/test（首次会为全部药物建图缓存，可能静默较久）…",
        flush=True,
    )

    num_motifs = cfg.motif_gw_num_motifs if cfg.cross_drug_mode == 'motif_gw' else 0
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
    print(f"  [Monitor] 使用验证集: {valid_path}（早停、学习率调度和模型选择）")

    model = build_model(cfg)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {param_count:,}")
    print(
        f"  [Model] cross_drug={cfg.cross_drug_mode}, "
        f"GINE L={cfg.num_gin_layers}, attention JK, virtual node"
    )
    if cfg.cross_drug_mode == 'motif_gw':
        print(
            f"  [MotifGW] K={cfg.motif_gw_num_motifs}, "
            f"sinkhorn_iters={cfg.motif_gw_sinkhorn_iters}, "
            f"epsilon={cfg.motif_gw_epsilon}, "
            f"alpha={cfg.motif_gw_alpha}, "
            f"cost_mode={cfg.motif_gw_cost_mode}"
        )

    criterion = build_criterion(cfg)
    if criterion.pred_loss_fn is not None:
        n0, n1 = train_dataset.get_binary_class_counts()
        criterion.pred_loss_fn.set_log_pi_from_counts(n0, n1)
        tot = max(n0 + n1, 1)
        print(
            f"  [Longtail] logit_adjust τ={cfg.logit_adjust_tau:g}, "
            f"类频 n0={n0}, n1={n1} (π0≈{n0 / tot:.4f}, π1≈{n1 / tot:.4f})",
            flush=True,
        )

    print(f"  [Prediction] mode={cfg.prediction_mode}")
    print(f"  [Ablation] kl={cfg.kl_mode} prior={cfg.prior_mode} "
          f"flow={cfg.flow_type}({cfg.num_flows}) mask={cfg.mask_mode}", flush=True)
    opt_params = list(model.parameters()) + list(criterion.parameters())
    optimizer = optim.Adam(
        opt_params, lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=cfg.lr_patience, min_lr=cfg.min_lr
    )

    best_val_roc = float('-inf')
    best_val_acc = float('-inf')
    best_monitor_auc = float('-inf')
    best_epoch = -1
    best_test_metrics = None

    eval_freq = max(int(cfg.eval_freq), 1)
    es_patience = int(cfg.es)
    no_improve_count = 0

    for epoch in range(cfg.epochs):
        t0 = time.time()

        train_log = train_one_epoch(
            model, train_loader, criterion, optimizer, cfg, epoch,
        )

        do_eval = ((epoch + 1) % eval_freq == 0) or (epoch == cfg.epochs - 1)

        elapsed = time.time() - t0
        print(
            f"[Epoch {epoch+1:3d}/{cfg.epochs}] "
            f"loss={train_log['avg_loss']:.4f} "
            f"BCE={train_log['bce']:.4f} "
            f"KL={train_log['kl']:.4f} | "
            f"({elapsed:.1f}s)"
        )
        print("  " + format_metrics_line("train: ", train_log))

        if not do_eval:
            continue

        test_metrics = evaluate(model, test_loader, criterion, cfg, epoch)

        valid_metrics = evaluate(model, valid_loader, criterion, cfg, epoch)

        mon_auc = valid_metrics['auc']
        mon_acc = valid_metrics['acc']
        if not math.isfinite(mon_auc):
            mon_auc = -1.0

        scheduler.step(mon_auc)

        print("  " + format_metrics_line("valid: ", valid_metrics))
        print("  " + format_metrics_line("test:  ", test_metrics))

        improved = False
        if mon_auc > best_val_roc:
            best_val_roc = mon_auc
            improved = True
        if mon_acc > best_val_acc:
            best_val_acc = mon_acc
            improved = True

        if improved:
            no_improve_count = 0
            best_epoch = epoch + 1
            best_test_metrics = {
                k: float(v) for k, v in test_metrics.items() if k != 'loss'
            }
            best_monitor_auc = float(mon_auc)

            os.makedirs(cfg.save_dir, exist_ok=True)
            save_path = os.path.join(cfg.save_dir, 'best_fold0.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'criterion_state_dict': criterion.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_monitor_auc': best_monitor_auc,
                'best_test_metrics': best_test_metrics,
                'config': cfg,
            }, save_path)
            print(
                f"  >> Selected checkpoint with validation AUC={best_monitor_auc:.4f} @ epoch {best_epoch} | "
                f"(test) AP={best_test_metrics['ap']:.4f} "
                f"F1={best_test_metrics['f1']:.4f} "
                f"acc={best_test_metrics['acc']:.4f}"
            )
        else:
            no_improve_count += 1

        if no_improve_count >= es_patience:
            print(
                f"\n  Early stopping: "
                f"no improvement for {es_patience} eval rounds "
                f"(es={cfg.es}, eval_freq={eval_freq})."
            )
            break

    print(f"\n  Training complete. Selected valid AUC={best_monitor_auc:.4f} @ epoch {best_epoch}")
    if best_test_metrics is not None:
        print("  " + format_metrics_line("[Best] ", best_test_metrics))

    ckpt = torch.load(
        os.path.join(cfg.save_dir, 'best_fold0.pt'),
        weights_only=False
    )
    model.load_state_dict(ckpt['model_state_dict'])
    if 'criterion_state_dict' in ckpt:
        criterion.load_state_dict(ckpt['criterion_state_dict'])
    final = evaluate(model, test_loader, criterion, cfg, epoch=ckpt.get('epoch', 0))

    print("  [加载 best 权重后最终评估]")
    print("  " + format_metrics_line("", final))
    return final


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a single SCIB binary configuration.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument('--data_root')
    parser.add_argument('--save_dir')
    parser.add_argument('--metrics_json', default=None)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--seed', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--variant', choices=['scib', *BINARY_CONTROLS], default='scib')
    return parser.parse_args()


def main():
    sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    cfg = configure(Config, BINARY_CONTROLS, args, TASK_DIR)

    if cfg.device == "cuda" and not torch.cuda.is_available():
        print("[Warning] CUDA not available, using CPU")
        cfg.device = 'cpu'

    cfg.data_root = resolve_project_path(cfg.data_root)
    cfg.save_dir = resolve_project_path(cfg.save_dir)

    print(
        f"[Config] data_root={cfg.data_root}, "
        f"beta={cfg.beta}, lr={cfg.lr}, batch_size={cfg.batch_size}",
        flush=True,
    )

    set_seed(cfg.seed)

    result = train(cfg)
    if args.metrics_json is not None:
        write_metrics_json(args.metrics_json, cfg, result)


if __name__ == '__main__':
    main()
