"""Measure deletion fidelity or export the contextual atom scores for Figure 5."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from components import load_model_and_criterion
from dataset import DDIDataset, collate_ddi_with_drug_ids
from features import smiles_to_graph
from train import compute_metrics

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT.parent / 'runs/ChChMiner_transductive/scib/seed42/best_fold0.pt'
DEFAULT_DATA_ROOT = ROOT / 'datasets/ChChMiner_transductive'
DEFAULT_OUT_DIR = ROOT.parent / 'runs/deletion'
CASE_PAIR = ('DB00816', 'DB01291')  # Orciprenaline and pirbuterol in the test file.

METRIC_KEYS = ['auc']


def _output_prob(model, criterion, g1_batch, g2_batch):
    out = model(g1_batch, g2_batch)
    return torch.sigmoid(criterion.predict_logits(out)).view(-1), out


def _valid_node_count(mask_row: torch.Tensor | None, fallback: int) -> int:
    if mask_row is None:
        return fallback
    return int(mask_row.sum().item())


def _select_delete_indices(
    weights: np.ndarray,
    ratio: float,
    strategy: str,
    rng: random.Random,
) -> list[int]:
    n = int(len(weights))
    if n <= 1 or ratio <= 0:
        return []
    k = int(math.ceil(n * float(ratio)))
    k = max(1, min(k, n - 1))
    if strategy == 'top':
        order = np.argsort(-weights)
        return [int(i) for i in order[:k]]
    if strategy == 'low':
        order = np.argsort(weights)
        return [int(i) for i in order[:k]]
    if strategy == 'random':
        return sorted(rng.sample(range(n), k))
    raise ValueError(f'未知删除策略: {strategy!r}')


def _filter_tensor_first_dim(value, keep: torch.Tensor, n_nodes: int):
    if torch.is_tensor(value) and value.dim() > 0 and value.size(0) == n_nodes:
        return value[keep]
    return value


def _delete_atoms(data: Data, delete_idx: Iterable[int]) -> Data:
    delete_set = set(int(i) for i in delete_idx)
    n = int(data.x.size(0))
    if not delete_set:
        return data.clone()
    if len(delete_set) >= n:
        delete_set = set(sorted(delete_set)[:max(n - 1, 0)])

    keep_idx = [i for i in range(n) if i not in delete_set]
    if not keep_idx:
        keep_idx = [int(np.argmin(list(delete_set)))] if delete_set else [0]
    keep = torch.tensor(keep_idx, dtype=torch.long)

    old_to_new = torch.full((n,), -1, dtype=torch.long)
    old_to_new[keep] = torch.arange(keep.numel(), dtype=torch.long)

    out = Data()
    for key, value in data:
        if key in ('edge_index', 'edge_attr'):
            continue
        setattr(out, key, _filter_tensor_first_dim(value, keep, n))

    out.x = data.x[keep]
    if data.edge_index is not None:
        edge_index = data.edge_index
        src_keep = old_to_new[edge_index[0]] >= 0
        dst_keep = old_to_new[edge_index[1]] >= 0
        edge_keep = src_keep & dst_keep
        out.edge_index = old_to_new[edge_index[:, edge_keep]]
        if getattr(data, 'edge_attr', None) is not None:
            out.edge_attr = data.edge_attr[edge_keep]
    return out


@torch.no_grad()
def collect_fidelity(
    model,
    criterion,
    cfg,
    data_root: str,
    split: str,
    device: str,
    ratios: list[float],
    strategies: list[str],
    batch_size: int,
    max_samples: int | None,
    seed: int,
):
    """Rank atoms in each intact pair and rescore each deletion with the same SCIB model."""
    num_motifs = int(cfg.motif_gw_num_motifs) \
        if cfg.cross_drug_mode == 'motif_gw' else 0

    ds = DDIDataset(
        root=data_root, split=split,
        num_motifs=num_motifs,
    )
    n_total = len(ds) if max_samples is None else min(len(ds), max_samples)
    indices = list(range(n_total))

    scenario_rows: dict[tuple[str, float], list[dict]] = {
        (strategy, ratio): [] for strategy in strategies for ratio in ratios
    }
    base_rows: list[dict] = []

    model.eval()
    criterion.eval()
    print(
        f"[scan] split={split}, samples={n_total}, batch_size={batch_size}, "
        f"motifs={num_motifs}, eval_model=SCIB"
    )

    pos = 0
    while pos < n_total:
        chunk = indices[pos:pos + batch_size]
        items = [ds[i] for i in chunk]
        g1_list = [it[0] for it in items]
        g2_list = [it[1] for it in items]
        batch = collate_ddi_with_drug_ids(items)
        g1_batch, g2_batch, labels, id1s, id2s = batch
        labels = labels.to(device)
        g1_batch = g1_batch.to(device)
        g2_batch = g2_batch.to(device)

        base_prob_t, out = _output_prob(
            model, criterion, g1_batch, g2_batch,
        )
        base_probs = base_prob_t.cpu().numpy()
        p1 = out.get('p1')
        p2 = out.get('p2')
        mask1 = out.get('mask1')
        mask2 = out.get('mask2')
        if p1 is None or p2 is None:
            raise RuntimeError(
                "模型输出 p1/p2 为 None；Deletion Fidelity 需要 bottleneck mask。"
            )

        for b, sample_idx in enumerate(chunk):
            label = int(labels[b].detach().cpu().item())
            base_prob = float(base_probs[b])
            base_conf_true = base_prob if label == 1 else 1.0 - base_prob
            n1 = _valid_node_count(mask1[b] if mask1 is not None else None, g1_list[b].x.size(0))
            n2 = _valid_node_count(mask2[b] if mask2 is not None else None, g2_list[b].x.size(0))
            w1 = p1[b, :n1].detach().cpu().float().numpy()
            w2 = p2[b, :n2].detach().cpu().float().numpy()

            base_rows.append({
                'sample_idx': sample_idx,
                'drug_id1': id1s[b],
                'drug_id2': id2s[b],
                'label': label,
                'base_prob': base_prob,
                'base_conf_true': base_conf_true,
                'n_atoms1': int(n1),
                'n_atoms2': int(n2),
            })

            for ratio in ratios:
                for strategy in strategies:
                    rng = random.Random(seed + sample_idx * 1009 + int(ratio * 10000) * 17)
                    del1 = _select_delete_indices(w1, ratio, strategy, rng)
                    del2 = _select_delete_indices(w2, ratio, strategy, rng)
                    pg1 = _delete_atoms(g1_list[b], del1)
                    pg2 = _delete_atoms(g2_list[b], del2)
                    pg1_batch = Batch.from_data_list([pg1]).to(device)
                    pg2_batch = Batch.from_data_list([pg2]).to(device)
                    pert_prob_t, _ = _output_prob(model, criterion, pg1_batch, pg2_batch)
                    pert_prob = float(pert_prob_t[0].detach().cpu().item())
                    pert_conf_true = pert_prob if label == 1 else 1.0 - pert_prob
                    scenario_rows[(strategy, ratio)].append({
                        'sample_idx': sample_idx,
                        'drug_id1': id1s[b],
                        'drug_id2': id2s[b],
                        'label': label,
                        'strategy': strategy,
                        'ratio': ratio,
                        'base_prob': base_prob,
                        'pert_prob': pert_prob,
                        'base_conf_true': base_conf_true,
                        'pert_conf_true': pert_conf_true,
                        'delta_conf_true': base_conf_true - pert_conf_true,
                        'n_atoms1': int(n1),
                        'n_atoms2': int(n2),
                        'n_delete1': len(del1),
                        'n_delete2': len(del2),
                    })

        pos += len(chunk)
        # 每个 batch 都汇报一次（每个样本要做 1 + |ratios|*|strategies| 次 forward，
        # 全量很慢，必须及时给反馈）；flush=True 防止 ssh/tmux block-buffer 截留
        n_pert = 1 + len(ratios) * len(strategies)
        print(
            f"  [progress] {pos}/{n_total}  "
            f"(forwards so far ≈ {pos * n_pert})",
            flush=True,
        )

    return base_rows, scenario_rows


def _safe_float(x):
    try:
        if x is None:
            return None
        if isinstance(x, float) and math.isnan(x):
            return None
        return float(x)
    except Exception:
        return None


def summarize(base_rows: list[dict], scenario_rows: dict[tuple[str, float], list[dict]]):
    labels = [r['label'] for r in base_rows]
    base_probs = [r['base_prob'] for r in base_rows]
    base_metrics = {'auc': compute_metrics(labels, base_probs)['auc']}
    summary = []

    for (strategy, ratio), rows in sorted(scenario_rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        y_true = [r['label'] for r in rows]
        y_prob = [r['pert_prob'] for r in rows]
        metrics = compute_metrics(y_true, y_prob)
        out = {
            'strategy': strategy,
            'ratio': float(ratio),
            'n_samples': len(rows),
            'mean_delta_conf_true': float(np.mean([r['delta_conf_true'] for r in rows])) if rows else float('nan'),
        }
        for k in METRIC_KEYS:
            out[f'base_{k}'] = _safe_float(base_metrics.get(k))
            out[f'pert_{k}'] = _safe_float(metrics.get(k))
            if out[f'base_{k}'] is not None and out[f'pert_{k}'] is not None:
                out[f'delta_{k}'] = out[f'base_{k}'] - out[f'pert_{k}']
            else:
                out[f'delta_{k}'] = None
        summary.append(out)
    return base_metrics, summary


def write_outputs(
    out_dir: Path,
    base_rows: list[dict],
    scenario_rows: dict[tuple[str, float], list[dict]],
    base_metrics: dict,
    summary: list[dict],
    args,
    cfg,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    base_path = out_dir / 'fidelity_baseline_samples.csv'
    with open(base_path, 'w', encoding='utf-8', newline='') as f:
        fields = [
            'sample_idx', 'drug_id1', 'drug_id2', 'label', 'base_prob',
            'base_conf_true', 'n_atoms1', 'n_atoms2',
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in base_rows:
            w.writerow({k: r.get(k, '') for k in fields})

    sample_path = out_dir / 'fidelity_samples.csv'
    sample_fields = [
        'sample_idx', 'drug_id1', 'drug_id2', 'label', 'strategy', 'ratio',
        'base_prob', 'pert_prob',
        'base_conf_true', 'pert_conf_true',
        'delta_conf_true',
        'n_atoms1', 'n_atoms2', 'n_delete1', 'n_delete2',
    ]
    with open(sample_path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=sample_fields)
        w.writeheader()
        for rows in scenario_rows.values():
            for r in rows:
                w.writerow({k: r.get(k, '') for k in sample_fields})

    summary_path = out_dir / 'fidelity_summary.csv'
    summary_fields = [
        'strategy', 'ratio', 'n_samples',
        'mean_delta_conf_true',
    ]
    for k in METRIC_KEYS:
        summary_fields.extend([f'base_{k}', f'pert_{k}', f'delta_{k}'])
    with open(summary_path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=summary_fields)
        w.writeheader()
        for r in summary:
            w.writerow({k: r.get(k, '') for k in summary_fields})

    payload = {
        'args': vars(args),
        'config': {
            'data_root': cfg.data_root,
            'cross_drug_mode': cfg.cross_drug_mode,
            'prediction_mode': cfg.prediction_mode,
            'mask_mode': cfg.mask_mode,
            'motif_gw_num_motifs': cfg.motif_gw_num_motifs,
        },
        'baseline_metrics': {k: _safe_float(v) for k, v in base_metrics.items()},
        'summary': summary,
    }
    with open(out_dir / 'fidelity_summary.json', 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"[write] baseline samples: {base_path}")
    print(f"[write] per-sample fidelity: {sample_path}")
    print(f"[write] summary csv: {summary_path}")
    print(f"[write] summary json: {out_dir / 'fidelity_summary.json'}")


def parse_args():
    ap = argparse.ArgumentParser(description='SCIB-binary deletion fidelity test')
    ap.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT), help='best_fold*.pt checkpoint')
    ap.add_argument('--data_root', default=str(DEFAULT_DATA_ROOT), help='数据集根目录')
    ap.add_argument('--split', default='test', choices=['test'])
    ap.add_argument('--out-dir', default=str(DEFAULT_OUT_DIR))
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--max-samples', type=int, default=None,
                    help='调试用：最多评估多少条样本')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--case-only', action='store_true',
                    help='Export Figure 5 atom scores instead of the deletion sweep')
    return ap.parse_args()


@torch.no_grad()
def export_case(model, criterion, cfg, args):
    """Use the test pair in its original order and retain the RDKit atom indices."""
    data_root = Path(args.data_root)
    with (data_root / 'test.csv').open(newline='') as handle:
        if not any((row['d1'], row['d2']) == CASE_PAIR for row in csv.DictReader(handle)):
            raise ValueError('Figure 5 requires the ChChMiner transductive test pair.')
    with (data_root / 'drug_smiles.csv').open(newline='') as handle:
        smiles = {r['drug_id']: r['smiles'] for r in csv.DictReader(handle)}
    graphs = [smiles_to_graph(smiles[key], num_motifs=cfg.motif_gw_num_motifs)
              for key in CASE_PAIR]
    batches = [Batch.from_data_list([graph]).to(args.device) for graph in graphs]
    _, output = _output_prob(model, criterion, *batches)
    path = Path(args.out_dir) / 'case_scores.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['drug_id', 'atom_index', 'mask_probability'])
        for i, (drug, graph) in enumerate(zip(CASE_PAIR, graphs), 1):
            scores = output[f'p{i}'][0, :graph.num_nodes].cpu().tolist()
            writer.writerows((drug, j, score) for j, score in enumerate(scores))
    print(f'Wrote {path}')


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or (args.max_samples is not None and args.max_samples < 1):
        raise SystemExit('Batch size and sample count must be positive.')
    data = Path(args.data_root).resolve()
    if data.parent == ROOT / 'datasets' and data != DEFAULT_DATA_ROOT:
        raise SystemExit('Attribution uses the ChChMiner transductive test set.')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"[load] checkpoint={args.checkpoint}")
    model, criterion, cfg = load_model_and_criterion(Path(args.checkpoint), args.device)
    print(
        f"[load] cfg: cross_drug_mode={cfg.cross_drug_mode}, "
        f"prediction_mode={cfg.prediction_mode}, "
        f"mask_mode={cfg.mask_mode}"
    )

    if cfg.variant != 'scib':
        raise SystemExit('Attribution requires the full SCIB checkpoint.')
    if args.case_only:
        export_case(model, criterion, cfg, args)
        return

    base_rows, scenario_rows = collect_fidelity(
        model=model,
        criterion=criterion,
        cfg=cfg,
        data_root=args.data_root,
        split=args.split,
        device=args.device,
        ratios=[0.3, 0.4, 0.5],
        strategies=['top', 'random', 'low'],
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    base_metrics, summary = summarize(base_rows, scenario_rows)
    write_outputs(
        Path(args.out_dir), base_rows, scenario_rows,
        base_metrics, summary, args, cfg,
    )

    print('\n[baseline]')
    print('  ' + ' '.join(
        f"{k}={base_metrics[k]:.4f}" for k in METRIC_KEYS
        if k in base_metrics and isinstance(base_metrics[k], (float, int))
    ))
    print('\n[summary: AUROC drop / true-class confidence drop]')
    for r in summary:
        dm = r.get('delta_auc')
        dc = r.get('mean_delta_conf_true')
        print(
            f"  ratio={r['ratio']:.2f} strategy={r['strategy']:<6} "
            f"ΔAUROC={dm if dm is not None else float('nan'):.4f} "
            f"Δconf_true={dc:.4f}"
        )
    print('\n[done] Fidelity test 完成。')


if __name__ == '__main__':
    main()
