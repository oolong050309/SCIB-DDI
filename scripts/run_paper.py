"""Launch and summarize the paper configurations from any working directory."""
import argparse
import json
import math
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

from check_splits import BINARY, ROOT, SPLITS, project
from paper_variants import BINARY_CONTROLS, MULTICLASS_CONTROLS, scenarios

SEEDS = (42, 43, 44, 45, 46)


def summarize(paths, tag, variant):
    binary = tag in BINARY
    metrics = (['auroc', 'auprc', 'accuracy', 'f1'] if binary else
               ['acc', 'ap_macro', 'macro_f1'])
    if variant != 'scib':
        metrics = ['auroc', 'f1'] if binary else ['ap_macro', 'macro_f1']
    rows = []
    for seed, dest in paths:
        row = json.loads((dest / 'metrics.json').read_text())
        if row['seed'] != seed or row['dataset_tag'] != tag:
            raise ValueError(f'Mismatched seed or dataset in {dest}')
        if row.get('variant', variant) != variant:
            raise ValueError(f'Mismatched variant in {dest}')
        # The same variant name was previously used for an unadjusted MLP.
        if variant == 'mlp_bce' and (row.get('longtail_pred') != 'logit_adjust'
                                     or row.get('logit_adjust_tau') != 1.0):
            raise ValueError(f'{dest}: expected MLP with LA (tau=1). Run with a fresh --output.')
        rows.append(row)
    for key in metrics:
        values = [row[key] for row in rows]
        if any(v is None or not math.isfinite(v) for v in values):
            raise ValueError(f'Undefined {key} in {paths}')
        sd = f' ± {statistics.stdev(values):.4f}' if len(values) > 1 else ''
        print(f'  {key:<16} {statistics.mean(values):.4f}{sd} (n={len(values)})')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['all', *SPLITS], required=True)
    parser.add_argument('--variant', default='scib', choices=[
        'scib', 'all', *BINARY_CONTROLS, *MULTICLASS_CONTROLS])
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Print commands without writing files')
    mode.add_argument('--summarize', action='store_true', help='Read existing metrics only')
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error('Seeds must be distinct unsigned 32-bit integers')
    if args.dataset == 'all' and args.variant not in ('all', 'scib'):
        parser.error('Select the specific dataset for this ablation')
    datasets = SPLITS if args.dataset == 'all' else [args.dataset]
    for tag in datasets:
        try:
            variants = scenarios(tag, args.variant)
        except ValueError as error:
            parser.error(str(error))
        for variant in variants:
            print(f'{tag} / {variant}', flush=True)
            group = args.output.resolve() / tag / variant
            paths = [(s, group / f'seed{s}') for s in args.seeds]
            if not args.summarize:
                for seed, dest in paths:
                    cmd = [sys.executable, str(project(tag) / 'train.py'),
                           '--data_root', str(project(tag) / 'datasets' / tag),
                           '--seed', str(seed), '--save_dir', str(dest),
                           '--metrics_json', str(dest / 'metrics.json'), '--variant', variant]
                    if args.device:
                        cmd.extend(['--device', args.device])
                    print(shlex.join(cmd), flush=True)
                    if args.dry_run:
                        continue
                    if dest.exists():
                        parser.error(f'Run already exists: {dest}. Use --summarize or a fresh --output.')
                    dest.mkdir(parents=True)
                    (dest / 'command.json').write_text(json.dumps(cmd, indent=2) + '\n')
                    subprocess.run(cmd, cwd=project(tag), check=True)
            if not args.dry_run:
                summarize(paths, tag, variant)


if __name__ == '__main__':
    main()
