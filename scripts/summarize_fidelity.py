"""Compute normalized deletion AOPC from the three budgets used in the paper."""
import argparse
import csv
import math
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / 'SCIB-binary' / 'fidelity_summary.csv'
WEIGHTS = {0.3: 0.25, 0.4: 0.5, 0.5: 0.25}
STRATEGIES = ('top', 'random', 'low')


def summarize(path):
    records = {}
    with path.open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            key = row['strategy'], float(row['ratio'])
            if key in records:
                raise ValueError(f'Duplicate row {key}')
            records[key] = row
    needed = {(s, r) for s in STRATEGIES for r in WEIGHTS}
    if records.keys() - needed:
        raise ValueError(f'Unexpected strategy or budget in {path}')
    if needed - records.keys():
        raise ValueError(f'Missing rows {needed - records.keys()}')
    if len({(records[k]['n_samples'], records[k]['base_auc']) for k in needed}) != 1:
        raise ValueError('Inconsistent sample counts or baseline AUROC')
    for metric in ('delta_auc', 'mean_delta_conf_true'):
        scores = {s: sum(w * float(records[s, r][metric]) for r, w in WEIGHTS.items())
                  for s in STRATEGIES}
        if not all(math.isfinite(v) for v in scores.values()):
            raise ValueError(f'Undefined {metric}')
        print(metric, 'AOPC', *(f'{s}={x:.6f}' for s, x in scores.items()))
        for s in ('random', 'low'):
            gain = (scores['top'] - scores[s]) / scores[s] if scores[s] else None
            print(f'  top relative to {s}', f'{gain:.2%}' if gain is not None else 'undefined')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, nargs='?', default=REFERENCE)
    summarize(parser.parse_args().csv)
