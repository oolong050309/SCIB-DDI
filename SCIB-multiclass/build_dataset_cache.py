"""Cache the atom, bond and SMARTS motif tensors for repeated SCIB runs."""
import argparse
from pathlib import Path

import torch

from dataset import ROOT, build_graphs, cache_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--data_root', type=Path, help='Partition directory relative to the task folder')
    group.add_argument('--all', action='store_true', help='Cache all partitions for this task')
    parser.add_argument('--num_motifs', type=int, default=6)
    parser.add_argument('--force', action='store_true', help='Replace existing caches')
    args = parser.parse_args()
    roots = (sorted(p.parent for p in (ROOT / 'datasets').glob('*/drug_smiles.csv'))
             if args.all else [ROOT / args.data_root])
    for root in roots:
        path = root / 'dataset_cache.pt'
        if path.exists() and not args.force:
            print(f'Skipping existing cache {path}. Use --force to rebuild.')
            continue
        graphs = build_graphs(root, args.num_motifs)
        torch.save({
            'key': cache_key(root, args.num_motifs),
            'graphs': {key: graph.to_dict() for key, graph in graphs.items()},
        }, path)
        print(f'Saved {len(graphs)} graphs to {path}')


if __name__ == '__main__':
    main()
