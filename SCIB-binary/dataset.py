"""Load the supplied CSV partitions. All splits share one graph per drug."""
import csv
import hashlib
from pathlib import Path
import pickle

import torch
from rdkit import rdBase
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data

import features

ROOT = Path(__file__).resolve().parent


def resolve_project_path(path):
    return str((ROOT / path).resolve())


def cache_key(root, num_motifs):
    return {
        'smiles': hashlib.sha256((root / 'drug_smiles.csv').read_bytes()).hexdigest(),
        'features': hashlib.sha256(Path(features.__file__).read_bytes()).hexdigest(),
        'rdkit': rdBase.rdkitVersion,
        'num_motifs': num_motifs,
    }


def build_graphs(root, num_motifs):
    graphs = {}
    with (root / 'drug_smiles.csv').open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            drug = row['drug_id']
            graph = features.smiles_to_graph(row['smiles'], num_motifs=num_motifs)
            if graph is None or not graph.num_nodes:
                raise ValueError(f'Cannot build graph for {drug} in {root}')
            graphs[drug] = graph
    return graphs


def load_graphs(root, num_motifs):
    path = root / 'dataset_cache.pt'
    if path.is_file():
        try:
            cache = torch.load(path, map_location='cpu', weights_only=True)
            if cache.get('key') == cache_key(root, num_motifs):
                return {k: Data(**v) for k, v in cache['graphs'].items()}
        except (pickle.UnpicklingError, RuntimeError, EOFError, KeyError, TypeError, AttributeError):
            pass
        print(f'Ignoring incompatible graph cache {path}. Rebuild with --force.')
    return build_graphs(root, num_motifs)


class DDIDataset(Dataset):
    def __init__(self, root, split='train', graph_cache=None, num_motifs=6):
        self.graph_cache = graph_cache if graph_cache is not None else load_graphs(Path(root), num_motifs)
        self.samples = []
        path = Path(root) / f'{split}.csv'
        with path.open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                d1, d2 = row['d1'], row['d2']
                if d1 not in self.graph_cache or d2 not in self.graph_cache:
                    raise ValueError(f'Missing graph for pair {d1}, {d2} in {path}')
                self.samples.append((d1, d2, int(row['type'])))
        if not self.samples:
            raise ValueError(f'Empty partition {path}')
        print(f'{path.name} contains {len(self.samples)} pairs')

    def __len__(self):
        return len(self.samples)

    def get_binary_class_counts(self):
        """二分类训练集类频 (n0, n1)，用于 logit_adjust 等。"""
        n0 = n1 = 0
        for _, _, t in self.samples:
            if t == 0:
                n0 += 1
            elif t == 1:
                n1 += 1
        return n0, n1

    def __getitem__(self, idx):
        d1, d2, ddi_type = self.samples[idx]
        g1 = self.graph_cache[d1].clone()
        g2 = self.graph_cache[d2].clone()
        return g1, g2, ddi_type, d1, d2


def collate_ddi(batch):
    g1, g2, labels, _, _ = zip(*batch)
    return Batch.from_data_list(list(g1)), Batch.from_data_list(list(g2)), torch.tensor(labels, dtype=torch.long)


def collate_ddi_with_drug_ids(batch):
    """Preserve drug IDs in per-pair deletion results."""
    return (*collate_ddi(batch), [row[3] for row in batch], [row[4] for row in batch])


def get_dataloader(root, split, batch_size, num_workers=0, graph_cache=None, num_motifs=6):
    dataset = DDIDataset(root, split=split, graph_cache=graph_cache, num_motifs=num_motifs)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=(split == 'train'),
        collate_fn=collate_ddi, num_workers=num_workers, drop_last=(split == 'train'),
    )
    return loader, dataset
