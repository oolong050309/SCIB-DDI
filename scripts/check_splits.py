"""Audit the ten SCIB partitions in place. Requires only the standard library."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Dataset statistics in the manuscript: drugs, train, validation, test.
BINARY = {
    'ChChMiner_transductive': (997, 22371, 3196, 6392),
    'ChChMiner_inductive_s1': (997, 15586, 7455, 8918),
    'ChChMiner_inductive_s2': (997, 15586, 748, 712),
    'DeepDDI_transductive': (1704, 217100, 31015, 62029),
    'DeepDDI_inductive_s1': (1704, 155480, 70121, 84543),
    'DeepDDI_inductive_s2': (1704, 155480, 6352, 6665),
}
MULTICLASS = {
    'drugbank_random_S0': (1710, 99283, 12410, 12411),
    'drugbank_random_S1': (1710, 99283, 28823, 31984),
    'drugbank_cluster_S0': (1710, 115838, 14479, 14481),
    'drugbank_cluster_S1': (1710, 115838, 21371, 22532),
}
SPLITS = {**BINARY, **MULTICLASS}


def project(tag):
    if tag not in SPLITS:
        raise ValueError(f'Unknown partition {tag}')
    return ROOT / ('SCIB-binary' if tag in BINARY else 'SCIB-multiclass')


def check_hash(path, expected):
    data = path.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'{path} differs from the paper split. See DATA.md.')


def rows(path, header):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        if next(reader, None) != header:
            raise ValueError(f'{path}: expected header {header}')
        for line, row in enumerate(reader, 2):
            if len(row) != len(header) or not all(s.strip() for s in row):
                raise ValueError(f'{path}:{line}: invalid row')
            yield row


def audit(tag):
    directory = project(tag) / 'datasets' / tag
    drugs = set()
    for drug, _ in rows(directory / 'drug_smiles.csv', ['drug_id', 'smiles']):
        if drug in drugs:
            raise ValueError(f'{tag}: duplicate drug ID {drug}')
        drugs.add(drug)
    counts = [len(drugs)]
    nclasses = 2 if tag in BINARY else 86
    cold = 2 if tag.endswith('_s2') else int(tag.lower().endswith('_s1'))
    train_drugs, pairs, labeled = set(), {}, set()
    for split in ('train', 'valid', 'test'):
        pairs[split] = set()
        size = 0
        path = directory / f'{split}.csv'
        for a, b, y in rows(path, ['d1', 'd2', 'type']):
            size += 1
            if a not in drugs or b not in drugs or int(y) not in range(nclasses):
                raise ValueError(f'{path}:{size + 1}: invalid ID or label')
            if split == 'train':
                train_drugs.update((a, b))
            elif (a not in train_drugs) + (b not in train_drugs) < cold:
                raise ValueError(f'{path}:{size + 1}: cold-start rule violated')
            pair = (a, b) if a <= b else (b, a)
            # In DDI-Ben, a pair can have several distinct interaction types.
            key = pair if tag in BINARY else (*pair, int(y))
            if key in labeled:
                raise ValueError(f'{path}:{size + 1}: repeated pair and label or binary pair')
            labeled.add(key)
            pairs[split].add(pair)
        counts.append(size)
    if tuple(counts) != SPLITS[tag]:
        raise ValueError(f'{tag}: {counts} differs from {SPLITS[tag]}')
    overlaps = [len(pairs[a] & pairs[b]) for a, b in
                [('train', 'valid'), ('train', 'test'), ('valid', 'test')]]
    print(f'{tag:28} {str(counts):32} {overlaps}')


if __name__ == '__main__':
    manifest = json.loads(Path(__file__).with_name('data_manifest.json').read_text())
    for filename, digest in manifest['csv_sha256'].items():
        if not (ROOT / filename).is_file():
            raise SystemExit(f'Missing {filename}. Run scripts/prepare_data.py first (see DATA.md).')
        check_hash(ROOT / filename, digest)
    print('Partition                    [drugs, train, valid, test]       '
          'Unordered pair overlap [train-valid, train-test, valid-test]')
    for name in SPLITS:
        audit(name)
    print(f'{len(SPLITS)} partitions checked.')
