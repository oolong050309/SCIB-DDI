"""Reproduce the SCIB splits from local copies of MIRACLE and DDI-Ben."""
import argparse
import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path

from check_splits import ROOT, check_hash

SEED = 42
SPLITS = ('train', 'valid', 'test')


def verify_sources(path, spec):
    """Accept either the repository root or the directory containing the inputs."""
    directory = path.expanduser().resolve()
    if (directory / spec['directory']).is_dir():
        directory /= spec['directory']
    for filename, expected in spec['git_blob_sha1'].items():
        src = directory / filename
        if not src.is_file():
            raise ValueError(f'Missing {src}. See {spec["url"]}')
        data = src.read_bytes().replace(b'\r\n', b'\n')
        blob = b'blob %d\0' % len(data) + data
        if hashlib.sha1(blob, usedforsecurity=False).hexdigest() != expected:
            raise ValueError(f'Unexpected version of {src}. See {spec["url"]}')
    return directory


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def binary_pairs(src, name, drug_list):
    drugs = {r['drugbank_id'].strip(): r['smiles'].strip() for r in records(src / drug_list)}
    by_smiles = {s: k for k, s in drugs.items()}
    labels, conflicts = {}, set()
    for part in SPLITS:
        for r in records(src / f'{name}_{part}.csv'):
            if 'drugbank_id_1' in r:
                a, b = r['drugbank_id_1'].strip(), r['drugbank_id_2'].strip()
            else:
                a, b = by_smiles[r['smiles_1'].strip()], by_smiles[r['smiles_2'].strip()]
            pair = (a, b) if a <= b else (b, a)
            label = int(float(r['label']))
            if labels.setdefault(pair, label) != label:
                conflicts.add(pair)
    rows = [(*k, y) for k, y in labels.items() if k not in conflicts]
    return sorted(drugs.items()), rows


def stratify(rows, fraction):
    """Reproduce the two-class stratified shuffle, including row order."""
    import numpy as np

    rng = np.random.RandomState(SEED)
    y = np.array([r[2] for r in rows])
    n_train = len(rows) - math.ceil(len(rows) * fraction)
    quotas = np.bincount(y) / len(rows) * n_train
    counts = np.floor(quotas).astype(int)
    # With two labels there is at most one leftover training slot.
    if counts.sum() < n_train:
        remainders = quotas - counts
        tied = np.flatnonzero(remainders == remainders.max())
        counts[rng.choice(tied, 1, replace=False)] += 1
    train, held = [], []
    for label, count in enumerate(counts):
        indices = rng.permutation(np.flatnonzero(y == label))
        train.extend(indices[:count])
        held.extend(indices[count:])
    return [[rows[i] for i in rng.permutation(indices)] for indices in (train, held)]


def binary_splits(rows):
    import numpy as np

    rest, test = stratify(rows, 0.2)
    train, valid = stratify(rest, 0.125)
    yield 'transductive', (train, valid, test)

    drugs = sorted({d for row in rows for d in row[:2]})
    np.random.RandomState(SEED).shuffle(drugs)
    first = int(0.70 * len(drugs))
    second = first + int(0.15 * len(drugs))
    group = {d: int(i >= first) + int(i >= second) for i, d in enumerate(drugs)}
    s1, s2 = [[], [], []], [[], [], []]
    for row in rows:
        a, b = group[row[0]], group[row[1]]
        s1[max(a, b)].append(row)  # Test takes priority over validation.
        if a == b:
            s2[a].append(row)
    yield 'inductive_s1', s1
    yield 'inductive_s2', s2


def triples(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield line.split()


def write_table(dest, header, rows):
    with dest.open('x', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def partition(root, tag, drugs, splits):
    dest = root / tag
    dest.mkdir(parents=True)
    write_table(dest / 'drug_smiles.csv', ['drug_id', 'smiles'], drugs)
    for part, rows in zip(SPLITS, splits, strict=True):
        write_table(dest / f'{part}.csv', ['d1', 'd2', 'type'], rows)


def binary(src, out):
    for name, drug_list in [('ChChMiner', 'drug_list_miner.csv'), ('DeepDDI', 'drug_list_deep.csv')]:
        drugs, rows = binary_pairs(src, name, drug_list)
        for tag, splits in binary_splits(rows):
            partition(out, f'{name}_{tag}', drugs, splits)


def multiclass(src, out):
    mapping = json.loads((src / 'initial/drugbank/id2smiles.json').read_text(encoding='utf-8'))
    drugs = sorted(mapping.items(), key=lambda item: int(item[0]))
    for scheme in ('drugbank_random', 'drugbank_cluster'):
        for tag in ('S0', 'S1'):
            files = ('train.txt', f'valid_{tag}.txt', f'test_{tag}.txt')
            partition(out, f'{scheme}_{tag}', drugs, (triples(src / scheme / f) for f in files))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--miracle', type=Path, help='MIRACLE root or MIRACLE/datachem')
    parser.add_argument('--ddi-ben', type=Path, help='DDI-Bench root or DDI_Ben/DDI_Ben/data')
    args = parser.parse_args()
    if not (args.miracle or args.ddi_ben):
        parser.error('Provide --miracle, --ddi-ben or both. See DATA.md.')
    manifest = json.loads(Path(__file__).with_name('data_manifest.json').read_text())
    sources = {s['repository']: s for s in manifest['sources']}
    jobs = [(args.miracle, 'yingheng-wang/MIRACLE', binary, 'SCIB-binary'),
            (args.ddi_ben, 'LARS-research/DDI-Bench', multiclass, 'SCIB-multiclass')]
    # Stage and verify all requested tables before installing any of them.
    with tempfile.TemporaryDirectory(dir=ROOT, prefix='.scib-data-') as tmp:
        stage = Path(tmp)
        pending = []
        for path, repo, build, task in jobs:
            if path is None:
                continue
            source = verify_sources(path, sources[repo])
            build(source, stage / task / 'datasets')
            for name, digest in manifest['csv_sha256'].items():
                if not name.startswith(task + '/'):
                    continue
                check_hash(stage / name, digest)
                dest = ROOT / name
                if dest.exists():
                    check_hash(dest, digest)
                else:
                    pending.append(name)
            print(f'{task}: all files match the reference splits.')
        for name in pending:
            dest = ROOT / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.hardlink_to(stage / name)
    print(f'Created {len(pending)} CSV files. Existing files were left in place.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, ImportError) as exc:
        raise SystemExit(str(exc)) from exc
