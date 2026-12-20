"""End-to-end CPU checks with tiny synthetic graphs. No paper data is modified."""
import argparse
import csv
import itertools
import json
import math
import os
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_paper import summarize
from paper_variants import BINARY_CONTROLS, MULTICLASS_CONTROLS, configure, scenarios
from check_splits import project, SPLITS


def check_schedule():
    counts = {tag: len(scenarios(tag, 'all')) for tag in SPLITS}
    expected = dict.fromkeys(SPLITS, 1)
    expected.update(ChChMiner_inductive_s1=12, ChChMiner_inductive_s2=12, drugbank_cluster_S0=4)
    if counts != expected or len(counts) != 10:
        raise AssertionError(f'Unexpected paper schedule {counts}')
    for tag, controls, changes in [
        ('ChChMiner_inductive_s1', BINARY_CONTROLS, {'mlp_bce': {'prediction_mode': 'bce'}}),
        ('drugbank_cluster_S0', MULTICLASS_CONTROLS, {
            'shared_partner': {'use_type_mask': False},
            'per_type_mlp': {'prediction_mode': 'mlp', 'mlp_class_specific': True},
            'no_la': {'longtail_pred': 'none', 'logit_adjust_tau': 0.0},
        }),
    ]:
        task = project(tag)
        config = runpy.run_path(str(task / 'config.py'))['Config']
        base = config(data_root=f'datasets/{tag}')
        assert base.longtail_pred == 'logit_adjust' and base.logit_adjust_tau == 1.0
        if tag == 'drugbank_cluster_S0':
            assert scenarios(tag, 'all') == (*changes, 'scib')
            assert base.use_type_mask and base.type_prior_mode == 'partner_only'
            assert base.prediction_mode == 'reverse_var' and base.motif_gw_epsilon == 0.2
        for name, delta in changes.items():
            cfg = configure(config, controls, argparse.Namespace(variant=name, data_root=base.data_root), task)
            assert vars(cfg) == dict(vars(base), variant=name, **delta), name
    for tag, name in [('DeepDDI_inductive_s1', 'feature_ot'),
                      ('ChChMiner_inductive_s2', 'no_la'),
                      ('drugbank_cluster_S1', 'shared_partner')]:
        try:
            scenarios(tag, name)
        except ValueError:
            continue
        raise AssertionError(f'Unexpected ablation on {tag}')


def check_typing_scores():
    """Check LA on nonuniform class frequencies, including an unseen type."""
    import torch

    task = project('drugbank_cluster_S0')
    config = runpy.run_path(str(task / 'config.py'))['Config']
    loss_class = runpy.run_path(str(task / 'losses.py'))['SCIBLoss']
    priors = torch.tensor([0.75, 0.25, 0.0])
    for name in scenarios('drugbank_cluster_S0', 'all'):
        cfg = configure(config, MULTICLASS_CONTROLS, argparse.Namespace(variant=name), task)
        criterion = loss_class(num_classes=3, embed_dim=2, class_priors=priors,
                               prediction_mode=cfg.prediction_mode, longtail_pred=cfg.longtail_pred,
                               logit_adjust_tau=cfg.logit_adjust_tau)
        # Equal raw class scores isolate the log-prior offset for both heads.
        with torch.no_grad():
            for param in criterion.parameters():
                param.zero_()
        if not cfg.use_type_mask:
            out = dict(uncond_mask=True, z1_K=torch.zeros(1, 2), z2_K=torch.zeros(1, 2))
        elif cfg.prediction_mode == 'mlp':
            out = dict(scores=torch.zeros(1, 3))
        else:
            out = dict(z1_all=torch.zeros(1, 3, 2), z2_all=torch.zeros(1, 3, 2))
        expected = torch.zeros(3) if name == 'no_la' else priors.clamp_min(1e-8).log()
        torch.testing.assert_close(criterion.predict_scores(out), expected.unsqueeze(0))


def invoke(directory, entry, *args, fail=False):
    cmd = [sys.executable, entry, *map(str, args)]
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    run = subprocess.run(cmd, cwd=directory, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, timeout=180)
    if fail:
        if run.returncode and 'Validation split required' in run.stdout:
            return
    elif run.returncode == 0:
        return
    raise RuntimeError(f'{cmd} returned {run.returncode}\n{run.stdout[-3000:]}')


def fixture(folder, multiclass):
    smiles = ['CCO', 'CCN', 'CCOC', 'CC(=O)O', 'CCC', 'CC(=O)N', 'CCCO', 'CCC(=O)O']
    folder.mkdir()
    with (folder / 'drug_smiles.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['drug_id', 'smiles'])
        writer.writerows(enumerate(smiles))
    pairs = itertools.combinations(range(len(smiles)), 2)
    for split, n in [('train', 8), ('test', 4), ('valid', 4)]:
        with (folder / (split + '.csv')).open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['d1', 'd2', 'type'])
            for i in range(n):
                label = i % (4 if multiclass else 2)
                if split == 'train' and not multiclass:
                    label = int(i >= 6)  # 6:2 in training, 2:2 in validation and test.
                writer.writerow([*next(pairs), label])


def check(tmp, task, all_variants):
    multiclass = task == 'multiclass'
    tag = 'drugbank_cluster_S0' if multiclass else 'ChChMiner_inductive_s1'
    directory = project(tag)
    data = tmp / tag
    fixture(data, multiclass)
    common = ['--device', 'cpu', '--data_root', data, '--epochs', 1, '--batch_size', 4]
    # Never select a checkpoint using test data, even on a custom partition.
    valid = data / 'valid.csv'
    valid.rename(data / 'held_out.csv')
    invoke(directory, 'train.py', *common, '--save_dir', tmp / 'invalid', fail=True)
    (data / 'held_out.csv').rename(valid)
    invoke(directory, 'build_dataset_cache.py', '--data_root', data)
    for name in scenarios(tag, 'all' if all_variants else 'scib'):
        dest = tmp / task / name
        metrics = dest / 'metrics.json'
        invoke(directory, 'train.py', *common, '--seed', 42, '--save_dir', dest,
               '--metrics_json', metrics, '--variant', name)
        if not (dest / 'best_fold0.pt').is_file():
            raise AssertionError('No checkpoint saved')
        row = json.loads(metrics.read_text())
        expected = {'acc', 'ap_macro', 'macro_f1'} if multiclass else {'accuracy', 'auroc', 'auprc', 'f1'}
        if row['variant'] != name or not all(math.isfinite(row[k]) for k in expected):
            raise AssertionError(row)
        print(f'{task} / {name} — synthetic smoke test', flush=True)
        summarize([(42, dest)], tag, name)
    if not multiclass:
        args = ['--checkpoint', tmp / task / 'scib/best_fold0.pt', '--data_root', data,
                '--device', 'cpu', '--batch-size', 4]
        invoke(directory, 'run_explain_fidelity.py', *args, '--out-dir', tmp / 'fidelity')
        summary = json.loads((tmp / 'fidelity/fidelity_summary.json').read_text())
        expected = {(s, r) for s in ('top', 'random', 'low') for r in (0.3, 0.4, 0.5)}
        if {(row['strategy'], row['ratio']) for row in summary['summary']} != expected:
            raise AssertionError('Unexpected deletion protocol')
        for row in summary['summary']:
            if not all(math.isfinite(row[key]) for key in ('delta_auc', 'mean_delta_conf_true')):
                raise AssertionError(row)
        invoke(directory, 'run_explain_fidelity.py', '--case-only', '--device', 'cpu',
               '--checkpoint', tmp / task / 'scib/best_fold0.pt', '--out-dir', tmp / 'case')
        with (tmp / 'case/case_scores.csv').open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        if {r['drug_id'] for r in rows} != {'DB00816', 'DB01291'} or not all(
                0 <= float(r['mask_probability']) <= 1 for r in rows):
            raise AssertionError('Invalid Figure 5 scores')
        print('Checkpoint, deletion and case-score checks passed.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all-variants', action='store_true')
    parser.add_argument('--task', choices=['binary', 'multiclass'])
    args = parser.parse_args()
    check_schedule()
    if args.task != 'binary':
        check_typing_scores()
    with TemporaryDirectory() as folder:
        for task in ([args.task] if args.task else ['binary', 'multiclass']):
            check(Path(folder), task, args.all_variants)
