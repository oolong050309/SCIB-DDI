# SCIB

**A Symmetric Cross-Conditional Information Bottleneck for Molecular Interaction Prediction**

Jingxiang Yang and Wei Tang · Tongji University

[中文说明](README.zh-CN.md) · [Binary prediction](SCIB-binary/README.md) · [Interaction typing](SCIB-multiclass/readme.md) · [Reported results](RESULTS.md)

SCIB predicts whether two drugs interact or which of 86 interaction types applies. Motif-FGW aligns functional groups before the model selects atoms in the context of the partner drug. A two-sided KL penalty compresses each representation relative to a prior conditioned on its partner. The default head scores Gaussian density ratios with logit adjustment.

This repository covers SCIB, the controls in the ablation table, and the atom attribution analyses. External baseline models have separate implementations.

| Experiment | Partitions | Configurations per partition | Runs with five seeds |
| --- | --- | ---: | ---: |
| Binary SCIB | ChChMiner and DeepDDI, S0/S1/S2 | 1 | 30 |
| Multiclass SCIB | DrugBank random and cluster, S0/S1 | 1 | 20 |
| Binary controls | ChChMiner S1/S2 | 11 | 110 |
| Multiclass controls | DrugBank cluster S0 | 3 | 15 |

Table 6 has 12 binary rows and 4 multiclass rows, including each task's full model. The complete schedule runs each full model once per partition and seed.

- **Table 6(a).** Both the Gaussian and `mlp_bce` heads train with binary cross-entropy. Training and evaluation use logit adjustment (LA, τ = 1) based on the training split.
- **Table 6(b).** `shared_partner` shares the mask across candidate types, `per_type_mlp` replaces the Gaussian head, and `no_la` disables LA. Each changes one component of `scib`. All four use a partner-only prior and unweighted cross-entropy. See the [four configurations](SCIB-multiclass/readme.md#cluster-s0-ablations).

## Setup and checks

Run commands from the repository root with Python 3.12. The study used Ubuntu 22.04, CUDA 12.8, PyTorch 2.7.0, PyG 2.7.0 and RDKit 2026.03.1.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# For Linux with CUDA 12.8, install the matching PyTorch wheel first.
# python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python SCIB-binary/test_import.py
python tests/smoke.py
```

The CPU smoke test trains both tasks for one epoch on small synthetic graphs, checks checkpoint selection and reload, runs atom deletion and exports scores for the example pair. Use `python tests/smoke.py --all-variants` to check all 16 configurations. `python SCIB-binary/test_import.py` checks gradients, padding, MLP logit adjustment and deterministic binary scoring.

## Prepare the data

Obtain [MIRACLE](https://github.com/yingheng-wang/MIRACLE/tree/f0c701d505b2c365f8e4beb86286dfb35eebe697/MIRACLE/datachem) for ChChMiner and DeepDDI and [DDI-Ben](https://github.com/LARS-research/DDI-Bench/tree/dfbeeabede2dd5e40fb08669c68b0fa18fb64e72/DDI_Ben/DDI_Ben/data) for DrugBank. See [data preparation](DATA.md) for pinned revisions, checkout commands, file names and split rules. The release provides scripts and verification hashes. Third-party datasets remain with their providers. The smoke tests use synthetic inputs.

Replace the two paths below with the local repository roots.

```bash
python scripts/prepare_data.py --miracle /path/to/MIRACLE --ddi-ben /path/to/DDI-Bench
python scripts/check_splits.py
```

## Train and summarize

```bash
# Preview the 50 main runs or the complete schedule of 175 runs.
python scripts/run_paper.py --dataset all --dry-run
python scripts/run_paper.py --dataset all --variant all --dry-run

# Train one seed for each task.
python scripts/run_paper.py --dataset ChChMiner_transductive --seeds 42
python scripts/run_paper.py --dataset drugbank_cluster_S0 --seeds 42

# Train the binary MLP with LA and read its saved metrics.
python scripts/run_paper.py --dataset ChChMiner_inductive_s1 --variant mlp_bce
python scripts/run_paper.py --dataset ChChMiner_inductive_s1 --variant mlp_bce --summarize

# Preview the four DrugBank cluster-S0 rows (20 runs).
python scripts/run_paper.py --dataset drugbank_cluster_S0 --variant all --dry-run
```

The launcher starts one process at a time. Seeds 42–46 repeat training on each fixed partition with different initialization, data order and dropout. A single GPU can run all five sequentially. Use `--device cpu` to select CPU explicitly.

Each `<output>/<dataset>/<variant>/seed<N>/` contains `command.json`, `best_fold0.pt` and `metrics.json`. Output defaults to `runs/`. Choose a fresh `--output` for a new run. The launcher refuses to overwrite an existing directory. To run the complete schedule and summarize it later, use the same output path for both commands.

```bash
python scripts/run_paper.py --dataset all --variant all --output runs/paper
python scripts/run_paper.py --dataset all --variant all --output runs/paper --summarize
```

The trainers select checkpoints on the validation split and reevaluate the selected checkpoint on the test split. The binary trainer updates the checkpoint when validation AUROC or accuracy sets a new high. Interaction typing uses validation macro-F1. Summaries report the mean and sample standard deviation across seeds. The [variant definitions](scripts/paper_variants.py) map each ablation to its settings and supported splits.

As reported in Table 3, the GINE encoder uses a dropout rate of 0.3 for binary prediction and 0.1 for interaction typing. The [typing guide](SCIB-multiclass/readme.md) describes the MLP head and learning-rate schedule.

## Data and graph caching

Each task reads `datasets/<partition>/drug_smiles.csv` with columns `drug_id,smiles` and `train.csv`, `valid.csv`, `test.csv` with columns `d1,d2,type`. Binary labels are 0 or 1. DrugBank types use IDs 0–85. Preserve the input order. S1 requires at least one drug absent from training and S2 requires both.

The split audit checks counts, IDs, labels, cold-start conditions and pair overlap. In [DDI-Ben](https://github.com/LARS-research/DDI-Bench) DrugBank S0, the random and cluster partitions have 32 and 63 unordered pairs in both training and test, respectively. These pairs have different types across the two sets. The supplied rows are preserved. Check each provider's redistribution terms before sharing data or derived files.

The trainers can build molecular graphs from CSV directly. To reuse atom, bond and SMARTS motif tensors across runs, cache each task's partitions once.

```bash
python SCIB-binary/build_dataset_cache.py --all
python SCIB-multiclass/build_dataset_cache.py --all
```

Use `--data_root datasets/ChChMiner_transductive` in place of `--all` to cache just that binary partition. Cache paths are relative to the task directory. The loader checks the SMILES file, feature code, RDKit version and motif count. Use `--force` to replace an outdated cache.

## Contextual atom attribution

`python scripts/summarize_fidelity.py` recalculates AOPC from the [nine reference rows](SCIB-binary/fidelity_summary.csv) without training. For fresh deletion results and the orciprenaline–pirbuterol case, first train ChChMiner S0 with seed 42 and follow the [binary guide](SCIB-binary/README.md).
