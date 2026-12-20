# Binary DDI prediction

[Obtain the upstream inputs](../DATA.md) and run `python scripts/prepare_data.py --miracle /path/to/MIRACLE` from the repository root before training.

Run commands from the [repository root](../README.md). The six inputs are `ChChMiner` and `DeepDDI`, each with suffixes `_transductive`, `_inductive_s1` and `_inductive_s2`. The default configuration uses GINE (five layers, width 256), six motif slots, two GW and two Sinkhorn steps, four planar flow layers, β = 0.0005 and τ = 1.

```bash
python scripts/run_paper.py --dataset ChChMiner_inductive_s1 --variant all --dry-run
python scripts/run_paper.py --dataset ChChMiner_inductive_s2 --variant all --dry-run
```

## ChChMiner S1 and S2

The [ablation table](../RESULTS.md#binary-ablations) reports AUROC and F1 on these two splits. Use `--variant` with one of the names below. Remove `--dry-run` to start training.

| Variant | Change from the full model |
| --- | --- |
| `scib` | Full Motif-FGW, partner-conditioned two-sided KL, Gaussian head with logit adjustment |
| `no_alignment` | Late fusion without cross-drug alignment |
| `feature_ot` | Retain only the feature cost, multiplied by α |
| `structure_gw` | Retain only the relational cost, multiplied by 1 − α |
| `atom_attention` | Three bidirectional cross-attention layers with eight heads and dropout 0.2 |
| `all_atoms` | Assign one to valid atoms and zero to padding, keeping readout and flows |
| `single_kl` | Penalize only the first drug |
| `unconditional` | Pass a standard normal base through the prior flow without partner information |
| `zero_kl` | Set β to zero, retaining the learned mask |
| `no_flow` | Diagonal Gaussians without flow layers |
| `realnvp` | Four affine coupling layers |
| `mlp_bce` | Replace Gaussian scoring with an MLP, keeping binary cross-entropy and logit adjustment (τ = 1) |

For both cost controls α = 0.7 and ε = 0.2. The feature and structural coefficients, motif masses and iteration counts stay fixed when the other term is dropped.

### Scoring and output

Both heads use training class counts with add-one smoothing. The MLP adds `τ × log((n1 + 1) / (n0 + 1))` to its raw logit before binary cross-entropy and before computing probabilities. Validation, testing and checkpoint inference reuse the training frequencies. Run `mlp_bce` with a fresh `--output` if you have results from the earlier unadjusted variant. The summarizer checks that LA was enabled with τ = 1.

The Gaussian head uses the same class parameters at both drug positions. The common reference cancels in the difference between class scores. The trainer fits the head and the encoder jointly, with GINE dropout 0.3. The full-model summary reports accuracy, AUROC, AUPRC and F1. Positive predictions use a probability threshold of 0.5.

## Contextual atom attribution

Train `ChChMiner_transductive` with seed 42 using the default output directory. Skip the first command below if this checkpoint already exists. Use the same SCIB checkpoint before and after deleting atoms. The deletion budgets are 30%, 40% and 50%. For each drug, round the deletion count up and keep at least one atom. The random strategy uses one draw per pair and budget. Each reduced graph retains the corresponding atom features, bonds and motif memberships.

```bash
python scripts/run_paper.py --dataset ChChMiner_transductive --seeds 42
python SCIB-binary/run_explain_fidelity.py \
  --checkpoint runs/ChChMiner_transductive/scib/seed42/best_fold0.pt \
  --data_root SCIB-binary/datasets/ChChMiner_transductive \
  --split test --seed 42 --out-dir runs/deletion
python scripts/summarize_fidelity.py runs/deletion/fidelity_summary.csv
```

[The reference summary](fidelity_summary.csv) contains the nine reported strategy–budget combinations over 6,392 pairs. For each row the summary gives AUROC before and after deletion, the AUROC drop and the mean drop in true-class confidence.

### Figure 5

After training the default ChChMiner transductive model with seed 42, run the following command from the repository root.

```bash
python SCIB-binary/run_explain_fidelity.py --case-only
```

The script checks that orciprenaline (DB00816) and pirbuterol (DB01291) occur in the test set in that order. It writes the contextual mask probabilities to `runs/deletion/case_scores.csv`. Atom indices start at zero and follow the RDKit parsing order of each input SMILES. Use `--checkpoint` if you saved this checkpoint in another directory.

### Checkpoint loading

The Gaussian predictor is part of `SCIBLoss`. Use `components.load_model_and_criterion` to restore both state dictionaries. In evaluation mode, `criterion.predict_logits(model(g1, g2))` gives the binary log odds without labels. The mask threshold is strictly greater than 0.5 and the posterior flow receives the base Gaussian mean.
