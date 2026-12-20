# DrugBank interaction typing

[Obtain the upstream inputs](../DATA.md) and run `python scripts/prepare_data.py --ddi-ben /path/to/DDI-Bench` from the repository root before training.

Use the [root setup](../README.md) and run from the repository root. The four partitions are `drugbank_cluster_S0`, `drugbank_cluster_S1`, `drugbank_random_S0` and `drugbank_random_S1`. The model scores all 86 candidate classes, including classes missing from a training split. Preserve input drug order.

```bash
python scripts/run_paper.py --dataset drugbank_cluster_S0 --variant all --dry-run
python scripts/run_paper.py --dataset drugbank_random_S1 --seeds 42
```

## Cluster S0 ablations

The [results for Table 6(b)](../RESULTS.md#multiclass-ablations) report macro-AUPRC and macro-F1. Pass one of the four names below to `--variant`, or use `--variant all` for all four rows and five seeds per row.

| Variant | Head | Mask | Logit adjustment (LA) |
| --- | --- | --- | --- |
| `shared_partner` | Gaussian | Shared | On |
| `per_type_mlp` | MLP | Per type | On |
| `no_la` | Gaussian | Per type | Off |
| `scib` | Gaussian | Per type | On |

All four rows use the partner's pre-alignment representation as the only input to the prior and optimize unweighted cross-entropy without label smoothing. The shared mask selects the same atoms across all candidate types. The per-type mask lets each candidate select different atoms from the same pair.

With LA enabled, each class score receives `τ × log(max(π_c, 1e-8))` with τ = 1 and π_c estimated on the training split. The same scores enter the training loss and evaluation metrics. `no_la` uses the unadjusted Gaussian scores with per-type masks.

For inference, restore both `model_state_dict` and `criterion_state_dict`, set both modules to evaluation mode and use `criterion.predict_scores(model(g1, g2))`. The criterion applies the selected head and LA setting without requiring labels.

For candidate type c, the MLP concatenates the two candidate-specific codes and takes output c from an 86-way linear layer. Its two hidden layers have 128 and 64 units with ReLU activations. The first uses layer normalization and dropout of 0.1.

## Training and output

All four variants use five GINE layers of width 128 with dropout 0.1, six motif slots, four GW and four Sinkhorn steps, α = 0.5, ε = 0.2, four planar flows and β = 0.0001.

We use Adam with cosine annealing. The trainer selects the checkpoint with the highest validation macro-F1. Early stopping is checked from epoch 50 onward.

The trainer clips the combined gradient norm of the model parameters to 5.0. This includes the MLP head. The Gaussian head belongs to the loss module, so Adam updates its parameters without gradient clipping.

`metrics.json` reports accuracy as `acc`, the mean of one-vs-rest average precision over classes present in the evaluation labels as `ap_macro`, and macro-F1 as `macro_f1`.
