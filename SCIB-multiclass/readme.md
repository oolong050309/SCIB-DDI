# DrugBank interaction typing

[Obtain the upstream inputs](../DATA.md) and run `python scripts/prepare_data.py --ddi-ben /path/to/DDI-Bench` from the repository root before training.

Use the [root setup](../README.md) and run from the repository root. The four partitions are `drugbank_cluster_S0`, `drugbank_cluster_S1`, `drugbank_random_S0` and `drugbank_random_S1`. The model scores all 86 candidate classes, including classes missing from a training split. Preserve input drug order.

```bash
python scripts/run_paper.py --dataset drugbank_cluster_S0 --variant all --dry-run
python scripts/run_paper.py --dataset drugbank_random_S1 --seeds 42
```

## Cluster S0 ablations

The [ablation table](../RESULTS.md#multiclass-ablations) reports macro-AUPRC and macro-F1 for these seven rows. Pass the variant name to `--variant`. Use `--dry-run` to preview the commands.

| Variant | Head | Mask | Prior inputs | Loss | τ |
| --- | --- | --- | --- | --- | --- |
| `scib` | Gaussian | Per type | Partner | CE | 1 |
| `shared_partner` | Gaussian | Shared | Partner | CE | 1 |
| `shared_class` | Gaussian | Shared | Partner and class | CE | 0 |
| `shared_ce` | MLP | Shared | Partner and class | CE | 0 |
| `shared_focal` | MLP | Shared | Partner and class | Focal | 0 |
| `shared_cb_focal` | MLP | Shared | Partner and class | Class-balanced focal | 0 |
| `per_type_mlp` | MLP | Per type | Partner | CE | 1 |

SCIB uses five GINE layers of width 128, six motif slots, four GW and four Sinkhorn steps, α = 0.5, ε = 0.2, four planar flows and β = 0.0001. The partner prior receives the other drug's pre-alignment representation. A shared mask uses the same selected atoms across candidate types. In the class-conditioned controls, the labeled type enters only the prior for the compression penalty. Prediction scores all 86 candidates.

All seven configurations use the same FGW entropy coefficient (ε = 0.2). The three shared-mask MLPs use label smoothing of 0.05. The CE control uses γ = 0 and unit class weights. Both focal losses use γ = 2, and the class-balanced variant uses β_CB = 0.99. The matched per-type MLP uses γ = 0, no smoothing and logit adjustment. For candidate c it takes output c from the 86-way layer.

## Training and output

All seven presets use Adam with cosine annealing. The trainer selects the checkpoint with the highest validation macro-F1. Early stopping is checked from epoch 50 onward.

The GINE encoder uses a dropout rate of 0.1 for interaction typing (Table 3). In the ablations, the shared-mask MLP head uses a dropout rate of 0.2 and the per-type MLP head uses 0.1.

`metrics.json` reports accuracy as `acc`, the mean of one-vs-rest average precision over classes present in the evaluation labels as `ap_macro`, and macro-F1 as `macro_f1`.
