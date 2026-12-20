# Reported SCIB results

These are manuscript values over five training seeds on fixed partitions. Each cell gives the mean ± sample standard deviation. The small CPU tests exercise the code paths separately.

## Binary DDI prediction

| Dataset | Split | Accuracy | AUROC | AUPRC | F1 |
| --- | --- | --- | --- | --- | --- |
| ChChMiner | S0 | 0.9575 ± 0.0027 | 0.9928 ± 0.0006 | 0.9962 ± 0.0003 | 0.9667 ± 0.0022 |
| ChChMiner | S1 | 0.7801 ± 0.0090 | 0.8301 ± 0.0127 | 0.8761 ± 0.0129 | 0.8354 ± 0.0082 |
| ChChMiner | S2 | 0.6770 ± 0.0157 | 0.6680 ± 0.0243 | 0.7269 ± 0.0277 | 0.7612 ± 0.0183 |
| DeepDDI | S0 | 0.9755 ± 0.0007 | 0.9957 ± 0.0001 | 0.9969 ± 0.0001 | 0.9803 ± 0.0006 |
| DeepDDI | S1 | 0.7414 ± 0.0056 | 0.8228 ± 0.0048 | 0.8727 ± 0.0055 | 0.7719 ± 0.0096 |
| DeepDDI | S2 | 0.6816 ± 0.0110 | 0.7332 ± 0.0119 | 0.7759 ± 0.0188 | 0.7313 ± 0.0195 |

## DrugBank interaction typing

| Partition | Split | Accuracy | AUPRC | Macro-F1 |
| --- | --- | --- | --- | --- |
| Cluster | S0 | 0.9631 ± 0.0030 | 0.9648 ± 0.0011 | 0.9277 ± 0.0046 |
| Cluster | S1 | 0.4809 ± 0.0093 | 0.4009 ± 0.0185 | 0.2895 ± 0.0114 |
| Random | S0 | 0.9619 ± 0.0014 | 0.9712 ± 0.0023 | 0.9358 ± 0.0089 |
| Random | S1 | 0.6812 ± 0.0060 | 0.6612 ± 0.0144 | 0.5666 ± 0.0069 |

## Binary ablations

ChChMiner cold-start results in Table 6(a) order. Both `mlp_bce` and `scib` use logit adjustment (τ = 1). The [binary guide](SCIB-binary/README.md) describes each intervention.

| Variant | S1 AUROC | S1 F1 | S2 AUROC | S2 F1 |
| --- | --- | --- | --- | --- |
| `no_alignment` | 0.7799 ± 0.0052 | 0.7947 ± 0.0154 | 0.6216 ± 0.0495 | 0.6980 ± 0.0625 |
| `feature_ot` | 0.8196 ± 0.0127 | 0.8238 ± 0.0071 | 0.6564 ± 0.0550 | 0.7464 ± 0.0447 |
| `structure_gw` | 0.8253 ± 0.0118 | 0.8287 ± 0.0111 | 0.6583 ± 0.0318 | 0.7493 ± 0.0240 |
| `atom_attention` | 0.8101 ± 0.0246 | 0.8226 ± 0.0192 | 0.6534 ± 0.0317 | 0.7175 ± 0.0709 |
| `all_atoms` | 0.8264 ± 0.0155 | 0.8315 ± 0.0055 | 0.6000 ± 0.0605 | 0.7521 ± 0.0264 |
| `single_kl` | 0.8183 ± 0.0125 | 0.8280 ± 0.0060 | 0.6460 ± 0.0335 | 0.6936 ± 0.0986 |
| `unconditional` | 0.8199 ± 0.0132 | 0.8338 ± 0.0120 | 0.6306 ± 0.0493 | 0.7555 ± 0.0082 |
| `zero_kl` | 0.8018 ± 0.0295 | 0.8277 ± 0.0117 | 0.6654 ± 0.0223 | 0.7290 ± 0.1133 |
| `no_flow` | 0.8196 ± 0.0142 | 0.8345 ± 0.0088 | 0.6576 ± 0.0380 | 0.7391 ± 0.0452 |
| `realnvp` | 0.8068 ± 0.0125 | 0.8287 ± 0.0046 | 0.6176 ± 0.0558 | 0.7238 ± 0.0440 |
| `mlp_bce` | 0.7974 ± 0.0168 | 0.8132 ± 0.0034 | 0.6510 ± 0.0545 | 0.7479 ± 0.0226 |
| `scib` | 0.8301 ± 0.0127 | 0.8354 ± 0.0082 | 0.6680 ± 0.0243 | 0.7612 ± 0.0183 |

## Multiclass ablations

DrugBank cluster S0 results in Table 6(b) order. All four rows use a partner-only prior and cross-entropy. The [typing guide](SCIB-multiclass/readme.md) gives the training settings.

| Variant | Head | Mask | LA | Macro-AUPRC | Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| `shared_partner` | Gaussian | Shared | On | 0.9604 ± 0.0055 | 0.9226 ± 0.0076 |
| `per_type_mlp` | MLP | Per type | On | 0.9610 ± 0.0016 | 0.9249 ± 0.0075 |
| `no_la` | Gaussian | Per type | Off | 0.9572 ± 0.0078 | 0.9219 ± 0.0166 |
| `scib` | Gaussian | Per type | On | 0.9648 ± 0.0011 | 0.9277 ± 0.0046 |

## ChChMiner deletion fidelity

AOPC is the normalized trapezoidal integral of metric drops at 30%, 40% and 50% deletion, with weights ¼, ½ and ¼. The SCIB checkpoint scores the original and perturbed graphs for 6,392 test pairs.

| Drop | Highest ranked | Random | Lowest ranked |
| --- | --- | --- | --- |
| AUROC | 0.333091 | 0.270621 | 0.235627 |
| True-class confidence | 0.295254 | 0.239911 | 0.221573 |

Recalculate with `python scripts/summarize_fidelity.py` using the [nine aggregate rows](SCIB-binary/fidelity_summary.csv).
