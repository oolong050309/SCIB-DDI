# Reproduce the ten SCIB partitions

Use local copies of the two upstream benchmarks. The SCIB release includes the preparation code, [file checksums](scripts/data_manifest.json) and [aggregate results](RESULTS.md). Obtain third-party inputs from their providers under the terms that apply to your use. The links below identify the exact files used for comparison.

## 1. Get the inputs

| Task | Source | Files |
| --- | --- | --- |
| ChChMiner and DeepDDI | [MIRACLE datachem](https://github.com/yingheng-wang/MIRACLE/tree/f0c701d505b2c365f8e4beb86286dfb35eebe697/MIRACLE/datachem) | The train, valid and test CSVs for each dataset, plus `drug_list_miner.csv` and `drug_list_deep.csv` |
| DrugBank interaction typing | [DDI-Ben data](https://github.com/LARS-research/DDI-Bench/tree/dfbeeabede2dd5e40fb08669c68b0fa18fb64e72/DDI_Ben/DDI_Ben/data) | In both `drugbank_random/` and `drugbank_cluster/`, take `train.txt`, `valid_S0.txt`, `test_S0.txt`, `valid_S1.txt` and `test_S1.txt`. Also take `initial/drugbank/id2smiles.json`. |

You can use the linked directories or check out the following revisions outside the SCIB repository. With Git sparse checkout, the commands below retrieve only the paths needed for these experiments and files in their parent directories.

```bash
git clone --filter=blob:none --no-checkout https://github.com/yingheng-wang/MIRACLE.git ../MIRACLE
git -C ../MIRACLE sparse-checkout set MIRACLE/datachem
git -C ../MIRACLE checkout --detach f0c701d505b2c365f8e4beb86286dfb35eebe697
git clone --filter=blob:none --no-checkout https://github.com/LARS-research/DDI-Bench.git ../DDI-Bench
git -C ../DDI-Bench sparse-checkout set DDI_Ben/DDI_Ben/data/drugbank_random DDI_Ben/DDI_Ben/data/drugbank_cluster DDI_Ben/DDI_Ben/data/initial/drugbank
git -C ../DDI-Bench checkout --detach dfbeeabede2dd5e40fb08669c68b0fa18fb64e72
```

For DrugBank access and reuse, consult the [provider's terms](https://trust.drugbank.com/drugbank-trust-center/terms-of-use) and the conditions of your data package. Cite the original datasets and the benchmark projects you use.

## 2. Generate and verify

Run from the SCIB root with Python 3.12 and NumPy. Omit either source argument to prepare just one task. Each argument can point to the checkout root or directly to the linked data directory. The full audit expects both tasks.

```bash
python scripts/prepare_data.py --miracle ../MIRACLE --ddi-ben ../DDI-Bench
python scripts/check_splits.py
```

The script checks 19 input files against their Git object IDs. It stages and verifies all requested output tables before installing them under `SCIB-binary/datasets/` and `SCIB-multiclass/datasets/`. An existing matching CSV is reused. On a mismatch, check the source revision and move conflicting files aside before retrying. Output checksums are SHA-256 over CSV bytes with LF line endings, including the header and preserving row order.

## 3. Split rules

**Binary prediction.** Concatenate train, validation and test in that order. Resolve drug identifiers using the supplied structure table and retain the supplied positive and negative labels. Sort the two identifiers within a pair, keep its first occurrence and remove pairs with conflicting labels. This yields 31,959 ChChMiner and 310,144 DeepDDI pairs.

- S0 stratifies by label, holding out 20% for testing and then 12.5% of the remainder for validation. Both shuffles use seed 42.
- For S1 and S2, shuffle the sorted identifiers of drugs in the cleaned pairs with NumPy RandomState seed 42. Allocate the first 70% to training and the next 15% to validation, rounding both counts down. The remaining drugs form the test group.
- S1 assigns a pair to test if it contains a test drug, then assigns remaining pairs containing a validation drug to validation. All remaining pairs go to training.
- S2 retains pairs whose two drugs belong to the same group. The training set is shared with S1.

**Interaction typing.** Convert the DDI-Ben triples to CSV in their original order. Within each random or cluster partition, S0 and S1 share a training file and use separate validation and test files. Keep the original type IDs and drug order. A pair may have multiple interaction types.

**Checking results.** The audit verifies all 40 tables, checks class IDs and cold-start conditions, and reports unordered-pair overlap. Training seeds 42–46 use the same fixed partitions.
