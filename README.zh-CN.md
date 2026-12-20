# SCIB 复现说明

[English](README.md) · [论文结果](RESULTS.md) · [二分类](SCIB-binary/README.md) · [多分类](SCIB-multiclass/readme.md)

SCIB 先对齐两种药物的官能团，再结合伙伴信息选择原子，并对两侧表示施加条件 KL 约束。二分类判断两种药物是否相互作用，多分类对 86 种候选相互作用类型评分。

仓库提供 SCIB 主实验、正文消融表中的对照、原子删除实验和案例分析。其他论文的基线模型由各自的实现提供。

| 实验 | 数据划分 | 每个划分的配置数 | 五个种子的训练次数 |
| --- | --- | ---: | ---: |
| 二分类主实验 | ChChMiner 和 DeepDDI 的 S0、S1、S2 | 1 | 30 |
| 多分类主实验 | DrugBank 随机和聚类划分的 S0、S1 | 1 | 20 |
| 二分类消融对照 | ChChMiner S1、S2 | 11 | 110 |
| 多分类消融对照 | DrugBank 聚类 S0 | 3 | 15 |

表 6 的二分类 12 行、多分类 4 行均含各自的完整模型。完整训练计划会复用主实验中的完整模型结果。各行对应的参数和适用划分见[配置定义](scripts/paper_variants.py)。

- **表 6(a)** 的高斯预测头和 `mlp_bce` 均采用二元交叉熵。训练和评估均启用 logit 调整（LA，τ = 1），类别频率仅由训练集估计。
- **表 6(b)** 的四组配置均采用伙伴条件先验和无类别权重的交叉熵。相对完整模型 `scib`，`shared_partner` 改用共享掩码，`per_type_mlp` 改用按类别评分的 MLP，`no_la` 仅关闭 LA。详见[多分类配置表](SCIB-multiclass/readme.md#cluster-s0-ablations)。

## 安装与检查

在仓库根目录使用 Python 3.12。Linux 上使用 CUDA 12.8 时，可先按[英文说明](README.md)安装对应的 PyTorch。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python SCIB-binary/test_import.py
python tests/smoke.py --all-variants
```

## 准备数据

二分类使用 [MIRACLE](https://github.com/yingheng-wang/MIRACLE/tree/f0c701d505b2c365f8e4beb86286dfb35eebe697/MIRACLE/datachem) 的 ChChMiner 和 DeepDDI 数据。多分类沿用 [DDI-Ben](https://github.com/LARS-research/DDI-Bench/tree/dfbeeabede2dd5e40fb08669c68b0fa18fb64e72/DDI_Ben/DDI_Ben/data) 的 DrugBank 划分。请按提供方的许可获取输入文件。仓库提供生成脚本和校验值，第三方数据由原提供方分发。上面的小样本测试使用合成数据。

[数据准备说明](DATA.md)列出了固定版本、下载命令、文件名和划分规则。将下列路径替换为本地仓库根目录。脚本会核对 19 个输入文件，生成并校验 40 个 CSV。已有文件不一致时，脚本会停止并保留原文件。

```bash
python scripts/prepare_data.py --miracle /path/to/MIRACLE --ddi-ben /path/to/DDI-Bench
python scripts/check_splits.py
```

划分检查会核对 10 套数据的样本数、药物 ID、标签、冷启动条件和跨集合重合。DrugBank S0 的随机划分和聚类划分分别有 32 对和 63 对无序药物对同时出现在训练集与测试集，所对应的类型不同。仓库沿用 [DDI-Ben](https://github.com/LARS-research/DDI-Bench) 的数据划分。共享数据前请核对各数据提供方的授权范围。

小样本测试使用 CPU 和临时合成数据，每种配置训练一轮，并检查模型保存、加载、原子删除和案例分数导出。论文报告的数值另见[结果表](RESULTS.md)。

## 训练与汇总

```bash
# 预览主实验和完整实验，均不启动训练
python scripts/run_paper.py --dataset all --dry-run
python scripts/run_paper.py --dataset all --variant all --dry-run

# 两项任务各训练一次
python scripts/run_paper.py --dataset ChChMiner_transductive --seeds 42
python scripts/run_paper.py --dataset drugbank_cluster_S0 --seeds 42

# 训练启用 LA 的二分类 MLP，再读取结果
python scripts/run_paper.py --dataset ChChMiner_inductive_s1 --variant mlp_bce
python scripts/run_paper.py --dataset ChChMiner_inductive_s1 --variant mlp_bce --summarize

# 预览表 6(b) 的四组配置（共 20 次训练）
python scripts/run_paper.py --dataset drugbank_cluster_S0 --variant all --dry-run
```

默认用 42、43、44、45、46 五个随机种子在同一数据划分上独立训练，改变参数初始化、数据顺序和 dropout。单张 GPU 可以顺序完成这五次训练。只跑一次可用 `--seeds 42`。

- `--dataset all` 对应 50 次主实验，加入 `--variant all` 后共 175 次训练。去掉 `--dry-run` 即开始执行。
- 如需重新运行 `mlp_bce`，请使用新的 `--output` 目录。汇总时会检查 LA 设置，避免混入旧版未启用 LA 的结果。
- 默认结果目录为 `runs/<划分>/<配置>/seed<种子>/`，保存命令、检查点和指标。新一轮训练请用 `--output` 指定新目录。汇总时保持相同参数并加上 `--summarize`，得到均值和样本标准差。
- 二分类在验证集 AUROC 或准确率刷新最佳值时更新检查点，多分类依据验证集宏 F1 选择检查点。
- 如论文表 3 所示，GINE 编码器在二分类和多分类任务中的 dropout 率分别为 0.3 和 0.1。MLP 预测头的 dropout 率及学习率调度设置见[多分类说明](SCIB-multiclass/readme.md)。
- 默认直接读取 CSV。重复训练可分别执行 `python SCIB-binary/build_dataset_cache.py --all` 和 `python SCIB-multiclass/build_dataset_cache.py --all` 缓存分子图。更新缓存使用 `--force`。

## 原子归因

运行 `python scripts/summarize_fidelity.py` 可从[汇总表](SCIB-binary/fidelity_summary.csv)重算删除 30%、40%、50% 原子时的 AOPC。重新进行删除实验或导出图 5 的案例分数，需先在 ChChMiner 直推式划分上用种子 42 训练完整模型，具体命令见[二分类说明](SCIB-binary/README.md)。
