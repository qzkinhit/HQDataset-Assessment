# HQD-Bench

**面向任务的异构数据集数据质量测评基准**

HQD-Bench 检验数据集的质量得分能否预测它在下游任务上的效用。基准按所需证据层级编码了 10 项数据质量标准中的 402 个要求条款，并给出 11 组共 54 个公开数据集（约 $3.39\times 10^8$ 条记录，覆盖六种模态）的候选版本、静态质量得分和 46304 次模型训练的运行记录。静态得分、错误检测器、语料筛选方法或版本选择规则因此都可以在同一批数据上与任务结果对照评测，无需重新训练。

本基准对应论文《面向任务的异构数据集数据质量测评：综述与基准》（*Task-Oriented Data Quality Assessment of Heterogeneous Datasets: A Survey and Benchmark*）。论文按五个测评层级梳理标准与测评方法，主要发现见下文。英文版见 [README.md](README.md)。

<p align="center"><img src="docs/assets/hqd_bench_overview.png" width="860" alt="HQD-Bench 的应用背景、基本概念与测评层级"></p>

## 一览

| 项目 | 规模 |
|---|---|
| 数据集 | 11 组共 54 个公开数据集，约 $3.39\times 10^8$ 条记录 |
| 模态 | 关系表、工业时间序列、图像、文本、图文对和音频 |
| 研究问题 | RQ1 到 RQ6 共六个，见[评测任务](#评测任务) |
| 运行 | 46304 次模型训练（每个配置计一次），结果文件记录的运行时间约 770 小时，在 64 核 CPU 服务器和 A6000 GPU 上完成 |
| 标准 | 10 项标准的 402 个要求条款，按证据层级做了两轮独立编码 |
| 文献 | 在 Semantic Scholar 上用 22 组检索式检索 2010 年至 2026 年 11 月的文献，命中 52213 篇，按被引次数取回并去重后 21835 篇，见 [docs/literature_search.md](docs/literature_search.md) |
| 下载数据 | 除 `data/` 中的文件外，`scripts/download_data.sh` 从官方来源下载 147 个文件，共约 17 GiB |
| 测评做法 | 论文五类方法中的 66 种具体做法 |
| 代码 | 测评脚本和软件包 `hqd_assess` 共约 7200 行 Python 代码，165 项测试 |

| 数据集分组 | 数据集数 | 记录数 |
|---|---:|---:|
| 带基准错误的表格 | 11 | 299,122 |
| 带真实错误的表格 | 13 | 589,415 |
| 图像标签 | 2 | 120,000 |
| 大模型语料 | 2 | 1,564,345 |
| 多模态数据 | 2 | 530,671 |
| 合成数据 | 3 | 350,000 |
| 动态数据 | 1 | 259,287,888 |
| 评测协议 | 6 | 15,971,700 |
| 评测数据泄露 | 3 | 24,000 |
| 测试集标签 | 10 | 60,585,386 |
| 检测器估计 | 1 | 5,000 |
| 合计 | 54 | 339,327,527 |

对整张表做静态扫描时计入该表的全部记录。`analysis/big_tables.py` 从结果文件计算每个数据集的记录数。

## 评测任务

每个研究问题固定数据、候选版本或评测协议以及下游任务，对照静态检查给出的结论和任务实际表现。

| 问题 | 检验内容 | 数据 | 主要指标 | 脚本 |
|---|---|---|---|---|
| RQ1 | 静态得分的缺口能否预测完全修复的增益，部分修复曲线在不同模型间有何差异，用 $n$ 条验证记录做任务测试比静态规则多得多少 | 11 张带基准错误的表 | 各候选版本的任务得分，相对静态规则的增益 | `study/run_real_tables.py`，`study/run_tables_fine.py`，`study/run_decision.py`，`study/run_decision_fine.py` |
| RQ2 | 完全修复与完全删除、与随机删除同样多记录相比如何，同一操作的效果是否随模型变号，多种错误类型的修复能否相加 | 同一批表，13 张带真实错误的 CleanML 表，CIFAR-10N 和 CIFAR-100N | 配对增益，修正重抽样 t 检验与 Benjamini-Yekutieli 校正 | `study/run_real_tables.py`，`study/run_random_delete.py`，`native/run_cleanml.py`，`study/run_vision.py` |
| RQ3 | 划分规则、窗口长度和故障起点标注会让模型应用维度的 90 分判定变化多少，增加独立运行与增加运行内记录相比哪个更有效 | 经典 TEP，Rieth TEP | 各协议下的 Macro-F1 | `case_tep/run_case.py`，`case_tep/run_windows.py`，`big/run_rieth.py`，`big/run_rieth_models.py` |
| RQ4 | 记录级得分或同分布测试集能否发现覆盖收窄和分布偏移，其影响与泄漏和测试标签错误相比如何，72 个月的记录流上状态变化和数据规模如何改变规则筛选的效果 | CIFAR-100 超类，WILDS，CIFAR-10.1，ciFAIR，Northcutt 等人的十个测试集，纽约出租车记录 | 已见类与未见类的准确率，同分布与偏移后的得分，按训练月份的 $R^2$ | `study/run_vision.py`，`native/run_camelyon.py`，`native/run_civilcomments.py`，`study/fair.py`，`native/label_errors.py`，`big/run_taxi.py` |
| RQ5 | 困惑度、规则、去重和语言模型筛选在不同模型规模和参考语料下能否保持排序，图文对上的筛选效果如何，保真度指标是否跟随合成图像的任务得分 | C4，DCLM，DataComp，MIRFLICKR-25000，COCO，EDM，DDPM，CIFAKE | 相对随机选择的留出损失，Recall@5，CIFAR-10 与 CIFAR-10.1 上的准确率 | `corpus/run_corpus.py`，`native/run_datacomp.py`，`native/run_mirflickr.py`，`study/run_synth.py`，`native/fidelity.py` |
| RQ6 | 基于检测器的估计量离真实错误率多近，95% 区间多常覆盖真值，相似度阈值能否估计匹配比例，语言模型能否修复表格或核查标签 | 11 张带基准错误的表，COCO，20 News，IMDB | 平均绝对误差与区间覆盖率，单元格 F1 与任务增益 | `study/run_detectors.py`，`study/run_multimodal.py`，`llm/` |

要求条款核查对 `data/requirements/items.jsonl` 中的 402 个条款编码两个层级，即条款所需的证据层级和其输入给出的层级，`analysis/requirement_levels.py` 汇总结果。

## 主要发现

| | 常见预设 | HQD-Bench 上的发现 | 测评准则 |
|---|---|---|---|
| F1 | 静态得分越高，版本越好 | 跨表看，得分缺口不能稳定地预测修复增益（分类 $\rho=0.43$，回归 $-0.80$）。在 Sensor 与 KDD 上，静态得分最高的版本比原始数据低 0.02 以上。静态规则损失超过 0.05 的少数组合占去其 Macro-F1 遗憾的 83% 和 $R^2$ 遗憾的 66% | 先用得分筛掉明显缺陷，在错误可能破坏任务所需关系时做小规模任务测试 |
| F2 | 删除脏元组没有风险，各项修复的效果可以相加 | 删除全部脏元组在 Bike 与 Soccer 上显著不如随机删除同样多的元组，在 Bike 上删除后 2 月到 7 月一条元组也不剩。树模型上 2 个显著交互都为负，4 个显著为正的交互都在其他模型上 | 删除前比较保留数据与全表，版本结论写明模型类别 |
| F3 | 划分方式不影响结论，规模按记录数计 | 仅划分单位就决定模型应用得分能否达到 90 分，并让 5 类模型中的 4 类偏好最长的窗口。按患者留出时，Camelyon17 的准确率从随机划分图像块时的 0.987 降到 0.924。整体留出球员时，原始 Soccer 表的 Macro-F1 从 0.980 降到 0.501，完全修复的增益随之从 2.0 个百分点升到 16.9 个百分点，静态规则在 Flights、Hospitals 和 Soccer 上都不低于任务测试。每类 480 条记录从 5 次而非 1 次运行中等量抽取时，GB 的增益是在 480 次运行上把每类记录增至 16 倍所得增益的 1.6 倍 | 评分前固定划分、标注起点和独立单元 |
| F4 | 留出测试集能暴露数据缺陷，更新或更多的数据更好 | 在未覆盖或偏移的数据上得分下降 0.080 到 0.686，记录级静态得分仍在 99 以上。状态匹配的 1 万条出租车记录胜过 80 万条偏移记录 | 测试未见子群与偏移数据，结论附有效期，漂移告警后再次测试 |
| F5 | 困惑度越低、语言模型评分越高、样本越密集，数据越好 | 困惑度最低与评分最高的 C4 子集在 C4 上输给随机选择，在 Wikipedia 上胜出，8 个模型规模全部如此。DDPM 图像的密度是真实图像的 1.4 倍，训练出的模型却不如 EDM 图像 | 给出代理指标时写明参考语料，合成数据看召回与覆盖 |
| F6 | 强的检测器或语言模型可以测量错误率 | 基于检测器的估计可以很准，区间却可能失效。检测器越强，区间覆盖率越低（$\rho=-0.49$）。语言模型修复的单元格 F1 与任务增益没有秩相关（$\rho=0.06$） | 把检测器的标记用作抽样分层，抽样核查语言模型的修改 |
| F7 | 打分式标准和完整的文档能保证测评严谨 | 402 个条款中 84.1% 只读取声明或逐条核对，94 个打分项都没有规定抽样方案 | 打分项规定抽样方案，文档与数据核对，安全项一票否决 |

## 版本选择规则排行

RQ1 的表格任务是在脏表的候选版本中选一个用于训练。`results/results_decision_fine.jsonl` 记录了每组最多 15 个候选版本的测试得分，包括原始表、修复 25% 到 100% 的脏记录、按列修复、按错误类型修复、修复标签，以及删除 25% 到 100% 的脏记录。550 组覆盖 11 张表、5 类模型和 10 个随机种子，共 8100 次运行。规则在每组中选一个版本，得分是相对原始表的平均测试增益，分类按 Macro-F1、回归按 $R^2$ 计，单位为百分点。

| 规则 | 读取的信息 | 分类 | 回归 |
|---|---|---:|---:|
| 静态规则 | 各版本的错误率 | 1.28 | 17.37 |
| 修复一半脏记录，即示例 `my_rule` | 不读取 | 0.31 | 7.04 |
| 任务测试，$n=25$ | 25 条记录上的验证得分 | 2.47 | 17.46 |
| 任务测试，$n=100$ | 100 条记录上的验证得分 | 3.01 | 18.26 |
| 任务测试，$n=400$ | 400 条记录上的验证得分 | 3.21 | 18.76 |
| 任务测试，$n=800$ | 800 条记录上的验证得分 | 3.25 | 18.75 |
| 事后最优 | 测试得分，作为上界参照 | 3.91 | 19.05 |

`python examples/evaluate_rule.py` 输出此表。新增规则时修改该文件中的 `my_rule`。

## 快速上手

```bash
pip install -r requirements.txt
python examples/evaluate_rule.py                     # 在已记录的运行上给版本选择规则排行
python examples/tep_assessment.py                    # 静态扫描、标签检查、划分检查和质量声明
python examples/table_claims.py --table hospitals    # 错误率、核查、校准、版本选择和判定
python analysis/print_tables.py                      # 各数据集的主要结果
pytest
```

示例和测试使用仓库内的数据。

## 评测新方法

HQD-Bench 保存了每个候选版本的测试得分和每张带基准错误的表的干净版本，因此两类方法无需训练模型即可评测。

**版本选择规则和静态得分。** 规则接收一组候选版本，形式是从 `(action, share)` 到运行记录的字典，记录包含错误率 `rate_missing`、`rate_domain`、`rate_value` 和 `rate_label`，训练规模 `n_train` 以及按样本量记录的验证得分 `val`。评测器从传给规则的副本中移除 `test` 和完整测试集得分 `score`，因此规则看不到测试结果，规则返回用于训练的版本键。静态质量得分写成选得分最好版本的规则即可评测。

**错误检测器和错误率估计量。** `study/run_detectors.py` 的 `detect` 阶段写出 `flags/<table>.npz`，其中有形状为 `(N, m)` 的真实单元格错误 `E`、形状为 `(N,)` 的标签错误 `yE`，以及布尔掩码 `D1`、`D2_iqr`、`D2_3sd`、`D3`、`D4` 和 `D5`。`m` 为不含标签列的特征列数，`D4` 的形状为 `(N,)`，其余掩码的形状为 `(N, m)`，新检测器以这两种形状之一的布尔掩码按新键名加入该文件。`measure` 阶段读取除 `E` 和 `yE` 外的每个键，若 `flags/<table>.raha.npz` 存在还读取其中的 `D6`，用 `(N, m)` 掩码计算单元格估计，并用 `any(axis=1)` 合并这些掩码后与 `(N,)` 掩码一起计算记录估计。当 `yE` 包含错误时，该阶段还评测包含特征错误或标签错误的记录。它用直接估计、Rogan-Gladen、分层、合并和后分层估计量对照真实错误率评分，与论文中的六个无监督掩码并列。`check` 阶段核验估计量和已存检测结果。

```bash
DIR=downloads
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage detect
# 把新检测器的掩码加入 $DIR/detectors/flags/<table>.npz
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage measure
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage check
```

新的清洗方法、筛选方法或生成器作为某组测评的新候选版本加入，由该组的任务脚本评分，见[复现论文](#复现论文)。

## 测评层级

论文第 II 节把一条关于数据集的质量结论写成六元组，依次为测评对象、质量维度、度量、带不确定性的估计值、测评层级和使用条件。测评层级记录结论的获得方式，论文按这五个层级梳理标准和方法。

| 层级 | 名称 | 做法 |
|---|---|---|
| L1 | 声明 | 提供方在文档中陈述 |
| L2 | 比对 | 把陈述或规则与数据本身、日志和血缘逐项对照 |
| L3 | 测量 | 按明确定义的估计量计算指标，并给出不确定性 |
| L4 | 任务 | 用数据集训练指定模型，在留出数据上测量任务效用 |
| L5 | 干预 | 只改变数据的某一方面，其他条件不变，比较下游结果 |

贯穿全文的例子是经典 Tennessee Eastman 故障诊断基准。它没有缺失值，重复记录极少，按记录统计的得分接近满分。在同一批文件上，同一个随机森林的 Macro-F1 在训练规模相同、测试行相同时仅因划分方式就相差 0.172，随机划分窗口时每个测试窗口都与训练窗口共享记录，按文件名标注时每个故障测试文件有 16.7% 的记录标错。

[docs/framework_zh.md](docs/framework_zh.md) 汇总论文中的定义，并将 `hqd_assess` 的核心函数串联为六阶段实操流程（算法 1 到算法 6）。

## 软件包 `hqd_assess`

软件包只含纯函数，不访问文件和网络，依赖 NumPy 和 SciPy。在仓库根目录运行下面的代码，也可以用 `pip install .` 安装。

| 模块 | 内容 |
|---|---|
| `claim` | `QualityClaim`、`Estimate`、`UsageContext`、`DatasetVersion`、`AssessmentLevel`、`minimum_level`、`task_gain` |
| `scoring` | GB/T 48562-2026 的得分、`SUB_INDICATORS`、单项下限、模型适配性 |
| `sampling` | 样本量、Wilson 和 Jeffreys 区间、`rogan_gladen`、`calibrate_error_rate`（算法 1） |
| `split_check` | 分组和窗口重叠、`check_split_independence`（算法 2） |
| `selection` | `select_version`（算法 3）、`static_rule`、`hindsight_best`、`replay_rules` |
| `interaction` | `interaction_test`（算法 4）、`paired_flags`、`additivity_counterexample` |
| `judge` | `judge`（算法 5） |
| `renewal` | `renew`（算法 6）、`stages_to_redo`、`violation_trigger`、`trigger_counts` |

```python
from hqd_assess import (AssessmentLevel, Estimate, QualityClaim, Requirement, UsageContext, judge, minimum_observed_rate,
                        model_application_score, model_fit_value, proportion_sample_size, single_item_floor,
                        wilson_interval)

print(proportion_sample_size(0.9, 0.02))                    # 半宽 2 个百分点需要 865 条记录
print(single_item_floor(8), single_item_floor(4))           # 90 分时单项下限为 0.2 和 0.6
print(minimum_observed_rate(0.96, 4000))                    # 观测合格率 0.96625 时下界达到 96%
print(model_application_score(model_fit_value(0.697, 0.8))) # 87.9 分，低于通过线

usage = UsageContext("fault diagnosis", "Macro-F1", "split by run", ("random forest",), "base mode")
low, high = wilson_interval(3865, 4000)
safety = QualityClaim("TEP test set", "safety conformity", "share of safe records", Estimate(3865 / 4000, low, high, "Wilson"),
                      AssessmentLevel.L3, usage)
fit = QualityClaim("TEP test set", "model fit", "Macro-F1 by run", Estimate(0.636), AssessmentLevel.L4, usage)
verdict = judge([Requirement(safety, AssessmentLevel.L3, 0.96)], [Requirement(fit, AssessmentLevel.L4, 0.80)])
print(verdict.passed, verdict.records[0].below_threshold)   # False True
print(fit)
```

## 数据集

[docs/datasets.md](docs/datasets.md) 为每个数据集列出官方来源、来源声明的许可、用途和下载命令。带基准错误的表格和 44 个经典 TEP 文件在 `data/`，只有 Mercedes 的两个 CSV 文件因 Kaggle 竞赛规则不能再分发而未包含，从 REIN 基准取得后存为 `data/tables/mercedes/dirty_index.csv` 和 `clean_index.csv` 即可像其他表一样读取，没有它们时测试也全部通过。ciFAIR 清单和测试集标签错误的评审投票也在 `data/` 中。`scripts/download_data.sh DIR` 从公开地址把其余数据集下载到 `DIR`，`scripts/download_data.sh DIR rieth taxi` 可以只下载其中几个。脚本中的全部链接已于 2026 年 11 月 7 日逐个测试可用。

| 分组 | 数据集 |
|---|---|
| 基准自带错误的表，来自 [REIN](https://github.com/mohamedyd/rein-benchmark) 和 UniClean | [Adult](https://archive.ics.uci.edu/dataset/2/adult)，[Beers](https://www.kaggle.com/datasets/nickhould/craft-cans)，[Breast Cancer](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original)，[Flights](http://lunadong.com/fusionDataSets.htm)，[Hospitals](https://github.com/BigDaMa/raha)，[SmartFactory](https://www.kaggle.com/datasets/inIT-OWL/high-storage-system-data-for-energy-optimization)，[Soccer](https://db.unibas.it/projects/bart/)，[Bike](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)，[Mercedes](https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/data)，[NASA](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise)，[Soil Moisture](https://github.com/felixriese/hyperspectral-soilmoisture-dataset) |
| 带真实错误的表，来自 [CleanML](https://github.com/chu-data-lab/CleanML) | Airbnb，Citation，Company，Credit，EEG，KDD，Marketing，Movie，Restaurant，Sensor，Titanic，University，USCensus |
| 图像标签 | [CIFAR-10N，CIFAR-100N](https://github.com/UCSC-REAL/cifar-10-100n)，图像来自 [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html) |
| 大模型语料 | [C4](https://huggingface.co/datasets/allenai/c4)，[DCLM 语料池](https://huggingface.co/datasets/mlfoundations/dclm-pool-1b-1x)，[DCLM 基线](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0)，作为参照的 [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia)，由 [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 等 5 个来源构成的五领域文本池 |
| 多模态数据 | [DataComp](https://huggingface.co/datasets/mlfoundations/datacomp_small)，[MIRFLICKR-25000](https://press.liacs.nl/mirflickr/)，[COCO val2017](https://cocodataset.org/#download) |
| 合成数据 | [EDM 图像](https://github.com/wzekai99/DM-Improves-AT)，[DDPM 图像](https://github.com/google-deepmind/deepmind-research/tree/master/adversarial_robustness)，[CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) |
| 动态数据 | [纽约市 TLC 黄色出租车记录](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) |
| 评测协议 | [经典 TEP](http://web.mit.edu/braatzgroup/links.html)，[Rieth TEP](https://doi.org/10.7910/DVN/6C3JR1)，[Camelyon17 和 CivilComments](https://wilds.stanford.edu/datasets/)，[CIFAR-10.1](https://github.com/modestyachts/CIFAR-10.1)，CIFAR-100 超类 |
| 近重复 | [ciFAIR-10，ciFAIR-100](https://cvjena.github.io/cifair)，C4 的近重复组 |
| 测试集标签 | [Northcutt 等](https://github.com/cleanlab/label-errors) 整理的 MNIST、CIFAR-10、CIFAR-100、Caltech-256、ImageNet、QuickDraw、20 News、IMDB、Amazon、AudioSet |

## 各组测评与脚本

| 测评 | 数据 | 错误来源 | 问题 | 脚本 |
|---|---|---|---|---|
| 表格 | 11 张有脏版本和干净版本的表 | 基准自带 | 标准的得分能否确定任务分数，修复是否可加，修复和删除比例的影响 | `study/run_real_tables.py`，`study/run_tables_fine.py` |
| 版本选择 | 同样的 11 张表 | 基准自带 | $n$ 条样本上的任务测试相对静态规则的增益，按行或整体留出实体 | `study/run_decision.py`，`study/run_decision_fine.py`，`study/run_decision_group.py` |
| 清洗方法 | 13 张 CleanML 表 | 真实错误 | 任务测试会选中基准中的哪种清洗方法 | `native/clean_cleanml.py`，`native/run_cleanml.py` |
| 检测器 | 同样的 11 张表 | 基准自带 | 检测器和抽样估计的错误率与真实错误率相差多少 | `study/run_detectors.py` |
| 贯穿全文的例子 | 经典 TEP | 评测协议 | 划分、窗口长度和标签能使分数变化多少 | `case_tep/run_case.py`，`case_tep/run_windows.py` |
| 独立运行数 | Rieth TEP，1533 万条记录 | 评测协议 | 记录数相同时独立运行数的影响 | `big/run_rieth.py`，`big/run_rieth_models.py` |
| 时间 | 纽约市出租车记录，72 个月，2.59 亿条 | 采集过程 | 规则违反率能否反映任务效用的变化，过滤和扩大规模的作用 | `big/run_taxi.py` |
| 人工标签错误 | CIFAR-10N，CIFAR-100N | 采集过程 | 修复和删除人工标签错误的效果 | `study/run_vision.py` |
| 覆盖 | CIFAR-100 超类 | 覆盖 | 子群体缺失与同等规模损失的比较 | `study/run_vision.py` |
| 近重复 | CIFAR 测试集的 ciFAIR 清单 | 基准自带 | 测试分数中有多少来自训练集中有近重复的图像 | `study/fair.py` |
| 分布偏移 | WILDS Camelyon17，CivilComments | 真实偏移 | 医院和子群体的偏移使分数变化多少 | `native/prep_camelyon.py`，`native/run_camelyon.py`，`native/run_civilcomments.py` |
| 网页语料 | C4 分片和 DCLM 语料，以 Wikipedia 为参照 | 采集过程 | 困惑度最低的文本是否更好，取决于哪些指标和规模 | `corpus/run_corpus.py`，`native/prep_dclm.py` |
| 泄漏和语料缺陷 | 五领域文本池 | 按文献构造 | 发生测试数据泄露的基准会报告什么结果 | `study/run_text.py` |
| 图文 | COCO val2017 | 按文献构造 | 单一缺陷下的检索效果，相似度代理的误差 | `study/run_multimodal.py` |
| 图文数据池 | DataComp 分片，MIRFLICKR-25000 | 采集过程 | 图文对上的筛选如何影响检索 | `native/run_datacomp.py`，`native/embed_mirflickr.py`，`native/run_mirflickr.py` |
| 合成图像 | EDM、DDPM、CIFAKE 图像和 CIFAR-10.1 | 真实生成模型 | 合成训练数据在真实测试集上的表现，保真度指标能否反映任务分数 | `study/run_synth.py`，`native/fidelity.py` |
| 测试集标签错误 | Northcutt 等的 10 个测试集 | 采集过程 | 重新评审后的标签使测试分数变化多少 | `native/label_errors.py` |
| 大模型基线 | 上述表格、C4 和 3 个测试集 | 同上 | 基于大模型的修复、语料评分和标注能达到什么效果 | `llm/`，见 `llm/README.md` |

## 复现论文

每个脚本的路径来自命令行参数或环境变量 `HQD_ROOT`、`HQD_POOL` 和 `HQD_CORPUS`，默认值相对于仓库根目录，下载数据在 `downloads/`，结果文件在 `results/`。作业脚本把结果追加到结果文件并跳过已完成的作业，因此可以中断后继续。`--procs`、`--threads`、`--gpus` 和 `--per-gpu` 控制硬件用量。`docs/parameters.md` 列出了全部设置。下面的命令在仓库根目录运行。

```bash
pip install -r requirements.txt
DIR=downloads
scripts/download_data.sh $DIR

# 表格和版本选择
python study/run_real_tables.py
python study/run_tables_fine.py
python study/run_decision.py
python study/run_decision_fine.py
python study/run_decision_group.py                    # 航班、医院和球员整体留出
python study/run_random_delete.py --seeds 20             # 公开结果用 20 个种子
python analysis/tables_summary.py results/results_real_tables.jsonl > results/tables_summary.json
python analysis/table_sizes.py data/tables results/table_sizes.json

# 同样的表上的检测器
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage detect
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage raha    # 需要 raha 软件包
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage measure
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage check
cp $DIR/detectors/results_detectors.jsonl $DIR/detectors/detectors_summary.json $DIR/detectors/sanity_detectors.json results/
python analysis/validate_detector_intervals.py --flags-dir $DIR/detectors/flags --previous-results results/results_detectors.jsonl --skip-enumeration --output-dir $DIR/intervals
cp $DIR/intervals/results_finite_population.jsonl results/

# 经典 TEP
python case_tep/run_case.py
python case_tep/run_windows.py
python case_tep/make_traces.py data/tep results/tep_traces.json

# Rieth TEP 和出租车记录
python big/run_rieth.py --seeds 5
python big/run_rieth_models.py
python big/run_taxi.py
python big/run_taxi.py --sizes 100000 --out results/results_taxi_100k.json
python big/run_taxi.py --sizes 10000,30000,300000,3000000 --out results/results_taxi_sizes.json

# GPU 测评任务的作业清单，由 study/gpu_pool.py 分配到各张卡
export HQD_ROOT=$DIR HQD_POOL=$DIR/processed HQD_CORPUS=$DIR/corpus
mkdir -p jobs
python study/make_jobs.py jobs
python corpus/make_jobs_corpus.py jobs/corpus.jsonl
python native/make_jobs_native.py jobs/synth.jsonl jobs/dclm.jsonl

# 人工标签错误、覆盖和近重复
python study/prep_vision.py $DIR $DIR/cifar_n $DIR/cifar-10-python.tar.gz
python study/gpu_pool.py --jobs jobs/vision.jsonl --script study/run_vision.py --out results/results_vision.jsonl
python study/gpu_pool.py --jobs jobs/vision_fine.jsonl --script study/run_vision.py --out results/results_vision_fine.jsonl
python study/coverage_reference.py --root $DIR --results results/results_vision.jsonl --out results/results_vision_coverage_ref.json   # 全覆盖模型在较小保留比例未见的细类上的准确率
python study/fair.py $DIR results/results_fair.json

# 合成图像、保真度和图像版本的回放
python native/prep_native.py $DIR $DIR/cifar10_real.npz
python study/gpu_pool.py --jobs jobs/synth.jsonl --script study/run_synth.py --out results/results_synth.jsonl
python study/gpu_pool.py --jobs jobs/synth_budget.jsonl --script study/run_synth.py --out results/results_synth_budget.jsonl
python study/embed_cifar.py --npz $DIR/cifar10_real.npz --out $DIR/cifar10_clip.npz
python native/fidelity.py --out results/results_fidelity.json
python native/replay_versions.py $DIR results/results_versions.jsonl

# 网页语料和 DCLM
python corpus/prep_corpus.py --dir $DIR/corpus --out $DIR/corpus
cp $DIR/corpus/corpus_stats.json results/corpus_stats.json
python corpus/static_corpus.py $DIR/corpus results/corpus_static.json
python native/prep_dclm.py $DIR/corpus/tok/tokenizer.json $DIR $DIR/corpus
python corpus/run_corpus.py --job '{"mode": "ppl"}' --out /dev/null
python study/gpu_pool.py --jobs jobs/corpus.jsonl --script corpus/run_corpus.py --out results/results_corpus.jsonl
python study/gpu_pool.py --jobs jobs/dclm.jsonl --script corpus/run_corpus.py --out results/results_corpus.jsonl

# 文本池
python study/run_text.py --job '{"mode": "ppl"}' --out /dev/null
python study/gpu_pool.py --jobs jobs/text.jsonl --script study/run_text.py --out results/results_text.jsonl
python study/gpu_pool.py --jobs jobs/text_fine.jsonl --script study/run_text.py --out results/results_text_more.jsonl

# COCO 图文对和图文数据池
python study/embed_coco.py $DIR
python study/gpu_pool.py --jobs jobs/multimodal.jsonl --script study/run_multimodal.py --out results/results_multimodal.jsonl
python study/gpu_pool.py --jobs jobs/multimodal_fine.jsonl --script study/run_multimodal.py --out results/results_multimodal_fine.jsonl
python native/run_datacomp.py --native $DIR --out results/results_datacomp.jsonl
python native/embed_mirflickr.py --native $DIR --out $DIR/mirflickr_clip.npz --device cuda
python native/run_mirflickr.py --native $DIR --feats $DIR/mirflickr_clip.npz --out results/results_mirflickr.jsonl

# CleanML 表，每张表在基准仓库内部完成清洗
REPO=$PWD
for t in Airbnb Citation Company Credit EEG KDD Marketing Movie Restaurant Sensor Titanic University USCensus
do
  (cd $DIR/cleanml/repo && python $REPO/native/clean_cleanml.py --dataset $t)
done
python native/run_cleanml.py --repo $DIR/cleanml/repo --out results/results_cleanml.jsonl
python native/static_cleanml.py --repo $DIR/cleanml/repo --out results/cleanml_static.json
python native/audit_cleanml_acc.py --repo $DIR/cleanml/repo --results results/results_cleanml.jsonl --published $DIR/cleanml/published/result --out $DIR/cleanml/audit_cleanml_acc.jsonl
cp $DIR/cleanml/audit_cleanml_acc.jsonl.published.json results/audit_cleanml_published.json

# WILDS
python native/run_civilcomments.py --mode features --native $DIR
for s in 0 1 2 3 4
do
  for m in tfidf_lr tfidf_xgb
  do
    python native/run_civilcomments.py --native $DIR --out results/results_wilds.jsonl --job "{\"id\": \"civil_${m}_s$s\", \"model\": \"$m\", \"seed\": $s}"
  done
  python native/run_camelyon.py --out results/results_wilds.jsonl --job "{\"id\": \"cam_resnet18_s$s\", \"seed\": $s}"
done
for s in 0 1 2 3 4 5 6 7 8 9; do
  python native/run_camelyon.py --out results/results_wilds.jsonl --job "{\"id\": \"cam_resnet18_patient_s$s\", \"seed\": $s, \"split\": \"patient\"}"
done

# 测试集标签错误
python native/label_errors.py $DIR/label_errors $DIR/preds results/label_errors.json
python native/label_errors_audioset.py $DIR/label_errors $DIR/label_errors/class_labels_indices.csv results/results_audioset_labels.json

# 原生数据上各组测评的静态质量得分，脚本从数据目录读取结果文件
cp results/results_datacomp.jsonl results/results_mirflickr.jsonl results/results_fidelity.json $DIR/
python native/static_native.py --native $DIR --rieth $DIR/rieth --out results
python native/static_images.py --native $DIR --cifar100 $DIR/cifar-100-python.tar.gz --out results

# 数字、表格和图
python analysis/summaries.py results
python analysis/make_numbers.py results                 # 正文中的全部数字，输出 JSON
python analysis/print_tables.py                         # 按数据集输出的表格
python analysis/print_tables.py --latex                 # 论文表 III 与表 IV 的 LaTeX
python figures/plot_results.py results figures/plots    # 单个子图 res_*.pdf 组成图 4 到图 8
python native/audit_native.py results                   # 原生数据上各组测评的完成情况与作业清单的比较
python analysis/stored_runs.py --update docs/parameters.md
```

大模型基线的命令见 [llm/README.md](llm/README.md)。`results/dataset_docs.json` 中的说明文档得分来自阅读该文件列出的来源页面，每一项都附有原文。

### 论文图表与结果文件的对应关系

图 1 到图 3 和归纳标准与方法的表格随论文正文排版，下表列出其内容的来源。最后一列写上面命令中对应的分组或具体命令。

| 论文中的内容 | 结果文件 | 脚本 | 对应命令 |
|---|---|---|---|
| 图 1，TEP 的静态检查、失真盲区与合格判定翻转 | `results/case_tep.json`，`results/tep_traces.json` | `case_tep/run_case.py`，`case_tep/make_traces.py` | 经典 TEP |
| 图 2，数据质量管理与数据集测评的演进 | | | 论文引用的文献 |
| 图 3，应用背景、基本概念与测评层级 | `docs/framework_zh.md` | `hqd_assess/claim.py`，`hqd_assess/scoring.py` | 依据定义绘制 |
| 图 4(a)，版本选择 | `results/results_decision.jsonl`，`results/results_decision_fine.jsonl` | `study/run_decision.py`，`study/run_decision_fine.py`，`figures/plot_results.py` | 表格和版本选择，数字、表和图 |
| 图 4(b)，部分修复增益占全部修复增益的比例 | `results/results_real_tables.jsonl`，`results/results_tables_fine.jsonl` | `study/run_tables_fine.py`，`figures/plot_results.py` | 表格和版本选择，数字、表和图 |
| 图 4(c)，CleanML 表上的清洗方法 | `results/results_cleanml.jsonl` | `native/clean_cleanml.py`，`native/run_cleanml.py`，`figures/plot_results.py` | CleanML 表，数字、表和图 |
| 图 4(d)，修复和删除人工标签错误 | `results/results_vision.jsonl`，`results/results_vision_fine.jsonl` | `study/run_vision.py`，`figures/plot_results.py` | 人工标签错误、覆盖和近重复，数字、表和图 |
| 图 5(a) 到 (d)，修复和删除的增益、等量随机删除、沿修复路径和删除路径的 Spearman 相关、联合修复和单项修复 | `results/tables_summary.json`，`results/results_real_tables.jsonl`，`results/results_random_delete.jsonl` | `study/run_real_tables.py`，`study/run_random_delete.py`，`analysis/tables_summary.py`，`figures/plot_results.py` | 表格和版本选择，数字、表和图 |
| 图 6(a)，评测协议和数据错误 | `results/tables_summary.json`，`results/case_tep.json` | `case_tep/run_case.py`，`figures/plot_results.py` | 经典 TEP，数字、表和图 |
| 图 6(b)，独立运行数 | `results/results_rieth.json`，`results/results_rieth_models.jsonl` | `big/run_rieth.py`，`big/run_rieth_models.py`，`figures/plot_results.py` | Rieth TEP 和出租车记录，数字、表和图 |
| 图 6(c)，错误率估计和区间 | `results/results_detectors.jsonl`，`results/results_finite_population.jsonl` | `study/run_detectors.py`，`analysis/validate_detector_intervals.py`，`figures/plot_results.py` | 同样的表上的检测器，数字、表和图 |
| 图 6(d)，Qwen 修复和破坏的单元格 | `results/results_llm_cells.json`，`results/results_llm_tables.jsonl` | `llm/repair_tables.py`，`llm/score_tables.py`，`figures/plot_results.py` | [llm/README.md](llm/README.md)，数字、表和图 |
| 图 7(a)，细类覆盖 | `results/results_vision.jsonl`，`results/results_vision_coverage_ref.json` | `study/run_vision.py`，`study/coverage_reference.py`，`figures/plot_results.py` | 人工标签错误、覆盖和近重复，数字、表和图 |
| 图 7(b), (c)，$R^2$ 随训练月份的变化和规则违反率 | `results/results_taxi.json`，`results/results_taxi_monthly.json` | `big/run_taxi.py`，`figures/plot_results.py` | Rieth TEP 和出租车记录，数字、表和图 |
| 图 7(d)，训练规模和时间 | `results/results_taxi.json`，`results/results_taxi_100k.json`，`results/results_taxi_sizes.json` | `big/run_taxi.py`，`figures/plot_results.py` | Rieth TEP 和出租车记录，数字、表和图 |
| 图 8(a), (b)，C4 上的筛选和模型规模 | `results/results_corpus.jsonl` | `corpus/run_corpus.py`，`figures/plot_results.py` | 网页语料和 DCLM，数字、表和图 |
| 图 8(c)，合成图像 | `results/results_synth.jsonl` | `study/run_synth.py`，`figures/plot_results.py` | 合成图像、保真度和图像版本的回放，数字、表和图 |
| 图 8(d)，图文数据的筛选 | `results/results_datacomp.jsonl`，`results/results_mirflickr.jsonl` | `native/run_datacomp.py`，`native/run_mirflickr.py`，`figures/plot_results.py` | COCO 图文对和图文数据池，数字、表和图 |
| 表 I，最接近的已有综述 | `docs/references.csv` | | |
| 补充材料表 S4，四类数据质量标准 | `docs/standards.md` | | |
| 表 II，五类测评方法的比较 | `docs/framework_zh.md` | | |
| 表 III，各数据集的测评结果 | `results/tables_summary.json`，`results/static_native.json`，`results/corpus_static.json`，`results/dataset_docs.json`，`results/results_decision_fine.jsonl`，`results/results_versions.jsonl`，`results/results_cleanml.jsonl`，`results/results_corpus.jsonl`，`results/results_taxi.json`，`results/results_datacomp.jsonl`，`results/results_mirflickr.jsonl`，`results/case_tep.json`，`results/results_rieth.json`，`results/results_wilds.jsonl`，`results/results_synth.jsonl`，`results/results_vision.jsonl`，`results/results_fair.json`，`results/results_multimodal.jsonl`，`results/label_errors.json`，`results/cleanml_static.json`，`results/results_audioset_labels.json`，`results/results_decision.jsonl`，`results/results_fidelity.json`，`results/results_multimodal_fine.jsonl` | `analysis/datasets.py`，`analysis/big_tables.py` | `python analysis/print_tables.py --latex` |
| 表 IV，54 个公开数据集 | `results/table_sizes.json`，`results/results_sizes_native.json`，`results/label_errors.json`，`results/results_audioset_labels.json`，`results/case_tep.json`，`results/results_rieth.json`，`results/results_taxi.json`，`results/corpus_stats.json`，`results/results_cleanml.jsonl`，`results/results_datacomp.jsonl`，`results/results_wilds.jsonl`，`results/results_multimodal.jsonl` | `analysis/datasets.py`，`analysis/big_tables.py` | `python analysis/print_tables.py --latex` |
| 表 V，数据改变与任务效用的代表性证据 | `docs/published_results.md` | | |
| 表 VI，10 项标准 402 个条款的证据层级 | `data/requirements/items.jsonl` | `analysis/requirement_levels.py` | `python analysis/requirement_levels.py` |
| 表 VII，常见预设、实证发现与测评准则 | `results/insights_summary.json`，`results/tables_summary.json`，`data/requirements/items.jsonl` | `analysis/insights.py`，`analysis/requirement_levels.py` | 数字、表格和图 |
| 正文中的数字 | `results/numbers_*.json`，`results/tables_summary.json`，`results/insights_summary.json`，`results/results_random_delete.jsonl`，`results/results_synth_budget.jsonl` | `analysis/summaries.py`，`analysis/insights.py`，`study/run_random_delete.py`，`analysis/make_numbers.py` | 数字、表格和图 |
| 论文中计算得到的数字 | | `hqd_assess/`，`tests/test_paper_numbers.py` | `pytest tests/test_paper_numbers.py` |

## 仓库结构

| 路径 | 内容 |
|---|---|
| `hqd_assess/` | 方法软件包 |
| `tests/` | 复现论文中全部计算得到的数字，并把软件包的结果与运行记录相比较 |
| `examples/` | 在已记录的运行上给版本选择规则排行的 `evaluate_rule.py`，经典 TEP 上的 `tep_assessment.py` 和单张表上的 `table_claims.py` |
| `docs/assets/` | 总览图 |
| `docs/framework.md`，`docs/framework_zh.md` | 论文中的定义和测评层级，以及仓库给出的六阶段流程和六个算法 |
| `docs/datasets.md` | 每个数据集的官方来源、来源声明的许可、用途、规模、错误来源、下载命令和对应脚本 |
| `docs/parameters.md` | 各脚本的超参数、划分规则与预处理设置，以及每个结果文件存放的运行数 |
| `docs/release_assets.md` | 每个发布归档包的内容 |
| `docs/tools.md`，`docs/published_results.md`，`docs/standards.md` | 工具比较、静态质量和任务效用的已发表结果、标准比较和子指标层级 |
| `data/` | 小体积数据文件，见 `data/README.md` |
| `case_tep/`，`big/`，`study/`，`native/`，`corpus/`，`llm/` | 各组测评的脚本 |
| `analysis/` | 运行汇总、论文中的数字和表格 |
| `figures/` | 测评结果图 |
| `results/` | 运行结果记录 |
| `scripts/download_data.sh` | 从来源下载数据集的命令 |

## 结果文件

`results/` 存放每组测评的结果记录，JSONL 文件每行一次运行，JSON 文件中为运行列表。`docs/parameters.md` 给出每个文件的已计分运行数。`results/numbers_*.json` 存放正文中的数字，`results/tables_summary.json` 存放表格测评的汇总，`results/audit_native.json` 存放原生数据上各组测评与作业清单的比较，`results/cleanml_static.json` 存放 CleanML 各版本的静态错误率，`results/audit_cleanml_published.json` 存放 CleanML 运行的准确率与已发表数值的对照，`results/results_detectors.jsonl`、`results/detectors_summary.json` 和 `results/sanity_detectors.json` 存放检测器估计及其汇总和检查结果，`results/dataset_docs.json` 存放说明文档得分及其原文。带 `error` 字段的行是未计分的运行，例如删除后不足 30 条记录。

图像测评保存的测试预测和语料文档的评分需要 GPU 时间重新计算，它们放在 GitHub Release [v1.0](https://github.com/qzkinhit/HQDataset-Assessment/releases/tag/v1.0) 中。`scripts/download_data.sh DIR release` 下载并解包这些文件，[docs/release_assets.md](docs/release_assets.md) 列出其内容。

## 许可

代码、文档和结果记录采用 `LICENSE` 中的 MIT 许可。数据遵循各自来源的条款，`docs/datasets.md` 逐个列出。`data/tep/LICENSE` 是经典 TEP 分发文件的许可文本。

## 引用

```bibtex
@misc{hqdbench2026,
  title  = {Task-Oriented Data Quality Assessment of Heterogeneous Datasets: A Survey and Benchmark},
  author = {Zekai Qian and Xiaoou Ding and Muyun Zhou and Yafeng Tang and Hongzhi Wang and Chen Wang},
  year   = {2026},
  note   = {HQD-Bench, https://github.com/qzkinhit/HQDataset-Assessment}
}
```

## 基准的参考文献

- M. Abdelaal, C. Hammacher, H. Schöning. REIN: a comprehensive benchmark framework for data cleaning methods in ML pipelines. The 26th International Conference on Extending Database Technology, pp. 499-511, 2023.
- X. Ding, Z. Qian, H. Wang, et al. UniClean: a scalable data cleaning solution for mixed errors based on unified cleaners and optimized cleaning workflow. Proc. VLDB Endow., vol. 18, no. 11, pp. 4117-4130, 2025. 基准见 [UniClean-bench-Result](https://github.com/qzkinhit/UniClean-bench-Result)。
- P. Li, X. Rao, J. Blase, et al. CleanML: a study for evaluating the impact of data cleaning on ML classification tasks. 37th IEEE International Conference on Data Engineering, pp. 13-24, 2021.
