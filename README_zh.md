<h1 align="center">HQDBench</h1>

<p align="center"><b>面向任务的异构数据集数据质量测评基准</b></p>

<p align="center">
  <a href="README.md"><img alt="English" src="https://img.shields.io/badge/English-6E7781?style=for-the-badge"></a>
  <a href="README_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0969DA?style=for-the-badge"></a>
</p>

HQDBench 检验数据集的质量得分能否预测它在下游任务上的效用。基准为 54 个公开数据集配齐候选版本、静态质量得分和 46,304 次模型训练的运行记录，并收录了我们按所需证据层级对 10 项数据质量标准中 402 个要求条款的编码。静态得分、错误检测器、语料筛选方法和版本选择规则可在同一批数据上对照任务结果评分，无需重新训练。

<p align="center"><img src="docs/assets/hqd_bench_overview.png" width="860" alt="HQDBench 的应用背景、基本概念与测评层级"></p>

## 一览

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

54 个数据集覆盖关系表、工业时间序列、图像、文本、图文对和音频。[docs/datasets.md](docs/datasets.md) 列出每个数据集的来源、许可、用途和下载命令，[docs/benchmark_zh.md](docs/benchmark_zh.md) 给出七个研究问题、各组测评及其脚本和主要发现。

## 安装

```bash
git clone https://github.com/qzkinhit/HQDataset-Assessment.git
cd HQDataset-Assessment
pip install -r requirements.txt     # 全部测评
pip install .                       # 仅安装软件包 hqd_assess，依赖 NumPy 和 SciPy
```

## 快速上手

```bash
python examples/evaluate_rule.py                     # 在已记录的运行上给版本选择规则排行
python examples/tep_assessment.py                    # 经典 TEP 上的静态扫描、标签检查、划分检查和质量结论
python examples/table_claims.py --table hospitals    # 错误率、抽样核查、校准、版本选择和判定
python analysis/print_tables.py                      # 各数据集的主要结果
pytest
```

示例和测试使用仓库内的数据。

## 版本选择规则排行

规则在 550 组的每一组中从最多 15 个候选版本里选出一个（11 张带基准错误的表、5 类模型和 10 个随机种子，`results/results_decision_fine.jsonl` 中记录了 8,100 次运行）。规则的得分是相对原始表的平均测试增益，分类按 Macro-F1 计，回归按 $R^2$ 计，单位为百分点。

| 规则 | 读取的信息 | 分类 | 回归 |
|---|---|---:|---:|
| 静态规则 | 各版本的错误率 | 1.28 | 17.37 |
| 修复一半脏记录，即示例 `my_rule` | 不读取 | 0.31 | 7.04 |
| 任务测试，$n=25$ | 25 条记录上的验证得分 | 2.47 | 17.46 |
| 任务测试，$n=100$ | 100 条记录上的验证得分 | 3.01 | 18.26 |
| 任务测试，$n=400$ | 400 条记录上的验证得分 | 3.21 | 18.76 |
| 任务测试，$n=800$ | 800 条记录上的验证得分 | 3.25 | 18.75 |
| 事后最优 | 测试得分，作为上界参照 | 3.91 | 19.05 |

`python examples/evaluate_rule.py` 输出此表。新增规则时修改该文件中的 `my_rule`。规则接收一组不含测试得分的候选版本，返回用于训练的版本。

## 评测新方法

- **版本选择规则和静态得分。** 修改 `examples/evaluate_rule.py` 中的 `my_rule`。静态得分写成选得分最好版本的规则即可接入。
- **错误检测器和错误率估计量。** 将检测器的布尔掩码加入 11 张带基准错误的表的检测器标记中，由 `study/run_detectors.py` 对照真实错误评分。
- **清洗方法、筛选方法和生成器。** 向某组测评加入一个候选版本，并运行该组测评的作业脚本。

[docs/reproduce_zh.md](docs/reproduce_zh.md#新方法的接口) 说明了每个接口的输入。

## 软件包 `hqd_assess`

软件包只含纯函数，不访问文件和网络。[docs/framework_zh.md](docs/framework_zh.md) 将这些函数组织为六阶段流程（算法 1 到算法 6）。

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

## 复现结果

```bash
DIR=downloads
scripts/download_data.sh $DIR                           # 从官方来源下载约 17 GiB 数据
# 按 docs/reproduce_zh.md 中的命令运行各组测评，然后
python analysis/summaries.py results
python analysis/make_numbers.py results                 # 论文中的全部数字，输出为 JSON
python analysis/print_tables.py --latex                 # 论文的表 III 与表 IV
python figures/plot_results.py results figures/plots    # 图 4 到图 8 的各子图
```

[docs/reproduce_zh.md](docs/reproduce_zh.md) 列出了每组测评的命令，以及论文各图表对应的结果文件和脚本。作业脚本把结果追加到结果文件并跳过已完成的作业，因此可以中断后继续。图像测评的测试预测和语料文档的评分附在 Release [v1.0](https://github.com/qzkinhit/HQDataset-Assessment/releases/tag/v1.0) 中。

## 仓库结构

```
hqd_assess/                     方法软件包
examples/                       在已记录的运行上给规则评分，经典 TEP 和单张表的测评
case_tep/ big/ study/ native/   各组测评的脚本
corpus/ llm/                    语料测评和语言模型基线的脚本
analysis/                       运行汇总、论文中的数字和表格
figures/                        测评结果图
results/                        运行结果记录
data/                           小体积数据文件，见 data/README.md
scripts/download_data.sh        数据集的下载命令
tests/                          针对软件包、已存结果和论文数字的测试
docs/                           文档
```

| 文档 | 内容 |
|---|---|
| [docs/benchmark_zh.md](docs/benchmark_zh.md) | 规模、研究问题、数据集分组、各组测评与脚本、主要发现、测评层级 |
| [docs/reproduce_zh.md](docs/reproduce_zh.md) | 各组测评的命令、新方法的接口、结果文件、各图表的来源 |
| [docs/datasets.md](docs/datasets.md) | 每个数据集的来源、许可、用途、规模、错误和下载命令 |
| [docs/framework_zh.md](docs/framework_zh.md) | 定义、测评层级以及 `hqd_assess` 的六阶段流程 |
| [docs/parameters.md](docs/parameters.md) | 各脚本的模型设置、划分与预处理，以及每个结果文件存放的运行数 |
| [docs/standards.md](docs/standards.md) | 10 项标准及其指标的层级 |
| [docs/tools.md](docs/tools.md)，[docs/published_results.md](docs/published_results.md) | 工具比较、静态质量和任务效用的已发表结果 |
| [docs/literature_search.md](docs/literature_search.md) | 文献检索的检索式与计数 |
| [docs/release_assets.md](docs/release_assets.md) | 发布归档包的内容 |
| [docs/supplement_zh.pdf](docs/supplement_zh.pdf) | 论文的补充材料 |

## 引用

```bibtex
@misc{hqdbench2026,
  title  = {Task-Oriented Data Quality Assessment of Heterogeneous Datasets: A Survey and Benchmark},
  author = {Zekai Qian and Xiaoou Ding and Muyun Zhou and Yafeng Tang and Hongzhi Wang and Chen Wang},
  year   = {2026},
  note   = {HQDBench, https://github.com/qzkinhit/HQDataset-Assessment}
}
```

## 许可

代码、文档和结果记录采用 `LICENSE` 中的 MIT 许可。数据遵循各自来源的条款，`docs/datasets.md` 逐个列出。`data/tep/LICENSE` 是经典 TEP 分发文件的许可文本。

## 基准的参考文献

- M. Abdelaal, C. Hammacher, H. Schöning. REIN: a comprehensive benchmark framework for data cleaning methods in ML pipelines. The 26th International Conference on Extending Database Technology, pp. 499-511, 2023.
- X. Ding, Z. Qian, H. Wang, et al. UniClean: a scalable data cleaning solution for mixed errors based on unified cleaners and optimized cleaning workflow. Proc. VLDB Endow., vol. 18, no. 11, pp. 4117-4130, 2025. 基准见 [UniClean-bench-Result](https://github.com/qzkinhit/UniClean-bench-Result)。
- P. Li, X. Rao, J. Blase, et al. CleanML: a study for evaluating the impact of data cleaning on ML classification tasks. 37th IEEE International Conference on Data Engineering, pp. 13-24, 2021.
