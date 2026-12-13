# 评测任务、数据集与发现

<p align="center">
  <a href="benchmark.md"><img alt="English" src="https://img.shields.io/badge/English-6E7781?style=for-the-badge"></a>
  <a href="benchmark_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0969DA?style=for-the-badge"></a>
</p>

[返回首页](../README_zh.md)

## 规模

| 项目 | 规模 |
|---|---|
| 数据集 | 11 组共 54 个公开数据集，约 $3.39\times 10^8$ 条记录 |
| 模态 | 关系表、工业时间序列、图像、文本、图文对和音频 |
| 研究问题 | RQ1 到 RQ7 共七个，见[研究问题](#研究问题) |
| 运行 | 46304 次模型训练（每个配置计一次），结果文件记录的运行时间约 770 小时，在 64 核 CPU 服务器和 A6000 GPU 上完成 |
| 标准 | 10 项标准的 402 个要求条款，按证据层级做了两轮独立编码 |
| 文献 | 在 Semantic Scholar 上用 22 组检索式检索 2010 年至 2026 年 11 月的文献，命中 52213 篇，按被引次数取回并去重后 21835 篇，见 [docs/literature_search.md](literature_search.md) |
| 下载数据 | 除 `data/` 中的文件外，`scripts/download_data.sh` 从官方来源下载 147 个文件，共约 17 GiB |
| 测评做法 | 论文五类方法中的 66 种具体做法 |
| 代码 | 测评脚本和软件包 `hqd_assess` 共约 7200 行 Python 代码，165 项测试 |

## 研究问题

每个研究问题固定数据、候选版本或评测协议以及下游任务，对照静态检查给出的结论和任务实际表现。

| 问题 | 检验内容 | 数据 | 主要指标 | 脚本 |
|---|---|---|---|---|
| RQ1 | 静态得分的缺口能否预测完全修复的增益，部分修复曲线在不同模型间有何差异，用 $n$ 条验证记录做任务测试比静态规则多得多少 | 11 张带基准错误的表 | 各候选版本的任务得分，相对静态规则的增益 | `study/run_real_tables.py`，`study/run_tables_fine.py`，`study/run_decision.py`，`study/run_decision_fine.py` |
| RQ2 | 完全修复与完全删除、与随机删除同样多记录相比如何，同一操作的效果是否随模型变号，多种错误类型的修复能否相加 | 同一批表，13 张带真实错误的 CleanML 表，CIFAR-10N 和 CIFAR-100N | 配对增益，修正重抽样 t 检验与 Benjamini-Yekutieli 校正 | `study/run_real_tables.py`，`study/run_random_delete.py`，`native/run_cleanml.py`，`study/run_vision.py` |
| RQ3 | 划分规则、窗口长度和故障起点标注会让模型应用维度的 90 分判定变化多少，增加独立运行与增加运行内记录相比哪个更有效 | 经典 TEP，Rieth TEP | 各协议下的 Macro-F1 | `case_tep/run_case.py`，`case_tep/run_windows.py`，`big/run_rieth.py`，`big/run_rieth_models.py` |
| RQ4 | 记录级得分或同分布测试集能否发现覆盖收窄和分布偏移，其影响与泄露和测试标签错误相比如何，72 个月的记录流上状态变化和数据规模如何改变规则筛选的效果 | CIFAR-100 超类，WILDS，CIFAR-10.1，ciFAIR，Northcutt 等人的十个测试集，纽约出租车记录 | 已见类与未见类的准确率，同分布与偏移后的得分，按训练月份的 $R^2$ | `study/run_vision.py`，`native/run_camelyon.py`，`native/run_civilcomments.py`，`study/fair.py`，`native/label_errors.py`，`big/run_taxi.py` |
| RQ5 | 困惑度、规则、去重和语言模型筛选在不同模型规模和参照语料下能否保持排序，图文对上的筛选效果如何，保真度指标是否跟随合成图像的任务得分 | C4，DCLM，DataComp，MIRFLICKR-25000，COCO，EDM，DDPM，CIFAKE | 相对随机选择的留出损失，Recall@5，CIFAR-10 与 CIFAR-10.1 上的准确率 | `corpus/run_corpus.py`，`native/run_datacomp.py`，`native/run_mirflickr.py`，`study/run_synth.py`，`native/fidelity.py` |
| RQ6 | 基于检测器的估计量离真实错误率多近，95% 区间多常覆盖真值，相似度阈值能否估计匹配比例，语言模型能否修复表格或核查标签 | 11 张带基准错误的表，COCO，20 News，IMDB | 平均绝对误差与区间覆盖率，单元格 F1 与任务增益 | `study/run_detectors.py`，`study/run_multimodal.py`，`llm/` |
| RQ7 | 标准条款要求的证据是否超出其检查所能给出的证据，数据集文档是否与数据相符 | 10 项标准的 402 个条款，各数据集的文档页面 | 条款所需的证据层级与其输入给出的层级，逐项附原文引述的文档得分 | `analysis/requirement_levels.py` |

要求条款核查对 `data/requirements/items.jsonl` 中的 402 个条款编码两个层级，即条款所需的证据层级和其输入给出的层级，`analysis/requirement_levels.py` 汇总结果。

## 数据集分组

[docs/datasets.md](datasets.md) 为每个数据集列出官方来源、来源声明的许可、用途和下载命令。带基准错误的表格和 44 个经典 TEP 文件在 `data/`，只有 Mercedes 的两个 CSV 文件因 Kaggle 竞赛规则不能再分发而未包含，从 REIN 基准取得后存为 `data/tables/mercedes/dirty_index.csv` 和 `clean_index.csv` 即可像其他表一样读取，没有它们时测试也全部通过。ciFAIR 清单和测试集标签错误的评审投票也在 `data/` 中。`scripts/download_data.sh DIR` 从公开地址把其余数据集下载到 `DIR`，`scripts/download_data.sh DIR rieth taxi` 可以只下载其中几个。脚本中的全部链接已于 2026 年 11 月 7 日逐个测试可用。

| 分组 | 数据集 |
|---|---|
| 基准自带错误的表，来自 [REIN](https://github.com/mohamedyd/rein-benchmark) 和 UniClean | [Adult](https://archive.ics.uci.edu/dataset/2/adult)，[Beers](https://www.kaggle.com/datasets/nickhould/craft-cans)，[Breast Cancer](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original)，[Flights](http://lunadong.com/fusionDataSets.htm)，[Hospitals](https://github.com/BigDaMa/raha)，[SmartFactory](https://www.kaggle.com/datasets/inIT-OWL/high-storage-system-data-for-energy-optimization)，[Soccer](https://db.unibas.it/projects/bart/)，[Bike](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)，[Mercedes](https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/data)，[NASA](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise)，[Soil Moisture](https://github.com/felixriese/hyperspectral-soilmoisture-dataset) |
| 带真实错误的表，来自 [CleanML](https://github.com/chu-data-lab/CleanML) | Airbnb，Citation，Company，Credit，EEG，KDD，Marketing，Movie，Restaurant，Sensor，Titanic，University，USCensus |
| 图像标签 | [CIFAR-10N，CIFAR-100N](https://github.com/UCSC-REAL/cifar-10-100n)，图像来自 [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html) |
| 大模型语料 | [C4](https://huggingface.co/datasets/allenai/c4)，[DCLM 语料池](https://huggingface.co/datasets/mlfoundations/dclm-pool-1b-1x)，[DCLM 基线](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0)，作为参照的 [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia)，由 [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 等 5 个来源构成的五领域文本池 |
| 多模态数据 | [DataComp](https://huggingface.co/datasets/mlfoundations/datacomp_small)，[MIRFLICKR-25000](https://press.liacs.nl/mirflickr/) |
| 合成数据 | [EDM 图像](https://github.com/wzekai99/DM-Improves-AT)，[DDPM 图像](https://github.com/google-deepmind/deepmind-research/tree/master/adversarial_robustness)，[CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) |
| 动态数据 | [纽约市 TLC 黄色出租车记录](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) |
| 评测协议 | [经典 TEP](http://web.mit.edu/braatzgroup/links.html)，[Rieth TEP](https://doi.org/10.7910/DVN/6C3JR1)，[Camelyon17 和 CivilComments](https://wilds.stanford.edu/datasets/)，[CIFAR-10.1](https://github.com/modestyachts/CIFAR-10.1)，CIFAR-100 超类 |
| 评测数据泄露 | [ciFAIR-10，ciFAIR-100](https://cvjena.github.io/cifair)，C4 的近似重复组 |
| 测试集标签 | [Northcutt 等](https://github.com/cleanlab/label-errors) 整理的 MNIST、CIFAR-10、CIFAR-100、Caltech-256、ImageNet、QuickDraw、20 News、IMDB、Amazon、AudioSet |
| 检测器估计 | [COCO val2017](https://cocodataset.org/#download) 中构造错配的图文对 |

## 各组测评与脚本

| 测评 | 数据 | 错误来源 | 问题 | 脚本 |
|---|---|---|---|---|
| 表格 | 11 张有脏版本和干净版本的表 | 基准自带 | 静态得分能否确定任务分数，修复是否可加，修复和删除比例的影响 | `study/run_real_tables.py`，`study/run_tables_fine.py` |
| 版本选择 | 同样的 11 张表 | 基准自带 | $n$ 条样本上的任务测试相对静态规则的增益，按行或整体留出实体 | `study/run_decision.py`，`study/run_decision_fine.py`，`study/run_decision_group.py` |
| 清洗方法 | 13 张 CleanML 表 | 真实错误 | 任务测试会选中基准中的哪种清洗方法 | `native/clean_cleanml.py`，`native/run_cleanml.py` |
| 检测器 | 同样的 11 张表 | 基准自带 | 检测器和抽样估计的错误率与真实错误率相差多少 | `study/run_detectors.py` |
| 贯穿全文的例子 | 经典 TEP | 评测协议 | 划分、窗口长度和标签能使分数变化多少 | `case_tep/run_case.py`，`case_tep/run_windows.py` |
| 独立运行数 | Rieth TEP，1533 万条记录 | 评测协议 | 记录数相同时独立运行数的影响 | `big/run_rieth.py`，`big/run_rieth_models.py` |
| 时间 | 纽约市出租车记录，72 个月，2.59 亿条 | 采集过程 | 规则违反率能否反映任务效用的变化，过滤和扩大规模的作用 | `big/run_taxi.py` |
| 人工标签错误 | CIFAR-10N，CIFAR-100N | 采集过程 | 修复和删除人工标签错误的效果 | `study/run_vision.py` |
| 覆盖 | CIFAR-100 超类 | 覆盖 | 子群体缺失与同等规模损失的比较 | `study/run_vision.py` |
| 近似重复 | CIFAR 测试集的 ciFAIR 清单 | 基准自带 | 测试分数中有多少来自训练集中有近似重复的图像 | `study/fair.py` |
| 分布偏移 | WILDS Camelyon17，CivilComments | 真实偏移 | 医院和子群体的偏移使分数变化多少 | `native/prep_camelyon.py`，`native/run_camelyon.py`，`native/run_civilcomments.py` |
| 网页语料 | C4 分片和 DCLM 语料，以 Wikipedia 为参照 | 采集过程 | 困惑度最低的文本是否更好，取决于哪些指标和规模 | `corpus/run_corpus.py`，`native/prep_dclm.py` |
| 泄露和语料缺陷 | 五领域文本池 | 按文献构造 | 发生测试数据泄露的基准会报告什么结果 | `study/run_text.py` |
| 图文 | COCO val2017 | 按文献构造 | 单一缺陷下的检索效果，相似度代理的误差 | `study/run_multimodal.py` |
| 图文数据池 | DataComp 分片，MIRFLICKR-25000 | 采集过程 | 图文对上的筛选如何影响检索 | `native/run_datacomp.py`，`native/embed_mirflickr.py`，`native/run_mirflickr.py` |
| 合成图像 | EDM、DDPM、CIFAKE 图像和 CIFAR-10.1 | 真实生成模型 | 合成训练数据在真实测试集上的表现，保真度指标能否反映任务分数 | `study/run_synth.py`，`native/fidelity.py` |
| 测试集标签错误 | Northcutt 等的 10 个测试集 | 采集过程 | 重新评审后的标签使测试分数变化多少 | `native/label_errors.py` |
| 大模型基线 | 上述表格、C4 和 3 个测试集 | 同上 | 基于大模型的修复、语料评分和标注能达到什么效果 | `llm/`，见 `llm/README.md` |

## 主要发现

| 编号 | 常见前提 | HQDBench 上的发现 | 测评准则 |
|---|---|---|---|
| F1 | 静态得分越高，版本越好 | 跨表看，静态得分更低并不能稳定地预示修复增益更大（分类 $\rho=0.43$，回归 $-0.80$）。在 Sensor 与 KDD 上，静态得分最高的版本比原始数据低 0.02 以上。静态规则损失超过 0.05 的少数组合占去其 Macro-F1 遗憾的 83% 和 $R^2$ 遗憾的 66% | 先用得分筛掉明显缺陷，在错误可能破坏任务所需关系时做小规模任务测试 |
| F2 | 删除含错误的元组没有风险，各项修复的效果可以相加 | 删除全部含错误的元组在 Bike 与 Soccer 上显著不如随机删除同样多的元组，在 Bike 上删除后 2 月到 7 月一条元组也不剩。树模型上 2 个显著交互都为负，4 个显著为正的交互都在其他模型上 | 删除前比较保留数据与全表，版本结论写明模型类别 |
| F3 | 划分方式不影响结论，规模按记录数计 | 仅按记录还是按运行划分，就决定模型应用能否达到 90 分，5 类模型中有 4 类在最长窗口上得分最高。按患者留出时，Camelyon17 的准确率从随机划分图像块时的 0.987 降到 0.924。整体留出球员时，原始 Soccer 表的 Macro-F1 从 0.980 降到 0.501，完全修复的增益随之从 2.0 个百分点升到 16.9 个百分点，静态规则在 Flights、Hospitals 和 Soccer 上都不低于任务测试。每类 480 条记录从 5 次而非 1 次运行中等量抽取时，GB 的增益是在 480 次运行上把每类记录增至 16 倍所得增益的 1.6 倍 | 评分前固定划分、标注起点和独立单元 |
| F4 | 留出测试集能暴露数据缺陷，更新或更多的数据更好 | 在未覆盖或偏移的数据上得分下降 0.080 到 0.686，记录级静态得分仍在 99 以上。状态匹配的 1 万条出租车记录胜过 80 万条偏移记录 | 测试未见子群与偏移数据，结论附有效期，漂移告警后再次测试 |
| F5 | 困惑度越低、语言模型评分越高、保真度越高，数据越好 | 困惑度最低与评分最高的 C4 子集在 C4 上输给随机选择，在 Wikipedia 上胜出，8 个模型规模全部如此。DDPM 图像的密度是真实图像的 1.4 倍，训练出的模型却不如 EDM 图像 | 给出代理指标时写明参照语料，合成数据看召回与覆盖 |
| F6 | 强的检测器或语言模型可以测量错误率 | 基于检测器的估计可以很准，区间却可能失效。检测器越强，区间覆盖率越低（$\rho=-0.49$）。语言模型修复的单元格 F1 与任务增益没有秩相关（$\rho=0.06$） | 把检测器的标记用作抽样分层，抽样核查语言模型的修改 |
| F7 | 计分标准和完整的文档能保证测评严谨 | 402 个条款中 84.1% 依据声明或逐条核对，94 个计分条目都没有规定抽样方案 | 计分条目规定抽样方案，文档与数据核对，安全项一票否决 |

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

[docs/framework_zh.md](framework_zh.md) 汇总论文中的定义，并将 `hqd_assess` 的核心函数串联为六阶段实操流程（算法 1 到算法 6）。
