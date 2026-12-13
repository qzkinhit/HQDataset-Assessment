# 复现结果

<p align="center">
  <a href="reproduce.md"><img alt="English" src="https://img.shields.io/badge/English-6E7781?style=for-the-badge"></a>
  <a href="reproduce_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0969DA?style=for-the-badge"></a>
</p>

[返回首页](../README_zh.md)

每个脚本的路径来自命令行参数或环境变量 `HQD_ROOT`、`HQD_POOL` 和 `HQD_CORPUS`，默认值相对于仓库根目录，下载数据在 `downloads/`，结果文件在 `results/`。作业脚本把结果追加到结果文件并跳过已完成的作业，因此可以中断后继续。`--procs`、`--threads`、`--gpus` 和 `--per-gpu` 控制硬件用量。`docs/parameters.md` 列出了全部设置。下面的命令在仓库根目录运行。

## 各组测评的命令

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
python corpus/make_jobs_corpus.py jobs/corpus_val.jsonl --val     # 表 IV 中 C4 与 DCLM 的各版本再训练一次，并在验证文档上打分
python native/make_jobs_native.py jobs/synth.jsonl jobs/dclm.jsonl

# 人工标签错误、覆盖和近似重复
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
python study/gpu_pool.py --jobs jobs/corpus_val.jsonl --script corpus/run_corpus.py --out results/results_corpus_val.jsonl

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

大模型基线的命令见 [llm/README.md](../llm/README.md)。`results/dataset_docs.json` 中的说明文档得分来自阅读该文件列出的来源页面，每一项都附有原文。

## 新方法的接口

HQDBench 保存了每个候选版本的测试得分和每张带基准错误的表的干净版本，因此两类方法无需训练模型即可评测。

**版本选择规则和静态得分。** 规则接收一组候选版本，形式是从 `(action, share)` 到运行记录的字典，记录包含错误率 `rate_missing`、`rate_domain`、`rate_value` 和 `rate_label`，训练规模 `n_train` 以及按样本量记录的验证得分 `val`。评测器从传给规则的副本中移除 `test` 和完整测试集得分 `score`，因此传给规则的输入不含测试结果，规则返回用于训练的版本键。静态质量得分写成选得分最好版本的规则即可评测。

**错误检测器和错误率估计量。** `study/run_detectors.py` 的 `detect` 阶段写出 `flags/<table>.npz`，其中有形状为 `(N, m)` 的真实单元格错误 `E`、形状为 `(N,)` 的标签错误 `yE`，以及布尔掩码 `D1`、`D2_iqr`、`D2_3sd`、`D3`、`D4` 和 `D5`。`m` 为不含标签列的特征列数，`D4` 的形状为 `(N,)`，其余掩码的形状为 `(N, m)`，新检测器以这两种形状之一的布尔掩码按新键名加入该文件。`measure` 阶段读取除 `E` 和 `yE` 外的每个键，若 `flags/<table>.raha.npz` 存在还读取其中的 `D6`，用 `(N, m)` 掩码计算单元格估计，并用 `any(axis=1)` 合并这些掩码后与 `(N,)` 掩码一起计算记录估计。当 `yE` 包含错误时，该阶段还评测包含特征错误或标签错误的记录。它用直接估计、Rogan-Gladen、分层、合并和后分层估计量对照真实错误率评分，与论文中的六个无监督掩码并列。`check` 阶段核验估计量和已存检测结果。

```bash
DIR=downloads
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage detect
# 把新检测器的掩码加入 $DIR/detectors/flags/<table>.npz
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage measure
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage check
```

新的清洗方法、筛选方法或生成器作为某组测评的新候选版本加入，由该组的任务脚本评分，见[各组测评的命令](#各组测评的命令)。

## 结果文件

`results/` 存放每组测评的结果记录，JSONL 文件每行一次运行，JSON 文件中为运行列表。`docs/parameters.md` 给出每个文件的已计分运行数。`results/numbers_*.json` 存放正文中的数字，`results/tables_summary.json` 存放表格测评的汇总，`results/audit_native.json` 存放原生数据上各组测评与作业清单的比较，`results/cleanml_static.json` 存放 CleanML 各版本的静态错误率，`results/audit_cleanml_published.json` 存放 CleanML 运行的准确率与已发表数值的对照，`results/results_detectors.jsonl`、`results/detectors_summary.json` 和 `results/sanity_detectors.json` 存放检测器估计及其汇总和检查结果，`results/dataset_docs.json` 存放说明文档得分及其原文。带 `error` 字段的行是未计分的运行，例如删除后不足 30 条记录。

图像测评保存的测试预测和语料文档的评分需要 GPU 时间重新计算，它们放在 GitHub Release [v1.0](https://github.com/qzkinhit/HQDataset-Assessment/releases/tag/v1.0) 中。`scripts/download_data.sh DIR release` 下载并解包这些文件，[docs/release_assets.md](release_assets.md) 列出其内容。

## 论文图表与结果文件的对应关系

图 1 到图 3 和归纳标准与方法的表格随论文正文排版，下表列出其内容的来源。最后一列写上面命令中对应的分组或具体命令。

| 论文中的内容 | 结果文件 | 脚本 | 对应命令 |
|---|---|---|---|
| 图 1，TEP 的静态检查、失真盲区与合格判定翻转 | `results/case_tep.json`，`results/tep_traces.json` | `case_tep/run_case.py`，`case_tep/make_traces.py` | 经典 TEP |
| 图 2，数据质量管理与数据集测评的演进 | | | 论文引用的文献 |
| 图 3，应用背景、基本概念与测评层级 | `docs/framework_zh.md` | `hqd_assess/claim.py`，`hqd_assess/scoring.py` | 依据定义绘制 |
| 图 4(a) 到 (d)，修复和删除的增益、等量随机删除、沿修复路径和删除路径的 Spearman 相关、联合修复和单项修复 | `results/tables_summary.json`，`results/results_real_tables.jsonl`，`results/results_random_delete.jsonl` | `study/run_real_tables.py`，`study/run_random_delete.py`，`analysis/tables_summary.py`，`figures/plot_results.py` | 表格和版本选择，数字、表和图 |
| 图 5(a)，版本选择 | `results/results_decision.jsonl`，`results/results_decision_fine.jsonl` | `study/run_decision.py`，`study/run_decision_fine.py`，`figures/plot_results.py` | 表格和版本选择，数字、表和图 |
| 图 5(b)，部分修复增益占全部修复增益的比例 | `results/results_real_tables.jsonl`，`results/results_tables_fine.jsonl` | `study/run_tables_fine.py`，`figures/plot_results.py` | 表格和版本选择，数字、表和图 |
| 图 5(c)，CleanML 表上的清洗方法 | `results/results_cleanml.jsonl` | `native/clean_cleanml.py`，`native/run_cleanml.py`，`figures/plot_results.py` | CleanML 表，数字、表和图 |
| 图 5(d)，修复和删除人工标签错误 | `results/results_vision.jsonl`，`results/results_vision_fine.jsonl` | `study/run_vision.py`，`figures/plot_results.py` | 人工标签错误、覆盖和近似重复，数字、表和图 |
| 图 6(a)，评测协议和数据错误 | `results/tables_summary.json`，`results/case_tep.json` | `case_tep/run_case.py`，`figures/plot_results.py` | 经典 TEP，数字、表和图 |
| 图 6(b)，独立运行数 | `results/results_rieth.json`，`results/results_rieth_models.jsonl` | `big/run_rieth.py`，`big/run_rieth_models.py`，`figures/plot_results.py` | Rieth TEP 和出租车记录，数字、表和图 |
| 图 6(c) 中错误率估计的平均绝对误差，以及发现 6 的区间覆盖率 | `results/results_detectors.jsonl`，`results/results_finite_population.jsonl` | `study/run_detectors.py`，`analysis/validate_detector_intervals.py`，`figures/plot_results.py` | 同样的表上的检测器，数字、表和图 |
| 图 6(d)，Qwen 修复和破坏的单元格 | `results/results_llm_cells.json`，`results/results_llm_tables.jsonl` | `llm/repair_tables.py`，`llm/score_tables.py`，`figures/plot_results.py` | [llm/README.md](../llm/README.md)，数字、表和图 |
| 图 7(a)，细类覆盖 | `results/results_vision.jsonl`，`results/results_vision_coverage_ref.json` | `study/run_vision.py`，`study/coverage_reference.py`，`figures/plot_results.py` | 人工标签错误、覆盖和近似重复，数字、表和图 |
| 图 7(b), (c)，$R^2$ 随训练月份的变化和规则违反率 | `results/results_taxi.json`，`results/results_taxi_monthly.json` | `big/run_taxi.py`，`figures/plot_results.py` | Rieth TEP 和出租车记录，数字、表和图 |
| 图 7(d)，训练规模和时间 | `results/results_taxi.json`，`results/results_taxi_100k.json`，`results/results_taxi_sizes.json` | `big/run_taxi.py`，`figures/plot_results.py` | Rieth TEP 和出租车记录，数字、表和图 |
| 图 8(a), (b)，C4 上的筛选和模型规模 | `results/results_corpus.jsonl` | `corpus/run_corpus.py`，`figures/plot_results.py` | 网页语料和 DCLM，数字、表和图 |
| 图 8(c)，合成图像 | `results/results_synth.jsonl` | `study/run_synth.py`，`figures/plot_results.py` | 合成图像、保真度和图像版本的回放，数字、表和图 |
| 图 8(d)，图文数据的筛选 | `results/results_datacomp.jsonl`，`results/results_mirflickr.jsonl` | `native/run_datacomp.py`，`native/run_mirflickr.py`，`figures/plot_results.py` | COCO 图文对和图文数据池，数字、表和图 |
| 表 I，最接近的已有综述 | `docs/references.csv` | | |
| 补充材料表 S4，四类数据质量标准 | `docs/standards.md` | | |
| 表 II，五类测评方法的比较 | `docs/framework_zh.md` | | |
| 表 III，54 个公开数据集 | `results/table_sizes.json`，`results/results_sizes_native.json`，`results/label_errors.json`，`results/results_audioset_labels.json`，`results/case_tep.json`，`results/results_rieth.json`，`results/results_taxi.json`，`results/corpus_stats.json`，`results/results_cleanml.jsonl`，`results/results_datacomp.jsonl`，`results/results_wilds.jsonl`，`results/results_multimodal.jsonl` | `analysis/datasets.py`，`analysis/big_tables.py` | `python analysis/print_tables.py --latex` |
| 表 IV，各数据集的测评结果 | `results/tables_summary.json`，`results/static_native.json`，`results/corpus_static.json`，`results/dataset_docs.json`，`results/results_decision_fine.jsonl`，`results/results_versions.jsonl`，`results/results_cleanml.jsonl`，`results/results_corpus.jsonl`，`results/results_corpus_val.jsonl`，`results/results_taxi.json`，`results/results_datacomp.jsonl`，`results/results_mirflickr.jsonl`，`results/case_tep.json`，`results/results_rieth.json`，`results/results_wilds.jsonl`，`results/results_synth.jsonl`，`results/results_vision.jsonl`，`results/results_fair.json`，`results/results_multimodal.jsonl`，`results/label_errors.json`，`results/cleanml_static.json`，`results/results_audioset_labels.json`，`results/results_decision.jsonl`，`results/results_fidelity.json`，`results/results_multimodal_fine.jsonl` | `analysis/datasets.py`，`analysis/big_tables.py` | `python analysis/print_tables.py --latex` |
| 表 V，数据改变与任务效用的代表性证据 | `docs/published_results.md` | | |
| 表 VI，10 项标准 402 个条款的证据层级 | `data/requirements/items.jsonl` | `analysis/requirement_levels.py` | `python analysis/requirement_levels.py` |
| 表 VII，常见前提、实证发现与测评准则 | `results/insights_summary.json`，`results/tables_summary.json`，`data/requirements/items.jsonl` | `analysis/insights.py`，`analysis/requirement_levels.py` | 数字、表格和图 |
| 正文中的数字 | `results/numbers_*.json`，`results/tables_summary.json`，`results/insights_summary.json`，`results/results_random_delete.jsonl`，`results/results_synth_budget.jsonl` | `analysis/summaries.py`，`analysis/insights.py`，`study/run_random_delete.py`，`analysis/make_numbers.py` | 数字、表格和图 |
| 论文中计算得到的数字 | | `hqd_assess/`，`tests/test_paper_numbers.py` | `pytest tests/test_paper_numbers.py` |
