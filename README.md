<h1 align="center">HQDBench</h1>

<p align="center"><b>A benchmark for task-oriented data quality assessment of heterogeneous datasets</b></p>

<p align="center">
  <a href="README.md"><img alt="English" src="https://img.shields.io/badge/English-0969DA?style=for-the-badge"></a>
  <a href="README_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-6E7781?style=for-the-badge"></a>
</p>

HQDBench tests whether the quality score of a dataset predicts its utility for a downstream task. It pairs 54 public datasets with candidate versions, static quality scores and the records of 46,304 model trainings, and it holds our coding of 402 requirement clauses of 10 data quality standards by the evidence level they require. Static scores, error detectors and version-selection rules are scored against the recorded task outcomes and the clean tables without retraining.

<p align="center"><img src="docs/assets/hqd_bench_overview.png" width="860" alt="Application background, basic concepts and assessment levels of HQDBench"></p>

## Overview

| Group of datasets | Datasets | Records |
|---|---:|---:|
| Tables with benchmark errors | 11 | 299,122 |
| Tables with real errors | 13 | 589,415 |
| Image labels | 2 | 120,000 |
| Language-model corpora | 2 | 1,564,345 |
| Multimodal data | 2 | 530,671 |
| Synthetic data | 3 | 350,000 |
| Dynamic data | 1 | 259,287,888 |
| Evaluation protocol | 6 | 15,971,700 |
| Data leakage | 3 | 24,000 |
| Test-set labels | 10 | 60,585,386 |
| Detector estimates | 1 | 5,000 |
| Total | 54 | 339,327,527 |

The 54 datasets cover relational tables, industrial time series, images, text, image-text pairs and audio. [docs/datasets.md](docs/datasets.md) lists the source, license, use and download command of every dataset, and [docs/benchmark.md](docs/benchmark.md) gives the seven research questions, the tracks with their scripts and the main findings.

## Installation

```bash
git clone https://github.com/qzkinhit/HQDataset-Assessment.git
cd HQDataset-Assessment
pip install -r requirements.txt     # all tracks
pip install .                       # only the package hqd_assess, which needs NumPy and SciPy
```

## Quick start

```bash
python examples/evaluate_rule.py                     # leaderboard of version-selection rules on the recorded runs
python examples/tep_assessment.py                    # static scan, label check, split check and quality claims on classic TEP
python examples/table_claims.py --table hospitals    # error rates, sample check, calibration, version choice and judgement
python analysis/print_tables.py                      # main results per dataset
pytest
```

The examples and the tests run on the data in the repository.

## Leaderboard of version-selection rules

A rule picks one of up to 15 candidate versions in each of 550 groups (11 tables with benchmark errors, 5 model families and 10 seeds, 8,100 recorded runs in `results/results_decision_fine.jsonl`). Its score is the mean test gain over the raw table, in points of Macro-F1 for classification and of $R^2$ for regression.

| Rule | What it reads | Classification | Regression |
|---|---|---:|---:|
| Static rule | Error rates of each version | 1.28 | 17.37 |
| Repair half of the dirty records, the example `my_rule` | Nothing | 0.31 | 7.04 |
| Task test, $n=25$ | Validation score on 25 records | 2.47 | 17.46 |
| Task test, $n=100$ | Validation score on 100 records | 3.01 | 18.26 |
| Task test, $n=400$ | Validation score on 400 records | 3.21 | 18.76 |
| Task test, $n=800$ | Validation score on 800 records | 3.25 | 18.75 |
| Best in hindsight | Test scores, an upper reference | 3.91 | 19.05 |

`python examples/evaluate_rule.py` prints this table. To add a rule, edit `my_rule` in that file. The rule receives the candidate versions of a group without their test scores and returns the version to train on.

## Evaluate a new method

- **Version-selection rules and static scores.** Edit `my_rule` in `examples/evaluate_rule.py`. A static score enters as the rule that picks the version with the best score.
- **Error detectors and error-rate estimators.** Add the boolean mask of a detector to the detector flags of the 11 tables with benchmark errors, and `study/run_detectors.py` scores it against the true errors.
- **Cleaning methods, filters and generators.** Add a candidate version to a track and run the job runner of that track.

[docs/reproduce.md](docs/reproduce.md#interfaces-for-new-methods) describes the input of each interface.

## The package `hqd_assess`

The package holds pure functions without file or network access. [docs/framework.md](docs/framework.md) arranges them into a six-stage workflow (Algorithms 1 to 6).

| Module | Content |
|---|---|
| `claim` | `QualityClaim`, `Estimate`, `UsageContext`, `DatasetVersion`, `AssessmentLevel`, `minimum_level`, `task_gain` |
| `scoring` | Scores of GB/T 48562-2026, `SUB_INDICATORS`, single-item floors, model fit |
| `sampling` | Sample sizes, Wilson and Jeffreys intervals, `rogan_gladen`, `calibrate_error_rate` (Algorithm 1) |
| `split_check` | Group and window overlap, `check_split_independence` (Algorithm 2) |
| `selection` | `select_version` (Algorithm 3), `static_rule`, `hindsight_best`, `replay_rules` |
| `interaction` | `interaction_test` (Algorithm 4), `paired_flags`, `additivity_counterexample` |
| `judge` | `judge` (Algorithm 5) |
| `renewal` | `renew` (Algorithm 6), `stages_to_redo`, `violation_trigger`, `trigger_counts` |

```python
from hqd_assess import (AssessmentLevel, Estimate, QualityClaim, Requirement, UsageContext, judge, minimum_observed_rate,
                        model_application_score, model_fit_value, proportion_sample_size, single_item_floor,
                        wilson_interval)

print(proportion_sample_size(0.9, 0.02))                    # 865 records for a half-width of 2 points
print(single_item_floor(8), single_item_floor(4))           # floors 0.2 and 0.6 of one item at 90 points
print(minimum_observed_rate(0.96, 4000))                    # 0.96625 reaches a lower bound of 96 percent
print(model_application_score(model_fit_value(0.697, 0.8))) # 87.9 points fail the pass line

usage = UsageContext("fault diagnosis", "Macro-F1", "split by run", ("random forest",), "base mode")
low, high = wilson_interval(3865, 4000)
safety = QualityClaim("TEP test set", "safety conformity", "share of safe records", Estimate(3865 / 4000, low, high, "Wilson"),
                      AssessmentLevel.L3, usage)
fit = QualityClaim("TEP test set", "model fit", "Macro-F1 by run", Estimate(0.636), AssessmentLevel.L4, usage)
verdict = judge([Requirement(safety, AssessmentLevel.L3, 0.96)], [Requirement(fit, AssessmentLevel.L4, 0.80)])
print(verdict.passed, verdict.records[0].below_threshold)   # False True
print(fit)
```

## Reproduce the results

```bash
DIR=downloads
scripts/download_data.sh $DIR                           # about 17 GiB from the official sources
# run the tracks with the commands in docs/reproduce.md, then
python analysis/summaries.py results
python analysis/make_numbers.py results                 # every number of the paper as JSON
python analysis/print_tables.py --latex                 # Tables III and IV of the paper
python figures/plot_results.py results figures/plots    # the panels of Figures 4 to 8
```

[docs/reproduce.md](docs/reproduce.md) lists the commands of every track and the result file and script behind each figure and table of the paper. The job runners append to their result files and skip finished jobs, so a run can stop and resume. The test predictions of the image runs and the scores of the corpus documents are attached to Release [v1.0](https://github.com/qzkinhit/HQDataset-Assessment/releases/tag/v1.0).

## Repository structure

```
hqd_assess/                     the method package
examples/                       scoring rules on the recorded runs, assessments of classic TEP and of one table
case_tep/ big/ study/ native/   scripts of the assessment tracks
corpus/ llm/                    scripts of the corpus track and of the language model baselines
analysis/                       summaries of the runs, the numbers and tables of the paper
figures/                        the result figures
results/                        result records of the runs
data/                           small data files, see data/README.md
scripts/download_data.sh        download commands for the datasets
tests/                          tests of the package, the stored results and the numbers of the paper
docs/                           documentation
```

| Document | Content |
|---|---|
| [docs/benchmark.md](docs/benchmark.md) | Scale, research questions, dataset groups, tracks and scripts, main findings, assessment levels |
| [docs/reproduce.md](docs/reproduce.md) | Commands of every track, interfaces for new methods, result files, sources of each figure and table |
| [docs/datasets.md](docs/datasets.md) | Source, license, use, scale, errors and download of every dataset |
| [docs/framework.md](docs/framework.md) | Definitions, assessment levels and the six-stage workflow of `hqd_assess` |
| [docs/parameters.md](docs/parameters.md) | Model settings, splits and preprocessing by script, and the runs stored per result file |
| [docs/standards.md](docs/standards.md) | The 10 standards and the levels of their indicators |
| [docs/tools.md](docs/tools.md), [docs/published_results.md](docs/published_results.md) | Comparison of tools, published results on static quality and task utility |
| [docs/literature_search.md](docs/literature_search.md) | Queries and counts of the literature search |
| [docs/release_assets.md](docs/release_assets.md) | Content of the release archives |
| [docs/supplement.pdf](docs/supplement.pdf) | Supplemental material of the paper |

## Citation

```bibtex
@misc{hqdbench2026,
  title  = {Task-Oriented Data Quality Assessment of Heterogeneous Datasets: A Survey and Benchmark},
  author = {Zekai Qian and Xiaoou Ding and Muyun Zhou and Yafeng Tang and Hongzhi Wang and Chen Wang},
  year   = {2026},
  note   = {HQDBench, https://github.com/qzkinhit/HQDataset-Assessment}
}
```

## License

The code, documents and result records are under the MIT license in `LICENSE`. Data keep the terms of their sources, which `docs/datasets.md` lists per dataset. `data/tep/LICENSE` is the license text of the classic TEP distribution.

## References of the benchmarks

- M. Abdelaal, C. Hammacher, H. Schöning. REIN: a comprehensive benchmark framework for data cleaning methods in ML pipelines. The 26th International Conference on Extending Database Technology, pp. 499-511, 2023.
- X. Ding, Z. Qian, H. Wang, et al. UniClean: a scalable data cleaning solution for mixed errors based on unified cleaners and optimized cleaning workflow. Proc. VLDB Endow., vol. 18, no. 11, pp. 4117-4130, 2025. Benchmark at https://github.com/qzkinhit/UniClean-bench-Result.
- P. Li, X. Rao, J. Blase, et al. CleanML: a study for evaluating the impact of data cleaning on ML classification tasks. 37th IEEE International Conference on Data Engineering, pp. 13-24, 2021.
