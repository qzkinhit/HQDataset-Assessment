# HQD-Bench

**A benchmark for task-oriented data quality assessment of heterogeneous datasets**

HQD-Bench tests whether the quality score of a dataset predicts its utility for a downstream task. It codes 402 requirement clauses of 10 data quality standards by the evidence level they require, and it pairs 54 public datasets in 11 groups, about $3.39\times 10^8$ records in six modalities, with candidate versions, static quality scores and the records of 46,304 model trainings. A static score, an error detector, a corpus filter or a version-selection rule can therefore be scored against task outcomes on the same data without retraining.

The benchmark accompanies the paper *Task-Oriented Data Quality Assessment of Heterogeneous Datasets: A Survey and Benchmark*, which organizes standards and assessment methods by five assessment levels and reports the findings below. The Chinese version of this page is [README_zh.md](README_zh.md).

<p align="center"><img src="docs/assets/hqd_bench_overview.png" width="860" alt="Application background, basic concepts and assessment levels of HQD-Bench"></p>

## At a glance

| Item | Scale |
|---|---|
| Datasets | 54 public datasets in 11 groups, about $3.39\times 10^8$ records |
| Modalities | Relational tables, industrial time series, images, text, image-text pairs and audio |
| Research questions | Six, RQ1 to RQ6, listed under [Benchmark tasks](#benchmark-tasks) |
| Runs | 46,304 model trainings (each configuration counted once), about 770 hours of run time recorded in the result files, on a 64-core CPU server and A6000 GPUs |
| Standards | 402 requirement clauses of 10 standards, coded by evidence level in two independent rounds |
| Literature | 22 search queries on Semantic Scholar from 2010 to November 2026, 52,213 hits, 21,835 distinct papers retrieved by citation count, see [docs/literature_search.md](docs/literature_search.md) |
| Downloads | About 17 GiB from 147 files of the official sources, fetched by `scripts/download_data.sh`, besides the files in `data/` |
| Assessment practices | 66 practices from the five method families of the paper |
| Code | About 7200 lines of Python for the assessment and the package `hqd_assess`, and 165 tests |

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

A static scan over a whole table counts its records. `analysis/big_tables.py` computes the records per dataset from the result files.

## Benchmark tasks

Each research question fixes the data, the candidate versions or the protocol and the downstream task, and compares what a static check reports with what the task shows.

| Question | What is tested | Data | Main measure | Scripts |
|---|---|---|---|---|
| RQ1 | Does the static score deficit predict the gain of full repair, how do partial-repair curves differ across models, and what does a task test on $n$ validation records gain over the static rule | 11 tables with benchmark errors | Task score of each candidate version, gain over the static rule | `study/run_real_tables.py`, `study/run_tables_fine.py`, `study/run_decision.py`, `study/run_decision_fine.py` |
| RQ2 | How does full repair compare with full deletion and with random deletion of as many records, do operations flip sign across models, and are repairs of several error types additive | The same tables, 13 CleanML tables with real errors, CIFAR-10N and CIFAR-100N | Paired gains, corrected resampled t test and Benjamini-Yekutieli correction | `study/run_real_tables.py`, `study/run_random_delete.py`, `native/run_cleanml.py`, `study/run_vision.py` |
| RQ3 | How far do split rules, window lengths and fault-onset labels move the 90-point model-application verdict, and do independent runs matter more than records within runs | Classic TEP, Rieth TEP | Macro-F1 under each protocol | `case_tep/run_case.py`, `case_tep/run_windows.py`, `big/run_rieth.py`, `big/run_rieth_models.py` |
| RQ4 | Do record-level scores or in-distribution test sets reveal narrowed coverage and distribution shift, compared with leakage and test-label errors, and how do regime shifts and scale change rule filtering on a 72-month record stream | CIFAR-100 superclasses, WILDS, CIFAR-10.1, ciFAIR, ten test sets of Northcutt et al., NYC taxi records | Accuracy on seen and unseen classes, in-distribution and shifted scores, $R^2$ by training month | `study/run_vision.py`, `native/run_camelyon.py`, `native/run_civilcomments.py`, `study/fair.py`, `native/label_errors.py`, `big/run_taxi.py` |
| RQ5 | Do perplexity, rule, deduplication and language-model filters keep their ranking across model scales and reference corpora, how do filters on image-text pairs act, and do fidelity metrics follow the task score of synthetic images | C4, DCLM, DataComp, MIRFLICKR-25000, COCO, EDM, DDPM, CIFAKE | Held-out loss against random selection, Recall@5, accuracy on CIFAR-10 and CIFAR-10.1 | `corpus/run_corpus.py`, `native/run_datacomp.py`, `native/run_mirflickr.py`, `study/run_synth.py`, `native/fidelity.py` |
| RQ6 | How close do detector-based estimators come to the true error rate and how often do their 95% intervals cover it, can similarity thresholds estimate matched shares, and can a language model repair tables or check labels | 11 tables with benchmark errors, COCO, 20 News, IMDB | Mean absolute error and interval coverage, cell F1 and task gain | `study/run_detectors.py`, `study/run_multimodal.py`, `llm/` |

The requirement audit codes the 402 clauses in `data/requirements/items.jsonl` by the evidence level each clause needs and the level its inputs give, and `analysis/requirement_levels.py` summarizes them.

## Main findings

| | Common premise | Finding on HQD-Bench | Assessment rule |
|---|---|---|---|
| F1 | A higher static score means a better version | Across tables, the score deficit does not reliably predict the repair gain ($\rho=0.43$ for classification, $-0.80$ for regression). The highest-scoring version falls more than 0.02 below the raw data on Sensor and KDD. The few pairs where the static rule loses more than 0.05 carry 83% of its Macro-F1 regret and 66% of its $R^2$ regret | Screen gross defects by score, and run a small task test where errors can break a dependency the task needs |
| F2 | Deleting dirty tuples is safe, and repairs add up | Deleting all dirty tuples loses significantly to random deletion of as many tuples on Bike and Soccer, and on Bike it keeps no tuple from February to July. Both significant interactions on trees are negative, and all 4 positive ones occur on other models | Compare the retained with the full data before deleting, and name the model class in each claim |
| F3 | The split is neutral, and scale counts records | The split unit alone decides whether a model-application score can pass 90 points and makes 4 of 5 model families favor the longest window. Held-out patients lower Camelyon17 accuracy from 0.987 under a random split of patches to 0.924, and held-out players lower the Macro-F1 of the raw Soccer table from 0.980 to 0.501, where full repair then gains 16.9 points instead of 2.0 and the static rule matches or beats the task test on Flights, Hospitals and Soccer. Drawing the 480 records of each class equally from five runs instead of one gives GB 1.6 times the gain of 16 times more records per class from 480 runs | Fix the split, the label onset and the independent unit before scoring |
| F4 | A held-out test set exposes data defects, and fresh or more data win | Scores on uncovered or shifted data fall by 0.080 to 0.686 while record-level static scores stay above 99. Matched 10K taxi records beat 0.8M shifted ones | Test unseen subgroups and shifted data, attach a validity window and test again after drift alarms |
| F5 | Lower perplexity, higher language-model ratings and denser samples mean better data | Low-perplexity and top-rated subsets of C4 lose on C4 and win on Wikipedia at all 8 model scales. DDPM images are 1.4 times as dense as real ones yet train worse models than EDM images | State the reference corpus with every proxy, and judge synthetic data by recall and coverage |
| F6 | A strong detector or language model can measure the error rate | Detector-based estimates can be accurate and their intervals wrong. Interval coverage falls as the detector gets stronger ($\rho=-0.49$). The cell F1 of language-model repair shows no rank correlation with the task gain ($\rho=0.06$) | Use detector flags as strata of a labeled sample, and check language-model edits on a sample |
| F7 | Scored standards and full documentation ensure rigor | 84.1% of 402 clauses rest on declarations or item-by-item checks, and none of the 94 scored items states a sampling plan | Require sampling plans for scored items, checks of documents against data, and safety vetoes |

## Leaderboard of version-selection rules

The table task of RQ1 asks which candidate version of a dirty table to train on. `results/results_decision_fine.jsonl` stores the test scores of up to 15 candidate versions per group, namely the raw table, repair of 25% to 100% of the dirty records, repair by column, by error type and of labels, and deletion of 25% to 100% of the dirty records. The 550 groups cover 11 tables, 5 model families and 10 seeds, 8,100 runs in total. A rule picks one version per group, and its score is the mean test gain over the raw table, in points of Macro-F1 for classification and of $R^2$ for regression.

| Rule | What it reads | Classification | Regression |
|---|---|---:|---:|
| Static rule | Error rates of each version | 1.28 | 17.37 |
| Repair half of the dirty records, the example `my_rule` | Nothing | 0.31 | 7.04 |
| Task test, $n=25$ | Validation score on 25 records | 2.47 | 17.46 |
| Task test, $n=100$ | Validation score on 100 records | 3.01 | 18.26 |
| Task test, $n=400$ | Validation score on 400 records | 3.21 | 18.76 |
| Task test, $n=800$ | Validation score on 800 records | 3.25 | 18.75 |
| Best in hindsight | Test scores, an upper reference | 3.91 | 19.05 |

`python examples/evaluate_rule.py` prints this table. To add a rule, edit `my_rule` in that file.

## Quick start

```bash
pip install -r requirements.txt
python examples/evaluate_rule.py                     # leaderboard of version-selection rules on the recorded runs
python examples/tep_assessment.py                    # static scan, label check, split check, claims
python examples/table_claims.py --table hospitals    # error rates, audit, calibration, version choice, judgement
python analysis/print_tables.py                      # main results per dataset
pytest
```

The examples and the tests run on the data of the repository.

## Evaluate a new method

HQD-Bench keeps the test score of every candidate version and the clean counterpart of every table with benchmark errors, so two kinds of methods are scored without training a model.

**Version-selection rules and static scores.** A rule receives the candidate versions of one group as a dictionary from `(action, share)` to a run record, which holds the error rates `rate_missing`, `rate_domain`, `rate_value` and `rate_label`, the training size `n_train` and the validation scores `val` by sample size. The evaluator removes `test` and the full-test score `score` from the copy it passes, so a rule never sees test results, and the rule returns the key of the version to train on. A static quality score enters as the rule that picks the version with the best score.

**Error detectors and error-rate estimators.** The `detect` stage of `study/run_detectors.py` writes `flags/<table>.npz` with the true cell errors `E` of shape `(N, m)`, the label errors `yE` of shape `(N,)` and the boolean masks `D1`, `D2_iqr`, `D2_3sd`, `D3`, `D4` and `D5`. Here `m` counts the feature columns without the label column, `D4` has shape `(N,)` and the other masks have shape `(N, m)`, and a new detector enters as a boolean mask of either shape under a new key. The `measure` stage reads every key other than `E` and `yE`, plus `D6` from `flags/<table>.raha.npz` if that file exists, computes cell estimates from the `(N, m)` masks and record estimates from these masks reduced with `any(axis=1)` together with the `(N,)` masks. When `yE` contains errors, the stage also evaluates records with feature or label errors. It scores the direct, Rogan-Gladen, stratified, pooled and post-stratified estimators against the true error rate, next to the six unsupervised masks of the paper. The `check` stage checks the estimators and stored detection results.

```bash
DIR=downloads
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage detect
# add the mask of the new detector to $DIR/detectors/flags/<table>.npz
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage measure
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage check
```

A new cleaning method, filter or generator enters as a new candidate version of a track and is scored by the job runner of that track, see [Reproduce the paper](#reproduce-the-paper).

## Assessment levels

Section II of the paper writes a quality claim about a dataset as a six-tuple of object, dimension, measure, estimate with uncertainty, assessment level and usage context. The level records how a conclusion is obtained, and the paper organizes standards and methods by these five levels.

| Level | Name | What is done |
|---|---|---|
| L1 | Declared | The provider states a property in its documents |
| L2 | Matched | Statements or rules are compared with the data, logs and lineage |
| L3 | Measured | A defined estimator is computed on the data with its uncertainty |
| L4 | Task-tested | A given model is trained on the dataset and task utility is measured on held-out data |
| L5 | Interventional | One aspect of the data changes while the other conditions stay fixed, and the downstream results are compared |

The running example is the classic Tennessee Eastman fault-diagnosis benchmark. It has no missing values and almost no duplicates, so its record-level score is near full marks. On the same files the Macro-F1 of one random forest moves by 0.172 when the split changes at the same training size and on the same test rows, every test window of a random window split shares rows with training windows, and labels taken from file names mark 16.7 percent of each test fault file wrongly.

[docs/framework.md](docs/framework.md) summarizes the definitions of the paper and organizes the functions of `hqd_assess` into a six-stage workflow (Algorithms 1 to 6).

## The package `hqd_assess`

The package holds pure functions without file or network access, and it needs NumPy and SciPy. Run the code from the repository root, or install it with `pip install .`.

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

## Datasets

[docs/datasets.md](docs/datasets.md) has one entry per dataset with its official source, the license as stated by the source, its use and the download command. The tables with benchmark errors and the 44 classic TEP files are in `data/`, except the two CSV files of Mercedes, which the Kaggle competition rules keep from redistribution. Saved from the REIN benchmark as `data/tables/mercedes/dirty_index.csv` and `clean_index.csv`, they are read like the other tables, and the tests pass without them. `data/` also holds the ciFAIR lists and the reviewer votes of the test-set label errors. `scripts/download_data.sh DIR` downloads the other datasets from their public hosts into `DIR`, and `scripts/download_data.sh DIR rieth taxi` selects some of them. All links of the script were tested on 7 November 2026.

| Group | Datasets |
|---|---|
| Tables with benchmark errors, from [REIN](https://github.com/mohamedyd/rein-benchmark) and UniClean | [Adult](https://archive.ics.uci.edu/dataset/2/adult), [Beers](https://www.kaggle.com/datasets/nickhould/craft-cans), [Breast Cancer](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original), [Flights](http://lunadong.com/fusionDataSets.htm), [Hospitals](https://github.com/BigDaMa/raha), [SmartFactory](https://www.kaggle.com/datasets/inIT-OWL/high-storage-system-data-for-energy-optimization), [Soccer](https://db.unibas.it/projects/bart/), [Bike](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), [Mercedes](https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/data), [NASA](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise), [Soil Moisture](https://github.com/felixriese/hyperspectral-soilmoisture-dataset) |
| Tables with real errors, from [CleanML](https://github.com/chu-data-lab/CleanML) | Airbnb, Citation, Company, Credit, EEG, KDD, Marketing, Movie, Restaurant, Sensor, Titanic, University, USCensus |
| Image labels | [CIFAR-10N, CIFAR-100N](https://github.com/UCSC-REAL/cifar-10-100n) on [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html) |
| Language-model corpora | [C4](https://huggingface.co/datasets/allenai/c4), [DCLM pool](https://huggingface.co/datasets/mlfoundations/dclm-pool-1b-1x), [DCLM baseline](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0), [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) as a reference, a five-domain pool from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and four other sources |
| Multimodal data | [DataComp](https://huggingface.co/datasets/mlfoundations/datacomp_small), [MIRFLICKR-25000](https://press.liacs.nl/mirflickr/), [COCO val2017](https://cocodataset.org/#download) |
| Synthetic data | [EDM images](https://github.com/wzekai99/DM-Improves-AT), [DDPM images](https://github.com/google-deepmind/deepmind-research/tree/master/adversarial_robustness), [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) |
| Dynamic data | [NYC TLC yellow taxi records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) |
| Evaluation protocol | [Classic TEP](http://web.mit.edu/braatzgroup/links.html), [Rieth TEP](https://doi.org/10.7910/DVN/6C3JR1), [Camelyon17 and CivilComments](https://wilds.stanford.edu/datasets/), [CIFAR-10.1](https://github.com/modestyachts/CIFAR-10.1), CIFAR-100 superclasses |
| Near duplicates | [ciFAIR-10, ciFAIR-100](https://cvjena.github.io/cifair), the near-duplicate groups of C4 |
| Test-set labels | [Northcutt et al.](https://github.com/cleanlab/label-errors) on MNIST, CIFAR-10, CIFAR-100, Caltech-256, ImageNet, QuickDraw, 20 News, IMDB, Amazon, AudioSet |

## Tracks and scripts

| Track | Data | Errors | Question | Scripts |
|---|---|---|---|---|
| Tables | 11 tables with dirty and clean versions | Benchmark | Does the score of the standard determine the task score, are repairs additive, how do shares of repair and deletion act | `study/run_real_tables.py`, `study/run_tables_fine.py` |
| Version choice | The same tables | Benchmark | What does a task test on $n$ records gain over the static rule, with rows or whole entities held out | `study/run_decision.py`, `study/run_decision_fine.py`, `study/run_decision_group.py` |
| Cleaning methods | 13 CleanML tables | Real | Which cleaning method of the benchmark a task test selects | `native/clean_cleanml.py`, `native/run_cleanml.py` |
| Detectors | The same 11 tables | Benchmark | How close do detectors and samples come to the true error rate | `study/run_detectors.py` |
| Running example | Classic TEP | Protocol | How far do split, window length and labels move a score | `case_tep/run_case.py`, `case_tep/run_windows.py` |
| Independent runs | Rieth TEP, 15.33 million records | Protocol | Does the number of independent runs matter at a fixed number of records | `big/run_rieth.py`, `big/run_rieth_models.py` |
| Time | NYC TLC yellow taxi records, 72 months, 259 million records | Real | Do rule violations follow the change of task utility, what do filtering and scale recover | `big/run_taxi.py` |
| Human label errors | CIFAR-10N, CIFAR-100N | Real | How do repair and deletion of human label errors act | `study/run_vision.py` |
| Coverage | CIFAR-100 superclasses | Coverage | How does a missing subpopulation act against the same loss of scale | `study/run_vision.py` |
| Near duplicates | ciFAIR lists on the CIFAR test sets | Benchmark | How much of a test score comes from images with a near duplicate in training | `study/fair.py` |
| Distribution shift | WILDS Camelyon17, CivilComments | Real | How far do hospital and subgroup shifts move a score | `native/prep_camelyon.py`, `native/run_camelyon.py`, `native/run_civilcomments.py` |
| Web corpus | C4 shards with Wikipedia as a reference, DCLM corpora | Real | Does the lowest perplexity select better text, under which criterion and scale | `corpus/run_corpus.py`, `native/prep_dclm.py` |
| Leakage and corpus defects | Five-domain text pool | Constructed | What does a benchmark with leaked test data report | `study/run_text.py` |
| Image-text | COCO val2017 | Constructed | Retrieval under one defect, error of a similarity proxy | `study/run_multimodal.py` |
| Image-text pools | DataComp shard, MIRFLICKR-25000 | Real | How do filters on pairs act on retrieval | `native/run_datacomp.py`, `native/embed_mirflickr.py`, `native/run_mirflickr.py` |
| Synthetic images | EDM, DDPM and CIFAKE images, CIFAR-10.1 | Real generators | What do synthetic training images score on real test sets, do fidelity scores follow the task score | `study/run_synth.py`, `native/fidelity.py` |
| Test-set label errors | Ten test sets of Northcutt et al. | Real | How far do reviewed labels move a test score | `native/label_errors.py` |
| Language model baselines | The tables, C4 and three test sets | As above | What do a repair, a corpus judge and a labeller based on a language model reach | `llm/`, see `llm/README.md` |

## Reproduce the paper

Each script takes its paths from the command line or from the environment variables `HQD_ROOT`, `HQD_POOL` and `HQD_CORPUS`, and the defaults are relative to the repository, with `downloads/` for downloaded data and `results/` for result files. The job runners append to their result file and skip finished jobs, so a run can stop and resume. `--procs`, `--threads`, `--gpus` and `--per-gpu` set the hardware use. `docs/parameters.md` lists the settings. The commands run from the repository root.

```bash
pip install -r requirements.txt
DIR=downloads
scripts/download_data.sh $DIR

# Tables and version choice
python study/run_real_tables.py
python study/run_tables_fine.py
python study/run_decision.py
python study/run_decision_fine.py
python study/run_decision_group.py                    # flights, hospitals and players held out whole
python study/run_random_delete.py --seeds 20             # the published results use 20 seeds
python analysis/tables_summary.py results/results_real_tables.jsonl > results/tables_summary.json
python analysis/table_sizes.py data/tables results/table_sizes.json

# Detectors on the same tables
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage detect
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage raha    # needs the raha package
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage measure
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage check
cp $DIR/detectors/results_detectors.jsonl $DIR/detectors/detectors_summary.json $DIR/detectors/sanity_detectors.json results/
python analysis/validate_detector_intervals.py --flags-dir $DIR/detectors/flags --previous-results results/results_detectors.jsonl --skip-enumeration --output-dir $DIR/intervals
cp $DIR/intervals/results_finite_population.jsonl results/

# Classic TEP
python case_tep/run_case.py
python case_tep/run_windows.py
python case_tep/make_traces.py data/tep results/tep_traces.json

# Rieth TEP and taxi records
python big/run_rieth.py --seeds 5
python big/run_rieth_models.py
python big/run_taxi.py
python big/run_taxi.py --sizes 100000 --out results/results_taxi_100k.json
python big/run_taxi.py --sizes 10000,30000,300000,3000000 --out results/results_taxi_sizes.json

# Job lists of the GPU tracks, jobs per card come from study/gpu_pool.py
export HQD_ROOT=$DIR HQD_POOL=$DIR/processed HQD_CORPUS=$DIR/corpus
mkdir -p jobs
python study/make_jobs.py jobs
python corpus/make_jobs_corpus.py jobs/corpus.jsonl
python native/make_jobs_native.py jobs/synth.jsonl jobs/dclm.jsonl

# Human label errors, coverage and near duplicates
python study/prep_vision.py $DIR $DIR/cifar_n $DIR/cifar-10-python.tar.gz
python study/gpu_pool.py --jobs jobs/vision.jsonl --script study/run_vision.py --out results/results_vision.jsonl
python study/gpu_pool.py --jobs jobs/vision_fine.jsonl --script study/run_vision.py --out results/results_vision_fine.jsonl
python study/coverage_reference.py --root $DIR --results results/results_vision.jsonl --out results/results_vision_coverage_ref.json   # accuracy of the full-coverage models on the fine classes that smaller shares leave out
python study/fair.py $DIR results/results_fair.json

# Synthetic images, fidelity and the replay of the image versions
python native/prep_native.py $DIR $DIR/cifar10_real.npz
python study/gpu_pool.py --jobs jobs/synth.jsonl --script study/run_synth.py --out results/results_synth.jsonl
python study/gpu_pool.py --jobs jobs/synth_budget.jsonl --script study/run_synth.py --out results/results_synth_budget.jsonl
python study/embed_cifar.py --npz $DIR/cifar10_real.npz --out $DIR/cifar10_clip.npz
python native/fidelity.py --out results/results_fidelity.json
python native/replay_versions.py $DIR results/results_versions.jsonl

# Web corpus and DCLM
python corpus/prep_corpus.py --dir $DIR/corpus --out $DIR/corpus
cp $DIR/corpus/corpus_stats.json results/corpus_stats.json
python corpus/static_corpus.py $DIR/corpus results/corpus_static.json
python native/prep_dclm.py $DIR/corpus/tok/tokenizer.json $DIR $DIR/corpus
python corpus/run_corpus.py --job '{"mode": "ppl"}' --out /dev/null
python study/gpu_pool.py --jobs jobs/corpus.jsonl --script corpus/run_corpus.py --out results/results_corpus.jsonl
python study/gpu_pool.py --jobs jobs/dclm.jsonl --script corpus/run_corpus.py --out results/results_corpus.jsonl

# Text pool
python study/run_text.py --job '{"mode": "ppl"}' --out /dev/null
python study/gpu_pool.py --jobs jobs/text.jsonl --script study/run_text.py --out results/results_text.jsonl
python study/gpu_pool.py --jobs jobs/text_fine.jsonl --script study/run_text.py --out results/results_text_more.jsonl

# COCO image-text pairs, and the image-text pools
python study/embed_coco.py $DIR
python study/gpu_pool.py --jobs jobs/multimodal.jsonl --script study/run_multimodal.py --out results/results_multimodal.jsonl
python study/gpu_pool.py --jobs jobs/multimodal_fine.jsonl --script study/run_multimodal.py --out results/results_multimodal_fine.jsonl
python native/run_datacomp.py --native $DIR --out results/results_datacomp.jsonl
python native/embed_mirflickr.py --native $DIR --out $DIR/mirflickr_clip.npz --device cuda
python native/run_mirflickr.py --native $DIR --feats $DIR/mirflickr_clip.npz --out results/results_mirflickr.jsonl

# CleanML tables, each table is cleaned from inside the repository of the benchmark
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

# Test-set label errors
python native/label_errors.py $DIR/label_errors $DIR/preds results/label_errors.json
python native/label_errors_audioset.py $DIR/label_errors $DIR/label_errors/class_labels_indices.csv results/results_audioset_labels.json

# Static quality scores of the native tracks, which read the result files next to the data
cp results/results_datacomp.jsonl results/results_mirflickr.jsonl results/results_fidelity.json $DIR/
python native/static_native.py --native $DIR --rieth $DIR/rieth --out results
python native/static_images.py --native $DIR --cifar100 $DIR/cifar-100-python.tar.gz --out results

# Numbers, tables and figures
python analysis/summaries.py results
python analysis/make_numbers.py results                 # every number of the text as JSON
python analysis/print_tables.py                         # plain tables per dataset
python analysis/print_tables.py --latex                 # Tables III and IV of the paper in LaTeX
python figures/plot_results.py results figures/plots    # the single panels res_*.pdf form Figures 4 to 8
python native/audit_native.py results                   # finished runs of the native tracks against their job lists
python analysis/stored_runs.py --update docs/parameters.md
```

The language model baselines have their own commands in [llm/README.md](llm/README.md). The documentation scores in `results/dataset_docs.json` come from reading the source pages named in that file, with a quotation per item.

### Where each figure and table comes from

Figures 1 to 3 and the tables that summarize standards and methods are typeset with the text of the paper, and the sources of their content are listed here. The last column names the blocks of the commands above, or a command.

| Item of the paper | Result file | Script | Commands |
|---|---|---|---|
| Figure 1, static checks, blind spots and task-verdict flip on TEP | `results/case_tep.json`, `results/tep_traces.json` | `case_tep/run_case.py`, `case_tep/make_traces.py` | `Classic TEP` |
| Figure 2, evolution of data quality management and dataset assessment | | | Works cited in the paper |
| Figure 3, application background, basic concepts and assessment levels | `docs/framework.md` | `hqd_assess/claim.py`, `hqd_assess/scoring.py` | Drawn from the definitions |
| Figure 4(a), choice of a version | `results/results_decision.jsonl`, `results/results_decision_fine.jsonl` | `study/run_decision.py`, `study/run_decision_fine.py`, `figures/plot_results.py` | `Tables and version choice`, `Numbers, tables and figures` |
| Figure 4(b), partial repair as a share of the full-repair gain | `results/results_real_tables.jsonl`, `results/results_tables_fine.jsonl` | `study/run_tables_fine.py`, `figures/plot_results.py` | `Tables and version choice`, `Numbers, tables and figures` |
| Figure 4(c), cleaning methods on the CleanML tables | `results/results_cleanml.jsonl` | `native/clean_cleanml.py`, `native/run_cleanml.py`, `figures/plot_results.py` | `CleanML tables`, `Numbers, tables and figures` |
| Figure 4(d), repair and deletion of human label errors | `results/results_vision.jsonl`, `results/results_vision_fine.jsonl` | `study/run_vision.py`, `figures/plot_results.py` | `Human label errors`, `Numbers, tables and figures` |
| Figure 5(a) to (d), gains of repair and deletion, random deletion of as many records, Spearman correlation along the repair and delete paths, joint against single repairs | `results/tables_summary.json`, `results/results_real_tables.jsonl`, `results/results_random_delete.jsonl` | `study/run_real_tables.py`, `study/run_random_delete.py`, `analysis/tables_summary.py`, `figures/plot_results.py` | `Tables and version choice`, `Numbers, tables and figures` |
| Figure 6(a), protocol against data errors | `results/tables_summary.json`, `results/case_tep.json` | `case_tep/run_case.py`, `figures/plot_results.py` | `Classic TEP`, `Numbers, tables and figures` |
| Figure 6(b), independent runs | `results/results_rieth.json`, `results/results_rieth_models.jsonl` | `big/run_rieth.py`, `big/run_rieth_models.py`, `figures/plot_results.py` | `Rieth TEP and taxi records`, `Numbers, tables and figures` |
| Figure 6(c), error-rate estimates and intervals | `results/results_detectors.jsonl`, `results/results_finite_population.jsonl` | `study/run_detectors.py`, `analysis/validate_detector_intervals.py`, `figures/plot_results.py` | `Detectors on the same tables`, `Numbers, tables and figures` |
| Figure 6(d), cells repaired and damaged by Qwen | `results/results_llm_cells.json`, `results/results_llm_tables.jsonl` | `llm/repair_tables.py`, `llm/score_tables.py`, `figures/plot_results.py` | [llm/README.md](llm/README.md), `Numbers, tables and figures` |
| Figure 7(a), coverage of fine classes | `results/results_vision.jsonl`, `results/results_vision_coverage_ref.json` | `study/run_vision.py`, `study/coverage_reference.py`, `figures/plot_results.py` | `Human label errors`, `Numbers, tables and figures` |
| Figure 7(b), (c), $R^2$ by training month, rule violations | `results/results_taxi.json`, `results/results_taxi_monthly.json` | `big/run_taxi.py`, `figures/plot_results.py` | `Rieth TEP and taxi records`, `Numbers, tables and figures` |
| Figure 7(d), training size and time | `results/results_taxi.json`, `results/results_taxi_100k.json`, `results/results_taxi_sizes.json` | `big/run_taxi.py`, `figures/plot_results.py` | `Rieth TEP and taxi records`, `Numbers, tables and figures` |
| Figure 8(a), (b), filters on C4 and by model size | `results/results_corpus.jsonl` | `corpus/run_corpus.py`, `figures/plot_results.py` | `Web corpus and DCLM`, `Numbers, tables and figures` |
| Figure 8(c), synthetic images | `results/results_synth.jsonl` | `study/run_synth.py`, `figures/plot_results.py` | `Synthetic images`, `Numbers, tables and figures` |
| Figure 8(d), filters on image-text pools | `results/results_datacomp.jsonl`, `results/results_mirflickr.jsonl` | `native/run_datacomp.py`, `native/run_mirflickr.py`, `figures/plot_results.py` | `COCO image-text pairs`, `Numbers, tables and figures` |
| Table I, closest surveys | `docs/references.csv` | | |
| Table S4 of the supplement, standards of four classes | `docs/standards.md` | | |
| Table II, comparison of the five method families | `docs/framework.md` | | |
| Table III, results per dataset | `results/tables_summary.json`, `results/static_native.json`, `results/corpus_static.json`, `results/dataset_docs.json`, `results/results_decision_fine.jsonl`, `results/results_versions.jsonl`, `results/results_cleanml.jsonl`, `results/results_corpus.jsonl`, `results/results_taxi.json`, `results/results_datacomp.jsonl`, `results/results_mirflickr.jsonl`, `results/case_tep.json`, `results/results_rieth.json`, `results/results_wilds.jsonl`, `results/results_synth.jsonl`, `results/results_vision.jsonl`, `results/results_fair.json`, `results/results_multimodal.jsonl`, `results/label_errors.json`, `results/cleanml_static.json`, `results/results_audioset_labels.json`, `results/results_decision.jsonl`, `results/results_fidelity.json`, `results/results_multimodal_fine.jsonl` | `analysis/datasets.py`, `analysis/big_tables.py` | `python analysis/print_tables.py --latex` |
| Table IV, the 54 public datasets | `results/table_sizes.json`, `results/results_sizes_native.json`, `results/label_errors.json`, `results/results_audioset_labels.json`, `results/case_tep.json`, `results/results_rieth.json`, `results/results_taxi.json`, `results/corpus_stats.json`, `results/results_cleanml.jsonl`, `results/results_datacomp.jsonl`, `results/results_wilds.jsonl`, `results/results_multimodal.jsonl` | `analysis/datasets.py`, `analysis/big_tables.py` | `python analysis/print_tables.py --latex` |
| Table V, representative evidence on data changes and task utility | `docs/published_results.md` | | |
| Table VI, evidence levels of the 402 clauses of 10 standards | `data/requirements/items.jsonl` | `analysis/requirement_levels.py` | `python analysis/requirement_levels.py` |
| Table VII, premises, findings and assessment rules | `results/insights_summary.json`, `results/tables_summary.json`, `data/requirements/items.jsonl` | `analysis/insights.py`, `analysis/requirement_levels.py` | `Numbers, tables and figures` |
| Numbers in the text | `results/numbers_*.json`, `results/tables_summary.json`, `results/insights_summary.json`, `results/results_random_delete.jsonl`, `results/results_synth_budget.jsonl` | `analysis/summaries.py`, `analysis/insights.py`, `study/run_random_delete.py`, `analysis/make_numbers.py` | `Numbers, tables and figures` |
| Numbers that the paper derives by calculation | | `hqd_assess/`, `tests/test_paper_numbers.py` | `pytest tests/test_paper_numbers.py` |

## Repository layout

| Path | Content |
|---|---|
| `hqd_assess/` | The method package |
| `tests/` | Tests that reproduce every number the paper derives by calculation, and that compare the package with the stored results |
| `examples/` | `evaluate_rule.py` scores version-selection rules on the recorded runs, `tep_assessment.py` assesses classic TEP and `table_claims.py` assesses one table |
| `docs/assets/` | The overview figure |
| `docs/framework.md`, `docs/framework_zh.md` | The definitions and assessment levels of the paper, and the six-stage procedure with six algorithms that the repository documents |
| `docs/datasets.md` | Official source, license as stated by the source, use, scale, errors, download command and scripts of every dataset |
| `docs/parameters.md` | Model settings, split rules and preprocessing settings by script, and the runs stored per result file |
| `docs/release_assets.md` | The content of each release archive |
| `docs/tools.md`, `docs/published_results.md`, `docs/standards.md` | Comparison of tools, published results on static quality and task utility, standards with the levels of their indicators |
| `data/` | The small data files, see `data/README.md` |
| `case_tep/`, `big/`, `study/`, `native/`, `corpus/`, `llm/` | Scripts of the assessment tracks |
| `analysis/` | Summaries of the runs, the numbers of the paper and tables |
| `figures/` | The result figures |
| `results/` | Result records of the runs |
| `scripts/download_data.sh` | Download commands for the datasets from their sources |

## Result files

`results/` holds the result record of each track, one JSON object per run in the JSONL files and a list of runs in the JSON files. `docs/parameters.md` gives the number of scored runs per file. The files `results/numbers_*.json` hold the numbers of the text, `results/tables_summary.json` holds the summary of the table runs, `results/audit_native.json` holds the comparison of the native tracks with their job lists, `results/cleanml_static.json` holds the static error rates of the CleanML versions, `results/audit_cleanml_published.json` holds the accuracies of the CleanML runs next to the published ones, `results/results_detectors.jsonl`, `results/detectors_summary.json` and `results/sanity_detectors.json` hold the detector estimates with their summary and checks, and `results/dataset_docs.json` holds the documentation scores with their quotations. A row with an `error` field is a run that was not scored, for example a deletion that leaves fewer than 30 records.

The saved test predictions of the image runs and the scores of the corpus documents, which take GPU time to compute again, are attached to the GitHub Release [v1.0](https://github.com/qzkinhit/HQDataset-Assessment/releases/tag/v1.0). `scripts/download_data.sh DIR release` fetches and unpacks them. [docs/release_assets.md](docs/release_assets.md) lists their content.

## License

The code, documents and result records are under the MIT license in `LICENSE`. Data keep the terms of their sources, which `docs/datasets.md` lists per dataset. `data/tep/LICENSE` is the license text of the classic TEP distribution.

## Citation

```bibtex
@misc{hqdbench2026,
  title  = {Task-Oriented Data Quality Assessment of Heterogeneous Datasets: A Survey and Benchmark},
  author = {Zekai Qian and Xiaoou Ding and Muyun Zhou and Yafeng Tang and Hongzhi Wang and Chen Wang},
  year   = {2026},
  note   = {HQD-Bench, https://github.com/qzkinhit/HQDataset-Assessment}
}
```

## References of the benchmarks

- M. Abdelaal, C. Hammacher, H. Schöning. REIN: a comprehensive benchmark framework for data cleaning methods in ML pipelines. The 26th International Conference on Extending Database Technology, pp. 499-511, 2023.
- X. Ding, Z. Qian, H. Wang, et al. UniClean: a scalable data cleaning solution for mixed errors based on unified cleaners and optimized cleaning workflow. Proc. VLDB Endow., vol. 18, no. 11, pp. 4117-4130, 2025. Benchmark at https://github.com/qzkinhit/UniClean-bench-Result.
- P. Li, X. Rao, J. Blase, et al. CleanML: a study for evaluating the impact of data cleaning on ML classification tasks. 37th IEEE International Conference on Data Engineering, pp. 13-24, 2021.
