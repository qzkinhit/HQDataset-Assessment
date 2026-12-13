# Benchmark tasks, datasets and findings

<p align="center">
  <a href="benchmark.md"><img alt="English" src="https://img.shields.io/badge/English-0969DA?style=for-the-badge"></a>
  <a href="benchmark_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-6E7781?style=for-the-badge"></a>
</p>

[Back to the README](../README.md)

## Scale

| Item | Scale |
|---|---|
| Datasets | 54 public datasets in 11 groups, about $3.39\times 10^8$ records |
| Modalities | Relational tables, industrial time series, images, text, image-text pairs and audio |
| Research questions | Seven, RQ1 to RQ7, see [Research questions](#research-questions) |
| Runs | 46,304 model trainings (each configuration counted once), about 770 hours of run time recorded in the result files, on a 64-core CPU server and A6000 GPUs |
| Standards | 402 requirement clauses of 10 standards, coded by evidence level in two independent rounds |
| Literature | 22 search queries on Semantic Scholar from 2010 to November 2026, 52,213 hits, 21,835 distinct papers retrieved by citation count, see [docs/literature_search.md](literature_search.md) |
| Downloads | About 17 GiB from 147 files of the official sources, fetched by `scripts/download_data.sh`, besides the files in `data/` |
| Assessment practices | 66 practices from the five method families of the paper |
| Code | About 7200 lines of Python for the assessment and the package `hqd_assess`, and 165 tests |

## Research questions

Each research question fixes the data, the candidate versions or the protocol and the downstream task, and compares what a static check reports with what the task shows.

| Question | What is tested | Data | Main measure | Scripts |
|---|---|---|---|---|
| RQ1 | Does a lower static score predict a larger gain of full repair, how do partial-repair curves differ across models, and what does a task test on $n$ validation records gain over the static rule | 11 tables with benchmark errors | Task score of each candidate version, gain over the static rule | `study/run_real_tables.py`, `study/run_tables_fine.py`, `study/run_decision.py`, `study/run_decision_fine.py` |
| RQ2 | How does full repair compare with full deletion and with random deletion of as many records, do operations flip sign across models, and are repairs of several error types additive | The same tables, 13 CleanML tables with real errors, CIFAR-10N and CIFAR-100N | Paired gains, corrected resampled t test and Benjamini-Yekutieli correction | `study/run_real_tables.py`, `study/run_random_delete.py`, `native/run_cleanml.py`, `study/run_vision.py` |
| RQ3 | How far do split rules, window lengths and fault-onset labels move the 90-point model-application verdict, and do independent runs matter more than records within runs | Classic TEP, Rieth TEP | Macro-F1 under each protocol | `case_tep/run_case.py`, `case_tep/run_windows.py`, `big/run_rieth.py`, `big/run_rieth_models.py` |
| RQ4 | Do record-level scores or in-distribution test sets reveal narrowed coverage and distribution shift, compared with leakage and test-label errors, and how do regime shifts and scale change rule filtering on a 72-month record stream | CIFAR-100 superclasses, WILDS, CIFAR-10.1, ciFAIR, ten test sets of Northcutt et al., NYC taxi records | Accuracy on seen and unseen classes, in-distribution and shifted scores, $R^2$ by training month | `study/run_vision.py`, `native/run_camelyon.py`, `native/run_civilcomments.py`, `study/fair.py`, `native/label_errors.py`, `big/run_taxi.py` |
| RQ5 | Do perplexity, rule, deduplication and language-model filters keep their ranking across model scales and reference corpora, how do filters on image-text pairs act, and do fidelity metrics follow the task score of synthetic images | C4, DCLM, DataComp, MIRFLICKR-25000, COCO, EDM, DDPM, CIFAKE | Held-out loss against random selection, Recall@5, accuracy on CIFAR-10 and CIFAR-10.1 | `corpus/run_corpus.py`, `native/run_datacomp.py`, `native/run_mirflickr.py`, `study/run_synth.py`, `native/fidelity.py` |
| RQ6 | How close do detector-based estimators come to the true error rate and how often do their 95% intervals cover it, can similarity thresholds estimate matched shares, and can a language model repair tables or check labels | 11 tables with benchmark errors, COCO, 20 News, IMDB | Mean absolute error and interval coverage, cell F1 and task gain | `study/run_detectors.py`, `study/run_multimodal.py`, `llm/` |
| RQ7 | Do standard clauses ask for more evidence than their checks give, and do dataset documents match their files | 402 clauses of 10 standards, the documentation pages of the datasets | Evidence level each clause needs against the level its inputs give, documentation scores with a quotation per item | `analysis/requirement_levels.py` |

The 402 clauses in `data/requirements/items.jsonl` are coded by the evidence level each clause needs and the level its inputs give, and `analysis/requirement_levels.py` summarizes them.

## Datasets by group

[docs/datasets.md](datasets.md) has one entry per dataset with its official source, the license as stated by the source, its use and the download command. The tables with benchmark errors and the 44 classic TEP files are in `data/`, except the two CSV files of Mercedes, which the Kaggle competition rules keep from redistribution. Saved from the REIN benchmark as `data/tables/mercedes/dirty_index.csv` and `clean_index.csv`, they are read like the other tables, and the tests pass without them. `data/` also holds the ciFAIR lists and the reviewer votes of the test-set label errors. `scripts/download_data.sh DIR` downloads the other datasets from their public hosts into `DIR`, and `scripts/download_data.sh DIR rieth taxi` selects some of them. All links of the script were tested on 7 November 2026.

| Group | Datasets |
|---|---|
| Tables with benchmark errors, from [REIN](https://github.com/mohamedyd/rein-benchmark) and UniClean | [Adult](https://archive.ics.uci.edu/dataset/2/adult), [Beers](https://www.kaggle.com/datasets/nickhould/craft-cans), [Breast Cancer](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original), [Flights](http://lunadong.com/fusionDataSets.htm), [Hospitals](https://github.com/BigDaMa/raha), [SmartFactory](https://www.kaggle.com/datasets/inIT-OWL/high-storage-system-data-for-energy-optimization), [Soccer](https://db.unibas.it/projects/bart/), [Bike](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), [Mercedes](https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing/data), [NASA](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise), [Soil Moisture](https://github.com/felixriese/hyperspectral-soilmoisture-dataset) |
| Tables with real errors, from [CleanML](https://github.com/chu-data-lab/CleanML) | Airbnb, Citation, Company, Credit, EEG, KDD, Marketing, Movie, Restaurant, Sensor, Titanic, University, USCensus |
| Image labels | [CIFAR-10N, CIFAR-100N](https://github.com/UCSC-REAL/cifar-10-100n) on [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html) |
| Language-model corpora | [C4](https://huggingface.co/datasets/allenai/c4), [DCLM pool](https://huggingface.co/datasets/mlfoundations/dclm-pool-1b-1x), [DCLM baseline](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0), [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) as a reference, a five-domain pool from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and four other sources |
| Multimodal data | [DataComp](https://huggingface.co/datasets/mlfoundations/datacomp_small), [MIRFLICKR-25000](https://press.liacs.nl/mirflickr/) |
| Synthetic data | [EDM images](https://github.com/wzekai99/DM-Improves-AT), [DDPM images](https://github.com/google-deepmind/deepmind-research/tree/master/adversarial_robustness), [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) |
| Dynamic data | [NYC TLC yellow taxi records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) |
| Evaluation protocol | [Classic TEP](http://web.mit.edu/braatzgroup/links.html), [Rieth TEP](https://doi.org/10.7910/DVN/6C3JR1), [Camelyon17 and CivilComments](https://wilds.stanford.edu/datasets/), [CIFAR-10.1](https://github.com/modestyachts/CIFAR-10.1), CIFAR-100 superclasses |
| Data leakage | [ciFAIR-10, ciFAIR-100](https://cvjena.github.io/cifair), the near-duplicate groups of C4 |
| Test-set labels | [Northcutt et al.](https://github.com/cleanlab/label-errors) on MNIST, CIFAR-10, CIFAR-100, Caltech-256, ImageNet, QuickDraw, 20 News, IMDB, Amazon, AudioSet |
| Detector estimates | [COCO val2017](https://cocodataset.org/#download) image-caption pairs with constructed mismatches |

## Tracks and scripts

| Track | Data | Errors | Question | Scripts |
|---|---|---|---|---|
| Tables | 11 tables with dirty and clean versions | Benchmark | Does the static score determine the task score, are repairs additive, how do shares of repair and deletion act | `study/run_real_tables.py`, `study/run_tables_fine.py` |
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

## Main findings

| No. | Common premise | Finding on HQDBench | Assessment rule |
|---|---|---|---|
| F1 | A higher static score means a better version | Across tables, a lower static score does not reliably predict a larger repair gain ($\rho=0.43$ for classification, $-0.80$ for regression). The highest-scoring version falls more than 0.02 below the raw data on Sensor and KDD. The few pairs where the static rule loses more than 0.05 carry 83% of its Macro-F1 regret and 66% of its $R^2$ regret | Screen gross defects by score, and run a small task test where errors can break a dependency the task needs |
| F2 | Deleting tuples with errors is safe, and repairs add up | Deleting all tuples with errors loses significantly to random deletion of as many tuples on Bike and Soccer, and on Bike it keeps no tuple from February to July. Both significant interactions on trees are negative, and all 4 positive ones occur on other models | Compare the retained with the full data before deleting, and name the model class in each claim |
| F3 | The split is neutral, and scale counts records | Splitting by record or by run alone decides whether model application can reach 90 points, and 4 of 5 model families score best at the longest window. Held-out patients lower Camelyon17 accuracy from 0.987 under a random split of patches to 0.924, and held-out players lower the Macro-F1 of the raw Soccer table from 0.980 to 0.501, where full repair then gains 16.9 points instead of 2.0 and the static rule matches or beats the task test on Flights, Hospitals and Soccer. Drawing the 480 records of each class equally from five runs instead of one gives GB 1.6 times the gain of 16 times more records per class from 480 runs | Fix the split, the label onset and the independent unit before scoring |
| F4 | A held-out test set exposes data defects, and fresh or more data win | Scores on uncovered or shifted data fall by 0.080 to 0.686 while record-level static scores stay above 99. Matched 10K taxi records beat 0.8M shifted ones | Test unseen subgroups and shifted data, attach a validity window and test again after drift alarms |
| F5 | Lower perplexity, higher language-model ratings and higher fidelity mean better data | Low-perplexity and top-rated subsets of C4 lose on C4 and win on Wikipedia at all 8 model scales. DDPM images are 1.4 times as dense as real ones yet train worse models than EDM images | State the reference corpus with every proxy, and judge synthetic data by recall and coverage |
| F6 | A strong detector or language model can measure the error rate | Detector-based estimates can be accurate and their intervals wrong. Interval coverage falls as the detector gets stronger ($\rho=-0.49$). The cell F1 of language-model repair shows no rank correlation with the task gain ($\rho=0.06$) | Use detector flags as strata of a labeled sample, and check language-model edits on a sample |
| F7 | Scored standards and full documentation ensure rigor | 84.1% of 402 clauses rest on declarations or item-by-item checks, and none of the 94 scored items states a sampling plan | Require sampling plans for scored items, checks of documents against data, and safety vetoes |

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

[docs/framework.md](framework.md) summarizes the definitions of the paper and organizes the functions of `hqd_assess` into a six-stage workflow (Algorithms 1 to 6).
