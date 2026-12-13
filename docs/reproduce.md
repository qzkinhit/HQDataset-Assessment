# Reproduce the results

<p align="center">
  <a href="reproduce.md"><img alt="English" src="https://img.shields.io/badge/English-0969DA?style=for-the-badge"></a>
  <a href="reproduce_zh.md"><img alt="简体中文" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-6E7781?style=for-the-badge"></a>
</p>

[Back to the README](../README.md)

Each script takes its paths from the command line or from the environment variables `HQD_ROOT`, `HQD_POOL` and `HQD_CORPUS`, and the defaults are relative to the repository, with `downloads/` for downloaded data and `results/` for result files. The job runners append to their result file and skip finished jobs, so a run can stop and resume. `--procs`, `--threads`, `--gpus` and `--per-gpu` set the hardware use. `docs/parameters.md` lists the settings. The commands run from the repository root.

## Commands of each track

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
python corpus/make_jobs_corpus.py jobs/corpus_val.jsonl --val     # the C4 and DCLM versions of Table IV again, also scored on validation documents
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
python study/gpu_pool.py --jobs jobs/corpus_val.jsonl --script corpus/run_corpus.py --out results/results_corpus_val.jsonl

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

The language model baselines have their own commands in [llm/README.md](../llm/README.md). The documentation scores in `results/dataset_docs.json` come from reading the source pages named in that file, with a quotation per item.

## Interfaces for new methods

HQDBench keeps the test score of every candidate version and the clean counterpart of every table with benchmark errors, so two kinds of methods are scored without training a model.

**Version-selection rules and static scores.** A rule receives the candidate versions of one group as a dictionary from `(action, share)` to a run record, which holds the error rates `rate_missing`, `rate_domain`, `rate_value` and `rate_label`, the training size `n_train` and the validation scores `val` by sample size. The evaluator removes `test` and the full-test score `score` from the copy it passes, so the input of a rule holds no test result, and the rule returns the key of the version to train on. A static quality score enters as the rule that picks the version with the best score.

**Error detectors and error-rate estimators.** The `detect` stage of `study/run_detectors.py` writes `flags/<table>.npz` with the true cell errors `E` of shape `(N, m)`, the label errors `yE` of shape `(N,)` and the boolean masks `D1`, `D2_iqr`, `D2_3sd`, `D3`, `D4` and `D5`. Here `m` counts the feature columns without the label column, `D4` has shape `(N,)` and the other masks have shape `(N, m)`, and a new detector enters as a boolean mask of either shape under a new key. The `measure` stage reads every key other than `E` and `yE`, plus `D6` from `flags/<table>.raha.npz` if that file exists, computes cell estimates from the `(N, m)` masks and record estimates from these masks reduced with `any(axis=1)` together with the `(N,)` masks. When `yE` contains errors, the stage also evaluates records with feature or label errors. It scores the direct, Rogan-Gladen, stratified, pooled and post-stratified estimators against the true error rate, next to the six unsupervised masks of the paper. The `check` stage checks the estimators and stored detection results.

```bash
DIR=downloads
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage detect
# add the mask of the new detector to $DIR/detectors/flags/<table>.npz
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage measure
python study/run_detectors.py --root data/tables --meta data/tables/table_meta.json --out $DIR/detectors --stage check
```

A new cleaning method, filter or generator enters as a new candidate version of a track and is scored by the job runner of that track, see [Commands of each track](#commands-of-each-track).

## Result files

`results/` holds the result record of each track, one JSON object per run in the JSONL files and a list of runs in the JSON files. `docs/parameters.md` gives the number of scored runs per file. The files `results/numbers_*.json` hold the numbers of the text, `results/tables_summary.json` holds the summary of the table runs, `results/audit_native.json` holds the comparison of the native tracks with their job lists, `results/cleanml_static.json` holds the static error rates of the CleanML versions, `results/audit_cleanml_published.json` holds the accuracies of the CleanML runs next to the published ones, `results/results_detectors.jsonl`, `results/detectors_summary.json` and `results/sanity_detectors.json` hold the detector estimates with their summary and checks, and `results/dataset_docs.json` holds the documentation scores with their quotations. A row with an `error` field is a run that was not scored, for example a deletion that leaves fewer than 30 records.

The saved test predictions of the image runs and the scores of the corpus documents, which take GPU time to compute again, are attached to the GitHub Release [v1.0](https://github.com/qzkinhit/HQDataset-Assessment/releases/tag/v1.0). `scripts/download_data.sh DIR release` fetches and unpacks them. [docs/release_assets.md](release_assets.md) lists their content.

## Where each figure and table comes from

Figures 1 to 3 and the tables that summarize standards and methods are typeset with the text of the paper, and the sources of their content are listed here. The last column names the blocks of the commands above, or a command.

| Item of the paper | Result file | Script | Commands |
|---|---|---|---|
| Figure 1, static checks, blind spots and task-verdict flip on TEP | `results/case_tep.json`, `results/tep_traces.json` | `case_tep/run_case.py`, `case_tep/make_traces.py` | `Classic TEP` |
| Figure 2, evolution of data quality management and dataset assessment | | | Works cited in the paper |
| Figure 3, application background, basic concepts and assessment levels | `docs/framework.md` | `hqd_assess/claim.py`, `hqd_assess/scoring.py` | Drawn from the definitions |
| Figure 4(a) to (d), gains of repair and deletion, random deletion of as many records, Spearman correlation along the repair and delete paths, joint against single repairs | `results/tables_summary.json`, `results/results_real_tables.jsonl`, `results/results_random_delete.jsonl` | `study/run_real_tables.py`, `study/run_random_delete.py`, `analysis/tables_summary.py`, `figures/plot_results.py` | `Tables and version choice`, `Numbers, tables and figures` |
| Figure 5(a), choice of a version | `results/results_decision.jsonl`, `results/results_decision_fine.jsonl` | `study/run_decision.py`, `study/run_decision_fine.py`, `figures/plot_results.py` | `Tables and version choice`, `Numbers, tables and figures` |
| Figure 5(b), partial repair as a share of the full-repair gain | `results/results_real_tables.jsonl`, `results/results_tables_fine.jsonl` | `study/run_tables_fine.py`, `figures/plot_results.py` | `Tables and version choice`, `Numbers, tables and figures` |
| Figure 5(c), cleaning methods on the CleanML tables | `results/results_cleanml.jsonl` | `native/clean_cleanml.py`, `native/run_cleanml.py`, `figures/plot_results.py` | `CleanML tables`, `Numbers, tables and figures` |
| Figure 5(d), repair and deletion of human label errors | `results/results_vision.jsonl`, `results/results_vision_fine.jsonl` | `study/run_vision.py`, `figures/plot_results.py` | `Human label errors`, `Numbers, tables and figures` |
| Figure 6(a), protocol against data errors | `results/tables_summary.json`, `results/case_tep.json` | `case_tep/run_case.py`, `figures/plot_results.py` | `Classic TEP`, `Numbers, tables and figures` |
| Figure 6(b), independent runs | `results/results_rieth.json`, `results/results_rieth_models.jsonl` | `big/run_rieth.py`, `big/run_rieth_models.py`, `figures/plot_results.py` | `Rieth TEP and taxi records`, `Numbers, tables and figures` |
| Figure 6(c), mean absolute error of the error-rate estimates, and the interval coverage of Finding 6 | `results/results_detectors.jsonl`, `results/results_finite_population.jsonl` | `study/run_detectors.py`, `analysis/validate_detector_intervals.py`, `figures/plot_results.py` | `Detectors on the same tables`, `Numbers, tables and figures` |
| Figure 6(d), cells repaired and damaged by Qwen | `results/results_llm_cells.json`, `results/results_llm_tables.jsonl` | `llm/repair_tables.py`, `llm/score_tables.py`, `figures/plot_results.py` | [llm/README.md](../llm/README.md), `Numbers, tables and figures` |
| Figure 7(a), coverage of fine classes | `results/results_vision.jsonl`, `results/results_vision_coverage_ref.json` | `study/run_vision.py`, `study/coverage_reference.py`, `figures/plot_results.py` | `Human label errors`, `Numbers, tables and figures` |
| Figure 7(b), (c), $R^2$ by training month, rule violations | `results/results_taxi.json`, `results/results_taxi_monthly.json` | `big/run_taxi.py`, `figures/plot_results.py` | `Rieth TEP and taxi records`, `Numbers, tables and figures` |
| Figure 7(d), training size and time | `results/results_taxi.json`, `results/results_taxi_100k.json`, `results/results_taxi_sizes.json` | `big/run_taxi.py`, `figures/plot_results.py` | `Rieth TEP and taxi records`, `Numbers, tables and figures` |
| Figure 8(a), (b), filters on C4 and by model size | `results/results_corpus.jsonl` | `corpus/run_corpus.py`, `figures/plot_results.py` | `Web corpus and DCLM`, `Numbers, tables and figures` |
| Figure 8(c), synthetic images | `results/results_synth.jsonl` | `study/run_synth.py`, `figures/plot_results.py` | `Synthetic images`, `Numbers, tables and figures` |
| Figure 8(d), filters on image-text pools | `results/results_datacomp.jsonl`, `results/results_mirflickr.jsonl` | `native/run_datacomp.py`, `native/run_mirflickr.py`, `figures/plot_results.py` | `COCO image-text pairs`, `Numbers, tables and figures` |
| Table I, closest surveys | `docs/references.csv` | | |
| Table S4 of the supplement, standards of four classes | `docs/standards.md` | | |
| Table II, comparison of the five method families | `docs/framework.md` | | |
| Table III, the 54 public datasets | `results/table_sizes.json`, `results/results_sizes_native.json`, `results/label_errors.json`, `results/results_audioset_labels.json`, `results/case_tep.json`, `results/results_rieth.json`, `results/results_taxi.json`, `results/corpus_stats.json`, `results/results_cleanml.jsonl`, `results/results_datacomp.jsonl`, `results/results_wilds.jsonl`, `results/results_multimodal.jsonl` | `analysis/datasets.py`, `analysis/big_tables.py` | `python analysis/print_tables.py --latex` |
| Table IV, results per dataset | `results/tables_summary.json`, `results/static_native.json`, `results/corpus_static.json`, `results/dataset_docs.json`, `results/results_decision_fine.jsonl`, `results/results_versions.jsonl`, `results/results_cleanml.jsonl`, `results/results_corpus.jsonl`, `results/results_corpus_val.jsonl`, `results/results_taxi.json`, `results/results_datacomp.jsonl`, `results/results_mirflickr.jsonl`, `results/case_tep.json`, `results/results_rieth.json`, `results/results_wilds.jsonl`, `results/results_synth.jsonl`, `results/results_vision.jsonl`, `results/results_fair.json`, `results/results_multimodal.jsonl`, `results/label_errors.json`, `results/cleanml_static.json`, `results/results_audioset_labels.json`, `results/results_decision.jsonl`, `results/results_fidelity.json`, `results/results_multimodal_fine.jsonl` | `analysis/datasets.py`, `analysis/big_tables.py` | `python analysis/print_tables.py --latex` |
| Table V, representative evidence on data changes and task utility | `docs/published_results.md` | | |
| Table VI, evidence levels of the 402 clauses of 10 standards | `data/requirements/items.jsonl` | `analysis/requirement_levels.py` | `python analysis/requirement_levels.py` |
| Table VII, premises, findings and assessment rules | `results/insights_summary.json`, `results/tables_summary.json`, `data/requirements/items.jsonl` | `analysis/insights.py`, `analysis/requirement_levels.py` | `Numbers, tables and figures` |
| Numbers in the text | `results/numbers_*.json`, `results/tables_summary.json`, `results/insights_summary.json`, `results/results_random_delete.jsonl`, `results/results_synth_budget.jsonl` | `analysis/summaries.py`, `analysis/insights.py`, `study/run_random_delete.py`, `analysis/make_numbers.py` | `Numbers, tables and figures` |
| Numbers that the paper derives by calculation | | `hqd_assess/`, `tests/test_paper_numbers.py` | `pytest tests/test_paper_numbers.py` |
