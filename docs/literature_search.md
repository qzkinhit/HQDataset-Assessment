# Literature search

The search ran on November 6, 2026 on the bulk interface of the Semantic Scholar Academic Graph for papers of 2010 to 2026. For each query it took the 1000 most cited papers of 2010 to 2026 and the 1000 most cited papers of 2023 to 2026, so that recent work with few citations stays in view. The 22 queries match 52,213 records. The two lists hold 33,681 records, which are 21,835 distinct papers. In the query strings `|` means or and `+` means and.

| Topic | Query | 2010 to 2026 | 2023 to 2026 | Kept | Cited |
|---|---|---:|---:|---:|---:|
| Dataset quality | `"dataset quality" \| "data set quality" \| "quality of datasets"` | 5,378 | 3,662 | 2,000 | 3 |
| Data quality assessment | `"data quality assessment" \| "data quality evaluation" \| "data quality measurement"` | 2,862 | 1,043 | 2,000 | 3 |
| Data quality for ML | `"data quality" + ("machine learning" \| "deep learning" \| "artificial intelligence")` | 13,111 | 10,889 | 2,000 | 10 |
| Data-centric AI | `"data-centric AI" \| "data-centric artificial intelligence" \| "data readiness"` | 750 | 540 | 1,290 | 4 |
| Integrity constraints | `"data quality" + ("functional dependencies" \| "denial constraints" \| "integrity constraints" \| "conditional functional dependencies")` | 224 | 39 | 263 | 1 |
| Data cleaning | `"data cleaning" + ("error detection" \| "data repair" \| "machine learning")` | 2,581 | 1,763 | 2,000 | 13 |
| Data validation | `"data validation" + ("machine learning" \| "data pipeline")` | 781 | 550 | 1,331 | 5 |
| Data profiling | `"data profiling" \| "data smells"` | 1,827 | 486 | 1,486 | 0 |
| Label errors | `"label errors" \| "label noise detection" \| "mislabeled examples"` | 1,278 | 568 | 1,568 | 3 |
| Annotation quality | `"annotation quality" \| "inter-annotator agreement"` | 2,696 | 1,267 | 2,000 | 1 |
| Cleaning with LLMs | `("large language model" \| "foundation model") + ("data cleaning" \| "error detection" \| "data wrangling")` | 589 | 582 | 1,171 | 3 |
| Data valuation | `"data valuation" \| "data shapley"` | 577 | 408 | 985 | 5 |
| Impact on models | `("data quality" \| "data cleaning") + ("model performance" \| "downstream task" \| "downstream model")` | 1,906 | 1,607 | 2,000 | 9 |
| Data pruning | `"data pruning" \| "dataset pruning" \| "coreset selection"` | 673 | 490 | 1,163 | 0 |
| Documentation | `"datasheets for datasets" \| "data cards" \| "dataset documentation" \| "data statements"` | 687 | 280 | 967 | 3 |
| Provenance | `("data provenance" \| "data lineage" \| "dataset licensing") + ("artificial intelligence" \| "machine learning")` | 491 | 381 | 872 | 1 |
| LLM corpora | `("language model" \| LLM) + ("training data" \| corpus) + (quality \| curation \| filtering \| deduplication)` | 6,195 | 5,467 | 2,000 | 9 |
| Multimodal data | `(multimodal \| "multi-modal") + ("data quality" \| "dataset quality" \| "data curation" \| "noisy correspondence")` | 1,687 | 1,464 | 2,000 | 1 |
| Synthetic data | `"synthetic data" + (quality \| fidelity \| "evaluation metrics") + (generative \| "language model")` | 3,060 | 2,699 | 2,000 | 3 |
| Contamination | `"data contamination" \| "benchmark contamination" \| "test set contamination" \| "train-test overlap"` | 1,183 | 843 | 1,843 | 9 |
| LLM judges | `"LLM-as-a-judge" \| "LLM judge" \| "self-preference bias"` | 3,251 | 3,249 | 2,000 | 2 |
| Drift | `("data drift" \| "concept drift" \| "dataset shift") + (monitoring \| "data quality") + "machine learning"` | 426 | 316 | 742 | 0 |

## From the search to the references

The paper cites 188 works, listed in [references.csv](references.csv) with their source and the sections of the paper that cite them. The search supplies 68 of them. Each of the 68 is in the kept list of at least one query, and column Cited counts them per query, so a work found by two queries counts twice. [search_hits.csv](search_hits.csv) gives the queries of each one. None of the 77 added studies below is in a kept list. The other 120 were added by hand, 25 standards, laws and official documents, 18 sources of the assessed datasets and 77 studies. Of these studies 4 predate 2010 and 18 appeared in 2025 or 2026, too recently to rank among the most cited. The other 55 name their subject with terms outside the queries, such as data repair, data mixtures, attribution, generative model metrics or model collapse. For each class of standards, method family and data type, the paper takes the work that introduced an approach, the largest comparisons and the studies that test an approach in a controlled comparison, whatever their result. Candidates that apply a known check to one dataset of their own field, such as reports on the data quality of a single clinical registry, and candidates on data types outside the six of the paper, such as graphs or geospatial data, are not cited.
