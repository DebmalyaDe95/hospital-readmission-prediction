# Week 4 model comparison

## Decision

Selected Baseline LR. XGBoost's mean AP gain over the Week 3 baseline was +0.0038, with 4 of five fold wins. The prewritten rule required a gain of at least 0.005 and four wins. The rule is in [decision protocol](decision_protocol.md).

## Five-fold results

| Model | Fold | AP | ROC-AUC | Precision top 10% |
| --- | --- | --- | --- | --- |
| Baseline LR | 0 | 0.1959 | 0.6444 | 0.2261 |
| Baseline LR | 1 | 0.1871 | 0.6277 | 0.2140 |
| Baseline LR | 2 | 0.1951 | 0.6388 | 0.2279 |
| Baseline LR | 3 | 0.1920 | 0.6469 | 0.2363 |
| Baseline LR | 4 | 0.1870 | 0.6372 | 0.2235 |
| XGBoost | 0 | 0.2008 | 0.6477 | 0.2438 |
| XGBoost | 1 | 0.1887 | 0.6320 | 0.2246 |
| XGBoost | 2 | 0.2008 | 0.6480 | 0.2310 |
| XGBoost | 3 | 0.1989 | 0.6532 | 0.2431 |
| XGBoost | 4 | 0.1869 | 0.6447 | 0.2315 |

## Mean and standard deviation

| Model | AP | ROC-AUC | Precision top 10% |
| --- | --- | --- | --- |
| Baseline LR | 0.1914 ± 0.0043 | 0.6390 ± 0.0075 | 0.2256 ± 0.0080 |
| XGBoost | 0.1952 ± 0.0068 | 0.6451 ± 0.0079 | 0.2348 ± 0.0083 |

Both models use the same patient-grouped folds and feature set. XGBoost used 25 randomly sampled settings, evaluated by mean AP. The best settings are in [best parameters](best_params.json) and all trials in [search results](search_results.csv). Tuning and comparison use the same folds, so the XGBoost results may be optimistic. Fold standard deviations describe variation and are not confidence intervals.
