# Week 3 imbalance comparison

All strategies use the same five patient-grouped folds. Plain logistic regression uses default class weights. Balanced regression weights classes inversely to their frequency. Random undersampling retains approximately two negatives per positive during each training fit. Validation folds retain their original prevalence.

## Threshold comparison

The default and tuned columns below use pooled OOF predictions. For each real model, the tuned threshold maximizes pooled F1 on the 0.05–0.95 grid, with ties resolved by precision and then the higher threshold.

| Model | Tuned threshold | Recall 0.50 | Recall tuned | Precision 0.50 | Precision tuned | F1 0.50 | F1 tuned | Flagged tuned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LR undersample | 0.35 | 15.11% | 48.01% | 24.85% | 17.13% | 0.1879 | 0.2525 | 31.01% |
| LR balanced | 0.55 | 53.77% | 39.84% | 16.35% | 18.46% | 0.2508 | 0.2523 | 23.88% |
| LR plain | 0.10 | 0.91% | 62.65% | 49.40% | 15.30% | 0.0179 | 0.2459 | 45.30% |

Plain regression has the highest mean fold AP (0.1914) under the selection rule. The three logistic strategies have similar ranking performance. Weighting and undersampling change the score scale and default-threshold behavior. Threshold adjustment also improves the plain model's recall. Differences are small and do not establish a reliable advantage.

For the selected model, fold AP standard deviation is 0.0043 and ROC-AUC standard deviation is 0.0075. Fold variation reflects differences in patient composition and is not a confidence interval. A review team would need to specify capacity and the costs of missed and unnecessary reviews before setting an operational threshold.

See [model comparison](model_comparison.csv), [fold metrics](fold_metrics.csv), [fold variability](fold_variability.csv), [tuned comparison](tuned_comparison.csv), and [threshold sweep](threshold_sweep.csv).
