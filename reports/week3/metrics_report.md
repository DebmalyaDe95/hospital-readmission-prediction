# Week 3 metrics report

## Evaluation design

These are out-of-fold (OOF) development results for 81,278 training encounters, including 8,990 positives (11.06%). Each score comes from a fit that excluded the encounter's entire patient group. The separate holdout was not scored. The positive outcome is readmission within 30 days. The unit is an encounter, so the top 10% is not a patient-level queue.

## Default threshold of 0.50

The table shows means across the five folds. AP includes its sample standard deviation across folds. Full fold results and standard deviations for all metrics are in the accompanying CSV files.

| Model | ROC-AUC | AP ± SD | PR-AUC | Recall | Precision | F1 | Precision top 10% | Flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy | 0.5000 | 0.1106 ± 0.0017 | 0.5553 | 0.00% | 0.00% | 0.0000 | 11.12% | 0.00% |
| LR balanced | 0.6396 | 0.1910 ± 0.0043 | 0.1905 | 53.75% | 16.35% | 0.2507 | 22.36% | 36.37% |
| LR plain | 0.6390 | 0.1914 ± 0.0043 | 0.1910 | 0.91% | 51.26% | 0.0179 | 22.56% | 0.20% |
| LR undersample | 0.6386 | 0.1909 ± 0.0043 | 0.1904 | 15.10% | 24.87% | 0.1879 | 22.63% | 6.72% |

ROC-AUC measures ranking across thresholds. AP is the weighted precision summary and PR-AUC is trapezoidal area under the precision-recall curve. The dummy uses a constant score within each fold. Trapezoidal interpolation between its endpoints can give an inflated PR-AUC of roughly (1 + prevalence)/2. AP and the prevalence reference are more informative for this no-skill comparison. Stable input order breaks top-10% score ties, especially for the dummy. Pooled dummy scores can vary by fold because each fit has a different training prevalence.

## Selected development model

LR plain has the highest mean fold AP among the logistic strategies. Its mean AP is 0.1914, compared with positive prevalence 0.1106. Its selected threshold is 0.10, chosen by maximum pooled OOF F1 on the 0.05-spaced grid. At this threshold recall is 62.65%, precision is 15.30%, F1 is 0.2459, and 45.30% of encounters are flagged.

The pooled confusion matrix contains TN 41,105, FP 31,183, FN 3,358, and TP 5,632. See [confusion matrix](oof_confusion_matrix.png) and [ROC and precision-recall curves](oof_curves.png).

These scores were also used for model and threshold selection, which can make the selected results optimistic. They are not independent test estimates. Scores from weighted or sampled models may be poorly calibrated. The dataset is historical and the model has no clinical validation.
