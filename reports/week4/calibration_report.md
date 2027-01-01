# Week 4 calibration report

| Method | Brier | Mean predicted | Observed rate | AP |
| --- | --- | --- | --- | --- |
| none | 0.09552 | 0.1105 | 0.1106 | 0.1906 |
| sigmoid | 0.09550 | 0.1106 | 0.1106 | 0.1907 |
| isotonic | 0.09550 | 0.1107 | 0.1106 | 0.1877 |

Lower Brier is better. A constant prediction at the development prevalence has Brier 0.09837. Sigmoid calibration fits logistic regression to the logit of the raw score. Isotonic calibration fits a monotone step function and can introduce ties. The selected method is none. The prewritten rule retains raw scores when their Brier loss is within 0.0001 of the minimum. Here the differences are very small.

For each outer fold, calibrators were fitted on inner out-of-fold scores from its training portion. No outer validation labels were used to fit that fold's calibrator. Model settings were selected using all development folds, and method selection used the pooled development scores. Results may therefore be optimistic.

[Calibration curve](calibration_curve.png) uses quantile bins. The new threshold is 0.12, selected by pooled development F1. At that threshold precision is 17.34%, recall is 46.83%, F1 is 0.2531, and the flagged encounter share is 29.87%. This threshold is an educational choice. A real review team would need to define capacity and error costs.
