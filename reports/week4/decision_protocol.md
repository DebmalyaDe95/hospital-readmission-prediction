# Week 4 decision protocol

Recorded before running the comparison.

Use the five stored patient-grouped development folds for all model selection. Select XGBoost only if its mean fold AP exceeds the Week 3 baseline by at least 0.005 and it wins at least four of five folds. Otherwise retain the baseline. The XGBoost search uses these same folds, so its comparison is selection-biased.

Compare uncalibrated, sigmoid and isotonic scores using outer-fold Brier score. Calibration fitting uses inner out-of-fold scores from the outer training portion. Select the lowest pooled Brier score, preferring sigmoid over isotonic when within 0.0001 of the minimum. Retain uncalibrated scores if they are within 0.0001 of the minimum. Select the threshold by maximum pooled development F1 on the 0.02–0.60 grid in 0.01 increments, breaking ties by precision and then higher threshold.

The holdout remains unscored until mentor sign-off. No new exclusions or feature changes are approved in this run.
