# Week 4 validation report

## Scope

All results use the stored patient-grouped development folds. The holdout remains unscored pending mentor sign-off. The guide's final holdout result is therefore pending. The fitted model is educational and has no clinical validation.

## Subgroups

[Subgroup metrics](subgroups.csv) report gender, race, admission type and age bands at the single selected threshold. Observed and predicted rates, AP, ROC-AUC, recall, precision and flagged rate are included. Groups with fewer than 100 positives are flagged. Metrics for groups with fewer than 20 encounters are suppressed. AP depends on prevalence.

The table shows ranges across groups with at least 100 positives and 20 encounters. Differences are descriptive and have no uncertainty intervals.

| Grouping | Observed rate range | Recall range | Precision range | Largest absolute mean calibration gap |
| --- | --- | --- | --- | --- |
| admission_type_id | 0.010 | 0.163 | 0.041 | 0.000 |
| age_group | 0.021 | 0.037 | 0.101 | 0.007 |
| gender | 0.000 | 0.008 | 0.003 | 0.000 |
| race | 0.026 | 0.344 | 0.064 | 0.001 |

Investigate gaps with the mentor before operational use. Small groups can have unstable estimates, and differences may reflect documentation and access.

## Leakage checks

Identifiers, outcome, split and fold are excluded from features. Patient boundaries were checked. Preprocessing was fitted within each training fold. Discharge group was already excluded following Week 2 review. No additional exclusions were applied. Timing of diagnoses, tests and treatments remains unverified. The highest observed fold ROC-AUC was 0.6532; an unusually high value would trigger further investigation. A modest value cannot rule out leakage.

## Feature ablation

| Feature removed | Status | Mean AP | AP change |
| --- | --- | --- | --- |
| discharge_group | already excluded | — | — |
| payer_code | tested | 0.1908 | -0.0006 |
| medical_specialty | tested | 0.1916 | +0.0001 |
| race | tested | 0.1914 | -0.0000 |

Ablation refits the selected model on the same folds. Changes show model dependence and do not establish leakage or causality. Correlated predictors can compensate for each other. Verify timing and coding with the mentor.

## Handoff

The tuned XGBoost candidate is also saved locally as `models/week4_tuned_xgboost.joblib` for reference. The selected model and metadata are in `models/week4_model.joblib` and `models/week4_model_metadata.json`. The patient-level OOF file is private under `data/processed/`. For Week 5, use development scores to define risk tiers. Freeze all choices and obtain mentor sign-off before the one-time holdout evaluation.
