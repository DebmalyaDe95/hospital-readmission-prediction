# Week 4 handoff

The selected development pipeline is LR plain, refitted on all 81,278 development encounters. The threshold is 0.10. The local fitted pipeline is `models/week3_baseline.joblib` and its metadata is `models/week3_baseline_metadata.json`. The model artifact is excluded from Git. The metadata records feature order, package versions, seed and selection rules. Load joblib files only from a trusted source.

## Coefficient review

Positive coefficients increase fitted log-odds conditional on the other encoded features. Negative coefficients decrease them. Scaled numeric and categorical coefficients have different units. Associations are not causal effects. Correlated variables can split the signal.

### Largest positive coefficients

| Encoded feature | Coefficient |
| --- | --- |
| flag__had_prior_inpatient | 0.2247 |
| num__number_inpatient | 0.2127 |
| flag__on_diabetes_med | 0.1949 |
| flag__had_prior_emergency | 0.1819 |
| cat__payer_code_Missing | 0.1505 |

### Largest negative coefficients

| Encoded feature | Coefficient |
| --- | --- |
| cat__insulin_No | -0.4098 |
| cat__diag_3_group_Missing | -0.3685 |
| cat__gender_Female | -0.3414 |
| cat__medical_specialty_Orthopedics-Reconstructive | -0.3349 |
| cat__admission_source_id_17 | -0.3157 |

Prior inpatient use appears among the positive signals. Review the negative categorical coefficients for coding, missingness and workflow effects. Sensitive attributes and uncertain feature timing require further review. The full list is in [coefficients](coefficients.csv).

## Next steps

Reuse the same patient-grouped folds for XGBoost comparison and tuning. Compare AP, ROC-AUC, precision at top 10% and threshold-dependent metrics against this baseline. Assess calibration and use SHAP for model review. Review subgroup performance and the discharge disposition exclusion decision with the mentor. Freeze the final evaluation protocol before scoring the holdout. The historical dataset has no timestamps to verify all feature availability and no independent clinical validation.
