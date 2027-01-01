# Week 4 SHAP report

## Global explanation

SHAP values describe contributions to the underlying model's log-odds before calibration. They are not percentage-point changes in calibrated risk. The global beeswarm uses a reproducible sample of up to 2,000 development encounters. The grouped ranking sums encoded contributions within each original feature before taking mean absolute values.

| Feature | Mean absolute SHAP |
| --- | --- |
| insulin | 0.1554 |
| number_inpatient | 0.1506 |
| on_insulin | 0.1163 |
| had_prior_inpatient | 0.0999 |
| payer_code | 0.0960 |
| number_diagnoses | 0.0777 |
| diag_1_group | 0.0723 |
| on_diabetes_med | 0.0683 |
| medical_specialty | 0.0677 |
| age_mid | 0.0593 |
| total_prior_visits | 0.0523 |
| los_band | 0.0518 |
| admission_source_id | 0.0463 |
| n_diabetes_meds | 0.0455 |
| time_in_hospital | 0.0437 |

See [global beeswarm](shap_global.png), [grouped importance](shap_importance.csv), [three synthetic examples](shap_examples.md), and [synthetic high-utilisation waterfall](shap_local_high.png).

## Plausibility

Prior utilisation features may share credit with their total and indicators. Review influential diagnosis and treatment features for availability at discharge. Payer and race may reflect access or documentation patterns. SHAP describes model associations and cannot establish causes. Individual examples are synthetic profiles, and their scores do not represent real patients.
