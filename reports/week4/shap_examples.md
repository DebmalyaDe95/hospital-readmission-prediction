# SHAP individual examples

These are synthetic illustrative profiles, not patient records. Scores are the selected model outputs. SHAP contributions explain the underlying model in log-odds before calibration. The profiles use typical values with varied prior utilisation.

## Low utilisation
Selected score 0.0866.

| Feature | SHAP contribution |
| --- | --- |
| insulin | -0.1795 |
| payer_code | +0.1239 |
| number_inpatient | -0.1179 |
| on_insulin | -0.0992 |
| diag_1_group | +0.0804 |

## Middle utilisation
Selected score 0.1518.

| Feature | SHAP contribution |
| --- | --- |
| insulin | -0.1795 |
| had_prior_emergency | +0.1655 |
| had_prior_inpatient | +0.1506 |
| payer_code | +0.1239 |
| on_insulin | -0.0992 |

## High utilisation
Selected score 0.2538.

| Feature | SHAP contribution |
| --- | --- |
| number_inpatient | +0.5656 |
| insulin | -0.1795 |
| total_prior_visits | +0.1750 |
| had_prior_emergency | +0.1655 |
| had_prior_inpatient | +0.1506 |
