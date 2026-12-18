# Week 2 cleaning and feature engineering summary

## Population and target

I started from the unchanged source table with 101,766 encounters and 71,518 unique patients. I defined `target` as 1 when `readmitted` is `<30`, and 0 for `>30` or `NO`. This gives 11,357 positive encounters, or 11.16%.

The guide identifies discharge disposition codes 11, 13, 14, 19, 20, and 21 as candidate death or hospice exclusions. These codes match 2,423 encounters. Mentor approval was not supplied, so I did not exclude them from the working table. The optional exclusion scenario would leave 99,343 encounters with an 11.39% positive rate. See `week2_population_log.csv` for both counts.

## Missing values and numeric review

I dropped `weight` because 98,569 values (96.86%) are recorded as `?`. I replaced `?` with `Missing` for `payer_code`, `medical_specialty`, and `race`. I mapped `?` diagnosis codes to the `Missing` diagnosis group and replaced the three `Unknown/Invalid` gender records with `Missing`. I also dropped the constant fields `examide` and `citoglipton`. The complete decisions are in `week2_missing_value_decisions.csv`.

I reviewed eight numeric fields using the minimum, median, 99th percentile, and maximum. I retained the observed values rather than deleting or capping outliers. If capping is considered later, its threshold should be learned from training data only. The numeric review is in `week2_outlier_review.csv`.

## Diagnosis and feature preparation

I grouped `diag_1`, `diag_2`, and `diag_3` into circulatory, respiratory, digestive, diabetes, injury, genitourinary, other, or missing categories. The function uses the integer part of numeric diagnosis codes, so codes such as 785.5 join the group for 785.

I created 31 candidate features covering encounter counts and stay length, age-band midpoint, prior visits, medication use and changes, A1C and glucose categories, diagnosis groups, and discharge destination. `week2_feature_dictionary.csv` records each feature's construction, purpose, and discharge-time availability assessment.

## Leakage review and validation

I kept `readmitted` as the target only, and used `encounter_id` and `patient_nbr` only as identifiers and grouping fields. I did not create total encounters per patient because it would include future visits. I flagged diagnosis, test, treatment, and discharge features for timing or exclusion review in `week2_leakage_risk_log.csv`.

I used `patient_nbr` to create a group-based 80/20 train and hold-out split, then created five stratified group folds within the training portion. No patient appears in both train and hold-out. The resulting counts are 81,278 training rows and 20,488 hold-out rows. The positive rates are 11.06% in train and 11.55% in hold-out; the hold-out row share is approximately 20.13% because patients have different numbers of encounters. Fold summaries and the design are in `week2_validation_design.md`.

I defined median imputation and scaling for numeric features, one-hot encoding with rare categories grouped at 1%, and passthrough for binary flags. I fitted preprocessing on training rows and transformed the hold-out rows. This is a preprocessing check only; I did not train a model. In cross-validation, preprocessing must be inside a scikit-learn Pipeline and fitted separately within each fold.

## Output table

The readable table is saved locally as `data/processed/model_table.csv`. It contains the target, split and fold assignments, identifiers for traceability/grouping, and the 31 readable candidate features. The file is excluded from Git because it contains patient-level records. The notebook recreates it from the source CSVs.

## Week 3 review items

- Confirm the six-code death or hospice exclusion rule with the mentor.
- Decide whether `discharge_group` can be used while those encounters remain in the population.
- Confirm that diagnosis, test, and medication fields are available by the discharge prediction point.
- Keep the hold-out untouched during tuning and model selection.
- Fit imputers, scalers, encoders, and any resampling steps inside the training folds only.
