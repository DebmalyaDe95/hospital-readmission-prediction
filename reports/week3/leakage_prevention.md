# Week 3 leakage prevention

## Split evidence

The stored Week 2 table contains 101,766 encounters. The development portion contains 81,278 encounters across folds 0–4. The remaining 20,488 encounters have fold -1. The notebook asserts unique encounter IDs, no patient overlap between development and holdout, exactly one development fold per patient, and both target classes in every development fold. [Fold audit](fold_audit.csv) gives aggregate counts.

## Feature controls

The target and original outcome, encounter ID, patient ID, split and fold are excluded from predictors. Patient ID is used only for grouping. I also excluded discharge_group following the Week 2 leakage log, because the proposed death/hospice exclusion has not been approved. No rows were removed. The candidate six-code exclusion remains a mentor decision.

Diagnosis, test, treatment and medication fields lack timestamps confirming availability at discharge. Their timing needs verification before any operational use. Race and gender remain candidate predictors from Week 2 and require subgroup and fairness review. Source prior-utilization counts are used without computing future encounter counts.

## Fold controls

Imputation, scaling and encoding are fitted inside each training fold. Random undersampling occurs only after the training-fold preprocessing step. Validation rows are never resampled. Each OOF score comes from a fit that excluded its patient's group. The holdout was not scored or used to choose a model or threshold. The selected OOF results may be optimistic because they informed selection.

Patient-level tables and scores are kept out of the Week 3 reports and notebook outputs. Keep the local model and all patient-level files private unless sharing is explicitly approved.
