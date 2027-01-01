# Hospital Readmission Prediction — Week 1

Educational project for problem framing, SQL analysis, and EDA using the Diabetes 130-US Hospitals dataset. No model is trained in Week 1. Not for clinical decision-making.

## Setup
1. The supplied files are included in `data/raw/` and `data/lookup/`.
2. Create a virtual environment and install `requirements.txt`.
3. Open and run `notebooks/week1_eda.ipynb` from top to bottom.
4. Run SQL in `sql/week1_analysis.sql` against SQLite tables imported from the four CSVs.

## Problem definition
At discharge, one row per inpatient encounter; estimate whether the encounter is followed by a readmission within 30 days (`<30` = 1; `>30` and `NO` = 0). The educational user is a care-management team considering follow-up prioritization. The source has no admission date, so encounter ID is only an ordering proxy.

## Exclusions and evaluation
Death/hospice disposition codes 11, 13, 14, 19, 20, and 21 are a candidate exclusion set; do not exclude until the mentor confirms. The project report records both the unfiltered population and the exclusion scenario. Later modeling should report recall, precision, F1, ROC-AUC, PR-AUC with prevalence, and precision@top-k%; accuracy alone is misleading for the imbalanced target.

## Contents
- `sql/week1_analysis.sql`: SQLite view, join checks, group summaries, diagnosis grouping, and patient windows.
- `notebooks/week1_eda.ipynb`: runnable audit and required charts.
- `reports/data_dictionary.csv`: field descriptions, types, examples, marker missingness, and discharge-time notes.
- `reports/data_quality_report.pdf`: observed quality counts, charts, assumptions, and follow-up questions.
- `src/config.py`: fixed random seed (42).

The supplied source CSVs are included in this local Git repository. The local SQLite database remains excluded by `.gitignore`. Keep the repository private and confirm data-sharing rules before publishing it.
## Week 2: cleaning and feature engineering
`notebooks/week2_features.ipynb` prepares the binary target, records the optional exclusion scenario, handles missing markers, groups the three diagnosis fields, builds candidate features, logs leakage risks, creates a patient-level hold-out and five training folds, and checks train-only preprocessing. It does not train a model.

Week 2 artifacts are saved in `reports/`: cleaning summary, population log, missing-value decisions, numeric review, feature dictionary, leakage risk log, validation design note, and audit summary. `data/processed/model_table.csv` is created locally and ignored by Git because it contains patient-level records. The exclusion flag defaults to `False` pending mentor approval.
## Week 3: baseline and class imbalance

Run Week 2 first to create the private `data/processed/model_table.csv`. Install the dependencies in `requirements.txt` and run `notebooks/week3_baseline.ipynb` from top to bottom. Then run `python src/week3_reports.py` from the project root to refresh the narrative reports.

The notebook checks the stored patient-grouped folds, compares a dummy classifier with plain, balanced and undersampled logistic regression, and evaluates out-of-fold development scores. It selects a threshold using development F1, plots the curves and confusion matrix, reviews coefficients, and saves the selected pipeline locally. The holdout remains unscored.

See `reports/week3/` for the metrics report, imbalance comparison, leakage prevention note, charts, aggregate CSVs and Week 4 handoff. The selected model and its threshold are recorded in `models/week3_baseline_metadata.json`. The fitted `models/week3_baseline.joblib` is ignored by Git.

The Week 2 leakage log flags discharge disposition for review, so Week 3 excludes `discharge_group` from predictors while retaining all encounters. Some feature timestamps remain unverified. The development metrics are not independent test results or clinical validation. Source CSVs were included in the earlier project history, so review that history and sharing permissions before publishing.
## Week 4: XGBoost, calibration and SHAP

Run Weeks 2 and 3 first to create the private model table and local Week 3 pipeline. Install the updated requirements, then open `notebooks/week4_xgboost.ipynb`. The notebook reuses saved results when available. Set `REUSE_RESULTS = False` for a full rerun. The full search uses 25 settings across five patient-grouped folds.

The prewritten decision rule retained the logistic baseline. XGBoost won four folds but its mean AP gain was below 0.005. The calibration comparison found very small differences, so the prewritten tolerance retained raw scores. The threshold was selected on development F1.

See `reports/week4/` for the comparison, calibration, SHAP, subgroup and leakage reports and aggregate outputs. The local model and metadata are in `models/`. Patient-level OOF scores and fitted model files are ignored by Git. The holdout remains unscored pending mentor sign-off. Use `evaluate_holdout_once` only after that sign-off and after freezing all choices.

The tuned XGBoost candidate is also saved locally as `models/week4_tuned_xgboost.joblib`. Both fitted model files are ignored by Git.
