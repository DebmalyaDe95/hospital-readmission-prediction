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
