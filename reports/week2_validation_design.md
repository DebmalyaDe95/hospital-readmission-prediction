# Week 2 validation design

- Group key: `patient_nbr`; patients do not cross train and hold-out.
- Hold-out: one `GroupShuffleSplit` with `test_size=0.20`, seed 42. Since patients contribute different numbers of encounters, the row share can differ from 20%.
- Training folds: five `StratifiedGroupKFold` folds within training rows only; test rows have fold `-1`.
- Target: `<30` is 1; `>30` and `NO` are 0.
- Preprocessing: median imputation and standard scaling for numeric fields; one-hot encoding with rare categories grouped at 1%; binary flags passed through. The current check fits on all training rows and transforms the hold-out. For cross-validation, put the preprocessor in a scikit-learn Pipeline so it is fitted separately inside each training fold.
- Exclusions: codes 11, 13, 14, 19, 20, and 21 cover 2,423 encounters. No mentor approval was supplied, so they remain in the working table. Confirm the decision before Week 3.
- Leakage: IDs are not predictors; `patient_nbr` is grouping-only; outcome is target-only; review diagnosis and test timing; review `discharge_group` because death/hospice rows remain in the current population.
- Hold-out use: keep it untouched during tuning and model comparisons.
