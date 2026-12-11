# Problem statement

**Business question.** Using information available by discharge, can historical hospital records estimate whether an inpatient encounter will be followed by a readmission within 30 days?

**User and action.** In this educational scenario, a care-management team may use a future risk estimate to prioritize follow-up calls, medication review, or home-care support. This is not a clinical recommendation.

**Prediction point and unit.** At discharge; one row per encounter (not per patient). The supplied source has 101,766 encounters and 71,518 unique patients. No admission date is supplied; encounter_id is an ordering proxy only.

**Target.** `readmitted == '<30'` maps to 1; `'>30'` and `'NO'` map to 0. In the raw cohort, positives are 11,357 (11.16%).

**Population/exclusions.** Keep all rows as the analysis default. Discharge codes 11, 13, 14, 19, 20, 21 cover 2,423 candidate death/hospice encounters. Exclude only after mentor confirmation; report both cohorts.

**Success measures.** Later model evaluation should include recall, precision, F1, ROC-AUC, PR-AUC with prevalence, and precision@top-k% tied to follow-up capacity. Accuracy is misleading: predicting all negatives yields 88.84% accuracy and zero recall.

**Assumptions and risks.** Confirm field availability by discharge; timestamps are absent. Prevent target leakage and patient overlap. Group differences in Week 1 are descriptive associations, not causal findings.

**Responsible use.** Learning project only; not for clinical decision-making.
