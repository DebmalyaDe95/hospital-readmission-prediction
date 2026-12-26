"""Generate Week 3 narrative reports from aggregate outputs only."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "reports/week3"
meta = json.loads((ROOT / "models/week3_baseline_metadata.json").read_text(encoding="utf-8"))
comparison = pd.read_csv(D / "model_comparison.csv").set_index("model")
sd = pd.read_csv(D / "fold_variability.csv").set_index("model")
tuned = pd.read_csv(D / "tuned_comparison.csv").set_index("model")
default = pd.read_csv(D / "pooled_default_metrics.csv").set_index("model")
audit = pd.read_csv(D / "fold_audit.csv")
coef = pd.read_csv(D / "coefficients.csv", index_col=0).coefficient
name = meta["model"]
chosen = tuned.loc[name]
n = int(audit.encounters.sum())
pos = int(audit.positives.sum())
prev = pos / n
def pct(x): return f"{100*x:.2f}%"
def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"] +
        ["| " + " | ".join(map(str, row)) + " |" for row in rows])
rows = []
for model, r in comparison.iterrows():
    rows.append([model, f'{r.roc_auc:.4f}', f'{r.ap:.4f} ± {sd.loc[model,"ap"]:.4f}',
        f'{r.pr_auc:.4f}', pct(r.recall), pct(r.precision), f'{r.f1:.4f}',
        pct(r.precision_top10), pct(r.flagged_rate)])
trows = []
for model, r in tuned.iterrows():
    b = default.loc[model]
    trows.append([model, f'{r.threshold:.2f}', pct(b.recall), pct(r.recall),
        pct(b.precision), pct(r.precision), f'{b.f1:.4f}', f'{r.f1:.4f}',
        pct(r.flagged_rate)])
(D / "metrics_report.md").write_text(f"""# Week 3 metrics report

## Evaluation design

These are out-of-fold (OOF) development results for {n:,} training encounters, including {pos:,} positives ({pct(prev)}). Each score comes from a fit that excluded the encounter's entire patient group. The separate holdout was not scored. The positive outcome is readmission within 30 days. The unit is an encounter, so the top 10% is not a patient-level queue.

## Default threshold of 0.50

The table shows means across the five folds. AP includes its sample standard deviation across folds. Full fold results and standard deviations for all metrics are in the accompanying CSV files.

{table(["Model","ROC-AUC","AP ± SD","PR-AUC","Recall","Precision","F1","Precision top 10%","Flagged"], rows)}

ROC-AUC measures ranking across thresholds. AP is the weighted precision summary and PR-AUC is trapezoidal area under the precision-recall curve. The dummy uses a constant score within each fold. Trapezoidal interpolation between its endpoints can give an inflated PR-AUC of roughly (1 + prevalence)/2. AP and the prevalence reference are more informative for this no-skill comparison. Stable input order breaks top-10% score ties, especially for the dummy. Pooled dummy scores can vary by fold because each fit has a different training prevalence.

## Selected development model

{ name } has the highest mean fold AP among the logistic strategies. Its mean AP is {comparison.loc[name,"ap"]:.4f}, compared with positive prevalence {prev:.4f}. Its selected threshold is {meta["threshold"]:.2f}, chosen by maximum pooled OOF F1 on the 0.05-spaced grid. At this threshold recall is {pct(chosen.recall)}, precision is {pct(chosen.precision)}, F1 is {chosen.f1:.4f}, and {pct(chosen.flagged_rate)} of encounters are flagged.

The pooled confusion matrix contains TN {int(chosen.tn):,}, FP {int(chosen.fp):,}, FN {int(chosen.fn):,}, and TP {int(chosen.tp):,}. See [confusion matrix](oof_confusion_matrix.png) and [ROC and precision-recall curves](oof_curves.png).

These scores were also used for model and threshold selection, which can make the selected results optimistic. They are not independent test estimates. Scores from weighted or sampled models may be poorly calibrated. The dataset is historical and the model has no clinical validation.
""", encoding="utf-8")
(D / "imbalance_comparison.md").write_text(f"""# Week 3 imbalance comparison

All strategies use the same five patient-grouped folds. Plain logistic regression uses default class weights. Balanced regression weights classes inversely to their frequency. Random undersampling retains approximately two negatives per positive during each training fit. Validation folds retain their original prevalence.

## Threshold comparison

The default and tuned columns below use pooled OOF predictions. For each real model, the tuned threshold maximizes pooled F1 on the 0.05–0.95 grid, with ties resolved by precision and then the higher threshold.

{table(["Model","Tuned threshold","Recall 0.50","Recall tuned","Precision 0.50","Precision tuned","F1 0.50","F1 tuned","Flagged tuned"], trows)}

Plain regression has the highest mean fold AP ({comparison.loc[name,"ap"]:.4f}) under the selection rule. The three logistic strategies have similar ranking performance. Weighting and undersampling change the score scale and default-threshold behavior. Threshold adjustment also improves the plain model's recall. Differences are small and do not establish a reliable advantage.

For the selected model, fold AP standard deviation is {sd.loc[name,"ap"]:.4f} and ROC-AUC standard deviation is {sd.loc[name,"roc_auc"]:.4f}. Fold variation reflects differences in patient composition and is not a confidence interval. A review team would need to specify capacity and the costs of missed and unnecessary reviews before setting an operational threshold.

See [model comparison](model_comparison.csv), [fold metrics](fold_metrics.csv), [fold variability](fold_variability.csv), [tuned comparison](tuned_comparison.csv), and [threshold sweep](threshold_sweep.csv).
""", encoding="utf-8")
(D / "leakage_prevention.md").write_text(f"""# Week 3 leakage prevention

## Split evidence

The stored Week 2 table contains 101,766 encounters. The development portion contains {n:,} encounters across folds 0–4. The remaining 20,488 encounters have fold -1. The notebook asserts unique encounter IDs, no patient overlap between development and holdout, exactly one development fold per patient, and both target classes in every development fold. [Fold audit](fold_audit.csv) gives aggregate counts.

## Feature controls

The target and original outcome, encounter ID, patient ID, split and fold are excluded from predictors. Patient ID is used only for grouping. I also excluded discharge_group following the Week 2 leakage log, because the proposed death/hospice exclusion has not been approved. No rows were removed. The candidate six-code exclusion remains a mentor decision.

Diagnosis, test, treatment and medication fields lack timestamps confirming availability at discharge. Their timing needs verification before any operational use. Race and gender remain candidate predictors from Week 2 and require subgroup and fairness review. Source prior-utilization counts are used without computing future encounter counts.

## Fold controls

Imputation, scaling and encoding are fitted inside each training fold. Random undersampling occurs only after the training-fold preprocessing step. Validation rows are never resampled. Each OOF score comes from a fit that excluded its patient's group. The holdout was not scored or used to choose a model or threshold. The selected OOF results may be optimistic because they informed selection.

Patient-level tables and scores are kept out of the Week 3 reports and notebook outputs. Keep the local model and all patient-level files private unless sharing is explicitly approved.
""", encoding="utf-8")
negative = [[str(k), f"{v:.4f}"] for k,v in coef.head(5).items()]
positive = [[str(k), f"{v:.4f}"] for k,v in coef.tail(5).sort_values(ascending=False).items()]
(D / "week4_handoff.md").write_text(f"""# Week 4 handoff

The selected development pipeline is {name}, refitted on all {n:,} development encounters. The threshold is {meta["threshold"]:.2f}. The local fitted pipeline is `models/week3_baseline.joblib` and its metadata is `models/week3_baseline_metadata.json`. The model artifact is excluded from Git. The metadata records feature order, package versions, seed and selection rules. Load joblib files only from a trusted source.

## Coefficient review

Positive coefficients increase fitted log-odds conditional on the other encoded features. Negative coefficients decrease them. Scaled numeric and categorical coefficients have different units. Associations are not causal effects. Correlated variables can split the signal.

### Largest positive coefficients

{table(["Encoded feature","Coefficient"], positive)}

### Largest negative coefficients

{table(["Encoded feature","Coefficient"], negative)}

Prior inpatient use appears among the positive signals. Review the negative categorical coefficients for coding, missingness and workflow effects. Sensitive attributes and uncertain feature timing require further review. The full list is in [coefficients](coefficients.csv).

## Next steps

Reuse the same patient-grouped folds for XGBoost comparison and tuning. Compare AP, ROC-AUC, precision at top 10% and threshold-dependent metrics against this baseline. Assess calibration and use SHAP for model review. Review subgroup performance and the discharge disposition exclusion decision with the mentor. Freeze the final evaluation protocol before scoring the holdout. The historical dataset has no timestamps to verify all feature availability and no independent clinical validation.
""", encoding="utf-8")
print("Week 3 narrative reports written.")
