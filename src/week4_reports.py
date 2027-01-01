"""Write Week 4 narrative reports from aggregate results."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/"reports/week4"
read=lambda f: json.loads((D/f).read_text(encoding="utf-8-sig"))
meta=read("frozen_choices.json")
sel=read("selection.json")
fm=pd.read_csv(D/"fold_metrics.csv")
cal=pd.read_csv(D/"calibration.csv").set_index("method")
sub=pd.read_csv(D/"subgroups.csv")
ab=pd.read_csv(D/"ablation.csv")
shap=pd.read_csv(D/"shap_importance.csv",index_col=0).iloc[:,0]
sweep=pd.read_csv(D/"threshold_sweep.csv")
best=sweep.sort_values(["f1","precision","threshold"],ascending=False).iloc[0]
chosen=meta["model"]
def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |"]+
        ["| "+" | ".join(map(str,r))+" |" for r in rows])
def save(name,text): (D/name).write_text(text,encoding="utf-8")
means=fm.groupby("model")[["ap","roc_auc","precision_top10"]].mean()
std=fm.groupby("model")[["ap","roc_auc","precision_top10"]].std()
folds=[[r.model,int(r.fold),f"{r.ap:.4f}",f"{r.roc_auc:.4f}",f"{r.precision_top10:.4f}"] for r in fm.itertuples()]
summary=[[m,*[f"{means.loc[m,c]:.4f} ± {std.loc[m,c]:.4f}" for c in means.columns]] for m in means.index]
save("model_comparison_report.md",f"""# Week 4 model comparison

## Decision

Selected {chosen}. XGBoost's mean AP gain over the Week 3 baseline was {sel["mean_ap_gain"]:+.4f}, with {sel["fold_wins"]} of five fold wins. The prewritten rule required a gain of at least 0.005 and four wins. The rule is in [decision protocol](decision_protocol.md).

## Five-fold results

{table(["Model","Fold","AP","ROC-AUC","Precision top 10%"],folds)}

## Mean and standard deviation

{table(["Model","AP","ROC-AUC","Precision top 10%"],summary)}

Both models use the same patient-grouped folds and feature set. XGBoost used 25 randomly sampled settings, evaluated by mean AP. The best settings are in [best parameters](best_params.json) and all trials in [search results](search_results.csv). Tuning and comparison use the same folds, so the XGBoost results may be optimistic. Fold standard deviations describe variation and are not confidence intervals.
""")
calrows=[[m,f"{r.brier:.5f}",f"{r.mean_predicted:.4f}",f"{r.observed_rate:.4f}",f"{r.ap:.4f}"] for m,r in cal.iterrows()]
prev=cal.observed_rate.iloc[0]
save("calibration_report.md",f"""# Week 4 calibration report

{table(["Method","Brier","Mean predicted","Observed rate","AP"],calrows)}

Lower Brier is better. A constant prediction at the development prevalence has Brier {prev*(1-prev):.5f}. Sigmoid calibration fits logistic regression to the logit of the raw score. Isotonic calibration fits a monotone step function and can introduce ties. The selected method is {meta["calibration"]}. The prewritten rule retains raw scores when their Brier loss is within 0.0001 of the minimum. Here the differences are very small.

For each outer fold, calibrators were fitted on inner out-of-fold scores from its training portion. No outer validation labels were used to fit that fold's calibrator. Model settings were selected using all development folds, and method selection used the pooled development scores. Results may therefore be optimistic.

[Calibration curve](calibration_curve.png) uses quantile bins. The new threshold is {meta["threshold"]:.2f}, selected by pooled development F1. At that threshold precision is {best.precision:.2%}, recall is {best.recall:.2%}, F1 is {best.f1:.4f}, and the flagged encounter share is {best.flagged_rate:.2%}. This threshold is an educational choice. A real review team would need to define capacity and error costs.
""")
top=[[str(f),f"{v:.4f}"] for f,v in shap.head(15).items()]
save("shap_report.md",f"""# Week 4 SHAP report

## Global explanation

SHAP values describe contributions to the underlying model's log-odds before calibration. They are not percentage-point changes in calibrated risk. The global beeswarm uses a reproducible sample of up to 2,000 development encounters. The grouped ranking sums encoded contributions within each original feature before taking mean absolute values.

{table(["Feature","Mean absolute SHAP"],top)}

See [global beeswarm](shap_global.png), [grouped importance](shap_importance.csv), [three synthetic examples](shap_examples.md), and [synthetic high-utilisation waterfall](shap_local_high.png).

## Plausibility

Prior utilisation features may share credit with their total and indicators. Review influential diagnosis and treatment features for availability at discharge. Payer and race may reflect access or documentation patterns. SHAP describes model associations and cannot establish causes. Individual examples are synthetic profiles, and their scores do not represent real patients.
""")
eligible=sub.loc[~sub.suppressed & ~sub.small_sample]
gaps=[]
for feature,g in eligible.groupby("feature"):
    gaps.append([feature,f"{g.observed.max()-g.observed.min():.3f}",
        f"{g.recall.max()-g.recall.min():.3f}",f"{g.precision.max()-g.precision.min():.3f}",
        f"{(g.predicted-g.observed).abs().max():.3f}"])
abrows=[[r.feature,r.status, f"{r.mean_ap:.4f}" if pd.notna(r.mean_ap) else "—",
    f"{r.delta_ap:+.4f}" if pd.notna(r.delta_ap) else "—"] for r in ab.itertuples()]
maxauc=fm.roc_auc.max()
save("validation_report.md",f"""# Week 4 validation report

## Scope

All results use the stored patient-grouped development folds. The holdout remains unscored pending mentor sign-off. The guide's final holdout result is therefore pending. The fitted model is educational and has no clinical validation.

## Subgroups

[Subgroup metrics](subgroups.csv) report gender, race, admission type and age bands at the single selected threshold. Observed and predicted rates, AP, ROC-AUC, recall, precision and flagged rate are included. Groups with fewer than 100 positives are flagged. Metrics for groups with fewer than 20 encounters are suppressed. AP depends on prevalence.

The table shows ranges across groups with at least 100 positives and 20 encounters. Differences are descriptive and have no uncertainty intervals.

{table(["Grouping","Observed rate range","Recall range","Precision range","Largest absolute mean calibration gap"],gaps)}

Investigate gaps with the mentor before operational use. Small groups can have unstable estimates, and differences may reflect documentation and access.

## Leakage checks

Identifiers, outcome, split and fold are excluded from features. Patient boundaries were checked. Preprocessing was fitted within each training fold. Discharge group was already excluded following Week 2 review. No additional exclusions were applied. Timing of diagnoses, tests and treatments remains unverified. The highest observed fold ROC-AUC was {maxauc:.4f}; an unusually high value would trigger further investigation. A modest value cannot rule out leakage.

## Feature ablation

{table(["Feature removed","Status","Mean AP","AP change"],abrows)}

Ablation refits the selected model on the same folds. Changes show model dependence and do not establish leakage or causality. Correlated predictors can compensate for each other. Verify timing and coding with the mentor.

## Handoff

The tuned XGBoost candidate is also saved locally as `models/week4_tuned_xgboost.joblib` for reference. The selected model and metadata are in `models/week4_model.joblib` and `models/week4_model_metadata.json`. The patient-level OOF file is private under `data/processed/`. For Week 5, use development scores to define risk tiers. Freeze all choices and obtain mentor sign-off before the one-time holdout evaluation.
""")
print("Reports written.")
