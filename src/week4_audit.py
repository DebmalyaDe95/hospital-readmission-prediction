"""Week 4 explainability and development validation."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, roc_auc_score, recall_score,
    precision_score, brier_score_loss)
from sklearn.calibration import CalibrationDisplay
from src.week4_core import SEED

def calibration_plot(y, prob, out):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name,p in prob.items():
        CalibrationDisplay.from_predictions(y,p,n_bins=10,strategy="quantile",name=name,ax=ax)
    ax.set_title("Development calibration (quantile bins)")
    fig.tight_layout()
    fig.savefig(Path(out)/"calibration_curve.png",dpi=180)
    plt.close(fig)

def explain(final, X, out):
    import shap
    out=Path(out)
    base=final.pipeline
    prep,est=base.steps[0][1],base.steps[-1][1]
    names=prep.get_feature_names_out()
    sample=X.sample(min(2000,len(X)),random_state=SEED)
    xt=pd.DataFrame(prep.transform(sample),columns=names)
    if est.__class__.__name__=="XGBClassifier":
        explainer=shap.TreeExplainer(est)
    else:
        background=xt.iloc[:min(100,len(xt))]
        explainer=shap.LinearExplainer(est,background)
    sv=explainer(xt)
    plt.figure()
    shap.plots.beeswarm(sv,max_display=15,show=False)
    plt.tight_layout()
    plt.savefig(out/"shap_global.png",dpi=180,bbox_inches="tight")
    plt.close("all")
    cats=list(prep.transformers[1][2])
    def source(name):
        block,rest=name.split("__",1)
        if block!="cat": return rest
        return max((c for c in cats if rest.startswith(c+"_")),key=len)
    contrib=pd.DataFrame(sv.values,columns=names)
    contrib=contrib.T.groupby(source).sum().T
    importance=contrib.abs().mean().sort_values(ascending=False)
    importance.to_csv(out/"shap_importance.csv",header=["mean_abs_shap"])
    # Synthetic profiles use modes/medians and deliberately varied utilisation.
    numeric=list(prep.transformers[0][2])
    flags=list(prep.transformers[2][2])
    profile={}
    for c in X.columns:
        profile[c]=X[c].median() if c in numeric+flags else X[c].mode().iloc[0]
    synthetic=pd.DataFrame([profile.copy() for _ in range(3)],columns=X.columns)
    for i,(inp,emerg) in enumerate([(0,0),(1,1),(4,2)]):
        synthetic.loc[i,["number_inpatient","number_emergency","number_outpatient",
            "total_prior_visits","had_prior_inpatient","had_prior_emergency"]]=[inp,emerg,0,inp+emerg,int(inp>0),int(emerg>0)]
    sx=pd.DataFrame(prep.transform(synthetic),columns=names)
    local=explainer(sx)
    scores=final.predict_proba(synthetic)[:,1]
    lines=["# SHAP individual examples","",
        "These are synthetic illustrative profiles, not patient records. Scores are the selected model outputs. SHAP contributions explain the underlying model in log-odds before calibration. The profiles use typical values with varied prior utilisation.",""]
    grouped=pd.DataFrame(local.values,columns=names).T.groupby(source).sum().T
    for i,label in enumerate(["Low utilisation","Middle utilisation","High utilisation"]):
        lines += [f"## {label}",f"Selected score {scores[i]:.4f}.","",
            "| Feature | SHAP contribution |","| --- | --- |"]
        for f in grouped.iloc[i].abs().sort_values(ascending=False).head(5).index:
            lines.append(f"| {f} | {grouped.loc[i,f]:+.4f} |")
        lines.append("")
    (out/"shap_examples.md").write_text("\n".join(lines),encoding="utf-8")
    shap.plots.waterfall(local[2],max_display=10,show=False)
    plt.tight_layout()
    plt.savefig(out/"shap_local_high.png",dpi=180,bbox_inches="tight")
    plt.close("all")
    return importance

def subgroups(train, p, threshold, out):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y=train.target.to_numpy(dtype=int)
    audit=train[["gender","race","admission_type_id"]].astype(str).copy()
    audit["age_group"]=pd.cut(pd.to_numeric(train.age_mid),[0,40,60,80,120],
        right=False,labels=["<40","40-59","60-79","80+"]).astype(str)
    rows=[]
    for col in audit:
        for value,idx in audit.groupby(col).indices.items():
            a,b=y[idx],p[idx]
            pred=b>=threshold
            both=len(np.unique(a))==2
            row=dict(feature=col,group=value,n=len(a),positives=int(a.sum()),
                observed=a.mean(),predicted=b.mean(),
                roc_auc=roc_auc_score(a,b) if both else np.nan,
                ap=average_precision_score(a,b) if both else np.nan,
                recall=recall_score(a,pred,zero_division=0),
                precision=precision_score(a,pred,zero_division=0),flagged_rate=pred.mean(),
                small_sample=int(a.sum())<100,suppressed=len(a)<20)
            if len(a)<20:
                for k in ["n","positives","observed","predicted","roc_auc","ap","recall","precision","flagged_rate"]:
                    row[k]=np.nan
            rows.append(row)
    result=pd.DataFrame(rows)
    result.to_csv(Path(out)/"subgroups.csv",index=False)
    return result

def ablate(X,y,folds,candidate,full_ap,out):
    rows=[]
    for feature in ["discharge_group","payer_code","medical_specialty","race"]:
        if feature not in X.columns:
            rows.append(dict(feature=feature,status="already excluded",mean_ap=np.nan,delta_ap=np.nan))
            continue
        model=clone(candidate)
        prep=model.steps[0][1]
        cols=[(n,t,[c for c in cs if c!=feature]) for n,t,cs in prep.transformers]
        model.set_params(**{model.steps[0][0]+"__transformers":cols})
        scores=[]
        for k in range(5):
            fit,val=folds!=k,folds==k
            m=clone(model).fit(X.loc[fit],y[fit])
            scores.append(average_precision_score(y[val],m.predict_proba(X.loc[val])[:,1]))
        rows.append(dict(feature=feature,status="tested",mean_ap=np.mean(scores),delta_ap=np.mean(scores)-full_ap))
        pd.DataFrame(rows).to_csv(Path(out)/"ablation.csv",index=False)
    pd.DataFrame(rows).to_csv(Path(out)/"ablation.csv",index=False)
