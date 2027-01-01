"""Week 4 grouped model selection and calibration utilities."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
    precision_score, recall_score, f1_score)
from xgboost import XGBClassifier

SEED = 42
SPACE = {
    "model__n_estimators": [100, 200, 400, 600],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__max_depth": [2, 3, 4, 5],
    "model__min_child_weight": [1, 5, 10, 20],
    "model__subsample": [0.7, 0.85, 1.0],
    "model__colsample_bytree": [0.6, 0.8, 1.0],
    "model__reg_lambda": [1, 5, 10],
    "model__scale_pos_weight": [1, 3, 8],
}

def load_inputs(root):
    root = Path(root)
    df = pd.read_csv(root / "data/processed/model_table.csv",
        dtype={"patient_nbr": str, "encounter_id": str}, keep_default_na=False)
    meta = json.loads((root / "models/week3_baseline_metadata.json").read_text(encoding="utf-8-sig"))
    baseline = joblib.load(root / "models/week3_baseline.joblib")
    train = df.loc[df.split.eq("train")].reset_index(drop=True)
    hold = df.loc[df.split.eq("test")]
    assert len(df) == 101766 and df.encounter_id.is_unique
    assert set(train.fold) == set(range(5)) and hold.fold.eq(-1).all()
    assert not set(train.patient_nbr) & set(hold.patient_nbr)
    assert train.groupby("patient_nbr").fold.nunique().max() == 1
    assert train.groupby("fold").target.nunique().eq(2).all()
    prep = clone(baseline.steps[0][1]).set_params(sparse_threshold=0)
    num = list(prep.transformers[0][2])
    cat = list(prep.transformers[1][2])
    flags = list(prep.transformers[2][2])
    features = meta["features"]
    assert not set(features) & {"target", "readmitted", "patient_nbr", "encounter_id", "split", "fold", "discharge_group"}
    X = train[features].copy()
    X[num + flags] = X[num + flags].apply(pd.to_numeric, errors="raise")
    X[cat] = X[cat].astype(str)
    baseline.set_params(**{baseline.steps[0][0] + "__sparse_threshold": 0})
    return X, train.target.to_numpy(dtype=int), train.fold.to_numpy(), train, baseline, prep, cat

def make_xgb(prep):
    return Pipeline([("prep", clone(prep)), ("model", XGBClassifier(
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        random_state=SEED, n_jobs=6))])

def tune(X, y, folds, prep, out):
    search = RandomizedSearchCV(make_xgb(prep), SPACE, n_iter=25,
        scoring="average_precision", cv=PredefinedSplit(folds),
        random_state=SEED, refit=False, n_jobs=1, verbose=2, error_score="raise")
    search.fit(X, y)
    pd.DataFrame(search.cv_results_).to_csv(Path(out) / "search_results.csv", index=False)
    (Path(out) / "best_params.json").write_text(json.dumps(search.best_params_, indent=2), encoding="utf-8")
    return make_xgb(prep).set_params(**search.best_params_)

def top10(y, s):
    n = max(1, int(np.ceil(len(s) * 0.1)))
    return float(y[np.argsort(-s, kind="stable")[:n]].mean())

def compare(X, y, folds, baseline, xgb, out):
    rows, oof = [], {}
    for name, model in {"Baseline LR": baseline, "XGBoost": xgb}.items():
        scores = np.full(len(y), np.nan)
        for k in range(5):
            fit, val = folds != k, folds == k
            m = clone(model).fit(X.loc[fit], y[fit])
            scores[val] = m.predict_proba(X.loc[val])[:, 1]
            rows.append(dict(model=name, fold=k, ap=average_precision_score(y[val], scores[val]),
                roc_auc=roc_auc_score(y[val], scores[val]), precision_top10=top10(y[val], scores[val])))
        assert np.isfinite(scores).all()
        oof[name] = scores
    fm = pd.DataFrame(rows)
    comp = fm.groupby("model")[["ap", "roc_auc", "precision_top10"]].agg(["mean", "std"])
    gain = fm.pivot(index="fold", columns="model", values="ap")
    gain["gain"] = gain["XGBoost"] - gain["Baseline LR"]
    chosen = "XGBoost" if gain.gain.mean() >= .005 and (gain.gain > 0).sum() >= 4 else "Baseline LR"
    fm.to_csv(Path(out) / "fold_metrics.csv", index=False)
    comp.to_csv(Path(out) / "model_comparison.csv")
    gain.to_csv(Path(out) / "ap_gains.csv")
    return oof, chosen, gain

def logits(p):
    p = np.clip(np.asarray(p), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)

class ScoreCalibrator:
    def __init__(self, method):
        self.method = method
    def fit(self, p, y):
        if self.method == "sigmoid":
            self.est = LogisticRegression(C=1e6, max_iter=1000).fit(logits(p), y)
        elif self.method == "isotonic":
            self.est = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        return self
    def transform(self, p):
        if self.method == "sigmoid":
            return self.est.predict_proba(logits(p))[:, 1]
        if self.method == "isotonic":
            return self.est.predict(p)
        return np.asarray(p)

class CalibratedPipeline:
    def __init__(self, pipeline, calibrator):
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.classes_ = np.array([0, 1])
    def predict_proba(self, X):
        p = self.calibrator.transform(self.pipeline.predict_proba(X)[:, 1])
        return np.column_stack([1 - p, p])

def calibrate(X, y, folds, candidate, raw_oof, out):
    prob = {"none": raw_oof.copy(), "sigmoid": np.full(len(y), np.nan),
        "isotonic": np.full(len(y), np.nan)}
    for k in range(5):
        fit, val = folds != k, folds == k
        inner_folds = folds[fit]
        inner_X, inner_y = X.loc[fit], y[fit]
        inner_oof = np.full(len(inner_y), np.nan)
        for j in np.unique(inner_folds):
            it, iv = inner_folds != j, inner_folds == j
            m = clone(candidate).fit(inner_X.loc[it], inner_y[it])
            inner_oof[iv] = m.predict_proba(inner_X.loc[iv])[:, 1]
        assert np.isfinite(inner_oof).all()
        for method in ["sigmoid", "isotonic"]:
            cal = ScoreCalibrator(method).fit(inner_oof, inner_y)
            prob[method][val] = cal.transform(raw_oof[val])
    tab = pd.DataFrame([dict(method=m, brier=brier_score_loss(y, p),
        mean_predicted=p.mean(), observed_rate=y.mean(), ap=average_precision_score(y, p))
        for m, p in prob.items()]).set_index("method")
    best = tab.brier.min()
    method = next(m for m in ["none", "sigmoid", "isotonic"] if tab.loc[m, "brier"] <= best + .0001)
    p = prob[method]
    sweep = pd.DataFrame([dict(threshold=t, precision=precision_score(y, p >= t, zero_division=0),
        recall=recall_score(y, p >= t, zero_division=0), f1=f1_score(y, p >= t, zero_division=0),
        flagged_rate=(p >= t).mean()) for t in np.round(np.arange(.02, .61, .01), 2)])
    threshold = float(sweep.sort_values(["f1", "precision", "threshold"], ascending=False).iloc[0].threshold)
    tab.to_csv(Path(out) / "calibration.csv")
    sweep.to_csv(Path(out) / "threshold_sweep.csv", index=False)
    return prob, tab, method, threshold

def freeze(root, X, y, candidate, raw_oof, method, metadata):
    cal = ScoreCalibrator(method).fit(raw_oof, y)
    final = CalibratedPipeline(clone(candidate).fit(X, y), cal)
    joblib.dump(final, Path(root) / "models/week4_model.joblib")
    (Path(root) / "models/week4_model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return final

def evaluate_holdout_once(root, mentor_signoff=False):
    """Explicitly gated final evaluation. Never called during Week 4 development."""
    if not mentor_signoff:
        raise PermissionError("Mentor sign-off is required before scoring the holdout.")
    from sklearn.metrics import brier_score_loss
    root=Path(root)
    dest=root/"reports/week4/holdout_metrics.json"
    if dest.exists():
        raise FileExistsError("Holdout metrics already exist. Do not repeat evaluation.")
    meta=json.loads((root/"models/week4_model_metadata.json").read_text(encoding="utf-8"))
    final=joblib.load(root/"models/week4_model.joblib")
    df=pd.read_csv(root/"data/processed/model_table.csv",dtype={"patient_nbr":str,"encounter_id":str},keep_default_na=False)
    test=df.loc[df.split.eq("test")]
    X=test[meta["features"]].copy()
    prep=final.pipeline.steps[0][1]
    nums=list(prep.transformers[0][2])+list(prep.transformers[2][2])
    cats=list(prep.transformers[1][2])
    X[nums]=X[nums].apply(pd.to_numeric,errors="raise")
    X[cats]=X[cats].astype(str)
    y=test.target.to_numpy(dtype=int)
    p=final.predict_proba(X)[:,1]
    pred=p>=meta["threshold"]
    result=dict(ap=average_precision_score(y,p),roc_auc=roc_auc_score(y,p),
        brier=brier_score_loss(y,p),recall=recall_score(y,pred,zero_division=0),
        precision=precision_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),
        precision_top10=top10(y,p),flagged_rate=float(pred.mean()))
    dest.write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result
