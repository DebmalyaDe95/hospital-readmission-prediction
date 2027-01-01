from pathlib import Path
import sys, json, os, time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.week4_core import *
D=ROOT/"reports/week4"
private=ROOT/"data/processed"
def main(stage):
    X,y,folds,train,baseline,prep,cat=load_inputs(ROOT)
    if stage=="search":
        tune(X,y,folds,prep,D)
    elif stage=="compare":
        params=json.loads((D/"best_params.json").read_text(encoding="utf-8"))
        xgb=make_xgb(prep).set_params(**params)
        oof,chosen,gain=compare(X,y,folds,baseline,xgb,D)
        joblib.dump(clone(xgb).fit(X,y), ROOT/"models/week4_tuned_xgboost.joblib")
        np.savez_compressed(private/"week4_raw_oof.npz",**{k.replace(" ","_"):v for k,v in oof.items()})
        (D/"selection.json").write_text(json.dumps({"chosen":chosen,"mean_ap_gain":float(gain.gain.mean()),"fold_wins":int((gain.gain>0).sum())},indent=2))
    elif stage=="calibrate":
        params=json.loads((D/"best_params.json").read_text())
        choice=json.loads((D/"selection.json").read_text())["chosen"]
        candidate=make_xgb(prep).set_params(**params) if choice=="XGBoost" else baseline
        raw=np.load(private/"week4_raw_oof.npz") [choice.replace(" ","_")]
        prob,tab,method,threshold=calibrate(X,y,folds,candidate,raw,D)
        np.savez_compressed(private/"week4_calibration_oof.npz",**prob)
        metadata=dict(model=choice,calibration=method,threshold=threshold,features=list(X.columns),seed=SEED,
            best_params=params,evaluation="OOF development only",holdout_scored=False,
            selection_rule="AP gain >= 0.005 and >= 4 fold wins",calibration_rule="Brier; prefer simpler within 0.0001")
        (D/"frozen_choices.json").write_text(json.dumps(metadata,indent=2))
        freeze(ROOT,X,y,candidate,raw,method,metadata)
        train[["encounter_id","patient_nbr","target"]].assign(probability=prob[method]).to_csv(
            private/"week4_oof_scores.csv",index=False)
        print(tab,flush=True)
    elif stage=="audit":
        import matplotlib
        matplotlib.use("Agg")
        from src.week4_audit import calibration_plot, explain, subgroups, ablate
        params=json.loads((D/"best_params.json").read_text())
        meta=json.loads((D/"frozen_choices.json").read_text())
        choice=meta["model"]
        candidate=make_xgb(prep).set_params(**params) if choice=="XGBoost" else baseline
        prob=dict(np.load(private/"week4_calibration_oof.npz"))
        calibration_plot(y,prob,D)
        subgroups(train,prob[meta["calibration"]],meta["threshold"],D)
        final=joblib.load(ROOT/"models/week4_model.joblib")
        explain(final,X,D)
        fm=pd.read_csv(D/"fold_metrics.csv")
        full=fm.loc[fm.model.eq(choice),"ap"].mean()
        ablate(X,y,folds,candidate,full,D)
    else:
        raise ValueError(stage)
if __name__=="__main__": main(sys.argv[1])
