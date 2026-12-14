"""Phase 2: uplift modelling on the Hillstrom email experiment.

Run:  python -m src.train_uplift
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklift.metrics import qini_auc_score, qini_curve, uplift_at_k, uplift_auc_score, uplift_curve
from sklift.models import ClassTransformation, SoloModel, TwoModels
from xgboost import XGBClassifier

from src import config as C
from src.data_loader import load_hillstrom
from src.features import build_preprocessor


def xgb():
    return XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, eval_metric="logloss",
                         random_state=C.RANDOM_STATE, n_jobs=-1)


def main():
    df = load_hillstrom()
    feats = C.UPLIFT_NUM + C.UPLIFT_CAT
    X, y, t = df[feats], df[C.UPLIFT_TARGET], df["treatment"]

    # Stratify on treatment AND outcome so both groups are balanced in train and test
    strat = t.astype(str) + "_" + y.astype(str)
    X_tr, X_te, y_tr, y_te, t_tr, t_te = train_test_split(
        X, y, t, test_size=C.TEST_SIZE, stratify=strat, random_state=C.RANDOM_STATE)

    prep = build_preprocessor(C.UPLIFT_NUM, C.UPLIFT_CAT).set_output(transform="pandas")
    Xt_tr = prep.fit_transform(X_tr)     # fitted on TRAIN only
    Xt_te = prep.transform(X_te)

    models = {
        "S-Learner": SoloModel(xgb()),
        "T-Learner": TwoModels(xgb(), xgb(), method="vanilla"),
        "Class Transformation": ClassTransformation(xgb()),
    }
    scores = pd.DataFrame({"y": y_te.values, "treatment": t_te.values})
    rows = []
    for name, m in models.items():
        m.fit(Xt_tr, y_tr, t_tr)
        up = np.asarray(m.predict(Xt_te))
        scores[name] = up
        rows.append({
            "model": name,
            "uplift@30%": uplift_at_k(y_te, up, t_te, strategy="overall", k=0.3),
            "qini_auc": qini_auc_score(y_te, up, t_te),
            "uplift_auc": uplift_auc_score(y_te, up, t_te),
        })
        print(f"{name:22s} uplift@30%={rows[-1]['uplift@30%']:.4f}  qini_auc={rows[-1]['qini_auc']:.4f}")

    # 'Risk' baseline = a normal predictive model: who is LEAST likely to visit on their own?
    # Trained on the control group only, like a classic churn / lapse model.
    risk_model = xgb().fit(Xt_tr[t_tr.values == 0], y_tr[t_tr.values == 0])
    scores["Risk-based (lapse risk)"] = 1 - risk_model.predict_proba(Xt_te)[:, 1]
    up = scores["Risk-based (lapse risk)"].values
    rows.append({"model": "Risk-based (lapse risk)",
                 "uplift@30%": uplift_at_k(y_te, up, t_te, strategy="overall", k=0.3),
                 "qini_auc": qini_auc_score(y_te, up, t_te),
                 "uplift_auc": uplift_auc_score(y_te, up, t_te)})

    pd.DataFrame(rows).round(4).to_csv(C.REPORTS / "uplift_metrics.csv", index=False)
    scores.to_csv(C.REPORTS / "uplift_test_scores.csv", index=False)
    joblib.dump({"prep": prep, **models}, C.MODELS / "uplift_models.joblib")

    # Qini and uplift curves (own matplotlib code = full control, no version surprises)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in list(models) + ["Risk-based (lapse risk)"]:
        x, yq = qini_curve(y_te, scores[name], t_te)
        ax[0].plot(x, yq, label=name)
        x, yu = uplift_curve(y_te, scores[name], t_te)
        ax[1].plot(x, yu, label=name)
    for a, title, ylab in [(ax[0], "Qini curve", "Incremental visits"),
                           (ax[1], "Uplift curve", "Uplift (cumulative)")]:
        a.set_title(title); a.set_xlabel("Number of customers contacted"); a.set_ylabel(ylab)
        a.legend()
    # random-targeting reference line on the Qini plot
    x, yq = qini_curve(y_te, scores["T-Learner"], t_te)
    ax[0].plot([0, x[-1]], [0, yq[-1]], "k--", alpha=0.5, label="Random")
    fig.tight_layout(); fig.savefig(C.FIGURES / "uplift_curves.png", dpi=130); plt.close(fig)
    print("Saved uplift models, metrics, scores and curves.")


if __name__ == "__main__":
    main()
