"""Phase 1: train & compare churn models, save the best full pipeline.

Run:  python -m src.train_churn
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src import config as C
from src.data_loader import load_telco
from src.evaluate import classification_metrics
from src.explain import shap_values_positive_class
from src.features import build_preprocessor


def main():
    df = load_telco()
    X = df[C.CHURN_NUM + C.CHURN_CAT]
    y = df[C.CHURN_TARGET]

    # Stratified split keeps the churn ratio the same in train and test
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_STATE)

    # Class imbalance handled with class weights (no leakage, no resampling needed)
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=C.RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="logloss",
            random_state=C.RANDOM_STATE, n_jobs=-1),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.RANDOM_STATE)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
               "recall": "recall", "f1": "f1"}

    rows, fitted = [], {}
    for name, clf in models.items():
        # The preprocessor lives INSIDE the pipeline, so each CV fold fits it only on its
        # own training part -> no data leakage.
        pipe = Pipeline([("prep", build_preprocessor(C.CHURN_NUM, C.CHURN_CAT)), ("clf", clf)])
        cvres = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=1)
        pipe.fit(X_tr, y_tr)
        test = classification_metrics(y_te, pipe.predict_proba(X_te)[:, 1])
        row = {"model": name}
        row.update({f"cv_{k}": cvres[f"test_{k}"].mean() for k in scoring})
        row.update({f"test_{k}": v for k, v in test.items()})
        rows.append(row)
        fitted[name] = pipe
        print(f"{name:20s} CV PR-AUC={row['cv_pr_auc']:.3f}  test ROC-AUC={row['test_roc_auc']:.3f}")

    metrics = pd.DataFrame(rows).round(4)
    metrics.to_csv(C.REPORTS / "churn_metrics.csv", index=False)

    # Choose the winner on CROSS-VALIDATION PR-AUC (never on the test set)
    best_name = metrics.sort_values("cv_pr_auc", ascending=False).iloc[0]["model"]
    best = fitted[best_name]
    print("\nBest model:", best_name)
    joblib.dump(best, C.MODELS / "churn_pipeline.joblib")

    # ROC and PR curves for all models
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, pipe in fitted.items():
        RocCurveDisplay.from_estimator(pipe, X_te, y_te, ax=ax[0], name=name)
        PrecisionRecallDisplay.from_estimator(pipe, X_te, y_te, ax=ax[1], name=name)
    ax[0].set_title("ROC curve (test set)"); ax[1].set_title("Precision-Recall curve (test set)")
    fig.tight_layout(); fig.savefig(C.FIGURES / "churn_curves.png", dpi=130); plt.close(fig)

    # Input schema so the Streamlit form knows valid options / defaults
    schema = {"numeric": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                              "median": float(X[c].median())} for c in C.CHURN_NUM},
              "categorical": {c: {"options": sorted(X[c].dropna().unique().tolist()),
                                  "mode": X[c].mode()[0]} for c in C.CHURN_CAT},
              "best_model": best_name}
    (C.MODELS / "input_schema.json").write_text(json.dumps(schema, indent=2))

    # SHAP: background sample for the app + global summary plot
    prep, clf = best.named_steps["prep"], best.named_steps["clf"]
    names = prep.get_feature_names_out()
    Xt_te = pd.DataFrame(prep.transform(X_te), columns=names)
    background = pd.DataFrame(prep.transform(X_tr.sample(100, random_state=C.RANDOM_STATE)),
                              columns=names)
    joblib.dump(background, C.MODELS / "shap_background.joblib")
    sample = Xt_te.sample(min(500, len(Xt_te)), random_state=C.RANDOM_STATE)
    sv = shap_values_positive_class(clf, sample, background)
    plt.figure()
    shap.summary_plot(sv, sample, max_display=15, show=False)
    plt.tight_layout(); plt.savefig(C.FIGURES / "churn_shap_summary.png", dpi=130, bbox_inches="tight")
    plt.close()
    print("Saved model, metrics, schema and figures.")


if __name__ == "__main__":
    main()
