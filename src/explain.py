"""SHAP helpers that work for Logistic Regression and tree models."""
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression


def shap_values_positive_class(clf, X_t: pd.DataFrame, background: pd.DataFrame) -> np.ndarray:
    """Return SHAP values (n_rows, n_features) for the churn (class 1) output."""
    if isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, background)
        sv = explainer.shap_values(X_t)
    else:
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_t)
    if isinstance(sv, list):          # older shap + random forest
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # newer shap + random forest: (n, features, classes)
        sv = sv[:, :, 1]
    return sv
