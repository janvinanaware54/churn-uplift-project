import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from src import config as C

st.set_page_config(page_title="Model Comparison", page_icon="📊", layout="wide")
st.title("📊 Model Comparison & Insights")

st.header("Phase 1: Churn models (Telco)")
p = C.REPORTS / "churn_metrics.csv"
if p.exists():
    st.dataframe(pd.read_csv(p).set_index("model"), use_container_width=True)
    st.caption("cv_* = 5-fold cross-validation on the training set; test_* = untouched 20% test set. "
               "The final model is chosen on CV PR-AUC. Class imbalance is handled with class weights.")
    for f, cap in [("churn_curves.png", "ROC and Precision-Recall curves"),
                   ("churn_shap_summary.png", "Global SHAP summary: what drives churn")]:
        if (C.FIGURES / f).exists():
            st.image(str(C.FIGURES / f), caption=cap)
else:
    st.warning("Run `python -m src.train_churn` first.")

st.header("Phase 2: Uplift models (Hillstrom)")
p = C.REPORTS / "uplift_metrics.csv"
if p.exists():
    st.dataframe(pd.read_csv(p).set_index("model"), use_container_width=True)
    st.caption("uplift@30% = extra visit rate in the top 30% when emailed vs not emailed. "
               "Qini AUC = area between the model's Qini curve and random targeting (higher is better).")
    if (C.FIGURES / "uplift_curves.png").exists():
        st.image(str(C.FIGURES / "uplift_curves.png"), caption="Qini and uplift curves (test set)")
else:
    st.warning("Run `python -m src.train_uplift` first.")
