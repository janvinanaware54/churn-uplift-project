import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import config as C
from src.predict import explain_churn, load_churn_artifacts, predict_churn

st.set_page_config(page_title="Churn Predictor", page_icon="🔮", layout="wide")
st.title("🔮 Churn Predictor")


@st.cache_resource
def get_artifacts():
    return load_churn_artifacts()


try:
    pipe, background, schema = get_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run `python -m src.train_churn` first.")
    st.stop()

cat, num = schema["categorical"], schema["numeric"]
st.caption(f"Model in use: **{schema['best_model']}**")

c1, c2, c3 = st.columns(3)
with c1:
    tenure = st.slider("Tenure (months)", 0, 72, int(num["tenure"]["median"]))
    monthly = st.slider("Monthly charges", 15.0, 125.0, float(num["MonthlyCharges"]["median"]))
    senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda v: "Yes" if v else "No")
with c2:
    contract = st.selectbox("Contract", cat["Contract"]["options"], index=cat["Contract"]["options"].index(cat["Contract"]["mode"]))
    internet = st.selectbox("Internet service", cat["InternetService"]["options"])
    payment = st.selectbox("Payment method", cat["PaymentMethod"]["options"])
with c3:
    tech = st.selectbox("Tech support", cat["TechSupport"]["options"])
    security = st.selectbox("Online security", cat["OnlineSecurity"]["options"])
    paperless = st.selectbox("Paperless billing", cat["PaperlessBilling"]["options"])

# Everything not on the form falls back to the most common value in the training data
row = {c: cat[c]["mode"] for c in C.CHURN_CAT}
row.update({"Contract": contract, "InternetService": internet, "PaymentMethod": payment,
            "TechSupport": tech, "OnlineSecurity": security, "PaperlessBilling": paperless})
row.update({"tenure": tenure, "MonthlyCharges": monthly, "SeniorCitizen": senior,
            "TotalCharges": tenure * monthly})
row_df = pd.DataFrame([row])

if st.button("Predict churn risk", type="primary"):
    p = predict_churn(pipe, row_df)
    level = "🔴 High" if p >= 0.6 else "🟠 Medium" if p >= 0.3 else "🟢 Low"
    st.metric("Churn probability", f"{p:.1%}", help="Probability this customer leaves")
    st.subheader(f"Risk level: {level}")

    contrib = explain_churn(pipe, background, row_df, top_n=10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(contrib["feature"], contrib["shap"],
            color=["#d9534f" if v > 0 else "#5cb85c" for v in contrib["shap"]])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("SHAP value (red pushes towards churn, green towards staying)")
    st.pyplot(fig)
    st.caption("SHAP shows how much each feature moved this customer's prediction.")
