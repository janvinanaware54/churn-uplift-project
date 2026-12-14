import streamlit as st

st.set_page_config(page_title="Churn + Uplift", page_icon="📉", layout="wide")
st.title("📉 Customer Churn Prediction with Uplift Modeling")
st.markdown("""
**Problem:** Companies lose money in two ways: customers leave, and retention offers are wasted
on people who would have stayed (or never respond) anyway.

**This project answers two questions:**
1. **Who is likely to churn?** (Telco churn data, XGBoost / Random Forest / Logistic Regression, SHAP explanations)
2. **Who should we actually spend money on?** (Hillstrom email experiment, uplift models: S-Learner,
   T-Learner, Class Transformation, evaluated with Qini curves and a profit simulation)

Use the **sidebar pages**:
- **Churn Predictor**: enter a customer and see churn risk and why.
- **Uplift Simulator**: choose a budget and compare targeting strategies by profit.
- **Model Comparison**: metrics, curves and global insights.
""")
st.info("Churn probability tells you *who is at risk*. Uplift tells you *who is persuadable*. "
        "Those are not the same people.")
