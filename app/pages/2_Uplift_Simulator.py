import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from src import config as C
from src.simulation import compare_strategies, profit_curve

st.set_page_config(page_title="Uplift Simulator", page_icon="💰", layout="wide")
st.title("💰 Uplift Targeting Simulator")
st.markdown("Who should we send the offer to? Pick a budget and compare strategies on the "
            "**held-out randomised test set** (real treated vs control customers).")

path = C.REPORTS / "uplift_test_scores.csv"
if not path.exists():
    st.error("Run `python -m src.train_uplift` first.")
    st.stop()
df = pd.read_csv(path)

with st.sidebar:
    st.header("Assumptions")
    k = st.slider("Budget: % of customers to contact", 5, 100, 30, step=5) / 100
    value = st.number_input("Value of one extra website visit ($)", 0.0, 100.0, 3.0, 0.5)
    cost = st.number_input("Cost of contacting one customer ($)", 0.0, 10.0, 0.10, 0.05)

scores = {"S-Learner uplift": "S-Learner", "T-Learner uplift": "T-Learner",
          "Class-Transformation uplift": "Class Transformation",
          "Risk-based (lapse risk)": "Risk-based (lapse risk)"}
table = compare_strategies(df, scores, k, value, cost)
table = table.rename(columns={"contacted": "Customers contacted",
                              "incremental_visits": "Extra visits caused",
                              "cost": "Cost ($)", "profit": "Profit ($)"})
best = table.sort_values("Profit ($)", ascending=False).iloc[0]
st.success(f"Best strategy at this budget: **{best['strategy']}** with profit ${best['Profit ($)']:,.0f}")
st.dataframe(table.set_index("strategy").round(1), use_container_width=True)
st.bar_chart(table.set_index("strategy")["Profit ($)"])

st.subheader("Profit as the budget grows")
curves = pd.DataFrame({label: profit_curve(df["y"], df["treatment"], df[col], value, cost)
                       .set_index("k")["profit"] for label, col in scores.items()})
st.line_chart(curves)
st.caption("Uplift models rank by *change caused by the email*; the risk model ranks by "
           "*who is least likely to visit anyway*. Compare the two lines.")
