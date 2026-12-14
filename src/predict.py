"""Inference helpers used by the Streamlit app and by the command line."""
import json

import joblib
import pandas as pd

from src import config as C
from src.explain import shap_values_positive_class


def load_churn_artifacts():
    pipe = joblib.load(C.MODELS / "churn_pipeline.joblib")
    background = joblib.load(C.MODELS / "shap_background.joblib")
    schema = json.loads((C.MODELS / "input_schema.json").read_text())
    return pipe, background, schema


def predict_churn(pipe, row: pd.DataFrame) -> float:
    return float(pipe.predict_proba(row[C.CHURN_NUM + C.CHURN_CAT])[:, 1][0])


def explain_churn(pipe, background, row: pd.DataFrame, top_n=10) -> pd.DataFrame:
    """Top SHAP contributions (positive = pushes towards churn) for a single customer."""
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xt = pd.DataFrame(prep.transform(row[C.CHURN_NUM + C.CHURN_CAT]),
                      columns=prep.get_feature_names_out())
    sv = shap_values_positive_class(clf, Xt, background)[0]
    out = pd.DataFrame({"feature": Xt.columns, "shap": sv})
    out["feature"] = out["feature"].str.replace(r"^(num|cat)__", "", regex=True)
    return out.reindex(out["shap"].abs().sort_values(ascending=False).index).head(top_n)


if __name__ == "__main__":
    pipe, bg, schema = load_churn_artifacts()
    row = pd.DataFrame([{**{c: schema["numeric"][c]["median"] for c in C.CHURN_NUM},
                         **{c: schema["categorical"][c]["mode"] for c in C.CHURN_CAT}}])
    print("Churn probability for an 'average' customer:", round(predict_churn(pipe, row), 3))
