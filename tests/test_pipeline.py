import numpy as np
import pandas as pd

from src import config as C
from src.features import build_preprocessor
from src.simulation import evaluate_selection


def test_preprocessor_handles_missing_and_unseen():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": ["x", "y", np.nan]})
    pre = build_preprocessor(["a"], ["b"]).fit(df)
    out = pre.transform(pd.DataFrame({"a": [np.nan], "b": ["new_category"]}))
    assert out.shape[0] == 1 and not np.isnan(out).any()


def test_selection_uplift_math():
    # emailed customers visit 50%, non-emailed 0% -> uplift 0.5
    y = np.array([1, 0, 0, 0]); t = np.array([1, 1, 0, 0])
    res = evaluate_selection(y, t, np.ones(4), 1.0, value_per_visit=10, cost_per_contact=1)
    assert abs(res["incremental_visits"] - 2.0) < 1e-9
    assert abs(res["profit"] - (2 * 10 - 4 * 1)) < 1e-9


def test_config_columns_defined():
    assert C.CHURN_TARGET == "Churn" and len(C.CHURN_CAT) == 15
