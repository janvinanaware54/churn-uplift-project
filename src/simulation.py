"""Business simulation: how much profit does each targeting strategy make?

We use the RANDOMISED holdout data (some customers got the email, some did not), so the
real uplift of any selected group can be measured honestly:
    uplift of group = visit rate (emailed) - visit rate (not emailed)
"""
import numpy as np
import pandas as pd


def evaluate_selection(y, t, score, k, value_per_visit, cost_per_contact) -> dict:
    """Contact the top-k fraction of customers ranked by `score` and measure the outcome."""
    y, t, score = map(np.asarray, (y, t, score))
    n_sel = max(int(round(k * len(y))), 1)
    idx = np.argsort(-score, kind="stable")[:n_sel]
    ys, ts = y[idx], t[idx]
    if ts.sum() == 0 or (1 - ts).sum() == 0:
        return {"contacted": n_sel, "incremental_visits": np.nan, "cost": np.nan, "profit": np.nan}
    uplift_rate = ys[ts == 1].mean() - ys[ts == 0].mean()
    incr = uplift_rate * n_sel
    cost = n_sel * cost_per_contact
    return {"contacted": n_sel, "incremental_visits": incr, "cost": cost,
            "profit": incr * value_per_visit - cost}


def profit_curve(y, t, score, value_per_visit, cost_per_contact, ks=None) -> pd.DataFrame:
    ks = np.linspace(0.05, 1.0, 20) if ks is None else ks
    rows = [{"k": k, **evaluate_selection(y, t, score, k, value_per_visit, cost_per_contact)}
            for k in ks]
    return pd.DataFrame(rows)


def compare_strategies(df, score_cols: dict, k, value_per_visit, cost_per_contact,
                       n_random=20, seed=0) -> pd.DataFrame:
    """df has columns y, treatment + one column per score. Returns a tidy comparison table."""
    rows = []
    # Strategy 1: contact everyone
    rows.append({"strategy": "Target everyone", **evaluate_selection(
        df["y"], df["treatment"], np.zeros(len(df)), 1.0, value_per_visit, cost_per_contact)})
    # Strategy 2: random k% (averaged over several random draws)
    rng = np.random.default_rng(seed)
    rnd = pd.DataFrame([evaluate_selection(df["y"], df["treatment"], rng.random(len(df)), k,
                                           value_per_visit, cost_per_contact)
                        for _ in range(n_random)]).mean()
    rows.append({"strategy": f"Random top {int(k*100)}%", **rnd.to_dict()})
    # Strategies 3+: model-ranked top k%
    for label, col in score_cols.items():
        rows.append({"strategy": f"{label} top {int(k*100)}%", **evaluate_selection(
            df["y"], df["treatment"], df[col], k, value_per_visit, cost_per_contact)})
    return pd.DataFrame(rows)
