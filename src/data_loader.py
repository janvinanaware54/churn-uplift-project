"""Load the two datasets. Downloads them once if they are not on disk."""
import urllib.request
import pandas as pd
from src import config as C


def _download(url, dest):
    print(f"Downloading {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        f.write(r.read())


def load_telco() -> pd.DataFrame:
    """Telco churn data with TotalCharges converted to numeric and target as 0/1."""
    if not C.TELCO_PATH.exists():
        _download(C.TELCO_URL, C.TELCO_PATH)
    df = pd.read_csv(C.TELCO_PATH)
    # TotalCharges has blank strings for brand-new customers -> NaN (imputed later in the pipeline)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df[C.CHURN_TARGET] = (df[C.CHURN_TARGET] == "Yes").astype(int)
    return df


def load_hillstrom() -> pd.DataFrame:
    """Hillstrom email data restricted to 'Womens E-Mail' (treated) vs 'No E-Mail' (control).

    Adds a binary column `treatment` (1 = got email, 0 = control).
    If automatic download fails, download the CSV manually and save it as data/raw/hillstrom.csv
    """
    if not C.HILLSTROM_PATH.exists():
        for url in C.HILLSTROM_URLS:          # try each mirror until one works
            try:
                tmp = C.HILLSTROM_PATH.with_suffix(".tmp")
                _download(url, tmp)
                pd.read_csv(tmp).to_csv(C.HILLSTROM_PATH, index=False)   # handles .gz too
                tmp.unlink()
                break
            except Exception as e:
                print("Download failed:", e)
    df = pd.read_csv(C.HILLSTROM_PATH)
    df = df[df[C.UPLIFT_TREATMENT].isin([C.TREATED_LABEL, C.CONTROL_LABEL])].copy()
    df["treatment"] = (df[C.UPLIFT_TREATMENT] == C.TREATED_LABEL).astype(int)
    return df.reset_index(drop=True)
