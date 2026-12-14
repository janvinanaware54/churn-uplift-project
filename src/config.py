"""Central place for paths and constants used by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

TELCO_PATH = DATA_RAW / "telco.csv"
HILLSTROM_PATH = DATA_RAW / "hillstrom.csv"

TELCO_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
             "master/data/Telco-Customer-Churn.csv")
HILLSTROM_URLS = [
    "https://github.com/maks-sh/scikit-uplift-data/releases/download/hillstrom-v1/hillstorm_no_indices.csv.gz",
    "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---- Telco columns ----
CHURN_TARGET = "Churn"
CHURN_ID = "customerID"
CHURN_NUM = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CHURN_CAT = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
             "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
             "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
             "PaperlessBilling", "PaymentMethod"]

# ---- Hillstrom columns ----
UPLIFT_NUM = ["recency", "history", "mens", "womens", "newbie"]
UPLIFT_CAT = ["history_segment", "zip_code", "channel"]
UPLIFT_TARGET = "visit"          # did the customer visit the website?
UPLIFT_TREATMENT = "segment"     # which email they received
TREATED_LABEL = "Womens E-Mail"
CONTROL_LABEL = "No E-Mail"

for p in (DATA_RAW, DATA_PROCESSED, MODELS, REPORTS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)
