"""Central configuration: paths, column groups and experiment settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_RAW = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
WEB_DATA = ROOT / "web" / "src" / "data"
MODELS = ROOT / "ml" / "models"

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET = "Churn"
ID_COL = "customerID"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]

# Engineered features (see features.add_features)
ENGINEERED_NUMERIC = ["NumServices", "AvgChargePerMonth", "ChargeDelta"]
ENGINEERED_CATEGORICAL = ["TenureGroup"]

SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]

TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-72"]

# Simple business assumptions used for the cost-based threshold analysis.
# A retention offer costs RETENTION_COST; a churned customer that we fail to
# flag loses CHURN_LOSS of revenue. Values are illustrative and configurable.
RETENTION_COST = 100.0
CHURN_LOSS = 500.0
