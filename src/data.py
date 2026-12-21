"""Load the IBM Telco customer churn data and turn it into model inputs."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "telco_churn.csv"
DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv")

YES_NO = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
CATEGORIES = ["gender", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
              "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
              "Contract", "PaymentMethod"]
NUMBERS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def load() -> pd.DataFrame:
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        pd.read_csv(DATA_URL).to_csv(DATA, index=False)
    df = pd.read_csv(DATA)
    # 11 brand-new customers (tenure 0) have a blank TotalCharges; they haven't been billed yet.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUMBERS].astype(float).copy()
    for col in YES_NO:
        X[col] = (df[col] == "Yes").astype(float)
    X = X.join(pd.get_dummies(df[CATEGORIES], dtype=float))
    # How much the bill went up: current monthly bill vs. their average so far.
    X["bill_vs_average"] = df["MonthlyCharges"] / (df["TotalCharges"] / df["tenure"].clip(lower=1)).clip(lower=1)
    return X


def target(df: pd.DataFrame):
    return (df["Churn"] == "Yes").astype(int).to_numpy()
