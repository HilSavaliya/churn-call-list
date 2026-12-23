import numpy as np
import pandas as pd

from src.data import features
from src.model import NOT_A_REASON, make_model, reasons


def customers(n=40, seed=0):
    rng = np.random.default_rng(seed)
    pick = lambda opts: rng.choice(opts, n)
    df = pd.DataFrame({
        "gender": pick(["Male", "Female"]), "SeniorCitizen": pick([0, 1]),
        "Partner": pick(["Yes", "No"]), "Dependents": pick(["Yes", "No"]),
        "tenure": rng.integers(0, 72, n), "PhoneService": pick(["Yes", "No"]),
        "MultipleLines": pick(["Yes", "No", "No phone service"]),
        "InternetService": pick(["DSL", "Fiber optic", "No"]),
        "OnlineSecurity": pick(["Yes", "No"]), "OnlineBackup": pick(["Yes", "No"]),
        "DeviceProtection": pick(["Yes", "No"]), "TechSupport": pick(["Yes", "No"]),
        "StreamingTV": pick(["Yes", "No"]), "StreamingMovies": pick(["Yes", "No"]),
        "Contract": pick(["Month-to-month", "One year", "Two year"]),
        "PaperlessBilling": pick(["Yes", "No"]),
        "PaymentMethod": pick(["Electronic check", "Mailed check", "Credit card (automatic)"]),
        "MonthlyCharges": rng.uniform(18, 120, n).round(2),
    })
    df["TotalCharges"] = (df["MonthlyCharges"] * df["tenure"]).round(2)
    return df


def test_features_are_numeric_and_complete():
    X = features(customers())
    assert X.notna().all().all()
    assert "Contract_Month-to-month" in X.columns
    assert X["bill_vs_average"].between(0, 100).all()   # tenure 0 doesn't divide by zero


def test_new_customers_get_the_new_customer_reason():
    df = customers(200, seed=1)
    X = features(df)
    y = ((df["tenure"] < 12) & (df["Contract"] == "Month-to-month")).astype(int)
    model = make_model().fit(X, y)
    why = reasons(model, X)
    assert len(why) == len(df)
    risky = (df["tenure"] < 6).to_numpy() & (df["Contract"] == "Month-to-month").to_numpy()
    assert any("new customer" in w for w, r in zip(why, risky) if r)
    assert not any(name in w for w in why for name in NOT_A_REASON)


def test_reasons_do_not_report_inactive_one_hot_or_nonpositive_terms():
    # The negative DSL coefficient makes an absent DSL indicator contribute
    # positively to risk. It must not be described as a feature of a fiber user.
    X = pd.DataFrame({"InternetService_Fiber optic": [1.] * 30 + [0.] * 30,
                      "InternetService_DSL": [0.] * 30 + [1.] * 30})
    y = np.array([1] * 30 + [0] * 30)
    model = make_model().fit(X, y)
    why = reasons(model, X)
    assert why[0] == "fiber internet"
    assert why[-1] == "no clear positive reason"
    assert all("DSL" not in label for label in why)
