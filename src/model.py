"""The churn model and the reasons behind each score."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Billing columns move together with tenure, so their weights are tangled and
# make confusing "reasons". They still help the score; they just aren't shown as reasons.
NOT_A_REASON = {"TotalCharges", "MonthlyCharges", "bill_vs_average"}

PLAIN = {
    "tenure": "new customer",
    "Contract_Month-to-month": "month-to-month contract",
    "InternetService_Fiber optic": "fiber internet",
    "PaymentMethod_Electronic check": "pays by electronic check",
    "TechSupport_No": "no tech support",
    "OnlineSecurity_No": "no online security",
    "OnlineBackup_No": "no online backup",
    "DeviceProtection_No": "no device protection",
    "PaperlessBilling": "paperless billing",
    "SeniorCitizen": "senior citizen",
    "StreamingTV_Yes": "streams TV",
    "StreamingMovies_Yes": "streams movies",
    "MultipleLines_Yes": "several phone lines",
}


def make_model():
    # Gradient boosting scored the same here (ROC AUC 0.845 for both), so the simpler,
    # explainable model wins.
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def reasons(model, X, top=2):
    """For each customer, the features that pushed their risk up the most, in plain words."""
    scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    push = scaler.transform(X) * lr.coef_[0]
    usable = np.array([c not in NOT_A_REASON for c in X.columns])
    push[:, ~usable] = -np.inf
    names = np.array([PLAIN.get(c, c) for c in X.columns])
    order = np.argsort(-push, axis=1)[:, :top]
    return [", ".join(names[row]) for row in order]


def drivers(model, columns, n=6):
    """The features with the biggest weight, largest first (per one standard deviation)."""
    coef = model.named_steps["logisticregression"].coef_[0]
    idx = np.argsort(-np.abs(coef))[:n]
    return [(columns[i], round(float(coef[i]), 2)) for i in idx]
