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
    """Show up to `top` positive, present, human-readable reasons for each risk score.

    A zero one-hot feature can have a positive standardized contribution if its
    coefficient is negative. Naming it as though present is misleading (e.g.
    reporting DSL for a fiber customer), so inactive flags are not displayed.
    """
    scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    push = scaler.transform(X) * lr.coef_[0]
    # Tenure is a continuous feature; zero tenure is meaningful. All other
    # mapped reason features represent conditions that must actually be present.
    columns = np.asarray(X.columns)
    usable = np.array([c in PLAIN and c not in NOT_A_REASON for c in columns])
    active = (X.to_numpy() > 0) | (columns == "tenure")
    push[~(usable & active & (push > 0))] = -np.inf
    order = np.argsort(-push, axis=1)[:, :top]
    output = []
    for i, row in enumerate(order):
        labels = []
        for j in row:
            if not np.isfinite(push[i, j]):
                continue
            name = columns[j]
            if name == "tenure":
                # Describe the contribution relative to the training mean,
                # not every customer with a low standardized tenure as "new".
                if X.iloc[i, j] < scaler.mean_[j]:
                    name_label = "new customer" if X.iloc[i, j] < 12 else "shorter tenure"
                else:
                    name_label = "longer tenure"
            else:
                name_label = PLAIN[name]
            labels.append(name_label)
        output.append(", ".join(labels) or "no clear positive reason")
    return output


def drivers(model, columns, n=6):
    """The features with the biggest weight, largest first (per one standard deviation)."""
    coef = model.named_steps["logisticregression"].coef_[0]
    idx = np.argsort(-np.abs(coef))[:n]
    return [(columns[i], round(float(coef[i]), 2)) for i in idx]
