"""Who should get a retention call? Compare ways of choosing the call list.

Run:  python -m src.evaluate [--budget 0.10]
"""
import argparse
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data import features, load, target
from src.model import drivers, make_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=0.10, help="share of customers you can call")
    args = ap.parse_args()
    if not 0 < args.budget <= 1:
        ap.error("--budget must be greater than 0 and at most 1.")

    df = load()
    X, y = features(df), target(df)
    bill = df["MonthlyCharges"].to_numpy()

    # Every customer gets a score from a model that never saw them (5-fold cross-validation).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    p_lr = cross_val_predict(make_model(), X, y, cv=cv, method="predict_proba")[:, 1]
    gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_leaf_nodes=15,
                                         min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    p_gb = cross_val_predict(gbm, X, y, cv=cv, method="predict_proba")[:, 1]

    k = int(args.budget * len(y))
    lists = {
        "random": np.random.default_rng(0).permutation(len(y)),
        "rule: month-to-month, biggest bill": np.argsort(-np.where(df["Contract"] == "Month-to-month", bill, -1)),
        "model: most likely to leave": np.argsort(-p_lr),
        "model: most monthly revenue at risk": np.argsort(-(p_lr * bill)),
    }
    lost = y * bill
    report = {
        "customers": int(len(y)),
        "churn_rate_pct": round(float(y.mean() * 100), 1),
        "calls": k,
        "models": {
            name: {"roc_auc": round(roc_auc_score(y, p), 3), "pr_auc": round(average_precision_score(y, p), 3),
                   "brier": round(brier_score_loss(y, p), 4)}
            for name, p in (("logistic_regression", p_lr), ("gradient_boosting", p_gb))
        },
        "call_lists": {
            name: {"churners_reached": int(y[order[:k]].sum()),
                   "pct_of_all_churners": round(float(y[order[:k]].sum() / y.sum() * 100), 1),
                   "pct_of_lost_monthly_revenue": round(float(lost[order[:k]].sum() / lost.sum() * 100), 1)}
            for name, order in lists.items()
        },
        "top_drivers": drivers(make_model().fit(X, y), list(X.columns)),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
