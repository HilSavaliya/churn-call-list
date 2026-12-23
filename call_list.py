"""Rank customers for retention calls and explain each pick.

Run:  python call_list.py customers.csv 100 calls.csv
(customers.csv has the same columns as the IBM Telco file; Churn may be missing)
"""
import sys

import pandas as pd

from src.csv_safety import safe_csv_text
from src.data import features, load, target
from src.model import make_model, reasons


def main(customers_csv: str, n: int, out_csv: str):
    if n < 1:
        raise ValueError("Number of calls must be a positive integer.")
    train = load()
    model = make_model().fit(features(train), target(train))

    customers = pd.read_csv(customers_csv, dtype={"customerID": "string"})
    if "customerID" not in customers or customers["customerID"].isna().any() or customers["customerID"].str.strip().eq("").any():
        raise ValueError("Input requires a nonempty customerID for every row.")
    customers["TotalCharges"] = pd.to_numeric(customers["TotalCharges"], errors="coerce").fillna(0.0)
    X = features(customers).reindex(columns=features(train).columns, fill_value=0.0)

    risk = model.predict_proba(X)[:, 1]
    calls = pd.DataFrame({
        "customerID": customers["customerID"].map(safe_csv_text),
        "chance_of_leaving": risk.round(2),
        "monthly_revenue_at_risk": (risk * customers["MonthlyCharges"]).round(2),
        "why": reasons(model, X),
    }).sort_values("monthly_revenue_at_risk", ascending=False).head(n)
    calls.to_csv(out_csv, index=False)
    print(calls.head(10).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python call_list.py <customers.csv> <how many calls> <output.csv>")
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
