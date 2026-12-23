# Churn Call List | Customer Retention Analysis

[![Tests](https://github.com/HilSavaliya/churn-call-list/actions/workflows/tests.yml/badge.svg)](https://github.com/HilSavaliya/churn-call-list/actions/workflows/tests.yml)

> **Portfolio learning project:** developed with AI assistance. [Verified fictional customer example](#verified-example-fictional-customers) · [Reproducible CLI](#the-call-list).

**Verified experiment:** 531 known churners appeared in the 704 model-ranked calls, versus 381 from a contract-and-bill baseline, on the public IBM Telco dataset. This measures prioritization, not customers saved or revenue recovered.

A telecom company can't call every customer who might cancel. Say the team has time
for 704 calls this month, 10% of the 7,043 customers. This project simulates prioritizing those calls by predicted risk and explains the model's ranking. It does not measure the effect of making a call.

## Results

5-fold cross-validation: every customer is scored by a model that never saw them.
26.5% of customers left.

| Who gets the 704 calls | Leavers reached | Share of all leavers | Share of lost monthly revenue |
|---|---|---|---|
| Random | 204 | 10.9% | 10.9% |
| Rule: month-to-month contract, biggest bill first | 381 | 20.4% | 27.3% |
| Model: most likely to leave | **531** | **28.4%** | 31.5% |
| Model: most monthly revenue at risk (chance x bill) | 512 | 27.4% | **33.7%** |

The last two rows are a real choice, not a winner and a loser. Ranking by revenue at risk
reaches 19 fewer people but more of the money that walks out the door. Which list is right
depends on whether the company is counting customers or revenue.

## Experimental findings

- **Gradient boosting didn't beat logistic regression.** Both scored ROC AUC 0.845
  (PR AUC 0.656 vs 0.652). The project uses logistic regression because it can explain each
  customer's score, and on 7,000 rows of mostly yes/no columns there isn't much for a
  bigger model to find.
- **The plain facts tell most of the story.** 47.4% of customers in their first year left,
  against 9.5% after four years. Month-to-month contracts lost 42.7%, two-year contracts 2.8%.
  Fiber internet customers left at 41.9% vs 19.0% on DSL, and people paying by electronic check
  at 45.3% vs 15.2% on automatic card payments.
- **Don't read every weight literally.** The model gives a *higher* bill a negative weight,
  which looks wrong. It happens because total charges, monthly charges and tenure move
  together, and fiber and streaming already carry the cost. So the call list never shows
  billing columns as a reason, only things a caller can talk about.

## The call list

```bash
pip install -r requirements.txt
python -m src.evaluate                                  # downloads the data, prints the table above
python call_list.py examples/synthetic_customers.csv 4 demo_calls.csv
python -m pip install pytest                            # optional test dependency
python -m pytest                                        # includes synthetic tests
```

Each row of `calls.csv` has the customer, their chance of leaving, the monthly revenue at
risk and a short reason, for example `new customer, fiber internet`. The explanation lists only positive risk contributions from mapped features that are actually present (or meaningful tenure), so it never labels an absent category as present. If no clear positive reason is available, it says so.

## Verified example (fictional customers)

Run the same CLI with six fictional customer rows included in this repository:

```bash
python call_list.py examples/synthetic_customers.csv 4 demo_calls.csv
```

Output captured from a local run using the documented public IBM training data (scikit-learn 1.8.0):

```text
customerID  chance_of_leaving  monthly_revenue_at_risk                                     why
   DEMO-03               0.62                    63.38            new customer, fiber internet
   DEMO-01               0.64                    54.18            new customer, fiber internet
   DEMO-05               0.27                    16.90 shorter tenure, month-to-month contract
   DEMO-06               0.10                     9.31       fiber internet, paperless billing
```

The customer IDs and input attributes are synthetic. The scores are model estimates, not actual customer outcomes. Because this list is ranked by monthly revenue at risk, the highest probability does not necessarily appear first.

A separate full evaluation rerun on the 7,043-row public sample reproduced all four call-list counts in the results table (204, 381, 531, 512). Model AUCs can vary slightly by dependency version; the local rerun gave logistic regression ROC AUC 0.845 and gradient boosting 0.844.

## Limitations

- It predicts who will leave, not who a call would actually keep. Some people leave whatever
  you say. Finding out who can be persuaded needs a test where some customers get the call
  and others don't (an uplift model), and this dataset has no such test.
- One company, one snapshot, no dates. A real deployment would need time-based validation,
  monitoring and evaluation against outcomes after outreach.
- The public dataset includes demographic attributes such as gender and senior citizen status.
  The model has not been evaluated for fairness or deployment suitability. Do not use it for
  automated customer decisions without appropriate review.
- Keep actual customer exports in an ignored `private/` directory. Use the included fictional
  example for public screenshots or sharing.

Data: IBM's Telco Customer Churn sample, from
[IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) (Apache 2.0).
