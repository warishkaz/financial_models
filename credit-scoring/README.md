# Credit scoring

Probability of default on the UCI Default of Credit Card Clients dataset
(Taiwan, 30,000 revolving accounts). Default means a missed payment next month.
The sample default rate is about 22%.

## Layout

| File | Role |
| --- | --- |
| `data.py` | Download UCI id 350 and build the short feature set |
| `model.py` | Stratified split, logit, accuracy, AUC, Brier, confusion matrix |
| `plots.py` | PD distribution, deciles, ROC, calibration, errors, coefficients |
| `practice.py` | Run the report |
| `credit_risk_management.py` | Same run, under the original filename |

## Feature set

The raw file has six months of bills and payments. Those columns move together,
so the logit uses:

- credit limit, in units of 10,000 NT dollars
- age
- most recent repayment status, and the average of the five older statuses
- latest bill divided by the limit (utilization)
- latest payment divided by the limit
- sex, education, and marriage, with rare codes grouped as "other"

## Run

```bash
cd credit-scoring
python practice.py
```

Charts are written to `figures/`. Scored test rows go to `taiwan_credit_scored_test.csv`.

A 0.5 classification cutoff is a poor operating point when only 22% of accounts
default. Rank quality is the ROC-AUC and the decile chart. The cutoff chart is
there so the error counts are visible.

## Limitations

This is an in-time random split, not a later vintage. Repayment status is the
dominant signal and is already a delinquency measure, so the model is closer to
a behavioral score than to an application score. Coefficients are log-odds, not
percentage-point effects; those are the marginal effects printed after the summary.
