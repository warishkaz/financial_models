# Credit scoring

One probability-of-default logit. The question is: given what we know about an account today, what is the chance it misses a payment next month?

The current practice uses the UCI Taiwan credit-card file (30,000 accounts, about 22% default). An earlier German Credit run is kept only as saved output.

## The idea

Three steps, and nothing else:

1. **Data.** Turn the raw file into a target `default` and a short table of predictors.
2. **Model.** Fit a logit on a training slice. The fitted number is a probability of default.
3. **Plots.** Check that those probabilities rank the risky accounts and sit near the rates that actually happened.

`practice.py` only calls those three steps in that order. Run it from this directory:

```bash
python practice.py
```

## Files

```
credit-scoring/
├── data.py          # step 1: load UCI id 350, build the feature table
├── model.py         # step 2: split, fit the logit, score the test rows
├── plots.py         # step 3: the six report charts
├── practice.py      # runs 1 → 2 → 3
└── output/
    ├── taiwan/      # written by practice.py
    │   ├── figures/
    │   └── scored_test.csv
    └── german/      # earlier practice; no script here produces it anymore
        ├── figures/
        └── scored_test.csv
```

`output/` is the result of a run. The four Python files are the method. Charts and scored rows do not sit next to the code, so a new run cannot be confused with the source.

## What the logit is allowed to see

Six months of bills and payments move together, so they are not all entered as separate columns.

- credit limit, in units of 10,000 NT dollars
- age
- most recent repayment status, and the average of the five older statuses
- latest bill divided by the limit
- latest payment divided by the limit
- sex, education, and marriage, with rare codes grouped as "other"

## How to read a run

The useful checks are the ROC curve and the decile chart: do higher predicted probabilities come with higher observed default rates? Accuracy at a 0.5 cutoff looks strong because most accounts do not default, and it misses most of the ones that do. The printed marginal effects are percentage-point changes in default probability. The coefficients in the summary are log-odds.

## Limitations

The split is a random cut of one sample, not a later vintage. Repayment status is already a delinquency measure, so this is a behavioral score rather than an application score.
