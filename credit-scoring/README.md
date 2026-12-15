# Credit scoring

One probability-of-default logit, practiced on two UCI credit files. The question is the same in both: given what we know about the borrower today, what is the chance the loan goes bad?

| Sample | File | What "default" means | Rows |
| --- | --- | --- | --- |
| `german` | UCI German Credit, id 144 | The loan is coded bad | 1,000 |
| `taiwan` | UCI Default of Credit Card Clients, id 350 | A missed payment next month | 30,000 |

German Credit is the small classic table: mixed attributes, turned into dummies. Taiwan is the larger card book. Its six months of bills move together, so the logit sees a short summary (limit, age, repayment status, utilization, payment relative to the limit, and a few demographic dummies) instead of every bill column.

## The idea

The dataset changes. The method does not.

1. **Data.** `data.py` turns a raw file into a target `default` and a table of predictors.
2. **Model.** `model.py` fits a logit on a training slice. The fitted number is a probability of default.
3. **Plots.** `plots.py` checks that those probabilities rank the risky accounts and sit near the rates that actually happened.

`practice.py` calls those three steps once per sample.

```bash
cd credit-scoring
python practice.py            # german, then taiwan
python practice.py german
python practice.py taiwan
```

## Files

```
credit-scoring/
├── data.py          # step 1 for both samples
├── model.py         # step 2, shared
├── plots.py         # step 3, shared
├── practice.py      # runs 1 → 2 → 3 for the sample you name
└── output/
    ├── german/
    │   ├── figures/
    │   └── scored_test.csv
    └── taiwan/
        ├── figures/
        └── scored_test.csv
```

`output/` is the result of a run. The four Python files are the method.

## How to read a run

The useful checks are the ROC curve and the decile chart: do higher predicted probabilities come with higher observed default rates? Accuracy at a 0.5 cutoff is a weak summary when defaults are the minority. The printed marginal effects are percentage-point changes in default probability. The coefficients in the summary are log-odds.

## Limitations

Each split is a random cut of one sample, not a later vintage. On the Taiwan file, repayment status is already a delinquency measure, so that fit is a behavioral score. German Credit is an application-style table, and 1,000 rows make the coefficients noisier.
