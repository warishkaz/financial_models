#UCI = University of California, Irvine
#fetch_ucirepo = function to fetch the dataset from UCI
#Load a credit sample and turn it into a default flag plus predictors.
#Two UCI files share the same logit:
#- German Credit (id 144): 1,000 loan applicants. Bad credit is the default.
#- Taiwan credit cards (id 350): 30,000 revolving accounts. A missed payment next month is the default.


import pandas as pd
from ucimlrepo import fetch_ucirepo

GERMAN_UCI_ID = 144
TAIWAN_UCI_ID = 350

FEATURE_NAMES = [
    "limit_bal",
    "sex",
    "education",
    "marriage",
    "age",
    "pay_0",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
    "bill_amt1",
    "bill_amt2",
    "bill_amt3",
    "bill_amt4",
    "bill_amt5",
    "bill_amt6",
    "pay_amt1",
    "pay_amt2",
    "pay_amt3",
    "pay_amt4",
    "pay_amt5",
    "pay_amt6",
]


def load_german() -> tuple[pd.DataFrame, pd.Series]:
    """German Credit design matrix. Categorical fields become dummies.

    UCI codes a good loan as 1 and a bad loan as 2. The target here is 1 for bad.
    """
    dataset = fetch_ucirepo(id=GERMAN_UCI_ID)
    features = pd.get_dummies(dataset.data.features.copy(), drop_first=True, dtype=float)
    raw = dataset.data.targets.iloc[:, 0]
    numeric = pd.to_numeric(raw, errors="coerce")
    codes = set(numeric.dropna().unique())
    if codes == {1, 2}:
        target = (numeric == 2).astype(int)
    elif codes <= {0, 1}:
        target = numeric.astype(int)
    else:
        target = raw.astype(str).str.lower().isin({"bad", "2"}).astype(int)
    target.name = "default"
    return features, target


def load_credit_cards() -> pd.DataFrame:
    """Return one Taiwan card account per row, with readable names and a default flag.

    UCI stores the columns as X1..X23. They are, in order: limit balance,
    sex (1 male, 2 female), education (1 graduate, 2 university, 3 high school,
    4 other), marriage (1 married, 2 single, 3 other), age, six repayment
    statuses (most recent first), six bill amounts, six payment amounts.
    The target Y is 1 when the account misses a payment next month.
    Education codes 0, 5, and 6, and marriage code 0, are undocumented and
    later grouped as "other".
    """
    dataset = fetch_ucirepo(id=TAIWAN_UCI_ID)
    frame = dataset.data.features.copy()
    frame.columns = FEATURE_NAMES
    frame["default"] = dataset.data.targets.iloc[:, 0].astype(int).to_numpy()
    return frame


def build_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Design matrix for a short PD logit.

    Six months of bills and payments move together, so the regression keeps
    the latest repayment status, the average of the older statuses, credit
    limit, one utilization ratio, and one payment ratio. Sex, education, and
    marriage enter as dummies.
    """
    data = frame.copy()
    data["education"] = (
        data["education"]
        .map({1: "graduate", 2: "university", 3: "high_school"})
        .fillna("other")
    )
    data["marriage"] = data["marriage"].map({1: "married", 2: "single"}).fillna("other")
    data["sex"] = data["sex"].map({1: "male", 2: "female"})

    data["limit_10k"] = data["limit_bal"] / 10_000
    data["utilization"] = data["bill_amt1"] / data["limit_bal"]
    data["pay_ratio"] = data["pay_amt1"] / data["limit_bal"]
    older_status = ["pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]
    data["pay_status_recent"] = data["pay_0"]
    data["pay_status_older"] = data[older_status].mean(axis=1)

    numeric = data[
        [
            "limit_10k",
            "age",
            "pay_status_recent",
            "pay_status_older",
            "utilization",
            "pay_ratio",
        ]
    ]
    dummies = pd.get_dummies(
        data[["sex", "education", "marriage"]],
        drop_first=True,
        dtype=float,
    )
    features = pd.concat([numeric, dummies], axis=1)
    target = data["default"].astype(int)
    target.name = "default"
    return features, target
