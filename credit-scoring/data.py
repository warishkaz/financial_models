"""Load the UCI Default of Credit Card Clients dataset and a short feature set.

UCI id 350. The repository labels the columns X1..X23 and Y. The names below
are the ones in the original documentation:

    X1  limit balance (NT dollar)
    X2  sex (1 male, 2 female)
    X3  education (1 graduate, 2 university, 3 high school, 4 other)
    X4  marriage (1 married, 2 single, 3 other)
    X5  age
    X6-X11  repayment status, most recent month first
    X12-X17 bill statement amount, most recent month first
    X18-X23 previous payment amount, most recent month first
    Y   default payment next month (1 yes, 0 no)

Undocumented education codes (0, 5, 6) and marriage code 0 are folded into "other".
"""

import pandas as pd
from ucimlrepo import fetch_ucirepo

UCI_ID = 350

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


def load_credit_cards() -> pd.DataFrame:
    """Return one row per client, with readable column names and a default flag."""
    dataset = fetch_ucirepo(id=UCI_ID)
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
