"""Taiwan credit-card PD practice.

Run from this directory:

    python practice.py
"""

from pathlib import Path

import pandas as pd

from data import build_features, load_credit_cards
from model import fit_logit, score, split_sample
from plots import save_pd_figures

HERE = Path(__file__).resolve().parent


def main() -> None:
    frame = load_credit_cards()
    features, target = build_features(frame)

    print(f"Clients: {len(frame):,}")
    print(f"Default rate: {target.mean():.3f}")
    print(f"Features ({features.shape[1]}): {', '.join(features.columns)}")

    x_train, x_test, y_train, y_test = split_sample(features, target)
    result = fit_logit(x_train, y_train)

    print("\nLogit summary:")
    print(result.summary())
    print("\nAverage marginal effects:")
    print(result.get_margeff(at="overall").summary())

    scored = score(result, x_test, y_test)
    report_dir = HERE / "output" / "taiwan"
    save_pd_figures(
        result,
        y_test,
        scored["probability"],
        scored["predicted"],
        report_dir / "figures",
    )

    output = pd.DataFrame(
        {
            "actual": y_test.to_numpy(),
            "pd_hat": scored["probability"].to_numpy(),
            "pred": scored["predicted"].to_numpy(),
        }
    )
    output_path = report_dir / "scored_test.csv"
    output.to_csv(output_path, index=False)
    print(f"\nFigures: {report_dir / 'figures'}")
    print(f"Scored test rows: {output_path}")


if __name__ == "__main__":
    main()
