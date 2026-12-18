#PD = probability of default. Logit is logistic regression model. Formula sheets would be available in the project.
#Run the script with the command: python practice.py german for German Credit sample
#Run the script with the command: python practice.py taiwan for Taiwan Credit sample


import sys
from pathlib import Path

import pandas as pd

from data import build_features, load_credit_cards, load_german
from model import fit_logit, score, split_sample
from plots import save_pd_figures

HERE = Path(__file__).resolve().parent

SAMPLES = {
    "german": load_german,
    "taiwan": lambda: build_features(load_credit_cards()),
}


def run(name: str) -> None:
    features, target = SAMPLES[name]()
    print(f"\n=== {name} ===")
    print(f"Rows: {len(target):,}")
    print(f"Default rate: {target.mean():.3f}")
    print(f"Features ({features.shape[1]}): {', '.join(features.columns)}")

    x_train, x_test, y_train, y_test = split_sample(features, target)
    result = fit_logit(x_train, y_train)

    print("\nLogit summary:")
    print(result.summary())
    print("\nAverage marginal effects:")
    print(result.get_margeff(at="overall").summary())

    scored = score(result, x_test, y_test)
    report_dir = HERE / "output" / name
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


def main(argv: list[str] | None = None) -> None:
    chosen = (argv if argv is not None else sys.argv[1:]) or list(SAMPLES)
    unknown = [name for name in chosen if name not in SAMPLES]
    if unknown:
        known = ", ".join(SAMPLES)
        raise SystemExit(f"Unknown sample {unknown[0]!r}. Choose from: {known}")
    for name in chosen:
        run(name)


if __name__ == "__main__":
    main()
