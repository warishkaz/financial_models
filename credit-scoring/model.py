"""Train and score a probability-of-default logit."""

import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


def split_sample(features: pd.DataFrame, target: pd.Series, test_size: float = 0.2, seed: int = 42):
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=seed,
        stratify=target,
    )


def fit_logit(features: pd.DataFrame, target: pd.Series):
    """Maximum-likelihood logit. An intercept column is added."""
    design = sm.add_constant(features, has_constant="add")
    return sm.Logit(target, design).fit(disp=0)


def score(result, features: pd.DataFrame, target: pd.Series, threshold: float = 0.5) -> dict:
    """Predicted PD on rows that match the training design, plus the usual scores."""
    design = sm.add_constant(features, has_constant="add")
    probability = result.predict(design)
    predicted = (probability >= threshold).astype(int)

    print(f"\nTest accuracy at {threshold:.2f}: {accuracy_score(target, predicted):.4f}")
    print(f"ROC-AUC: {roc_auc_score(target, probability):.4f}")
    print(f"Brier score: {brier_score_loss(target, probability):.4f}")
    print("\nConfusion matrix:\n", confusion_matrix(target, predicted))
    print("\nClassification report:\n", classification_report(target, predicted, digits=3))

    return {
        "probability": probability,
        "predicted": predicted,
        "threshold": threshold,
    }
