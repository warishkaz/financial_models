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



#logit regression equation is $P(Y=1) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 X_1 + \beta_2 X_2 + ... + \beta_n X_n)}}$
def fit_logit(features: pd.DataFrame, target: pd.Series):
    """Maximum-likelihood logit. An intercept column is added."""
    design = sm.add_constant(features, has_constant="add")
    return sm.Logit(target, design).fit(disp=0)


def score(result, features: pd.DataFrame, target: pd.Series, threshold: float = 0.5) -> dict:
    """Predicted PD on rows that match the training design, plus the usual scores."""
    design = sm.add_constant(features, has_constant="add")
    probability = result.predict(design)
    predicted = (probability >= threshold).astype(int)

    #test accuracy score = (TP + TN) / (TP + TN + FP + FN)
    #TP = True Positive, TN = True Negative, FP = False Positive, FN = False Negative
    #ROC-AUC = Area Under the Receiver Operating Characteristic Curve
    #Brier score = 1/n * sum((y - y_hat)^2)
    #Confusion matrix = [[TN, FP], [FN, TP]]
    #Classification report = [[precision, recall, f1-score], [support]]
    #precision = TP / (TP + FP)
    #recall = TP / (TP + FN)
    #f1-score = 2 * (precision * recall) / (precision + recall)
    #support = number of instances in the test set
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
