from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def save_pd_figures(result, target: pd.Series, probability: pd.Series, predicted: pd.Series, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    actual = target.to_numpy()
    score = probability.to_numpy()

    _distribution(fig_dir, actual, score)
    _deciles(fig_dir, actual, score)
    _roc(fig_dir, actual, score)
    _calibration(fig_dir, actual, score)
    _confusion(fig_dir, actual, predicted.to_numpy())
    _coefficients(fig_dir, result)


def _save(fig, fig_dir: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(fig_dir / name, dpi=150)
    plt.close(fig)


def _distribution(fig_dir: Path, actual, score) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.kdeplot(score[actual == 0], label="No default", ax=ax, fill=True, alpha=0.3)
    sns.kdeplot(score[actual == 1], label="Default", ax=ax, fill=True, alpha=0.3)
    ax.set_xlabel("Predicted PD")
    ax.set_title("Predicted PD by outcome")
    ax.legend()
    _save(fig, fig_dir, "pd_distribution.png")


def _deciles(fig_dir: Path, actual, score) -> None:
    table = pd.DataFrame({"y": actual, "pd": score})
    table["decile"] = pd.qcut(table["pd"], 10, labels=False, duplicates="drop")
    by_decile = table.groupby("decile", observed=True).agg(
        observed_default=("y", "mean"),
        mean_pd=("pd", "mean"),
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    by_decile.plot(kind="bar", ax=ax)
    ax.set_xlabel("Score decile (low PD to high PD)")
    ax.set_ylabel("Rate")
    ax.set_title("Default rate and mean PD by decile")
    ax.legend(["Observed default rate", "Mean predicted PD"])
    _save(fig, fig_dir, "pd_decile_chart.png")


def _roc(fig_dir: Path, actual, score) -> None:
    fpr, tpr, _ = roc_curve(actual, score)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(actual, score):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend()
    _save(fig, fig_dir, "roc_curve.png")


def _calibration(fig_dir: Path, actual, score) -> None:
    observed, predicted = calibration_curve(actual, score, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(predicted, observed, "o-", label="Model")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
    ax.set_xlabel("Mean predicted PD")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration (test set)")
    ax.legend()
    _save(fig, fig_dir, "calibration.png")

#confusion matrix = [[TN, FP], [FN, TP]]
#TN = True Negative, FP = False Positive, FN = False Negative, TP = True Positive
#precision = TP / (TP + FP)
#recall = TP / (TP + FN)
#f1-score = 2 * (precision * recall) / (precision + recall)
#support = number of instances in the test set
def _confusion(fig_dir: Path, actual, predicted) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        confusion_matrix(actual, predicted),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred no default", "Pred default"],
        yticklabels=["Actual no default", "Actual default"],
        ax=ax,
    )
    ax.set_title("Confusion matrix (threshold 0.5)")
    _save(fig, fig_dir, "confusion_matrix.png")

#coefficiencts = coefficients of the logit regression equation
#const = intercept
#z-stat = z-score of the coefficient
#top = top 12 coefficients by absolute value of z-score
#params = parameters of the logit regression equation
#params.loc[top] = parameters of the top 12 coefficients
#params.loc[top].sort_values() = parameters of the top 12 coefficients sorted by value
#params.loc[top].sort_values().plot(kind="barh", ax=ax) = parameters of the top 12 coefficients sorted by value plotted as a horizontal bar chart
#ax.set_title("Logit coefficients (largest |z|)") = title of the plot
#ax.set_xlabel("Coefficient") = x-axis label of the plot
def _coefficients(fig_dir: Path, result) -> None:
    params = result.params.drop("const", errors="ignore")
    z_stat = params / result.bse.drop("const", errors="ignore")
    top = z_stat.abs().sort_values(ascending=False).head(12).index
    fig, ax = plt.subplots(figsize=(8, 5))
    params.loc[top].sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Logit coefficients (largest |z|)")
    ax.set_xlabel("Coefficient")
    _save(fig, fig_dir, "coefficients.png")
