"""
Classic PD logit — UCI German Credit (id=144)
Bad = 1, Good = 0
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve

# --- Data ---
german = fetch_ucirepo(id=144)
X_raw = german.data.features.copy()
y_raw = german.data.targets.copy()

# Target: single column, map to 0/1 (UCI: 1=good, 2=bad → we want bad=1)
if isinstance(y_raw, pd.DataFrame):
    y_col = y_raw.columns[0]
    y = y_raw[y_col].astype(int)
else:
    y = y_raw.astype(int)

# If encoded as 1/2:
if set(y.unique()) == {1, 2}:
    y = (y == 2).astype(int)
elif set(y.unique()) <= {0, 1}:
    pass
else:
    y = (y == y.max()).astype(int)  # fallback: highest code = bad

# Mixed types: one-hot encode categoricals (German Credit is mixed)
X = pd.get_dummies(X_raw, drop_first=True, dtype=float)

print("Default rate (bad=1):", y.mean())
print("Features after dummies:", X.shape[1])

# --- Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train_c = sm.add_constant(X_train, has_constant="add")
X_test_c = sm.add_constant(X_test, has_constant="add")

# --- Logit (classic PD) ---
logit = sm.Logit(y_train, X_train_c)
result = logit.fit(disp=0)

print("\nLogit summary:")
print(result.summary())

print("\nAverage marginal effects (at mean):")
print(result.get_margeff(at="overall").summary())

pd_hat = result.predict(X_test_c)
y_pred = (pd_hat >= 0.5).astype(int)

print("\nTest accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, pd_hat))
print("Brier score:", brier_score_loss(y_test, pd_hat))
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))

# --- Plots ---
sns.set_theme(style="whitegrid")
fig_dir = "."  # change to "figures/" if you prefer

# 1) PD distribution by class
fig, ax = plt.subplots(figsize=(8, 4))
sns.kdeplot(pd_hat[y_test == 0], label="Good (0)", ax=ax, fill=True, alpha=0.3)
sns.kdeplot(pd_hat[y_test == 1], label="Bad (1)", ax=ax, fill=True, alpha=0.3)
ax.set_xlabel("Predicted PD")
ax.set_title("Predicted PD by outcome")
ax.legend()
fig.tight_layout()
fig.savefig(f"{fig_dir}/pd_distribution.png", dpi=150)
plt.close(fig)

# 2) Decile chart (observed default vs mean predicted PD)
df_dec = pd.DataFrame({"y": y_test.values, "pd": pd_hat.values})
df_dec["decile"] = pd.qcut(df_dec["pd"], 10, labels=False, duplicates="drop")
by_dec = df_dec.groupby("decile", observed=True).agg(
    obs_dr=("y", "mean"), mean_pd=("pd", "mean")
)
fig, ax = plt.subplots(figsize=(8, 4))
by_dec[["obs_dr", "mean_pd"]].plot(kind="bar", ax=ax)
ax.set_xlabel("Score decile (low → high PD)")
ax.set_ylabel("Rate")
ax.set_title("Default rate & mean PD by decile")
ax.legend(["Observed default rate", "Mean predicted PD"])
fig.tight_layout()
fig.savefig(f"{fig_dir}/pd_decile_chart.png", dpi=150)
plt.close(fig)

# 3) ROC
fpr, tpr, _ = roc_curve(y_test, pd_hat)
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, pd_hat):.3f}")
ax.plot([0, 1], [0, 1], "--", color="gray")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curve")
ax.legend()
fig.tight_layout()
fig.savefig(f"{fig_dir}/roc_curve.png", dpi=150)
plt.close(fig)

# 4) Calibration
prob_true, prob_pred = calibration_curve(
    y_test, pd_hat, n_bins=10, strategy="quantile"
)
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(prob_pred, prob_true, "o-", label="Model")
ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
ax.set_xlabel("Mean predicted PD")
ax.set_ylabel("Observed default rate")
ax.set_title("Calibration (test set)")
ax.legend()
fig.tight_layout()
fig.savefig(f"{fig_dir}/calibration.png", dpi=150)
plt.close(fig)

# 5) Confusion matrix heatmap
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(
    confusion_matrix(y_test, y_pred),
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Pred good", "Pred bad"],
    yticklabels=["Act good", "Act bad"],
    ax=ax,
)
ax.set_title("Confusion matrix (threshold 0.5)")
fig.tight_layout()
fig.savefig(f"{fig_dir}/confusion_matrix.png", dpi=150)
plt.close(fig)

# 6) Top coefficients (by |z|) — quick interpretability
params = result.params.drop("const", errors="ignore")
bse = result.bse.drop("const", errors="ignore")
z = params / bse
top = z.abs().sort_values(ascending=False).head(12).index
fig, ax = plt.subplots(figsize=(8, 5))
params.loc[top].sort_values().plot(kind="barh", ax=ax)
ax.set_title("Logit coefficients (top 12 by |z|)")
ax.set_xlabel("Coefficient")
fig.tight_layout()
fig.savefig(f"{fig_dir}/coefficients.png", dpi=150)
plt.close(fig)

print("\nSaved: pd_distribution.png, pd_decile_chart.png, roc_curve.png,")
print("       calibration.png, confusion_matrix.png, coefficients.png")

# Optional: export scored test sample
out = pd.DataFrame({"actual": y_test.values, "pd_hat": pd_hat.values, "pred": y_pred})
out.to_csv("german_credit_scored_test.csv", index=False)
print("Scored test rows: german_credit_scored_test.csv")