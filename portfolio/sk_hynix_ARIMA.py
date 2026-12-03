
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import statsmodels.api as sm
import matplotlib.pyplot as plt
from arch import arch_model
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.regression.rolling import RollingOLS
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# =====================================================================
# PART 1. DATA
# =====================================================================
START = "2019-01-01"
TICKERS = {
    "000660.KS": "hynix",   # SK hynix
    "^KS11":     "kospi",   # Korean market index
    "KRW=X":     "usdkrw",  # USD/KRW exchange rate
    "^SOX":      "sox",     # Philadelphia Semiconductor Index
    "MU":        "micron",  # US memory peer
    "NVDA":      "nvda",    # HBM demand driver
}

raw = (yf.download(list(TICKERS), start=START, auto_adjust=True)["Close"]
         .rename(columns=TICKERS))
raw.index = pd.to_datetime(raw.index).tz_localize(None)

# Korean side: prices and log returns on Korean trading days
kr = raw[["hynix", "kospi", "usdkrw"]].dropna()
kr_ret = np.log(kr).diff()

# US side: last US close strictly BEFORE each Korean session
us = raw[["sox", "micron", "nvda"]].dropna().rename_axis("date").reset_index()
kr_dates = kr.index.to_frame(name="date").reset_index(drop=True)
us["date"] = us["date"].astype("datetime64[ns]")
kr_dates["date"] = kr_dates["date"].astype("datetime64[ns]")
us_asof = pd.merge_asof(kr_dates, us, on="date",
                        allow_exact_matches=False).set_index("date")
us_ret = np.log(us_asof).diff()

# Combined dataset for the explanatory regression (same-day KOSPI and USD/KRW)
df = pd.concat([kr_ret, us_ret], axis=1).dropna()
df["kospi_up"] = df["kospi"].clip(lower=0)   # asymmetric beta terms
df["kospi_dn"] = df["kospi"].clip(upper=0)

print(f"Sample: {df.index[0].date()} to {df.index[-1].date()}, {len(df)} observations\n")

# 2. Regression (explanatory)

# 2.1 Collinearity check
reg_cols = ["kospi", "sox", "micron", "nvda", "usdkrw"]
Xv = sm.add_constant(df[reg_cols])
vif = pd.Series([variance_inflation_factor(Xv.values, i) for i in range(1, Xv.shape[1])],
                index=reg_cols)
print("VIF:\n", vif.round(2), "\n")

# 2.2 Specifications: in-sample vs out-of-sample
reg_specs = {
    "A: KOSPI only":          ["kospi"],
    "B: original":            ["kospi", "sox", "micron", "usdkrw"],
    "C: NVDA instead of SOX": ["kospi", "micron", "nvda", "usdkrw"],
    "D: C + asymmetric beta": ["kospi_up", "kospi_dn", "micron", "nvda", "usdkrw"],
}
split_reg = int(len(df) * 0.8)
train, test = df.iloc[:split_reg], df.iloc[split_reg:]

reg_rows = []
for name, c in reg_specs.items():
    m = sm.OLS(train["hynix"], sm.add_constant(train[c])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 5})
    pred = m.predict(sm.add_constant(test[c], has_constant="add"))
    sse = ((test["hynix"] - pred) ** 2).sum()
    sst = ((test["hynix"] - train["hynix"].mean()) ** 2).sum()
    reg_rows.append({"model": name, "adj_R2_train": m.rsquared_adj,
                     "AIC_train": m.aic, "OOS_R2": 1 - sse / sst})
print(pd.DataFrame(reg_rows).set_index("model").round(4), "\n")

# 2.3 Final regression on all data + diagnostics
best_cols = reg_specs["D: C + asymmetric beta"]
final = sm.OLS(df["hynix"], sm.add_constant(df[best_cols])).fit(
    cov_type="HAC", cov_kwds={"maxlags": 5})
print(final.summary())
print("Breusch-Pagan p:", het_breuschpagan(final.resid, sm.add_constant(df[best_cols]))[1])
print("ARCH test p:    ", het_arch(final.resid)[1], "\n")

# 2.4 Rolling beta (250 trading days)
roll = RollingOLS(df["hynix"], sm.add_constant(df[["kospi"]]), window=250).fit()
fig, ax = plt.subplots(figsize=(9, 4))
roll.params["kospi"].plot(ax=ax)
ax.axhline(1, color="grey", ls="--")
ax.set_title("Rolling 250-day beta of SK hynix to KOSPI")
plt.tight_layout()
plt.savefig(FIG / "rolling_beta.png", dpi=150)
plt.show()

# 3. Times Series (forecasting: only information known BEFORE the Korean open)
X_all = pd.concat(
    [us_ret[["micron", "nvda"]],
     kr_ret[["kospi", "usdkrw"]].shift(1).add_suffix("_l1")],
    axis=1,
)
data = pd.concat([df["hynix"], X_all], axis=1).dropna()
y, X = data["hynix"], data.drop(columns="hynix")
split = int(len(y) * 0.8)                      # 80% train / 20% test, in time order


def oos_r2(pred):
    yt = y.iloc[split:].values
    return 1 - ((yt - pred) ** 2).sum() / ((yt - y.iloc[:split].mean()) ** 2).sum()


# 3.1 Stationarity
def stationarity(s, name):
    adf_p = adfuller(s.dropna(), autolag="AIC")[1]                 # H0: unit root
    kpss_p = kpss(s.dropna(), regression="c", nlags="auto")[1]     # H0: stationary
    print(f"{name:12s} ADF p = {adf_p:.4f} | KPSS p = {kpss_p:.4f}")


stationarity(np.log(kr["hynix"]), "log price")
stationarity(y, "log return")

# 3.2 ACF / PACF of returns and squared returns
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
plot_acf(y, lags=30, ax=ax[0, 0], title="ACF: returns")
plot_pacf(y, lags=30, ax=ax[0, 1], title="PACF: returns")
plot_acf(y ** 2, lags=30, ax=ax[1, 0], title="ACF: squared returns")
plot_pacf(y ** 2, lags=30, ax=ax[1, 1], title="PACF: squared returns")
plt.tight_layout()
plt.savefig(FIG / "acf_pacf.png", dpi=150)
plt.show()

# 3.3 ARMA order selection (train only)
grid_rows = []
for p in range(4):
    for q in range(4):
        m = ARIMA(y.iloc[:split], order=(p, 0, q)).fit()
        grid_rows.append((p, q, m.aic, m.bic))
grid = pd.DataFrame(grid_rows, columns=["p", "q", "AIC", "BIC"]).sort_values("BIC")
print("\n", grid.head(), "\n")
p, q = int(grid.iloc[0]["p"]), int(grid.iloc[0]["q"])

# 3.4 ARMA vs ARIMAX: one-step-ahead out-of-sample
arma = ARIMA(y.iloc[:split], order=(p, 0, q)).fit()
pred_arma = (arma.apply(y).get_prediction(start=split, dynamic=False)
                          .predicted_mean.values)       # fixed params, filtered through test

arimax = ARIMA(y.iloc[:split], exog=X.iloc[:split], order=(p, 0, q)).fit()
pred_arimax = (arimax.apply(y, exog=X).get_prediction(start=split, dynamic=False)
                                      .predicted_mean.values)
print(arimax.summary().tables[1])

hit = np.mean(np.sign(pred_arimax) == np.sign(y.iloc[split:].values))
print(f"\nOOS R2  ARMA({p},{q}): {oos_r2(pred_arma):.4f}")
print(f"OOS R2  ARIMAX      : {oos_r2(pred_arimax):.4f}")
print(f"ARIMAX directional hit rate: {hit:.3f}")
print("\nLjung-Box on ARIMAX residuals:\n", acorr_ljungbox(arimax.resid, lags=[10, 20]))

# 3.5 GARCH family: volatility
r = 100 * y                                      # arch works better with returns in %
split_date = r.index[split]
r2 = r ** 2
ewma = r2.ewm(alpha=0.06).mean().shift(1)        # RiskMetrics benchmark (lambda = 0.94)


def qlike(s2, idx):                              # lower is better
    return np.mean(np.log(s2.loc[idx]) + r2.loc[idx] / s2.loc[idx])


garch_specs = {
    "GARCH(1,1)-N": dict(o=0, dist="normal"),
    "GARCH(1,1)-t": dict(o=0, dist="t"),
    "GJR-GARCH-t":  dict(o=1, dist="t"),
}
garch_rows, fits = [], {}
for name, kw in garch_specs.items():
    am = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, **kw)
    res = am.fit(last_obs=split_date, disp="off")            # parameters from train only
    fc = res.forecast(start=split_date, horizon=1, reindex=False)
    s2 = fc.variance["h.1"].shift(1)                         # forecast made at t-1 for day t
    idx = s2.dropna().index.intersection(r2.index[split:])
    garch_rows.append({"model": name, "AIC_train": res.aic, "BIC_train": res.bic,
                       "QLIKE_oos": qlike(s2, idx)})
    fits[name] = res
garch_rows.append({"model": "EWMA (0.94)", "AIC_train": np.nan, "BIC_train": np.nan,
                   "QLIKE_oos": qlike(ewma, idx)})
print("\n", pd.DataFrame(garch_rows).set_index("model").round(4))

best_garch = fits["GJR-GARCH-t"]
print(best_garch.summary())
sq = acorr_ljungbox(best_garch.std_resid.dropna() ** 2, lags=[10, 20])
print("Ljung-Box on squared standardized residuals:\n", sq)

# 3.6 Conditional volatility plot (annualized)
vol = best_garch.conditional_volatility * np.sqrt(252)
fig, ax = plt.subplots(figsize=(10, 4))
vol.plot(ax=ax)
ax.axvline(split_date, color="grey", ls="--")
ax.set_ylabel("Annualized volatility, %")
ax.set_title("SK hynix conditional volatility (GJR-GARCH-t); dashed = train/test split")
plt.tight_layout()
plt.savefig(FIG / "hynix_garch_vol.png", dpi=150)
plt.show()