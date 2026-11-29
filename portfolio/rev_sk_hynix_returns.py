import numpy as np
import pandas as pd
import yfinance as yf
import statsmodels.api as sm
import matplotlib.pyplot as plt
from statsmodels.regression.rolling import RollingOLS
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_arch, het_breuschpagan

# data
tickers = {"000660.KS": "hynix", "^KS11": "kospi", "KRW=X": "usdkrw",
           "^SOX": "sox", "MU": "micron", "NVDA": "nvda"}
raw = (yf.download(list(tickers), start="2019-01-01", auto_adjust=True)["Close"]
         .rename(columns=tickers))

# korean-side returns on korean trading days
kr = raw[["hynix", "kospi", "usdkrw"]].dropna()
kr_ret = np.log(kr).diff()

# US side: last US close strictly BEFORE each korean session
us = raw[["sox", "micron", "nvda"]].dropna().rename_axis("date").reset_index()
kr_dates = kr.index.to_frame(name="date").reset_index(drop=True)
us_asof = pd.merge_asof(kr_dates, us, on="date",
                        allow_exact_matches=False).set_index("date")
us_ret = np.log(us_asof).diff()

df = pd.concat([kr_ret, us_ret], axis=1).dropna()

# asymmetric KOSPI 
df["kospi_up"] = df["kospi"].clip(lower=0)
df["kospi_dn"] = df["kospi"].clip(upper=0)

# collinearity check
cols = ["kospi", "sox", "micron", "nvda", "usdkrw"]
Xv = sm.add_constant(df[cols])
vif = pd.Series([variance_inflation_factor(Xv.values, i) for i in range(1, Xv.shape[1])],
                index=cols)
print("VIF:\n", vif.round(2), "\n")

# comparison: in-sample vs out-of-sample

specs = {
    "A: KOSPI only":          ["kospi"],
    "B: original":            ["kospi", "sox", "micron", "usdkrw"],
    "C: NVDA instead of SOX": ["kospi", "micron", "nvda", "usdkrw"],
    "D: C + asymmetric beta": ["kospi_up", "kospi_dn", "micron", "nvda", "usdkrw"],
}
split = int(len(df) * 0.8)
train, test = df.iloc[:split], df.iloc[split:]

rows = []
for name, c in specs.items():
    m = sm.OLS(train["hynix"], sm.add_constant(train[c])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 5})
    pred = m.predict(sm.add_constant(test[c], has_constant="add"))
    sse = ((test["hynix"] - pred) ** 2).sum()
    sst = ((test["hynix"] - train["hynix"].mean()) ** 2).sum()
    rows.append({"model": name, "adj_R2_train": m.rsquared_adj,
                 "AIC_train": m.aic, "OOS_R2": 1 - sse / sst})
print(pd.DataFrame(rows).set_index("model").round(4), "\n")

# fit the chosen model on all data and run diagnostics
best = specs["D: C + asymmetric beta"]
final = sm.OLS(df["hynix"], sm.add_constant(df[best])).fit(
    cov_type="HAC", cov_kwds={"maxlags": 5})
print(final.summary())

print("Breusch-Pagan p:", het_breuschpagan(final.resid, sm.add_constant(df[best]))[1])
print("ARCH test p:    ", het_arch(final.resid)[1])

# rolling beta (250 trading days)
roll = RollingOLS(df["hynix"], sm.add_constant(df[["kospi"]]), window=250).fit()
fig, ax = plt.subplots(figsize=(9, 4))
roll.params["kospi"].plot(ax=ax)
ax.axhline(1, color="grey", ls="--")
ax.set_title("Rolling 250-day beta of SK hynix to KOSPI")
plt.tight_layout()
plt.savefig("rolling_beta.png", dpi=150)
plt.show()