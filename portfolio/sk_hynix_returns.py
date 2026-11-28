#important libs
import numpy as np
import pandas as pd
import yfinance as yf
import statsmodels.api as sm
import matplotlib.pyplot as plt

#download data

tickers = {
    "000660.KS": "hynix",   # SK hynix
    "^KS11":     "kospi",   # Korean market index
    "^SOX":      "sox",     # Philadelphia Semiconductor Index
    "MU":        "micron",  # closest US memory peer
    "KRW=X":     "usdkrw",  # USD/KRW exchange rate
}

raw = yf.download(list(tickers), start = "2019-01-01", auto_adjust = True)["Close"]
raw = raw.rename(columns = tickers)

#calendars: keep trade days, drop foreign holidays

hynix_days = raw["hynix"].dropna().index
prices = raw.rename(columns = tickers)

#log returns

returns = np.log(prices).diff().dropna()

#lag US variables by one day

returns[["sox","micron"]] = returns[["sox","micron"]].shift(1)
returns = returns.dropna()

#simple regression: hynix vs kospi (market beta)

X1 = sm.add_constant(returns["kospi"])
simple = sm.OLS(returns["hynix"], X1).fit(cov_type = "HAC", cov_kwds = {"maxlags": 5})
print(simple.summary())

#multiple regression

X = sm.add_constant(returns[["kospi", "sox", "micron", "usdkrw"]])
model = sm.OLS(returns["hynix"], X).fit(cov_type = "HAC", cov_kwds = {"maxlags": 5})
print(model.summary())

#plot: scatter with fitted lines for the simple model
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(returns["kospi"], returns["hynix"], s=8, alpha=0.4)
x_line = np.linspace(returns["kospi"].min(), returns["kospi"].max(), 100)
ax.plot(x_line, simple.params["const"] + simple.params["kospi"] * x_line, color="red")
ax.set_xlabel("KOSPI daily log return")
ax.set_ylabel("SK hynix daily log return")
ax.set_title(f"SK hynix vs KOSPI (beta = {simple.params['kospi']:.2f})")
plt.tight_layout()
plt.savefig("hynix_vs_kospi.png", dpi=150)
plt.show()
