# Option pricing practice

Educational prices for one equity option, using the methods listed under
Financial Instruments & Pricing in `awesome-quant` and named in the repo readme.

## Contract

| Input | Value |
| --- | --- |
| Spot | 100 |
| Strike | 100 |
| Maturity | 1 year |
| Rate | 5% continuous |
| Dividend yield | 0 |
| Volatility | 20% |

Black-Scholes call on this contract is about 10.4506.

## Methods

- **Black-Scholes-Merton** closed form, Greeks, and implied volatility. Same objects as `vollib`, `py_vollib`, and `vanilla-option-pricers`.
- **Bachelier** normal model, the second closed form in `vanilla-option-pricers`. Normal volatility is set to `sigma * S` so the local move matches the lognormal contract. The price is not equal to Black-Scholes.
- **Cox-Ross-Rubinstein binomial tree** for European and American exercise, the lattice method behind `fOptions` and `FinancePy`.
- **Monte Carlo** under geometric Brownian motion for a European call, the simulation style of `financial-engineering`. `monte_carlo(..., asian=True)` prices an arithmetic Asian on the same paths (`fAsianOptions`).

## Assumptions

- The spot follows geometric Brownian motion with constant volatility, rate, and dividend yield.
- Exercise styles are European, except the American put, which can be exercised at each tree node.
- Monte Carlo uses independent normal shocks and reports a standard error. It does not use variance reduction.
- No market data. The contract is synthetic.

## Run

```bash
cd option-pricing
python practice.py
```

Figures land in `option-pricing/figures/`.

## Limitations

These are textbook prices, not a trading system. They omit the volatility smile, stochastic rates, early-exercise on calls with dividends beyond the tree, and transaction costs.
