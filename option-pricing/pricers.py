"""Vanilla option pricers used in the awesome-quant pricing stack.

Implements the three methods named in this repo's readme and in
awesome-quant's Financial Instruments & Pricing list:

- Black-Scholes-Merton closed form, Greeks, and implied volatility
  (vollib / py_vollib / vanilla-option-pricers)
- Cox-Ross-Rubinstein binomial tree for European and American exercise
  (fOptions / FinancePy style)
- Monte Carlo under geometric Brownian motion for European and arithmetic
  Asian calls (financial-engineering / fAsianOptions)
- Bachelier normal model, the second closed form in vanilla-option-pricers
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _as_float(x: float) -> float:
    return float(x)


def black_scholes(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    option: str = "call",
) -> float:
    """Black-Scholes-Merton price of a European call or put.

    d1 = [ln(S/K) + (r - q + sigma^2 / 2) T] / (sigma sqrt(T))
    call = S e^{-qT} N(d1) - K e^{-rT} N(d2)
    put  = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)
    """
    option = option.lower()
    if option not in {"call", "put"}:
        raise ValueError("option must be 'call' or 'put'")
    if maturity < 0 or vol < 0 or spot < 0 or strike < 0:
        raise ValueError("spot, strike, maturity, and vol must be non-negative")

    if maturity == 0 or vol == 0:
        forward_intrinsic = _discounted_intrinsic(spot, strike, maturity, rate, dividend, option)
        return forward_intrinsic

    sqrt_t = np.sqrt(maturity)
    d1 = (np.log(spot / strike) + (rate - dividend + 0.5 * vol**2) * maturity) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    df_spot = np.exp(-dividend * maturity)
    df_strike = np.exp(-rate * maturity)

    if option == "call":
        return _as_float(df_spot * spot * norm.cdf(d1) - df_strike * strike * norm.cdf(d2))
    return _as_float(df_strike * strike * norm.cdf(-d2) - df_spot * spot * norm.cdf(-d1))


def _discounted_intrinsic(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    option: str,
) -> float:
    grown = spot * np.exp((rate - dividend) * maturity)
    if option == "call":
        payoff = max(grown - strike, 0.0)
    else:
        payoff = max(strike - grown, 0.0)
    return _as_float(np.exp(-rate * maturity) * payoff)


def greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    option: str = "call",
) -> dict[str, float]:
    """Delta, gamma, vega (per 1.00 vol), theta (per year), and rho (per 1.00 rate)."""
    option = option.lower()
    if maturity <= 0 or vol <= 0:
        price = black_scholes(spot, strike, max(maturity, 0.0), rate, max(vol, 0.0), dividend, option)
        return {"price": price, "delta": np.nan, "gamma": np.nan, "vega": np.nan, "theta": np.nan, "rho": np.nan}

    sqrt_t = np.sqrt(maturity)
    d1 = (np.log(spot / strike) + (rate - dividend + 0.5 * vol**2) * maturity) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    df_spot = np.exp(-dividend * maturity)
    df_strike = np.exp(-rate * maturity)
    pdf = norm.pdf(d1)

    gamma = df_spot * pdf / (spot * vol * sqrt_t)
    vega = spot * df_spot * pdf * sqrt_t

    if option == "call":
        delta = df_spot * norm.cdf(d1)
        theta = (
            -spot * df_spot * pdf * vol / (2 * sqrt_t)
            - rate * strike * df_strike * norm.cdf(d2)
            + dividend * spot * df_spot * norm.cdf(d1)
        )
        rho = strike * maturity * df_strike * norm.cdf(d2)
    else:
        delta = df_spot * (norm.cdf(d1) - 1.0)
        theta = (
            -spot * df_spot * pdf * vol / (2 * sqrt_t)
            + rate * strike * df_strike * norm.cdf(-d2)
            - dividend * spot * df_spot * norm.cdf(-d1)
        )
        rho = -strike * maturity * df_strike * norm.cdf(-d2)

    return {
        "price": black_scholes(spot, strike, maturity, rate, vol, dividend, option),
        "delta": _as_float(delta),
        "gamma": _as_float(gamma),
        "vega": _as_float(vega),
        "theta": _as_float(theta),
        "rho": _as_float(rho),
    }


def implied_volatility(
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float = 0.0,
    option: str = "call",
) -> float:
    """Invert Black-Scholes for sigma with a bracketed root find."""
    if maturity <= 0:
        raise ValueError("implied volatility needs a positive maturity")

    def objective(sigma: float) -> float:
        return black_scholes(spot, strike, maturity, rate, sigma, dividend, option) - price

    lower, upper = 1e-6, 5.0
    low_val, high_val = objective(lower), objective(upper)
    if low_val * high_val > 0:
        raise ValueError(
            f"price {price:.6f} is outside the Black-Scholes range "
            f"[{black_scholes(spot, strike, maturity, rate, lower, dividend, option):.6f}, "
            f"{black_scholes(spot, strike, maturity, rate, upper, dividend, option):.6f}]"
        )
    return _as_float(brentq(objective, lower, upper))


def bachelier(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    normal_vol: float,
    dividend: float = 0.0,
    option: str = "call",
) -> float:
    """Bachelier price. normal_vol is the absolute volatility of the forward."""
    option = option.lower()
    forward = spot * np.exp((rate - dividend) * maturity)
    discount = np.exp(-rate * maturity)
    if maturity == 0 or normal_vol == 0:
        intrinsic = max(forward - strike, 0.0) if option == "call" else max(strike - forward, 0.0)
        return _as_float(discount * intrinsic)

    std = normal_vol * np.sqrt(maturity)
    d = (forward - strike) / std
    if option == "call":
        expected = (forward - strike) * norm.cdf(d) + std * norm.pdf(d)
    else:
        expected = (strike - forward) * norm.cdf(-d) + std * norm.pdf(d)
    return _as_float(discount * expected)

#binomial tree is a technique to price options using a binomial tree
def binomial_tree(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    option: str = "call",
    steps: int = 200,
    american: bool = False,
) -> float:
    """Cox-Ross-Rubinstein tree. American exercise is checked at each node."""
    option = option.lower()
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if maturity == 0:
        return black_scholes(spot, strike, 0.0, rate, vol, dividend, option)

    dt = maturity / steps
    u = np.exp(vol * np.sqrt(dt))
    d = 1.0 / u
    growth = np.exp((rate - dividend) * dt)
    prob = (growth - d) / (u - d)
    if not 0.0 <= prob <= 1.0:
        raise ValueError("risk-neutral probability left [0, 1]; check inputs")
    discount = np.exp(-rate * dt)

    spots = spot * u ** np.arange(steps, -1, -1) * d ** np.arange(0, steps + 1)
    if option == "call":
        values = np.maximum(spots - strike, 0.0)
    else:
        values = np.maximum(strike - spots, 0.0)

    for step in range(steps - 1, -1, -1):
        values = discount * (prob * values[:-1] + (1.0 - prob) * values[1:])
        if american:
            spots = spot * u ** np.arange(step, -1, -1) * d ** np.arange(0, step + 1)
            exercise = spots - strike if option == "call" else strike - spots
            values = np.maximum(values, exercise)

    return _as_float(values[0])

#monte carlo method is a technique to simulate the random behavior of a system over time
def monte_carlo(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    option: str = "call",
    n_paths: int = 100_000,
    n_steps: int = 1,
    asian: bool = False,
    seed: int = 42,
) -> dict[str, float]:
    """GBM Monte Carlo. Asian uses the arithmetic average of the path.

    Returns price plus a standard-error band from the sample of discounted payoffs.
    """
    option = option.lower()
    if n_paths < 1 or n_steps < 1:
        raise ValueError("n_paths and n_steps must be positive")

    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    drift = (rate - dividend - 0.5 * vol**2) * dt
    shock = vol * np.sqrt(dt)

    log_spot = np.full(n_paths, np.log(spot))
    if asian:
        running = np.zeros(n_paths)
        for _ in range(n_steps):
            log_spot = log_spot + drift + shock * rng.standard_normal(n_paths)
            running += np.exp(log_spot)
        level = running / n_steps
    else:
        log_spot = log_spot + n_steps * drift + shock * np.sqrt(n_steps) * rng.standard_normal(n_paths)
        level = np.exp(log_spot)

    payoff = np.maximum(level - strike, 0.0) if option == "call" else np.maximum(strike - level, 0.0)
    discounted = np.exp(-rate * maturity) * payoff
    price = discounted.mean()
    stderr = discounted.std(ddof=1) / np.sqrt(n_paths)
    return {"price": _as_float(price), "stderr": _as_float(stderr)}
