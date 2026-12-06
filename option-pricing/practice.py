"""Practice run: price one European contract three ways and plot the diagnostics.

Reference contract (at-the-money equity option):
    S = 100, K = 100, T = 1 year, r = 5%, q = 0, sigma = 20%
Black-Scholes call is about 10.4506. Binomial and Monte Carlo should land
on that number as steps and paths increase.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pricers import (
    bachelier,
    binomial_tree,
    black_scholes,
    greeks,
    implied_volatility,
    monte_carlo,
)

FIGURES = Path(__file__).resolve().parent / "figures"

SPOT = 100.0
STRIKE = 100.0
MATURITY = 1.0
RATE = 0.05
VOL = 0.20
DIVIDEND = 0.0


def main() -> None:
    FIGURES.mkdir(exist_ok=True)

    call = black_scholes(SPOT, STRIKE, MATURITY, RATE, VOL, DIVIDEND, "call")
    put = black_scholes(SPOT, STRIKE, MATURITY, RATE, VOL, DIVIDEND, "put")
    call_greeks = greeks(SPOT, STRIKE, MATURITY, RATE, VOL, DIVIDEND, "call")
    tree = binomial_tree(SPOT, STRIKE, MATURITY, RATE, VOL, DIVIDEND, "call", steps=400)
    mc = monte_carlo(
        SPOT, STRIKE, MATURITY, RATE, VOL, DIVIDEND, "call", n_paths=200_000, seed=7
    )
    # Normal vol matched to the lognormal move of the spot: sigma * S.
    normal = bachelier(SPOT, STRIKE, MATURITY, RATE, VOL * SPOT, DIVIDEND, "call")
    recovered = implied_volatility(call, SPOT, STRIKE, MATURITY, RATE, DIVIDEND, "call")

    american_put = binomial_tree(
        SPOT, STRIKE, MATURITY, RATE, VOL, DIVIDEND, "put", steps=400, american=True
    )

    print("Contract: S=100 K=100 T=1 r=5% q=0 sigma=20%")
    print(f"Black-Scholes call     {call:10.4f}")
    print(f"Black-Scholes put      {put:10.4f}")
    print(f"Put-call parity gap    {call - put - (SPOT - STRIKE * np.exp(-RATE * MATURITY)):10.6f}")
    print(f"CRR binomial call      {tree:10.4f}   (400 steps)")
    print(f"Monte Carlo call       {mc['price']:10.4f}   +/- {1.96 * mc['stderr']:.4f} (95%)")
    print(f"Bachelier call         {normal:10.4f}   (normal vol = sigma * S)")
    print(f"Implied vol round-trip {recovered:10.4f}")
    print(f"European put           {put:10.4f}")
    print(f"American put (CRR)     {american_put:10.4f}")
    print("Call Greeks:")
    for name in ("delta", "gamma", "vega", "theta", "rho"):
        print(f"  {name:6} {call_greeks[name]:10.4f}")

    _plot_payoff()
    _plot_price_vs_spot(call)
    _plot_binomial_convergence(call)
    _plot_monte_carlo_convergence(call)
    _plot_greeks()
    print(f"Figures written to {FIGURES}")


def _plot_payoff() -> None:
    spots = np.linspace(50, 150, 400)
    call_payoff = np.maximum(spots - STRIKE, 0.0)
    put_payoff = np.maximum(STRIKE - spots, 0.0)
    call_price = [
        black_scholes(s, STRIKE, MATURITY, RATE, VOL, DIVIDEND, "call") for s in spots
    ]
    put_price = [
        black_scholes(s, STRIKE, MATURITY, RATE, VOL, DIVIDEND, "put") for s in spots
    ]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(spots, call_payoff, color="0.6", linestyle="--", label="Call payoff")
    ax.plot(spots, put_payoff, color="0.6", linestyle=":", label="Put payoff")
    ax.plot(spots, call_price, label="Call value, T=1")
    ax.plot(spots, put_price, label="Put value, T=1")
    ax.axvline(STRIKE, color="0.8", linewidth=1)
    ax.set_xlabel("Spot")
    ax.set_ylabel("Value")
    ax.set_title("Black-Scholes value versus expiry payoff")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "value_vs_payoff.png", dpi=150)
    plt.close(fig)


def _plot_price_vs_spot(reference: float) -> None:
    spots = np.linspace(60, 140, 17)
    bs = [black_scholes(s, STRIKE, MATURITY, RATE, VOL, DIVIDEND, "call") for s in spots]
    tree = [
        binomial_tree(s, STRIKE, MATURITY, RATE, VOL, DIVIDEND, "call", steps=100)
        for s in spots
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(spots, bs, label="Black-Scholes")
    ax.plot(spots, tree, "o", label="CRR, 100 steps")
    ax.scatter([SPOT], [reference], color="black", zorder=3, label="Practice contract")
    ax.set_xlabel("Spot")
    ax.set_ylabel("Call price")
    ax.set_title("Closed form and binomial tree")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "bs_vs_tree.png", dpi=150)
    plt.close(fig)


def _plot_binomial_convergence(reference: float) -> None:
    steps = np.array([10, 20, 40, 80, 160, 320])
    prices = [
        binomial_tree(SPOT, STRIKE, MATURITY, RATE, VOL, DIVIDEND, "call", steps=int(n))
        for n in steps
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, prices, "o-", label="CRR call")
    ax.axhline(reference, color="0.4", linestyle="--", label=f"Black-Scholes {reference:.4f}")
    ax.set_xlabel("Time steps")
    ax.set_ylabel("Call price")
    ax.set_title("Binomial tree converging to Black-Scholes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "binomial_convergence.png", dpi=150)
    plt.close(fig)


def _plot_monte_carlo_convergence(reference: float) -> None:
    paths = np.array([500, 2_000, 8_000, 32_000, 128_000])
    rows = [
        monte_carlo(SPOT, STRIKE, MATURITY, RATE, VOL, DIVIDEND, "call", n_paths=int(n), seed=7)
        for n in paths
    ]
    prices = np.array([row["price"] for row in rows])
    bands = np.array([1.96 * row["stderr"] for row in rows])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(paths, prices, "o-", label="Monte Carlo call")
    ax.fill_between(paths, prices - bands, prices + bands, alpha=0.2, label="95% interval")
    ax.axhline(reference, color="0.4", linestyle="--", label=f"Black-Scholes {reference:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("Paths")
    ax.set_ylabel("Call price")
    ax.set_title("Monte Carlo error shrinking with path count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "monte_carlo_convergence.png", dpi=150)
    plt.close(fig)


def _plot_greeks() -> None:
    spots = np.linspace(50, 150, 200)
    rows = [greeks(s, STRIKE, MATURITY, RATE, VOL, DIVIDEND, "call") for s in spots]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    series = {
        "delta": [row["delta"] for row in rows],
        "gamma": [row["gamma"] for row in rows],
        "vega": [row["vega"] for row in rows],
        "theta": [row["theta"] for row in rows],
    }
    for ax, (name, values) in zip(axes.ravel(), series.items()):
        ax.plot(spots, values)
        ax.axvline(STRIKE, color="0.85", linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("Spot")
    fig.suptitle("European call Greeks")
    fig.tight_layout()
    fig.savefig(FIGURES / "greeks.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
