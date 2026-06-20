"""
Synthetic daily price and volume data for a small equity universe.

Data contract
-------------
generate_universe() returns a dict with three keys:

  "prices" : pd.DataFrame, shape (n_days, n_assets)
      Closing prices indexed by business-day dates starting 2019-01-02.

  "adv"    : pd.DataFrame, shape (n_days, n_assets)
      Average daily volume in notional dollars. Slowly varying: each asset
      starts at a base ADV drawn uniformly from $1 M – $50 M and follows a
      random walk with small daily noise so liquidity feels realistic but
      never collapses to zero.

  "vol"    : pd.Series, length n_assets
      Annualized volatility parameter used during price generation (constant
      per asset, in [0.15, 0.40]).

Swapping in real data
---------------------
Any loader that returns the same dict shape (prices / adv / vol) can replace
this function transparently.  For example, a yfinance-based loader would:

    import yfinance as yf
    tickers = ["AAPL", "MSFT", ...]
    raw = yf.download(tickers, start=..., end=...)
    prices = raw["Close"]
    adv    = raw["Volume"] * raw["Close"]          # notional volume
    vol    = prices.pct_change().std() * 252**0.5  # realized annual vol
    return {"prices": prices, "adv": adv, "vol": vol}
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_universe(
    n_assets: int = 10,
    n_days: int = 1260,
    seed: int = 42,
) -> dict[str, pd.DataFrame | pd.Series]:
    """
    Generate a synthetic daily price and liquidity universe using GBM.

    Each asset is assigned:
      - An annualized drift drawn uniformly from 0% – 15% (realistic equity
        risk premia with noise, not all positive).
      - An annualized volatility drawn uniformly from 15% – 40%.
      - A base ADV drawn log-uniformly from $1 M – $50 M so small and large
        caps coexist.

    Prices follow discrete-time GBM:
        P_{t+1} = P_t * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z_t)
    where dt = 1/252 and Z_t ~ N(0,1).

    ADV evolves as a mean-reverting log-random-walk with 1% daily noise so
    liquidity drifts slowly without trending away from the base level.

    Parameters
    ----------
    n_assets:
        Number of assets in the universe.
    n_days:
        Number of trading days to simulate.
    seed:
        NumPy random seed for reproducibility.

    Returns
    -------
    dict with keys "prices", "adv", "vol".
    """
    rng = np.random.default_rng(seed)

    asset_names = [f"A{i:02d}" for i in range(n_assets)]
    dates = pd.bdate_range(start="2019-01-02", periods=n_days)

    # --- per-asset parameters -------------------------------------------
    mu_annual = rng.uniform(0.00, 0.15, size=n_assets)
    sigma_annual = rng.uniform(0.15, 0.40, size=n_assets)
    base_adv = rng.uniform(1e6, 50e6, size=n_assets)

    dt = 1.0 / 252.0

    # --- GBM price paths ------------------------------------------------
    z = rng.standard_normal(size=(n_days - 1, n_assets))
    log_returns = (
        (mu_annual - 0.5 * sigma_annual**2) * dt
        + sigma_annual * np.sqrt(dt) * z
    )

    log_prices = np.zeros((n_days, n_assets))
    log_prices[0] = np.log(100.0)
    log_prices[1:] = log_prices[0] + np.cumsum(log_returns, axis=0)

    prices = pd.DataFrame(
        np.exp(log_prices),
        index=dates,
        columns=asset_names,
    )

    # --- slowly-varying ADV ---------------------------------------------
    adv_noise = rng.normal(0.0, 0.01, size=(n_days - 1, n_assets))
    log_adv = np.zeros((n_days, n_assets))
    log_adv[0] = np.log(base_adv)

    for t in range(1, n_days):
        log_adv[t] = (
            0.995 * log_adv[t - 1]
            + 0.005 * np.log(base_adv)
            + adv_noise[t - 1]
        )

    adv = pd.DataFrame(
        np.exp(log_adv),
        index=dates,
        columns=asset_names,
    )

    vol = pd.Series(sigma_annual, index=asset_names, name="ann_vol")

    return {"prices": prices, "adv": adv, "vol": vol}
