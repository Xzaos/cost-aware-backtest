"""
Cross-sectional momentum signal and portfolio weight construction.

Signal definition
-----------------
12-1 month momentum: the total return of each asset over the window
[t - lookback, t - skip], skipping the most recent `skip` days to avoid
the well-documented short-term reversal effect (Jegadeesh 1990).

The raw return is cross-sectionally z-scored each day so signal values are
directly comparable across assets and dates.

Weight construction
-------------------
Equal-weight long the top N ranked assets, short the bottom N ranked assets.
Weights are dollar-neutral (longs sum to +0.5, shorts sum to -0.5, portfolio
net exposure is 0.0 up to floating-point rounding).
"""

from __future__ import annotations

import pandas as pd


def compute_momentum_signal(
    prices: pd.DataFrame,
    lookback: int = 252,
    skip: int = 21,
) -> pd.DataFrame:
    """
    Compute cross-sectionally z-scored 12-1 month momentum.

    For each date t the raw signal for asset i is:

        raw_i(t) = prices_i(t - skip) / prices_i(t - lookback) - 1

    This is the total return over the formation window, excluding the most
    recent `skip` days.  The cross-sectional z-score is computed by
    subtracting the cross-sectional mean and dividing by the cross-sectional
    standard deviation across all assets on that day.

    Dates with fewer than two valid assets are left as NaN.

    Parameters
    ----------
    prices:
        Daily closing prices, shape (n_days, n_assets).
    lookback:
        Number of trading days defining the full lookback window (≈12 months).
    skip:
        Number of most-recent days to exclude from the return calculation
        (≈1 month short-term reversal buffer).

    Returns
    -------
    pd.DataFrame of z-scored signals, same shape as `prices`.
    """
    if skip >= lookback:
        raise ValueError(f"skip ({skip}) must be less than lookback ({lookback})")

    end_prices = prices.shift(skip)
    start_prices = prices.shift(lookback)

    raw = end_prices / start_prices - 1.0

    cross_mean = raw.mean(axis=1)
    cross_std = raw.std(axis=1, ddof=1)

    signal = raw.sub(cross_mean, axis=0).div(cross_std, axis=0)

    return signal


def generate_target_weights(
    signal: pd.DataFrame,
    n_long: int = 3,
    n_short: int = 3,
) -> pd.DataFrame:
    """
    Construct dollar-neutral equal-weight long/short target weights.

    Each day:
      - Long the top `n_long` assets by signal (highest momentum).
      - Short the bottom `n_short` assets by signal (lowest momentum).
      - Each long position has weight +0.5 / n_long.
      - Each short position has weight -0.5 / n_short.
      - Rows where fewer than n_long + n_short non-NaN signals exist are
        set to zero (no position on signal-deficient dates).

    Parameters
    ----------
    signal:
        Cross-sectionally z-scored signal, shape (n_days, n_assets).
    n_long:
        Number of assets to hold long.
    n_short:
        Number of assets to sell short.

    Returns
    -------
    pd.DataFrame of target weights, same shape as `signal`.
    """
    weights = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    min_valid = n_long + n_short

    for date, row in signal.iterrows():
        valid = row.dropna()
        if len(valid) < min_valid:
            continue

        ranked = valid.rank(ascending=False)
        long_assets = ranked[ranked <= n_long].index
        short_assets = ranked[ranked > len(valid) - n_short].index

        weights.loc[date, long_assets] = 1.0 / n_long * 0.5
        weights.loc[date, short_assets] = -1.0 / n_short * 0.5

    return weights
