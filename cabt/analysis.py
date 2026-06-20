"""
Portfolio analysis: breakeven cost sweep and turnover decomposition.

breakeven_sweep
---------------
Answers the headline question: at what cost level does the signal's edge
disappear?  Sweeps cost_multiplier from 0 (gross) to 5x realistic costs,
computes annualized net Sharpe at each level, and linearly interpolates to
find where net Sharpe crosses zero.

turnover_decomposition
----------------------
Answers the follow-up question: does trading less frequently rescue the
strategy?  Rebalances target weights at coarser intervals (forward-filling
between rebalances) and reports how net Sharpe and average daily turnover
change.  A strategy with high daily turnover may still be viable if weekly
or monthly rebalancing preserves enough of the signal's information ratio.

plot_breakeven
--------------
Saves a Matplotlib figure showing net Sharpe vs cost multiplier with
reference lines at Sharpe=0 and at the breakeven multiplier.
"""

from __future__ import annotations

import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cabt.engine import run_backtest


def _annualized_sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized Sharpe ratio (assumes zero risk-free rate)."""
    clean = returns.dropna()
    if clean.std(ddof=1) == 0:
        return 0.0
    return float(clean.mean() / clean.std(ddof=1) * np.sqrt(periods_per_year))


def breakeven_sweep(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    adv: pd.DataFrame,
    vol: pd.Series,
    multipliers: np.ndarray | None = None,
) -> dict:
    """
    Sweep cost_multiplier and find where net Sharpe crosses zero.

    Parameters
    ----------
    prices:
        Daily closing prices, shape (n_days, n_assets).
    target_weights:
        Target weights, shape (n_days, n_assets).
    adv:
        Average daily volume in notional dollars, shape (n_days, n_assets).
    vol:
        Annualized volatility per asset.
    multipliers:
        Array of cost_multiplier values to sweep.  Defaults to
        np.linspace(0, 5, 21).

    Returns
    -------
    dict with keys:
      "multipliers"           : np.ndarray of swept multiplier values.
      "net_sharpes"           : np.ndarray of annualized net Sharpe at each level.
      "breakeven_multiplier"  : float, interpolated multiplier where Sharpe = 0.
      "breakeven_bps"         : float, approximate round-trip bps at breakeven.
    """
    if multipliers is None:
        multipliers = np.linspace(0, 5, 21)

    net_sharpes = np.empty(len(multipliers))

    result_at_one: dict | None = None

    for i, m in enumerate(multipliers):
        result = run_backtest(
            prices=prices,
            target_weights=target_weights,
            adv=adv,
            vol=vol,
            cost_multiplier=float(m),
        )
        net_sharpes[i] = _annualized_sharpe(result["net_returns"])
        if np.isclose(m, 1.0):
            result_at_one = result

    breakeven_multiplier = float(multipliers[-1])
    for i in range(len(net_sharpes) - 1):
        if net_sharpes[i] >= 0 and net_sharpes[i + 1] < 0:
            s0, s1 = net_sharpes[i], net_sharpes[i + 1]
            m0, m1 = multipliers[i], multipliers[i + 1]
            breakeven_multiplier = float(m0 + (m1 - m0) * (-s0) / (s1 - s0))
            break
    else:
        if net_sharpes[-1] >= 0:
            breakeven_multiplier = float(multipliers[-1])
        warnings.warn(
            "Net Sharpe did not cross zero in the swept range. "
            f"Last value: {net_sharpes[-1]:.3f}. "
            "Consider extending the multiplier range.",
            stacklevel=2,
        )

    breakeven_bps = float("nan")
    if result_at_one is not None:
        avg_turnover = result_at_one["turnover"].mean()
        avg_cost_at_one = result_at_one["costs"].mean()
        if avg_turnover > 0:
            cost_per_unit_turnover = avg_cost_at_one / avg_turnover
            breakeven_bps = breakeven_multiplier * cost_per_unit_turnover * 1e4

    return {
        "multipliers": multipliers,
        "net_sharpes": net_sharpes,
        "breakeven_multiplier": breakeven_multiplier,
        "breakeven_bps": breakeven_bps,
    }


def turnover_decomposition(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    adv: pd.DataFrame,
    vol: pd.Series,
    holding_periods: list[int] | None = None,
) -> pd.DataFrame:
    """
    Compare net Sharpe and turnover across rebalance frequencies.

    For each holding period h, target weights are resampled: only every h-th
    row is kept; weights are forward-filled in between.  This simulates
    rebalancing every h trading days rather than daily.

    Parameters
    ----------
    prices:
        Daily closing prices, shape (n_days, n_assets).
    target_weights:
        Daily target weights (as if rebalancing every day).
    adv:
        Average daily volume in notional dollars.
    vol:
        Annualized volatility per asset.
    holding_periods:
        List of rebalance intervals in trading days.
        Defaults to [1, 5, 10, 21].

    Returns
    -------
    pd.DataFrame with columns ["holding_period", "net_sharpe", "avg_turnover"],
    one row per holding period.
    """
    if holding_periods is None:
        holding_periods = [1, 5, 10, 21]

    records = []
    for h in holding_periods:
        rebalance_mask = pd.Series(False, index=target_weights.index)
        rebalance_mask.iloc[::h] = True

        sparse_weights = target_weights.copy()
        sparse_weights[~rebalance_mask] = np.nan
        sparse_weights = sparse_weights.ffill()

        result = run_backtest(
            prices=prices,
            target_weights=sparse_weights,
            adv=adv,
            vol=vol,
            cost_multiplier=1.0,
        )
        net_sharpe = _annualized_sharpe(result["net_returns"])
        avg_turnover = float(result["turnover"].mean())

        records.append(
            {
                "holding_period": h,
                "net_sharpe": net_sharpe,
                "avg_turnover": avg_turnover,
            }
        )

    return pd.DataFrame(records)


def plot_breakeven(sweep_result: dict, save_path: str) -> None:
    """
    Plot net Sharpe vs cost multiplier with breakeven reference lines.

    Parameters
    ----------
    sweep_result:
        Dict returned by breakeven_sweep.
    save_path:
        File path to save the figure (PNG or PDF).
    """
    multipliers = sweep_result["multipliers"]
    net_sharpes = sweep_result["net_sharpes"]
    breakeven = sweep_result["breakeven_multiplier"]
    breakeven_bps = sweep_result["breakeven_bps"]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        multipliers, net_sharpes,
        color="#2563EB", linewidth=2, marker="o", markersize=4,
    )
    ax.axhline(0, color="#DC2626", linewidth=1.2, linestyle="--", label="Sharpe = 0")
    ax.axvline(
        breakeven,
        color="#16A34A",
        linewidth=1.2,
        linestyle="--",
        label=f"Breakeven: {breakeven:.2f}x  (~{breakeven_bps:.0f} bps r/t)",
    )

    ax.set_xlabel("Cost multiplier  (1 = realistic costs)", fontsize=12)
    ax.set_ylabel("Annualized net Sharpe ratio", fontsize=12)
    ax.set_title("Net Sharpe vs Transaction Cost Level", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
