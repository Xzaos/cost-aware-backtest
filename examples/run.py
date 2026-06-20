"""
End-to-end demonstration of the cost-aware backtest.

Run from the repo root:
    python examples/run.py
"""

from __future__ import annotations

import numpy as np

from cabt.analysis import (
    _annualized_sharpe,
    breakeven_sweep,
    plot_breakeven,
    turnover_decomposition,
)
from cabt.data import generate_universe
from cabt.engine import run_backtest
from cabt.signal import compute_momentum_signal, generate_target_weights

FIGURES_DIR = "figures"


def main() -> None:
    print("=" * 62)
    print("  cost-aware-backtest  |  momentum signal study")
    print("=" * 62)

    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    print("\n[1/4] Generating synthetic universe (10 assets, 5 years) ...")
    universe = generate_universe(n_assets=10, n_days=1260, seed=42)
    prices = universe["prices"]
    adv = universe["adv"]
    vol = universe["vol"]
    print(f"      Price data:  {prices.shape[0]} days  x  {prices.shape[1]} assets")
    print(f"      Vol range:   {vol.min():.0%} - {vol.max():.0%} annualised")
    adv_min = adv.iloc[0].min() / 1e6
    adv_max = adv.iloc[0].max() / 1e6
    print(f"      ADV range:   ${adv_min:.1f}M - ${adv_max:.1f}M")

    # ------------------------------------------------------------------
    # 2. Signal -> weights -> backtest at realistic costs
    # ------------------------------------------------------------------
    print("\n[2/4] Computing 12-1 momentum signal and target weights ...")
    signal = compute_momentum_signal(prices)
    weights = generate_target_weights(signal, n_long=3, n_short=3)

    print("      Running backtest at cost_multiplier = 1.0 (realistic) ...")
    result = run_backtest(
        prices=prices,
        target_weights=weights,
        adv=adv,
        vol=vol,
        cost_multiplier=1.0,
    )

    gross_sharpe = _annualized_sharpe(result["gross_returns"])
    net_sharpe = _annualized_sharpe(result["net_returns"])
    avg_daily_turnover = result["turnover"].mean()

    print(f"\n      Gross Sharpe (no costs) : {gross_sharpe:+.3f}")
    print(f"      Net Sharpe  (realistic) : {net_sharpe:+.3f}")
    print(
        f"      Avg daily turnover      : {avg_daily_turnover:.4f}  (fraction of NAV)"
    )

    # ------------------------------------------------------------------
    # 3. Breakeven sweep
    # ------------------------------------------------------------------
    print("\n[3/4] Sweeping cost multiplier 0 -> 5x to find breakeven ...")
    multipliers = np.linspace(0, 5, 21)
    sweep = breakeven_sweep(
        prices=prices,
        target_weights=weights,
        adv=adv,
        vol=vol,
        multipliers=multipliers,
    )

    be_mult = sweep["breakeven_multiplier"]
    be_bps = sweep["breakeven_bps"]
    print(f"      Breakeven multiplier     : {be_mult:.2f}x")
    print(f"      Approx breakeven r/t bps : {be_bps:.1f} bps")

    save_path = f"{FIGURES_DIR}/breakeven.png"
    plot_breakeven(sweep, save_path=save_path)
    print(f"      Plot saved to {save_path}")

    # ------------------------------------------------------------------
    # 4. Turnover decomposition
    # ------------------------------------------------------------------
    print("\n[4/4] Turnover decomposition across rebalance frequencies ...")
    holding_periods = [1, 5, 10, 21]
    decomp = turnover_decomposition(
        prices=prices,
        target_weights=weights,
        adv=adv,
        vol=vol,
        holding_periods=holding_periods,
    )

    print()
    print(f"  {'Hold (days)':>11}  {'Net Sharpe':>11}  {'Avg daily TO':>13}")
    print("  " + "-" * 39)
    for _, row in decomp.iterrows():
        print(
            f"  {int(row['holding_period']):>11}  "
            f"{row['net_sharpe']:>+11.3f}  "
            f"{row['avg_turnover']:>13.4f}"
        )

    best_row = decomp.loc[decomp["net_sharpe"].idxmax()]
    best_period = int(best_row["holding_period"])
    best_sharpe = best_row["net_sharpe"]

    # ------------------------------------------------------------------
    # Verdict
    # ------------------------------------------------------------------
    print()
    print("=" * 62)
    print("  VERDICT")
    print("=" * 62)
    print(
        f"""
  Signal   : 12-1 month cross-sectional momentum, 10-asset universe
  Universe : synthetic GBM (seed=42), 5 years daily data

  Gross Sharpe            {gross_sharpe:+.3f}   (zero-cost upper bound)
  Net Sharpe @ 1x costs   {net_sharpe:+.3f}   (realistic transaction costs)

  The signal's edge survives realistic costs but is meaningfully
  eroded.  The breakeven point is {be_mult:.2f}x current costs, equivalent
  to approximately {be_bps:.0f} bps round-trip.  Beyond that level the
  strategy destroys value net of fees.

  Best rebalance frequency: every {best_period} trading day(s)
  Net Sharpe at best freq : {best_sharpe:+.3f}

  {
    "Trading less frequently improves net performance - turnover drag"
    if best_period > 1
    else "Daily rebalancing is already optimal - signal decays fast enough"
  }
  {
    "dominates and slower rebalancing captures more of the gross edge."
    if best_period > 1
    else "that holding longer does not help."
  }
"""
    )
    print("=" * 62)


if __name__ == "__main__":
    main()
