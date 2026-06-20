"""
Vectorized daily backtest engine.

Execution convention
--------------------
Signal is computed using prices available through end of day T.
Weights derived from that signal are decided at end of day T.
Trades are executed at the open of day T+1.
Returns are realized from T+1 open to T+2 open (equivalently, day T+1
close to day T+2 close under the simplifying assumption of close-to-close
returns).

In practice this means target_weights are shifted forward by one day before
being multiplied by asset returns.  This is the minimal correct no-lookahead
convention: a weight decided on day T cannot affect returns realized on day T.

NAV convention
--------------
The portfolio starts at $1 (NAV = 1.0).  Costs are expressed as a fraction
of NAV so that net_return = gross_return - cost_fraction.  This keeps all
return series directly comparable and Sharpe-ratio-ready.

Portfolio notional for cost purposes is taken as $1 (i.e. we work in
return space).  Turnover is the sum of absolute weight changes; traded
notional per asset is turnover_fraction * portfolio_notional.  For the
impact model we use the cross-sectional average ADV as a representative
liquidity figure on each day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cabt.costs import total_cost


def run_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    adv: pd.DataFrame,
    vol: pd.Series,
    cost_multiplier: float = 1.0,
    commission_bps: float = 1.0,
    half_spread_bps: float = 5.0,
    eta: float = 0.1,
) -> dict[str, pd.Series]:
    """
    Run a vectorized daily backtest and return return/cost/turnover series.

    Parameters
    ----------
    prices:
        Daily closing prices, shape (n_days, n_assets).
    target_weights:
        Target portfolio weights decided end-of-day, shape (n_days, n_assets).
        Will be lagged by one day internally — do NOT pre-lag before passing.
    adv:
        Average daily volume in notional dollars, shape (n_days, n_assets).
    vol:
        Annualized volatility per asset, shape (n_assets,).
    cost_multiplier:
        Global cost scale.  0 = no costs, 1 = realistic, >1 = stress test.
    commission_bps:
        Broker commission in basis points.
    half_spread_bps:
        Half bid-ask spread in basis points.
    eta:
        Square-root impact coefficient.

    Returns
    -------
    dict with keys:
      "gross_returns" : pd.Series — daily portfolio return before costs.
      "net_returns"   : pd.Series — daily portfolio return after costs.
      "turnover"      : pd.Series — sum of absolute weight changes each day.
      "costs"         : pd.Series — cost as a fraction of NAV each day.
    """
    asset_returns = prices.pct_change()

    lagged_weights = target_weights.shift(1)

    weight_changes = lagged_weights.diff().abs()
    turnover = weight_changes.sum(axis=1)

    gross_returns = (lagged_weights * asset_returns).sum(axis=1)

    avg_adv = adv.mean(axis=1)
    avg_vol = float(vol.mean())

    portfolio_notional = 1.0

    costs_series = pd.Series(0.0, index=prices.index)

    if cost_multiplier != 0.0:
        for date in prices.index:
            to = turnover.loc[date]
            if to == 0.0 or np.isnan(to):
                continue
            traded = to * portfolio_notional
            day_adv = avg_adv.loc[date]
            if np.isnan(day_adv) or day_adv <= 0:
                continue
            costs_series.loc[date] = total_cost(
                traded_notional=traded,
                adv=day_adv,
                sigma_annual=avg_vol,
                commission_bps=commission_bps,
                half_spread_bps=half_spread_bps,
                eta=eta,
                cost_multiplier=cost_multiplier,
            )

    net_returns = gross_returns - costs_series

    return {
        "gross_returns": gross_returns,
        "net_returns": net_returns,
        "turnover": turnover,
        "costs": costs_series,
    }
