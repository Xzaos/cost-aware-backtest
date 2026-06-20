"""
Transaction cost model with three components.

Component overview
------------------
commission_cost:
    Broker commission, proportional to traded notional.  Typically 0.5–2 bps
    for institutional equity desks.

spread_cost:
    Half the bid-ask spread paid on each side of a trade.  Expressed as
    half-spread bps; a 10-bps wide market costs 5 bps per trade.

impact_cost:
    Price impact from moving the market.  Uses the square-root model
    (Almgren et al. 2005), the industry standard for temporary impact:

        cost = eta * sigma_daily * notional * sqrt(notional / adv)

    where participation rate = notional / adv.

    Temporary vs permanent impact
    ------------------------------
    Temporary impact: the extra cost paid during execution because the
    trader's own order flow moves the price against them.  It is recovered
    once the order is complete — the price reverts.  This model computes
    only temporary impact.

    Permanent impact: the lasting price-level shift caused by informed
    trading.  It does not revert and is paid by every future holder.
    For a diversified momentum strategy, permanent impact is typically
    negligible (orders are not concentrated in one stock) and is omitted.

cost_multiplier:
    A global scale applied to the total cost.  Setting it to 0 turns off
    all costs (useful for isolating the gross signal); sweeping it from 0
    to 5 lets analysis.py find the breakeven level where net Sharpe = 0.
"""

from __future__ import annotations

import math


def commission_cost(traded_notional: float, bps: float = 1.0) -> float:
    """
    Broker commission proportional to traded notional.

    Parameters
    ----------
    traded_notional:
        Absolute dollar value of the trade.
    bps:
        Commission rate in basis points (1 bp = 0.0001).

    Returns
    -------
    Cost in dollars.
    """
    return traded_notional * bps * 1e-4


def spread_cost(traded_notional: float, half_spread_bps: float = 5.0) -> float:
    """
    Bid-ask spread cost: half the spread paid per side.

    Parameters
    ----------
    traded_notional:
        Absolute dollar value of the trade.
    half_spread_bps:
        Half the bid-ask spread in basis points.

    Returns
    -------
    Cost in dollars.
    """
    return traded_notional * half_spread_bps * 1e-4


def impact_cost(
    traded_notional: float,
    adv: float,
    sigma_annual: float,
    eta: float = 0.1,
) -> float:
    """
    Square-root market impact (temporary only).

    Formula:
        sigma_daily = sigma_annual / sqrt(252)
        cost = eta * sigma_daily * traded_notional * sqrt(traded_notional / adv)

    The sqrt(participation) term captures the empirical finding that impact
    grows sub-linearly with order size: doubling the trade size roughly
    increases impact by a factor of sqrt(2), not 2.

    Parameters
    ----------
    traded_notional:
        Absolute dollar value of the trade.
    adv:
        Average daily volume in notional dollars for this asset on this day.
    sigma_annual:
        Annualized volatility of the asset (e.g. 0.20 for 20%).
    eta:
        Impact coefficient.  Typical empirical estimates range from 0.05
        to 0.2 depending on asset class and venue.

    Returns
    -------
    Cost in dollars.
    """
    if adv <= 0:
        raise ValueError(f"adv must be positive, got {adv}")
    sigma_daily = sigma_annual / math.sqrt(252.0)
    participation = traded_notional / adv
    return eta * sigma_daily * traded_notional * math.sqrt(participation)


def total_cost(
    traded_notional: float,
    adv: float,
    sigma_annual: float,
    commission_bps: float = 1.0,
    half_spread_bps: float = 5.0,
    eta: float = 0.1,
    cost_multiplier: float = 1.0,
) -> float:
    """
    Total round-trip transaction cost combining all three components.

    Parameters
    ----------
    traded_notional:
        Absolute dollar value of the trade.
    adv:
        Average daily volume in notional dollars.
    sigma_annual:
        Annualized volatility.
    commission_bps:
        Broker commission in bps.
    half_spread_bps:
        Half bid-ask spread in bps.
    eta:
        Square-root impact coefficient.
    cost_multiplier:
        Global scale factor.  Set to 0 to disable all costs; sweep from
        0 to 5 to find the breakeven level.

    Returns
    -------
    Total cost in dollars.
    """
    if cost_multiplier == 0.0:
        return 0.0

    raw = (
        commission_cost(traded_notional, bps=commission_bps)
        + spread_cost(traded_notional, half_spread_bps=half_spread_bps)
        + impact_cost(traded_notional, adv=adv, sigma_annual=sigma_annual, eta=eta)
    )
    return cost_multiplier * raw
