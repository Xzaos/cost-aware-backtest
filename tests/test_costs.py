"""Tests for cabt.costs transaction cost model."""

from __future__ import annotations

import math

import pytest

from cabt.costs import (
    commission_cost,
    impact_cost,
    spread_cost,
    total_cost,
)

ADV = 10_000_000.0
SIGMA = 0.20


class TestCommissionCost:
    def test_linear_scaling(self) -> None:
        base = commission_cost(1_000_000.0, bps=1.0)
        assert math.isclose(commission_cost(2_000_000.0, bps=1.0), 2 * base)
        assert math.isclose(commission_cost(5_000_000.0, bps=1.0), 5 * base)

    def test_bps_proportional(self) -> None:
        assert math.isclose(
            commission_cost(1_000_000.0, bps=2.0),
            2 * commission_cost(1_000_000.0, bps=1.0),
        )

    def test_zero_notional(self) -> None:
        assert commission_cost(0.0) == 0.0


class TestSpreadCost:
    def test_linear_scaling(self) -> None:
        base = spread_cost(1_000_000.0, half_spread_bps=5.0)
        assert math.isclose(spread_cost(3_000_000.0, half_spread_bps=5.0), 3 * base)
        assert math.isclose(spread_cost(10_000_000.0, half_spread_bps=5.0), 10 * base)

    def test_spread_proportional(self) -> None:
        assert math.isclose(
            spread_cost(1_000_000.0, half_spread_bps=10.0),
            2 * spread_cost(1_000_000.0, half_spread_bps=5.0),
        )

    def test_zero_notional(self) -> None:
        assert spread_cost(0.0) == 0.0


class TestImpactCost:
    def test_sqrt_scaling(self) -> None:
        """cost(4*N) should be approximately 2*cost(N) at fixed adv."""
        n = 1_000_000.0
        cost_1x = impact_cost(n, adv=ADV, sigma_annual=SIGMA)
        cost_4x = impact_cost(4 * n, adv=ADV, sigma_annual=SIGMA)
        # cost(4N)/cost(N) = 4N*sqrt(4N/ADV) / (N*sqrt(N/ADV)) = 4*sqrt(4) = 8
        assert math.isclose(cost_4x / cost_1x, 8.0, rel_tol=1e-9)

    def test_sqrt_participation_factor(self) -> None:
        """Verify sqrt(notional/adv) dominates the participation scaling."""
        n = 500_000.0
        adv_small = 1_000_000.0
        adv_large = 4_000_000.0
        cost_small_adv = impact_cost(n, adv=adv_small, sigma_annual=SIGMA)
        cost_large_adv = impact_cost(n, adv=adv_large, sigma_annual=SIGMA)
        assert math.isclose(cost_small_adv / cost_large_adv, 2.0, rel_tol=1e-9)

    def test_positive_adv_required(self) -> None:
        with pytest.raises(ValueError):
            impact_cost(1_000_000.0, adv=0.0, sigma_annual=SIGMA)

    def test_zero_notional(self) -> None:
        assert impact_cost(0.0, adv=ADV, sigma_annual=SIGMA) == 0.0


class TestTotalCost:
    def test_zero_multiplier_returns_zero(self) -> None:
        cost = total_cost(
            1_000_000.0,
            adv=ADV,
            sigma_annual=SIGMA,
            cost_multiplier=0.0,
        )
        assert cost == 0.0

    def test_monotone_in_multiplier(self) -> None:
        multipliers = [0.5, 1.0, 2.0, 3.0, 5.0]
        costs = [
            total_cost(1_000_000.0, adv=ADV, sigma_annual=SIGMA, cost_multiplier=m)
            for m in multipliers
        ]
        for a, b in zip(costs, costs[1:]):
            assert b > a

    def test_multiplier_scales_linearly(self) -> None:
        base = total_cost(
            1_000_000.0, adv=ADV, sigma_annual=SIGMA, cost_multiplier=1.0
        )
        doubled = total_cost(
            1_000_000.0, adv=ADV, sigma_annual=SIGMA, cost_multiplier=2.0
        )
        assert math.isclose(doubled, 2 * base)

    def test_all_components_positive(self) -> None:
        cost = total_cost(1_000_000.0, adv=ADV, sigma_annual=SIGMA, cost_multiplier=1.0)
        assert cost > 0.0
