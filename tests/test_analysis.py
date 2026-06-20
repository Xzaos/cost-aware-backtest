"""Tests for cabt.analysis breakeven sweep and turnover decomposition."""

from __future__ import annotations

import numpy as np
import pytest

from cabt.analysis import breakeven_sweep, turnover_decomposition
from cabt.data import generate_universe
from cabt.signal import compute_momentum_signal, generate_target_weights


@pytest.fixture(scope="module")
def universe() -> dict:
    return generate_universe(n_assets=10, n_days=1260, seed=42)


@pytest.fixture(scope="module")
def weights(universe: dict) -> object:
    signal = compute_momentum_signal(universe["prices"])
    return generate_target_weights(signal)


@pytest.fixture(scope="module")
def sweep(universe: dict, weights: object) -> dict:
    return breakeven_sweep(
        prices=universe["prices"],
        target_weights=weights,
        adv=universe["adv"],
        vol=universe["vol"],
        multipliers=np.linspace(0, 5, 21),
    )


@pytest.fixture(scope="module")
def decomp(universe: dict, weights: object) -> object:
    return turnover_decomposition(
        prices=universe["prices"],
        target_weights=weights,
        adv=universe["adv"],
        vol=universe["vol"],
        holding_periods=[1, 5, 10, 21],
    )


class TestBreakevenSweep:
    def test_sharpes_decrease_with_multiplier(self, sweep: dict) -> None:
        """Net Sharpe must be monotonically non-increasing as costs rise."""
        sharpes = sweep["net_sharpes"]
        for a, b in zip(sharpes, sharpes[1:]):
            assert a >= b - 1e-10, (
                f"Net Sharpe increased from {a:.4f} to {b:.4f} as cost multiplier rose"
            )

    def test_gross_sharpe_highest(self, sweep: dict) -> None:
        """Sharpe at multiplier=0 (gross) must be the highest in the sweep."""
        assert sweep["net_sharpes"][0] == pytest.approx(
            max(sweep["net_sharpes"]), abs=1e-10
        )

    def test_breakeven_within_range(self, sweep: dict) -> None:
        multipliers = sweep["multipliers"]
        be = sweep["breakeven_multiplier"]
        assert multipliers[0] < be < multipliers[-1], (
            f"Breakeven multiplier {be:.3f} is outside swept range "
            f"[{multipliers[0]}, {multipliers[-1]}]"
        )

    def test_breakeven_bps_positive(self, sweep: dict) -> None:
        assert sweep["breakeven_bps"] > 0

    def test_output_lengths_match(self, sweep: dict) -> None:
        assert len(sweep["multipliers"]) == len(sweep["net_sharpes"]) == 21

    def test_zero_multiplier_matches_gross(
        self, universe: dict, weights: object
    ) -> None:
        """Sharpe at multiplier=0 should equal the gross Sharpe from the engine."""
        from cabt.engine import run_backtest

        result = run_backtest(
            prices=universe["prices"],
            target_weights=weights,
            adv=universe["adv"],
            vol=universe["vol"],
            cost_multiplier=0.0,
        )
        from cabt.analysis import _annualized_sharpe

        gross_sharpe = _annualized_sharpe(result["gross_returns"])
        sweep_gross = breakeven_sweep(
            prices=universe["prices"],
            target_weights=weights,
            adv=universe["adv"],
            vol=universe["vol"],
            multipliers=np.array([0.0]),
        )["net_sharpes"][0]
        assert sweep_gross == pytest.approx(gross_sharpe, abs=1e-10)


class TestTurnoverDecomposition:
    def test_one_row_per_holding_period(self, decomp: object) -> None:
        assert len(decomp) == 4

    def test_holding_periods_present(self, decomp: object) -> None:
        assert list(decomp["holding_period"]) == [1, 5, 10, 21]

    def test_longer_holding_lower_turnover(self, decomp: object) -> None:
        """Average daily turnover must decrease as rebalance frequency drops."""
        turnovers = decomp["avg_turnover"].tolist()
        for faster, slower in zip(turnovers, turnovers[1:]):
            assert faster >= slower - 1e-10, (
                f"Turnover did not decrease: {faster:.6f} -> {slower:.6f}"
            )

    def test_columns_present(self, decomp: object) -> None:
        assert set(decomp.columns) >= {"holding_period", "net_sharpe", "avg_turnover"}

    def test_turnover_nonnegative(self, decomp: object) -> None:
        assert (decomp["avg_turnover"] >= 0).all()
