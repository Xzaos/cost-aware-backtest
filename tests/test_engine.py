"""Tests for cabt.engine backtest correctness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cabt.data import generate_universe
from cabt.engine import run_backtest
from cabt.signal import compute_momentum_signal, generate_target_weights

WARMUP = 252 + 21  # lookback + skip


@pytest.fixture(scope="module")
def universe() -> dict:
    return generate_universe(n_assets=10, n_days=1260, seed=42)


@pytest.fixture(scope="module")
def backtest_result(universe: dict) -> dict:
    signal = compute_momentum_signal(universe["prices"])
    weights = generate_target_weights(signal)
    return run_backtest(
        prices=universe["prices"],
        target_weights=weights,
        adv=universe["adv"],
        vol=universe["vol"],
        cost_multiplier=1.0,
    )


class TestGrossReturns:
    def test_no_nan_after_warmup(self, backtest_result: dict) -> None:
        gross = backtest_result["gross_returns"].iloc[WARMUP + 1 :]
        assert not gross.isna().any(), "gross_returns contain NaN after warmup"

    def test_returns_are_finite(self, backtest_result: dict) -> None:
        gross = backtest_result["gross_returns"].iloc[WARMUP + 1 :]
        assert np.isfinite(gross.values).all()


class TestNetVsGross:
    def test_net_leq_gross_always(self, backtest_result: dict) -> None:
        gross = backtest_result["gross_returns"]
        net = backtest_result["net_returns"]
        diff = gross - net
        assert (diff >= -1e-12).all(), "net_returns exceed gross_returns on some days"

    def test_zero_multiplier_equals_gross(self, universe: dict) -> None:
        signal = compute_momentum_signal(universe["prices"])
        weights = generate_target_weights(signal)
        result = run_backtest(
            prices=universe["prices"],
            target_weights=weights,
            adv=universe["adv"],
            vol=universe["vol"],
            cost_multiplier=0.0,
        )
        pd.testing.assert_series_equal(
            result["net_returns"],
            result["gross_returns"],
            check_names=False,
        )


class TestTurnover:
    def test_turnover_nonnegative(self, backtest_result: dict) -> None:
        to = backtest_result["turnover"].dropna()
        assert (to >= 0).all()

    def test_turnover_zero_when_weights_unchanged(self, universe: dict) -> None:
        prices = universe["prices"]
        constant_weights = pd.DataFrame(
            0.1,
            index=prices.index,
            columns=prices.columns,
        )
        result = run_backtest(
            prices=prices,
            target_weights=constant_weights,
            adv=universe["adv"],
            vol=universe["vol"],
            cost_multiplier=1.0,
        )
        to = result["turnover"].iloc[2:]
        assert (to == 0.0).all(), "turnover should be zero for constant weights"


class TestNoLookahead:
    """
    Verify that a weight change on day T does not affect returns on day T,
    only on day T+1 onward.

    Construction
    ------------
    Build two weight DataFrames that are identical on every day EXCEPT day T.
    On day T, weights_a holds all zeros; weights_b holds a non-trivial
    position.  Gross returns on day T must be identical between the two
    backtests.  Gross returns on day T+1 may differ.
    """

    def test_weight_change_affects_next_day_only(self, universe: dict) -> None:
        prices = universe["prices"]
        dates = prices.index

        pivot = 300

        base_weights = pd.DataFrame(0.0, index=dates, columns=prices.columns)

        weights_a = base_weights.copy()
        weights_b = base_weights.copy()

        weights_b.iloc[pivot] = 0.1

        result_a = run_backtest(
            prices=prices,
            target_weights=weights_a,
            adv=universe["adv"],
            vol=universe["vol"],
            cost_multiplier=0.0,
        )
        result_b = run_backtest(
            prices=prices,
            target_weights=weights_b,
            adv=universe["adv"],
            vol=universe["vol"],
            cost_multiplier=0.0,
        )

        gross_a = result_a["gross_returns"]
        gross_b = result_b["gross_returns"]

        assert gross_a.iloc[pivot] == gross_b.iloc[pivot], (
            "Gross return on day T differs despite weights only changing "
            "on day T — lookahead detected"
        )

        assert gross_a.iloc[pivot + 1] != gross_b.iloc[pivot + 1], (
            "Gross return on day T+1 should differ when weights changed on day T"
        )
