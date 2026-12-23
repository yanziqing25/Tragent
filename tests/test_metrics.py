"""Statistics of an asset's closes and of an equity path."""

import numpy as np
import pandas as pd
import pytest

from tragent.quant.metrics import analyze_drawdown, holding_statistics, largest_declines


def _daily(*values: float) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=len(values), freq="D"))


def test_holding_statistics_use_n_minus_one_periods_and_sample_volatility() -> None:
    statistics = holding_statistics(_daily(100.0, 110.0, 99.0), annualize=True)

    assert statistics.total_return == pytest.approx(-0.01)
    assert statistics.annualized_return == pytest.approx(0.99**126 - 1.0)
    assert statistics.annualized_volatility == pytest.approx(
        pd.Series([0.1, -0.1]).std(ddof=1) * np.sqrt(252.0)
    )
    assert statistics.max_drawdown == pytest.approx(-0.1)


def test_a_single_return_has_no_volatility() -> None:
    statistics = holding_statistics(_daily(100.0, 101.0), annualize=True)

    assert statistics.annualized_volatility is None
    assert statistics.sharpe_ratio is None


def test_minute_bars_are_not_annualized() -> None:
    statistics = holding_statistics(_daily(100.0, 110.0, 99.0), annualize=False)

    assert statistics.total_return == pytest.approx(-0.01)
    assert statistics.annualized_return is None
    assert statistics.annualized_volatility is None


def test_largest_declines_run_from_a_high_until_the_close_regains_it() -> None:
    close = _daily(100.0, 90.0, 95.0, 100.0, 110.0, 104.0, 120.0, 108.0, 60.0, 70.0)

    declines = largest_declines(close, 2)

    assert [decline.depth for decline in declines] == pytest.approx([-0.5, -0.1])
    deepest, second = declines
    assert (deepest.peak, deepest.trough, deepest.recovery) == (
        pd.Timestamp("2024-01-07"),
        pd.Timestamp("2024-01-09"),
        None,
    )
    assert (second.peak, second.trough, second.recovery) == (
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-04"),
    )


@pytest.mark.parametrize(
    ("equity", "peak", "trough", "recovery", "underwater"),
    [
        # A path that starts below 1.0 fell from just before its first bar.
        ((0.99, 0.8, 1.0, 0.9), "2024-01-01", "2024-01-02", "2024-01-03", 2),
        # The latest of equal highs, never regained.
        ((1.1, 1.1, 0.9), "2024-01-02", "2024-01-03", None, 1),
        # A tiny but real loss.
        ((1.0, 1.0 - 5e-16), "2024-01-01", "2024-01-02", None, 1),
        ((1.0, 1.1, 1.2), "2024-01-01", "2024-01-01", "2024-01-01", 0),
    ],
)
def test_a_drawdown_runs_from_its_last_high_to_its_trough_and_recovery(
    equity, peak, trough, recovery, underwater
) -> None:
    found = analyze_drawdown(_daily(*equity))

    assert (found.peak_date, found.trough_date) == (pd.Timestamp(peak), pd.Timestamp(trough))
    assert found.recovery_date == (None if recovery is None else pd.Timestamp(recovery))
    assert found.underwater_bars == underwater
