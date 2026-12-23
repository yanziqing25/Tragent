"""Hand-calculated tests for next-open execution and deterministic metrics."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import moving_average_rule

from tragent.quant import backtest
from tragent.quant.backtest import (
    DAILY_ROUNDS,
    round_bounds,
    run_training,
    run_walk_forward,
    run_window_test,
    simulate,
)
from tragent.quant.models import AlignedMarketData, BacktestCosts, MarketData, RuleConfig


def market_data(symbol: str, opens: list[float], closes: list[float]) -> MarketData:
    index = pd.date_range("2024-01-01", periods=len(opens), freq="D")
    bars = pd.DataFrame(
        {
            "open": opens,
            "high": [max(open_, close) for open_, close in zip(opens, closes, strict=True)],
            "low": [min(open_, close) for open_, close in zip(opens, closes, strict=True)],
            "close": closes,
            "volume": [1_000] * len(opens),
        },
        index=index,
        dtype=float,
    )
    return MarketData(symbol, bars)


def aligned_data(
    asset_opens: list[float],
    asset_closes: list[float],
    *,
    benchmark_opens: list[float] | None = None,
    benchmark_closes: list[float] | None = None,
) -> AlignedMarketData:
    benchmark_opens = benchmark_opens or [100.0] * len(asset_opens)
    benchmark_closes = benchmark_closes or [100.0] * len(asset_opens)
    return AlignedMarketData(
        asset=market_data("AAPL", asset_opens, asset_closes),
        benchmark=market_data("SPY", benchmark_opens, benchmark_closes),
    )


def intraday_data() -> AlignedMarketData:
    days = ("2024-01-02", "2024-01-03", "2024-01-04")
    index = pd.DatetimeIndex(
        timestamp
        for day in days
        for timestamp in pd.date_range(f"{day} 14:30:00+00:00", periods=3, freq="1min")
    )
    bars = pd.DataFrame(
        {
            "open": [100.0] * 9,
            "high": [101.0] * 9,
            "low": [99.0] * 9,
            "close": [100.0] * 9,
            "volume": [1_000.0] * 9,
        },
        index=index,
    )
    return AlignedMarketData(MarketData("AAPL", bars), training_sessions=2)


def run_targets(data: AlignedMarketData, targets: pd.Series, costs: BacktestCosts):
    """Fill each target at the next bar's open, from cash, as a training segment does."""
    executed = targets.shift(1, fill_value=0.0)
    return backtest._run_segment(data, executed, "training", start=0, costs=costs)


def target(values: list[float], index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(values, index=index, dtype=float, name="target_weight")


def test_targets_fill_at_the_next_open_on_current_equity_with_costs() -> None:
    data = aligned_data(
        [100.0, 100.0, 110.0, 120.0, 130.0, 140.0],
        [100.0, 100.0, 110.0, 120.0, 130.0, 140.0],
    )
    prices = data.asset.bars

    result = run_targets(data, target([1, 1, 0.5, 0.5, 0, 0], prices.index), BacktestCosts(5, 5))

    assert result.positions.tolist() == [0, 1, 1, 0.5, 0.5, 0]
    assert result.metrics.trade_count == 3
    assert result.metrics.turnover == pytest.approx(2.0)
    assert result.asset_buy_and_hold_equity_curve.iloc[-1] == pytest.approx(0.999 * 1.40)

    buy, half, rest = result.trades
    assert [trade.action for trade in result.trades] == ["buy", "sell", "sell"]
    assert {trade.symbol for trade in result.trades} == {"AAPL"}
    # The whole 10,000 goes in at 100; 10 bp of it is the cost.
    assert (buy.price, buy.net_cash, buy.trading_cost) == (100.0, -10_000.0, pytest.approx(10.0))
    assert buy.quantity == pytest.approx(99.9)
    assert buy.cash_balance_after == 0.0
    # At 120 the account is 11,988; half of it stays in, 49.95 shares.
    assert half.quantity == pytest.approx(49.95)
    assert half.net_cash == pytest.approx(5_994.0 * 0.999)
    assert half.realized_profit == pytest.approx(half.net_cash - 49.95 * 10_000.0 / 99.9)
    assert half.average_cost_after == pytest.approx(10_000.0 / 99.9)
    assert rest.quantity == pytest.approx(49.95)
    assert rest.position_quantity_after == 0.0
    assert rest.average_cost_after is None
    assert result.equity_curve.tolist() == pytest.approx(
        [1.0, 0.999, 1.0989, 1.1982006, 1.2481506, (5_988.006 + 6_993.0 * 0.999) / 10_000]
    )
    assert result.mean_exposure == pytest.approx(
        (0 + 1 + 1 + 5_994.0 / 11_982.006 + 6_493.5 / 12_481.506 + 0) / 6
    )


def test_gains_are_reinvested_by_the_next_entry() -> None:
    data = aligned_data([100.0, 100.0, 200.0, 200.0], [100.0, 100.0, 200.0, 200.0])

    result = run_targets(data, target([1, 0, 1, 1], data.asset.bars.index), BacktestCosts(0, 0))

    first, sell, second = result.trades
    assert (first.net_cash, sell.net_cash, second.net_cash) == (-10_000.0, 20_000.0, -20_000.0)
    assert result.equity_curve.iloc[-1] == pytest.approx(2.0)


def _bars(opens: list[float], closes: list[float]) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(opens), freq="D")
    return pd.DataFrame({"open": opens, "close": closes}, index=index)


def test_a_short_raises_cash_pays_borrow_each_night_and_covers_at_a_profit() -> None:
    bars = _bars([100.0, 95.0, 80.0], [100.0, 90.0, 80.0])
    targets = pd.Series([-1.0, None, 0.0], index=bars.index)

    # 252 bps a year is one bp of the short's value per night.
    ledger = backtest.simulate(bars, targets, "A", costs=BacktestCosts(0, 0, borrow_bps=252))

    short, cover = ledger.trades
    assert (short.action, short.quantity, short.cash_balance_after) == ("short", 100.0, 20_000.0)
    assert short.position_quantity_after == -100.0
    assert short.average_cost_after == pytest.approx(100.0)
    assert ledger.equity.iloc[1] == pytest.approx((20_000.0 - 1.0 - 0.9 - 9_000.0) / 10_000)
    assert (cover.action, cover.quantity) == ("cover", 100.0)
    assert cover.realized_profit == pytest.approx(2_000.0)
    assert cover.position_quantity_after == 0.0
    assert ledger.equity.iloc[-1] == pytest.approx(11_998.1 / 10_000)
    assert ledger.exposure.tolist() == pytest.approx([10_000.0 / 9_999.0, 9_000.0 / 10_998.1, 0.0])


def test_a_flip_sells_the_long_before_shorting_and_covers_before_buying() -> None:
    bars = _bars([100.0, 110.0, 100.0], [100.0, 110.0, 100.0])
    targets = pd.Series([1.0, -1.0, 1.0], index=bars.index)

    ledger = backtest.simulate(bars, targets, "A", costs=BacktestCosts(0, 0, borrow_bps=0))

    assert [t.action for t in ledger.trades] == ["buy", "sell", "short", "cover", "buy"]
    _, sell, short, cover, buy = ledger.trades
    assert sell.realized_profit == pytest.approx(1_000.0)
    assert short.quantity == pytest.approx(100.0)
    assert cover.realized_profit == pytest.approx(1_000.0)
    assert buy.quantity == pytest.approx(120.0)
    assert [t.position_quantity_after for t in (sell, short, buy)] == pytest.approx(
        [0.0, -100.0, 120.0]
    )


def test_asset_and_benchmark_buy_and_hold_use_independent_prices_and_equal_costs() -> None:
    data = aligned_data(
        [100.0, 110.0, 120.0],
        [105.0, 115.0, 126.0],
        benchmark_opens=[200.0, 190.0, 180.0],
        benchmark_closes=[198.0, 189.0, 171.0],
    )
    prices = data.asset.bars

    result = run_targets(data, target([0, 0, 0], prices.index), BacktestCosts(5, 5))

    expected_asset_equity = 0.999 * (126.0 / 100.0)
    expected_benchmark_equity = 0.999 * (171.0 / 200.0)
    assert result.asset_buy_and_hold_equity_curve.iloc[-1] == pytest.approx(expected_asset_equity)
    assert result.benchmark_equity_curve.iloc[-1] == pytest.approx(expected_benchmark_equity)
    assert result.metrics.asset_buy_and_hold_return == pytest.approx(expected_asset_equity - 1.0)
    assert result.metrics.benchmark_return == pytest.approx(expected_benchmark_equity - 1.0)
    assert result.asset_buy_and_hold_equity_curve.index.equals(prices.index)


def test_entry_skips_prior_overnight_gap_and_exit_keeps_its_gap() -> None:
    data = aligned_data(
        [100.0, 200.0, 110.0],
        [100.0, 220.0, 110.0],
    )
    prices = data.asset.bars

    result = run_targets(data, target([1, 0, 0], prices.index), BacktestCosts(5, 5))

    assert result.positions.tolist() == [0, 1, 0]
    equity = result.equity_curve
    assert equity.iloc[1] / equity.iloc[0] == pytest.approx(0.999 * (220.0 / 200.0))
    assert equity.iloc[2] / equity.iloc[1] == pytest.approx((110.0 / 220.0) * 0.999)


def always_invested(bars: pd.DataFrame, _config: object, _direction: str) -> pd.Series:
    return pd.Series(1.0, index=bars.index, name="target_weight")


def test_a_window_test_starts_from_cash_but_uses_the_last_training_target(monkeypatch) -> None:
    monkeypatch.setattr(backtest, "target_weights", always_invested)
    rule, costs = moving_average_rule(2, 3), BacktestCosts(5, 5)
    data = aligned_data([100.0] * 10, [100.0] * 10)

    training = run_training(data, rule, round=DAILY_ROUNDS, costs=costs, direction="long")
    test = run_window_test(data, rule, round=DAILY_ROUNDS, costs=costs, direction="long")

    assert training.positions.iloc[0] == 0
    assert training.asset_buy_and_hold_equity_curve.iloc[0] == pytest.approx(0.999)
    assert test.positions.iloc[0] == 1
    assert test.equity_curve.iloc[0] == pytest.approx(0.999)
    assert test.metrics.trade_count == 1
    assert test.metrics.turnover == pytest.approx(1.0)
    assert test.asset_buy_and_hold_equity_curve.iloc[0] == pytest.approx(0.999)
    assert test.trades[0].date == data.asset.bars.index[8]
    assert test.trades[0].action == "buy"
    assert test.trades[0].cash_balance_after == 0.0


def test_minute_positions_carry_across_sessions_and_are_not_annualized(monkeypatch) -> None:
    monkeypatch.setattr(backtest, "target_weights", always_invested)
    rule, costs = moving_average_rule(2, 3), BacktestCosts(5, 5)

    training = run_training(intraday_data(), rule, round=1, costs=costs, direction="long")
    test = run_window_test(intraday_data(), rule, round=1, costs=costs, direction="long")

    assert training.positions.tolist() == [0, 1, 1, 1, 1, 1]
    assert test.positions.tolist() == [1, 1, 1]
    assert [trade.action for trade in training.trades] == ["buy"]
    assert [trade.action for trade in test.trades] == ["buy"]
    assert test.equity_curve.iloc[0] == pytest.approx(0.999)
    assert test.metrics.annualized_return is None
    assert test.metrics.annualized_volatility is None
    assert test.metrics.sharpe_ratio is None
    assert test.metrics.benchmark_return is None


def test_minute_positions_hold_overnight_and_compare_with_plain_buy_and_hold(monkeypatch) -> None:
    minute = intraday_data()
    minute.asset.bars.iloc[2::3, minute.asset.bars.columns.get_loc("close")] = 70.0
    monkeypatch.setattr(backtest, "target_weights", always_invested)

    test = run_window_test(
        minute, moving_average_rule(2, 3), round=1, costs=BacktestCosts(0, 0), direction="long"
    )

    # Bought at the test's first open of 100, still held at the session's 70 close.
    assert [trade.action for trade in test.trades] == ["buy"]
    assert test.equity_curve.iloc[-1] == pytest.approx(0.7)
    assert test.asset_buy_and_hold_equity_curve.iloc[-1] == pytest.approx(0.7)


def test_training_is_unchanged_when_future_prices_change() -> None:
    first_eight = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0]
    first = aligned_data(first_eight + [108.0, 109.0], first_eight + [108, 109])
    second = aligned_data(first_eight + [10.0, 800.0], first_eight + [5, 900])
    config = moving_average_rule(2, 3)

    trained = [
        run_training(data, config, round=DAILY_ROUNDS, costs=BacktestCosts(5, 5), direction="long")
        for data in (first, second)
    ]

    pd.testing.assert_series_equal(trained[0].equity_curve, trained[1].equity_curve)
    assert trained[0].metrics == trained[1].metrics


def test_zero_trade_result_is_valid_and_sharpe_is_none() -> None:
    data = aligned_data([100.0] * 4, [100.0] * 4)
    prices = data.asset.bars

    result = run_targets(data, target([0, 0, 0, 0], prices.index), BacktestCosts(5, 5))

    assert result.metrics.total_return == 0.0
    assert result.metrics.annualized_volatility == 0.0
    assert result.metrics.sharpe_ratio is None
    assert result.metrics.trade_count == 0
    assert result.metrics.turnover == 0.0
    assert result.trades == ()
    assert result.metrics.asset_buy_and_hold_return == pytest.approx(-0.001)
    assert result.metrics.benchmark_return == pytest.approx(-0.001)


def test_a_study_needs_bars_before_and_in_each_round() -> None:
    with pytest.raises(ValueError, match="at least two bars"):
        round_bounds(aligned_data([100.0] * 4, [100.0] * 4))


def test_rounds_test_a_fifth_of_daily_bars_or_the_test_sessions_of_minute_bars() -> None:
    assert round_bounds(aligned_data([100.0] * 10, [100.0] * 10)) == (4, 6, 8, 10)
    assert round_bounds(aligned_data([100.0] * 23, [100.0] * 23)) == (9, 13, 18, 23)
    # A minute study tests once, on its test sessions.
    assert round_bounds(intraday_data()) == (6, 9)


def test_a_window_test_reads_only_the_bars_before_its_end() -> None:
    prefix = [100.0 + i for i in range(6)]
    first = aligned_data(prefix + [106.0, 107.0, 108.0, 109.0], prefix + [106, 107, 108, 109])
    second = aligned_data(prefix + [106.0, 107.0, 10.0, 900.0], prefix + [106, 107, 5, 800])
    config = moving_average_rule(2, 3)

    tests = [
        run_window_test(data, config, round=2, costs=BacktestCosts(5, 5), direction="long")
        for data in (first, second)
    ]

    assert tests[0].segment == "test"
    pd.testing.assert_series_equal(tests[0].equity_curve, tests[1].equity_curve)
    assert list(tests[0].equity_curve.index) == list(first.asset.bars.index[6:8])


def test_the_walk_forward_trades_each_rounds_strategy_in_its_window_in_one_account(
    monkeypatch,
) -> None:
    data = aligned_data([100.0] * 10, [100.0] * 10)
    weights = {"in": 1.0, "out": 0.0}

    def constant(bars: pd.DataFrame, config, _direction) -> pd.Series:
        return pd.Series(weights[config.name], index=bars.index, name="target_weight")

    monkeypatch.setattr(backtest, "target_weights", constant)
    held = replace(moving_average_rule(2, 3), name="in")
    flat = replace(moving_average_rule(2, 4), name="out")

    walk_forward = run_walk_forward(
        data, [held, flat, held], costs=BacktestCosts(0, 0), direction="long"
    )

    assert walk_forward.segment == "walk_forward"
    assert walk_forward.positions.tolist() == [1, 1, 0, 0, 1, 1]
    assert [trade.action for trade in walk_forward.trades] == ["buy", "sell", "buy"]
    assert walk_forward.trades[1].date == data.asset.bars.index[6]
    assert walk_forward.metrics.asset_buy_and_hold_return == 0.0


def test_minute_stop_reads_the_price_the_ledger_paid_before_an_overnight_gap() -> None:
    data = intraday_data()
    bars = data.asset.bars
    bars.loc[bars.index[2], "close"] = 110
    bars.loc[bars.index[3], "open"] = 95
    rule = RuleConfig(
        name="stop below entry",
        long_entry={"op": "gt", "args": ["close", 105]},
        long_exit={"op": "lt", "args": ["close", "entry_price"]},
    )

    training = run_training(data, rule, round=1, costs=BacktestCosts(0, 0), direction="long")

    # The first close of 100 is below the fill of 110, even though it exceeds the open of 95.
    assert [(trade.date, trade.price) for trade in training.trades] == [
        (bars.index[2], 110),
        (bars.index[4], 100),
    ]


def test_a_sessions_last_decision_can_fill_at_its_close() -> None:
    """A minute deployment trades its last bar's decision after hours, near that bar's close."""
    index = pd.DatetimeIndex(
        ["2026-12-03 20:58", "2026-12-03 20:59", "2026-12-04 14:30", "2026-12-04 14:31"], tz="UTC"
    )
    bars = pd.DataFrame(
        {"open": [100.0, 100.0, 90.0, 91.0], "close": [100.0, 110.0, 91.0, 92.0]}, index=index
    )
    # Bought at the first open; the last bar of the 3rd decides to sell, filled at the next row.
    targets = pd.Series([1.0, np.nan, 0.0, np.nan], index=index)
    costs = BacktestCosts(0.0, 0.0, 0.0)

    at_open = simulate(bars, targets, "ANT", costs=costs)
    at_close = simulate(bars, targets, "ANT", costs=costs, fills_at_close=True)

    assert [(t.action, t.price) for t in at_open.trades] == [("buy", 100.0), ("sell", 90.0)]
    assert [(t.action, t.price) for t in at_close.trades] == [("buy", 100.0), ("sell", 110.0)]
    assert at_close.equity.tolist() == pytest.approx([1.0, 1.1, 1.1, 1.1])
