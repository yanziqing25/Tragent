"""The rule language and the engine that turns a rule into target weights."""

import numpy as np
import pandas as pd
import pytest
from conftest import moving_average_rule

from tragent.quant import rules
from tragent.quant.indicators import calculate_rsi
from tragent.quant.models import RuleConfig
from tragent.quant.strategies import (
    required_warmup_bars,
    rule_weights,
    target_weights,
    validate_training_length,
)


def _bars(close: list[float], opens: list[float] | None = None) -> pd.DataFrame:
    index = pd.bdate_range("2024-01-01", periods=len(close))
    close_series = pd.Series(close, index=index, dtype=float)
    return pd.DataFrame(
        {
            "open": close_series if opens is None else pd.Series(opens, index=index, dtype=float),
            "high": close_series + 1,
            "low": close_series - 1,
            "close": close_series,
            "volume": 1e6,
        }
    )


def _compare(op: str, left: object, right: object) -> dict[str, object]:
    return {"op": op, "args": [left, right]}


def _close_above(level: float) -> dict[str, object]:
    return _compare("gt", "close", level)


def _close_below(level: float) -> dict[str, object]:
    return _compare("lt", "close", level)


def test_a_crossover_rule_holds_long_while_the_short_average_is_above_the_long_one() -> None:
    bars = _bars([10, 11, 12, 13, 12, 11, 10, 11, 12, 13])
    short = bars["close"].rolling(2).mean()
    long = bars["close"].rolling(3).mean()

    weights = rule_weights(bars, moving_average_rule(2, 3))

    assert weights.tolist() == (short > long).astype(float).tolist()


def test_a_condition_with_an_unknown_input_does_not_hold_even_when_negated() -> None:
    bars = _bars([10, 11, 12, 13, 14])
    average = {"op": "ts_mean", "args": ["close"], "window": 3}
    evaluator = rules.Evaluator(bars)

    holds = evaluator.condition({"op": "not", "args": [_compare("gt", "close", average)]})

    # The average is unknown for the first two bars, so neither the comparison nor its negation
    # holds there.
    assert holds.tolist() == [False, False, False, False, False]
    assert evaluator.condition(_compare("gt", "close", average)).tolist() == [
        False,
        False,
        True,
        True,
        True,
    ]


def test_rsi_seeds_from_the_first_window_and_leaves_unobserved_bars_empty() -> None:
    rsi = calculate_rsi(pd.Series([10, 12, 11, 13, 12, np.nan, np.nan]), 3)
    assert rsi.iloc[:3].isna().all() and rsi.iloc[5:].isna().all()
    # The initial gain and loss are 4/3 and 1/3. The next loss changes them to 8/9 and 5/9.
    assert rsi.iloc[3:5].tolist() == pytest.approx([80, 100 * 8 / 13])
    for change, expected in [(0, 50), (1, 100), (-1, 0)]:
        assert calculate_rsi(pd.Series([0, change, 2 * change]), 2).iloc[-1] == expected


def test_numbers_follow_the_indicators_they_name() -> None:
    bars = _bars([10, 12, 11, 13, 15, 14, 16, 18, 17, 19, 21, 20])
    evaluator = rules.Evaluator(bars)
    rsi = {"op": "rsi", "args": ["close"], "window": 3}

    assert evaluator.value(rsi).equals(calculate_rsi(bars["close"], 3))
    rank = evaluator.value({"op": "ts_rank", "args": ["close"], "window": 3})
    # The latest close is the highest of its three, the middle, or the lowest.
    assert rank.iloc[2:6].tolist() == pytest.approx([2 / 3, 1.0, 1.0, 2 / 3])
    # An RSI of a derived series starts once that series is known.
    smoothed = evaluator.value(
        {"op": "rsi", "args": [{"op": "ts_mean", "args": ["close"], "window": 2}], "window": 3}
    )
    assert smoothed.iloc[:4].isna().all() and smoothed.iloc[4:].notna().all()


def test_count_streak_crosses_and_ts_any() -> None:
    bars = _bars([1, 3, 2, 4, 5, 6, 2])
    evaluator = rules.Evaluator(bars)
    rising = _compare("gt", "close", {"op": "delay", "args": ["close"], "window": 1})

    streak = evaluator.value({"op": "streak", "args": [rising]})
    count = evaluator.value({"op": "count", "args": [rising, _close_above(3)]})
    crosses = evaluator.condition({"op": "cross_above", "args": ["close", 3.5]})
    recent = evaluator.condition({"op": "ts_any", "args": [_close_above(5)], "window": 2})

    assert streak.tolist()[1:] == [1, 0, 1, 2, 3, 0]
    assert np.isnan(streak.iloc[0]) and np.isnan(count.iloc[0])
    assert count.tolist()[1:] == [1, 0, 2, 2, 2, 0]
    assert crosses.tolist() == [False, False, False, True, False, False, False]
    assert recent.tolist() == [False, False, False, False, False, True, True]


def _value(bars: pd.DataFrame, op: str, window: int | None = None, args: list | None = None):
    expression: dict[str, object] = {"op": op, "args": args or []}
    if window is not None:
        expression["window"] = window
    return rules.Evaluator(bars).value(expression)


def test_max_min_where_and_cumsum_combine_numbers() -> None:
    bars = _bars([1, 3, 2, 4])
    evaluator = rules.Evaluator(bars)
    rising = _compare("gt", "close", {"op": "delay", "args": ["close"], "window": 1})

    assert evaluator.value({"op": "max", "args": ["close", 2.5]}).tolist() == [2.5, 3, 2.5, 4]
    assert evaluator.value({"op": "min", "args": ["close", 2.5, "open"]}).tolist() == [
        1,
        2.5,
        2,
        2.5,
    ]
    # The first bar has no close before it, so neither branch applies there.
    chosen = evaluator.value({"op": "where", "args": [rising, "close", 0]})
    assert np.isnan(chosen.iloc[0]) and chosen.tolist()[1:] == [3, 0, 4]
    assert evaluator.value({"op": "cumsum", "args": ["close"]}).tolist() == [1, 4, 6, 10]


def test_range_indicators_follow_their_textbook_definitions() -> None:
    # Each bar's high and low are a point either side of its close, so the typical price is the
    # close and the true range is 2.
    bars = _bars([10, 11, 12, 11])

    stoch = _value(bars, "stoch", 3)
    k, d, j = (_value(bars, name, 3) for name in ("kdj_k", "kdj_d", "kdj_j"))

    # Over bars 0-2 the range is 9 to 13 and the close 12; over bars 1-3 it is 10 to 13 and 11.
    assert stoch.tolist()[2:] == pytest.approx([75, 100 / 3])
    assert k.tolist()[2:] == pytest.approx([50 * 2 / 3 + 25, (50 * 2 / 3 + 25) * 2 / 3 + 100 / 9])
    assert d.iloc[2] == pytest.approx(50 * 2 / 3 + k.iloc[2] / 3)
    assert j.iloc[2] == pytest.approx(3 * k.iloc[2] - 2 * d.iloc[2])
    # The typical prices 10, 11, 12 have mean 11 and mean absolute deviation 2/3.
    assert _value(bars, "cci", 3).iloc[2] == pytest.approx(1 / (0.015 * 2 / 3))
    # Over bars 2-3 the flow of 12 rose and the flow of 11 fell.
    assert _value(bars, "mfi", 2).tolist()[2:] == pytest.approx([100, 100 * 12 / 23])
    assert _value(_bars([10, 11, 11, 9]), "obv").tolist() == [0, 1e6, 1e6, 0]


def test_directional_movement_in_a_steady_rise() -> None:
    # Each bar's high rises a point and its low does too, with a true range of 2.
    bars = _bars([float(value) for value in range(10, 40)])

    plus, minus, adx = (_value(bars, name, 5) for name in ("plus_di", "minus_di", "adx"))

    assert plus.iloc[-1] == pytest.approx(50) and minus.iloc[-1] == pytest.approx(0)
    assert adx.iloc[-1] == pytest.approx(100)
    assert adx.iloc[:5].isna().all()


def test_sar_and_supertrend_flip_when_a_rise_turns_into_a_fall() -> None:
    closes = [float(value) for value in [*range(10, 30), *range(28, 8, -2)]]
    bars = _bars(closes)
    rise, fall = slice(3, 20), slice(-4, None)

    sar = _value(bars, "sar", args=[0.02, 0.2])
    line = _value(bars, "supertrend", 3, [2])

    assert (sar[rise] < bars["low"][rise]).all() and (sar[fall] > bars["high"][fall]).all()
    assert (line[rise] < bars["close"][rise]).all() and (line[fall] > bars["close"][fall]).all()


def test_td_countdown_counts_to_13_after_a_nine_bar_setup() -> None:
    # Every close is below the close four bars earlier and at or below the low two bars earlier.
    bars = _bars([float(value) for value in range(100, 70, -1)])

    buy = _value(bars, "td_buy_countdown")

    # The setup completes on bar 12, its ninth close in a row, which also starts the count.
    assert buy.iloc[:4].isna().all()
    assert buy.tolist()[4:] == [0] * 8 + list(range(1, 14)) + [0] * 5
    assert _value(bars, "td_sell_countdown").tolist()[4:] == [0] * 26


def test_vwap_resets_each_session_and_needs_minute_bars() -> None:
    index = pd.DatetimeIndex(
        [f"2024-01-{day} 14:{minute}" for day in ("02", "03") for minute in (30, 31)], tz="UTC"
    )
    bars = pd.DataFrame(
        {"open": 1.0, "high": [2, 4, 6, 8], "low": [2, 4, 6, 8], "close": [2, 4, 6, 8]},
        index=index,
    ).assign(volume=[1.0, 1.0, 1.0, 3.0])

    vwap = rules.Evaluator(bars).value({"op": "vwap", "args": []})

    assert vwap.tolist() == [2.0, 3.0, 6.0, 7.5]
    with pytest.raises(rules.RuleError, match="minute"):
        rules.Evaluator(_bars([1.0, 2.0])).value({"op": "vwap", "args": []})


def test_a_trailing_stop_reads_the_position_and_waits_for_a_fresh_entry() -> None:
    # The entry holds from the first bar; the fill is the next open of 101.
    bars = _bars(
        [100, 102, 106, 103, 101, 104, 99, 105], opens=[100, 101, 103, 105, 104, 102, 103, 98]
    )
    rule = RuleConfig(
        name="trend with a stop",
        long_entry=_close_above(99.5),
        long_exit=_compare("lt", "close", {"op": "sub", "args": ["high_since_entry", 4]}),
    )

    weights = rule_weights(bars, rule)

    # The highest close since the fill is 106, so 101 stops the long; the entry still holds, so
    # it waits for the close of 99 before it can enter again, at 105.
    assert weights.tolist() == [1, 1, 1, 1, 0, 0, 0, 1]


def test_an_exit_reads_the_fill_the_entry_signal_and_the_bars_held() -> None:
    bars = _bars([10, 10, 12, 13, 14, 15, 16], opens=[10, 10, 11, 12, 13, 14, 15])
    take_profit = _compare("gt", "close", {"op": "mul", "args": ["entry_price", 1.2]})
    signal_close = _compare(
        "gt", "close", {"op": "add", "args": [{"op": "at_entry", "args": ["close"]}, 3]}
    )
    time_stop = _compare("gt", "bars_held", 2)
    entry = _close_above(11)

    def held(exit: dict[str, object]) -> list[float]:
        rule = RuleConfig(name="exit", long_entry=entry, long_exit=exit)
        return rule_weights(bars, rule).tolist()

    # The entry signals at the close of 12 and fills at the next open, 12.
    assert held(take_profit) == [0, 0, 1, 1, 1, 0, 0]
    assert held(signal_close) == [0, 0, 1, 1, 1, 1, 0]
    assert held(time_stop) == [0, 0, 1, 1, 1, 0, 0]


def test_an_entry_closes_the_other_side_and_a_held_side_keeps_its_entry() -> None:
    bars = _bars([10, 12, 13, 8, 7, 9, 12])
    rule = RuleConfig(
        name="both",
        long_entry=_close_above(11),
        long_exit=_close_below(9),
        short_entry=_close_below(9.5),
        short_exit=_close_above(13),
    )

    assert rule_weights(bars, rule).tolist() == [0, 1, 1, -1, -1, -1, 1]


def test_a_study_trades_only_the_sides_its_direction_allows() -> None:
    bars = _bars([float(value) for value in range(10, 20)])
    short = RuleConfig(name="short", short_entry=_close_above(15), short_exit=_close_below(12))

    assert target_weights(bars, short, direction="short").tolist()[-3:] == [-1, -1, -1]
    with pytest.raises(ValueError, match="trades only long"):
        target_weights(bars, short, direction="long")


def test_warmup_counts_every_window_a_rule_reads() -> None:
    rsi = {"op": "rsi", "args": [{"op": "ts_mean", "args": ["close"], "window": 5}], "window": 14}
    rule = RuleConfig(
        name="warm",
        long_entry=_compare("lt", rsi, 30),
        long_exit=_compare("gt", "close", {"op": "atr", "args": [], "window": 20}),
    )

    # The RSI reads 14 bars of a 5-bar average; the ATR reads 20 true ranges and a close before.
    assert required_warmup_bars(rule) == 22
    assert required_warmup_bars(moving_average_rule(2, 3)) == 4
    adx = RuleConfig(
        name="trend strength",
        long_entry=_compare("gt", {"op": "adx", "args": [], "window": 14}, 25),
        long_exit=_compare("gt", {"op": "td_sell_countdown", "args": []}, 12),
    )
    # ADX reads 14 bars of a change from the bar before; the countdown reads 13 bars.
    assert required_warmup_bars(adx) == 16
    validate_training_length(moving_average_rule(2, 3), 6)
    with pytest.raises(ValueError, match="at least 6"):
        validate_training_length(moving_average_rule(2, 3), 5)


def test_market_fields_need_the_closes_beside_the_bars() -> None:
    bars = _bars([10.0, 11.0]).assign(vix=[20.0, 30.0], ten_year_yield=[4.0, 4.1])

    assert rules.Evaluator(bars).condition(_compare("gt", "vix", 25)).tolist() == [False, True]
    with pytest.raises(rules.RuleError, match="market context"):
        rules.Evaluator(_bars([10.0])).value("vix")


@pytest.mark.parametrize(
    ("entry", "exit", "message"),
    [
        ({"op": "gt", "args": ["close"]}, _close_below(1), "takes 2 argument"),
        ("close", _close_below(1), "valid dictionary"),
        ({"op": "ts_mean", "args": ["close"], "window": 5}, _close_below(1), "gives a number"),
        (_compare("gt", {"op": "rsi", "args": ["close"]}, 30), _close_below(1), "window from 2"),
        (_compare("gt", "entry_price", 1), _close_below(1), "only for exit"),
        (
            _compare("gt", {"op": "at_entry", "args": ["close"]}, 1),
            _close_below(1),
            "only for exit",
        ),
        (_compare("gt", 2, 1), _close_below(1), "depend on market data"),
        (_compare("gt", "price", 1), _close_below(1), "unknown field"),
        ({"op": "between", "args": []}, _close_below(1), "unknown operator"),
        (_compare("gt", "close", True), _close_below(1), "booleans"),
        (_close_above(1), _compare("gt", {"op": "at_entry", "args": ["bars_held"]}, 1), "entry"),
        (_compare("gt", {"op": "sar", "args": ["close", 0.2]}, 1), _close_below(1), "its step"),
        (_compare("gt", {"op": "sar", "args": [0.3, 0.2]}, 1), _close_below(1), "cannot exceed"),
        (
            _compare("gt", {"op": "supertrend", "args": [], "window": 10}, 1),
            _close_below(1),
            "takes 1 argument",
        ),
        (_compare("gt", {"op": "adx", "args": [], "window": 1}, 20), _close_below(1), "window"),
    ],
)
def test_rules_reject_malformed_conditions(entry: object, exit: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RuleConfig(name="bad", long_entry=entry, long_exit=exit)  # type: ignore[arg-type]


def test_a_rule_trades_a_side_with_both_of_its_conditions() -> None:
    with pytest.raises(ValueError, match="at least one side"):
        RuleConfig(name="empty")
    with pytest.raises(ValueError, match="both an entry and an exit"):
        RuleConfig(name="half", short_entry=_close_above(1))
    deep = _close_above(1)
    for _ in range(8):
        deep = {"op": "not", "args": [deep]}
    with pytest.raises(ValueError, match="nests at most"):
        RuleConfig(name="deep", long_entry=deep, long_exit=_close_below(1))
