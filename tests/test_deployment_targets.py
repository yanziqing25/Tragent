"""What a deployed strategy wants on each bar, against its backtest."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from conftest import make_policy

from tragent.quant.models import IntradayRsiConfig, RuleConfig
from tragent.quant.strategies import target_weights
from tragent.trading import deployment_targets
from tragent.trading.deployment_targets import MinuteHistory, minute_weights

# Three real SPY sessions of IBKR minute bars, 2026-11-18 through 2026-11-20.
_MINUTES = pd.read_parquet(Path(__file__).parent / "data" / "spy_minutes.parquet")
_TODAY = date(2026, 11, 20)
_RSI_14 = {"op": "rsi", "args": ["close"], "window": 14}
_RSI_RULE = RuleConfig(
    name="RSI 14 30/70",
    long_entry={"op": "lt", "args": [_RSI_14, 35]},
    long_exit={"op": "gt", "args": [_RSI_14, 65]},
    short_entry={"op": "gt", "args": [_RSI_14, 65]},
    short_exit={"op": "lt", "args": [_RSI_14, 35]},
)
_VWAP_RULE = RuleConfig(
    name="Close crosses the session VWAP",
    long_entry={"op": "gt", "args": ["close", {"op": "vwap", "args": []}]},
    long_exit={"op": "lt", "args": ["close", {"op": "vwap", "args": []}]},
)


def _sessions(*days: str) -> pd.DataFrame:
    rows = _MINUTES[_MINUTES["session"].isin(days)]
    return rows.set_index("minute")[["open", "high", "low", "close", "volume"]].rename_axis(None)


@pytest.mark.parametrize(
    ("strategy", "direction", "warmup_days"),
    [
        (IntradayRsiConfig("intraday_rsi"), "both", ()),
        (IntradayRsiConfig("rsi_price_exit"), "long", ()),
        (IntradayRsiConfig("rsi_vwap_exit"), "both", ()),
        (_RSI_RULE, "both", ("2026-11-19",)),
        (_VWAP_RULE, "long", ("2026-11-18", "2026-11-19")),
    ],
)
def test_each_live_bar_decides_what_the_backtest_does(strategy, direction, warmup_days) -> None:
    today = _sessions(str(_TODAY))
    warmup = _sessions(*warmup_days) if warmup_days else None
    whole = today if warmup is None else _sessions(*warmup_days, str(_TODAY))
    backtest = target_weights(whole, strategy, direction)
    history = MinuteHistory(warmup, None, ())

    live = [
        minute_weights(
            make_policy(strategy=strategy, direction=direction),
            history,
            today.iloc[: bar + 1],
            _TODAY,
        )
        for bar in range(len(today))
    ]

    decided = backtest.loc[whole.index >= today.index[0]]
    assert [latest for _previous, latest in live] == decided.tolist()
    # Each bar also sees the weight of the bar before it, the session before's last for the first.
    before = backtest.shift(1, fill_value=0.0).loc[decided.index]
    assert [previous for previous, _latest in live] == before.tolist()
    live = [latest for _previous, latest in live]
    # The day trades, so the comparison covers entries and exits.
    assert len(set(live)) > 1


def test_the_replay_holds_nothing_until_the_strategy_first_changes_its_mind(monkeypatch) -> None:
    """Live opens a position only on the bar the strategy enters it, so neither does the replay."""
    bars = _sessions("2026-11-19", "2026-11-20")
    first = bars.index[390]
    # Long through the first session and into the second, out at 10:00, back in at 10:30.
    weights = pd.Series(1.0, index=bars.index)
    weights[first + pd.Timedelta(minutes=30) : first + pd.Timedelta(minutes=59)] = 0.0
    monkeypatch.setattr(deployment_targets, "_weights", lambda *_args: weights)
    monkeypatch.setattr(deployment_targets, "_warmup_sessions", lambda _strategy: 1)
    seen = {}

    def replay(_bars, targets, _policy, capital):
        seen["targets"] = targets.dropna()
        return capital

    monkeypatch.setattr(deployment_targets, "_replay", replay)
    minutes = SimpleNamespace(get_minute_bars=lambda *_args: bars)

    deployment_targets.minute_replay(
        None,
        minutes,
        make_policy(strategy=_RSI_RULE),
        date(2026, 11, 20),
        date(2026, 11, 20),
        10_000.0,
    )

    fills = seen["targets"]
    assert fills.tolist() == [0.0, 1.0]
    # Decided on the 10:30 bar, filled at the next open.
    assert fills.index.tolist() == [first, first + pd.Timedelta(minutes=61)]
