from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
from conftest import make_policy

from tragent.quant import events
from tragent.quant.events import EventWindow, event_windows, with_events
from tragent.quant.models import EVENT_FLAT, RuleConfig
from tragent.quant.sessions import XNYS
from tragent.quant.strategies import target_weights
from tragent.trading.deployment_targets import MinuteHistory, minute_weights

_EASTERN = "America/New_York"


def _minute_bars(first: str, last: str) -> pd.DataFrame:
    return pd.DataFrame({"open": 1.0, "close": 1.0}, index=XNYS.sessions_minutes(first, last))


def _flat_minutes(bars: pd.DataFrame) -> pd.DatetimeIndex:
    return bars.index[bars[EVENT_FLAT]].tz_convert(_EASTERN)


def _windows(monkeypatch, releases=(), decisions=()) -> tuple[EventWindow, ...]:
    monkeypatch.setattr(events, "earnings_releases", lambda _symbol: tuple(releases))
    monkeypatch.setattr(events, "fed_decision_days", lambda first: tuple(decisions))
    return event_windows(
        "MU", date(2026, 12, 1), earnings=bool(releases), fed_decisions=bool(decisions)
    )


def test_a_minute_strategy_is_flat_from_1355_to_the_close_of_a_fed_decision_day(monkeypatch):
    bars = _minute_bars("2026-12-08", "2026-12-10")

    flat = _flat_minutes(with_events(bars, _windows(monkeypatch, decisions=[date(2026, 12, 9)])))

    # The 13:54 bar's decision fills at 13:55, and the last bar's at the close.
    assert str(flat[0]) == "2026-12-09 13:54:00-05:00"
    assert str(flat[-1]) == "2026-12-09 15:59:00-05:00"
    assert len(flat) == 126


def test_a_minute_strategy_is_flat_from_1555_before_a_release_after_or_before_the_bell(
    monkeypatch,
):
    bars = _minute_bars("2026-12-16", "2026-12-18")
    after = datetime(2026, 12, 17, 21, 5, tzinfo=UTC)
    before = datetime(2026, 12, 18, 12, 30, tzinfo=UTC)

    for release, session in ((after, "2026-12-17"), (before, "2026-12-17")):
        marked = with_events(bars, _windows(monkeypatch, releases=[release]))
        flat = _flat_minutes(marked)
        assert str(flat[0]) == f"{session} 15:54:00-05:00"
        assert str(flat[-1]) == f"{session} 15:59:00-05:00"


def test_a_daily_strategy_sells_at_the_last_open_before_an_event(monkeypatch):
    sessions = XNYS.sessions_in_range("2026-12-01", "2026-12-18")
    bars = pd.DataFrame({"open": 1.0, "close": 1.0}, index=sessions)
    windows = _windows(
        monkeypatch,
        releases=[datetime(2026, 12, 17, 21, 5, tzinfo=UTC)],
        decisions=[date(2026, 12, 9)],
    )

    marked = with_events(bars, windows)

    # The decisions of these closes fill at the opens of the decision day and the release day.
    assert [str(day.date()) for day in marked.index[marked[EVENT_FLAT]]] == [
        "2026-12-08",
        "2026-12-16",
    ]


def test_a_rule_enters_again_only_on_a_fresh_entry_after_an_event():
    rule = RuleConfig(
        name="Above 1",
        long_entry={"op": "gt", "args": ["close", 1.0]},
        long_exit={"op": "lt", "args": ["close", 1.0]},
    )
    close = [2.0, 2.0, 2.0, 2.0, 2.0, 0.5, 2.0, 2.0]
    flat = [False, False, True, False, False, False, False, False]
    bars = pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
        index=pd.date_range("2026-12-01", periods=len(close)),
    ).assign(**{EVENT_FLAT: flat})

    weights = target_weights(bars, rule, "long")

    np.testing.assert_array_equal(weights, [1, 1, 0, 0, 0, 0, 1, 1])


def test_the_fed_calendar_reads_each_scheduled_decision(monkeypatch):
    page = """
    <div class="panel panel-default"><div class="panel-heading"><h4>2024 FOMC Meetings</h4></div>
      <div class="fomc-meeting"><div class="fomc-meeting__month">Apr/May</div>
        <div class="fomc-meeting__date">30-1</div></div>
      <div class="fomc-meeting"><div class="fomc-meeting__month">June</div>
        <div class="fomc-meeting__date">11-12*</div></div>
      <div class="fomc-meeting"><div class="fomc-meeting__month">August</div>
        <div class="fomc-meeting__date">22 (notation vote)</div></div>
    </div>"""
    history = """<h5>March 15 (unscheduled) Meeting - 2020</h5><h5>March 17-18 (cancelled) Meeting -
    2020</h5><h5>January 28-29 Meeting - 2020</h5><h5>April 29 Conference Call - 2020</h5>"""
    pages = {events._CALENDAR: page, events._HISTORY.format(year=2020): history}
    monkeypatch.setattr(events, "_get", lambda url: pages.get(url, ""))
    events._calendar_decisions.cache_clear()
    events._historical_decisions.cache_clear()

    assert events.fed_decision_days(date(2020, 1, 1)) == (
        date(2020, 1, 29),
        date(2024, 5, 1),
        date(2024, 6, 12),
    )


def test_a_minute_deployment_goes_flat_only_for_the_events_its_policy_avoids(monkeypatch):
    rule = RuleConfig(
        name="Up bar",
        long_entry={"op": "gt", "args": ["close", "open"]},
        long_exit={"op": "lt", "args": ["close", "open"]},
    )
    history = MinuteHistory(None, None, _windows(monkeypatch, decisions=[date(2026, 12, 9)]))
    minutes = XNYS.session_minutes("2026-12-09")
    today = pd.DataFrame(
        {"open": 1.0, "high": 2.0, "low": 1.0, "close": 2.0, "volume": 1.0},
        index=minutes[minutes <= pd.Timestamp("2026-12-09 13:55", tz=_EASTERN)],
    )

    for avoids, weight in ((True, 0.0), (False, 1.0)):
        policy = make_policy(symbol="MU", strategy=rule, avoid_fed_decisions=avoids)
        assert minute_weights(policy, history, today, date(2026, 12, 9))[1] == weight
