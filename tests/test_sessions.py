"""The US market's sessions and hours."""

from datetime import date, datetime

import pandas as pd
import pytest

from tragent.quant import sessions
from tragent.quant.sessions import (
    EASTERN,
    XNYS,
    latest_completed_us_market_session,
    minute_sessions,
    next_us_close,
    next_us_open,
    us_session,
)


def _at(monkeypatch: pytest.MonkeyPatch, moment: str) -> None:
    monkeypatch.setattr(sessions, "_now", lambda: pd.Timestamp(moment))


@pytest.mark.parametrize(
    ("now_utc", "expected"),
    [
        ("2026-09-17 16:06:51+00:00", date(2026, 9, 16)),
        ("2026-09-17 20:00:00+00:00", date(2026, 9, 17)),
        ("2026-09-19 12:00:00+00:00", date(2026, 9, 18)),
    ],
)
def test_the_latest_completed_session_is_the_last_one_that_has_closed(
    monkeypatch: pytest.MonkeyPatch, now_utc: str, expected: date
) -> None:
    _at(monkeypatch, now_utc)

    assert latest_completed_us_market_session() == expected


def test_minute_sessions_skip_the_session_still_open(monkeypatch: pytest.MonkeyPatch) -> None:
    _at(monkeypatch, "2024-07-03 16:00:00+00:00")

    found = minute_sessions(date(2024, 7, 3), 2)

    assert found.equals(XNYS.sessions_window(pd.Timestamp("2024-07-02"), -2))


def test_the_market_opens_and_closes_by_the_nyse_calendar() -> None:
    wednesday = datetime(2026, 11, 25, 12, tzinfo=EASTERN)
    assert next_us_close(wednesday) == datetime(2026, 11, 25, 16, tzinfo=EASTERN)
    # Thanksgiving is closed, and the next day closes early.
    assert next_us_open(wednesday) == datetime(2026, 11, 27, 9, 30, tzinfo=EASTERN)
    friday = datetime(2026, 11, 27, 12, tzinfo=EASTERN)
    assert next_us_close(friday) == datetime(2026, 11, 27, 13, tzinfo=EASTERN)


@pytest.mark.parametrize(
    ("moment", "session"),
    [
        ((2026, 12, 18, 3, 59), "overnight"),
        ((2026, 12, 18, 4, 0), "pre_market"),
        ((2026, 12, 18, 9, 30), "regular"),
        ((2026, 12, 18, 16, 0), "after_hours"),
        ((2026, 12, 18, 20, 0), "closed"),
        ((2026, 12, 19, 12, 0), "closed"),
        ((2026, 12, 20, 21, 0), "overnight"),
        # Christmas Eve closes at 13:00, its after-hours at 17:00, and Christmas is closed.
        ((2026, 12, 24, 16, 59), "after_hours"),
        ((2026, 12, 24, 21, 30), "closed"),
    ],
)
def test_the_extended_sessions_surround_each_nyse_session(moment, session) -> None:
    assert us_session(datetime(*moment, tzinfo=EASTERN)) == session
