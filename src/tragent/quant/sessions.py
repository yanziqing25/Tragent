"""The sessions and hours of the US stock market, by the New York Stock Exchange's calendar."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd

XNYS = xcals.get_calendar("XNYS")
EASTERN = ZoneInfo("America/New_York")

USSession = Literal["regular", "pre_market", "after_hours", "overnight", "closed"]

_PRE_MARKET_FROM = pd.Timedelta(hours=4)
_AFTER_HOURS_FOR = pd.Timedelta(hours=4)
_OVERNIGHT_FROM = pd.Timedelta(hours=21)


def is_minute(bars: pd.DataFrame) -> bool:
    """Whether bars are minute bars, indexed by UTC minute; daily bars are indexed by session."""

    return bars.index.tz is not None


def bar_sessions(bars: pd.DataFrame) -> pd.DatetimeIndex:
    """The session each bar belongs to."""

    index = bars.index
    return XNYS.minutes_to_sessions(index.as_unit("ns")) if is_minute(bars) else index


def us_market_date() -> date:
    """Today in New York."""

    return _now().tz_convert(EASTERN).date()


def latest_completed_us_market_session() -> date:
    """The most recent session whose regular close has passed."""

    return XNYS.minute_to_past_session(_now().floor("min")).date()


def minute_sessions(cutoff_date: date, session_count: int) -> pd.DatetimeIndex:
    """The last ``session_count`` sessions through ``cutoff_date`` that have closed."""

    last = min(cutoff_date, latest_completed_us_market_session())
    return XNYS.sessions_window(XNYS.date_to_session(last, direction="previous"), -session_count)


def us_session(now: datetime) -> USSession:
    """The US stock session at ``now``: the extended sessions surround each XNYS session.

    Pre-market runs from 04:00 ET to the open and after-hours for four hours past the close; the
    overnight session runs from 21:00 ET the evening before a session to 04:00 ET.
    """

    moment = pd.Timestamp(now).tz_convert(EASTERN)
    midnight = moment.normalize()
    today = midnight.tz_localize(None)
    if XNYS.is_session(today):
        close = XNYS.session_close(today)
        if XNYS.session_open(today) <= moment < close:
            return "regular"
        if midnight + _PRE_MARKET_FROM <= moment < XNYS.session_open(today):
            return "pre_market"
        if close <= moment < close + _AFTER_HOURS_FOR:
            return "after_hours"
        if moment < midnight + _PRE_MARKET_FROM:
            return "overnight"
    if moment >= midnight + _OVERNIGHT_FROM and XNYS.is_session(today + pd.Timedelta(days=1)):
        return "overnight"
    return "closed"


def next_us_open(now: datetime) -> datetime:
    """When the next XNYS session opens after ``now``."""

    return XNYS.next_open(pd.Timestamp(now).tz_convert("UTC").floor("min")).to_pydatetime()


def next_us_close(now: datetime) -> datetime:
    """When the XNYS session at ``now``, or else the next one, closes."""

    return XNYS.next_close(pd.Timestamp(now).tz_convert("UTC").floor("min")).to_pydatetime()


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")
