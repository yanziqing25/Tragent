"""Earnings releases and Fed rate decisions, and the bars a strategy holds nothing over.

A strategy that avoids an event holds no position from its last regular-hours order before the
event until the event has passed: from five minutes before the last close ahead of an earnings
release to the release, and from five minutes before a Fed decision at 2 p.m. ET to that day's
close. A minute strategy so goes flat during the session rather than after hours, and a daily one
sells at the last open before the event and may trade again at the first open after it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from typing import Literal

import httpx2
import numpy as np
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup
from edgar import Company, set_identity

from tragent.config import load_settings
from tragent.quant.models import EVENT_FLAT
from tragent.quant.sessions import EASTERN, XNYS, bar_sessions, is_minute

type EventKind = Literal["earnings", "fed_decision"]

_LEAD = timedelta(minutes=5)
_DECISION_TIME = time(14)
_CALENDAR = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
_HISTORY = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm"
# A scheduled meeting on the calendar page: its days, the last one the decision's.
_CALENDAR_DAYS = re.compile(r"^\d+(?:-(\d+))?\*?$")
# A scheduled meeting on a year's historical page, such as "April 30-May 1 Meeting - 2019".
_HISTORY_MEETING = re.compile(
    r"^([A-Z][a-z]+) (\d+)(?:-(?:([A-Z][a-z]+) )?(\d+))? Meeting - (\d{4})$"
)
# The 8-K item a company files its results under.
_RESULTS_ITEM = "2.02"


@dataclass(frozen=True, slots=True)
class EventWindow:
    """When a strategy that avoids this event holds nothing."""

    kind: EventKind
    start: datetime
    end: datetime


def event_windows(
    symbol: str, first: date, *, earnings: bool, fed_decisions: bool
) -> tuple[EventWindow, ...]:
    """The windows of the events from ``first`` on, including the next ones known."""

    windows: list[EventWindow] = []
    if earnings:
        windows += [
            EventWindow("earnings", _last_close_before(release) - _LEAD, release)
            for release in earnings_releases(symbol)
            if release.date() >= first
        ]
    if fed_decisions:
        for decision in fed_decision_days(first):
            announced = datetime.combine(decision, _DECISION_TIME, EASTERN)
            windows.append(
                EventWindow("fed_decision", announced - _LEAD, XNYS.session_close(decision))
            )
    return tuple(windows)


def with_events(bars: pd.DataFrame, windows: tuple[EventWindow, ...]) -> pd.DataFrame:
    """The bars with the ones a strategy must decide to hold nothing on.

    A bar's decision fills at the next bar's open, or at its close when it ends a minute session,
    and holds until the next decision fills; it is flat when that span reaches into a window.
    """
    fills = _fill_times(bars)
    flat = np.zeros(len(bars), dtype=bool)
    for window in windows:
        start, end = pd.Timestamp(window.start).value, pd.Timestamp(window.end).value
        flat |= (fills[:-1] <= end) & (fills[1:] > start)
    return bars.assign(**{EVENT_FLAT: flat})


def earnings_releases(symbol: str) -> tuple[datetime, ...]:
    """When the company released its results: each 8-K it filed them under, then the next
    release once the company has confirmed its date."""

    today = date.today()
    upcoming = next_earnings(symbol)
    return (*_filed_releases(symbol, today), *((upcoming,) if upcoming else ()))


def next_earnings(symbol: str) -> datetime | None:
    """The company's next earnings release once it has confirmed the date, else None."""

    hour = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    return _confirmed_release(symbol, hour)


def fed_decision_days(first: date) -> tuple[date, ...]:
    """The days the Fed announced or will announce a rate decision, from ``first`` on."""

    calendar = _calendar_decisions(date.today())
    years = range(first.year, max(calendar) + 1)
    days = (
        day
        for year in years
        for day in (calendar[year] if year in calendar else _historical_decisions(year))
    )
    return tuple(day for day in days if day >= first)


def _last_close_before(moment: datetime) -> datetime:
    session = XNYS.date_to_session(moment.astimezone(EASTERN).date(), direction="previous")
    if XNYS.session_close(session) > moment:
        session = XNYS.previous_session(session)
    return XNYS.session_close(session)


def _fill_times(bars: pd.DataFrame) -> np.ndarray:
    """When each bar's decision fills, then when the decision after the last one would."""

    sessions = bar_sessions(bars)
    if not is_minute(bars):
        schedule = XNYS.opens.loc[sessions[0] :]
        following = schedule.index.searchsorted(sessions, side="right")
        fills = schedule.iloc[[*following, following[-1] + 1]]
    else:
        ends = pd.DatetimeIndex(XNYS.closes.loc[sessions])
        within = bars.index[1:].where(sessions[1:] == sessions[:-1], ends[:-1])
        after = XNYS.session_open(XNYS.next_session(sessions[-1])) + timedelta(minutes=1)
        fills = [*within, ends[-1], after]
    return pd.DatetimeIndex(fills).as_unit("ns").asi8


@lru_cache(maxsize=64)
def _filed_releases(symbol: str, _day: date) -> tuple[datetime, ...]:
    set_identity(load_settings().sec_user_agent)
    filings = Company(symbol).get_filings(form="8-K", amendments=False)
    if filings is None:  # a company too new to have filed one
        return ()
    filings = filings.to_pandas()
    results = filings[filings["items"].fillna("").str.contains(_RESULTS_ITEM, regex=False)]
    return tuple(sorted(moment.to_pydatetime() for moment in results["acceptanceDateTime"]))


@lru_cache(maxsize=64)
def _confirmed_release(symbol: str, _hour: datetime) -> datetime | None:
    info = yf.Ticker(symbol).info
    stamp = info.get("earningsTimestampStart")
    if stamp is None or info.get("isEarningsDateEstimate", True):
        return None
    release = datetime.fromtimestamp(stamp, UTC)
    return release if release > datetime.now(UTC) else None


@lru_cache(maxsize=4)
def _calendar_decisions(_day: date) -> dict[int, tuple[date, ...]]:
    """The scheduled decisions of the years on the Fed's meeting calendar, which it revises."""

    page = BeautifulSoup(_get(_CALENDAR), "html.parser")
    years: dict[int, tuple[date, ...]] = {}
    for panel in page.select(".panel.panel-default"):
        year = int(panel.select_one(".panel-heading").get_text(strip=True)[:4])
        days = []
        for meeting in panel.select(".fomc-meeting"):
            month = meeting.select_one(".fomc-meeting__month").get_text(strip=True)
            found = _CALENDAR_DAYS.match(
                meeting.select_one(".fomc-meeting__date").get_text(strip=True)
            )
            if found:
                # A meeting across two months, such as "Apr/May" "30-1", decides in the second.
                last = month.split("/")[-1][:3]
                day = int(found.group(1) or found.group(0).rstrip("*"))
                days.append(datetime.strptime(f"{year} {last} {day}", "%Y %b %d").date())
        years[year] = tuple(sorted(days))
    return years


@lru_cache(maxsize=64)
def _historical_decisions(year: int) -> tuple[date, ...]:
    page = BeautifulSoup(_get(_HISTORY.format(year=year)), "html.parser")
    days = set()
    for heading in page.find_all("h5"):
        found = _HISTORY_MEETING.match(heading.get_text(" ", strip=True))
        if found:
            month, first_day, last_month, last_day, at = found.groups()
            day = last_day or first_day
            days.add(datetime.strptime(f"{at} {last_month or month} {day}", "%Y %B %d").date())
    return tuple(sorted(days))


def _get(url: str) -> str:
    response = httpx2.get(url, timeout=15.0, follow_redirects=True)
    response.raise_for_status()
    return response.text
