from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import pytest

from tragent.quant import bar_cache, sessions
from tragent.quant.bar_cache import CachedMinuteBars, CachedProvider
from tragent.quant.market_data import MarketDataDownloadError
from tragent.quant.sessions import XNYS, bar_sessions

LATEST = date(2024, 6, 28)


class _Yahoo:
    """Adjusted daily bars of a few symbols on weekdays; records each request."""

    def __init__(self) -> None:
        days = pd.bdate_range("2018-01-01", "2024-12-31")
        self.closes = {
            symbol: pd.Series(np.linspace(base, base * 2, len(days)), index=days)
            for symbol, base in {"AAPL": 100.0, "MSFT": 200.0}.items()
        }
        self.requests: list[tuple[str, date, date]] = []
        self.throttled: set[str] = set()

    def pay_dividend(self, symbol: str, ex_date: str, ratio: float) -> None:
        """Rescale the bars before the ex-date, as Yahoo's adjustment does."""
        closes = self.closes[symbol]
        self.closes[symbol] = closes.where(closes.index >= pd.Timestamp(ex_date), closes * ratio)

    def get_daily_bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        self.requests.append((symbol, start, end))
        if symbol in self.throttled:
            raise MarketDataDownloadError(symbol)
        close = self.closes[symbol].loc[pd.Timestamp(start) : pd.Timestamp(end)]
        return pd.DataFrame(
            {"open": close, "high": close, "low": close, "close": close, "volume": 1e6}
        )


@pytest.fixture
def yahoo(monkeypatch: pytest.MonkeyPatch) -> _Yahoo:
    """A cache held in memory in front of a fake Yahoo, with LATEST the last completed session."""

    bars: dict[str, pd.DataFrame] = {}
    first_dates: dict[str, date] = {}

    def span(_pool: object, name: str) -> bar_cache._Span | None:
        if name not in bars:
            return None
        return bar_cache._Span(
            first_dates[name], bars[name].index[0].date(), bars[name].index[-1].date()
        )

    def read(_pool: object, name: str, start: date, end: date) -> pd.DataFrame:
        return bars[name].loc[pd.Timestamp(start) : pd.Timestamp(end)]

    def save(_pool: object, name: str, new: pd.DataFrame, first: date, *, replace: bool) -> None:
        kept = None if replace or name not in bars else bars[name].drop(new.index, errors="ignore")
        bars[name] = pd.concat([kept, new]).sort_index()
        first_dates[name] = min(first, first_dates.get(name, first))

    monkeypatch.setattr(bar_cache, "_span", span)
    monkeypatch.setattr(bar_cache, "_read", read)
    monkeypatch.setattr(bar_cache, "_save", save)
    monkeypatch.setattr(bar_cache, "latest_completed_us_market_session", lambda: LATEST)
    source = _Yahoo()
    monkeypatch.setattr(bar_cache, "YFinanceProvider", lambda: source)
    return source


def test_a_longer_request_downloads_only_what_the_cache_lacks(yahoo: _Yahoo) -> None:
    cache = CachedProvider(None)  # type: ignore[arg-type]

    three_years = cache.get_daily_bars("AAPL", date(2021, 6, 1), date(2024, 6, 28))
    again = cache.get_daily_bars("AAPL", date(2022, 1, 1), date(2023, 1, 1))
    five_years = cache.get_daily_bars("AAPL", date(2019, 6, 1), date(2024, 6, 28))

    assert yahoo.requests == [
        ("AAPL", date(2021, 6, 1), date(2024, 6, 28)),
        ("AAPL", date(2019, 6, 1), date(2021, 6, 15)),
    ]
    expected = yahoo.closes["AAPL"].loc["2019-06-01":"2024-06-28"]
    pd.testing.assert_series_equal(
        five_years["close"], expected, check_names=False, check_freq=False
    )
    assert three_years.index[0] == pd.Timestamp("2021-06-01")
    assert again.index[0] == pd.Timestamp("2022-01-03")


def test_the_next_session_downloads_only_a_short_tail(
    yahoo: _Yahoo, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = CachedProvider(None)  # type: ignore[arg-type]
    cache.get_daily_bars("MSFT", date(2023, 1, 1), LATEST)
    monkeypatch.setattr(bar_cache, "latest_completed_us_market_session", lambda: date(2024, 7, 1))

    found = cache.get_daily_bars("MSFT", date(2023, 1, 1), date(2024, 7, 1))

    assert yahoo.requests[1:] == [("MSFT", date(2024, 6, 14), date(2024, 7, 1))]
    assert found.index[-1] == pd.Timestamp("2024-07-01")


def test_a_dividend_since_the_download_replaces_the_whole_range(
    yahoo: _Yahoo, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = CachedProvider(None)  # type: ignore[arg-type]
    cache.get_daily_bars("AAPL", date(2023, 1, 1), LATEST)
    yahoo.pay_dividend("AAPL", "2024-07-01", 0.99)
    monkeypatch.setattr(bar_cache, "latest_completed_us_market_session", lambda: date(2024, 7, 1))

    bars = cache.get_daily_bars("AAPL", date(2023, 1, 1), date(2024, 7, 1))

    assert yahoo.requests[1:] == [
        ("AAPL", date(2024, 6, 14), date(2024, 7, 1)),
        ("AAPL", date(2023, 1, 1), date(2024, 7, 1)),
    ]
    expected = yahoo.closes["AAPL"].loc["2023-01-01":"2024-07-01"]
    pd.testing.assert_series_equal(bars["close"], expected, check_names=False, check_freq=False)


def test_only_completed_sessions_are_asked_for(yahoo: _Yahoo) -> None:
    cache = CachedProvider(None)  # type: ignore[arg-type]

    bars = cache.get_daily_bars("AAPL", date(2024, 1, 1), date(2024, 12, 31))
    cache.get_daily_bars("AAPL", date(2024, 1, 1), date(2024, 12, 31))

    assert yahoo.requests == [("AAPL", date(2024, 1, 1), LATEST)]
    assert bars.index[-1] == pd.Timestamp(LATEST)


def test_a_symbol_that_did_not_download_is_not_cached(yahoo: _Yahoo) -> None:
    cache = CachedProvider(None)  # type: ignore[arg-type]
    yahoo.throttled = {"MSFT"}

    with pytest.raises(MarketDataDownloadError):
        cache.get_daily_bars("MSFT", date(2024, 1, 1), LATEST)
    yahoo.throttled = set()
    later = cache.get_daily_bars("MSFT", date(2024, 1, 1), LATEST)

    assert yahoo.requests[-1] == ("MSFT", date(2024, 1, 1), LATEST)
    assert later.index[-1] == pd.Timestamp(LATEST)


class _Ibkr:
    """IBKR's split-adjusted minute bars, all closing at 100.5 until ``scale`` changes."""

    def __init__(self) -> None:
        self.downloads: list[tuple[str, str]] = []
        self.scale = 1.0

    def download(self, _symbol: str, days: pd.DatetimeIndex) -> pd.DataFrame:
        self.downloads.append((str(days[0].date()), str(days[-1].date())))
        price = 100.5 * self.scale
        return pd.DataFrame(
            {"open": price, "high": price, "low": price, "close": price, "volume": 1e3},
            index=XNYS.sessions_minutes(days[0], days[-1]),
        )


class _Actions:
    """Yahoo's dividends and splits by ex-date."""

    def __init__(self) -> None:
        self.days: dict[str, tuple[float, float]] = {}

    def get_corporate_actions(self, _symbol: str, start: date, end: date) -> pd.DataFrame:
        days = {
            day: kept for day, kept in self.days.items() if start <= date.fromisoformat(day) <= end
        }
        return pd.DataFrame(
            list(days.values()), index=pd.DatetimeIndex(list(days)), columns=["dividend", "split"]
        )


@dataclass
class _Minutes:
    cache: CachedMinuteBars
    ibkr: _Ibkr
    actions: _Actions
    stored: dict[str, pd.DataFrame]
    clock: list[str]


@pytest.fixture
def minutes(monkeypatch: pytest.MonkeyPatch) -> _Minutes:
    """A minute cache held in memory in front of a fake IBKR and Yahoo, read late on 2024-07-26."""

    stored: dict[str, pd.DataFrame] = {}
    checked: dict[str, date] = {}
    clock = ["2024-07-27 00:00:00+00:00"]

    def coverage(_pool: object, name: str, first: date, last: date):
        frame = stored.get(name)
        held = set() if frame is None else {d for d in frame["session"] if first <= d <= last}
        return checked.get(name), held

    def save(_pool: object, name: str, downloads: list[pd.DataFrame], on: date, *, replace: bool):
        frames = [] if replace or name not in stored else [stored[name]]
        frames += [bars.assign(session=bar_sessions(bars).date) for bars in downloads]
        stored[name] = pd.concat(frames).sort_index()
        checked[name] = on

    def read(_pool: object, name: str, first: date, last: date) -> pd.DataFrame:
        frame = stored[name]
        return frame.loc[(frame["session"] >= first) & (frame["session"] <= last)].drop(
            columns="session"
        )

    monkeypatch.setattr(bar_cache, "_minute_coverage", coverage)
    monkeypatch.setattr(bar_cache, "_save_minutes", save)
    monkeypatch.setattr(bar_cache, "_read_minutes", read)
    monkeypatch.setattr(sessions, "_now", lambda: pd.Timestamp(clock[0]))
    ibkr, actions = _Ibkr(), _Actions()
    cache = CachedMinuteBars(None, ibkr.download, actions)  # type: ignore[arg-type]
    return _Minutes(cache, ibkr, actions, stored, clock)


def test_a_minute_request_downloads_only_the_sessions_the_cache_lacks(minutes: _Minutes) -> None:
    minutes.cache.get_minute_bars("AAPL", date(2024, 7, 19), 5)
    wider = minutes.cache.get_minute_bars("AAPL", date(2024, 7, 26), 12)
    minutes.cache.get_minute_bars("AAPL", date(2024, 7, 24), 8)

    assert minutes.ibkr.downloads == [
        ("2024-07-15", "2024-07-19"),
        ("2024-07-11", "2024-07-12"),
        ("2024-07-22", "2024-07-26"),
    ]
    assert (
        bar_sessions(wider).unique().equals(XNYS.sessions_window(pd.Timestamp("2024-07-26"), -12))
    )
    assert len(wider) == 12 * 390
    assert wider.index.is_monotonic_increasing


def test_a_split_since_the_last_check_replaces_the_symbols_minute_bars(
    minutes: _Minutes,
) -> None:
    minutes.cache.get_minute_bars("AAPL", date(2024, 7, 26), 10)
    minutes.clock[0] = "2024-08-03 00:00:00+00:00"
    minutes.actions.days["2024-08-01"] = (0.0, 2.0)
    minutes.ibkr.scale = 0.5

    again = minutes.cache.get_minute_bars("AAPL", date(2024, 7, 19), 5)

    assert minutes.ibkr.downloads[-1] == ("2024-07-15", "2024-07-19")
    assert (again["close"] == 50.25).all()
    assert sorted({str(day) for day in minutes.stored["AAPL"]["session"]})[-1] == "2024-07-19"


def test_cached_minute_bars_are_read_adjusted_for_dividends(minutes: _Minutes) -> None:
    # 1.005 is 1% of the 100.5 close before the ex-date.
    minutes.actions.days["2024-07-17"] = (1.005, 0.0)

    bars = minutes.cache.get_minute_bars("AAPL", date(2024, 7, 19), 5)

    # The sessions run from 2024-07-15 through 2024-07-19.
    closes = bars["close"].groupby(bar_sessions(bars)).first()
    assert closes.tolist() == pytest.approx([99.495, 99.495, 100.5, 100.5, 100.5])
    assert (minutes.stored["AAPL"]["close"] == 100.5).all()
