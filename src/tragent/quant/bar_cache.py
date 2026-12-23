"""Daily and minute bars cached in PostgreSQL in front of their providers, shared by every user.

Research runs and deployments read daily bars through the cache, so Yahoo is asked only for
sessions nobody has fetched yet. A symbol's cache is one unbroken run of sessions: a request
reaching before it downloads only the missing head, one reaching past it only the missing tail.

Yahoo adjusts prices for dividends and splits as of the download, so each one rescales every
earlier bar. A head or tail download therefore overlaps a couple of weeks of cached sessions; if
their closes no longer match, the symbol's whole range is downloaded again and replaces the
cache. Only completed sessions are cached; dividends and splits pass through.

IBKR's minute bars are read through the cache, which downloads just the sessions it lacks, through
the requesting user's Gateway. IBKR adjusts them for splits only, so the cache keeps them that way
and scales them for dividends as it reads them; a split since the symbol's bars were stored replaces
them all.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from tragent.db import DatabasePool
from tragent.quant.market_data import (
    MarketDataDownloadError,
    MarketDataProvider,
    YFinanceProvider,
    adjust_for_dividends,
    regular_sessions,
)
from tragent.quant.models import STANDARD_COLUMNS
from tragent.quant.sessions import (
    bar_sessions,
    latest_completed_us_market_session,
    minute_sessions,
    us_market_date,
)

# Calendar days of cached sessions a head or tail download repeats, to see an adjustment.
_OVERLAP_DAYS = 14
# Yahoo's adjusted prices differ by up to about 1e-6 between requests over different ranges; a
# dividend moves them by at least 1e-4.
_TOLERANCE = 1e-5


@dataclass(frozen=True, slots=True)
class _Span:
    first_date: date
    first_bar: date
    last_bar: date


class CachedProvider:
    """A market-data provider that serves daily bars from the cache and fills its gaps."""

    def __init__(self, pool: DatabasePool) -> None:
        self._pool = pool
        self._source = YFinanceProvider()

    def get_daily_bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """Fill the cache's gaps in the request, then read it."""

        download = self._source.get_daily_bars
        horizon = min(end, latest_completed_us_market_session())
        if horizon < start:
            raise MarketDataDownloadError(f"No session of {symbol} from {start} has closed yet")
        span = _span(self._pool, symbol)
        if span is None:
            _save(self._pool, symbol, download(symbol, start, horizon), start, replace=True)
            return _read(self._pool, symbol, start, end)
        parts = []
        if start < span.first_date:
            parts.append(download(symbol, start, span.first_bar + timedelta(_OVERLAP_DAYS)))
        if horizon > span.last_bar:
            parts.append(download(symbol, span.last_bar - timedelta(_OVERLAP_DAYS), horizon))
        if parts:
            bars = pd.concat(parts)
            bars = bars[~bars.index.duplicated(keep="last")].sort_index()
            # Only the downloaded sessions are compared, which for a tail is the last few weeks.
            cached = _read(self._pool, symbol, bars.index[0].date(), bars.index[-1].date())
            if _adjusted_since(bars, cached):
                first, last = min(start, span.first_date), max(horizon, span.last_bar)
                _save(self._pool, symbol, download(symbol, first, last), first, replace=True)
            else:
                _save(self._pool, symbol, bars, min(start, span.first_date), replace=False)
        return _read(self._pool, symbol, start, end)

    def get_corporate_actions(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        return self._source.get_corporate_actions(symbol, start, end)


class CachedMinuteBars:
    """Minute bars of regular sessions from the cache, which downloads the sessions it lacks."""

    def __init__(
        self,
        pool: DatabasePool,
        # The raw bars of a symbol's consecutive completed sessions.
        download: Callable[[str, pd.DatetimeIndex], pd.DataFrame],
        actions: MarketDataProvider,
    ) -> None:
        self._pool = pool
        self._download = download
        self._actions = actions

    def get_minute_bars(self, symbol: str, cutoff_date: date, session_count: int) -> pd.DataFrame:
        sessions = minute_sessions(cutoff_date, session_count)
        first, last, today = sessions[0].date(), sessions[-1].date(), us_market_date()
        checked_on, cached = _minute_coverage(self._pool, symbol, first, last)
        since = first if checked_on is None else min(first, checked_on)
        actions = self._actions.get_corporate_actions(symbol, since, today)
        splits = actions.index[actions["split"] != 0].date
        # A split on the day of a download may or may not be in it.
        replace = checked_on is not None and bool((splits >= checked_on).any())
        missing = np.flatnonzero([replace or day.date() not in cached for day in sessions])
        # One download covers each run of sessions the cache lacks.
        runs = np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1)
        gaps = [sessions[run] for run in runs if len(run)]
        downloads = [regular_sessions(self._download(symbol, gap), gap) for gap in gaps]
        _save_minutes(self._pool, symbol, downloads, today, replace=replace)
        bars = _read_minutes(self._pool, symbol, first, last)
        dividends = actions.loc[pd.Timestamp(first) : pd.Timestamp(last), "dividend"]
        return adjust_for_dividends(bars, dividends)


def _minute_coverage(
    pool: DatabasePool, symbol: str, first: date, last: date
) -> tuple[date | None, set[date]]:
    """When the symbol's minute bars were last checked, and the sessions it holds in the range."""

    with pool.connection() as connection:
        row = connection.execute(
            "SELECT checked_on FROM minute_bar_coverage WHERE symbol = %s", (symbol,)
        ).fetchone()
        rows = connection.execute(
            """
            SELECT DISTINCT session FROM minute_bars
            WHERE symbol = %s AND session BETWEEN %s AND %s
            """,
            (symbol, first, last),
        ).fetchall()
    return (row["checked_on"] if row else None), {row["session"] for row in rows}


def _save_minutes(
    pool: DatabasePool,
    symbol: str,
    downloads: list[pd.DataFrame],
    checked_on: date,
    *,
    replace: bool,
) -> None:
    """Add downloaded sessions, or replace all of the symbol's, and note the day checked."""

    rows = [
        (symbol, session.date(), *values)
        for bars in downloads
        for session, values in zip(bar_sessions(bars), bars.itertuples(name=None), strict=True)
    ]
    with pool.connection() as connection, connection.transaction():
        if replace:
            connection.execute("DELETE FROM minute_bars WHERE symbol = %s", (symbol,))
        with connection.cursor() as cursor:
            # A study of the same symbol running beside this one may have stored them already.
            cursor.executemany(
                """
                INSERT INTO minute_bars
                    (symbol, session, minute, open, high, low, close, volume)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT DO NOTHING
                """,
                rows,
            )
        connection.execute(
            """
            INSERT INTO minute_bar_coverage (symbol, checked_on) VALUES (%s, %s)
            ON CONFLICT (symbol) DO UPDATE SET checked_on = EXCLUDED.checked_on
            """,
            (symbol, checked_on),
        )


def _read_minutes(pool: DatabasePool, symbol: str, first: date, last: date) -> pd.DataFrame:
    with pool.connection() as connection:
        rows = connection.execute(
            """
            SELECT minute, open, high, low, close, volume FROM minute_bars
            WHERE symbol = %s AND session BETWEEN %s AND %s
            ORDER BY minute
            """,
            (symbol, first, last),
        ).fetchall()
    bars = pd.DataFrame(rows, columns=["minute", *STANDARD_COLUMNS])
    return bars.set_index(pd.to_datetime(bars.pop("minute"), utc=True)).rename_axis(None)


def _adjusted_since(downloaded: pd.DataFrame, cached: pd.DataFrame) -> bool:
    """Whether the closes of the sessions both have differ, as a dividend or split makes them."""

    both = downloaded.index.intersection(cached.index)
    if both.empty:
        return True
    fresh = downloaded.loc[both, "close"].to_numpy(dtype=float)
    held = cached.loc[both, "close"].to_numpy(dtype=float)
    return not np.allclose(fresh, held, rtol=_TOLERANCE, atol=0)


def _span(pool: DatabasePool, symbol: str) -> _Span | None:
    with pool.connection() as connection:
        row = connection.execute(
            """
            SELECT c.first_date, min(b.session) AS first_bar, max(b.session) AS last_bar
            FROM daily_bar_coverage c JOIN daily_bars b USING (symbol)
            WHERE c.symbol = %s
            GROUP BY c.first_date
            """,
            (symbol,),
        ).fetchone()
    return _Span(**row) if row else None


def _read(pool: DatabasePool, symbol: str, start: date, end: date) -> pd.DataFrame:
    with pool.connection() as connection:
        rows = connection.execute(
            """
            SELECT session, open, high, low, close, volume FROM daily_bars
            WHERE symbol = %s AND session BETWEEN %s AND %s
            ORDER BY session
            """,
            (symbol, start, end),
        ).fetchall()
    bars = pd.DataFrame(rows, columns=["session", *STANDARD_COLUMNS])
    bars["session"] = pd.to_datetime(bars["session"])
    return bars.set_index("session").rename_axis(None)


def _save(
    pool: DatabasePool, symbol: str, bars: pd.DataFrame, first_date: date, *, replace: bool
) -> None:
    """Write a symbol's downloaded bars, replacing all of its cache or adding to it."""

    rows = [
        (symbol, session.date(), *values)
        for session, *values in bars.astype(float).itertuples(name=None)
    ]
    with pool.connection() as connection, connection.transaction():
        if replace:
            connection.execute("DELETE FROM daily_bars WHERE symbol = %s", (symbol,))
        with connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO daily_bars (symbol, session, open, high, low, close, volume)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (symbol, session) DO UPDATE SET
                    open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
                    close = EXCLUDED.close, volume = EXCLUDED.volume
                """,
                rows,
            )
        connection.execute(
            """
            INSERT INTO daily_bar_coverage (symbol, first_date) VALUES (%s, %s)
            ON CONFLICT (symbol) DO UPDATE
            SET first_date = LEAST(daily_bar_coverage.first_date, EXCLUDED.first_date)
            """,
            (symbol, first_date),
        )
