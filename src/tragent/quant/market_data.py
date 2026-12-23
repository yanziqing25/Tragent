"""Daily bars from Yahoo and minute bars from an IB Gateway or Alpaca, in the shape research and
trading read."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import date, timedelta
from itertools import batched
from typing import Protocol

import numpy as np
import pandas as pd
import yfinance as yf
from alpaca.common.exceptions import APIError
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from ib_async import IB, BarData, util

from tragent import ibkr
from tragent.quant.models import (
    STANDARD_COLUMNS,
    AlignedMarketData,
    DataWarning,
    MarketData,
)
from tragent.quant.sessions import XNYS, bar_sessions, minute_sessions

# IBKR answers a month of minute bars in one request within a few seconds.
_SESSIONS_PER_REQUEST = 20


class MarketDataDownloadError(Exception):
    """A provider did not serve the bars this time."""


class MarketDataProvider(Protocol):
    """Daily bars and corporate actions: from Yahoo, or from the cache in front of it."""

    def get_daily_bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """The symbol's adjusted bars of the sessions from ``start`` through ``end``."""

    def get_corporate_actions(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """The symbol's ``dividend`` per share and ``split`` ratio on the ex-dates in the range."""


class MinuteBarsProvider(Protocol):
    """Minute bars of regular sessions: IBKR's through the cache, or Alpaca's."""

    def get_minute_bars(self, symbol: str, cutoff_date: date, session_count: int) -> pd.DataFrame:
        """The symbol's adjusted bars of the last sessions through ``cutoff_date``."""


class YFinanceProvider:
    """Adjusted daily bars, dividends and splits from Yahoo."""

    def get_daily_bars(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        bars = _download_days(symbol, start, end)
        return bars.rename(columns=str.lower)[list(STANDARD_COLUMNS)]

    def get_corporate_actions(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        bars = _download_days(symbol, start, end, actions=True)
        actions = bars[["Dividends", "Stock Splits"]].set_axis(["dividend", "split"], axis=1)
        return actions[(actions != 0).any(axis=1)]


def _download_days(symbol: str, start: date, end: date, *, actions: bool = False) -> pd.DataFrame:
    bars = yf.download(
        tickers=yahoo_symbol(symbol),
        start=start.isoformat(),
        end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=True,
        actions=actions,
        threads=False,
        progress=False,
        multi_level_index=False,
    )
    # yfinance logs why a download failed, and answers it with no bars.
    if bars.empty:
        raise MarketDataDownloadError(f"Yahoo did not serve {symbol} from {start} to {end}")
    return bars


def yahoo_symbol(symbol: str) -> str:
    """Yahoo writes a share class after a hyphen: BRK.B is its BRK-B."""

    return symbol.replace(".", "-")


def download_minutes(
    address: tuple[str, int], symbol: str, sessions: pd.DatetimeIndex
) -> pd.DataFrame:
    """``request_minutes`` over a connection of its own to the IB Gateway at an address."""

    async def download() -> pd.DataFrame:
        with await ibkr.connect(*address) as ib:
            return await request_minutes(ib, symbol, sessions)

    try:
        return asyncio.run(download())
    except OSError as error:
        raise MarketDataDownloadError(f"The IB Gateway did not serve {symbol}") from error


async def request_minutes(ib: IB, symbol: str, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Split-adjusted minute bars of these consecutive completed sessions.

    Bars of past sessions need no market-data subscription: without one IBKR serves them only
    about 15 minutes late.
    """

    frames = []
    for chunk in batched(sessions, _SESSIONS_PER_REQUEST):
        bars = await ib.reqHistoricalDataAsync(
            ibkr.stock(symbol),
            endDateTime=XNYS.session_close(chunk[-1]).to_pydatetime(),
            # IBKR counts a duration's days in sessions.
            durationStr=f"{len(chunk)} D",
            barSizeSetting="1 min",
            whatToShow="TRADES",
            useRTH=True,
            formatDate=2,
        )
        if not bars:
            raise MarketDataDownloadError(f"IBKR has no minute bars of {symbol}")
        frames.append(minute_frame(bars))
    return pd.concat(frames)


class AlpacaMinuteBars:
    """Adjusted minute bars from Alpaca, whose free key reads all exchanges 15 minutes late."""

    def __init__(self, api_key: str, secret_key: str) -> None:
        self._client = StockHistoricalDataClient(api_key, secret_key)

    def get_minute_bars(self, symbol: str, cutoff_date: date, session_count: int) -> pd.DataFrame:
        sessions = minute_sessions(cutoff_date, session_count)
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Minute,
            start=XNYS.session_open(sessions[0]),
            end=XNYS.session_close(sessions[-1]),
            adjustment=Adjustment.ALL,
            feed=DataFeed.SIP,
        )
        try:
            bars = self._client.get_stock_bars(request).df
        except (APIError, OSError) as error:
            raise MarketDataDownloadError(f"Alpaca did not serve {symbol}") from error
        if bars.empty:
            raise MarketDataDownloadError(f"Alpaca has no minute bars of {symbol}")
        return regular_sessions(_fill_quiet_minutes(bars.loc[symbol], sessions), sessions)


def _fill_quiet_minutes(bars: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Repeat the last close through the minutes without a trade, as IBKR's bars do."""

    minutes = XNYS.sessions_minutes(sessions[0], sessions[-1])
    bars = bars[list(STANDARD_COLUMNS)].astype(float).reindex(minutes)
    prices = dict.fromkeys(("open", "high", "low", "close"), bars["close"].ffill())
    return bars.fillna(prices | {"volume": 0.0}).dropna()


def minute_frame(bars: Sequence[BarData]) -> pd.DataFrame:
    """IBKR bars as the numeric, minute-indexed frame used by research and trading."""
    return util.pandasDf(bars, labels=["date", *STANDARD_COLUMNS]).set_index("date").astype(float)


def regular_sessions(bars: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """The minute bars of exactly these consecutive sessions, each of which must run from its open
    to its close."""

    bars = bars[bars.index.isin(XNYS.sessions_minutes(sessions[0], sessions[-1]))]
    ends = pd.concat([XNYS.first_minutes[sessions], XNYS.last_minutes[sessions]])
    incomplete = ends[~ends.isin(bars.index)]
    if len(incomplete):
        raise ValueError(f"the regular session of {incomplete.index[0].date()} is incomplete")
    return bars


def adjust_for_dividends(bars: pd.DataFrame, dividends: pd.Series) -> pd.DataFrame:
    """Scale the prices before each ex-date by the share of the previous close the dividend
    took, as Yahoo adjusts daily bars, so a position held across it earns the dividend."""

    sessions = bar_sessions(bars)
    closes = bars["close"].to_numpy()
    factor = np.ones(len(bars))
    for ex_date, dividend in dividends[dividends > 0].items():
        before = sessions < ex_date
        # An ex-date on the first session has no earlier bar to adjust.
        if before.any():
            factor[before] *= 1 - dividend / closes[before][-1]
    prices = ("open", "high", "low", "close")
    return bars.assign(**{name: bars[name] * factor for name in prices})


def minute_study(symbol: str, bars: pd.DataFrame, training_sessions: int) -> AlignedMarketData:
    """A stock's minute bars, which train on their first sessions and test on the rest."""

    sessions = bar_sessions(bars)
    missing = XNYS.sessions_minutes_count(sessions[0], sessions[-1]) - len(bars)
    warning = DataWarning("minute_bars_missing", symbol=symbol, count=missing)
    return AlignedMarketData(
        asset=MarketData(symbol, bars),
        training_sessions=training_sessions,
        warnings=(warning,) if missing else (),
    )


def daily_study(asset: MarketData, benchmark: MarketData | None) -> AlignedMarketData:
    """A stock's daily bars, and its benchmark's over the trading days both have."""

    if benchmark is None:
        return AlignedMarketData(asset)
    common = asset.bars.index.intersection(benchmark.bars.index)
    warnings = [
        DataWarning("alignment_removed", symbol=market.symbol, count=removed)
        for market in (asset, benchmark)
        if (removed := len(market.bars) - len(common))
    ]
    if asset.symbol == benchmark.symbol:
        warnings.append(DataWarning("same_asset_and_benchmark", symbol=asset.symbol))
    return AlignedMarketData(
        asset=MarketData(asset.symbol, asset.bars.loc[common]),
        benchmark=MarketData(benchmark.symbol, benchmark.bars.loc[common]),
        warnings=tuple(warnings),
    )
