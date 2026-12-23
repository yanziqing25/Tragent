"""Daily bars from Yahoo, minute bars from an IB Gateway or Alpaca, and a study's data out of them."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import pytest
from alpaca.common.exceptions import APIError
from alpaca.data.models import BarSet
from alpaca.data.requests import StockBarsRequest
from ib_async import BarData

from tragent import ibkr
from tragent.quant import market_data
from tragent.quant.market_data import (
    AlpacaMinuteBars,
    MarketDataDownloadError,
    YFinanceProvider,
    adjust_for_dividends,
    daily_study,
    download_minutes,
    minute_study,
    regular_sessions,
)
from tragent.quant.models import DataWarning, MarketData
from tragent.quant.sessions import XNYS, bar_sessions


def _yahoo_bars(*dates: str, **columns: list[float]) -> pd.DataFrame:
    """Bars as yfinance returns them."""

    prices = {name: 100.0 for name in ("Close", "High", "Low", "Open")}
    return pd.DataFrame(prices | {"Volume": 1_000} | columns, index=pd.DatetimeIndex(dates))


def _yahoo(monkeypatch: pytest.MonkeyPatch, bars: pd.DataFrame) -> list[dict[str, Any]]:
    """A Yahoo that serves these bars, and the downloads asked of it."""

    asked: list[dict[str, Any]] = []

    def download(**request: Any) -> pd.DataFrame:
        asked.append(request)
        return bars

    monkeypatch.setattr(market_data.yf, "download", download)
    return asked


def test_daily_bars_run_through_the_end_date_in_the_standard_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _yahoo(monkeypatch, _yahoo_bars("2024-01-02", "2024-01-03"))

    bars = YFinanceProvider().get_daily_bars("BRK.B", date(2024, 1, 1), date(2024, 1, 3))

    assert (asked[0]["tickers"], asked[0]["start"], asked[0]["end"]) == (
        "BRK-B",
        "2024-01-01",
        "2024-01-04",
    )
    assert asked[0]["auto_adjust"] is True
    assert list(bars.columns) == ["open", "high", "low", "close", "volume"]
    assert bars.index.equals(pd.DatetimeIndex(["2024-01-02", "2024-01-03"]))


def test_corporate_actions_are_the_days_with_a_dividend_or_a_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bars = _yahoo_bars(
        *("2024-06-07", "2024-06-10", "2024-06-11"),
        **{"Dividends": [0.0, 0.0, 0.01], "Stock Splits": [0.0, 10.0, 0.0]},
    )
    asked = _yahoo(monkeypatch, bars)

    found = YFinanceProvider().get_corporate_actions("NVDA", date(2024, 6, 1), date(2024, 6, 30))

    assert found.to_dict("index") == {
        pd.Timestamp("2024-06-10"): {"dividend": 0.0, "split": 10.0},
        pd.Timestamp("2024-06-11"): {"dividend": 0.01, "split": 0.0},
    }
    assert asked[0]["actions"] is True


def test_no_bars_from_yahoo_are_a_failed_download(monkeypatch: pytest.MonkeyPatch) -> None:
    _yahoo(monkeypatch, _yahoo_bars())

    with pytest.raises(MarketDataDownloadError, match="AAPL"):
        YFinanceProvider().get_daily_bars("AAPL", date(2024, 1, 1), date(2024, 1, 31))


class FakeGateway:
    """An IB Gateway that answers a historical request with each regular minute it covers."""

    def __init__(self, *, refuse: bool = False, answer: bool = True, cut: str | None = None):
        self.refuse = refuse
        self.answer = answer
        self.cut = pd.Timestamp(cut) if cut else None
        self.connections: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []

    def __call__(self) -> FakeGateway:
        return self

    def __enter__(self) -> FakeGateway:
        return self

    def __exit__(self, *_exc: object) -> None:
        pass

    async def connectAsync(self, *args: Any, **kwargs: Any) -> FakeGateway:
        if self.refuse:
            raise ConnectionRefusedError
        self.connections.append(kwargs)
        return self

    async def reqHistoricalDataAsync(self, contract: Any, **kwargs: Any) -> list[BarData]:
        self.requests.append(kwargs)
        if not self.answer:
            return []
        end = pd.Timestamp(kwargs["endDateTime"])
        # IBKR counts a duration's days in sessions.
        sessions = _sessions_through(str(end.date()), int(kwargs["durationStr"].split()[0]))
        return [
            BarData(
                date=minute.to_pydatetime(),
                open=100.0,
                high=101.0,
                low=99.0,
                close=100.5,
                volume=1_000.0,
            )
            for session in sessions
            for minute in XNYS.session_minutes(session)
            if self.cut is None or minute < self.cut
        ]


def _sessions_through(last: str, count: int) -> pd.DatetimeIndex:
    return XNYS.sessions_window(pd.Timestamp(last), -count)


def _minute_bars(
    monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway, last: str, count: int
) -> pd.DataFrame:
    """AAPL's minute bars of the sessions through ``last``, as the cache downloads them."""

    monkeypatch.setattr(ibkr, "IB", gateway)
    sessions = _sessions_through(last, count)
    return regular_sessions(download_minutes(("127.0.0.1", 4101), "AAPL", sessions), sessions)


def test_ibkr_minute_bars_come_twenty_sessions_a_request(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = FakeGateway()

    bars = _minute_bars(monkeypatch, gateway, "2024-07-26", 45)

    assert [(r["endDateTime"].isoformat(), r["durationStr"]) for r in gateway.requests] == [
        ("2024-06-20T20:00:00+00:00", "20 D"),
        ("2024-07-19T20:00:00+00:00", "20 D"),
        ("2024-07-26T20:00:00+00:00", "5 D"),
    ]
    assert {(r["barSizeSetting"], r["whatToShow"], r["useRTH"]) for r in gateway.requests} == {
        ("1 min", "TRADES", True)
    }
    assert gateway.connections[0]["readonly"] is True
    assert gateway.connections[0]["clientId"] > 1
    assert bar_sessions(bars).unique().equals(_sessions_through("2024-07-26", 45))
    # 2024-07-03 closes at 13:00.
    assert len(bars) == 44 * 390 + 210
    assert bars.index.is_monotonic_increasing
    assert str(bars.index.tz) == "UTC"


@pytest.mark.parametrize("gateway", [FakeGateway(refuse=True), FakeGateway(answer=False)])
def test_minute_bars_ibkr_did_not_serve_are_a_failed_download(
    monkeypatch: pytest.MonkeyPatch, gateway: FakeGateway
) -> None:
    with pytest.raises(MarketDataDownloadError, match="AAPL"):
        _minute_bars(monkeypatch, gateway, "2024-07-03", 2)


def test_a_session_cut_short_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = FakeGateway(cut="2024-07-02 19:00:00+00:00")

    with pytest.raises(ValueError, match="2024-07-02 is incomplete"):
        _minute_bars(monkeypatch, gateway, "2024-07-02", 2)


def _alpaca(
    monkeypatch: pytest.MonkeyPatch, answer: list[pd.Timestamp] | Exception
) -> tuple[AlpacaMinuteBars, list[StockBarsRequest]]:
    """An Alpaca that saw a trade of AAPL in these minutes, and the requests made of it."""

    source, asked = AlpacaMinuteBars("key", "secret"), []

    def bars(request: StockBarsRequest) -> BarSet:
        asked.append(request)
        if isinstance(answer, Exception):
            raise answer
        prices = {"o": 100.0, "h": 101.0, "l": 99.0, "c": 100.5, "v": 1_000, "n": 10, "vw": 100.2}
        rows = [{"t": minute.isoformat(), **prices} for minute in answer]
        return BarSet({"AAPL": rows} if rows else {})

    monkeypatch.setattr(source._client, "get_stock_bars", bars)
    return source, asked


def test_alpacas_minutes_without_a_trade_repeat_the_last_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, last = _sessions_through("2024-07-03", 2)
    # Nothing trades at 10:00 or in the last minute, and Alpaca also has bars of extended hours.
    quiet = [pd.Timestamp("2024-07-02 14:00", tz="UTC"), XNYS.session_last_minute(last)]
    minutes = XNYS.sessions_minutes(first, last)
    after_hours = pd.Timestamp("2024-07-02 21:00", tz="UTC")
    source, asked = _alpaca(monkeypatch, [*minutes.drop(quiet), after_hours])

    bars = source.get_minute_bars("AAPL", date(2024, 7, 3), 2)

    assert (asked[0].adjustment, asked[0].feed) == ("all", "sip")
    # 2024-07-03 closes at 13:00.
    assert [str(asked[0].start), str(asked[0].end)] == [
        "2024-07-02 13:30:00",
        "2024-07-03 17:00:00",
    ]
    assert bars.index.equals(minutes)
    assert list(bars.columns) == ["open", "high", "low", "close", "volume"]
    assert bars.loc[quiet].to_numpy().tolist() == [[100.5, 100.5, 100.5, 100.5, 0.0]] * 2
    assert (bars.drop(quiet)["volume"] == 1_000).all()


def test_an_alpaca_session_without_its_opening_trade_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, last = _sessions_through("2024-07-03", 2)
    source, _ = _alpaca(monkeypatch, list(XNYS.sessions_minutes(first, last)[1:]))

    with pytest.raises(ValueError, match="2024-07-02 is incomplete"):
        source.get_minute_bars("AAPL", date(2024, 7, 3), 2)


@pytest.mark.parametrize("answer", [[], APIError("invalid symbol"), ConnectionError()])
def test_minute_bars_alpaca_did_not_serve_are_a_failed_download(
    monkeypatch: pytest.MonkeyPatch, answer: list[pd.Timestamp] | Exception
) -> None:
    source, _ = _alpaca(monkeypatch, answer)

    with pytest.raises(MarketDataDownloadError, match="AAPL"):
        source.get_minute_bars("AAPL", date(2024, 7, 3), 2)


def test_minute_bars_are_adjusted_for_each_later_dividend(monkeypatch: pytest.MonkeyPatch) -> None:
    bars = _minute_bars(monkeypatch, FakeGateway(), "2024-07-03", 3)
    # Every fake bar closes at 100.5, so these dividends take 1% and 0.5% of the previous close.
    dividends = pd.Series({pd.Timestamp("2024-07-02"): 1.005, pd.Timestamp("2024-07-03"): 0.5025})

    adjusted = adjust_for_dividends(bars, dividends)

    by_session = adjusted.groupby(bar_sessions(adjusted))
    assert (by_session["close"].nunique() == 1).all()
    assert by_session["close"].first().tolist() == pytest.approx(
        [100.5 * 0.99 * 0.995, 100.5 * 0.995, 100.5]
    )
    assert by_session["low"].first().iloc[0] == pytest.approx(99.0 * 0.99 * 0.995)
    assert (adjusted["volume"] == 1_000.0).all()


def _daily(symbol: str, *dates: str) -> MarketData:
    return MarketData(symbol, pd.DataFrame({"close": 1.0}, index=pd.DatetimeIndex(dates)))


def test_a_daily_study_keeps_the_trading_days_both_symbols_have() -> None:
    study = daily_study(
        _daily("AAPL", "2024-01-02", "2024-01-03", "2024-01-04"),
        _daily("SPY", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"),
    )

    common = pd.DatetimeIndex(["2024-01-03", "2024-01-04"])
    assert study.asset.bars.index.equals(common)
    assert study.benchmark is not None and study.benchmark.bars.index.equals(common)
    assert study.warnings == (
        DataWarning("alignment_removed", "AAPL", 1),
        DataWarning("alignment_removed", "SPY", 2),
    )


def test_a_study_against_the_asset_itself_says_so() -> None:
    spy = _daily("SPY", "2024-01-02", "2024-01-03")

    assert daily_study(spy, spy).warnings == (DataWarning("same_asset_and_benchmark", "SPY"),)
    assert daily_study(spy, None).warnings == ()


def test_a_minute_study_counts_the_minutes_without_a_bar() -> None:
    minutes = XNYS.sessions_minutes("2024-07-01", "2024-07-02")
    bars = pd.DataFrame({"close": 1.0}, index=minutes)

    assert minute_study("AAPL", bars, 1).warnings == ()
    assert minute_study("AAPL", bars.drop(minutes[[5, 400]]), 1).warnings == (
        DataWarning("minute_bars_missing", "AAPL", 2),
    )
