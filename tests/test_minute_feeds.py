"""The broker's feeds of real-time minute bars: one per symbol, for every user's deployments."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest
from conftest import Tasks, make_account, make_deployment, make_policy
from fake_ib import FakeIB
from ib_async import BarData, BarDataList, RequestError

from tragent.trading.broker import ibkr_account, minute_feeds
from tragent.trading.broker.ibkr_account import IbkrAccount
from tragent.trading.broker.minute_feeds import MinuteFeeds
from tragent.trading.deployment_targets import MinuteHistory
from tragent.trading.deployments import Deployment

_TODAY = date(2026, 11, 20)
_OPEN = datetime(2026, 11, 20, 14, 30, tzinfo=UTC)
_CLOSE = datetime(2026, 11, 20, 21, 0, tzinfo=UTC)
_PAST_SESSIONS = pd.DatetimeIndex(["2026-11-18", "2026-11-19"])


def _bar(minute: datetime) -> BarData:
    return BarData(date=minute, open=600.0, high=601.0, low=599.0, close=600.5, volume=1e4)


class _Gateway(FakeIB):
    """A user's Gateway, whose real-time minute bars run ``delay`` behind the clock."""

    def __init__(self, delay: timedelta = timedelta(0), *, connected: bool = True) -> None:
        super().__init__()
        self.connected = connected
        self.delay = delay
        self.now = _OPEN
        self.feeds: list[BarDataList] = []
        self.ended: list[BarDataList] = []

    async def reqHistoricalDataAsync(self, contract, **request) -> BarDataList:
        assert request["keepUpToDate"] and request["useRTH"] and request["endDateTime"] == ""
        bars = BarDataList()
        bars.contract = contract
        # The last bar is still in progress.
        minutes = int((self.now - self.delay - _OPEN) / timedelta(minutes=1)) + 1
        bars.extend(_bar(_OPEN + timedelta(minutes=m)) for m in range(minutes))
        self.feeds.append(bars)
        return bars

    def cancelHistoricalData(self, bars: BarDataList) -> None:
        self.ended.append(bars)


def _deployment(deployment_id: int, user_id: int, symbol: str = "SPY") -> Deployment:
    return make_deployment(
        id=deployment_id,
        user_id=user_id,
        broker_account_id=user_id,
        policy=make_policy(symbol=symbol),
    )


class _Desk:
    """Users 1 to 3 with an account each, the first two with a minute deployment of SPY. A user
    without a Gateway given is offline."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *gateways: _Gateway) -> None:
        self.active = [_deployment(1, 1), _deployment(2, 2)]
        self.decisions: list[tuple[int, pd.Timestamp, bool]] = []
        self.submitted: list[tuple[int, int]] = []
        self.notes: list[tuple[int, date]] = []
        self.tasks = Tasks()
        self.accounts: dict[int, IbkrAccount] = {}
        self.gateways = [*gateways, *(_Gateway(connected=False) for _ in range(3 - len(gateways)))]
        for user_id, ib in enumerate(self.gateways, start=1):
            monkeypatch.setattr(ibkr_account, "IB", lambda ib=ib: ib)
            account = IbkrAccount(make_account(user_id), None, None, None, self.tasks)
            account.connecting = False
            self.accounts[user_id] = account
        self.feeds = MinuteFeeds(self.accounts, None, None, self.tasks)

        async def trade(_pool, deployment, _previous, _weight, _mark, bar, *, after_close):
            self.decisions.append((deployment.id, bar, after_close))
            return SimpleNamespace(id=len(self.decisions))

        async def submit(account: IbkrAccount, order: SimpleNamespace) -> None:
            self.submitted.append((account.account.id, order.id))

        async def no_realtime(_pool, deployment_id: int, session: date) -> None:
            self.notes.append((deployment_id, session))

        monkeypatch.setattr(IbkrAccount, "submit", submit)
        for name, fake in {
            "minute_deployments": AsyncMock(side_effect=lambda _pool: self.active),
            "minute_history": lambda *_args: MinuteHistory(None, None, ()),
            "minute_weights": lambda *_args: (0.0, 1.0),
            "trade_minute": trade,
            "no_realtime": no_realtime,
        }.items():
            monkeypatch.setattr(minute_feeds, name, fake)

    def round(self, now: datetime) -> None:
        for gateway in self.gateways:
            gateway.now = now
        self.tasks.run(self.feeds.follow(now))

    def tick(self, now: datetime) -> None:
        """A new bar starts at ``now`` on the feed, completing the one before it."""
        [feed] = self.feeds._feeds.values()
        feed.bars.append(_bar(now))

        async def emit() -> None:
            feed.bars.updateEvent.emit(feed.bars, True)

        self.tasks.run(emit())

    def serving(self) -> dict[str, int]:
        """The account whose Gateway serves each symbol."""
        return {symbol: feed.account.account.id for symbol, feed in self.feeds._feeds.items()}


def test_one_feed_serves_every_users_deployments_of_a_symbol(monkeypatch) -> None:
    first, second = _Gateway(), _Gateway()
    desk = _Desk(monkeypatch, first, second)
    now = _OPEN + timedelta(minutes=10)

    desk.round(now)
    desk.tick(now + timedelta(minutes=1))

    assert len(first.feeds) == 1 and not second.feeds
    bar = pd.Timestamp(now)
    assert desk.decisions == [(1, bar, False), (2, bar, False)]
    # Each order goes through its own user's account.
    assert desk.submitted == [(1, 1), (2, 2)]
    # The same bar again, as after a resubscription, decides nothing new.
    [feed] = desk.feeds._feeds.values()
    desk.feeds._decide(feed, list(first.feeds[0][:-1]), after_close=False)
    assert len(desk.decisions) == 2


def test_resuming_a_deployment_keeps_the_shared_feed_and_its_next_bar(monkeypatch) -> None:
    gateway = _Gateway()
    desk = _Desk(monkeypatch, gateway)
    first, second = desk.active
    now = _OPEN + timedelta(minutes=10)
    desk.round(now)
    desk.active = [first]
    desk.round(now + timedelta(seconds=10))
    desk.tick(now + timedelta(minutes=1))
    assert desk.decisions == [(first.id, pd.Timestamp(now), False)]

    desk.active = [first, second]
    desk.round(now + timedelta(minutes=1, seconds=10))
    assert len(gateway.feeds) == 1 and not gateway.ended
    desk.tick(now + timedelta(minutes=2))
    bar = pd.Timestamp(now + timedelta(minutes=1))
    assert desk.decisions[1:] == [(first.id, bar, False), (second.id, bar, False)]


def test_a_refused_or_disconnected_feed_moves_to_an_online_gateway(monkeypatch) -> None:
    second = _Gateway()
    desk = _Desk(monkeypatch, _Gateway(), second, _Gateway())
    now = _OPEN + timedelta(minutes=10)
    desk.round(now)
    assert desk.serving() == {"SPY": 1}

    async def refused(*_args: object, **_kwargs: object) -> None:
        raise RequestError(1, 162, "No market data permissions")

    second.reqHistoricalDataAsync = refused
    desk.accounts[1].health.cut_off = True
    desk.round(now + timedelta(seconds=10))
    assert desk.serving() == {"SPY": 3}


def test_a_deployers_own_gateway_serves_the_feed_before_another_users(monkeypatch) -> None:
    other, own = _Gateway(), _Gateway()
    desk = _Desk(monkeypatch, other, own)
    desk.active = [_deployment(1, 2)]

    desk.round(_OPEN + timedelta(minutes=10))

    assert desk.serving() == {"SPY": 2} and not other.feeds


def test_a_user_without_real_time_bars_is_passed_over_for_one_who_has_them(monkeypatch) -> None:
    delayed, live = _Gateway(timedelta(minutes=15)), _Gateway()
    desk = _Desk(monkeypatch, delayed, live)
    now = _OPEN + timedelta(minutes=30)

    desk.round(now)
    desk.round(now + timedelta(seconds=10))

    assert delayed.ended == delayed.feeds and len(delayed.feeds) == 1
    assert desk.serving() == {"SPY": 2} and len(live.feeds) == 1


def test_a_feed_that_falls_behind_or_loses_its_gateway_moves_to_another_user(monkeypatch) -> None:
    first, second = _Gateway(), _Gateway()
    desk = _Desk(monkeypatch, first, second)
    now = _OPEN + timedelta(minutes=30)
    desk.round(now)

    # The first user's bars fall behind.
    first.delay = timedelta(minutes=5)
    desk.round(now + timedelta(minutes=5))
    assert desk.serving() == {"SPY": 2}

    # The second Gateway drops while the first user is passed over, so nobody serves the bars, and
    # the session's runs say so once.
    second.connected = False
    second.feeds[0].updateEvent.set_done()
    desk.round(now + timedelta(minutes=6))
    desk.round(now + timedelta(minutes=6, seconds=10))
    assert desk.serving() == {} and second.ended == []
    assert desk.notes == [(1, _TODAY), (2, _TODAY)]

    # The first user's bars are current again, so they serve the rest of the session.
    tried = len(first.feeds)
    first.delay = timedelta(0)
    desk.round(now + timedelta(minutes=6, seconds=50))
    assert len(first.feeds) == tried
    desk.round(now + timedelta(minutes=7))
    assert desk.serving() == {"SPY": 1}


def test_a_feed_ibkr_ends_is_subscribed_again_on_the_next_round(monkeypatch) -> None:
    gateway = _Gateway()
    desk = _Desk(monkeypatch, gateway)
    now = _OPEN + timedelta(minutes=10)
    desk.round(now)
    [bars] = gateway.feeds

    # ib_async ends the bars' updates with their stream. The Gateway still has to find IBKR again
    # before it can serve the feed.
    bars.updateEvent.set_done()
    desk.accounts[1].health.cut_off = True
    desk.round(now + timedelta(seconds=20))
    assert desk.serving() == {} and gateway.ended == []

    desk.accounts[1].health.cut_off = False
    desk.round(now + timedelta(seconds=30))
    assert len(gateway.feeds) == 2 and desk.serving() == {"SPY": 1}


def test_the_close_decides_the_last_bar_after_hours_and_ends_the_feed(monkeypatch) -> None:
    gateway = _Gateway()
    desk = _Desk(monkeypatch, gateway)
    desk.round(_CLOSE - timedelta(minutes=5))
    for minute in range(4, 0, -1):
        desk.tick(_CLOSE - timedelta(minutes=minute))
    # A silence before the close says nothing about the next session.
    desk.accounts[2].health.bars_unanswered = True

    desk.round(_CLOSE + timedelta(seconds=10))
    monkeypatch.setattr(
        minute_feeds, "minute_deployments", lambda _pool: pytest.fail("Market already closed")
    )
    desk.round(_CLOSE + timedelta(minutes=1))

    last = pd.Timestamp(_CLOSE - timedelta(minutes=1))
    assert desk.decisions[-2:] == [(1, last, True), (2, last, True)]
    assert gateway.ended == gateway.feeds and len(gateway.feeds) == 1
    assert desk.serving() == {}
    assert not desk.accounts[2].health.bars_unanswered


def test_feeds_follow_the_deployments_and_wait_for_the_open(monkeypatch) -> None:
    gateway = _Gateway()
    desk = _Desk(monkeypatch, gateway)

    desk.round(_OPEN - timedelta(minutes=5))
    assert gateway.feeds == []

    desk.round(_OPEN + timedelta(minutes=10))
    desk.active = [*desk.active, _deployment(3, 1)]
    desk.round(_OPEN + timedelta(minutes=10, seconds=10))
    # A new deployment of the symbol may read more history, so the feed loads again.
    assert len(gateway.feeds) == 2 and gateway.ended == gateway.feeds[:1]

    desk.active = [_deployment(4, 1, symbol="QQQ")]
    desk.round(_OPEN + timedelta(minutes=10, seconds=20))
    assert desk.serving() == {"QQQ": 1}


def test_a_starting_broker_waits_for_its_first_gateway_before_it_says_none_has_bars(
    monkeypatch,
) -> None:
    desk = _Desk(monkeypatch, _Gateway(connected=False))
    for account in desk.accounts.values():
        account.connecting = True
    now = _OPEN + timedelta(minutes=30)

    desk.round(now)
    assert desk.notes == []

    desk.accounts[1].connecting = False
    desk.round(now + timedelta(seconds=10))
    assert desk.notes == [(1, _TODAY), (2, _TODAY)]


def test_the_history_before_a_feed_comes_over_the_brokers_own_connection(monkeypatch) -> None:
    gateway = _Gateway()
    desk = _Desk(monkeypatch, gateway)
    serve, asked = gateway.reqHistoricalDataAsync, []

    async def request(contract, **details):
        if details.get("keepUpToDate"):
            return await serve(contract, **details)
        asked.append((contract.symbol, details["durationStr"]))
        return [_bar(minute) for day in _PAST_SESSIONS for minute in _session_minutes(day)]

    gateway.reqHistoricalDataAsync = request
    loaded = []

    def history(_provider, minutes, _strategies, symbol, _session):
        loaded.append(minutes._download(symbol, _PAST_SESSIONS))
        return MinuteHistory(None, None, ())

    monkeypatch.setattr(minute_feeds, "minute_history", history)
    desk.round(_OPEN + timedelta(minutes=10))

    assert asked == [("SPY", "2 D")]
    assert len(loaded[0]) == 2 * 390
    assert desk.serving() == {"SPY": 1}


def _session_minutes(day: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(day + timedelta(hours=14, minutes=30), periods=390, freq="min", tz=UTC)
