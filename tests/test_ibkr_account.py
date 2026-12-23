"""An IBKR account behind its Gateway: the sync, a stuck Gateway, and the orders sent through it."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock

import fakeredis
import pytest
from conftest import FakeProducer, Orders, Tasks, make_account, make_order
from fake_ib import ACCOUNT, FakeIB, account_value
from ib_async import (
    BarDataList,
    CommissionReport,
    Contract,
    Execution,
    ExecutionFilter,
    Fill,
    Order,
    OrderStatus,
    PnL,
    PnLSingle,
    PortfolioItem,
    RequestError,
    Stock,
    TimedOutRequest,
    Trade,
    TradeLogEntry,
)

from tragent import accounts, gateway, ibkr
from tragent.notices import Notice
from tragent.quant.sessions import next_us_open
from tragent.trading import messaging, orders
from tragent.trading.broker import ibkr_account
from tragent.trading.broker.ibkr_account import IbkrAccount

_CONNECTED = {"connected": True, "error": None}
_CUT_OFF = {"connected": False, "error": {"code": "gateway_not_connected", "params": {}}}
_WITHOUT_DATA = {"connected": True, "error": {"code": "market_data_not_connected", "params": {}}}


class _Desk:
    """User 5's IBKR account 8 over a Gateway the test controls, on a clock it moves by hand."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *saved: orders.Order) -> None:
        self.now = 0.0
        self.rebuilt_at: list[float] = []
        self.data_reconnected_at: list[float] = []
        # Why the Gateway's latest login failed, as its container tells.
        self.login_failure: Notice | None = None
        self.orders = Orders(monkeypatch, *saved)
        self.producer = FakeProducer()
        self.tasks = Tasks()
        self.ib = FakeIB()
        server = fakeredis.FakeServer()
        self.redis = fakeredis.FakeRedis(server=server, decode_responses=True)
        account = make_account(8, user_id=5)
        monkeypatch.setattr(ibkr_account, "IB", lambda: self.ib)
        monkeypatch.setattr(ibkr_account, "monotonic", lambda: self.now)
        monkeypatch.setattr(ibkr_account, "_LINK_TIMEOUT_SECONDS", 0.01)
        monkeypatch.setattr(accounts, "paper_accounts", AsyncMock(return_value=[account]))
        monkeypatch.setattr(accounts, "save_snapshot", AsyncMock())
        monkeypatch.setattr(gateway, "login_failure", lambda _user: self.login_failure)
        monkeypatch.setattr(
            gateway, "reconnect_data", lambda _user: self.data_reconnected_at.append(self.now)
        )
        monkeypatch.setattr(gateway, "run_gateway", lambda *_args: self.rebuilt_at.append(self.now))
        self.account = IbkrAccount(
            account, None, fakeredis.FakeAsyncRedis(server=server), self.producer, self.tasks
        )

    def sync_at(self, now: float) -> dict:
        """The status the page shows after a sync at this moment."""

        self.now = now
        self.tasks.run(self.account.sync())
        return self.status()

    def status(self) -> dict:
        return json.loads(self.redis.get(accounts.status_key(8)))

    def says(self, code: int, message: str) -> None:
        """The Gateway sends this message on its own."""

        if code in (1100, 2110, 1101, 1102):
            self.ib.linked = code in (1101, 1102)
        self.emit(self.ib.errorEvent, -1, code, message, None)

    def emit(self, event, *args: object) -> None:
        async def emit() -> None:
            event.emit(*args)

        self.tasks.run(emit())

    def published(self, topic: str) -> list[dict]:
        return [json.loads(value) for to, _key, value in self.producer.messages if to == topic]


def _item(symbol: str, position: float | Decimal, con_id: int = 0) -> PortfolioItem:
    return PortfolioItem(
        Contract(symbol=symbol, conId=con_id), position, 101.0, 1010.0, 95.0, 60.0, 0.0, ACCOUNT
    )


# Balances and positions ---------------------------------------------------------------------------


def test_snapshot_reads_base_currency_balances_and_open_positions() -> None:
    values = [
        account_value("NetLiquidation", "1000000"),
        account_value("TotalCashValue", "900000"),
        account_value("TotalCashValue", "-50", "BASE"),
        account_value("BuyingPower", "4000000"),
        account_value("AvailableFunds", "950000"),
        account_value("GrossPositionValue", "1010"),
    ]

    result = ibkr_account.snapshot(
        ACCOUNT,
        values,
        [_item("AAPL", 10), _item("MSFT", 0)],
        [],
        [PnL(account=ACCOUNT, dailyPnL=120.0)],
    )

    assert result == accounts.Snapshot(
        accounts.Balances(ACCOUNT, "USD", 1_000_000.0, 900_000.0, 4_000_000.0, 950_000.0, 120.0),
        (accounts.Position("AAPL", 10.0, 95.0, 101.0, 1010.0, 60.0),),
        None,
    )


def test_there_is_no_snapshot_until_ibkr_sends_the_account_values() -> None:
    assert ibkr_account.snapshot(ACCOUNT, [], [_item("AAPL", 10)], [], []) is None


def test_the_days_pnl_is_unknown_until_the_account_subscription_reports_it() -> None:
    values = [account_value("NetLiquidation", "1000000")]
    unreported = ibkr_account.snapshot(ACCOUNT, values, [], [], [PnL(account=ACCOUNT)])

    assert unreported.balances.daily_pnl is None


def test_positions_take_value_and_pnl_from_their_subscription_once_it_matches() -> None:
    values = [account_value("NetLiquidation", "1000000")]
    shares = Decimal("10.5")
    portfolio = [_item("AAPL", shares, con_id=1), _item("MSFT", 5, con_id=2), _item("TSLA", 3, 3)]
    pnl = [
        PnLSingle(conId=1, position=shares, value=1050.0, unrealizedPnL=100.0),
        # Not reported yet, or still at the size before a fill: the portfolio's values stand.
        PnLSingle(conId=2, position=5),
        PnLSingle(conId=3, position=1, value=200.0, unrealizedPnL=5.0),
    ]

    aapl, msft, tsla = ibkr_account.snapshot(ACCOUNT, values, portfolio, pnl, []).positions

    assert (aapl.quantity, aapl.market_price, aapl.market_value, aapl.unrealized_pnl) == (
        10.5,
        100.0,
        1050.0,
        100.0,
    )
    assert (msft.market_price, msft.market_value, msft.unrealized_pnl) == (101.0, 1010.0, 60.0)
    assert (tsla.market_price, tsla.market_value, tsla.unrealized_pnl) == (101.0, 1010.0, 60.0)


def test_the_account_and_each_held_position_keep_one_pnl_subscription(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.ib.items = [_item("AAPL", 10, con_id=1), _item("MSFT", 0, con_id=2)]
    desk.ib.position_pnl = {2: PnLSingle(conId=2), 3: PnLSingle(conId=3)}

    desk.sync_at(0)
    desk.sync_at(10)

    assert list(desk.ib.position_pnl) == [1]
    # The account's own P&L is followed too, for the day's P&L.
    assert list(desk.ib.account_pnl) == [ACCOUNT]


def test_updates_publish_one_snapshot_per_tick(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.ib.items = [_item("AAPL", 10, con_id=1)]
    desk.sync_at(0)

    desk.ib.pnlSingleEvent.emit(PnLSingle(conId=1))
    desk.ib.accountValueEvent.emit(account_value("NetLiquidation", "1000000"))
    desk.account.publish_changed()
    desk.account.publish_changed()

    ((topic, key, _value),) = desk.producer.messages
    assert (topic, key) == (messaging.ACCOUNT_SNAPSHOTS, "5")
    [published] = desk.published(messaging.ACCOUNT_SNAPSHOTS)
    assert (published["broker"], published["broker_account_id"]) == ("ibkr", 8)
    assert published["balances"]["net_liquidation"] == 1_000_000.0
    assert published["positions"][0]["symbol"] == "AAPL"
    assert "synced_at" in published

    # A local Gateway can still send a stale update after it loses IBKR.
    desk.says(1100, "Connectivity has been lost")
    desk.ib.accountValueEvent.emit(account_value("NetLiquidation", "1000000"))
    desk.account.publish_changed()
    assert len(desk.producer.messages) == 1


def test_a_snapshot_keeps_when_its_held_prices_last_changed(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.ib.items = [_item("AAPL", 10)]
    moments = iter(datetime(2026, 11, 24, 15, minute, tzinfo=UTC) for minute in range(10))
    monkeypatch.setattr(
        ibkr_account, "datetime", type("Clock", (), {"now": lambda _tz: next(moments)})
    )

    first, unchanged = desk.account._snapshot(), desk.account._snapshot()
    desk.ib.items = [replace(desk.ib.items[0], marketPrice=102.0)]
    moved = desk.account._snapshot()
    desk.ib.items = []
    empty = desk.account._snapshot()

    assert first.priced_at == unchanged.priced_at == datetime(2026, 11, 24, 15, 0, tzinfo=UTC)
    assert moved.priced_at == datetime(2026, 11, 24, 15, 1, tzinfo=UTC)
    assert empty.priced_at is None


# The Gateway --------------------------------------------------------------------------------------


def test_a_sync_connects_to_the_users_gateway_and_saves_the_account(monkeypatch) -> None:
    desk = _Desk(monkeypatch)

    assert desk.sync_at(0) == _CONNECTED

    assert desk.ib.address == gateway.gateway_address(5) == ("127.0.0.1", 4105)
    _pool, account_id, saved = accounts.save_snapshot.await_args.args
    assert (account_id, saved.balances.net_liquidation) == (8, 1_000_000.0)
    # The page stops believing a status that a stopped broker no longer renews.
    assert 0 < desk.redis.ttl(accounts.status_key(8)) <= 30


def test_a_disconnect_while_saving_the_snapshot_cannot_be_overwritten(monkeypatch) -> None:
    desk = _Desk(monkeypatch)

    async def save(*_args: object) -> None:
        desk.ib.errorEvent.emit(-1, 2110, "lost", None)
        await asyncio.sleep(0)

    monkeypatch.setattr(accounts, "save_snapshot", save)
    assert desk.sync_at(0) == _CUT_OFF


def test_a_stuck_gateway_is_rebuilt_at_doubling_intervals(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.ib.reachable = False

    for now in (0, 179, 180, 181, 539, 540, 1259, 1260, 2700, 5579, 5580, 9179, 9180):
        status = desk.sync_at(now)

    assert desk.rebuilt_at == [180, 540, 1260, 2700, 5580, 9180]
    assert status == {
        "connected": False,
        "error": {
            "code": "gateway_not_ready",
            "params": {"error_type": "ConnectionRefusedError"},
        },
    }


def test_a_gateway_that_comes_back_starts_any_later_outage_afresh(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.ib.reachable = False
    desk.sync_at(0)
    desk.sync_at(180)

    desk.ib.reachable = True
    assert desk.sync_at(310) == _CONNECTED

    desk.ib.reachable = desk.ib.connected = False
    for now in (1000, 1179, 1180):
        desk.sync_at(now)

    assert desk.rebuilt_at == [180, 1180]


def test_a_reachable_gateway_that_lost_ibkr_is_reported_until_it_is_back(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    assert desk.sync_at(0) == _CONNECTED

    desk.says(1100, "Connectivity has been lost")
    # The page need not wait for the next sync.
    assert desk.status() == _CUT_OFF
    for now in (10, 180):
        assert desk.sync_at(now) == _CUT_OFF
    assert desk.rebuilt_at == []

    # A farm's own status says nothing about the link to IBKR.
    desk.says(2104, "Market data farm connection is OK")
    assert desk.sync_at(185) == _CUT_OFF
    desk.says(1102, "Connectivity has been restored")
    assert desk.sync_at(620) == _CONNECTED


def test_a_gateway_that_does_not_notice_losing_ibkr_is_found_out_and_rebuilt(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    assert desk.sync_at(0) == _CONNECTED

    desk.ib.linked = False
    for now in (10, 189):
        assert desk.sync_at(now) == _CUT_OFF
    desk.ib.linked = True
    assert desk.sync_at(195) == _CONNECTED
    assert desk.rebuilt_at == []

    desk.ib.linked = False
    for now in (200, 379, 380):
        desk.sync_at(now)
    assert desk.rebuilt_at == [380]


def test_a_gateway_that_stays_cut_off_from_ibkr_is_rebuilt_at_doubling_intervals(
    monkeypatch,
) -> None:
    desk = _Desk(monkeypatch)
    desk.sync_at(0)

    desk.says(1100, "Connectivity has been lost")
    for now in (10, 189, 190, 549, 550):
        assert desk.sync_at(now) == _CUT_OFF

    assert desk.rebuilt_at == [190, 550]


def test_a_gateway_that_leaves_its_bars_unanswered_is_rebuilt_while_it_stays_connected(
    monkeypatch,
) -> None:
    desk = _Desk(monkeypatch)
    desk.sync_at(0)

    # As when it lost the US historical data farm without a word.
    async def silent(contract: Contract, **request: object) -> BarDataList:
        desk.ib.requestTimeoutEvent.emit(TimedOutRequest("reqHistoricalDataAsync", 20, 1, contract))
        return BarDataList()

    desk.ib.reqHistoricalDataAsync = silent
    assert asyncio.run(desk.account.stream_minutes("SPY")) is None
    for now in (10, 189, 190):
        assert desk.sync_at(now) == _WITHOUT_DATA

    assert desk.data_reconnected_at == [10]
    assert desk.rebuilt_at == [190]


@pytest.mark.parametrize("refused", [False, True])
def test_only_an_answer_for_bars_ends_the_silence(monkeypatch, refused: bool) -> None:
    desk = _Desk(monkeypatch)
    desk.sync_at(0)
    desk.account.health.bars_unanswered = True
    served = BarDataList([object()])

    async def answer(_contract: Contract, **_request: object) -> BarDataList:
        # The syncs running while the request waits must not end the outage.
        assert desk.account.health.bars_unanswered
        if refused:
            raise RequestError(1, 162, "No market data permissions")
        return served

    desk.ib.reqHistoricalDataAsync = answer

    assert asyncio.run(desk.account.stream_minutes("SPY")) is (None if refused else served)
    assert desk.sync_at(10) == _CONNECTED
    assert desk.data_reconnected_at == []


def test_a_gateway_back_without_its_data_farm_reconnects_it_at_once(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.sync_at(0)

    desk.says(1100, "Connectivity has been lost")
    desk.says(2105, "HMDS data farm connection is broken:ushmds")
    desk.sync_at(10)
    assert desk.data_reconnected_at == []
    desk.says(1102, "Connectivity has been restored")
    for now in (20, 30, 400):
        assert desk.sync_at(now) == _WITHOUT_DATA
    assert desk.data_reconnected_at == [20]

    desk.says(2106, "HMDS data farm connection is OK:ushmds")
    assert desk.sync_at(410) == _CONNECTED
    desk.says(2103, "Market data farm connection is broken:usfarm")
    desk.sync_at(420)
    desk.says(2108, "Market data farm connection is inactive but available upon demand.usfarm")
    assert desk.sync_at(430) == _CONNECTED
    assert desk.data_reconnected_at == [20, 420]
    assert desk.rebuilt_at == []


def test_a_lost_foreign_data_farm_changes_nothing(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.sync_at(0)

    desk.says(2103, "Market data farm connection is broken:hfarm")

    assert desk.sync_at(10) == _CONNECTED
    assert desk.data_reconnected_at == []


def test_a_refused_login_is_never_tried_again_until_the_gateway_connects(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.ib.reachable = False
    desk.login_failure = Notice(code="ibkr_credentials_rejected", params={})

    for now in (0, 300, 900, 100_000):
        status = desk.sync_at(now)

    assert desk.rebuilt_at == []
    assert status == {
        "connected": False,
        "error": {"code": "ibkr_credentials_rejected", "params": {}},
    }

    desk.ib.reachable = True
    assert desk.sync_at(100_010) == _CONNECTED


def test_a_connection_failure_at_login_still_rebuilds_the_gateway(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.ib.reachable = False
    desk.login_failure = Notice(code="ibkr_unreachable", params={"message": "x"})

    desk.sync_at(0)
    desk.sync_at(300)

    assert desk.rebuilt_at == [300]


def test_the_broker_leaves_a_gateway_alone_while_the_api_replaces_it(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.ib.reachable = False
    held = gateway.gateway_lock(desk.redis, 5)
    held.acquire()

    desk.sync_at(0)
    desk.sync_at(300)
    held.release()
    desk.sync_at(310)

    assert desk.rebuilt_at == [310]
    assert not gateway.gateway_lock(desk.redis, 5).locked()


def test_an_account_unlinked_meanwhile_keeps_no_gateway(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.ib.reachable = False
    monkeypatch.setattr(accounts, "paper_accounts", AsyncMock(return_value=[]))

    desk.sync_at(0)
    desk.sync_at(300)

    assert desk.rebuilt_at == []


# Sending and cancelling orders --------------------------------------------------------------------


def _sent(order_id: int, **changes: object) -> orders.Order:
    """An order IBKR was sent a while ago."""

    values = dict(
        broker_order_id=str(order_id),
        status="submitted",
        quantity=247,
        created_at=datetime.now(UTC) - timedelta(minutes=5),
    )
    return make_order(id=order_id, **values | changes)


def test_the_broker_sends_an_order_once_with_its_reference(monkeypatch) -> None:
    desk = _Desk(monkeypatch, make_order())
    desk.sync_at(0)
    desk.tasks.run(desk.account.handle("place", 12))

    (trade,) = desk.ib.placed
    assert (trade.order.action, trade.order.orderType, trade.order.lmtPrice) == ("BUY", "LMT", 150)
    assert (trade.order.tif, trade.order.orderRef) == ("DAY", "tragent:12")
    assert desk.orders[12].broker_order_id == "900"
    assert [event["broker_order_id"] for event in desk.published(messaging.ORDER_EVENTS)] == ["900"]


def test_simultaneous_command_and_resend_only_place_once(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.sync_at(0)
    desk.orders.saved[12] = make_order()

    async def scenario() -> None:
        await asyncio.gather(
            *(desk.account.handle(command, 12) for command in ("place", "place", "cancel"))
        )

    asyncio.run(scenario())
    assert len(desk.ib.placed) == 1
    assert desk.ib.cancelled == [desk.ib.placed[0].order]


def test_an_order_waits_for_the_gateway_until_it_can_no_longer_serve(monkeypatch) -> None:
    late = datetime.now(UTC) - timedelta(minutes=5)
    desk = _Desk(monkeypatch, make_order(id=1), make_order(id=2, created_at=late))
    desk.ib.reachable = False

    # A hand-placed order waits a minute for the Gateway, then is rejected.
    desk.sync_at(0)
    assert desk.orders[1].unsent
    assert (desk.orders[2].status, desk.orders[2].error["code"]) == (
        "rejected",
        "gateway_not_connected",
    )

    desk.orders.saved[3] = make_order(id=3, created_at=late)
    desk.ib.reachable = True
    desk.sync_at(10)
    desk.sync_at(20)
    assert desk.orders[1].broker_order_id == "900" and len(desk.ib.placed) == 1
    assert (desk.orders[3].status, desk.orders[3].error["code"]) == (
        "rejected",
        "order_not_sent_in_time",
    )


def test_a_market_on_open_order_waits_until_the_opening_auction_closes(monkeypatch) -> None:
    # Placed at the 08:00 Eastern run of Tuesday 2026-11-24; the auction takes orders until 09:28.
    order = make_order(
        order_type="moo", limit_price=None, created_at=datetime(2026, 11, 24, 13, tzinfo=UTC)
    )
    desk = _Desk(monkeypatch, order)

    def submit_at(moment: datetime) -> str:
        monkeypatch.setattr(
            ibkr_account, "datetime", type("Clock", (datetime,), {"now": lambda _tz=None: moment})
        )
        desk.tasks.run(desk.account.submit(order))
        return desk.orders[12].status

    assert submit_at(datetime(2026, 11, 24, 14, 27, tzinfo=UTC)) == "pending_submit"
    assert submit_at(datetime(2026, 11, 24, 14, 28, tzinfo=UTC)) == "rejected"


def test_an_order_waits_while_the_gateway_has_lost_ibkr(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.sync_at(0)
    desk.orders.saved[12] = make_order(order_type="market", limit_price=None)

    desk.says(2110, "Connectivity is broken")
    desk.tasks.run(desk.account.handle("place", 12))
    assert desk.ib.placed == []
    desk.says(1101, "Connectivity has been restored")
    desk.tasks.run(desk.account.handle("place", 12))
    assert len(desk.ib.placed) == 1


def test_cancelling_reaches_the_gateway_only_for_sent_orders(monkeypatch) -> None:
    desk = _Desk(monkeypatch, make_order())
    desk.sync_at(0)
    desk.orders.saved |= {13: make_order(id=13), 14: make_order(id=14, status="filled")}

    for order_id in (12, 13, 14):
        desk.tasks.run(desk.account.handle("cancel", order_id))

    assert [order.orderId for order in desk.ib.cancelled] == [900]
    # IBKR has yet to say that the first is cancelled.
    assert [desk.orders[i].status for i in (12, 13, 14)] == [
        "pending_submit",
        "cancelled",
        "filled",
    ]


def test_a_cancel_without_the_gateway_is_reported_every_time(monkeypatch) -> None:
    desk = _Desk(monkeypatch, _sent(12))

    # The second attempt repeats the first's error, so the order itself does not change.
    for _attempt in range(2):
        desk.tasks.run(desk.account.handle("cancel", 12))

    events = desk.published(messaging.ORDER_EVENTS)
    assert [event["error"]["code"] for event in events] == ["gateway_not_connected"] * 2


@pytest.mark.parametrize("opens", [True, False])
def test_an_after_hours_entry_expires_and_an_exit_works_until_the_next_open(
    monkeypatch, opens: bool
) -> None:
    now = datetime.now(UTC)
    monkeypatch.setattr(ibkr_account, "opens_position", AsyncMock(return_value=opens))
    desk = _Desk(monkeypatch, make_order(deployment_id=5))
    desk.sync_at(0)

    (trade,) = desk.ib.placed
    placed = trade.order
    expiry = datetime.strptime(placed.goodTillDate, "%Y%m%d %H:%M:%S UTC").replace(tzinfo=UTC)
    assert (placed.outsideRth, placed.includeEarly, placed.tif) == (True, False, "GTD")
    if opens:
        assert timedelta(minutes=1) < expiry - now <= timedelta(minutes=2, seconds=5)
    else:
        assert expiry == next_us_open(now) - timedelta(minutes=1)


def test_a_manual_limit_order_may_fill_in_any_session_and_a_market_order_waits(monkeypatch) -> None:
    desk = _Desk(
        monkeypatch,
        make_order(id=1),
        make_order(id=2, order_type="market", limit_price=None),
    )
    desk.sync_at(0)

    limit, market = [trade.order for trade in desk.ib.placed]
    assert (limit.outsideRth, limit.includeEarly, limit.tif) == (True, True, "DAY")
    assert (market.outsideRth, market.includeEarly, market.tif) == (False, False, "DAY")


# What IBKR reports --------------------------------------------------------------------------------

_EXECUTED_AT = datetime(2026, 10, 23, 15, tzinfo=UTC)


def _fill(order_id: int, shares: float, exec_id: str = "", commission: float = 0.0) -> Fill:
    execution = Execution(
        execId=exec_id or f"{order_id}-{shares}", shares=shares, price=119.46, time=_EXECUTED_AT
    )
    execution.orderRef = f"tragent:{order_id}"
    report = CommissionReport(commissionAndFees=commission) if commission else CommissionReport()
    return Fill(Contract(symbol="ANT"), execution, report, _EXECUTED_AT)


def _trade(order_id: int, status: str, **details: object) -> Trade:
    order = Order(orderId=order_id, orderRef=f"tragent:{order_id}")
    return Trade(Stock("ANT"), order, OrderStatus(status=status), **details)


def test_a_reported_trade_brings_its_status_fills_and_error(monkeypatch) -> None:
    desk = _Desk(monkeypatch, _sent(12, quantity=20), _sent(13), _sent(14))
    rejected = _trade(
        12,
        "Cancelled",
        fills=[_fill(12, 4, "e1", commission=1.0), _fill(12, 6, "e2")],
        log=[
            TradeLogEntry(_EXECUTED_AT, "Cancelled", "Order rejected - reason: price cap", 201),
            TradeLogEntry(_EXECUTED_AT, "Cancelled", "Order Canceled - reason:", 202),
        ],
    )
    asked = _trade(
        13,
        "Cancelled",
        log=[
            TradeLogEntry(_EXECUTED_AT, "ValidationError", "Your order was repriced", 399),
            TradeLogEntry(_EXECUTED_AT, "Cancelled", "Order Canceled - reason:", 202),
        ],
    )
    replayed = "completed-order replay reported raw status 'Expired (5)'"
    expired = _trade(14, "Inactive", log=[TradeLogEntry(_EXECUTED_AT, "Inactive", replayed)])
    manual = Trade(Stock("ANT"), Order(orderId=3, orderRef="manual"), OrderStatus())
    desk.ib.connected, desk.account.connecting = True, False

    for trade in (rejected, asked, expired, manual):
        desk.emit(desk.ib.orderStatusEvent, trade)

    first, second, third = desk.orders.reports
    assert (first.id, first.status) == (12, "cancelled")
    assert first.error == {
        "code": "ibkr_order_error",
        "params": {"message": "Order rejected - reason: price cap"},
    }
    assert first.fills == [
        orders.Fill("e1", 4, 119.46, 1.0, _EXECUTED_AT),
        orders.Fill("e2", 6, 119.46, None, _EXECUTED_AT),
    ]
    # Neither IBKR's confirmation of a cancellation that was asked for nor an earlier warning is
    # its reason.
    assert (second.id, second.status, second.error) == (13, "cancelled", None)
    assert (third.id, third.status, third.error) == (14, "cancelled", None)


def test_only_connecting_replays_every_order_and_a_failed_save_is_tried_again(monkeypatch) -> None:
    desk = _Desk(monkeypatch, _sent(17))
    desk.ib.placed = [_trade(17, "Submitted")]
    # Still open, so that the sync has nothing to settle.
    desk.ib.reqAllOpenOrdersAsync = AsyncMock(return_value=desk.ib.placed)
    apply_report, saves = orders.apply_report, []

    async def save(*args: object, **report: object) -> orders.Order | None:
        saves.append(args[2])
        if len(saves) == 2:
            raise OSError("write failed")
        return await apply_report(*args, **report)

    monkeypatch.setattr(orders, "apply_report", save)

    desk.sync_at(0)
    desk.sync_at(10)
    assert saves == [17]

    # The events of one change save its order once.
    async def fill() -> None:
        desk.ib.placed[0].fills.append(_fill(17, 100))
        desk.ib.orderStatusEvent.emit(desk.ib.placed[0])
        desk.ib.execDetailsEvent.emit(desk.ib.placed[0], None)
        desk.ib.commissionReportEvent.emit(desk.ib.placed[0], None, None)

    desk.tasks.run(fill())
    assert saves == [17] * 2 and desk.orders[17].filled_quantity == 0
    desk.sync_at(20)
    assert saves == [17] * 3 and desk.orders[17].filled_quantity == 100

    # A connection that closes says so on each open order, which is no news of the order.
    async def close() -> None:
        desk.ib.disconnect()

    desk.tasks.run(close())
    assert saves == [17] * 3
    desk.ib.placed = [_trade(17, "Submitted")]
    desk.sync_at(30)
    assert saves == [17] * 4


def test_an_order_unknown_to_this_database_does_not_block_the_next_command(monkeypatch) -> None:
    desk = _Desk(monkeypatch)
    desk.sync_at(0)
    desk.orders.saved[12] = make_order()

    # The Gateway still knows an order of another database.
    desk.account._reports["tragent:35"] = _trade(35, "Submitted", fills=[_fill(35, 1)])
    desk.tasks.run(desk.account.handle("place", 12))

    assert desk.orders.reports[0].id == 12 and len(desk.ib.placed) == 1
    assert [event["id"] for event in desk.published(messaging.ORDER_EVENTS)] == [12]


# Orders that ended unheard ------------------------------------------------------------------------


class _Lost(_Desk):
    """Orders the broker sent, on a connection that never heard what became of them."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *saved: orders.Order) -> None:
        super().__init__(monkeypatch, *saved)
        # The orders the Gateway answers are open, and the fills of the last days.
        self.open: list[int] = []
        self.fills: list[Fill] = []
        self.ib.reqAllOpenOrdersAsync = self._answer_open_orders
        self.ib.reqExecutionsAsync = self._answer_fills

    async def _answer_open_orders(self) -> list[Trade]:
        return [_trade(order_id, "Submitted") for order_id in self.open]

    async def _answer_fills(self, wanted: ExecutionFilter) -> list[Fill]:
        assert wanted == ExecutionFilter(lastNDays=7)
        return self.fills

    def reads(self, status: str) -> None:
        """What this connection's Trade of order 1 reads."""

        self.ib.placed = [_trade(1, status)]

    def ended(self, *order_ids: int) -> list[tuple]:
        """The status, fills and error the orders were ended with, None for one still open."""

        return [
            (order.status, order.filled_quantity, order.error and order.error["code"])
            if (order := self.orders[order_id]).status in orders.FINAL_STATUSES
            else None
            for order_id in order_ids
        ]


_UNFILLED = ("cancelled", 0, "order_lost")


def test_orders_that_ended_unheard_take_their_own_fills_or_none(monkeypatch) -> None:
    lost = _Lost(monkeypatch, _sent(1), _sent(2), _sent(4))
    lost.fills = [_fill(1, 100), _fill(3, 50), _fill(1, 147), _fill(4, 40)]

    lost.sync_at(0)

    assert lost.ended(1, 2, 4) == [("filled", 247, None), _UNFILLED, ("cancelled", 40, None)]


def test_an_order_is_not_settled_while_open_unsent_just_sent_or_past_the_kept_fills(
    monkeypatch,
) -> None:
    now = datetime.now(UTC)
    lost = _Lost(
        monkeypatch,
        _sent(1),
        _sent(2, broker_order_id=None, status="pending_submit", created_at=now),
        _sent(3, created_at=now),
        _sent(4, created_at=now - timedelta(days=7)),
    )
    lost.open = [1]

    lost.sync_at(0)

    assert lost.ended(1, 2, 3, 4) == [None] * 4


def test_an_order_that_ended_while_the_gateway_had_lost_ibkr_is_settled_once_it_is_back(
    monkeypatch,
) -> None:
    lost = _Lost(monkeypatch, _sent(1), _sent(2))
    # Nothing reports the end of order 1, so its Trade stays as it was.
    lost.reads("Submitted")
    lost.open = [1, 2]
    lost.sync_at(0)

    lost.says(1100, "Connectivity has been lost")
    lost.open = [2]
    lost.sync_at(10)
    assert lost.ended(1, 2) == [None, None]

    lost.says(1102, "Connectivity has been restored")
    lost.sync_at(20)
    assert lost.ended(1, 2) == [_UNFILLED, None]


def test_a_fill_heard_during_the_settlement_wins_over_the_older_answer(monkeypatch) -> None:
    lost = _Lost(monkeypatch, _sent(1))

    async def filled_meanwhile(_wanted: ExecutionFilter) -> list[Fill]:
        lost.ib.execDetailsEvent.emit(_trade(1, "Filled", fills=[_fill(1, 247)]), None)
        return []

    lost.ib.reqExecutionsAsync = filled_meanwhile
    lost.sync_at(0)
    assert lost.ended(1) == [("filled", 247, None)]


def test_a_refused_executions_request_is_not_proof_of_no_fills(monkeypatch) -> None:
    lost = _Lost(monkeypatch, _sent(1))

    async def refused(_wanted: ExecutionFilter) -> list[Fill]:
        assert lost.ib.RaiseRequestErrors
        raise RequestError(1, 321, "Request refused")

    lost.ib.reqExecutionsAsync = refused
    assert lost.sync_at(0) == _CONNECTED
    assert lost.ended(1) == [None]


def _never_answers(_wanted: ExecutionFilter):
    return asyncio.sleep(60)


def test_a_gateway_that_never_says_what_an_order_did_is_rebuilt(monkeypatch) -> None:
    lost = _Lost(monkeypatch, _sent(1))
    monkeypatch.setattr(ibkr, "FILLS_TIMEOUT_SECONDS", 0.01)
    lost.ib.reqExecutionsAsync = _never_answers

    for now in (0, 10, 189, 190):
        assert lost.sync_at(now) == _CONNECTED

    assert lost.ended(1) == [None]
    assert lost.rebuilt_at == [190]


def test_a_gateway_that_answers_late_is_not_rebuilt(monkeypatch) -> None:
    lost = _Lost(monkeypatch, _sent(1))
    monkeypatch.setattr(ibkr, "FILLS_TIMEOUT_SECONDS", 0.01)
    lost.ib.reqExecutionsAsync = _never_answers
    lost.sync_at(0)
    lost.ib.reqExecutionsAsync = lost._answer_fills

    for now in (100, 400):
        lost.sync_at(now)

    assert lost.ended(1) == [_UNFILLED]
    assert lost.rebuilt_at == []


@pytest.mark.parametrize("status", ["PendingSubmit", "ApiPending"])
def test_an_order_ibkr_never_acknowledged_is_lost_only_once_its_gateway_is_rebuilt(
    monkeypatch, status: str
) -> None:
    lost = _Lost(monkeypatch, _sent(1))
    lost.reads(status)

    for now in (0, 10, 189):
        lost.sync_at(now)
    assert lost.rebuilt_at == []
    lost.sync_at(190)
    assert lost.rebuilt_at == [190]
    assert lost.ended(1) == [None]

    # The connection to the new Gateway knows nothing of it.
    lost.ib.placed = []
    lost.sync_at(230)
    assert lost.ended(1) == [_UNFILLED]


def test_an_order_the_gateway_passes_on_late_keeps_working(monkeypatch) -> None:
    lost = _Lost(monkeypatch, _sent(1))
    lost.reads("ApiPending")
    lost.sync_at(0)

    # Once the link is back, IBKR takes the order.
    lost.open = [1]
    lost.reads("Submitted")
    for now in (100, 400):
        lost.sync_at(now)

    assert lost.ended(1) == [None]
    assert lost.rebuilt_at == []
