"""An IBKR paper account, reached through its user's IB Gateway."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from time import monotonic

from ib_async import (
    IB,
    AccountValue,
    BarDataList,
    Contract,
    Fill,
    LimitOrder,
    MarketOnOpenOrder,
    MarketOrder,
    Order,
    OrderStatus,
    PnL,
    PnLSingle,
    PortfolioItem,
    RequestError,
    TimedOutRequest,
    Trade,
    util,
)

from tragent import accounts, gateway, ibkr
from tragent.notices import Notice, notice
from tragent.quant.sessions import next_us_open
from tragent.trading import messaging, orders
from tragent.trading.broker import metrics
from tragent.trading.broker.account import BrokerAccount
from tragent.trading.deployment_ledger import opens_position

logger = logging.getLogger(__name__)

# A Gateway logs in and finds IBKR or a lost data farm again within three minutes, or not at all, so
# one unreachable, cut off from IBKR, or leaving its requests unanswered this long is stuck and gets
# rebuilt...
_FIRST_REBUILD_SECONDS = 180
# ...then again at doubling intervals up to this, since IBKR itself may be down.
_LONGEST_REBUILD_SECONDS = 3600
# An order sent this long ago is open at IBKR, if it ever arrived there and has not ended.
_OPEN_AFTER = timedelta(minutes=1)
# A deployment's position opened after hours must fill about when its bar closed, or not at all.
_AFTER_HOURS_ENTRY = timedelta(minutes=2)
# An exit left after hours ends this long before the next open, whose first bar decides again.
_EXIT_ENDS_BEFORE_OPEN = timedelta(minutes=1)
# IBKR refuses a request for bars it cannot serve at once, so one left this long unanswered means
# the Gateway lost a data farm.
_BARS_TIMEOUT_SECONDS = 20
# IBKR looks up a contract in a tenth of a second.
_LINK_TIMEOUT_SECONDS = 10
# A Gateway stays reachable after losing IBKR's servers, and says when it lost and regained them.
_IBKR_LOST = frozenset({1100, 2110})
_IBKR_RESTORED = frozenset({1101, 1102})
# A Gateway also says when it loses and regains a data farm. An idle farm connects on demand, and
# only the US farms have the bars and prices traded on here.
_FARM_LOST = frozenset({2103, 2105})
_FARM_READY = frozenset({2104, 2106, 2107, 2108})
_US_FARM = re.compile(r"us(?:farm|hmds)\S*$")
_ORDER_REF = "tragent:"
_CANCEL_CONFIRMED = 202
_BALANCE_TAGS = {
    "NetLiquidation": "net_liquidation",
    "TotalCashValue": "cash",
    "BuyingPower": "buying_power",
    "AvailableFunds": "available_funds",
}
# Fills decide "filled"; pending statuses change nothing.
_REPORTED_STATUS: dict[str, orders.Status] = {
    "PreSubmitted": "submitted",
    "Submitted": "submitted",
    "Cancelled": "cancelled",
    "ApiCancelled": "cancelled",
    "Inactive": "rejected",
}


@dataclass(slots=True)
class _Health:
    """What is wrong with the Gateway, as this connection has shown it."""

    # It lost IBKR's servers.
    cut_off: bool = False
    # The US data farms it lost.
    lost_farms: set[str] = field(default_factory=set)
    # It left its latest request for bars unanswered this session.
    bars_unanswered: bool = False
    # It did not say what became of an order that is no longer open.
    orders_unsettled: bool = False
    # It was told to reconnect its market data since it last had it.
    data_reconnected: bool = False

    @property
    def without_data(self) -> bool:
        return self.bars_unanswered or bool(self.lost_farms)


@dataclass(slots=True)
class _Outage:
    """How long the Gateway has been stuck, as when it is next rebuilt."""

    next_rebuild: float
    wait: float = _FIRST_REBUILD_SECONDS
    # Logging in again could lock the account, so only a new login from the user ends this.
    login_refused: bool = False


class IbkrAccount(BrokerAccount):
    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.health = _Health()
        # ib_async says it is connected before it has the account's orders and positions.
        self.connecting = True
        self._outage: _Outage | None = None
        # The orders whose latest state is not saved yet, by reference.
        self._reports: dict[str, Trade] = {}
        # Whether IBKR updated the balances or positions since they were last published.
        self._changed = False
        self._prices: tuple[tuple[str, float | None], ...] = ()
        self._priced_at: datetime | None = None
        self.ib = ib = IB()
        # A refused executions request must never settle an order as having no fills.
        ib.RaiseRequestErrors = True
        ib.errorEvent += self._on_error
        ib.requestTimeoutEvent += self._on_timeout
        # Each event carries the whole trade, so any of them brings its order up to date.
        ib.openOrderEvent += self._on_trade
        ib.orderStatusEvent += self._on_trade
        ib.execDetailsEvent += self._on_trade
        ib.commissionReportEvent += self._on_trade
        ib.accountValueEvent += self._on_account
        ib.updatePortfolioEvent += self._on_account
        ib.pnlEvent += self._on_account
        ib.pnlSingleEvent += self._on_account

    @property
    def online(self) -> bool:
        """Whether the Gateway is reachable and itself reaches IBKR."""

        return self.ib.isConnected() and not self.connecting and not self.health.cut_off

    async def close(self) -> None:
        self.ib.disconnect()

    async def _sync(self) -> accounts.Connection:
        offline = await self._sync_gateway()
        async with self.lock:
            await self.flush_reports()
            working = await orders.pending(self._pool, self.account.id)
        for order in working:
            if order.unsent:
                # Its command was lost, or came while the Gateway was down.
                await self.handle("place", order.id)
        if self.online:
            await self._settle_lost_orders(working)
        if not self.online:
            return accounts.Connection(
                connected=False, error=offline or notice("gateway_not_connected")
            )
        return accounts.Connection(
            connected=True,
            error=notice("market_data_not_connected") if self.health.without_data else None,
        )

    async def _sync_gateway(self) -> Notice | None:
        """Keep the Gateway connected to IBKR and its data, rebuilding a stuck one, and save the
        balances and positions. Return why it is not reachable, if so."""

        if not self.ib.isConnected():
            try:
                await self._connect()
            except OSError as error:
                metrics.errors.labels("connect").inc()
                outage = await self._rebuild_when_due()
                if outage.login_refused:
                    return notice("ibkr_credentials_rejected")
                return notice("gateway_not_ready", error_type=type(error).__name__)
        self._follow_link(reached=await self._reaches_ibkr())
        if self.health.cut_off:
            await self._rebuild_when_due()
            return None
        await self._keep_data()
        if self.online:
            _follow_positions(self.ib)
            current = self._snapshot()
            if current is not None:
                await accounts.save_snapshot(self._pool, self.account.id, current)
        return None

    async def _connect(self) -> None:
        self.health = _Health()
        self.connecting = True
        try:
            host, port = gateway.gateway_address(self.account.user_id)
            await self.ib.connectAsync(host, port, clientId=1, timeout=5)
        finally:
            self.connecting = False
        # The connection's initial snapshot is the only full replay. After that ib_async sends the
        # affected Trade on each live change.
        self._reports |= {
            trade.order.orderRef: trade
            for trade in self.ib.trades()
            if trade.order.orderRef.startswith(_ORDER_REF)
        }
        logger.info("Connected to the Gateway of user %s", self.account.user_id)

    async def _reaches_ibkr(self) -> bool:
        """Whether IBKR answers through this Gateway, which can take minutes to report a silent
        cut.

        The Gateway passes a contract lookup on to IBKR, while it answers for the time and the open
        orders by itself.
        """

        try:
            async with asyncio.timeout(_LINK_TIMEOUT_SECONDS):
                return bool(await self.ib.reqContractDetailsAsync(ibkr.stock("SPY")))
        except (TimeoutError, RequestError):
            return False

    async def _keep_data(self) -> None:
        """Reconnect lost market data in place once, then rebuild a Gateway that stays silent."""

        if not self.health.without_data:
            self.health.data_reconnected = False
        elif not self.health.data_reconnected:
            logger.warning(
                "Reconnecting the market data of user %s's Gateway", self.account.user_id
            )
            self.health.data_reconnected = True
            await asyncio.to_thread(gateway.reconnect_data, self.account.user_id)
        if self.health.bars_unanswered or self.health.orders_unsettled:
            await self._rebuild_when_due()
        else:
            # A Gateway that reaches IBKR and answers ends the outage, so a later one starts from
            # the first wait.
            self._outage = None

    async def _rebuild_when_due(self) -> _Outage:
        if self._outage is None:
            self._outage = _Outage(monotonic() + _FIRST_REBUILD_SECONDS)
        if not self._outage.login_refused and monotonic() >= self._outage.next_rebuild:
            await self._rebuild(self._outage)
        return self._outage

    async def _rebuild(self, outage: _Outage) -> None:
        """Replace a stuck Gateway with one logging in afresh, unless IBKR refused its login."""

        user_id = self.account.user_id
        lock = gateway.gateway_lock(self._redis, user_id)
        # The API is changing this login right now, so a later sync looks again.
        if not await lock.acquire(blocking=False):
            return
        try:
            outage.wait = min(outage.wait * 2, _LONGEST_REBUILD_SECONDS)
            outage.next_rebuild = monotonic() + outage.wait
            failure = await asyncio.to_thread(gateway.login_failure, user_id)
            if failure is not None and failure["code"] == "ibkr_credentials_rejected":
                logger.warning("IBKR refused the saved login of user %s", user_id)
                outage.login_refused = True
            # The user may have unlinked the account or changed its login a moment ago.
            elif self.account in await accounts.paper_accounts(self._pool):
                logger.warning("Rebuilding the stuck Gateway of user %s", user_id)
                await asyncio.to_thread(
                    gateway.run_gateway,
                    user_id,
                    self.account.external_id,
                    self.account.ibkr_password,
                )
        finally:
            await lock.release()

    async def _carry_out(self, command: messaging.Command, order_id: int) -> None:
        # An order sent but not yet saved as such would be sent again.
        await self.flush_reports()
        await super()._carry_out(command, order_id)

    async def submit(self, order: orders.Order) -> None:
        if datetime.now(UTC) >= order.send_by:
            code = "order_not_sent_in_time" if self.online else "gateway_not_connected"
            await self._update(order.id, reported="rejected", error=notice(code))
            return
        ib_order = await self._ib_order(order)
        if not self.online:
            # The order stays unsent, and a sync sends it once the Gateway is back.
            return
        trade = self.ib.placeOrder(ibkr.stock(order.symbol), ib_order)
        self._reports[ib_order.orderRef] = trade
        await self.flush_reports()

    async def _ib_order(self, order: orders.Order) -> Order:
        action = order.side.upper()
        # Without an explicit time in force, IBKR applies its preset and warns.
        match order.order_type:
            case "limit" if order.deployment_id is not None:
                # A deployment's limit order is its decision on a session's last bar, sent after
                # the close. An entry expires at once; an exit works after hours and pre-market
                # until just before the next open. IBKR rejects the overnight session on any order
                # but a DAY one (error 10052).
                now = datetime.now(UTC)
                if await opens_position(self._pool, order):
                    expires = now + _AFTER_HOURS_ENTRY
                else:
                    expires = next_us_open(now) - _EXIT_ENDS_BEFORE_OPEN
                ib_order = LimitOrder(
                    action,
                    order.quantity,
                    order.limit_price,
                    tif="GTD",
                    goodTillDate=util.formatIBDatetime(expires),
                    outsideRth=True,
                )
            case "limit":
                # IBKR takes no other kind outside the regular session; one fills in any.
                ib_order = LimitOrder(
                    action,
                    order.quantity,
                    order.limit_price,
                    tif="DAY",
                    outsideRth=True,
                    includeEarly=True,
                )
            case "moo":
                ib_order = MarketOnOpenOrder(action, order.quantity)
            case "market":
                ib_order = MarketOrder(action, order.quantity, tif="DAY")
        ib_order.orderRef = f"{_ORDER_REF}{order.id}"
        ib_order.usePriceMgmtAlgo = True
        return ib_order

    async def cancel(self, order: orders.Order) -> None:
        if not self.online:
            await self._refuse_cancel(order, notice("gateway_not_connected"))
        elif trade := self._trade(order):
            self.ib.cancelOrder(trade.order)

    def _trade(self, order: orders.Order) -> Trade | None:
        """What this connection knows of the order."""

        reference = f"{_ORDER_REF}{order.id}"
        return next((t for t in self.ib.trades() if t.order.orderRef == reference), None)

    async def flush_reports(self) -> None:
        """Save the latest state of each order IBKR reported on, while holding the lock."""

        while self._reports:
            reference, trade = self._reports.popitem()
            try:
                await self._record(trade)
            except Exception:
                # A later flush tries again, before any order is sent again.
                self._reports.setdefault(reference, trade)
                raise

    async def _record(self, trade: Trade) -> None:
        """Apply what the Gateway knows about one of our orders: its status and every fill."""

        reported = _REPORTED_STATUS.get(trade.orderStatus.status)
        error = None
        if reported in ("cancelled", "rejected"):
            # IBKR confirms every cancellation it was asked for as error 202, which is no reason,
            # nor is a warning about an order that went on working.
            message = next(
                (
                    entry.message
                    for entry in reversed(trade.log)
                    if entry.errorCode not in (0, _CANCEL_CONFIRMED)
                    and entry.status != OrderStatus.ValidationError
                ),
                None,
            )
            if message is None:
                # IBKR calls an order inactive whether it refused it or let it expire while the
                # broker was away, and only a refusal has a reason.
                reported = "cancelled"
            else:
                error = notice("ibkr_order_error", message=message)
        await self._update(
            int(trade.order.orderRef.removeprefix(_ORDER_REF)),
            reported=reported,
            fills=_order_fills(trade.fills),
            broker_order_id=str(trade.order.orderId) if trade.order.orderId else None,
            error=error,
        )

    async def _settle_lost_orders(self, working: list[orders.Order]) -> None:
        """End the orders that were sent but are no longer open at IBKR, with the fills they had.

        On connecting, IBKR reports only the current day. An order sent as its Gateway went down, or
        ended while the broker was away past the day's end or the Gateway had lost IBKR, is never
        heard of again, and its deployment would wait for it forever. IBKR keeps the fills of the
        last days, which say exactly what such an order did; one without any did not fill.
        """

        now = datetime.now(UTC)
        oldest = now - timedelta(days=ibkr.FILL_DAYS - 1)
        sent = [o for o in working if not o.unsent and oldest < o.created_at < now - _OPEN_AFTER]
        lost: list[orders.Order] = []
        ended: list[orders.Order] = []
        fills: list[Fill] = []
        try:
            async with asyncio.timeout(ibkr.FILLS_TIMEOUT_SECONDS):
                if sent:
                    # Ask every time: a Trade held here still reads open after its order ended while
                    # the Gateway had lost IBKR.
                    listed = {t.order.orderRef for t in await self.ib.reqAllOpenOrdersAsync()}
                    lost = [o for o in sent if f"{_ORDER_REF}{o.id}" not in listed]
                    ended = [o for o in lost if not self._unacknowledged(o)]
                if ended:
                    fills = await ibkr.recent_fills(self.ib)
        except TimeoutError:
            # Back from losing IBKR, a Gateway may answer for today's fills but never again for
            # older ones, until it is rebuilt.
            metrics.errors.labels("settlement").inc()
            self.health.orders_unsettled = True
            return
        except RequestError:
            metrics.errors.labels("settlement").inc()
            return
        # The Gateway may have lost IBKR without noticing, and could still pass on an order IBKR
        # never acknowledged. Only rebuilding it makes sure that it will not.
        self.health.orders_unsettled = len(ended) < len(lost)
        async with self.lock:
            await self.flush_reports()
            for order in ended:
                if not self.online:
                    return
                if not await orders.working_order(self._pool, self.account.id, order.id):
                    continue
                own = [f for f in fills if f.execution.orderRef == f"{_ORDER_REF}{order.id}"]
                logger.warning("Order %s ended unheard, with %s fills", order.id, len(own))
                await self._update(
                    order.id,
                    reported="cancelled",
                    fills=_order_fills(own),
                    error=None if own else notice("order_lost"),
                )

    def _unacknowledged(self, order: orders.Order) -> bool:
        """Whether this connection sent the order and has had no answer from IBKR. A Gateway that
        holds an order it could not pass on calls it ApiPending."""

        trade = self._trade(order)
        return trade is not None and trade.orderStatus.status in (
            OrderStatus.PendingSubmit,
            OrderStatus.ApiPending,
        )

    async def stream_minutes(self, symbol: str) -> BarDataList | None:
        """The session's minute bars of a symbol, which IBKR goes on updating, or None if it does
        not serve them."""

        try:
            bars = await self.ib.reqHistoricalDataAsync(
                ibkr.stock(symbol),
                endDateTime="",
                durationStr="1 D",
                barSizeSetting="1 min",
                whatToShow="TRADES",
                useRTH=True,
                formatDate=2,
                keepUpToDate=True,
                timeout=_BARS_TIMEOUT_SECONDS,
            )
        except RequestError:
            # Another Gateway may have the subscription this one lacks.
            bars = None
        else:
            if not bars:
                # It timed out, which marked the Gateway. Until a request is answered, the syncs
                # running meanwhile still find it silent.
                return None
        self.health.bars_unanswered = False
        return bars

    def publish_changed(self) -> None:
        """Publish the balances and positions if IBKR updated them since the last time."""

        if not self._changed or not self.online:
            return
        self._changed = False
        current = self._snapshot()
        if current is not None:
            messaging.publish_account(self._producer, self.account, current)

    def _snapshot(self) -> accounts.Snapshot | None:
        """The balances and positions IBKR last sent, with when a held price last changed."""

        ib = self.ib
        account_id = ib.managedAccounts()[0]
        current = snapshot(
            account_id,
            ib.accountValues(account_id),
            ib.portfolio(account_id),
            ib.pnlSingle(account_id),
            ib.pnl(account_id),
        )
        if current is None:
            return None
        prices = tuple((position.symbol, position.market_price) for position in current.positions)
        if prices != self._prices:
            self._prices, self._priced_at = prices, datetime.now(UTC)
        return replace(current, priced_at=self._priced_at if prices else None)

    def _on_trade(self, trade: Trade, *_args) -> None:
        reference = trade.order.orderRef
        # Connecting ends with a replay of every trade, and a connection that closes says so on
        # each open one, which is no news of the order.
        closed = trade.orderStatus.status == OrderStatus.Disconnected
        if self.connecting or closed or not reference.startswith(_ORDER_REF):
            return
        if not self._reports:
            self._tasks.create_task(self._save_reports())
        self._reports[reference] = trade

    async def _save_reports(self) -> None:
        with metrics.isolated("report", f"Saving the orders of account {self.account.id}"):
            async with self.lock:
                await self.flush_reports()

    def _on_account(self, _update: object) -> None:
        self._changed = True

    def _on_timeout(self, request: TimedOutRequest) -> None:
        if request.name == "reqHistoricalDataAsync":
            self.health.bars_unanswered = True

    def _on_error(self, _request: int, code: int, message: str, _contract: Contract) -> None:
        if code in _IBKR_LOST:
            self._follow_link(reached=False)
            # The page says so at once instead of after the next sync.
            self._tasks.create_task(
                self._save_connection(
                    accounts.Connection(connected=False, error=notice("gateway_not_connected"))
                )
            )
        elif code in _IBKR_RESTORED:
            self._follow_link(reached=True)
        elif farm := _US_FARM.search(message):
            if code in _FARM_LOST:
                self.health.lost_farms.add(farm.group())
            elif code in _FARM_READY:
                self.health.lost_farms.discard(farm.group())

    def _follow_link(self, *, reached: bool) -> None:
        if reached is not self.health.cut_off:
            return
        self.health.cut_off = not reached
        if reached:
            logger.info("The Gateway of user %s is back with IBKR", self.account.user_id)
        else:
            logger.warning("The Gateway of user %s lost IBKR", self.account.user_id)


def _order_fills(fills: Iterable[Fill]) -> list[orders.Fill]:
    return [
        orders.Fill(
            exec_id=fill.execution.execId,
            shares=fill.execution.shares,
            price=fill.execution.price,
            # The commission arrives in a later report than the execution.
            commission=fill.commissionReport.commissionAndFees,
            executed_at=fill.execution.time,
        )
        for fill in fills
    ]


def _follow_positions(ib: IB) -> None:
    """Keep a P&L subscription, which IBKR updates about every second, for the account and each
    held position.

    The portfolio's own prices update only every few minutes. Asking again for a subscription
    already running changes nothing, and a dropped connection ends them all.
    """

    account_id = ib.managedAccounts()[0]
    ib.reqPnL(account_id)
    held = {item.contract.conId for item in ib.portfolio(account_id) if item.position}
    for con_id in held:
        ib.reqPnLSingle(account_id, "", con_id)
    for pnl in ib.pnlSingle(account_id):
        if pnl.conId not in held:
            ib.cancelPnLSingle(account_id, "", pnl.conId)


def snapshot(
    account_id: str,
    values: Iterable[AccountValue],
    portfolio: Iterable[PortfolioItem],
    pnl: Iterable[PnLSingle],
    account_pnl: Iterable[PnL],
) -> accounts.Snapshot | None:
    """Balances in the account's base currency, which net liquidation is reported in, and positions.

    None until IBKR has sent the account's values, which a just-logged-in Gateway takes a moment
    to do. A position takes its value and P&L from its P&L subscription once that has reported for
    the position's current size; until then, from the portfolio. The day's P&L is unknown until
    the account's subscription reports it.
    """

    values = list(values)
    currency = next((value.currency for value in values if value.tag == "NetLiquidation"), None)
    if currency is None:
        return None
    balances = {
        _BALANCE_TAGS[value.tag]: float(value.value)
        for value in values
        if value.tag in _BALANCE_TAGS and value.currency == currency
    }
    live = {entry.conId: entry for entry in pnl}
    return accounts.Snapshot(
        accounts.Balances(
            account_id=account_id,
            currency=currency,
            net_liquidation=balances.get("net_liquidation"),
            cash=balances.get("cash"),
            buying_power=balances.get("buying_power"),
            available_funds=balances.get("available_funds"),
            daily_pnl=next(
                (entry.dailyPnL for entry in account_pnl if entry.dailyPnL is not None), None
            ),
        ),
        tuple(
            sorted(
                (
                    _position(item, live.get(item.contract.conId))
                    for item in portfolio
                    if item.position
                ),
                key=lambda position: position.symbol,
            )
        ),
        priced_at=None,
    )


def _position(item: PortfolioItem, pnl: PnLSingle | None) -> accounts.Position:
    live = pnl is not None and pnl.value is not None and pnl.position == item.position
    return accounts.Position(
        symbol=ibkr.own_symbol(item.contract.symbol),
        quantity=item.position,
        average_cost=item.averageCost,
        market_price=pnl.value / float(item.position) if live else item.marketPrice,
        market_value=pnl.value if live else item.marketValue,
        unrealized_pnl=pnl.unrealizedPnL if live else item.unrealizedPNL,
    )
