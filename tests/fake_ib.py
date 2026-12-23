"""An ib_async client over a Gateway and an IBKR that a test controls."""

from __future__ import annotations

import asyncio

from eventkit import Event
from ib_async import (
    IB,
    AccountValue,
    Contract,
    ContractDetails,
    Order,
    OrderStatus,
    PnL,
    PnLSingle,
    PortfolioItem,
    Trade,
)

ACCOUNT = "DU1234567"


def account_value(tag: str, value: str, currency: str = "USD") -> AccountValue:
    return AccountValue(ACCOUNT, tag, value, currency, "")


class FakeIB:
    def __init__(self) -> None:
        self.reachable = True
        # Whether IBKR answers through the Gateway.
        self.linked = True
        self.connected = False
        self.items: list[PortfolioItem] = []
        self.position_pnl: dict[int, PnLSingle] = {}
        self.account_pnl: dict[str, PnL] = {}
        self.placed: list[Trade] = []
        self.cancelled: list[Order] = []
        for name in IB.events:
            setattr(self, name, Event(name))

    def isConnected(self) -> bool:
        return self.connected

    async def connectAsync(self, host: str, port: int, **_kwargs: object) -> None:
        if not self.reachable:
            raise ConnectionRefusedError
        self.address = host, port
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False
        for trade in self.placed:
            if not trade.isDone():
                trade.orderStatus.status = OrderStatus.Disconnected
                self.orderStatusEvent.emit(trade)

    async def reqContractDetailsAsync(self, contract: Contract) -> list[ContractDetails]:
        if not self.linked:
            await asyncio.sleep(60)
        return [ContractDetails(contract=contract)]

    def managedAccounts(self) -> list[str]:
        return [ACCOUNT]

    def accountValues(self, _account: str) -> list[AccountValue]:
        return [account_value("NetLiquidation", "1000000")]

    def portfolio(self, _account: str) -> list[PortfolioItem]:
        return self.items

    def pnl(self, account: str) -> list[PnL]:
        return [entry for entry in self.account_pnl.values() if entry.account == account]

    def pnlSingle(self, _account: str) -> list[PnLSingle]:
        return list(self.position_pnl.values())

    def reqPnL(self, account: str) -> PnL:
        return self.account_pnl.setdefault(account, PnL(account=account))

    def reqPnLSingle(self, account: str, _model_code: str, con_id: int) -> PnLSingle:
        return self.position_pnl.setdefault(con_id, PnLSingle(account=account, conId=con_id))

    def cancelPnLSingle(self, _account: str, _model_code: str, con_id: int) -> None:
        del self.position_pnl[con_id]

    def trades(self) -> list[Trade]:
        return self.placed

    def placeOrder(self, contract: Contract, order: Order) -> Trade:
        order.orderId = 900 + len(self.placed)
        self.placed.append(Trade(contract, order, OrderStatus(status="PendingSubmit")))
        return self.placed[-1]

    def cancelOrder(self, order: Order) -> None:
        self.cancelled.append(order)
