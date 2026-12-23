"""A Futu paper account, traded through Futu's cloud API."""

from __future__ import annotations

from datetime import UTC, datetime
from functools import partial

from tragent import accounts
from tragent.config import load_settings
from tragent.notices import Refused, notice
from tragent.quant.sessions import us_session
from tragent.trading import futu, messaging, orders
from tragent.trading.broker.account import BrokerAccount


class FutuAccount(BrokerAccount):
    def __init__(self, *args) -> None:
        super().__init__(*args)
        save = partial(accounts.save_tokens_async, self._pool, self.account.id)
        self._client = futu.PaperClient(load_settings(), self.account, save)

    async def close(self) -> None:
        await self._client.close()

    async def _sync(self) -> accounts.Connection:
        error = None
        async with self.lock:
            working = await orders.pending(self._pool, self.account.id)
            try:
                await self._read(working)
            except Refused as refused:
                error = refused.detail
            # Unsent orders still expire while Futu is unavailable.
            for order in working:
                if order.unsent:
                    await self.submit(order)
        return accounts.Connection(connected=error is None, error=error)

    async def _read(self, working: list[orders.Order]) -> None:
        snapshot = await self._client.read()
        await accounts.save_snapshot(self._pool, self.account.id, snapshot)
        messaging.publish_account(self._producer, self.account, snapshot)
        if sent := [order for order in working if not order.unsent]:
            for order_id, report in (await self._client.reports(sent)).items():
                await self._update(order_id, **report)

    async def handle(self, command: messaging.Command, order_id: int) -> None:
        # Futu can take its time to answer, and other accounts' commands must not wait for it.
        self._tasks.create_task(super().handle(command, order_id))

    async def submit(self, order: orders.Order) -> None:
        now = datetime.now(UTC)
        if now >= order.send_by:
            await self._update(
                order.id, reported="rejected", error=notice("order_not_sent_in_time")
            )
        elif us_session(now) != "regular":
            await self._update(order.id, reported="rejected", error=notice("futu_hours"))
        # Saved as sent before Futu hears of it, so that a restart looks for it at Futu instead of
        # sending it again. An order that ended meanwhile stays unsent.
        elif await self._update(order.id, reported="submitted"):
            await self._update(order.id, **await self._client.place(order))

    async def cancel(self, order: orders.Order) -> None:
        # Futu has not said whether it took an order without its ID.
        reason = notice("futu_unconfirmed")
        if order.broker_order_id:
            try:
                refusal = await self._client.cancel(order.broker_order_id)
                reports = await self._client.reports([order])
            except Refused as refused:
                reason = refused.detail
            else:
                if order.id in reports:
                    await self._update(order.id, **reports[order.id])
                    # Futu also refuses to cancel an order that has just filled.
                    if refusal is None or not await orders.working_order(
                        self._pool, self.account.id, order.id
                    ):
                        return
                    reason = refusal
        await self._refuse_cancel(order, reason)
