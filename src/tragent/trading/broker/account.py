"""What the broker does alike for an account of any broker."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod

from confluent_kafka import Producer
from redis.asyncio import Redis

from tragent import accounts
from tragent.db import AsyncDatabasePool
from tragent.notices import Notice, notice
from tragent.trading import messaging, orders
from tragent.trading.broker import metrics

logger = logging.getLogger(__name__)

_SYNC_SECONDS = 10


class BrokerAccount(ABC):
    """A linked paper account, kept in sync with its broker and sending its orders there."""

    def __init__(
        self,
        account: accounts.Account,
        pool: AsyncDatabasePool,
        redis: Redis,
        producer: Producer,
        tasks: asyncio.TaskGroup,
    ) -> None:
        self.account = account
        # Commands, minute decisions and order reports take turns, in the order they came.
        self.lock = asyncio.Lock()
        self._pool = pool
        self._redis = redis
        self._producer = producer
        self._tasks = tasks

    def start(self) -> None:
        self._syncing = self._tasks.create_task(self._sync_forever())

    async def stop(self) -> None:
        self._syncing.cancel()
        await asyncio.wait([self._syncing])

    async def _sync_forever(self) -> None:
        try:
            while True:
                await self.sync()
                await asyncio.sleep(_SYNC_SECONDS)
        finally:
            await self.close()

    async def sync(self) -> None:
        """Bring the connection, the balances and positions, and the orders up to date."""

        connection = accounts.Connection(connected=False, error=notice("account_sync_failed"))
        with metrics.isolated("sync", f"Syncing account {self.account.id}"), metrics.sync.time():
            connection = await self._sync()
        await self._save_connection(connection)

    @abstractmethod
    async def _sync(self) -> accounts.Connection:
        """Do what ``sync`` says at the broker, and return how the connection stands."""

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    async def submit(self, order: orders.Order) -> None:
        """Send an unsent order, while holding the lock."""

    @abstractmethod
    async def cancel(self, order: orders.Order) -> None:
        """Ask the broker to cancel an order it was sent, while holding the lock."""

    async def handle(self, command: messaging.Command, order_id: int) -> None:
        with (
            metrics.isolated("command", f"The command to {command} order {order_id}"),
            metrics.commands.time(),
        ):
            async with self.lock:
                await self._carry_out(command, order_id)

    async def _carry_out(self, command: messaging.Command, order_id: int) -> None:
        # Read under the lock, since an earlier command or a sync may have dealt with the order.
        order = await orders.working_order(self._pool, self.account.id, order_id)
        if order is None:
            return
        if command == "place":
            if order.unsent:
                await self.submit(order)
        elif order.unsent:
            await self._update(order.id, reported="cancelled")
        else:
            await self.cancel(order)

    async def _update(self, order_id: int, **report) -> orders.Order | None:
        with metrics.reports.time():
            changed = await orders.apply_report(self._pool, self.account.id, order_id, **report)
        if changed is not None:
            logger.info("Order %s is %s", changed.id, changed.status)
            messaging.publish_event(self._producer, changed)
        return changed

    async def _refuse_cancel(self, order: orders.Order, reason: Notice) -> None:
        # The browser hears of every attempt, even one that changes nothing, so it stops waiting
        # for the cancellation.
        if await self._update(order.id, error=reason) is None:
            messaging.publish_event(self._producer, order)

    async def _save_connection(self, connection: accounts.Connection) -> None:
        with metrics.isolated("status", f"Saving the status of account {self.account.id}"):
            await accounts.save_connection(self._redis, self.account.id, connection)
