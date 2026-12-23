"""The broker's loops over all linked paper accounts."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from time import monotonic

from confluent_kafka import Message, Producer
from confluent_kafka.aio import AIOConsumer
from redis.asyncio import Redis

from tragent import accounts
from tragent.db import AsyncDatabasePool, DatabasePool
from tragent.trading.broker import metrics
from tragent.trading.broker.account import BrokerAccount
from tragent.trading.broker.futu_account import FutuAccount
from tragent.trading.broker.ibkr_account import IbkrAccount
from tragent.trading.broker.minute_feeds import MinuteFeeds

logger = logging.getLogger(__name__)

_ROUND_SECONDS = 10
_PUBLISH_SECONDS = 1


class Broker:
    def __init__(
        self,
        pool: AsyncDatabasePool,
        cache_pool: DatabasePool,
        redis: Redis,
        producer: Producer,
        tasks: asyncio.TaskGroup,
    ) -> None:
        self._pool = pool
        self._redis = redis
        self._producer = producer
        self._tasks = tasks
        self.accounts: dict[int, BrokerAccount] = {}
        self._feeds = MinuteFeeds(self.accounts, pool, cache_pool, tasks)

    async def run(self, commands: AIOConsumer) -> None:
        # The commands that waited for the broker need their accounts.
        await self.discover()
        self._tasks.create_task(_repeat("discovery", self.discover))
        self._tasks.create_task(_repeat("feeds", self._follow_feeds))
        self._tasks.create_task(self._publish_forever())
        await self._consume(commands)

    async def discover(self) -> None:
        """Follow the accounts linked since the last time, and leave the ones unlinked."""

        linked = {account.id: account for account in await accounts.paper_accounts(self._pool)}
        for account_id, followed in list(self.accounts.items()):
            # An account linked again has another login.
            account = linked.get(account_id)
            if account is None or account.login != followed.account.login:
                del self.accounts[account_id]
                await followed.stop()
        for account_id in linked.keys() - self.accounts.keys():
            account = linked[account_id]
            kind = FutuAccount if account.broker == "futu" else IbkrAccount
            followed = kind(account, self._pool, self._redis, self._producer, self._tasks)
            self.accounts[account_id] = followed
            followed.start()

    async def _follow_feeds(self) -> None:
        await self._feeds.follow(datetime.now(UTC))

    async def _publish_forever(self) -> None:
        while True:
            start = monotonic()
            await asyncio.sleep(_PUBLISH_SECONDS)
            metrics.lag.observe(max(0, monotonic() - start - _PUBLISH_SECONDS))
            metrics.pool_wait.inc(self._pool.pop_stats().get("requests_wait_ms", 0) / 1000)
            self.publish_changed()

    def publish_changed(self) -> None:
        gateways = [a for a in self.accounts.values() if isinstance(a, IbkrAccount)]
        metrics.connected.set(sum(gateway.online for gateway in gateways))
        for gateway in gateways:
            with metrics.isolated("publish", f"Publishing account {gateway.account.id}"):
                gateway.publish_changed()

    async def _consume(self, commands: AIOConsumer) -> None:
        while True:
            # Wait for the first command only. Drain any others already buffered.
            first = await commands.poll(1.0)
            if first is None:
                continue
            messages = []
            for message in (first, *await commands.consume(63, 0)):
                if message.error():
                    logger.warning("Kafka: %s", message.error())
                else:
                    messages.append(message)
            if messages:
                # Each account carries out its own in the order they came. Commit only the complete
                # batch, so a fast command cannot acknowledge a slower one ahead of it.
                await asyncio.gather(*(self._handle(message) for message in messages))
                await commands.commit(asynchronous=False)

    async def _handle(self, message: Message) -> None:
        # A command that cannot be read must not block its partition.
        with metrics.isolated("command", f"The command {message.value()}"):
            command = json.loads(message.value())
            # The orders of an account unlinked meanwhile have ended.
            if account := self.accounts.get(command["broker_account_id"]):
                await account.handle(command["type"], command["order_id"])


async def _repeat(operation: str, work: Callable[[], Awaitable[None]]) -> None:
    while True:
        with metrics.isolated(operation, f"The broker's {operation}"):
            await work()
        await asyncio.sleep(_ROUND_SECONDS)
