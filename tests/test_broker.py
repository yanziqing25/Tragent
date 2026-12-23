"""The broker's loops: following the linked accounts and carrying out the commands for them."""

import asyncio
import json
from collections.abc import Callable
from dataclasses import replace
from unittest.mock import AsyncMock

import fakeredis
import pytest
from conftest import FakeConsumer, FakeMessage, Orders, make_account, make_order

from tragent import accounts
from tragent.trading import orders
from tragent.trading.broker import process
from tragent.trading.broker.account import BrokerAccount
from tragent.trading.broker.process import Broker


class _Account(BrokerAccount):
    """An account at a broker that takes each order at once."""

    online = True

    def __init__(self, *args: object) -> None:
        super().__init__(*args)
        self.closed = False
        self.submitted: list[int] = []

    async def _sync(self) -> accounts.Connection:
        return accounts.Connection(connected=True, error=None)

    async def close(self) -> None:
        self.closed = True

    async def submit(self, order: orders.Order) -> None:
        self.submitted.append(order.id)

    async def cancel(self, order: orders.Order) -> None: ...

    def publish_changed(self) -> None: ...


class _Desk:
    """A broker over these linked accounts."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *linked: accounts.Account) -> None:
        self.linked = list(linked)
        self.redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        monkeypatch.setattr(
            accounts, "paper_accounts", AsyncMock(side_effect=lambda _pool: self.linked)
        )
        monkeypatch.setattr(process, "IbkrAccount", _Account)
        monkeypatch.setattr(process, "FutuAccount", type("FutuAccount", (_Account,), {}))

    def run(self, scenario: Callable) -> None:
        """Run the scenario on a broker that has found its accounts, then stop them."""

        async def run() -> None:
            async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
                broker = Broker(None, None, self.redis, None, tasks)
                await broker.discover()
                await scenario(broker)
                self.linked = []
                await broker.discover()

        asyncio.run(run())

    async def status(self, account_id: int) -> dict:
        while not (saved := await self.redis.get(accounts.status_key(account_id))):
            await asyncio.sleep(0)
        return json.loads(saved)


def test_the_broker_follows_the_accounts_as_they_are_linked_and_unlinked(monkeypatch) -> None:
    desk = _Desk(monkeypatch, make_account(1), make_account(2, broker="futu"))

    async def scenario(broker: Broker) -> None:
        first, second = broker.accounts[1], broker.accounts[2]
        assert [type(first).__name__, type(second).__name__] == ["_Account", "FutuAccount"]
        await desk.status(1)

        await broker.discover()
        assert broker.accounts == {1: first, 2: second}

        # A refreshed access token is the same login; authorizing again is another.
        tokens = {"access_token": "new", "refresh_token": "granted"}
        futu = make_account(2, broker="futu", ibkr_password=None, oauth_tokens=tokens)
        desk.linked = [make_account(1), futu]
        await broker.discover()
        authorized = broker.accounts[2]
        assert broker.accounts[1] is first and authorized is not second and second.closed
        desk.linked = [make_account(1), replace(futu, oauth_tokens=tokens | {"access_token": "2"})]
        await broker.discover()
        assert broker.accounts[2] is authorized

        # Linked again with another password, and unlinked.
        desk.linked = [make_account(1, ibkr_password="new")]
        await broker.discover()
        assert list(broker.accounts) == [1] and broker.accounts[1] is not first
        assert first.closed and authorized.closed and not broker.accounts[1].closed

    desk.run(scenario)


def test_a_slow_or_failing_account_spares_the_others(monkeypatch) -> None:
    desk = _Desk(monkeypatch, make_account(1), make_account(2), make_account(3))

    class Account(_Account):
        async def _sync(self) -> accounts.Connection:
            if self.account.id == 1:
                raise ValueError("unexpected account data")
            if self.account.id == 2:
                await asyncio.sleep(60)
            return await super()._sync()

        def publish_changed(self) -> None:
            if self.account.id == 1:
                raise ValueError("unexpected account data")
            published.append(self.account.id)

    published: list[int] = []
    monkeypatch.setattr(process, "IbkrAccount", Account)

    async def scenario(broker: Broker) -> None:
        assert await desk.status(3) == {"connected": True, "error": None}
        assert await desk.status(1) == {
            "connected": False,
            "error": {"code": "account_sync_failed", "params": {}},
        }
        assert not await desk.redis.exists(accounts.status_key(2))
        broker.publish_changed()
        assert published == [2, 3]

    desk.run(scenario)


def _command(account_id: int, order_id: int, kind: str = "place") -> FakeMessage:
    value = {"type": kind, "broker_account_id": account_id, "order_id": order_id}
    return FakeMessage(str(account_id), json.dumps(value).encode())


async def _consume(broker: Broker, commands: FakeConsumer, until: Callable[[], bool]) -> None:
    task = asyncio.create_task(broker._consume(commands))
    while not until():
        await asyncio.sleep(0.01)
    task.cancel()


def test_commands_run_across_accounts_and_commit_only_after_the_whole_batch(monkeypatch) -> None:
    desk = _Desk(monkeypatch, make_account(5), make_account(6))
    Orders(
        monkeypatch,
        make_order(id=1, broker_account_id=5),
        make_order(id=2, broker_account_id=5),
        make_order(id=3, broker_account_id=6),
    )
    commands = FakeConsumer()
    commands.messages = batch = [_command(5, 1), _command(5, 2), _command(6, 3)]
    batch = list(batch)
    submitted: list[int] = []

    async def scenario(broker: Broker) -> None:
        finish = asyncio.Event()

        async def submit(_account: _Account, order: orders.Order) -> None:
            submitted.append(order.id)
            if order.id == 1:
                await finish.wait()

        monkeypatch.setattr(_Account, "submit", submit)

        def finish_once_the_other_account_is_done() -> bool:
            if 3 in submitted and not finish.is_set():
                # The first account's second order waits for its first one.
                assert submitted == [1, 3] and not commands.committed
                finish.set()
            return bool(commands.committed)

        await _consume(broker, commands, finish_once_the_other_account_is_done)

    desk.run(scenario)
    assert submitted == [1, 3, 2]
    assert commands.committed == batch


def test_a_command_that_fails_or_has_no_account_is_skipped(monkeypatch) -> None:
    desk = _Desk(monkeypatch, make_account(5))
    Orders(
        monkeypatch, make_order(id=1, broker_account_id=5), make_order(id=2, broker_account_id=5)
    )
    commands = FakeConsumer()
    commands.messages = [
        FakeMessage("5", b"unreadable"),
        _command(5, 1),
        # Unlinked before the broker read it.
        _command(9, 4),
        _command(5, 2),
    ]
    handled: list[int] = []

    async def submit(_account: _Account, order: orders.Order) -> None:
        if order.id == 1:
            raise ValueError("unexpected order")
        handled.append(order.id)

    monkeypatch.setattr(_Account, "submit", submit)
    desk.run(
        lambda broker: _consume(broker, commands, lambda: len(commands.committed) == 4),
    )

    assert handled == [2]
