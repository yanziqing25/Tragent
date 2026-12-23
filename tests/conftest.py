"""Shared pytest fixtures and utilities for Tragent tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Coroutine
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, date, datetime
from types import SimpleNamespace
from uuid import uuid4

import fakeredis
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import tragent.api.app as app_module
from tragent import accounts, gateway, redis_client, storage
from tragent.api.auth import create_access_token
from tragent.config import Settings
from tragent.quant.models import BacktestCosts, IntradayRsiConfig, RuleConfig, strategy_parameters
from tragent.research.agent.models import ResearchGoal
from tragent.trading import messaging, orders
from tragent.trading.deployment_targets import Policy
from tragent.trading.deployments import Deployment


def make_test_settings(**overrides: object) -> Settings:
    """Factory function for test settings."""
    values: dict[str, object] = {
        "llm_api_key": SecretStr("test-llm-key"),
        "llm_model": "test-model",
        "llm_base_url": "https://llm.example/v1",
        "embedding_api_key": SecretStr("test-embedding-key"),
        "embedding_model": "test-embedding-model",
        "embedding_base_url": "https://embeddings.example/v1",
        "embedding_dimensions": 1536,
        "sec_user_agent": "Test User test@example.test",
        "langsmith_api_key": SecretStr("test-langsmith-key"),
        "langsmith_project": "test-project",
        "postgres_host": "localhost",
        "postgres_port": 5432,
        "postgres_user": "test",
        "postgres_password": SecretStr("test"),
        "postgres_database": "test",
        "redis_url": "redis://localhost:6379/0",
        "kafka_bootstrap_servers": "localhost:9092",
        "jwt_secret": SecretStr("test-jwt-secret-with-at-least-32-characters"),
        "s3_endpoint_url": "http://localhost:8333",
        "s3_access_key": "test-s3-key",
        "s3_secret_key": SecretStr("test-s3-secret"),
        "s3_bucket": "test-bucket",
        "default_transaction_cost_bps": 7.5,
        "default_slippage_bps": 2.5,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


@pytest.fixture
def settings() -> Settings:
    """Default test settings fixture."""
    return make_test_settings()


def make_account(account_id: int, user_id: int | None = None, **changes) -> accounts.Account:
    """A linked IBKR paper account, whose user has its number unless said otherwise."""

    values = dict(
        broker="ibkr",
        environment="paper",
        external_id="paperuser",
        ibkr_password="pw",
        oauth_tokens=None,
    )
    return accounts.Account(id=account_id, user_id=user_id or account_id, **values | changes)


def make_order(**changes) -> orders.Order:
    now = datetime.now(UTC)
    values = dict(
        id=12,
        user_id=5,
        broker_account_id=8,
        client_order_id=uuid4(),
        symbol="AAPL",
        side="buy",
        order_type="limit",
        quantity=10,
        limit_price=150.0,
        status="pending_submit",
        filled_quantity=0,
        avg_fill_price=None,
        broker_order_id=None,
        error=None,
        deployment_id=None,
        created_at=now,
        updated_at=now,
    )
    return orders.Order(**values | changes)


def make_goal(**changes) -> ResearchGoal:
    """A confirmed goal: a daily, long-only study of AAPL against SPY, unless changed."""

    values = dict(
        objective="Compare transparent long-only strategies.",
        symbol="AAPL",
        bar_interval="1d",
        direction="long",
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 30),
        benchmark_symbol="SPY",
        allowed_strategies=("rule",),
        costs=BacktestCosts(5, 5),
        avoid_earnings=False,
        avoid_fed_decisions=False,
    )
    return ResearchGoal(**values | changes)


def make_policy(**changes) -> Policy:
    """A deployed strategy: the fixed RSI policy, long only on SPY's minutes, unless changed."""

    values = dict(
        costs=BacktestCosts(1, 1),
        symbol="SPY",
        strategy=IntradayRsiConfig("intraday_rsi"),
        direction="long",
        bar_interval="1m",
        avoid_earnings=False,
        avoid_fed_decisions=False,
    )
    return Policy(**values | changes)


_RSI_14 = {"op": "rsi", "args": ["close"], "window": 14}
RSI_POLICY = make_policy(
    costs=BacktestCosts(5, 5),
    symbol="AAPL",
    strategy=RuleConfig(
        name="RSI 14 30/70",
        long_entry={"op": "lt", "args": [_RSI_14, 30]},
        long_exit={"op": "gt", "args": [_RSI_14, 70]},
    ),
    bar_interval="1d",
)


def make_deployment(**changes) -> Deployment:
    values = dict(
        id=7,
        user_id=5,
        broker_account_id=8,
        broker="ibkr",
        thread_id="t",
        policy=RSI_POLICY,
        capital=10_000.0,
        status="active",
        created_at=datetime(2026, 10, 1, tzinfo=UTC),
    )
    return Deployment(**values | changes)


class Orders:
    """The orders of the broker's accounts in memory, and every report applied to one."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *saved: orders.Order) -> None:
        self.saved = {order.id: order for order in saved}
        self.reports: list[SimpleNamespace] = []
        monkeypatch.setattr(orders, "pending", self._pending)
        monkeypatch.setattr(orders, "working_order", self._working_order)
        monkeypatch.setattr(orders, "apply_report", self._apply_report)

    def __getitem__(self, order_id: int) -> orders.Order:
        return self.saved[order_id]

    async def _pending(self, _pool: object, account_id: int) -> list[orders.Order]:
        return [
            order
            for order in self.saved.values()
            if order.broker_account_id == account_id and order.status not in orders.FINAL_STATUSES
        ]

    async def _working_order(self, pool: object, account_id: int, order_id: int):
        return next((o for o in await self._pending(pool, account_id) if o.id == order_id), None)

    async def _apply_report(
        self,
        _pool: object,
        account_id: int,
        order_id: int,
        *,
        reported: orders.Status | None = None,
        fills=(),
        broker_order_id: str | None = None,
        error=None,
    ) -> orders.Order | None:
        order = self.saved.get(order_id)
        if order is None or order.broker_account_id != account_id:
            return None
        self.reports.append(
            SimpleNamespace(id=order_id, status=reported, fills=list(fills), error=error)
        )
        filled = sum(fill.shares for fill in fills)
        changed = replace(
            order,
            status=orders.next_status(order.status, reported, filled, order.quantity),
            filled_quantity=filled,
            broker_order_id=order.broker_order_id or broker_order_id,
            error=error,
        )
        if changed == order:
            return None
        self.saved[order_id] = changed
        return changed


class Tasks:
    """The broker's task group, whose tasks a test waits for."""

    def __init__(self) -> None:
        self._tasks: list[asyncio.Task] = []

    def create_task(self, work: Coroutine) -> asyncio.Task:
        self._tasks.append(asyncio.create_task(work))
        return self._tasks[-1]

    async def finish(self) -> None:
        while self._tasks:
            await self._tasks.pop(0)

    def run(self, *work: Coroutine) -> None:
        """Do each of these in turn, with every task it starts."""

        async def scenario() -> None:
            for step in work:
                await step
                await self.finish()

        asyncio.run(scenario())


class FakeMessage:
    def __init__(self, key: str, value: bytes, topic: str = messaging.ORDER_EVENTS) -> None:
        self._key = key.encode()
        self._value = value
        self._topic = topic

    def topic(self) -> str:
        return self._topic

    def key(self) -> bytes:
        return self._key

    def value(self) -> bytes:
        return self._value

    def error(self) -> None:
        return None


class FakeProducer:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str, object]] = []

    def produce(self, topic: str, key: str, value: object) -> None:
        self.messages.append((topic, key, value))

    def flush(self, _timeout: float | None = None) -> int:
        return 0

    def poll(self, _timeout: float) -> int:
        return 0


class FakeConsumer:
    def __init__(self) -> None:
        self.messages: list[FakeMessage] = []
        self.committed: list[FakeMessage] = []
        self.batch: list[FakeMessage] = []

    async def poll(self, _timeout: float) -> FakeMessage | None:
        if self.messages:
            message = self.messages.pop(0)
            self.batch = [message]
            return message
        await asyncio.sleep(0.01)
        return None

    async def consume(self, size: int, _timeout: float) -> list[FakeMessage]:
        messages, self.messages = self.messages[:size], self.messages[size:]
        self.batch.extend(messages)
        return messages

    async def commit(self, *, asynchronous: bool) -> None:
        self.committed.extend(self.batch)


@pytest.fixture(autouse=True)
def kafka(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Stand-ins for Kafka, so the API starts without a broker; tests can inspect and feed them."""

    fake = SimpleNamespace(producer=FakeProducer(), consumers=[])

    @asynccontextmanager
    async def consumer(*_args: object, **_kwargs: object) -> AsyncIterator[FakeConsumer]:
        fake.consumers.append(FakeConsumer())
        yield fake.consumers[-1]

    monkeypatch.setattr(messaging, "ensure_topics", lambda _settings: None)
    monkeypatch.setattr(messaging, "producer", lambda _settings: fake.producer)
    monkeypatch.setattr(messaging, "consumer", consumer)
    return fake


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch, settings: Settings, kafka: SimpleNamespace):
    """The API over an empty database, as user 5, and the Redis it uses."""

    server = fakeredis.FakeServer()
    monkeypatch.setattr(
        redis_client,
        "connect",
        lambda _s: fakeredis.FakeRedis(server=server, decode_responses=True),
    )
    monkeypatch.setattr(
        redis_client, "connect_async", lambda _s: fakeredis.FakeAsyncRedis(server=server)
    )
    pool = SimpleNamespace(wait=lambda: None, connection=lambda: nullcontext(None))
    monkeypatch.setattr(app_module, "build_connection_pool", lambda _settings: nullcontext(pool))
    monkeypatch.setattr(app_module, "setup_persistence", lambda *_args: None)
    headers = {"Authorization": f"Bearer {create_access_token(5, settings)}"}
    with TestClient(app_module.create_app(settings), headers=headers) as http:
        yield SimpleNamespace(
            http=http, redis=fakeredis.FakeRedis(server=server, decode_responses=True)
        )


_OBJECTS: dict[str, bytes] = {}


@pytest.fixture(autouse=True)
def object_store(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    """An in-memory object store in place of SeaweedFS; tests read and seed it by key."""

    _OBJECTS.clear()

    def put(key: str, data: bytes, *_args: object, **_kwargs: object) -> None:
        _OBJECTS[key] = data

    monkeypatch.setattr(storage, "put", put)
    monkeypatch.setattr(storage, "get", lambda key: _OBJECTS[key])
    monkeypatch.setattr(storage, "download_url", lambda key: f"https://store/{key}")
    return _OBJECTS


def artifact_names(prefix: str) -> set[str]:
    """The names of the objects stored under a task's artifact prefix."""

    return {key.removeprefix(f"{prefix}/") for key in _OBJECTS if key.startswith(f"{prefix}/")}


@pytest.fixture(autouse=True)
def no_gateway_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gateways published on localhost, as in development, rather than read from a real .env."""

    monkeypatch.setattr(gateway, "_network", lambda: None)


# A loose stop for test rules: exit a long that has lost half its entry price.
HALF_LOSS_STOP = {"op": "lt", "args": ["close", {"op": "mul", "args": ["entry_price", 0.5]}]}


def moving_average_rule(short: int, long: int) -> RuleConfig:
    """A long crossover rule: long while the short average is strictly above the long one."""
    averages = [{"op": "ts_mean", "args": ["close"], "window": window} for window in (short, long)]
    return RuleConfig(
        name=f"MA {short}/{long}",
        long_entry={"op": "gt", "args": averages},
        long_exit={"op": "or", "args": [{"op": "lt", "args": averages}, HALF_LOSS_STOP]},
    )


def moving_average_parameters(short: int, long: int) -> dict[str, object]:
    return strategy_parameters(moving_average_rule(short, long))


def rsi_parameters(window: int, oversold: float, overbought: float) -> dict[str, object]:
    """A long RSI rule: buy below the oversold level and sell above the overbought one."""
    rsi = {"op": "rsi", "args": ["close"], "window": window}
    return strategy_parameters(
        RuleConfig(
            name=f"RSI {window} {oversold}/{overbought}",
            long_entry={"op": "lt", "args": [rsi, oversold]},
            long_exit={
                "op": "or",
                "args": [{"op": "gt", "args": [rsi, overbought]}, HALF_LOSS_STOP],
            },
        )
    )
