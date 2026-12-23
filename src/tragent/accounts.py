"""Broker accounts and the balances and positions last synced from them."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http import HTTPStatus
from typing import Literal

from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb
from pydantic import BaseModel, TypeAdapter
from pydantic.dataclasses import dataclass as validated_dataclass
from redis import Redis
from redis.asyncio import Redis as AsyncRedis

from tragent.db import AsyncDatabasePool, DatabasePool
from tragent.notices import Notice, Refused, notice

type BrokerName = Literal["ibkr", "futu", "schwab"]
# The brokers linked by authorizing Tragent on their own site.
type OAuthBroker = Literal["futu", "schwab"]
type Environment = Literal["paper", "live"]


@dataclass(frozen=True, slots=True)
class Account:
    """An account the user linked, with what Tragent logs in to it with."""

    id: int
    user_id: int
    broker: BrokerName
    # Tragent sends orders to paper accounts only, and reads a live one.
    environment: Environment
    # IBKR's username, Futu's account number or Schwab's account hash.
    external_id: str
    ibkr_password: str | None = field(repr=False)
    oauth_tokens: dict | None = field(repr=False)

    @property
    def name(self) -> str:
        return "Schwab" if self.broker == "schwab" else self.external_id

    @property
    def login(self) -> str | None:
        """What linking the account again replaces, unlike an access token, which is refreshed."""

        return self.ibkr_password or (self.oauth_tokens or {}).get("refresh_token")

    @property
    def authorized_until(self) -> datetime | None:
        """When the user must authorize Tragent at the broker again, if the broker says."""

        until = (self.oauth_tokens or {}).get("authorized_until")
        return datetime.fromtimestamp(until, UTC) if until else None


class Connection(BaseModel):
    """The connection to an account, last observed by the broker. A connected one has an error
    while it is without IBKR's market data."""

    connected: bool
    error: Notice | None


@validated_dataclass(frozen=True, slots=True)
class Position:
    symbol: str
    quantity: float
    average_cost: float | None
    market_price: float | None
    market_value: float | None
    unrealized_pnl: float | None


@validated_dataclass(frozen=True, slots=True)
class Balances:
    account_id: str
    currency: str
    net_liquidation: float | None
    cash: float | None
    buying_power: float | None
    available_funds: float | None
    # The account's P&L since the previous session's close, once IBKR has reported it.
    daily_pnl: float | None


@dataclass(frozen=True, slots=True)
class Snapshot:
    balances: Balances
    positions: tuple[Position, ...]
    # When a held position's price last changed, which tells a quiet market from a stalled feed;
    # None while the account holds nothing.
    priced_at: datetime | None


SNAPSHOT_JSON = TypeAdapter(Snapshot)


@validated_dataclass(frozen=True, slots=True)
class Choice:
    """An account the user can link, as the broker names it."""

    name: str | None
    number: str


def status_key(account_id: int) -> str:
    return f"tragent:broker:{account_id}"


def connection_status(redis: Redis, account_id: int) -> Connection:
    saved = redis.get(status_key(account_id))
    if saved is None:
        return Connection(connected=False, error=notice("broker_not_running"))
    return Connection.model_validate_json(saved)


async def save_connection(redis: AsyncRedis, account_id: int, connection: Connection) -> None:
    # The broker renews the status every ten seconds while it is running.
    await redis.set(status_key(account_id), connection.model_dump_json(), ex=30)


def link(
    pool: DatabasePool,
    user_id: int,
    broker: BrokerName,
    external_id: str,
    *,
    password: str | None = None,
    tokens: dict | None = None,
) -> int:
    """Reconnecting the same account retains its orders. A different one must be unlinked first."""

    try:
        with pool.connection() as connection:
            row = connection.execute(
                """
                INSERT INTO broker_accounts
                    (user_id, broker, environment, external_id, ibkr_password, oauth_tokens)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_id, broker, environment, external_id) DO UPDATE SET
                    linked = true, ibkr_password = excluded.ibkr_password,
                    oauth_tokens = excluded.oauth_tokens
                RETURNING id
                """,
                (
                    user_id,
                    broker,
                    "live" if broker == "schwab" else "paper",
                    external_id,
                    password,
                    Jsonb(tokens) if tokens else None,
                ),
            ).fetchone()
    except UniqueViolation:
        raise Refused(HTTPStatus.CONFLICT, notice("unlink_first")) from None
    return row["id"]


def offer(
    redis: Redis,
    user_id: int,
    broker: OAuthBroker,
    state: str,
    tokens: dict,
    choices: dict[str, Choice],
) -> list[Choice]:
    """Hold an authorization until the user picks one of its accounts."""

    held = json.dumps([tokens, list(choices)])
    redis.set(f"{broker}:choices:{user_id}:{state}", held, ex=300)
    return list(choices.values())


def choose(
    pool: DatabasePool, redis: Redis, user_id: int, broker: OAuthBroker, state: str, index: int
) -> None:
    held = redis.getdel(f"{broker}:choices:{user_id}:{state}")
    if not held:
        raise Refused(HTTPStatus.CONFLICT, notice(f"{broker}_authorize"))
    tokens, choices = json.loads(held)
    account_id = link(pool, user_id, broker, choices[index], tokens=tokens)
    # The Broker's last word was about the old authorization; the page waits for the new one.
    redis.delete(status_key(account_id))


# An account linked again meanwhile keeps its new authorization.
_SAVE_TOKENS = """UPDATE broker_accounts SET oauth_tokens = oauth_tokens || %s
                  WHERE id = %s AND oauth_tokens->>'refresh_token' = %s"""


def save_tokens(pool: DatabasePool, account_id: int, tokens: dict, *, refresh_token: str) -> None:
    """Share the tokens that ``refresh_token`` was exchanged for with whatever reads the account."""

    with pool.connection() as connection:
        connection.execute(_SAVE_TOKENS, (Jsonb(tokens), account_id, refresh_token))


async def save_tokens_async(
    pool: AsyncDatabasePool, account_id: int, tokens: dict, *, refresh_token: str
) -> None:
    async with pool.connection() as connection:
        await connection.execute(_SAVE_TOKENS, (Jsonb(tokens), account_id, refresh_token))


def unlink(pool: DatabasePool, account_id: int) -> None:
    """Forget the account's login and balances, and keep its orders and history."""

    with pool.connection() as connection:
        connection.execute(
            """UPDATE broker_accounts SET linked = false, ibkr_password = NULL,
               oauth_tokens = NULL, snapshot = NULL, synced_at = NULL WHERE id = %s""",
            (account_id,),
        )


_ACCOUNTS = """SELECT id, user_id, broker, environment, external_id, ibkr_password, oauth_tokens
               FROM broker_accounts WHERE linked"""


def linked_accounts(pool: DatabasePool, user_id: int) -> list[Account]:
    with pool.connection() as connection:
        rows = connection.execute(_ACCOUNTS + " AND user_id = %s ORDER BY broker DESC", (user_id,))
        return [Account(**row) for row in rows]


def linked_account(pool: DatabasePool, user_id: int, broker: BrokerName) -> Account | None:
    return next((a for a in linked_accounts(pool, user_id) if a.broker == broker), None)


def require_account(pool: DatabasePool, user_id: int, broker: BrokerName) -> Account:
    account = linked_account(pool, user_id, broker)
    if account is None:
        raise Refused(HTTPStatus.NOT_FOUND, notice("account_not_linked"))
    return account


async def paper_accounts(pool: AsyncDatabasePool) -> list[Account]:
    """Every user's linked accounts that the broker process trades on."""

    async with pool.connection() as connection:
        rows = await connection.execute(_ACCOUNTS + " AND environment = 'paper' ORDER BY id")
        return [Account(**row) async for row in rows]


async def save_snapshot(pool: AsyncDatabasePool, account_id: int, snapshot: Snapshot) -> None:
    async with pool.connection() as connection:
        await connection.execute(
            """UPDATE broker_accounts SET snapshot = %s::jsonb, synced_at = now()
               WHERE id = %s AND linked""",
            (SNAPSHOT_JSON.dump_json(snapshot).decode(), account_id),
        )


def last_snapshot(pool: DatabasePool, account_id: int) -> tuple[Snapshot | None, datetime | None]:
    """The account's balances and positions as last synced, and when."""

    with pool.connection() as connection:
        row = connection.execute(
            "SELECT snapshot, synced_at FROM broker_accounts WHERE id = %s", (account_id,)
        ).fetchone()
    saved = row["snapshot"]
    return SNAPSHOT_JSON.validate_python(saved) if saved else None, row["synced_at"]
