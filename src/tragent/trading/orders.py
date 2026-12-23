"""Orders: idempotent creation, the status machine, and the executions that fill them.

A fill is a fact and a broker status report only a claim. So an order is filled once its
executions add up to its quantity, whatever was reported, while a reported end status (cancelled
or rejected) holds against any later report.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from http import HTTPStatus
from typing import Literal, Self
from uuid import UUID

from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from tragent.db import AsyncDatabasePool, DatabaseConnection, DatabasePool
from tragent.notices import Notice, Refused, notice
from tragent.quant.models import Symbol
from tragent.quant.sessions import next_us_open

Status = Literal[
    "pending_submit", "submitted", "partially_filled", "filled", "cancelled", "rejected"
]
Side = Literal["buy", "sell"]
# "moo" is a market order for the opening auction.
OrderType = Literal["market", "limit", "moo"]
FINAL_STATUSES = frozenset({"filled", "cancelled", "rejected"})
# The orders whose broker has not finished with them.
WORKING = "status NOT IN ('filled', 'cancelled', 'rejected')"
# An order the user placed by hand meant to trade now, so one that cannot be sent waits a minute; a
# market-on-open order waits until IBKR stops taking orders for the opening auction.
_SEND_WITHIN = timedelta(minutes=1)
_OPENING_AUCTION_CUTOFF = timedelta(minutes=2)

_COLUMNS = """
    id, user_id, broker_account_id, client_order_id, symbol, side, order_type, quantity::float8,
    limit_price::float8, status, filled_quantity::float8, avg_fill_price::float8, broker_order_id,
    error, deployment_id, created_at, updated_at
"""


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Chosen by the client once per order, so a retried request finds the order it already made.
    client_order_id: UUID
    broker_account_id: int
    symbol: Symbol
    side: Side
    order_type: OrderType
    quantity: int = Field(gt=0)
    limit_price: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def only_limit_orders_have_a_price(self) -> Self:
        if (self.order_type == "limit") != (self.limit_price is not None):
            raise ValueError("a limit order needs a limit price, and a market order takes none")
        return self

    def insert_params(self, user_id: int, deployment_id: int | None) -> dict:
        return dict(user_id=user_id, deployment_id=deployment_id, **self.model_dump())


@dataclass(frozen=True, slots=True)
class Order:
    id: int
    user_id: int
    broker_account_id: int
    client_order_id: UUID
    symbol: str
    side: Side
    order_type: OrderType
    quantity: float
    limit_price: float | None
    status: Status
    filled_quantity: float
    avg_fill_price: float | None
    broker_order_id: str | None
    error: Notice | None
    # The strategy deployment that placed it, or None for a manual order.
    deployment_id: int | None
    created_at: datetime
    updated_at: datetime

    @property
    def unsent(self) -> bool:
        return self.status == "pending_submit" and self.broker_order_id is None

    @property
    def send_by(self) -> datetime:
        """When it is rejected if it is still unsent."""

        if self.order_type == "moo":
            return next_us_open(self.created_at) - _OPENING_AUCTION_CUTOFF
        return self.created_at + _SEND_WITHIN


@dataclass(frozen=True, slots=True)
class Fill:
    exec_id: str
    shares: float
    price: float
    commission: float | None
    executed_at: datetime


_ORDER_JSON = TypeAdapter(Order)


def order_json(order: Order) -> bytes:
    """The order as the REST API returns it, for pushing to the browser."""

    return _ORDER_JSON.dump_json(order)


def next_status(current: Status, reported: Status | None, filled: float, quantity: float) -> Status:
    if filled >= quantity:
        return "filled"
    if current in FINAL_STATUSES:
        return current
    if reported in ("cancelled", "rejected"):
        return reported
    if filled > 0:
        return "partially_filled"
    if reported == "submitted":
        return "submitted"
    return current


# A strategy order and its deployment's pause must serialize. FOR KEY SHARE would
# allow a concurrent UPDATE of status.
LOCK_ACTIVE = "SELECT 1 FROM deployments WHERE id = %s AND status = 'active' FOR SHARE"
INSERT_ORDER = f"""
    INSERT INTO orders (
        user_id, broker_account_id, client_order_id, symbol, side, order_type, quantity,
        limit_price, deployment_id
    ) VALUES (
        %(user_id)s, %(broker_account_id)s, %(client_order_id)s, %(symbol)s, %(side)s,
        %(order_type)s, %(quantity)s, %(limit_price)s, %(deployment_id)s
    )
    ON CONFLICT (user_id, client_order_id) DO NOTHING
    RETURNING {_COLUMNS}
"""


def create_order(
    pool: DatabasePool, user_id: int, request: OrderRequest, deployment_id: int | None = None
) -> tuple[Order | None, bool]:
    """Return the saved order and whether it is new. A paused strategy cannot place one."""

    with pool.connection() as connection, connection.transaction():
        if deployment_id is not None:
            if not connection.execute(LOCK_ACTIVE, (deployment_id,)).fetchone():
                return None, False
        account = connection.execute(
            """SELECT broker, environment FROM broker_accounts
               WHERE id = %s AND user_id = %s AND linked FOR SHARE""",
            (request.broker_account_id, user_id),
        ).fetchone()
        if account is None:
            raise Refused(HTTPStatus.CONFLICT, notice("account_not_linked"))
        if account["environment"] != "paper" or (
            account["broker"] == "futu" and request.order_type == "moo"
        ):
            raise Refused(HTTPStatus.CONFLICT, notice("broker_unsupported"))
        row = connection.execute(
            INSERT_ORDER, request.insert_params(user_id, deployment_id)
        ).fetchone()
        if row is not None:
            return Order(**row), True
        row = connection.execute(
            f"SELECT {_COLUMNS} FROM orders WHERE user_id = %s AND client_order_id = %s",
            (user_id, request.client_order_id),
        ).fetchone()
    return Order(**row), False


def get_order(pool: DatabasePool, order_id: int) -> Order | None:
    with pool.connection() as connection:
        row = connection.execute(
            f"SELECT {_COLUMNS} FROM orders WHERE id = %s", (order_id,)
        ).fetchone()
    return Order(**row) if row else None


def list_orders(pool: DatabasePool, account_id: int, limit: int) -> list[Order]:
    """The account's orders, those still open before the finished ones, each newest first."""

    with pool.connection() as connection:
        rows = connection.execute(
            f"""
            SELECT {_COLUMNS} FROM orders WHERE broker_account_id = %s
            ORDER BY {WORKING} DESC, created_at DESC LIMIT %s
            """,
            (account_id, limit),
        )
        return [Order(**row) for row in rows]


def deployed_orders(connection: DatabaseConnection, user_id: int) -> list[Order]:
    """The working orders of the user's deployments, but not the closing ones of stopped ones."""

    rows = connection.execute(
        f"""SELECT {_COLUMNS} FROM orders WHERE user_id = %s AND {WORKING} AND deployment_id IN
            (SELECT id FROM deployments WHERE status <> 'stopped') ORDER BY id""",
        (user_id,),
    )
    return [Order(**row) for row in rows]


_WORKING_ORDERS = (
    f"SELECT {_COLUMNS} FROM orders WHERE broker_account_id = %s AND {WORKING} ORDER BY id"
)


def working_orders(connection: DatabaseConnection, account_id: int) -> list[Order]:
    return [Order(**row) for row in connection.execute(_WORKING_ORDERS, (account_id,))]


async def pending(pool: AsyncDatabasePool, account_id: int) -> list[Order]:
    """``working_orders`` for the broker process."""

    async with pool.connection() as connection:
        rows = await connection.execute(_WORKING_ORDERS, (account_id,))
        return [Order(**row) async for row in rows]


def still_working(pool: DatabasePool, ids: list[int]) -> bool:
    with pool.connection() as connection:
        row = connection.execute(
            f"SELECT 1 FROM orders WHERE id = ANY(%s) AND {WORKING} LIMIT 1", (ids,)
        ).fetchone()
    return row is not None


def abandon(pool: DatabasePool, account_id: int, error: Notice) -> list[Order]:
    with pool.connection() as connection:
        rows = connection.execute(
            f"""UPDATE orders SET status = 'cancelled', error = %s, updated_at = now()
            WHERE broker_account_id = %s AND {WORKING} RETURNING {_COLUMNS}""",
            (Jsonb(error), account_id),
        )
        return [Order(**row) for row in rows]


async def working_order(pool: AsyncDatabasePool, account_id: int, order_id: int) -> Order | None:
    async with pool.connection() as connection:
        cursor = await connection.execute(
            f"""SELECT {_COLUMNS} FROM orders
                WHERE id = %s AND broker_account_id = %s AND {WORKING}""",
            (order_id, account_id),
        )
        row = await cursor.fetchone()
    return Order(**row) if row else None


async def apply_report(
    pool: AsyncDatabasePool,
    account_id: int,
    order_id: int,
    *,
    reported: Status | None = None,
    fills: Sequence[Fill] = (),
    broker_order_id: str | None = None,
    error: Notice | None = None,
) -> Order | None:
    """Record what the broker reported about an order; return the order if that changed it.

    Reports arrive more than once, from live events and from reconciliation, so executions are
    keyed by the broker's execution ID and the status moves only as ``next_status`` allows.
    """

    async with pool.connection() as connection, connection.transaction():
        cursor = await connection.execute(
            """SELECT status, quantity::float8, error FROM orders
               WHERE id = %s AND broker_account_id = %s FOR UPDATE""",
            (order_id, account_id),
        )
        order = await cursor.fetchone()
        # A Gateway may replay an order absent from this account's local ledger.
        if order is None:
            return None
        # What went wrong with an order that works on is over; an ended one keeps its reason.
        if error is None and order["status"] in FINAL_STATUSES:
            error = order["error"]
        if fills:
            async with connection.cursor() as cursor:
                # A repeated fill brings its commission, or for Futu the order's total so far.
                await cursor.executemany(
                    """
                    INSERT INTO executions
                        (exec_id, order_id, shares, price, commission, executed_at)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (exec_id) DO UPDATE SET
                        shares = excluded.shares, price = excluded.price,
                        commission = coalesce(excluded.commission, executions.commission),
                        executed_at = excluded.executed_at
                    """,
                    [
                        (
                            fill.exec_id,
                            order_id,
                            fill.shares,
                            fill.price,
                            fill.commission,
                            fill.executed_at,
                        )
                        for fill in fills
                    ],
                )
        cursor = await connection.execute(
            """
            SELECT coalesce(sum(shares), 0)::float8 AS filled,
                (sum(shares * price) / nullif(sum(shares), 0))::float8 AS average
            FROM executions WHERE order_id = %s
            """,
            (order_id,),
        )
        totals = await cursor.fetchone()
        status = next_status(order["status"], reported, totals["filled"], order["quantity"])
        cursor = await connection.execute(
            f"""
            UPDATE orders SET
                status = %(status)s, filled_quantity = %(filled)s, avg_fill_price = %(average)s,
                broker_order_id = coalesce(broker_order_id, %(broker_order_id)s),
                error = %(error)s::jsonb, updated_at = now()
            WHERE id = %(id)s AND (status, filled_quantity, avg_fill_price, broker_order_id, error)
                IS DISTINCT FROM (
                    %(status)s, %(filled)s::numeric, %(average)s::numeric,
                    coalesce(broker_order_id, %(broker_order_id)s), %(error)s::jsonb
                )
            RETURNING {_COLUMNS}
            """,
            {
                "id": order_id,
                "status": status,
                "filled": totals["filled"],
                "average": totals["average"],
                "broker_order_id": broker_order_id,
                "error": None if error is None else Jsonb(error),
            },
        )
        row = await cursor.fetchone()
    return Order(**row) if row else None
