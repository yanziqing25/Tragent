"""A deployment's own shares and cash, from its fills, dividends, and splits."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from math import floor, trunc

from psycopg import AsyncConnection

from tragent.db import AsyncDatabasePool, DatabaseConnection, DatabasePool
from tragent.quant.market_data import MarketDataDownloadError, MarketDataProvider
from tragent.trading.orders import Order


@dataclass(frozen=True, slots=True)
class Book:
    shares: float
    cash: float


def size(book: Book, weight: float, price: float, cost_rate: float) -> int:
    """Whole target shares, as the backtest sizes them.

    The target is a weight of the ledger's equity at the latest close, negative for a short,
    rounded toward no position. A buy or cover is scaled down to fit the cash, after costs.
    """
    target = trunc(weight * (book.cash + book.shares * price) / price)
    if target > book.shares:
        outlay = (target - book.shares) * price * (1 + cost_rate)
        if outlay > book.cash:
            target = floor(book.shares + (target - book.shares) * max(book.cash, 0.0) / outlay)
    return target


_BOOKS = """
SELECT deployment_id, sum(shares)::float8 AS shares, sum(cash)::float8 AS cash
FROM (
    SELECT o.deployment_id,
        CASE o.side WHEN 'buy' THEN e.shares ELSE -e.shares END AS shares,
        CASE o.side WHEN 'buy' THEN -e.shares * e.price ELSE e.shares * e.price END
            - coalesce(e.commission, 0) AS cash
    FROM executions e JOIN orders o ON o.id = e.order_id
    WHERE o.deployment_id = ANY(%(ids)s)
    UNION ALL
    SELECT deployment_id, shares, cash FROM deployment_adjustments
    WHERE deployment_id = ANY(%(ids)s)
) entries
GROUP BY deployment_id
"""


async def current_book(connection: AsyncConnection, deployment_id: int, capital: float) -> Book:
    cursor = await connection.execute(_BOOKS, {"ids": [deployment_id]})
    row = await cursor.fetchone()
    return Book(row["shares"], capital + row["cash"]) if row else Book(0, capital)


async def opens_position(pool: AsyncDatabasePool, order: Order) -> bool:
    """Whether a deployment's order opens a position rather than closing or cutting one."""

    async with pool.connection() as connection:
        held = (await current_book(connection, order.deployment_id, 0.0)).shares
    return not held or (held > 0) == (order.side == "buy")


def read_books(connection: DatabaseConnection, capitals: Mapping[int, float]) -> dict[int, Book]:
    """The shares and cash of each deployment's own fills, dividends and splits, by its id."""

    books = {deployment_id: Book(0.0, capital) for deployment_id, capital in capitals.items()}
    for row in connection.execute(_BOOKS, {"ids": list(capitals)}):
        deployment_id = row["deployment_id"]
        books[deployment_id] = Book(row["shares"], capitals[deployment_id] + row["cash"])
    return books


def read_book(connection: DatabaseConnection, deployment_id: int, capital: float) -> Book:
    return read_books(connection, {deployment_id: capital})[deployment_id]


def book_actions(
    pool: DatabasePool,
    provider: MarketDataProvider,
    deployment_id: int,
    symbol: str,
    began: date,
    latest: date,
) -> None:
    """Book each dividend and split since the deployment began on the shares held before it."""
    entries = _share_entries(pool, deployment_id)
    if not entries:
        return
    try:
        actions = provider.get_corporate_actions(symbol, began, latest)
    except MarketDataDownloadError:
        # A later morning books what this one could not download.
        return
    booked = {day for day, _shares, adjustment in entries if adjustment}
    changes = [(day, shares) for day, shares, _adjustment in entries]
    new = []
    for ex_date, dividend, split in actions.itertuples():
        day = ex_date.date()
        held = sum(shares for d, shares in changes if d < day)
        if day in booked or held == 0:
            continue
        # A split's fractional share is settled in cash, which is left out; a short pays the
        # dividend.
        shares = trunc(held * split) - held if split else 0.0
        new.append((day, shares, held * dividend))
        changes.append((day, shares))
    if new:
        _save_adjustments(pool, deployment_id, new)


def _share_entries(pool: DatabasePool, deployment_id: int) -> list[tuple[date, float, bool]]:
    """Each change of the deployment's shares by session: fills, then booked dividends and splits."""
    with pool.connection() as connection:
        rows = connection.execute(
            """
            SELECT (e.executed_at AT TIME ZONE 'America/New_York')::date AS day,
                (CASE o.side WHEN 'buy' THEN e.shares ELSE -e.shares END)::float8 AS shares,
                false AS adjustment
            FROM executions e JOIN orders o ON o.id = e.order_id
            WHERE o.deployment_id = %(id)s
            UNION ALL
            SELECT ex_date, shares::float8, true FROM deployment_adjustments
            WHERE deployment_id = %(id)s
            """,
            {"id": deployment_id},
        ).fetchall()
    return [(row["day"], row["shares"], row["adjustment"]) for row in rows]


def _save_adjustments(
    pool: DatabasePool, deployment_id: int, rows: list[tuple[date, float, float]]
) -> None:
    with pool.connection() as connection, connection.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO deployment_adjustments (deployment_id, ex_date, shares, cash)
            VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING
            """,
            [(deployment_id, *row) for row in rows],
        )
