"""Trade history: Tragent's own trades, those synced from IBKR or imported from the statements users
upload, and a CSV of them all.

An Activity Statement CSV holds many sections, each led by its own header row; only the stock
executions of its Trades section are imported. The original file stays in the object store, and
each trade is imported once however many overlapping statements arrive.

A statement has one row for what an order traded on a day, while Tragent and IBKR's API know each
fill. So the history adds an order's fills up to one trade, and leaves out a statement's row of a
trade it already has that way.

What a trade realized is measured against the average cost of its own book, commissions included:
each deployment has one, and everything traded by hand shares one per symbol. IBKR instead averages
a symbol's cost over the whole account, which mixes deployments of the same symbol.
"""

from __future__ import annotations

import asyncio
import csv
import io
from collections import defaultdict
from dataclasses import asdict, astuple, dataclass, fields
from datetime import UTC, datetime
from http import HTTPStatus
from math import copysign
from typing import Literal
from uuid import uuid4

from ib_async import Fill, RequestError

from tragent import accounts, gateway, ibkr, storage
from tragent.db import DatabaseConnection, DatabasePool
from tragent.notices import Refused, notice
from tragent.quant.sessions import EASTERN
from tragent.trading.orders import Side

MAX_STATEMENT_BYTES = 10 * 1024 * 1024
# IBKR writes statements in the language of the user's Client Portal; these are English and Chinese.
_TRADES = {"Trades", "交易"}
_STOCKS = {"Stocks", "股票"}
_COLUMNS = {
    "category": ("Asset Category", "资产分类"),
    "currency": ("Currency", "货币"),
    "symbol": ("Symbol", "代码"),
    "time": ("Date/Time", "日期/时间"),
    "quantity": ("Quantity", "数量"),
    "price": ("T. Price", "交易价格"),
    "commission": ("Comm/Fee", "佣金/税"),
}


@dataclass(frozen=True, slots=True)
class StatementTrade:
    symbol: str
    traded_at: datetime
    # Negative for a sale.
    quantity: float
    price: float
    commission: float


@dataclass(frozen=True, slots=True)
class Statement:
    id: int
    filename: str
    imported: int
    skipped: int


@dataclass(frozen=True, slots=True)
class Sync:
    # The trades that were not in the history before.
    added: int


@dataclass(frozen=True, slots=True)
class HistoryTrade:
    traded_at: datetime
    source: Literal["platform", "ibkr", "statement"]
    symbol: str
    side: Side
    quantity: float
    price: float
    commission: float | None
    # None for a trade that closed nothing, or sold by hand more than the history knows was bought.
    realized: float | None


@dataclass(slots=True)
class _Book:
    """Shares held and what they cost, commissions included; both negative for a short."""

    shares: float = 0.0
    cost: float = 0.0

    def trade(self, shares: float, price: float, commission: float) -> float | None:
        """Book a trade, negative for a sale, and return what the shares it closed realized."""

        side = copysign(1, shares)
        fee = commission / abs(shares)
        closed = min(abs(shares), abs(self.shares)) if shares * self.shares < 0 else 0.0
        realized = None
        if closed:
            average = self.cost / self.shares
            realized = closed * (side * (average - price) - fee)
            self.shares += side * closed
            self.cost += side * closed * average
        opened = shares - side * closed
        self.shares += opened
        self.cost += opened * price + abs(opened) * fee
        return realized


def parse_trades(text: str) -> list[StatementTrade]:
    trades: list[StatementTrade] = []
    columns: dict[str, int] | None = None
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 3 or row[0] not in _TRADES:
            continue
        if row[1] == "Header":
            columns = _column_indexes(row)
            continue
        # Order rows are executions; closed lots and subtotals repeat them.
        if row[1] != "Data" or row[2] != "Order" or columns is None:
            continue
        field = {name: row[index] for name, index in columns.items()}
        # The history adds up US stocks, in dollars.
        if field["category"] not in _STOCKS or field["currency"] != "USD":
            continue
        trades.append(
            StatementTrade(
                symbol=ibkr.own_symbol(field["symbol"]),
                # Statements state execution times in exchange time.
                traded_at=datetime.strptime(field["time"], "%Y-%m-%d, %H:%M:%S")
                .replace(tzinfo=EASTERN)
                .astimezone(UTC),
                quantity=_number(field["quantity"]),
                price=_number(field["price"]),
                # Statements show fees as negative amounts.
                commission=-_number(field["commission"]),
            )
        )
    if not trades:
        raise Refused(
            HTTPStatus.UNPROCESSABLE_CONTENT,
            notice("statement_without_trades"),
        )
    return trades


def _column_indexes(header: list[str]) -> dict[str, int] | None:
    """Where each field is, by its first column of either name, since a Chinese header repeats
    one; None for a header, such as that of forex trades, without every stock trade field."""

    indexes = {}
    for name, labels in _COLUMNS.items():
        index = next((i for i, label in enumerate(header) if label in labels), None)
        if index is None:
            return None
        indexes[name] = index
    return indexes


def import_statement(
    pool: DatabasePool, account: accounts.Account, filename: str, data: bytes
) -> Statement:
    """Keep the original file, and import each of its trades not already imported."""

    try:
        trades = parse_trades(data.decode("utf-8-sig"))
    except (ValueError, IndexError, csv.Error):
        # Not text, or a Trades section without the expected columns or numbers.
        raise Refused(HTTPStatus.UNPROCESSABLE_CONTENT, notice("statement_not_csv")) from None
    key = f"statements/{account.user_id}/{uuid4()}.csv"
    storage.put(key, data, "text/csv", download_name=filename)
    with pool.connection() as connection, connection.transaction():
        statement_id = connection.execute(
            """
            INSERT INTO statements (broker_account_id, filename, object_key, imported, skipped)
            VALUES (%s, %s, %s, 0, 0) RETURNING id
            """,
            (account.id, filename, key),
        ).fetchone()["id"]
        before = _outside_trades(connection, account.id)
        with connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO statement_trades (
                    broker_account_id, statement_id, symbol, traded_at, quantity, price, commission
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (broker_account_id, symbol, traded_at, quantity, price) DO NOTHING
                """,
                ((account.id, statement_id, *astuple(trade)) for trade in trades),
            )
        imported = _outside_trades(connection, account.id) - before
        row = connection.execute(
            """
            UPDATE statements SET imported = %s, skipped = %s WHERE id = %s
            RETURNING id, filename, imported, skipped
            """,
            (imported, len(trades) - imported, statement_id),
        ).fetchone()
    return Statement(**row)


def list_statements(pool: DatabasePool, account_id: int) -> list[Statement]:
    with pool.connection() as connection:
        rows = connection.execute(
            """
            SELECT id, filename, imported, skipped FROM statements
            WHERE broker_account_id = %s ORDER BY uploaded_at DESC
            """,
            (account_id,),
        )
        return [Statement(**row) for row in rows]


def statement_download_url(pool: DatabasePool, account_id: int, statement_id: int) -> str:
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT object_key FROM statements WHERE id = %s AND broker_account_id = %s",
            (statement_id, account_id),
        ).fetchone()
    if row is None:
        raise Refused(HTTPStatus.NOT_FOUND, notice("statement_not_found"))
    return storage.download_url(row["object_key"])


def sync_fills(pool: DatabasePool, account: accounts.Account) -> Sync:
    """Keep the fills of the last days that IBKR reports for orders Tragent did not place."""

    fills = asyncio.run(_recent_fills(*gateway.gateway_address(account.user_id)))
    with pool.connection() as connection, connection.transaction():
        before = _outside_trades(connection, account.id)
        with connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO synced_fills (
                    broker_account_id, exec_id, perm_id, symbol, side, shares, price, commission,
                    executed_at
                )
                SELECT
                    %(account)s, %(exec_id)s::text, %(perm_id)s, %(symbol)s, %(side)s, %(shares)s,
                    %(price)s, %(commission)s, %(executed_at)s
                WHERE NOT EXISTS (
                    SELECT 1 FROM executions e JOIN orders o ON o.id = e.order_id
                    WHERE e.exec_id = %(exec_id)s AND o.broker_account_id = %(account)s
                )
                ON CONFLICT (broker_account_id, exec_id) DO UPDATE SET commission = EXCLUDED.commission
                WHERE EXCLUDED.commission IS NOT NULL
                    AND synced_fills.commission IS DISTINCT FROM EXCLUDED.commission
                """,
                [
                    {
                        "account": account.id,
                        "exec_id": fill.execution.execId,
                        "perm_id": fill.execution.permId,
                        "symbol": ibkr.own_symbol(fill.contract.symbol),
                        "side": "buy" if fill.execution.side == "BOT" else "sell",
                        "shares": fill.execution.shares,
                        "price": fill.execution.price,
                        "commission": fill.commissionReport.commissionAndFees,
                        "executed_at": fill.execution.time,
                    }
                    for fill in fills
                    if fill.contract.secType == "STK"
                ],
            )
        return Sync(_outside_trades(connection, account.id) - before)


async def _recent_fills(host: str, port: int) -> list[Fill]:
    try:
        async with asyncio.timeout(ibkr.FILLS_TIMEOUT_SECONDS):
            with await ibkr.connect(host, port) as ib:
                ib.RaiseRequestErrors = True
                return await ibkr.recent_fills(ib)
    except RequestError:
        raise Refused(HTTPStatus.BAD_GATEWAY, notice("account_sync_failed")) from None
    except OSError:
        raise Refused(HTTPStatus.SERVICE_UNAVAILABLE, notice("gateway_not_connected")) from None


def trade_history(
    pool: DatabasePool, account_id: int, limit: int | None = None
) -> list[HistoryTrade]:
    """The trades the user holds here, newest first: the latest few, or every one."""

    with pool.connection() as connection:
        rows = connection.execute(
            _HISTORY + " ORDER BY traded_at", {"account": account_id}
        ).fetchall()
        splits = connection.execute(_SPLITS, {"account": account_id}).fetchall()
    trades = _with_realized(rows, splits)[::-1]
    return trades[:limit]


def _with_realized(rows: list[dict], splits: list[dict]) -> list[HistoryTrade]:
    """The trades, oldest first, with what each realized in its own book."""

    books: defaultdict[int | str, _Book] = defaultdict(_Book)
    trades = []
    for row in sorted(rows + splits, key=lambda row: row["traded_at"]):
        deployment_id = row.pop("deployment_id")
        if "shares" in row:
            books[deployment_id].shares += row["shares"]
            continue
        by_hand = deployment_id is None
        key = row["symbol"] if by_hand else deployment_id
        shares = row["quantity"] if row["side"] == "buy" else -row["quantity"]
        if by_hand and shares < 0 and books[key].shares < -shares:
            # Some of these shares were bought before the history begins, at an unknown cost.
            del books[key]
            realized = None
        else:
            realized = books[key].trade(shares, row["price"], row["commission"] or 0.0)
        trades.append(HistoryTrade(**row, realized=realized))
    return trades


def _outside_trades(connection: DatabaseConnection, account_id: int) -> int:
    """How many trades of the history Tragent did not place."""

    return connection.execute(
        f"SELECT count(*) AS total FROM ({_HISTORY}) history WHERE source <> 'platform'",
        {"account": account_id},
    ).fetchone()["total"]


_HISTORY = """
        WITH own AS (
            SELECT e.exec_id, o.id, o.deployment_id, o.symbol, o.side, e.shares, e.price,
                e.commission, e.executed_at
            FROM executions e JOIN orders o ON o.id = e.order_id WHERE o.broker_account_id = %(account)s
        ),
        fills AS (
            SELECT 'platform' AS source, * FROM own
            UNION ALL
            SELECT 'ibkr', exec_id, perm_id, NULL, symbol, side, shares, price, commission,
                executed_at
            FROM synced_fills s
            WHERE broker_account_id = %(account)s AND NOT EXISTS (
                SELECT 1 FROM own WHERE own.exec_id = s.exec_id
            )
        ),
        traded AS (
            SELECT source, deployment_id, symbol, side, min(executed_at) AS began,
                max(executed_at) AS traded_at,
                sum(shares) AS quantity, sum(shares * price) / sum(shares) AS price,
                sum(commission) AS commission
            FROM fills
            GROUP BY source, id, deployment_id, symbol, side,
                (executed_at AT TIME ZONE 'America/New_York')::date
        )
        SELECT traded_at, source, deployment_id, symbol, side, quantity::float8, price::float8,
            commission::float8
        FROM traded
        UNION ALL
        SELECT traded_at, 'statement', NULL, symbol, CASE WHEN quantity > 0 THEN 'buy' ELSE 'sell' END,
            abs(quantity)::float8, price::float8, commission::float8
        FROM statement_trades s
        WHERE broker_account_id = %(account)s AND NOT EXISTS (
            -- A statement rounds the price and cuts the time to the second.
            SELECT 1 FROM traded t
            WHERE t.symbol = s.symbol AND t.quantity = abs(s.quantity)
                AND (t.side = 'buy') = (s.quantity > 0)
                AND s.traded_at BETWEEN t.began - interval '1 second'
                    AND t.traded_at + interval '1 second'
                AND abs(t.price - s.price) < 0.01
        )
"""


# A deployment's splits change its shares before the session opens, and not what they cost.
_SPLITS = """
        SELECT a.deployment_id, a.shares::float8,
            a.ex_date::timestamp AT TIME ZONE 'America/New_York' AS traded_at
        FROM deployment_adjustments a JOIN deployments d ON d.id = a.deployment_id
        WHERE d.broker_account_id = %(account)s AND a.shares <> 0
"""


def history_csv(pool: DatabasePool, account_id: int) -> str:
    """The trade history as a CSV, newest trade first."""

    output = io.StringIO()
    writer = csv.DictWriter(output, [field.name for field in fields(HistoryTrade)])
    writer.writeheader()
    writer.writerows(
        {**asdict(trade), "traded_at": trade.traded_at.isoformat()}
        for trade in trade_history(pool, account_id)
    )
    return output.getvalue()


def _number(text: str) -> float:
    return float(text.replace(",", ""))
