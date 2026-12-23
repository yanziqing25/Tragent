"""Research results deployed to trade a paper account, from deploying one to stopping it.

A deployment freezes a policy: the strategy a research task selected on one symbol. It trades on
its own ledger, the capital plus the cash and shares of its own fills, so gains compound and
nothing else in the account is touched. ``deployment_runs`` does the trading.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from http import HTTPStatus
from time import monotonic, sleep
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

from confluent_kafka import Producer
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb
from redis import Redis

from tragent import accounts
from tragent.db import AsyncDatabasePool, DatabaseConnection, DatabasePool
from tragent.notices import Notice, Refused, notice
from tragent.quant.events import next_earnings
from tragent.quant.models import IntradayRsiConfig
from tragent.quant.sessions import EASTERN, XNYS, us_session
from tragent.research.reporting import ResearchReportView
from tragent.trading import messaging, orders
from tragent.trading.deployment_ledger import read_book, read_books
from tragent.trading.deployment_targets import Policy

logger = logging.getLogger(__name__)

# Long enough for a broker to confirm cancellations; an unreachable one never will.
_CANCEL_WAIT_SECONDS = 10
_POLL_SECONDS = 0.25
Status = Literal["active", "paused", "stopped"]
# Early enough for the market-on-open orders to go out well before the opening auction closes.
RUN_TIME = (8, 0)
FUTU_RUN_TIME = (9, 30)

_COLUMNS = """
    d.id, d.user_id, d.thread_id, d.policy, d.capital::float8, d.status, d.created_at,
    d.broker_account_id,
    (SELECT broker FROM broker_accounts WHERE id = d.broker_account_id) AS broker
"""


@dataclass(frozen=True, slots=True)
class Deployment:
    id: int
    user_id: int
    thread_id: str
    policy: Policy
    capital: float
    status: Status
    created_at: datetime
    broker_account_id: int
    broker: accounts.BrokerName


@dataclass(frozen=True, slots=True)
class MissedOrder:
    """The latest run's order, which ended without a fill."""

    side: orders.Side
    quantity: float
    error: Notice | None


@dataclass(frozen=True, slots=True)
class DeploymentView(Deployment):
    # The ledger and its backtest at the latest run's closes; None before the first run.
    equity: float | None
    replay_equity: float | None
    # Every run's ledger and backtest equity, oldest first, which the list draws.
    equity_curve: list[float]
    replay_curve: list[float]
    # The shares of the symbol the deployment's ledger holds.
    shares: float
    # The latest run's session and why it held back, if it did, or its order if none of it filled.
    last_session: date | None
    last_note: Notice | None
    missed_order: MissedOrder | None
    # Whether a running deployment that avoids earnings has no confirmed date for the next one,
    # so it will not go flat before it.
    earnings_unknown: bool


@dataclass(frozen=True, slots=True)
class Run:
    session: date
    # The ledger at the latest close before the run traded, and the backtest since the first run.
    equity: float | None
    replay_equity: float | None
    note: Notice | None
    # A rebalancing run's target shares and the shares held before it; None on a run that held.
    target_shares: int | None
    held_shares: float | None
    order_status: orders.Status | None
    # The session's open, read the next morning, which the fill is measured against.
    open_price: float | None
    fill_price: float | None
    # The session's finished orders that traded, and those that ended without trading.
    filled_orders: int
    missed_orders: int


def deploy(
    pool: DatabasePool,
    user_id: int,
    thread_id: str,
    report: ResearchReportView,
    capital: float,
    broker_account_id: int,
) -> Deployment:
    """Deploy the strategy a research task selected and its Critic accepted, unless the task's
    result is already deployed and not stopped."""

    # Only a study the Critic accepted has a selected candidate.
    if report.selected_candidate_id is None:
        raise Refused(HTTPStatus.CONFLICT, notice("deploy_not_accepted"))
    policy = _policy(report)
    account = next(
        (a for a in accounts.linked_accounts(pool, user_id) if a.id == broker_account_id), None
    )
    if account is None:
        raise Refused(HTTPStatus.CONFLICT, notice("account_not_linked"))
    if account.environment != "paper" or (account.broker == "futu" and policy.bar_interval != "1d"):
        raise Refused(HTTPStatus.CONFLICT, notice("broker_unsupported"))
    snapshot, _synced_at = accounts.last_snapshot(pool, account.id)
    available = (snapshot and snapshot.balances.available_funds) or 0
    if capital > available:
        raise Refused(
            HTTPStatus.CONFLICT,
            notice("deploy_capital_exceeds_funds", available=f"{available:,.2f}"),
        )
    try:
        with pool.connection() as connection:
            if account.broker == "futu" and _opposes_another(connection, account.id, policy):
                raise Refused(HTTPStatus.CONFLICT, notice("deploy_opposite", symbol=policy.symbol))
            row = connection.execute(
                f"""
                INSERT INTO deployments AS d (user_id, thread_id, policy, capital, broker_account_id)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING {_COLUMNS}
                """,
                (user_id, thread_id, Jsonb(policy.model_dump(mode="json")), capital, account.id),
            ).fetchone()
    except UniqueViolation:
        raise Refused(HTTPStatus.CONFLICT, notice("deploy_already_deployed")) from None
    return _deployment(row)


def _policy(report: ResearchReportView) -> Policy:
    candidate = next(c for c in report.candidates if c.id == report.selected_candidate_id)
    return Policy(
        costs=report.costs,
        symbol=report.symbol,
        strategy=candidate.rule or IntradayRsiConfig(policy=candidate.strategy_name),
        direction=report.direction,
        bar_interval=report.bar_interval,
        avoid_earnings=report.avoid_earnings,
        avoid_fed_decisions=report.avoid_fed_decisions,
    )


def _opposes_another(connection: DatabaseConnection, account_id: int, policy: Policy) -> bool:
    """Whether another deployment on the account may hold the other side of the symbol.

    Futu nets an account's shares and refuses a sale beyond them, so one side's close could be
    refused while the other side holds. A two-way strategy takes both sides.
    """

    row = connection.execute(
        """SELECT 1 FROM deployments WHERE broker_account_id = %s AND status <> 'stopped'
           AND policy->>'symbol' = %s AND (policy->>'direction' <> %s OR %s = 'both')""",
        (account_id, policy.symbol, policy.direction, policy.direction),
    ).fetchone()
    return row is not None


def list_deployments(pool: DatabasePool, user_id: int) -> list[DeploymentView]:
    with pool.connection() as connection:
        rows = connection.execute(
            f"""
            SELECT {_COLUMNS}, curve.*, last.*
            FROM deployments d
            CROSS JOIN LATERAL (
                SELECT
                    coalesce(array_agg(equity::float8 ORDER BY session)
                        FILTER (WHERE equity IS NOT NULL), '{{}}') AS equity_curve,
                    coalesce(array_agg(replay_equity::float8 ORDER BY session)
                        FILTER (WHERE replay_equity IS NOT NULL), '{{}}') AS replay_curve
                FROM deployment_runs WHERE deployment_id = d.id
            ) curve
            LEFT JOIN LATERAL (
                SELECT r.session AS last_session, r.note AS last_note,
                    CASE WHEN o.status IN ('cancelled', 'rejected') AND o.filled_quantity = 0
                        THEN jsonb_build_object(
                            'side', o.side, 'quantity', o.quantity, 'error', o.error)
                    END AS missed_order
                FROM deployment_runs r LEFT JOIN orders o ON o.id = r.order_id
                WHERE r.deployment_id = d.id ORDER BY r.session DESC LIMIT 1
            ) last ON true
            WHERE d.user_id = %s ORDER BY d.created_at DESC
            """,
            (user_id,),
        ).fetchall()
        books = read_books(connection, {row["id"]: row["capital"] for row in rows})
    return [_view(row, books[row["id"]].shares) for row in rows]


def _view(row: dict, shares: float) -> DeploymentView:
    policy, missed = Policy.model_validate(row["policy"]), row["missed_order"]
    return DeploymentView(
        **row | {"policy": policy, "missed_order": MissedOrder(**missed) if missed else None},
        equity=row["equity_curve"][-1] if row["equity_curve"] else None,
        replay_equity=row["replay_curve"][-1] if row["replay_curve"] else None,
        shares=shares,
        earnings_unknown=row["status"] != "stopped"
        and policy.avoid_earnings
        and _next_earnings(policy.symbol) is None,
    )


def _next_earnings(symbol: str) -> datetime | None:
    """The next earnings release, or None also while Yahoo does not answer, so the list still
    shows."""

    try:
        return next_earnings(symbol)
    except Exception:
        logger.exception("Reading %s's next earnings date failed", symbol)
        return None


def get_deployment(pool: DatabasePool, deployment_id: int) -> Deployment | None:
    with pool.connection() as connection:
        row = connection.execute(
            f"SELECT {_COLUMNS} FROM deployments d WHERE d.id = %s", (deployment_id,)
        ).fetchone()
    return _deployment(row) if row else None


def active_deployments(pool: DatabasePool, broker: accounts.BrokerName) -> list[Deployment]:
    with pool.connection() as connection:
        rows = connection.execute(
            f"""SELECT * FROM (SELECT {_COLUMNS} FROM deployments d WHERE d.status = 'active') active
                WHERE broker = %s ORDER BY id""",
            (broker,),
        )
        return [_deployment(row) for row in rows]


async def minute_deployments(pool: AsyncDatabasePool) -> list[Deployment]:
    """The active deployments that trade on minute bars."""

    async with pool.connection() as connection:
        rows = await connection.execute(
            f"""SELECT {_COLUMNS} FROM deployments d
                WHERE d.status = 'active' AND d.policy->>'bar_interval' = '1m' ORDER BY d.id"""
        )
        return [_deployment(row) async for row in rows]


def _deployment(row: dict) -> Deployment:
    return Deployment(**row | {"policy": Policy.model_validate(row["policy"])})


def list_runs(pool: DatabasePool, deployment_id: int) -> list[Run]:
    with pool.connection() as connection:
        rows = connection.execute(
            """
            SELECT r.session, r.equity::float8, r.replay_equity::float8, r.note,
                r.target_shares, r.held_shares::float8,
                o.status AS order_status, r.open_price::float8,
                o.avg_fill_price::float8 AS fill_price, placed.filled_orders, placed.missed_orders
            FROM deployment_runs r LEFT JOIN orders o ON o.id = r.order_id
            CROSS JOIN LATERAL (
                SELECT count(*) FILTER (WHERE filled_quantity > 0) AS filled_orders,
                    count(*) FILTER (
                        WHERE status IN ('cancelled', 'rejected') AND filled_quantity = 0
                    ) AS missed_orders
                FROM orders
                WHERE deployment_id = r.deployment_id
                    AND (created_at AT TIME ZONE 'America/New_York')::date = r.session
            ) placed
            WHERE r.deployment_id = %s ORDER BY r.session DESC
            """,
            (deployment_id,),
        )
        return [Run(**row) for row in rows]


def set_status(pool: DatabasePool, deployment_id: int, status: Status, was: Status) -> bool:
    with pool.connection() as connection:
        return _move(connection, deployment_id, status, (was,))


def _move(
    connection: DatabaseConnection, deployment_id: int, status: Status, was: tuple[Status, ...]
) -> bool:
    moved = connection.execute(
        "UPDATE deployments SET status = %s WHERE id = %s AND status = ANY(%s)",
        (status, deployment_id, list(was)),
    )
    return moved.rowcount == 1


def stop(
    pool: DatabasePool,
    producer: Producer,
    redis: Redis,
    deployment: Deployment,
    *,
    close_positions: bool,
) -> None:
    """Cancel the deployment's orders, then stop it and close its position if asked to.

    What refuses the second step leaves the deployment paused.
    """

    def working(connection: DatabaseConnection) -> list[orders.Order]:
        account = orders.working_orders(connection, deployment.broker_account_id)
        return [order for order in account if order.deployment_id == deployment.id]

    with pool.connection() as connection, connection.transaction():
        if not _move(connection, deployment.id, "paused", ("active", "paused")):
            raise Refused(HTTPStatus.CONFLICT, notice("deployment_stopped"))
        cancelling = working(connection)
    # No row stays locked during the wait, since the broker records the cancellations.
    _cancel(pool, producer, cancelling)
    with pool.connection() as connection, connection.transaction():
        # From here on no other request or bar can order for the deployment.
        if not _move(connection, deployment.id, "stopped", ("paused",)):
            raise Refused(HTTPStatus.CONFLICT, notice("deployment_changed"))
        if working(connection):
            raise Refused(HTTPStatus.CONFLICT, notice("deployment_orders_working"))
        shares = read_book(connection, deployment.id, deployment.capital).shares
        if not close_positions or not shares:
            return
        if deployment.broker == "futu" and us_session(datetime.now(UTC)) != "regular":
            raise Refused(HTTPStatus.CONFLICT, notice("futu_hours"))
        if not accounts.connection_status(redis, deployment.broker_account_id).connected:
            code = "futu_unavailable" if deployment.broker == "futu" else "gateway_not_connected"
            raise Refused(HTTPStatus.CONFLICT, notice(code))
        request = order_request(deployment, -shares, "close", "market")
        row = connection.execute(
            orders.INSERT_ORDER, request.insert_params(deployment.user_id, deployment.id)
        ).fetchone()
        closing = orders.Order(**row)
    messaging.send_commands(producer, [closing], "place")


def _cancel(pool: DatabasePool, producer: Producer, working: list[orders.Order]) -> bool:
    """Cancel these orders, and return whether the broker confirmed that all of them ended."""

    deadline = monotonic() + _CANCEL_WAIT_SECONDS
    messaging.send_commands(producer, working, "cancel")
    ids = [order.id for order in working]
    while orders.still_working(pool, ids):
        if monotonic() >= deadline:
            return False
        sleep(_POLL_SECONDS)
    return True


def pause_all(pool: DatabasePool, producer: Producer, user_id: int) -> None:
    """Pause every active deployment and cancel the orders they have working."""

    with pool.connection() as connection, connection.transaction():
        connection.execute(
            "UPDATE deployments SET status = 'paused' WHERE user_id = %s AND status = 'active'",
            (user_id,),
        )
        working = orders.deployed_orders(connection, user_id)
    messaging.send_commands(producer, working, "cancel")


def wind_down(pool: DatabasePool, producer: Producer, account_id: int) -> bool:
    """Stop all trading on an account, and return whether every order on it ended."""

    with pool.connection() as connection:
        connection.execute(
            """UPDATE deployments SET status = 'stopped'
               WHERE broker_account_id = %s AND status <> 'stopped'""",
            (account_id,),
        )
        working = orders.working_orders(connection, account_id)
    return _cancel(pool, producer, working)


def abandon_working_orders(pool: DatabasePool, producer: Producer, account_id: int) -> None:
    """End the orders still open after unlinking, since no Gateway will report on them again."""

    for order in orders.abandon(pool, account_id, notice("gateway_not_connected")):
        messaging.publish_event(producer, order)


def buy_limit(pool: DatabasePool, user_id: int) -> float | None:
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT daily_buy_limit::float8 FROM users WHERE id = %s", (user_id,)
        ).fetchone()
    return row["daily_buy_limit"]


def set_buy_limit(pool: DatabasePool, user_id: int, limit: float | None) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE users SET daily_buy_limit = %s WHERE id = %s", (limit, user_id))


# What a user's deployments bought in a session, at the closes they sized on.
BOUGHT = """
    SELECT coalesce(sum(r.bought), 0)::float8 AS bought
    FROM deployment_runs r JOIN deployments d ON d.id = r.deployment_id
    WHERE d.user_id = %(user_id)s AND r.session = %(session)s
"""


def bought(pool: DatabasePool, user_id: int, session: date) -> float:
    with pool.connection() as connection:
        row = connection.execute(BOUGHT, {"user_id": user_id, "session": session}).fetchone()
    return row["bought"]


def next_run(now: datetime, run_time: tuple[int, int] = RUN_TIME) -> datetime:
    """The next morning run at or after ``now``."""

    local = now.astimezone(EASTERN)
    day = local.date()
    if local.time() > time(*run_time):
        day += timedelta(days=1)
    session = XNYS.date_to_session(day, direction="next")
    return datetime(session.year, session.month, session.day, *run_time, tzinfo=EASTERN)


def order_request(
    deployment: Deployment,
    change: float,
    purpose: str,
    order_type: orders.OrderType,
    limit_price: float | None = None,
) -> orders.OrderRequest:
    """An order changing the deployment's shares, whose key is the same for the same purpose."""

    return orders.OrderRequest(
        client_order_id=uuid5(NAMESPACE_URL, f"tragent:deployment:{deployment.id}:{purpose}"),
        broker_account_id=deployment.broker_account_id,
        symbol=deployment.policy.symbol,
        side="buy" if change > 0 else "sell",
        order_type=order_type,
        quantity=int(abs(change)),
        limit_price=None if limit_price is None else round(limit_price, 2),
    )
