"""The trading of active deployments, each morning or on every minute bar.

A daily deployment reads its policy's target weight on the latest completed daily bar each morning
and sizes it on its own ledger. The trade goes out as a market-on-open order; the session's open is
kept beside its fill, to show how far it landed from it. A strategy rebalances when its weight
changes, as in the backtest; a run whose target was not reached, say an unfilled order, trades again
the next morning. A minute deployment does the same on each completed bar of the session.

Each morning also replays the policy as a backtest from the deployment's first run, on the same
prices the run read, and keeps its equity beside the ledger's. The gap between the two is the
reconciliation: whole shares and sizing at the close cost a little, while a decision the backtest
makes differently on later data, or a missed or delayed run, shows as a larger gap.

Dividends and splits reach the account without a fill, so each morning books those of the
shares the deployment held on each ex-date since it began: a dividend as cash, a split as shares.

One run per session, and order keys derived from the session, mean a repeated run finds what it
already did.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from functools import partial
from math import isclose, isfinite
from time import monotonic, sleep
from typing import Literal

import numpy as np
import pandas as pd
from confluent_kafka import Producer
from psycopg.types.json import Jsonb

from tragent import accounts, gateway
from tragent.db import AsyncDatabasePool, DatabasePool
from tragent.notices import Notice, notice
from tragent.quant.bar_cache import CachedMinuteBars
from tragent.quant.market_data import MarketDataProvider, download_minutes
from tragent.quant.sessions import EASTERN, XNYS, latest_completed_us_market_session
from tragent.trading import messaging, orders
from tragent.trading.deployment_ledger import Book, book_actions, current_book, read_book, size
from tragent.trading.deployment_targets import minute_replay, strategy_targets
from tragent.trading.deployments import BOUGHT, Deployment, active_deployments, order_request

logger = logging.getLogger(__name__)

# Longer than any order takes to fill at the open, or to end as unsent or lost.
_CLOSE_WAIT_SECONDS = 120
_POLL_SECONDS = 0.25
# IBKR takes no market orders outside regular hours, so a decision on a session's last bar goes
# out as a limit this far past its close, which a fill at the best price available still meets.
_AFTER_HOURS_REACH = 0.01


@dataclass(frozen=True, slots=True)
class _Rebalance:
    """The latest run that set a target."""

    session: date
    weight: float
    shares: int
    opened: bool
    # An order the broker has not finished with.
    working: bool


@dataclass(frozen=True, slots=True)
class _Reversal:
    """A run that closes one side first and opens the other once that has filled."""

    deployment: Deployment
    session: date
    closing: orders.Order
    # The change of shares that opens the new side.
    opening: float


@dataclass(frozen=True, slots=True)
class _Budget:
    """What a deployment may still buy with."""

    # The account's available funds as last synced.
    funds: float
    # What all the user's deployments may buy in a session, if capped, and have bought in this one.
    daily_buy_limit: float | None
    bought: float


_BUDGET = f"""
    SELECT coalesce((a.snapshot #>> '{{balances,available_funds}}')::float8, 0) AS funds,
        u.daily_buy_limit::float8, ({BOUGHT})
    FROM broker_accounts a JOIN users u ON u.id = a.user_id WHERE a.id = %(account_id)s
"""


def run_all(
    pool: DatabasePool,
    producer: Producer,
    provider: MarketDataProvider,
    session: date,
    broker: accounts.BrokerName,
) -> None:
    """Run every active deployment on a broker for this session, if the market opens that day."""

    if not XNYS.is_session(session):
        return
    reversals = []
    for deployment in active_deployments(pool, broker):
        try:
            if deployment.policy.bar_interval == "1m":
                value_minute(pool, provider, deployment)
            elif reversal := run(pool, producer, provider, deployment, session):
                reversals.append(reversal)
        except Exception:
            # One deployment's failure, such as a missing download, must not stop the others.
            logger.exception("Running deployment %s failed", deployment.id)
    deadline = monotonic() + _CLOSE_WAIT_SECONDS
    for reversal in reversals:
        try:
            _open_other_side(pool, producer, reversal, deadline)
        except Exception:
            logger.exception("Reversing deployment %s failed", reversal.deployment.id)


def run(
    pool: DatabasePool,
    producer: Producer,
    provider: MarketDataProvider,
    deployment: Deployment,
    session: date,
) -> _Reversal | None:
    """Trade to the policy's targets on the latest completed bar, once for this session.

    Futu refuses to sell more shares than the account holds, so there a change from long to short
    or back closes the old side here, and the reversal returned opens the new one."""

    if _ran(pool, deployment.id, session):
        return None
    record = partial(_record, pool, deployment.id, session)
    latest = latest_completed_us_market_session()
    last = _last_rebalance(pool, deployment.id)
    if last is not None and last.working:
        # Trading again before they end could buy or sell the same shares twice.
        record(note=notice("run_waiting_on_orders", session=str(last.session)))
        return None
    policy = deployment.policy
    # The replay starts where the ledger did: the first run that could value it.
    first = _first_session(pool, deployment.id) or session
    targets = strategy_targets(provider, policy, latest, first, deployment.capital)
    bars = targets.bars
    if pd.Timestamp(latest) not in bars.index or not isfinite(bars["close"].iloc[-1]):
        record(note=notice("run_no_daily_bar", session=str(latest)))
        return None
    if last is not None and not last.opened:
        _set_open(pool, deployment.id, last.session, bars["open"])
    book_actions(pool, provider, deployment.id, policy.symbol, deployment.created_at.date(), latest)
    mark = float(bars["close"].iloc[-1])
    with pool.connection() as connection:
        book = read_book(connection, deployment.id, deployment.capital)
        budget = _Budget(
            **connection.execute(_BUDGET, _budget_params(deployment, session)).fetchone()
        )
    record = partial(
        record, equity=book.cash + book.shares * mark, replay_equity=targets.replay_equity
    )
    if not _rebalances(targets.weight, last, book):
        record()
        return None
    target, change, outlay, note = _trade(deployment, book, targets.weight, mark, budget)
    opening = 0.0
    if deployment.broker == "futu" and book.shares * (book.shares + change) < 0:
        change, opening = -book.shares, book.shares + change
    order_type = "market" if deployment.broker == "futu" else "moo"
    order = _place(pool, producer, deployment, change, str(session), order_type) if change else None
    record(
        note=note,
        target_weight=targets.weight,
        target_shares=target,
        held_shares=book.shares,
        order_id=order.id if order else None,
        bought=outlay if order else 0.0,
    )
    return _Reversal(deployment, session, order, opening) if order and opening else None


def _open_other_side(
    pool: DatabasePool, producer: Producer, reversal: _Reversal, deadline: float
) -> None:
    """Open a reversal's new side once its old one is closed; otherwise the next run tries again."""

    closing = reversal.closing.id
    while orders.still_working(pool, [closing]) and monotonic() < deadline:
        sleep(_POLL_SECONDS)
    order = note = None
    if orders.get_order(pool, closing).status == "filled":
        purpose = f"{reversal.session}:open"
        order = _place(pool, producer, reversal.deployment, reversal.opening, purpose, "market")
    else:
        note = notice("run_not_reversed")
    with pool.connection() as connection:
        connection.execute(
            """UPDATE deployment_runs SET order_id = coalesce(%s, order_id), note = coalesce(%s, note)
            WHERE deployment_id = %s AND session = %s""",
            (
                order.id if order else None,
                Jsonb(note) if note else None,
                reversal.deployment.id,
                reversal.session,
            ),
        )


async def trade_minute(
    pool: AsyncDatabasePool,
    deployment: Deployment,
    previous: float,
    weight: float,
    mark: float,
    bar: pd.Timestamp,
    *,
    after_close: bool,
) -> orders.Order | None:
    """Trade toward the weight decided on a completed minute bar, and return the new order.

    The strategies hold all of a side or nothing, so the ledger reaches the weight once it holds
    the weight's side. A position opens only on the bar the strategy enters it, since by a later
    bar its moment has passed; an exit trades on any bar, so one whose order did not fill is sold
    again. Nothing trades while the deployment's last order is working. The decision on a
    session's last bar trades after hours, as a limit order around that bar's close.
    """

    session = bar.tz_convert(EASTERN).date()
    async with pool.connection() as connection, connection.transaction():
        active = await connection.execute(orders.LOCK_ACTIVE, (deployment.id,))
        if not await active.fetchone():
            return None
        working = await connection.execute(
            f"SELECT 1 FROM orders WHERE deployment_id = %s AND {orders.WORKING} LIMIT 1",
            (deployment.id,),
        )
        if await working.fetchone():
            return None
        book = await current_book(connection, deployment.id, deployment.capital)
        if np.sign(book.shares) == np.sign(weight):
            return None
        if weight == previous:
            # Too late to open the position, so only close what the ledger holds.
            if not book.shares:
                return None
            weight = 0.0
        cursor = await connection.execute(_BUDGET, _budget_params(deployment, session))
        budget = _Budget(**await cursor.fetchone())
        _target, change, outlay, note = _trade(deployment, book, weight, mark, budget)
        order = None
        if change:
            purpose = f"minute:{bar.isoformat()}"
            if after_close:
                reach = _AFTER_HOURS_REACH if change > 0 else -_AFTER_HOURS_REACH
                request = order_request(deployment, change, purpose, "limit", mark * (1 + reach))
            else:
                request = order_request(deployment, change, purpose, "market")
            cursor = await connection.execute(
                orders.INSERT_ORDER, request.insert_params(deployment.user_id, deployment.id)
            )
            row = await cursor.fetchone()
            if row is None:
                # A feed that started over decided on this bar before.
                return None
            order = orders.Order(**row)
        await connection.execute(
            _ADD_TO_RUN, _run_params(deployment.id, session, note=note, bought=outlay)
        )
    return order


async def no_realtime(pool: AsyncDatabasePool, deployment_id: int, session: date) -> None:
    """Note that no Gateway had the real-time bars this deployment trades on."""

    async with pool.connection() as connection:
        await connection.execute(
            _ADD_TO_RUN, _run_params(deployment_id, session, note=notice("run_no_realtime"))
        )


def value_minute(pool: DatabasePool, provider: MarketDataProvider, deployment: Deployment) -> None:
    """Value a minute deployment's ledger, and the backtest of its decisions, at the latest close,
    as a daily run does each morning, and book the dividends and splits since it began."""

    latest = latest_completed_us_market_session()
    began = deployment.created_at.astimezone(EASTERN).date()
    if latest < began:
        return
    first = _first_session(pool, deployment.id) or latest
    download = partial(download_minutes, gateway.gateway_address(deployment.user_id))
    mark, replay = minute_replay(
        provider,
        CachedMinuteBars(pool, download, provider),
        deployment.policy,
        first,
        latest,
        deployment.capital,
    )
    book_actions(pool, provider, deployment.id, deployment.policy.symbol, began, latest)
    with pool.connection() as connection:
        book = read_book(connection, deployment.id, deployment.capital)
        connection.execute(
            _ADD_TO_RUN,
            _run_params(
                deployment.id,
                latest,
                equity=book.cash + book.shares * mark,
                replay_equity=replay,
            ),
        )


def _budget_params(deployment: Deployment, session: date) -> dict:
    return dict(
        account_id=deployment.broker_account_id, user_id=deployment.user_id, session=session
    )


def _trade(
    deployment: Deployment, book: Book, weight: float, mark: float, budget: _Budget
) -> tuple[int, float, float, Notice | None]:
    """The target shares, the change of shares the budget allows, what it buys at ``mark``, and why
    it holds back, if it does."""

    target = size(book, weight, mark, deployment.policy.costs.cost_rate)
    change = target - book.shares
    if change <= 0:
        return target, change, 0.0, None
    # Buying back a short lowers the risk, so the budget holds back only the rest of a buy.
    cover = min(change, max(-book.shares, 0.0))
    outlay = (change - cover) * mark
    limit = budget.daily_buy_limit
    if change * mark > budget.funds:
        return target, cover, 0.0, notice("run_funds_short")
    if limit is not None and budget.bought + outlay > limit:
        return target, cover, 0.0, notice("run_buy_limit", limit=limit)
    return target, change, outlay, None


def _rebalances(weight: float, last: _Rebalance | None, book: Book) -> bool:
    if last is None:
        return weight != 0
    return not isclose(weight, last.weight) or not isclose(book.shares, last.shares)


def _last_rebalance(pool: DatabasePool, deployment_id: int) -> _Rebalance | None:
    with pool.connection() as connection:
        row = connection.execute(
            f"""
            SELECT r.session, r.target_weight::float8 AS weight, r.target_shares AS shares,
                r.open_price IS NOT NULL AS opened, coalesce({orders.WORKING}, false) AS working
            FROM deployment_runs r LEFT JOIN orders o ON o.id = r.order_id
            WHERE r.deployment_id = %s AND r.target_shares IS NOT NULL
            ORDER BY r.session DESC LIMIT 1
            """,
            (deployment_id,),
        ).fetchone()
    return _Rebalance(**row) if row else None


def _set_open(pool: DatabasePool, deployment_id: int, session: date, opens: pd.Series) -> None:
    """Keep the open of the last rebalance's session, which its fill is measured against."""
    day = pd.Timestamp(session)
    if day not in opens.index or not isfinite(opens[day]):
        return
    with pool.connection() as connection:
        connection.execute(
            "UPDATE deployment_runs SET open_price = %s WHERE deployment_id = %s AND session = %s",
            (float(opens[day]), deployment_id, session),
        )


def _place(
    pool: DatabasePool,
    producer: Producer,
    deployment: Deployment,
    change: float,
    purpose: str,
    order_type: Literal["market", "moo"],
) -> orders.Order | None:
    request = order_request(deployment, change, purpose, order_type)
    order, created = orders.create_order(pool, deployment.user_id, request, deployment.id)
    if created:
        messaging.send_commands(producer, [order], "place")
    return order


def _first_session(pool: DatabasePool, deployment_id: int) -> date | None:
    """The first session the deployment's ledger was valued, where its replay starts."""
    with pool.connection() as connection:
        row = connection.execute(
            """
            SELECT min(session) AS first FROM deployment_runs
            WHERE deployment_id = %s AND equity IS NOT NULL
            """,
            (deployment_id,),
        ).fetchone()
    return row["first"]


def _ran(pool: DatabasePool, deployment_id: int, session: date) -> bool:
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT 1 FROM deployment_runs WHERE deployment_id = %s AND session = %s",
            (deployment_id, session),
        ).fetchone()
    return row is not None


_RUN = """
    INSERT INTO deployment_runs (
        deployment_id, session, equity, replay_equity, note,
        target_weight, target_shares, held_shares, order_id, bought
    ) VALUES (
        %(deployment_id)s, %(session)s, %(equity)s, %(replay_equity)s, %(note)s,
        %(target_weight)s, %(target_shares)s, %(held_shares)s, %(order_id)s, %(bought)s
    ) ON CONFLICT (deployment_id, session)
"""
# A minute deployment's run gathers what each bar of the session did, and its value at the close.
_ADD_TO_RUN = f"""{_RUN} DO UPDATE SET
    equity = coalesce(excluded.equity, deployment_runs.equity),
    replay_equity = coalesce(excluded.replay_equity, deployment_runs.replay_equity),
    note = coalesce(excluded.note, deployment_runs.note),
    bought = deployment_runs.bought + excluded.bought
"""


def _run_params(
    deployment_id: int,
    session: date,
    *,
    equity: float | None = None,
    replay_equity: float | None = None,
    note: Notice | None = None,
    target_weight: float | None = None,
    target_shares: int | None = None,
    held_shares: float | None = None,
    order_id: int | None = None,
    bought: float = 0.0,
) -> dict:
    return dict(
        deployment_id=deployment_id,
        session=session,
        equity=equity,
        replay_equity=replay_equity,
        note=Jsonb(note) if note else None,
        target_weight=target_weight,
        target_shares=target_shares,
        held_shares=held_shares,
        order_id=order_id,
        bought=bought,
    )


def _record(pool: DatabasePool, deployment_id: int, session: date, **run) -> None:
    """Save the session's daily run, unless the session already ran."""

    with pool.connection() as connection:
        connection.execute(f"{_RUN} DO NOTHING", _run_params(deployment_id, session, **run))
