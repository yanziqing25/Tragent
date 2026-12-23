"""A deployment's trading, each morning and on every minute bar."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest
from conftest import RSI_POLICY, make_deployment, make_order, make_policy

from tragent.trading import deployment_runs, deployment_targets, orders
from tragent.trading.deployment_ledger import Book
from tragent.trading.deployments import order_request


class Ledger:
    """The tables of one deployment in memory: its runs, orders and fills."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.runs: list[dict] = []
        self.orders: list[dict] = []
        # (session, shares, cash) of each fill.
        self.fills: list[tuple[date, float, float]] = []
        self.funds = 50_000.0
        self.limit: float | None = None
        # What the user's other deployments bought in each session.
        self.bought_elsewhere = 0.0
        self.latest = date(2026, 10, 23)
        self.pool = SimpleNamespace(connection=lambda: nullcontext(self))
        monkeypatch.setattr(
            deployment_runs, "latest_completed_us_market_session", lambda: self.latest
        )
        monkeypatch.setattr(deployment_runs, "read_book", self.book)
        monkeypatch.setattr(deployment_runs, "book_actions", lambda *_args: None)
        for name in ("_ran", "_first_session", "_last_rebalance", "_set_open", "_record", "_place"):
            monkeypatch.setattr(deployment_runs, name, getattr(self, name))

    def _ran(self, _pool, _deployment_id, session) -> bool:
        return any(run["session"] == session for run in self.runs)

    def _first_session(self, _pool, _deployment_id) -> date | None:
        return next((run["session"] for run in self.runs if run["equity"] is not None), None)

    def _last_rebalance(self, _pool, _deployment_id) -> deployment_runs._Rebalance | None:
        rebalanced = [run for run in self.runs if run["target_shares"] is not None]
        if not rebalanced:
            return None
        run = rebalanced[-1]
        order_id = run["order_id"]
        return deployment_runs._Rebalance(
            session=run["session"],
            weight=run["target_weight"],
            shares=run["target_shares"],
            opened=run["open"] is not None,
            working=bool(order_id)
            and self.orders[order_id - 1]["status"] not in orders.FINAL_STATUSES,
        )

    def book(self, _connection, _deployment_id, capital) -> Book:
        return Book(
            sum(shares for _, shares, _ in self.fills),
            capital + sum(cash for *_, cash in self.fills),
        )

    def execute(self, sql: str, params) -> SimpleNamespace:
        if sql == deployment_runs._BUDGET:
            assert (params["account_id"], params["user_id"]) == (8, 5)
            bought = sum(r["bought"] for r in self.runs if r["session"] == params["session"])
            row = dict(
                funds=self.funds,
                daily_buy_limit=self.limit,
                bought=self.bought_elsewhere + bought,
            )
            return SimpleNamespace(fetchone=lambda: row)
        # A reversal's second step completes the session's run.
        order_id, note, _deployment_id, session = params
        [run] = [run for run in self.runs if run["session"] == session]
        run["order_id"] = order_id or run["order_id"]
        run["note"] = note.obj if note else run["note"]

    def _set_open(self, _pool, _deployment_id, session, opens) -> None:
        run = next(run for run in self.runs if run["session"] == session)
        if pd.Timestamp(session) in opens.index:
            run["open"] = float(opens[pd.Timestamp(session)])

    def _record(self, _pool, _deployment_id, session, **run) -> None:
        nothing = dict.fromkeys(
            ("equity", "replay_equity", "note", "target_weight", "target_shares", "held_shares")
        )
        self.runs.append(
            nothing | dict(order_id=None, bought=0.0, open=None) | run | dict(session=session)
        )

    def _place(self, _pool, _producer, deployment, change, purpose, order_type) -> SimpleNamespace:
        request = order_request(deployment, change, purpose, order_type)
        key = request.client_order_id
        known = next((order for order in self.orders if order["key"] == key), None)
        if known is None:
            known = {
                "id": len(self.orders) + 1,
                "key": key,
                "side": request.side,
                "quantity": request.quantity,
                "type": order_type,
                "status": "submitted",
            }
            self.orders.append(known)
        return SimpleNamespace(id=known["id"])

    def fill(self, session: date, price: float, rate: float = 0.0) -> None:
        """Fill every working order at ``price``, paying ``rate`` of the amount."""
        for order in self.orders:
            if order["status"] in orders.FINAL_STATUSES:
                continue
            order["status"] = "filled"
            shares = order["quantity"] * (1 if order["side"] == "buy" else -1)
            amount = shares * price
            self.fills.append((session, shares, -amount - abs(amount) * rate))

    def morning(self, deployment, session: date, provider) -> dict:
        """Run the deployment on ``session``, after the session before it closed."""
        self.latest = (pd.Timestamp(session) - pd.offsets.BDay(1)).date()
        deployment_runs.run(self.pool, None, provider, deployment, session)
        return self.runs[-1]

    def sent(self) -> list[tuple[str, int, str]]:
        return [(order["side"], order["quantity"], order["type"]) for order in self.orders]


@pytest.fixture
def market(monkeypatch: pytest.MonkeyPatch):
    """AAPL opening at 200 every day and closing as given, and the strategy's weight by date."""

    def build(closes: dict[str, float], weights: dict[str, float]) -> SimpleNamespace:
        index = pd.bdate_range("2026-08-03", "2026-10-30")
        bars = pd.DataFrame(
            {"open": 200.0, "high": 230.0, "low": 190.0, "close": 200.0, "volume": 1e6},
            index=index,
        )
        for day, close in closes.items():
            bars.loc[pd.Timestamp(day) :, "close"] = close

        def target_weights(window, _config, direction):
            changes = pd.Series(weights).set_axis(pd.to_datetime(list(weights))).sort_index()
            return changes.reindex(window.index.union(changes.index)).ffill().reindex(window.index)

        monkeypatch.setattr(deployment_targets, "target_weights", target_weights)
        return SimpleNamespace(
            get_daily_bars=lambda _symbol, _start, end: bars.loc[: pd.Timestamp(end)]
        )

    return build


# Each morning -------------------------------------------------------------------------------------


def test_futu_rebalances_with_a_regular_market_order_only_once(monkeypatch, market) -> None:
    ledger = Ledger(monkeypatch)
    provider = market({}, {"2026-10-01": 1.0})
    for _attempt in range(2):
        ledger.morning(make_deployment(broker="futu"), date(2026, 10, 26), provider)
    assert ledger.sent() == [("buy", 49, "market")]


def test_a_strategy_trades_at_the_open_and_rebalances_only_when_the_weight_changes(
    monkeypatch, market
) -> None:
    ledger = Ledger(monkeypatch)
    provider = market({"2026-10-27": 220.0}, {"2026-10-01": 1.0, "2026-10-28": 0.0})
    deployment = make_deployment()

    first = ledger.morning(deployment, date(2026, 10, 26), provider)
    ledger.morning(deployment, date(2026, 10, 26), provider)
    ledger.fill(date(2026, 10, 26), 200.0, rate=0.001)
    held = ledger.morning(deployment, date(2026, 10, 27), provider)
    gained = ledger.morning(deployment, date(2026, 10, 28), provider)
    sold = ledger.morning(deployment, date(2026, 10, 29), provider)
    ledger.fill(date(2026, 10, 29), 200.0, rate=0.001)
    flat = ledger.morning(deployment, date(2026, 10, 30), provider)

    # 10,000 buys 49 shares at 200 once 0.1% costs are paid; a repeated session does nothing.
    assert len(ledger.runs) == 5
    assert (first["target_shares"], first["held_shares"]) == (49, 0.0)
    assert ledger.sent() == [("buy", 49, "moo"), ("sell", 49, "moo")]
    assert first["equity"] == 10_000 and first["open"] == 200.0
    # Filled at the open of 200: 10,000 − 9,800 − 9.80 in costs is 190.20 of cash.
    assert held["target_shares"] is None and held["equity"] == pytest.approx(190.2 + 49 * 200)
    assert gained["equity"] == pytest.approx(190.2 + 49 * 220)
    assert (sold["target_shares"], sold["held_shares"]) == (0, 49.0)
    assert flat["target_shares"] is None
    assert flat["equity"] == pytest.approx(190.2 + 49 * 200 * 0.999)
    # The backtest of the same decisions holds 49.95 shares instead of 49, which the 220 close
    # shows; once both are flat they differ by that fraction of a share.
    assert first["replay_equity"] == 10_000 and held["replay_equity"] == pytest.approx(9_990.0)
    assert gained["replay_equity"] == pytest.approx(49.95 * 220)
    assert [run["replay_equity"] / run["equity"] - 1 for run in ledger.runs] == pytest.approx(
        [0, 0, 0, 0, 0], abs=0.002
    )


def test_orders_that_did_not_fill_are_waited_on_and_sent_again(monkeypatch, market) -> None:
    ledger = Ledger(monkeypatch)
    provider = market({}, {"2026-10-01": 1.0})
    deployment = make_deployment()

    ledger.morning(deployment, date(2026, 10, 26), provider)
    waiting = ledger.morning(deployment, date(2026, 10, 27), provider)
    ledger.orders[0]["status"] = "cancelled"
    retried = ledger.morning(deployment, date(2026, 10, 28), provider)
    ledger.fill(date(2026, 10, 28), 201.0)
    filled = ledger.morning(deployment, date(2026, 10, 29), provider)

    assert ledger.orders[0]["key"] != ledger.orders[1]["key"]
    assert waiting["note"] == {
        "code": "run_waiting_on_orders",
        "params": {"session": "2026-10-26"},
    }
    assert waiting["target_shares"] is None
    # The cancelled order left the target unreached, so the next morning traded again.
    assert retried["order_id"] == 2
    assert filled["target_shares"] is None and filled["equity"] == pytest.approx(10_000 - 49)


def test_buys_wait_for_the_funds_and_runs_without_data_say_why(monkeypatch, market) -> None:
    ledger = Ledger(monkeypatch)
    provider = market({}, {"2026-10-01": 1.0})
    ledger.funds = 1_000.0

    poor = ledger.morning(make_deployment(), date(2026, 10, 26), provider)
    early = ledger.morning(make_deployment(), date(2026, 11, 3), provider)

    assert poor["note"] == {"code": "run_funds_short", "params": {}}
    assert poor["order_id"] is None and ledger.orders == []
    assert (early["note"], early["equity"], early["target_shares"]) == (
        {"code": "run_no_daily_bar", "params": {"session": "2026-11-02"}},
        None,
        None,
    )


def test_buys_that_would_pass_the_daily_limit_wait_for_another_morning(monkeypatch, market) -> None:
    ledger = Ledger(monkeypatch)
    provider = market({}, {"2026-10-01": 1.0})
    ledger.limit = 15_000.0

    # 49 shares at the 200 close are 9,800, on top of what other deployments bought that day.
    ledger.bought_elsewhere = 6_000.0
    skipped = ledger.morning(make_deployment(), date(2026, 10, 26), provider)
    ledger.bought_elsewhere = 5_000.0
    sent = ledger.morning(make_deployment(), date(2026, 10, 27), provider)

    assert skipped["note"] == {"code": "run_buy_limit", "params": {"limit": 15_000.0}}
    assert skipped["bought"] == 0 and skipped["order_id"] is None
    assert sent["note"] is None and sent["bought"] == 9_800
    assert ledger.sent() == [("buy", 49, "moo")]


def _two_sided(**changes: object):
    return make_deployment(policy=RSI_POLICY.model_copy(update={"direction": "both"}), **changes)


def test_a_two_sided_deployment_shorts_and_still_covers_past_the_buy_limit(
    monkeypatch, market
) -> None:
    ledger = Ledger(monkeypatch)
    provider = market({}, {"2026-10-01": 1.0, "2026-10-26": -1.0, "2026-10-27": 1.0})
    deployment = _two_sided()

    ledger.morning(deployment, date(2026, 10, 26), provider)
    ledger.fill(date(2026, 10, 26), 200.0)
    sold = ledger.morning(deployment, date(2026, 10, 27), provider)
    ledger.fill(date(2026, 10, 27), 200.0)
    ledger.limit = 1.0
    covered = ledger.morning(deployment, date(2026, 10, 28), provider)

    # Sell the 49 held and short 50 in one order, then buy back only the short.
    assert ledger.sent() == [("buy", 49, "moo"), ("sell", 99, "moo"), ("buy", 50, "moo")]
    assert sold["note"] is None and sold["bought"] == 0
    assert covered["note"] == {"code": "run_buy_limit", "params": {"limit": 1.0}}
    assert covered["bought"] == 0


@pytest.mark.parametrize("ended", ["filled", "rejected", "submitted"])
def test_futu_closes_one_side_before_it_opens_the_other(monkeypatch, market, ended) -> None:
    ledger = Ledger(monkeypatch)
    provider = market({}, {"2026-10-01": 1.0, "2026-10-26": -1.0})
    deployment = _two_sided(broker="futu")
    monkeypatch.setattr(deployment_runs, "active_deployments", lambda *_args: [deployment])
    monkeypatch.setattr(deployment_runs, "_CLOSE_WAIT_SECONDS", 0.02)
    monkeypatch.setattr(deployment_runs, "_POLL_SECONDS", 0.01)
    polls = []

    def still_working(_pool, ids) -> bool:
        # The closing order goes out alone, and ends on the second look.
        assert [order["id"] for order in ledger.orders] == [1, *ids]
        polls.append(ids)
        if len(polls) == 2:
            ledger.orders[1]["status"] = ended
        return ledger.orders[1]["status"] not in orders.FINAL_STATUSES

    monkeypatch.setattr(orders, "still_working", still_working)
    monkeypatch.setattr(orders, "get_order", lambda _p, i: SimpleNamespace(**ledger.orders[i - 1]))

    ledger.morning(deployment, date(2026, 10, 26), provider)
    ledger.fill(date(2026, 10, 26), 200.0)
    ledger.latest = date(2026, 10, 26)
    deployment_runs.run_all(ledger.pool, None, provider, date(2026, 10, 27), "futu")

    run = ledger.runs[-1]
    assert run["target_shares"] == -50 and len(polls) >= 2
    if ended == "filled":
        assert ledger.sent()[1:] == [("sell", 49, "market"), ("sell", 50, "market")]
        assert (run["order_id"], run["note"]) == (3, None)
    else:
        assert ledger.sent()[1:] == [("sell", 49, "market")]
        assert (run["order_id"], run["note"]["code"]) == (2, "run_not_reversed")


def test_a_paused_daily_run_spends_nothing_when_the_order_is_not_created(
    monkeypatch, market
) -> None:
    ledger = Ledger(monkeypatch)
    monkeypatch.setattr(deployment_runs, "_place", lambda *_args: None)
    run = ledger.morning(make_deployment(), date(2026, 10, 26), market({}, {"2026-10-01": 1.0}))
    assert (run["target_shares"], run["order_id"], run["bought"]) == (49, None, 0)


def test_the_morning_run_skips_holidays_and_one_failing_deployment(monkeypatch) -> None:
    ran: list[int] = []

    def run(_pool, _producer, _provider, deployment, _session) -> None:
        if deployment.id == 1:
            raise ValueError("download failed")
        ran.append(deployment.id)

    monkeypatch.setattr(deployment_runs, "run", run)
    monkeypatch.setattr(
        deployment_runs,
        "active_deployments",
        lambda _pool, broker: [make_deployment(id=id_, broker=broker) for id_ in (1, 2)],
    )

    deployment_runs.run_all(None, None, None, date(2026, 11, 26), "ibkr")  # Thanksgiving
    assert ran == []
    deployment_runs.run_all(None, None, None, date(2026, 11, 27), "ibkr")
    assert ran == [2]


def test_each_morning_values_a_minute_deployment_from_its_first_session(monkeypatch) -> None:
    replays: list[tuple] = []

    def minute_replay(_provider, _minutes, _policy, first, latest, capital) -> tuple[float, float]:
        replays.append((first, latest, capital))
        return 610.0, 10_050.0

    ledger = Ledger(monkeypatch)
    ledger.fills = [(date(2026, 10, 22), 16.0, -9_600.0)]
    monkeypatch.setattr(deployment_runs, "minute_replay", minute_replay)
    monkeypatch.setattr(ledger, "execute", lambda sql, run: ledger.runs.append(run), raising=False)
    deployment = make_deployment(created_at=datetime(2026, 10, 22, 14, tzinfo=UTC))

    deployment_runs.value_minute(ledger.pool, None, deployment)
    ledger.latest = date(2026, 10, 26)
    deployment_runs.value_minute(ledger.pool, None, deployment)
    # A deployment made since the latest close has nothing to value yet.
    ledger.latest = date(2026, 10, 21)
    deployment_runs.value_minute(ledger.pool, None, deployment)

    assert replays == [
        (date(2026, 10, 23), date(2026, 10, 23), 10_000.0),
        (date(2026, 10, 23), date(2026, 10, 26), 10_000.0),
    ]
    assert [(run["session"], run["equity"], run["replay_equity"]) for run in ledger.runs] == [
        (date(2026, 10, 23), 400 + 16 * 610, 10_050.0),
        (date(2026, 10, 26), 400 + 16 * 610, 10_050.0),
    ]


# On every minute bar ------------------------------------------------------------------------------

_SESSION = date(2026, 11, 20)
_OPEN = pd.Timestamp("2026-11-20 14:30", tz=UTC)
_LAST_BAR = pd.Timestamp("2026-11-20 20:59", tz=UTC)


class _MinuteLedger:
    """A minute deployment's orders, shares and runs in memory, decided on at a price of 600."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.active = True
        self.shares = 0.0
        self.working = False
        self.created: list[orders.Order] = []
        self.runs: dict[date, dict] = {}
        self.limit: float | None = None
        self.deployment = make_deployment(policy=make_policy())
        self.pool = SimpleNamespace(connection=lambda: nullcontext(self))
        monkeypatch.setattr(
            deployment_runs,
            "current_book",
            AsyncMock(
                side_effect=lambda _conn, _id, capital: Book(
                    self.shares, capital - self.shares * 600
                )
            ),
        )

    def transaction(self):
        return nullcontext()

    async def execute(self, sql: str, params) -> SimpleNamespace:
        row = None
        if sql == orders.LOCK_ACTIVE:
            row = {"active": True} if self.active else None
        elif "SELECT 1 FROM orders" in sql:
            row = {"working": True} if self.working else None
        elif sql == deployment_runs._BUDGET:
            bought = self.runs.get(params["session"], {}).get("bought", 0.0)
            row = dict(funds=50_000.0, daily_buy_limit=self.limit, bought=bought)
        elif sql == orders.INSERT_ORDER:
            if not any(o.client_order_id == params["client_order_id"] for o in self.created):
                order = make_order(id=len(self.created) + 1, **params)
                self.created.append(order)
                row = {field: getattr(order, field) for field in order.__dataclass_fields__}
        elif sql == deployment_runs._ADD_TO_RUN:
            run = self.runs.setdefault(params["session"], {"bought": 0.0, "note": None})
            run["bought"] += params["bought"]
            if params["note"]:
                run["note"] = params["note"].obj
        else:
            pytest.fail(sql)
        return SimpleNamespace(fetchone=AsyncMock(return_value=row))

    def trade(self, previous: float, weight: float, bar: pd.Timestamp, *, after_close=False):
        return asyncio.run(
            deployment_runs.trade_minute(
                self.pool, self.deployment, previous, weight, 600.0, bar, after_close=after_close
            )
        )


def _minutes(count: int) -> pd.Timedelta:
    return pd.Timedelta(minutes=count)


def test_a_minute_deployment_trades_only_toward_a_side_it_does_not_hold(monkeypatch) -> None:
    ledger = _MinuteLedger(monkeypatch)
    bar = _OPEN + _minutes(60)

    assert ledger.trade(0.0, 0.0, bar) is None and ledger.created == []
    # 10,000 at 600 buys 16 shares after the 2 bps of costs.
    assert ledger.trade(0.0, 1.0, bar) == ledger.created[0]
    assert [(o.side, o.quantity, o.order_type) for o in ledger.created] == [("buy", 16, "market")]
    assert ledger.runs[_SESSION]["bought"] == 16 * 600
    # The same bar again finds the order it already made.
    assert ledger.trade(0.0, 1.0, bar) is None and len(ledger.created) == 1
    assert ledger.runs[_SESSION]["bought"] == 16 * 600

    ledger.working = True
    assert ledger.trade(1.0, -1.0, bar + _minutes(1)) is None
    ledger.working, ledger.shares = False, 16.0
    assert ledger.trade(0.0, 1.0, bar + _minutes(2)) is None
    assert len(ledger.created) == 1


def test_a_deployment_paused_meanwhile_does_not_trade(monkeypatch) -> None:
    ledger = _MinuteLedger(monkeypatch)
    ledger.active = False
    assert ledger.trade(0.0, 1.0, _OPEN) is None and ledger.created == []


def test_a_position_opens_only_on_the_bar_the_strategy_enters(monkeypatch) -> None:
    ledger = _MinuteLedger(monkeypatch)
    bar = _OPEN + _minutes(60)

    # Long since a bar this deployment missed, as after an outage or when it starts mid-trend.
    assert ledger.trade(1.0, 1.0, bar) is None and ledger.created == []
    # A short entered bars ago only closes the long held, and a late exit still sells.
    ledger.shares = 16.0
    ledger.trade(-1.0, -1.0, bar + _minutes(1))
    ledger.trade(0.0, 0.0, bar + _minutes(2))
    assert [(o.side, o.quantity) for o in ledger.created] == [("sell", 16), ("sell", 16)]


def test_the_last_bar_trades_after_hours_as_a_limit_around_its_close(monkeypatch) -> None:
    ledger = _MinuteLedger(monkeypatch)

    ledger.trade(0.0, 1.0, _LAST_BAR, after_close=True)
    ledger.shares = 16.0
    ledger.trade(1.0, 0.0, _LAST_BAR + timedelta(days=3), after_close=True)

    assert [(o.side, o.quantity, o.order_type, o.limit_price) for o in ledger.created] == [
        ("buy", 16, "limit", 606.0),
        ("sell", 16, "limit", 594.0),
    ]


def test_minute_buys_count_toward_the_daily_buy_limit(monkeypatch) -> None:
    ledger = _MinuteLedger(monkeypatch)
    ledger.limit = 5_000.0

    assert ledger.trade(0.0, 1.0, _OPEN) is None and ledger.created == []

    note = {"code": "run_buy_limit", "params": {"limit": 5_000.0}}
    assert ledger.runs == {_SESSION: {"bought": 0.0, "note": note}}


def test_a_session_without_real_time_bars_says_so(monkeypatch) -> None:
    ledger = _MinuteLedger(monkeypatch)
    asyncio.run(deployment_runs.no_realtime(ledger.pool, 7, _SESSION))
    assert ledger.runs[_SESSION]["note"]["code"] == "run_no_realtime"
