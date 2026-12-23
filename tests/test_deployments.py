"""Deploying a research result, stopping it, and the deployment API."""

import json
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import UTC, date, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from conftest import RSI_POLICY, make_account, make_deployment, make_order
from psycopg.errors import UniqueViolation

from tragent import accounts
from tragent.notices import Notice, Refused
from tragent.quant.models import IntradayRsiConfig
from tragent.quant.sessions import EASTERN
from tragent.trading import api as trading_api
from tragent.trading import deployments, messaging, orders
from tragent.trading.deployment_ledger import Book


def _report(**changes: object) -> SimpleNamespace:
    """A strategy report."""
    candidate = SimpleNamespace(id="c1", strategy_name="rule", rule=RSI_POLICY.strategy)
    report = dict(
        symbol="AAPL",
        costs=RSI_POLICY.costs,
        bar_interval="1d",
        direction="long",
        avoid_earnings=False,
        avoid_fed_decisions=False,
        selected_candidate_id="c1",
        candidates=(candidate,),
    )
    return SimpleNamespace(**report | changes)


@pytest.fixture
def account(monkeypatch: pytest.MonkeyPatch):
    """Link account 8 of a broker, holding these funds."""

    def link(funds: float | None, broker: accounts.BrokerName = "ibkr") -> None:
        environment = "live" if broker == "schwab" else "paper"
        balances = accounts.Balances("DU1", "USD", funds, funds, funds, funds, None)
        snapshot = accounts.Snapshot(balances, (), None)
        monkeypatch.setattr(
            accounts,
            "linked_accounts",
            lambda *_args: [make_account(8, 5, broker=broker, environment=environment)],
        )
        monkeypatch.setattr(accounts, "last_snapshot", lambda *_args: (snapshot, datetime.now(UTC)))

    return link


# Deploying ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("broker", "account_id", "changes", "reason"),
    [
        ("ibkr", 8, {"selected_candidate_id": None}, "deploy_not_accepted"),
        ("ibkr", 8, {}, "deploy_capital_exceeds_funds"),
        ("ibkr", 9, {}, "account_not_linked"),
        ("schwab", 8, {}, "broker_unsupported"),
        ("futu", 8, {"bar_interval": "1m"}, "broker_unsupported"),
    ],
)
def test_only_accepted_results_deploy_to_an_account_that_can_trade_them(
    account, broker, account_id, changes, reason
) -> None:
    account(5_000, broker)

    with pytest.raises(Refused) as refusal:
        deployments.deploy(None, 5, "t", _report(**changes), 10_000, account_id)
    assert refusal.value.detail["code"] == reason


def test_an_account_not_synced_yet_has_no_funds_to_deploy(monkeypatch, account) -> None:
    account(50_000)
    monkeypatch.setattr(accounts, "last_snapshot", lambda *_args: (None, None))
    with pytest.raises(Refused, match="deploy_capital_exceeds_funds"):
        deployments.deploy(None, 5, "t", _report(), 10_000, 8)


def test_a_result_already_deployed_and_not_stopped_is_refused(account) -> None:
    account(50_000)
    connection = Mock()
    connection.execute.side_effect = UniqueViolation("ux_deployments_running")
    pool = SimpleNamespace(connection=lambda: nullcontext(connection))

    with pytest.raises(Refused, match="deploy_already_deployed"):
        deployments.deploy(pool, 5, "t", _report(), 10_000, 8)


def test_futu_refuses_a_second_deployment_in_the_other_direction(account) -> None:
    account(50_000, "futu")
    connection = Mock()
    pool = SimpleNamespace(connection=lambda: nullcontext(connection))

    with pytest.raises(Refused, match="deploy_opposite"):
        deployments.deploy(pool, 5, "t", _report(direction="short"), 1_000, 8)

    connection.execute.assert_called_once()
    assert connection.execute.call_args.args[1] == (8, "AAPL", "short", "short")


def test_a_deployment_freezes_the_strategy_it_came_from() -> None:
    assert deployments._policy(_report()) == RSI_POLICY
    fixed = SimpleNamespace(id="c1", strategy_name="rsi_vwap_exit", rule=None)
    minute = deployments._policy(_report(bar_interval="1m", candidates=(fixed,)))
    assert (minute.strategy, minute.bar_interval) == (IntradayRsiConfig("rsi_vwap_exit"), "1m")


def test_the_list_shows_the_latest_equity_and_an_order_that_never_filled(monkeypatch) -> None:
    monkeypatch.setattr(deployments, "next_earnings", Mock(side_effect=OSError("Yahoo is down")))
    deployment = make_deployment()
    row = {field: getattr(deployment, field) for field in deployment.__dataclass_fields__} | dict(
        policy=RSI_POLICY.model_dump(mode="json") | {"avoid_earnings": True},
        equity_curve=[10_000.0, 10_100.0],
        replay_curve=[],
        last_session=date(2026, 10, 26),
        last_note=None,
        missed_order={"side": "buy", "quantity": 49, "error": None},
    )

    view = deployments._view(row, shares=0.0)
    unrun = deployments._view(row | {"equity_curve": [], "missed_order": None}, shares=0.0)

    assert (view.equity, view.replay_equity) == (10_100.0, None)
    assert view.missed_order == deployments.MissedOrder("buy", 49, None)
    assert (unrun.equity, unrun.missed_order) == (None, None)
    # Without a date for the next earnings, a deployment that avoids them cannot go flat in time.
    assert view.earnings_unknown
    assert not deployments._view(row | {"status": "stopped"}, shares=0.0).earnings_unknown


# Stopping -----------------------------------------------------------------------------------------


class _Stopping:
    """An active deployment with one order working, which a broker cancels as the test says."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, shares: float = 0.0) -> None:
        self.status = "active"
        self.connected = True
        self.order: orders.Order | None = make_order(id=9, deployment_id=7, status="submitted")
        self.pool = SimpleNamespace(connection=lambda: nullcontext(self))
        self.closing: dict | None = None
        # What happens while the deployment waits for the cancellation.
        self.meanwhile = self._cancelled
        monkeypatch.setattr(orders, "working_orders", self._working)
        monkeypatch.setattr(orders, "still_working", lambda *_args: self.order is not None)
        monkeypatch.setattr(deployments, "read_book", lambda *_args: Book(shares, 0.0))
        monkeypatch.setattr(deployments, "us_session", lambda _now: "pre_market")
        monkeypatch.setattr(deployments, "_CANCEL_WAIT_SECONDS", 0.02)
        monkeypatch.setattr(deployments, "sleep", lambda _seconds: self.meanwhile())
        monkeypatch.setattr(
            accounts,
            "connection_status",
            lambda _redis, _id: accounts.Connection(connected=self.connected, error=None),
        )

    def _cancelled(self) -> None:
        self.order = None

    def _working(self, _connection: object, account_id: int) -> list[orders.Order]:
        assert account_id == 8
        # An order of the account's other deployments is none of this one's business.
        other = make_order(id=10, deployment_id=6, status="submitted")
        return [other, *([self.order] if self.order else [])]

    @contextmanager
    def transaction(self) -> Iterator[None]:
        before = self.status
        try:
            yield
        except Refused:
            self.status = before
            raise

    def execute(self, sql: str, params) -> SimpleNamespace:
        if sql == orders.INSERT_ORDER:
            self.closing = params
            names = ("client_order_id", "symbol", "side", "order_type", "quantity", "deployment_id")
            closing = make_order(id=11, **{name: params[name] for name in names})
            row = {field: getattr(closing, field) for field in closing.__dataclass_fields__}
            return SimpleNamespace(fetchone=lambda: row)
        status, deployment_id, was = params
        moves = deployment_id == 7 and self.status in was
        if moves:
            self.status = status
        return SimpleNamespace(rowcount=int(moves))

    def stop(self, kafka: SimpleNamespace, *, close: bool, broker: str = "ibkr") -> None:
        deployments.stop(
            self.pool, kafka.producer, None, make_deployment(broker=broker), close_positions=close
        )


def _commands(kafka: SimpleNamespace) -> list[tuple[str, int]]:
    """The commands sent to the broker, by kind and order."""

    values = [
        json.loads(value)
        for topic, _key, value in kafka.producer.messages
        if topic == messaging.COMMANDS
    ]
    return [(value["type"], value["order_id"]) for value in values]


@pytest.mark.parametrize(
    ("close", "shares", "closing"),
    [
        (False, 40.0, None),
        (True, 0.0, None),
        (True, 40.0, ("sell", 40)),
        (True, -20.0, ("buy", 20)),
    ],
)
def test_stopping_cancels_the_orders_and_closes_the_final_ledger(
    monkeypatch, kafka, close, shares, closing
) -> None:
    stopping = _Stopping(monkeypatch, shares=shares)

    stopping.stop(kafka, close=close)

    assert stopping.status == "stopped"
    assert _commands(kafka) == [("cancel", 9), *([("place", 11)] if closing else [])]
    if closing:
        assert (stopping.closing["side"], stopping.closing["quantity"]) == closing
        assert stopping.closing["order_type"] == "market"
    else:
        assert stopping.closing is None


def test_a_deployment_resumed_meanwhile_is_not_stopped(monkeypatch, kafka) -> None:
    stopping = _Stopping(monkeypatch, shares=40.0)

    def resumed() -> None:
        stopping.order = None
        stopping.status = "active"

    stopping.meanwhile = resumed
    with pytest.raises(Refused, match="deployment_changed"):
        stopping.stop(kafka, close=True)
    assert stopping.status == "active" and stopping.closing is None


@pytest.mark.parametrize(
    ("changes", "broker", "reason"),
    [
        ({"meanwhile": lambda: None}, "ibkr", "deployment_orders_working"),
        ({"connected": False}, "ibkr", "gateway_not_connected"),
        ({}, "futu", "futu_hours"),
    ],
)
def test_a_position_that_cannot_be_closed_now_leaves_the_deployment_paused(
    monkeypatch, kafka, changes, broker, reason
) -> None:
    stopping = _Stopping(monkeypatch, shares=40.0)
    for name, value in changes.items():
        setattr(stopping, name, value)

    with pytest.raises(Refused, match=reason) as refusal:
        stopping.stop(kafka, close=True, broker=broker)

    assert refusal.value.status_code == 409
    assert stopping.status == "paused" and stopping.closing is None


def test_futu_away_during_market_hours_leaves_the_deployment_paused(monkeypatch, kafka) -> None:
    stopping = _Stopping(monkeypatch, shares=40.0)
    stopping.connected = False
    monkeypatch.setattr(deployments, "us_session", lambda _now: "regular")
    with pytest.raises(Refused, match="futu_unavailable"):
        stopping.stop(kafka, close=True, broker="futu")
    assert stopping.status == "paused"


def test_a_stopped_deployment_cannot_be_stopped_again(monkeypatch, kafka) -> None:
    stopping = _Stopping(monkeypatch)
    stopping.status = "stopped"
    with pytest.raises(Refused, match="deployment_stopped"):
        stopping.stop(kafka, close=False)
    assert kafka.producer.messages == []


# Unlinking the account ----------------------------------------------------------------------------


class _Unlinking:
    """An account being unlinked, whose working orders the test scripts round by round."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, rounds: list[list[int]]) -> None:
        self.statements: list[tuple[str, tuple]] = []
        self.now = 0.0
        self.pool = SimpleNamespace(
            connection=lambda: nullcontext(
                SimpleNamespace(execute=lambda *statement: self.statements.append(statement))
            )
        )
        remaining = iter(rounds)
        last = rounds[-1]
        monkeypatch.setattr(orders, "still_working", lambda *_args: bool(next(remaining, last)))
        monkeypatch.setattr(
            orders,
            "working_orders",
            lambda *_args: [make_order(id=id_) for id_ in next(remaining, last)],
        )
        monkeypatch.setattr(deployments, "monotonic", lambda: self.now)
        monkeypatch.setattr(deployments, "sleep", self._sleep)

    def _sleep(self, seconds: float) -> None:
        self.now += seconds


def test_winding_down_stops_every_deployment_and_waits_for_the_cancels(monkeypatch, kafka) -> None:
    unlinking = _Unlinking(monkeypatch, [[1, 2], [2], []])

    assert deployments.wind_down(unlinking.pool, kafka.producer, 8)

    ((sql, params),) = unlinking.statements
    assert "status = 'stopped'" in sql and "status <> 'stopped'" in sql and params == (8,)
    assert _commands(kafka) == [("cancel", 1), ("cancel", 2)]
    assert unlinking.now == deployments._POLL_SECONDS


def test_winding_down_gives_up_on_a_broker_that_never_confirms(monkeypatch, kafka) -> None:
    unlinking = _Unlinking(monkeypatch, [[1]])

    assert not deployments.wind_down(unlinking.pool, kafka.producer, 8)

    assert unlinking.now == pytest.approx(10)


def test_orders_left_open_after_unlinking_end_and_say_why(monkeypatch, kafka) -> None:
    abandon = Mock(return_value=[make_order(id=1, status="cancelled")])
    monkeypatch.setattr(orders, "abandon", abandon)
    deployments.abandon_working_orders(None, kafka.producer, 8)
    abandon.assert_called_once_with(None, 8, {"code": "gateway_not_connected", "params": {}})
    assert [message[:2] for message in kafka.producer.messages] == [(messaging.ORDER_EVENTS, "5")]


# Orders and runs ----------------------------------------------------------------------------------


def test_the_same_purpose_makes_the_same_order_on_the_deployed_account() -> None:
    deployment = make_deployment(broker_account_id=108, broker="futu")

    opening = deployments.order_request(deployment, 3, "2026-12-15", "market")
    again = deployments.order_request(deployment, 3, "2026-12-15", "market")
    close = deployments.order_request(deployment, -3, "close", "limit", 101.2345)

    assert opening == again and opening.client_order_id != close.client_order_id
    assert (opening.side, opening.quantity, opening.broker_account_id) == ("buy", 3, 108)
    assert (close.side, close.quantity, close.limit_price) == ("sell", 3, 101.23)


def test_the_next_run_is_the_next_trading_morning() -> None:
    friday_noon = datetime(2026, 11, 27, 12, tzinfo=EASTERN)
    wednesday_dawn = datetime(2026, 11, 25, 6, tzinfo=EASTERN)

    assert deployments.next_run(friday_noon) == datetime(2026, 11, 30, 8, tzinfo=EASTERN)
    # Thanksgiving is skipped.
    assert deployments.next_run(datetime(2026, 11, 25, 9, tzinfo=EASTERN)) == datetime(
        2026, 11, 27, 8, tzinfo=EASTERN
    )
    assert deployments.next_run(wednesday_dawn) == datetime(2026, 11, 25, 8, tzinfo=EASTERN)


# The API ------------------------------------------------------------------------------------------


def test_deployments_move_only_between_allowed_statuses(monkeypatch, api) -> None:
    known = {
        1: make_deployment(id=1),
        2: make_deployment(id=2, status="paused"),
        3: make_deployment(id=3, status="stopped"),
        4: make_deployment(id=4, user_id=6),
    }
    changed: list[tuple] = []
    monkeypatch.setattr(deployments, "get_deployment", lambda _pool, id_: known.get(id_))

    def move(_pool, id_, status, was):
        if known[id_].status != was:
            return False
        changed.append((id_, status))
        return True

    def stop(_pool, _producer, _redis, d, close_positions):
        if d.status == "stopped":
            raise Refused(409, Notice(code="deployment_stopped", params={}))
        changed.append((d.id, "stopped", close_positions))

    monkeypatch.setattr(deployments, "set_status", move)
    monkeypatch.setattr(deployments, "stop", stop)

    def post(id_: int, action: str) -> int:
        body = {"close_positions": True} if action == "stop" else None
        return api.http.post(f"/api/trading/deployments/{id_}/{action}", json=body).status_code

    codes = [
        post(1, "pause"),
        post(2, "pause"),
        post(2, "resume"),
        post(1, "resume"),
        post(1, "stop"),
        post(3, "stop"),
        post(4, "pause"),
    ]

    assert codes == [204, 409, 204, 409, 204, 409, 404]
    assert changed == [(1, "paused"), (2, "active"), (1, "stopped", True)]


def test_a_refused_deploy_request_is_a_conflict(monkeypatch, api) -> None:
    monkeypatch.setattr(trading_api, "get_research_report_view", lambda *_a, **_k: _report())
    asked: list[tuple] = []

    def deploy(_pool, _user, _thread, _report, capital, account_id):
        asked.append((capital, account_id))
        raise Refused(409, Notice(code="deploy_not_accepted", params={}))

    monkeypatch.setattr(deployments, "deploy", deploy)
    body = {
        "thread_id": "a141160f-62fa-47f8-84fe-f49ab0b2f319",
        "capital": 1000,
        "broker_account_id": 8,
    }
    response = api.http.post("/api/trading/deployments", json=body)

    assert response.status_code == 409
    assert response.json()["detail"] == {"code": "deploy_not_accepted", "params": {}}
    assert asked == [(1000, 8)]


def test_the_buy_limit_and_pause_all_reach_the_users_deployments(monkeypatch, api) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(
        deployments,
        "set_buy_limit",
        lambda _pool, user, limit: calls.append(("limit", user, limit)),
    )
    monkeypatch.setattr(
        deployments, "pause_all", lambda _pool, _producer, user: calls.append(("pause all", user))
    )
    monkeypatch.setattr(deployments, "list_deployments", lambda _pool, _user: [])
    monkeypatch.setattr(deployments, "buy_limit", lambda _pool, _user: 5_000.0)
    monkeypatch.setattr(deployments, "bought", lambda _pool, _user, _session: 1_250.0)
    monkeypatch.setattr(orders, "deployed_orders", lambda _connection, _user: [object()] * 2)

    codes = [
        api.http.put("/api/trading/buy-limit", json={"limit": 5000}).status_code,
        api.http.put("/api/trading/buy-limit", json={"limit": None}).status_code,
        api.http.put("/api/trading/buy-limit", json={"limit": 0}).status_code,
        api.http.post("/api/trading/deployments/pause-all").status_code,
    ]
    listed = api.http.get("/api/trading/deployments").json()

    assert codes == [204, 204, 422, 204]
    assert calls == [("limit", 5, 5000.0), ("limit", 5, None), ("pause all", 5)]
    assert (listed["daily_buy_limit"], listed["bought_today"], listed["working_orders"]) == (
        5_000.0,
        1_250.0,
        2,
    )
