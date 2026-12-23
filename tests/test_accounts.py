"""Linking, unlinking and reconnecting an account, and what the page shows of it."""

import json
from datetime import UTC, datetime

import pytest
from conftest import make_account

from tragent import accounts, gateway
from tragent.notices import Notice, Refused
from tragent.research import task_runs
from tragent.trading import api as trading_api

_ACCOUNT = "/api/trading/account"
_LOGIN = {"username": "paperuser", "password": "pw"}
_CONNECTED = {"connected": True, "error": None}
_SNAPSHOT = accounts.Snapshot(
    accounts.Balances("DU1", "USD", 1_000_000.0, 900_000.0, 4_000_000.0, 950_000.0, 120.0),
    (accounts.Position("AAPL", 10.0, 95.0, 101.0, 1010.0, 60.0),),
    None,
)


@pytest.fixture
def linked(monkeypatch: pytest.MonkeyPatch) -> dict[int, accounts.Account]:
    """User 5's linked accounts, as the database keeps them."""

    saved: dict[int, accounts.Account] = {}

    def link(_pool, user_id, broker, external_id, *, password=None, tokens=None) -> int:
        saved[8] = make_account(
            8, user_id, broker=broker, external_id=external_id, ibkr_password=password
        )
        return 8

    monkeypatch.setattr(accounts, "link", link)
    monkeypatch.setattr(accounts, "unlink", lambda _pool, account_id: saved.pop(account_id))
    monkeypatch.setattr(
        accounts,
        "linked_accounts",
        lambda _pool, user_id: [a for a in saved.values() if a.user_id == user_id],
    )
    monkeypatch.setattr(
        accounts, "last_snapshot", lambda _pool, _id: (_SNAPSHOT, datetime.now(UTC))
    )
    return saved


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch, api) -> list[tuple]:
    """What the API does to the Gateway and the orders, and whether it held the login's lock."""

    taken: list[tuple] = []
    lock = gateway.gateway_lock(api.redis, 5)

    def record(name: str, result: object = None):
        return lambda *args: taken.append((name, lock.locked(), *args)) or result

    for name in ("log_in", "run_gateway", "reconnect", "stop_gateway"):
        monkeypatch.setattr(gateway, name, record(name))
    for name in ("wind_down", "abandon_working_orders"):
        monkeypatch.setattr(
            trading_api.deployments,
            name,
            lambda _pool, _producer, id_, n=name: record(n, True)(id_),
        )
    return taken


def test_a_saved_snapshot_reads_back_with_unknown_numbers_as_none() -> None:
    position = accounts.Position("AAPL", 1.0, 100.0, float("nan"), None, None)
    saved = json.loads(
        accounts.SNAPSHOT_JSON.dump_json(accounts.Snapshot(_SNAPSHOT.balances, (position,), None))
    )

    restored = accounts.SNAPSHOT_JSON.validate_python(saved)

    assert restored.balances == _SNAPSHOT.balances
    assert restored.positions == (accounts.Position("AAPL", 1.0, 100.0, None, None, None),)


def test_linking_logs_a_gateway_in_and_the_overview_shows_its_status(api, linked, steps) -> None:
    def overview() -> dict:
        return api.http.get(_ACCOUNT, params={"broker": "ibkr"}).json()

    assert api.http.get(_ACCOUNT, params={"broker": "ibkr"}).status_code == 404
    assert api.http.put(_ACCOUNT, json=_LOGIN).status_code == 204
    assert steps == [("log_in", True, 5, "paperuser", "pw")]

    waiting = overview()
    api.redis.set(accounts.status_key(8), json.dumps(_CONNECTED))
    live = overview()

    assert waiting["connection"] == {
        "connected": False,
        "error": {"code": "broker_not_running", "params": {}},
    }
    assert (waiting["broker_account_id"], waiting["username"]) == (8, "paperuser")
    assert "password" not in waiting
    assert live["connection"] == _CONNECTED
    assert live["balances"]["net_liquidation"] == 1_000_000.0
    assert live["positions"][0]["symbol"] == "AAPL"


def test_a_failed_login_is_not_saved_and_restores_the_saved_one(
    monkeypatch: pytest.MonkeyPatch, api, linked, steps
) -> None:
    def log_in(*_args: object) -> None:
        raise Refused(400, Notice(code="ibkr_credentials_rejected", params={}))

    monkeypatch.setattr(gateway, "log_in", log_in)
    wrong = _LOGIN | {"password": "wrong"}

    first = api.http.put(_ACCOUNT, json=wrong)
    assert linked == {} and steps == []
    linked[8] = make_account(8, 5, ibkr_password="right")
    change = api.http.put(_ACCOUNT, json=wrong)

    assert first.status_code == change.status_code == 400
    assert first.json()["detail"] == {"code": "ibkr_credentials_rejected", "params": {}}
    assert linked[8].ibkr_password == "right"
    assert steps == [("run_gateway", True, 5, "paperuser", "right")]


def test_another_login_needs_the_linked_one_unlinked_first(api, linked, steps) -> None:
    linked[8] = make_account(8, 5)

    refused = api.http.put(_ACCOUNT, json=_LOGIN | {"username": "someone"})

    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "unlink_first"
    assert steps == []


def test_unlinking_stops_trading_while_the_gateway_can_still_cancel(api, linked, steps) -> None:
    linked[8] = make_account(8, 5)
    api.redis.set(accounts.status_key(8), json.dumps(_CONNECTED))

    assert api.http.delete(_ACCOUNT, params={"broker": "ibkr"}).status_code == 204

    assert steps == [
        ("wind_down", True, 8),
        ("stop_gateway", True, 5),
        ("abandon_working_orders", False, 8),
    ]
    assert linked == {} and not api.redis.exists(accounts.status_key(8))
    assert api.http.delete(_ACCOUNT, params={"broker": "ibkr"}).status_code == 404


@pytest.mark.parametrize(("ended", "code"), [(True, 204), (False, 409)])
def test_futu_is_unlinked_only_once_its_orders_have_ended(
    monkeypatch: pytest.MonkeyPatch, api, linked, steps, ended: bool, code: int
) -> None:
    linked[8] = make_account(8, 5, broker="futu")
    monkeypatch.setattr(trading_api.deployments, "wind_down", lambda *_args: ended)

    response = api.http.delete(_ACCOUNT, params={"broker": "futu"})

    assert response.status_code == code
    assert bool(linked) is not ended and steps == []


def test_the_status_shows_the_market_the_gateway_once_linked_and_running_studies(
    api, linked
) -> None:
    task_runs.claim_run(api.redis, "study", user_id=5, limit=2)

    unlinked = api.http.get("/api/status").json()
    linked[8] = make_account(8, 5)
    api.redis.set(accounts.status_key(8), json.dumps(_CONNECTED))
    live = api.http.get("/api/status").json()

    assert unlinked["gateway"] is None
    assert unlinked["running_studies"] == 1
    assert unlinked["session"] in {"regular", "pre_market", "after_hours", "overnight", "closed"}
    assert datetime.fromisoformat(unlinked["market_changes_at"]) > datetime.now(UTC)
    assert live["gateway"] == _CONNECTED


@pytest.mark.parametrize(
    "before",
    [None, {"connected": True, "error": {"code": "market_data_not_connected", "params": {}}}],
)
def test_reconnecting_rebuilds_the_gateway_and_waits_for_the_broker(
    monkeypatch: pytest.MonkeyPatch, api, linked, steps, before: dict | None
) -> None:
    linked[8] = make_account(8, 5)
    if before is not None:
        api.redis.set(accounts.status_key(8), json.dumps(before))

    def broker_connects(_seconds: float) -> None:
        api.redis.set(accounts.status_key(8), json.dumps(_CONNECTED))

    monkeypatch.setattr(trading_api, "sleep", broker_connects)

    assert api.http.post(f"{_ACCOUNT}/reconnect").status_code == 204
    assert steps == [("reconnect", True, 5, "paperuser", "pw")]
    assert not gateway.gateway_lock(api.redis, 5).locked()

    # A connected Gateway is left alone.
    assert api.http.post(f"{_ACCOUNT}/reconnect").status_code == 204
    assert len(steps) == 1


def test_reconnecting_reports_why_the_login_failed(
    monkeypatch: pytest.MonkeyPatch, api, linked
) -> None:
    linked[8] = make_account(8, 5)

    def refused(*_args: object) -> None:
        raise Refused(400, Notice(code="ibkr_credentials_rejected", params={}))

    monkeypatch.setattr(gateway, "reconnect", refused)

    response = api.http.post(f"{_ACCOUNT}/reconnect")

    assert response.status_code == 400
    assert response.json()["detail"] == {"code": "ibkr_credentials_rejected", "params": {}}


def test_reconnecting_needs_a_linked_account(api, linked) -> None:
    assert api.http.post(f"{_ACCOUNT}/reconnect").status_code == 404
