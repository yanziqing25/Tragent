"""Orders: the status machine, creating one, and the order API."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from conftest import FakeMessage, make_order
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from tragent.api.auth import create_access_token
from tragent.config import Settings
from tragent.notices import Refused, notice
from tragent.trading import messaging, orders


@pytest.mark.parametrize(
    ("current", "reported", "filled", "expected"),
    [
        ("pending_submit", None, 0, "pending_submit"),
        ("pending_submit", "submitted", 0, "submitted"),
        ("submitted", "submitted", 4, "partially_filled"),
        ("partially_filled", "cancelled", 4, "cancelled"),
        ("submitted", "rejected", 0, "rejected"),
        # A cancellation claim cannot outlast fills that complete the order.
        ("cancelled", None, 10, "filled"),
        # An end status holds against later reports.
        ("cancelled", "submitted", 4, "cancelled"),
        ("filled", "cancelled", 10, "filled"),
    ],
)
def test_next_status(current, reported, filled, expected) -> None:
    assert orders.next_status(current, reported, filled, 10) == expected


def test_order_requests_need_a_price_only_for_limit_orders() -> None:
    def request(**fields: object) -> orders.OrderRequest:
        values = dict(client_order_id=uuid4(), broker_account_id=8, side="buy", quantity=1)
        return orders.OrderRequest(**values | {"symbol": "brk.b"} | fields)

    assert request(order_type="market").symbol == "BRK.B"
    assert request(order_type="limit", limit_price=10).limit_price == 10
    for invalid in (
        {"order_type": "market", "limit_price": 10},
        {"order_type": "limit"},
        {"order_type": "market", "symbol": "AAPL;"},
    ):
        with pytest.raises(ValidationError):
            request(**invalid)


@pytest.mark.parametrize(
    ("account", "order_type", "code"),
    [
        ({"broker": "schwab", "environment": "live"}, "market", "broker_unsupported"),
        ({"broker": "futu", "environment": "paper"}, "moo", "broker_unsupported"),
        # Another user's account, or one unlinked meanwhile.
        (None, "market", "account_not_linked"),
    ],
)
def test_an_order_needs_a_linked_account_that_takes_it(account, order_type, code) -> None:
    connection = Mock(transaction=nullcontext)
    connection.execute.return_value.fetchone.return_value = account
    pool = SimpleNamespace(connection=lambda: nullcontext(connection))
    request = orders.OrderRequest(
        broker_account_id=88,
        client_order_id=uuid4(),
        symbol="AAPL",
        order_type=order_type,
        side="buy",
        quantity=10,
    )

    with pytest.raises(Refused, match=code):
        orders.create_order(pool, 6, request)

    connection.execute.assert_called_once()
    assert connection.execute.call_args.args[1] == (88, 6)


def _command(kind: str, order_id: int) -> tuple[str, str, str]:
    value = {"type": kind, "broker_account_id": 8, "order_id": order_id}
    return messaging.COMMANDS, "5", json.dumps(value)


def test_placing_an_order_is_idempotent_and_needs_a_linked_account(
    monkeypatch: pytest.MonkeyPatch, api, kafka, settings: Settings
) -> None:
    saved: dict[object, orders.Order] = {}

    def create_order(_pool, user_id, request):
        if user_id != 5:
            raise Refused(409, notice("account_not_linked"))
        if request.client_order_id in saved:
            return saved[request.client_order_id], False
        saved[request.client_order_id] = make_order(client_order_id=request.client_order_id)
        return saved[request.client_order_id], True

    monkeypatch.setattr(orders, "create_order", create_order)
    body = {
        "client_order_id": str(uuid4()),
        "broker_account_id": 8,
        "symbol": "aapl",
        "side": "buy",
        "order_type": "limit",
        "quantity": 10,
        "limit_price": 150,
    }

    first = api.http.post("/api/trading/orders", json=body)
    repeated = api.http.post("/api/trading/orders", json=body)
    api.http.headers["Authorization"] = f"Bearer {create_access_token(6, settings)}"
    unlinked = api.http.post("/api/trading/orders", json={**body, "client_order_id": str(uuid4())})

    assert (first.status_code, repeated.status_code, unlinked.status_code) == (201, 200, 409)
    assert first.json()["id"] == repeated.json()["id"] == 12
    assert kafka.producer.messages == [_command("place", 12)]


def test_only_open_orders_of_ones_own_can_be_cancelled(
    monkeypatch: pytest.MonkeyPatch, api, kafka
) -> None:
    known = {
        12: make_order(status="submitted"),
        13: make_order(id=13, status="filled"),
        14: make_order(id=14, user_id=6),
    }
    monkeypatch.setattr(orders, "get_order", lambda _pool, order_id: known.get(order_id))

    responses = [
        api.http.delete(f"/api/trading/orders/{order_id}").status_code
        for order_id in (12, 13, 14, 99)
    ]

    assert responses == [202, 409, 404, 404]
    assert kafka.producer.messages == [_command("cancel", 12)]


def test_the_websocket_needs_a_token_and_relays_the_users_messages_by_type(
    api, kafka, settings: Settings
) -> None:
    with pytest.raises(WebSocketDisconnect):
        with api.http.websocket_connect("/api/trading/ws?token=bad"):
            pass

    token = create_access_token(5, settings)
    with api.http.websocket_connect(f"/api/trading/ws?token={token}") as socket:
        (events,) = kafka.consumers
        events.messages.append(FakeMessage("6", orders.order_json(make_order(id=1, user_id=6))))
        events.messages.append(FakeMessage("5", orders.order_json(make_order(id=2))))
        snapshot = b'{"balances": null, "positions": [], "synced_at": "2026-10-23T17:00:00Z"}'
        events.messages.append(FakeMessage("5", snapshot, messaging.ACCOUNT_SNAPSHOTS))

        order = json.loads(socket.receive_text())
        account = json.loads(socket.receive_text())

    assert (order["type"], order["data"]["id"]) == ("order", 2)
    assert account == {"type": "account", "data": json.loads(snapshot)}
