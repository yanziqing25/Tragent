"""A Futu paper account over the cloud API, without a Futu login."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, urlparse

import fakeredis
import httpx2
import pytest
from conftest import FakeProducer, Orders, Tasks, make_account, make_order

from tragent import accounts
from tragent.config import Settings
from tragent.notices import Refused, notice
from tragent.trading import futu, messaging, orders
from tragent.trading.broker import futu_account
from tragent.trading.broker.futu_account import FutuAccount

_TOKENS = dict(access_token="access", refresh_token="refresh", expires_at=4_000_000_000)
_ORDERS = ("POST", "/1234/orders")


def _account(**tokens: object) -> accounts.Account:
    return make_account(
        8,
        5,
        broker="futu",
        external_id="1234",
        ibkr_password=None,
        oauth_tokens=_TOKENS | tokens,
    )


class FutuServer:
    """Answers as Futu does. A path not given an answer has nothing listed."""

    def __init__(self) -> None:
        self.answers: dict[tuple[str, str], object] = {
            ("GET", "/1234/cash-info"): dict(
                balance="900.00", hold="100", max_power_long="2000", total_asset="1000"
            )
        }
        self.requests: list[tuple[str, str, httpx2.Request]] = []
        # An access token Futu no longer takes, though it has time left.
        self.ended: str | None = None

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path.removeprefix("/api/v1.0/sim-trade")
        self.requests.append((request.method, path, request))
        if request.headers.get("Authorization") == f"Bearer {self.ended}":
            return httpx2.Response(401, json=dict(code=-12006))
        answer = self.answers.get((request.method, path), {"orders": [], "positions": []})
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, httpx2.Response):
            return answer
        page = {"has_more": False, "next_key": "0"}
        return httpx2.Response(200, json=dict(ret_code=0, data=answer, pagination=page))

    def sent(self, method: str, path: str) -> list[httpx2.Request]:
        return [r for m, p, r in self.requests if (m, p) == (method, path)]


def _refusal(message: str, code: str = "backend_biz_error") -> httpx2.Response:
    return httpx2.Response(200, json=dict(ret_code=-5, error=dict(code=code, message=message)))


def _listed(**changes: object) -> dict:
    """The order as Futu lists it."""

    row = dict(order_id="129", status=2, cum_qty="0", avg_fill_price="0", text="tragent:12")
    return row | dict(update_time="1797357900000000") | changes


@pytest.fixture
def futu_settings(settings: Settings) -> Settings:
    return settings.model_copy(
        update=dict(futu_client_id="tragent", futu_callback_url="https://example.test/account")
    )


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch, futu_settings: Settings) -> FutuServer:
    server, options = FutuServer(), futu._options
    monkeypatch.setattr(
        futu, "_options", lambda *a: options(*a) | dict(transport=httpx2.MockTransport(server))
    )
    monkeypatch.setattr(futu_account, "load_settings", lambda: futu_settings)
    monkeypatch.setattr(futu_account, "us_session", lambda _now: "regular")
    monkeypatch.setattr(accounts, "save_snapshot", AsyncMock())
    return server


@pytest.fixture
def client(futu_settings: Settings, server: FutuServer) -> futu.PaperClient:
    return futu.PaperClient(futu_settings, _account(), AsyncMock())


class _Desk:
    """User 5's Futu account 8 in the broker, with these orders saved."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *saved: orders.Order) -> None:
        self.orders = Orders(monkeypatch, *saved)
        self.producer = FakeProducer()
        self.redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        self.tasks = Tasks()
        self.account = FutuAccount(_account(), None, self.redis, self.producer, self.tasks)

    def sync(self) -> dict:
        self.tasks.run(self.account.sync())
        return json.loads(asyncio.run(self.redis.get(accounts.status_key(8))))

    def command(self, command: messaging.Command, order_id: int = 12) -> None:
        self.tasks.run(self.account.handle(command, order_id))

    def events(self) -> list[dict]:
        return [
            json.loads(value)
            for topic, _key, value in self.producer.messages
            if topic == messaging.ORDER_EVENTS
        ]


# Linking ------------------------------------------------------------------------------------------


def test_authorization_links_only_a_us_paper_stock_account(monkeypatch, futu_settings, server):
    redis = fakeredis.FakeRedis(decode_responses=True)
    url = futu.authorize(futu_settings, redis, 5)
    query = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
    assert query["code_challenge_method"] == "S256" and "quote:read" in query["scope"]
    assert query["redirect_uri"] == "https://example.test/account"
    server.answers["POST", "/oauth2/token"] = httpx2.Response(
        200, json=dict(access_token="new", refresh_token="refresh", expires_in=7200)
    )
    kinds = (("1", 1, 1), ("2", 100, 2), ("3", 100, 1))
    server.answers["GET", "/accounts"] = {
        "accounts": [
            dict(account_id=i, account_title=f"#{i}", market_id=m, account_type=t)
            for i, m, t in kinds
        ]
    }
    state = query["state"]
    tokens, choices = futu.exchange(futu_settings, redis, 5, "code", state)
    assert choices == {"3": accounts.Choice("#3", "3")}
    left = tokens["authorized_until"] - datetime.now(UTC).timestamp()
    assert timedelta(days=14) - timedelta(minutes=1) < timedelta(seconds=left) <= timedelta(days=14)
    assert server.sent("GET", "/accounts")[0].headers["Authorization"] == "Bearer new"
    with pytest.raises(Refused, match="futu_authorize"):
        futu.exchange(futu_settings, redis, 5, "code", state)

    assert accounts.offer(redis, 5, "futu", state, tokens, choices) == [accounts.Choice("#3", "3")]
    link = Mock(return_value=8)
    monkeypatch.setattr(accounts, "link", link)
    with pytest.raises(Refused):
        accounts.choose(None, redis, 6, "futu", state, 0)
    redis.set(accounts.status_key(8), "authorize again")
    accounts.choose(None, redis, 5, "futu", state, 0)
    assert not redis.exists(accounts.status_key(8))
    assert link.call_args.args == (None, 5, "futu", "3")
    assert link.call_args.kwargs["tokens"]["refresh_token"] == "refresh"


def test_morningstars_report_is_empty_for_a_symbol_it_does_not_cover(futu_settings, server):
    def path(symbol: str) -> str:
        return f"/api/v1.0/quote/US.{symbol}/research/morningstar"

    server.answers["GET", path("BRK.B")] = {"star_rating": 4}
    server.answers["GET", path("SPY")] = httpx2.Response(
        200, json=dict(ret_code=-10, error=dict(code="no_data"))
    )
    tokens = _account().oauth_tokens

    assert futu.morningstar(futu_settings, tokens, "BRK.B") == {"star_rating": 4}
    assert futu.morningstar(futu_settings, tokens, "SPY") == {}
    server.ended = tokens["access_token"]
    with pytest.raises(Refused, match="futu_authorize"):
        futu.morningstar(futu_settings, tokens, "BRK.B")


def test_an_expired_token_is_refreshed_for_all_and_a_refused_one_asks_for_authorization(
    futu_settings, server
):
    save = AsyncMock()
    client = futu.PaperClient(futu_settings, _account(expires_at=1), save)
    server.answers["POST", "/oauth2/token"] = httpx2.Response(
        200, json=dict(access_token="new", expires_in=7200)
    )
    asyncio.run(client.read())
    assert server.sent("GET", "/1234/positions")[0].headers["Authorization"] == "Bearer new"
    # Futu does not send the refresh token again.
    [tokens] = save.call_args.args
    assert (tokens["access_token"], tokens["refresh_token"]) == ("new", "refresh")
    assert tokens["expires_at"] > datetime.now(UTC).timestamp()
    assert save.call_args.kwargs == {"refresh_token": "refresh"}

    # Diagnostics refreshes one for its own check while no Broker does.
    server.answers["GET", "/accounts"] = {"accounts": []}
    server.answers["POST", "/oauth2/token"] = httpx2.Response(
        200, json=dict(access_token="newer", expires_in=7200)
    )
    assert futu.paper_accounts(futu_settings, _account(expires_at=1).oauth_tokens) == []
    assert server.sent("GET", "/accounts")[0].headers["Authorization"] == "Bearer newer"

    server.answers["POST", "/oauth2/token"] = httpx2.Response(400, json=dict(error="invalid_grant"))
    with pytest.raises(Refused, match="futu_authorize"):
        asyncio.run(futu.PaperClient(futu_settings, _account(expires_at=1), save).read())
    assert save.await_count == 1


def test_a_token_futu_ends_early_is_replaced_before_the_order_is_refused(client, server):
    server.ended = "access"
    server.answers["POST", "/oauth2/token"] = httpx2.Response(
        200, json=dict(access_token="new", expires_in=7200)
    )
    server.answers[_ORDERS] = dict(order_id="129")
    placed = asyncio.run(client.place(make_order()))
    assert placed == dict(reported="submitted", broker_order_id="129")
    assert [request.headers["Authorization"] for request in server.sent(*_ORDERS)] == [
        "Bearer access",
        "Bearer new",
    ]

    # Without a new token, the authorization itself has ended.
    server.ended = "new"
    server.answers["POST", "/oauth2/token"] = httpx2.Response(400, json=dict(error="invalid_grant"))
    refused = asyncio.run(client.place(make_order()))
    assert refused == dict(reported="rejected", error=notice("futu_authorize"))


# The cloud API ------------------------------------------------------------------------------------


def test_the_account_is_read_with_its_open_positions(client, server):
    row = dict(cost_price="100", cur_price="120", mv="1200", profit="200")
    server.answers["GET", "/1234/positions"] = {
        "positions": [
            row | dict(symbol="NVDA", qty="10"),
            row | dict(symbol="MU", qty="-5", mv="-600", profit="-100"),
            row | dict(symbol="F", qty="0"),
        ]
    }
    result = asyncio.run(client.read())
    assert result.balances == accounts.Balances("1234", "USD", 1000, 900, 2000, 800, None)
    assert result.positions == (
        accounts.Position("MU", -5, 100, 120, -600, -100),
        accounts.Position("NVDA", 10, 100, 120, 1200, 200),
    )


def test_an_order_carries_its_reference_to_futu(client, server):
    server.answers[_ORDERS] = dict(order_id="129")

    assert asyncio.run(client.place(make_order())) == dict(
        reported="submitted", broker_order_id="129"
    )

    (request,) = server.sent(*_ORDERS)
    assert json.loads(request.content) == dict(
        market=100,
        symbol="US.AAPL",
        qty="10",
        order_side=1,
        order_type=1,
        order_trade_time_type=1,
        text="tragent:12",
        price="150.0",
    )


@pytest.mark.parametrize(
    "answer,reported,code",
    [
        (httpx2.ReadTimeout("late"), None, "futu_unconfirmed"),
        (httpx2.Response(504), None, "futu_unconfirmed"),
        (_refusal("internal call failed", "internal_error"), None, "futu_unconfirmed"),
        (_refusal("no buying power"), "rejected", "futu_refused"),
    ],
)
def test_only_an_answer_from_futu_rejects_an_order(client, server, answer, reported, code):
    server.answers[_ORDERS] = answer
    result = asyncio.run(client.place(make_order()))
    assert result.get("reported") == reported and result["error"]["code"] == code


def test_an_order_is_found_by_its_reference_today_and_in_the_history(client, server):
    # A restart between the request and the reply left it without Futu's order ID.
    unknown = make_order(status="submitted")
    partial = _listed(status=3, cum_qty="3", avg_fill_price="100")
    server.answers["GET", "/1234/orders"] = {"orders": [partial]}
    fill = orders.Fill("futu:12", 3, 100, None, datetime(2026, 12, 15, 18, 5, tzinfo=UTC))
    assert asyncio.run(client.reports([unknown])) == {
        12: dict(reported="submitted", broker_order_id="129", fills=[fill])
    }

    # An order of an earlier day is only in the history.
    server.answers["GET", "/1234/orders"] = {"orders": []}
    ended = _listed(status=7, cum_qty="7", avg_fill_price="102")
    server.answers["GET", "/1234/history-orders"] = {"orders": [ended]}
    result = asyncio.run(client.reports([unknown]))[12]
    assert result["reported"] == "cancelled"
    assert [(fill.exec_id, fill.shares) for fill in result["fills"]] == [("futu:12", 7)]


def test_an_unfilled_order_has_no_fill(client, server):
    server.answers["GET", "/1234/orders"] = {"orders": [_listed(avg_fill_price="")]}
    result = asyncio.run(client.reports([make_order(status="submitted")]))[12]
    assert result == dict(reported="submitted", broker_order_id="129", fills=[])


def test_a_sent_order_missing_from_futus_lists_ends_after_a_minute(client, server):
    now = datetime.now(UTC)
    just_sent = make_order(status="submitted")
    lost = make_order(id=13, status="submitted", updated_at=now - timedelta(minutes=2))
    assert asyncio.run(client.reports([just_sent, lost])) == {
        13: dict(reported="cancelled", error=notice("futu_lost"))
    }
    server.answers["GET", "/1234/history-orders"] = httpx2.ConnectError("down")
    with pytest.raises(Refused, match="futu_unavailable"):
        asyncio.run(client.reports([lost]))


# The account in the broker ------------------------------------------------------------------------


def test_a_sync_saves_the_account_and_brings_its_sent_orders_up_to_date(monkeypatch, server):
    desk = _Desk(monkeypatch, make_order(status="submitted"))
    server.answers["GET", "/1234/orders"] = {
        "orders": [_listed(status=4, cum_qty="10", avg_fill_price="100")]
    }

    assert desk.sync() == {"connected": True, "error": None}

    _pool, account_id, saved = accounts.save_snapshot.await_args.args
    assert (account_id, saved.balances.net_liquidation) == (8, 1000)
    [(topic, key, value), _event] = desk.producer.messages
    assert (topic, key) == (messaging.ACCOUNT_SNAPSHOTS, "5")
    assert json.loads(value)["broker"] == "futu"
    assert desk.orders[12].status == "filled" and [e["status"] for e in desk.events()] == ["filled"]
    assert not server.sent(*_ORDERS)


def test_a_placed_order_is_saved_as_sent_before_futu_hears_of_it(monkeypatch, server):
    desk = _Desk(monkeypatch, make_order())
    seen: list[str] = []

    def place(_request: httpx2.Request) -> httpx2.Response:
        seen.append(desk.orders[12].status)
        return httpx2.Response(200, json=dict(ret_code=0, data=dict(order_id="129")))

    answer = server.__call__
    monkeypatch.setattr(
        FutuServer, "__call__", lambda _s, r: place(r) if r.method == "POST" else answer(r)
    )
    desk.command("place")

    assert seen == ["submitted"]
    assert desk.orders[12].broker_order_id == "129" and desk.orders[12].error is None


def test_an_order_ended_meanwhile_is_not_sent(monkeypatch, server):
    desk = _Desk(monkeypatch, make_order(status="cancelled"))
    # The broker read it a moment before it was cancelled.
    desk.tasks.run(desk.account.submit(make_order()))
    assert not server.requests


def test_an_order_past_its_minute_or_outside_market_hours_is_rejected(monkeypatch, server):
    late = datetime.now(UTC) - timedelta(minutes=2)
    desk = _Desk(monkeypatch, make_order(created_at=late), make_order(id=13))
    desk.command("place", 12)
    monkeypatch.setattr(futu_account, "us_session", lambda _now: "pre_market")
    desk.command("place", 13)

    assert [(desk.orders[i].status, desk.orders[i].error["code"]) for i in (12, 13)] == [
        ("rejected", "order_not_sent_in_time"),
        ("rejected", "futu_hours"),
    ]
    assert not server.requests


def test_an_order_never_sent_is_cancelled_without_asking_futu(monkeypatch, server):
    desk = _Desk(monkeypatch, make_order())
    desk.command("cancel")
    assert desk.orders[12].status == "cancelled" and not server.requests


@pytest.mark.parametrize("filled", [True, False])
def test_a_cancel_futu_refuses_shows_what_became_of_the_order(monkeypatch, server, filled):
    desk = _Desk(monkeypatch, make_order(status="submitted", broker_order_id="129"))
    server.answers["POST", "/1234/orders/129/cancel"] = _refusal("no")
    row = _listed(status=4, cum_qty="10", avg_fill_price="100") if filled else _listed()
    server.answers["GET", "/1234/orders"] = {"orders": [row]}

    desk.command("cancel")

    order = desk.orders[12]
    if filled:
        assert (order.status, order.error) == ("filled", None)
    else:
        assert (order.status, order.error) == ("submitted", notice("futu_refused"))


def test_a_cancel_of_an_order_futu_has_not_confirmed_says_so_every_time(monkeypatch, server):
    desk = _Desk(monkeypatch, make_order(status="submitted"))
    for _attempt in range(2):
        desk.command("cancel")
    assert [event["error"] for event in desk.events()] == [notice("futu_unconfirmed")] * 2
    assert not server.requests


def test_an_outage_expires_only_unsent_orders(monkeypatch, server):
    late = datetime.now(UTC) - timedelta(minutes=2)
    desk = _Desk(
        monkeypatch,
        make_order(created_at=late),
        make_order(id=13, created_at=late, status="submitted"),
    )
    server.answers["GET", "/1234/cash-info"] = httpx2.ConnectError("down")

    assert desk.sync() == {
        "connected": False,
        "error": {"code": "futu_unavailable", "params": {}},
    }
    assert (desk.orders[12].status, desk.orders[12].error) == (
        "rejected",
        notice("order_not_sent_in_time"),
    )
    assert desk.orders[13].status == "submitted" and not server.sent(*_ORDERS)


def test_a_slow_futu_does_not_hold_up_other_accounts_commands(monkeypatch, server):
    desk = _Desk(monkeypatch, make_order())

    async def scenario() -> None:
        async with desk.account.lock:
            # The broker commits a batch once each of its commands was handed over.
            await asyncio.wait_for(desk.account.handle("place", 12), 1)
            assert not server.requests
        await desk.tasks.finish()

    asyncio.run(scenario())
    assert len(server.sent(*_ORDERS)) == 1


def test_an_account_no_longer_followed_closes_its_client(monkeypatch, server):
    desk = _Desk(monkeypatch)
    asyncio.run(desk.account.close())
    assert desk.account._client._client.is_closed
