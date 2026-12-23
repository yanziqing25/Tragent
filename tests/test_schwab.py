"""Reading a Schwab account, without a Schwab login."""

import base64
from unittest.mock import Mock
from urllib.parse import parse_qs, urlparse

import fakeredis
import httpx2
import pytest
from conftest import make_account
from pydantic import SecretStr

from tragent import accounts
from tragent.config import Settings
from tragent.notices import Refused
from tragent.trading import schwab


@pytest.fixture
def schwab_settings(settings: Settings) -> Settings:
    return settings.model_copy(
        update=dict(
            schwab_user_id=5,
            schwab_app_key="test-key",
            schwab_app_secret=SecretStr("test-secret"),
            schwab_callback_url="https://example.test/account",
        )
    )


class SchwabServer:
    """Answers each path as given, and keeps what it was asked."""

    def __init__(self) -> None:
        self.answers: dict[str, httpx2.Response | Exception] = {}
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        answer = self.answers[request.url.path.removeprefix("/trader/v1/accounts")]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def paths(self) -> list[str]:
        return [r.url.path.removeprefix("/trader/v1/accounts") for r in self.requests]


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> SchwabServer:
    server, client = SchwabServer(), schwab.OAuth2Client
    monkeypatch.setattr(
        schwab,
        "OAuth2Client",
        lambda **options: client(**options, transport=httpx2.MockTransport(server)),
    )
    return server


_TOKEN = "/v1/oauth/token"


def test_authorization_is_one_time_and_only_exposes_masked_choices(
    monkeypatch, schwab_settings, server
):
    redis = fakeredis.FakeRedis()
    with pytest.raises(Refused, match="broker_unconfigured"):
        schwab.authorize(schwab_settings, redis, 6)
    url = schwab.authorize(schwab_settings, redis, 5)
    query = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
    assert (query["client_id"], query["redirect_uri"]) == (
        "test-key",
        "https://example.test/account",
    )
    state = query["state"]
    server.answers = {
        _TOKEN: httpx2.Response(
            200, json=dict(access_token="private", refresh_token="refresh", expires_in=1800)
        ),
        "/accountNumbers": httpx2.Response(
            200, json=[{"accountNumber": "3456789", "hashValue": "private-account-hash"}]
        ),
    }
    held, choices = schwab.exchange(schwab_settings, redis, 5, "one-time-code", state)

    token, numbers = server.requests
    assert parse_qs(token.content.decode()) == {
        "grant_type": ["authorization_code"],
        "code": ["one-time-code"],
        "redirect_uri": ["https://example.test/account"],
    }
    login = base64.b64encode(b"test-key:test-secret").decode()
    assert token.headers["Authorization"] == f"Basic {login}"
    assert numbers.headers["Authorization"] == "Bearer private"
    assert accounts.offer(redis, 5, "schwab", state, held, choices) == [
        accounts.Choice(None, "••••6789")
    ]
    with pytest.raises(Refused, match="schwab_authorize"):
        schwab.exchange(schwab_settings, redis, 5, "one-time-code", state)
    assert len(server.requests) == 2
    link = Mock(return_value=9)
    monkeypatch.setattr(accounts, "link", link)
    accounts.choose(None, redis, 5, "schwab", state, 0)
    assert link.call_args.args == (None, 5, "schwab", "private-account-hash")
    assert link.call_args.kwargs["tokens"]["access_token"] == "private"
    with pytest.raises(Refused):
        accounts.choose(None, redis, 5, "schwab", state, 0)


def _account(expires_at: int = 4_000_000_000) -> accounts.Account:
    return make_account(
        9,
        5,
        broker="schwab",
        environment="live",
        external_id="hash",
        ibkr_password=None,
        oauth_tokens=dict(
            access_token="old", refresh_token="previous", token_type="Bearer", expires_at=expires_at
        ),
    )


def test_an_expired_token_is_refreshed_and_saved_before_the_account_is_read(
    monkeypatch, schwab_settings, server
):
    save = Mock()
    monkeypatch.setattr(accounts, "save_tokens", save)
    equity = {"assetType": "EQUITY", "symbol": "AAPL"}
    stamp = "2026-12-10T12:00:00Z"
    server.answers = {
        _TOKEN: httpx2.Response(200, json={"access_token": "new", "expires_in": 1800}),
        "/hash": httpx2.Response(
            200,
            json={
                "securitiesAccount": dict(
                    accountNumber="8881234",
                    currentBalances=dict(cashBalance=170),
                    positions=[
                        dict(
                            instrument=equity,
                            longQuantity=4,
                            shortQuantity=0,
                            averagePrice=100,
                            marketValue=420,
                        )
                    ],
                )
            },
        ),
        "/hash/orders": httpx2.Response(
            200,
            json=[
                dict(
                    enteredTime=stamp,
                    status=status,
                    orderLegCollection=[
                        dict(instrument=equity, quantity=4, instruction=instruction)
                    ],
                )
                for status, instruction in [("FILLED", "BUY_TO_COVER"), ("QUEUED", "SELL_SHORT")]
            ],
        ),
        "/hash/transactions": httpx2.Response(
            200,
            json=[
                dict(
                    time=stamp,
                    transferItems=[
                        dict(instrument=equity, amount=-4, price=105),
                        dict(instrument={"assetType": "CURRENCY"}),
                    ],
                )
            ],
        ),
    }

    snapshot, activity = schwab.read(schwab_settings, None, _account(expires_at=0))

    assert server.paths() == [_TOKEN, "/hash", "/hash/orders", "/hash/transactions"]
    refresh = parse_qs(server.requests[0].content.decode())
    assert (refresh["grant_type"], refresh["refresh_token"]) == (["refresh_token"], ["previous"])
    assert all(r.headers["Authorization"] == "Bearer new" for r in server.requests[1:])
    (_pool, account_id, tokens) = save.call_args.args
    assert (account_id, tokens["access_token"], tokens["refresh_token"]) == (9, "new", "previous")
    assert snapshot.balances.account_id == "••••1234"
    assert snapshot.positions[0].unrealized_pnl == 20
    assert [(order.side, order.status) for order in activity.orders] == [
        ("buy", "filled"),
        ("sell", "pending_submit"),
    ]
    assert [trade.side for trade in activity.trades] == ["sell"]


@pytest.mark.parametrize(
    ("answers", "code"),
    [
        ({_TOKEN: httpx2.Response(400, json=dict(error="invalid_grant"))}, "schwab_authorize"),
        ({"/hash": httpx2.Response(401)}, "schwab_authorize"),
        ({"/hash": httpx2.Response(500)}, "account_sync_failed"),
        ({"/hash": httpx2.ConnectError("down")}, "account_sync_failed"),
    ],
)
def test_a_refused_login_asks_for_authorization_and_an_outage_does_not(
    schwab_settings, server, answers, code
):
    server.answers = answers
    account = _account(expires_at=0 if _TOKEN in answers else 4_000_000_000)
    with pytest.raises(Refused, match=code):
        schwab.read(schwab_settings, None, account)
