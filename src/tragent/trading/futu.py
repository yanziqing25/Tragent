"""Futu's cloud API. Orders only ever go to the user's US paper account."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from http import HTTPStatus

import httpx2
from authlib.common.security import generate_token
from authlib.integrations.base_client import OAuthError
from authlib.integrations.httpx_client import AsyncOAuth2Client, OAuth2Client
from redis import Redis

from tragent import accounts
from tragent.config import Settings
from tragent.notices import Notice, Refused, notice
from tragent.trading import orders

logger = logging.getLogger(__name__)

_ROOT = "https://webapi.futunn.com"
_TOKEN = _ROOT + "/oauth2/token"
# The paper endpoints answer 403 without quote:read, which their documentation leaves out.
_SCOPE = "quote:read trade:read trade:write accid:*"
_US_MARGIN = {"market": 100}
_ENDED = {5: "cancelled", 6: "rejected", 7: "cancelled"}
# How long a refresh token lasts for a client registered without a lifetime of its own. Futu says so
# in its FAQ, does not renew it on refresh, and offers no way to ask.
_GRANT = timedelta(days=14)
# An order sent this long ago is in Futu's lists, if it ever arrived there.
_LISTED_AFTER = timedelta(minutes=1)
_NO_DATA = -10


def _options(settings: Settings, tokens: dict | None = None) -> dict:
    if not (settings.futu_client_id and settings.futu_callback_url):
        raise Refused(HTTPStatus.CONFLICT, notice("broker_unconfigured"))
    return dict(
        client_id=settings.futu_client_id,
        redirect_uri=settings.futu_callback_url,
        scope=_SCOPE,
        code_challenge_method="S256",
        token_endpoint=_TOKEN,
        token=tokens,
        base_url=_ROOT + "/api/v1.0/sim-trade",
        timeout=15,
    )


@contextmanager
def _refusing() -> Iterator[None]:
    try:
        yield
    except OAuthError:
        raise Refused(HTTPStatus.CONFLICT, notice("futu_authorize")) from None
    except httpx2.HTTPError:
        raise Refused(HTTPStatus.SERVICE_UNAVAILABLE, notice("futu_unavailable")) from None


def _body(response: httpx2.Response) -> dict:
    if response.status_code in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
        raise Refused(HTTPStatus.CONFLICT, notice("futu_authorize"))
    response.raise_for_status()
    body = response.json()
    if body["ret_code"] != 0:
        error = body["error"]
        # Futu failed on its own side, and may still have taken the request.
        if error["code"] == "internal_error":
            raise Refused(HTTPStatus.SERVICE_UNAVAILABLE, notice("futu_unavailable"))
        # What Futu says is only "backend business error", whatever the reason.
        logger.warning("Futu refused %s: %s", response.request.url.path, error)
        raise Refused(HTTPStatus.CONFLICT, notice("futu_refused"))
    return body


def authorize(settings: Settings, redis: Redis, user_id: int) -> str:
    verifier = generate_token(48)
    with OAuth2Client(**_options(settings)) as client:
        # The callback page tells the broker by its state.
        url, state = client.create_authorization_url(
            _ROOT + "/oauth2/authorize/confirm",
            state=f"futu.{generate_token()}",
            code_verifier=verifier,
        )
    redis.set(f"futu:oauth:{user_id}:{state}", verifier, ex=600)
    return url


def exchange(
    settings: Settings, redis: Redis, user_id: int, code: str, state: str
) -> tuple[dict, dict[str, accounts.Choice]]:
    """Return the user's tokens, and each account they can link."""

    verifier = redis.getdel(f"futu:oauth:{user_id}:{state}")
    if not verifier:
        raise Refused(HTTPStatus.CONFLICT, notice("futu_authorize"))
    with _refusing(), OAuth2Client(**_options(settings)) as client:
        tokens = client.fetch_token(code=code, code_verifier=verifier)
    tokens["authorized_until"] = (datetime.now(UTC) + _GRANT).timestamp()
    found = paper_accounts(settings, tokens)
    return tokens, {
        row["account_id"]: accounts.Choice(row["account_title"], row["account_id"]) for row in found
    }


def paper_accounts(settings: Settings, tokens: dict) -> list[dict]:
    with _refusing(), OAuth2Client(**_options(settings, tokens)) as client:
        found = _body(client.get("/accounts"))["data"]["accounts"]
    # Type 2 is an account in a trading competition.
    return [
        row
        for row in found
        if row["market_id"] == _US_MARGIN["market"] and row["account_type"] == 1
    ]


def morningstar(settings: Settings, tokens: dict, symbol: str) -> dict:
    """Morningstar's latest report on a US stock; empty for one it does not cover, as an ETF."""

    with _refusing(), OAuth2Client(**_options(settings, tokens)) as client:
        response = client.get(f"{_ROOT}/api/v1.0/quote/US.{symbol}/research/morningstar")
        if response.json().get("ret_code") == _NO_DATA:
            return {}
        return _body(response)["data"]


def snapshot(account: str, cash: dict, positions: list[dict]) -> accounts.Snapshot:
    balance = float(cash["balance"])
    return accounts.Snapshot(
        accounts.Balances(
            account_id=account,
            currency="USD",
            net_liquidation=cash["total_asset"],
            cash=balance,
            buying_power=cash["max_power_long"],
            available_funds=balance - float(cash["hold"]),
            daily_pnl=None,
        ),
        tuple(
            accounts.Position(
                symbol=row["symbol"],
                quantity=row["qty"],
                average_cost=row["cost_price"],
                market_price=row["cur_price"],
                market_value=row["mv"],
                unrealized_pnl=row["profit"],
            )
            # Futu lists them in another order each time.
            for row in sorted(positions, key=lambda row: row["symbol"])
            if float(row["qty"])
        ),
        priced_at=None,
    )


def report(order_id: int, row: dict) -> dict:
    """What Futu lists about an order. It names no executions, only their total so far."""

    fills = []
    if quantity := float(row["cum_qty"]):
        executed = datetime.fromtimestamp(int(row["update_time"]) / 1e6, UTC)
        price = float(row["avg_fill_price"])
        fills.append(orders.Fill(f"futu:{order_id}", quantity, price, None, executed))
    return dict(
        reported=_ENDED.get(row["status"], "submitted"),
        broker_order_id=row["order_id"],
        fills=fills,
    )


class PaperClient:
    """The paper account over Futu's API; a call it does not answer raises ``Refused``."""

    def __init__(
        self, settings: Settings, account: accounts.Account, save: Callable[..., Awaitable[None]]
    ) -> None:
        self._account = account.external_id
        self._client = AsyncOAuth2Client(
            **_options(settings, account.oauth_tokens), update_token=save
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _call(self, method: str, path: str, **kwargs) -> dict:
        url = f"/{self._account}{path}"
        with _refusing():
            response = await self._client.request(method, url, **kwargs)
            if response.status_code == HTTPStatus.UNAUTHORIZED:
                # Futu ends an access token within minutes of issuing a newer one, as when Diagnostics
                # refreshed at the same moment.
                await self._client.refresh_token()
                response = await self._client.request(method, url, **kwargs)
            return _body(response)

    async def read(self) -> accounts.Snapshot:
        cash = await self._call("GET", "/cash-info", params=_US_MARGIN)
        positions = await self._call("GET", "/positions", params=_US_MARGIN)
        return snapshot(self._account, cash["data"], positions["data"]["positions"])

    async def _history(self, since: datetime) -> list[dict]:
        params = _US_MARGIN | dict(time_begin=int(since.timestamp() * 1e6))
        rows = []
        while True:
            body = await self._call("GET", "/history-orders", params=params)
            rows += body["data"]["orders"]
            if not body["pagination"]["has_more"]:
                return rows
            params["next_key"] = body["pagination"]["next_key"]

    async def reports(self, sent: list[orders.Order]) -> dict[int, dict]:
        """What became of each order. The remark finds one whose answer never came."""

        def listed(rows: list[dict]) -> dict[str, dict]:
            return {row["text"]: row for row in rows}

        today = await self._call("GET", "/orders", params=_US_MARGIN)
        rows = listed(today["data"]["orders"])
        missing = [o.created_at for o in sent if f"tragent:{o.id}" not in rows]
        if missing:
            rows = listed(await self._history(min(missing))) | rows
        result = {}
        for order in sent:
            row = rows.get(f"tragent:{order.id}")
            if row is not None:
                result[order.id] = report(order.id, row)
            elif order.updated_at < datetime.now(UTC) - _LISTED_AFTER:
                result[order.id] = dict(reported="cancelled", error=notice("futu_lost"))
        return result

    async def place(self, order: orders.Order) -> dict:
        body = _US_MARGIN | dict(
            symbol=f"US.{order.symbol}",
            qty=str(int(order.quantity)),
            order_side=1 if order.side == "buy" else 2,
            order_type=1 if order.order_type == "limit" else 3,
            order_trade_time_type=1,
            text=f"tragent:{order.id}",
        )
        if order.order_type == "limit":
            body["price"] = str(order.limit_price)
        try:
            placed = await self._call("POST", "/orders", json=body)
        except Refused as refused:
            # Futu may still have taken an order it did not answer for.
            if refused.status_code == HTTPStatus.SERVICE_UNAVAILABLE:
                return dict(error=notice("futu_unconfirmed"))
            return dict(reported="rejected", error=refused.detail)
        return dict(reported="submitted", broker_order_id=placed["data"]["order_id"])

    async def cancel(self, order_id: str) -> Notice | None:
        """Ask Futu to cancel an order; return why it would not."""

        try:
            await self._call("POST", f"/orders/{order_id}/cancel", json=_US_MARGIN)
        except Refused as refused:
            return refused.detail
        return None
