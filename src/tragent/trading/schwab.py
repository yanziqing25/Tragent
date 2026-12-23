"""Schwab's Trader API for individuals. It only reads accounts; no order ever goes to Schwab."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from http import HTTPStatus

import httpx2
from authlib.common.security import generate_token
from authlib.integrations.base_client import OAuthError
from authlib.integrations.httpx_client import OAuth2Client
from redis import Redis

from tragent import accounts
from tragent.config import Settings
from tragent.db import DatabasePool
from tragent.notices import Refused, notice
from tragent.trading.orders import Side, Status

_ROOT = "https://api.schwabapi.com"
# An order in any other state of Schwab's has not reached the market yet.
_STATUSES: dict[str, Status] = {
    "WORKING": "submitted",
    "FILLED": "filled",
    "CANCELED": "cancelled",
    "REPLACED": "cancelled",
    "EXPIRED": "cancelled",
    "REJECTED": "rejected",
}


@dataclass(frozen=True)
class ActivityRow:
    time: datetime
    symbol: str
    side: Side
    quantity: float
    price: float | None
    status: Status | None


@dataclass(frozen=True)
class SchwabActivity:
    orders: list[ActivityRow]
    trades: list[ActivityRow]


@contextmanager
def _connect(settings: Settings, user_id: int, **options) -> Iterator[OAuth2Client]:
    """A client of the one Schwab app, which serves its owner only."""

    if not (
        settings.schwab_user_id == user_id
        and settings.schwab_app_key
        and settings.schwab_app_secret
        and settings.schwab_callback_url
    ):
        raise Refused(HTTPStatus.CONFLICT, notice("broker_unconfigured"))
    try:
        with OAuth2Client(
            client_id=settings.schwab_app_key,
            client_secret=settings.schwab_app_secret.get_secret_value(),
            redirect_uri=settings.schwab_callback_url,
            token_endpoint=_ROOT + "/v1/oauth/token",
            base_url=_ROOT + "/trader/v1/accounts",
            timeout=15,
            **options,
        ) as client:
            yield client
    except OAuthError:
        raise Refused(HTTPStatus.CONFLICT, notice("schwab_authorize")) from None
    except httpx2.HTTPError:
        raise Refused(HTTPStatus.BAD_GATEWAY, notice("account_sync_failed")) from None


def _get(client: OAuth2Client, path: str, **params):
    response = client.get(path, params=params)
    if response.status_code in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
        raise Refused(HTTPStatus.CONFLICT, notice("schwab_authorize"))
    return response.raise_for_status().json()


def authorize(settings: Settings, redis: Redis, user_id: int) -> str:
    with _connect(settings, user_id) as client:
        # The callback page tells the broker by its state.
        url, state = client.create_authorization_url(
            _ROOT + "/v1/oauth/authorize", state=f"schwab.{generate_token()}"
        )
    redis.set(f"schwab:oauth:{user_id}:{state}", "1", ex=600)
    return url


def exchange(
    settings: Settings, redis: Redis, user_id: int, code: str, state: str
) -> tuple[dict, dict[str, accounts.Choice]]:
    """Return the user's tokens, and each account they can link, by its masked number."""

    if not redis.getdel(f"schwab:oauth:{user_id}:{state}"):
        raise Refused(HTTPStatus.CONFLICT, notice("schwab_authorize"))
    with _connect(settings, user_id) as client:
        tokens = client.fetch_token(code=code)
        found = _get(client, "/accountNumbers")
    return tokens, {
        item["hashValue"]: accounts.Choice(None, _masked(item["accountNumber"])) for item in found
    }


def read(
    settings: Settings, pool: DatabasePool, account: accounts.Account
) -> tuple[accounts.Snapshot, SchwabActivity]:
    """The account's balances and positions, and its open orders and trades of the last month."""

    end = datetime.now(UTC)
    since, until = [
        time.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        for time in (end - timedelta(days=30), end)
    ]
    path = "/" + account.external_id

    save = partial(accounts.save_tokens, pool, account.id)
    with _connect(
        settings, account.user_id, token=account.oauth_tokens, update_token=save
    ) as client:
        get = partial(_get, client)
        held = get(path, fields="positions")["securitiesAccount"]
        orders = get(path + "/orders", fromEnteredTime=since, toEnteredTime=until)
        trades = get(path + "/transactions", startDate=since, endDate=until, types="TRADE")
    return _snapshot(held), _activity(orders, trades)


def _masked(number: object) -> str:
    return "••••" + str(number)[-4:]


def _snapshot(data: dict) -> accounts.Snapshot:
    values = data["currentBalances"]
    balances = accounts.Balances(
        account_id=_masked(data["accountNumber"]),
        currency="USD",
        net_liquidation=values.get("liquidationValue"),
        cash=values.get("cashBalance"),
        buying_power=values.get("buyingPower"),
        # A cash account has only the second.
        available_funds=values.get("availableFunds", values.get("cashAvailableForTrading")),
        daily_pnl=None,
    )
    positions = []
    for item in data.get("positions", []):
        shares = item["longQuantity"] - item["shortQuantity"]
        if item["instrument"]["assetType"] != "EQUITY" or not shares:
            continue
        cost, value = item.get("averagePrice"), item["marketValue"]
        positions.append(
            accounts.Position(
                symbol=item["instrument"]["symbol"],
                quantity=shares,
                average_cost=cost,
                market_price=value / shares,
                market_value=value,
                unrealized_pnl=None if cost is None else value - cost * shares,
            )
        )
    return accounts.Snapshot(balances, tuple(positions), priced_at=None)


def _activity(open_orders: list[dict], transactions: list[dict]) -> SchwabActivity:
    return SchwabActivity(
        orders=[
            ActivityRow(
                time=datetime.fromisoformat(order["enteredTime"]),
                symbol=leg["instrument"]["symbol"],
                side="buy" if leg["instruction"].startswith("BUY") else "sell",
                quantity=leg["quantity"],
                price=order.get("price"),
                status=_STATUSES.get(order["status"], "pending_submit"),
            )
            for order in open_orders
            for leg in order.get("orderLegCollection", [])
            if leg["instrument"]["assetType"] == "EQUITY"
        ],
        trades=[
            ActivityRow(
                time=datetime.fromisoformat(trade["time"]),
                symbol=item["instrument"]["symbol"],
                side="buy" if item["amount"] > 0 else "sell",
                quantity=abs(item["amount"]),
                price=item.get("price"),
                status=None,
            )
            for trade in transactions
            for item in trade.get("transferItems", [])
            if item["instrument"]["assetType"] == "EQUITY"
        ],
    )
