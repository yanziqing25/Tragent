"""Broker accounts, paper orders, strategy deployments and trading events."""

from __future__ import annotations

from datetime import UTC, datetime
from http import HTTPStatus
from time import monotonic, sleep
from typing import Annotated

from fastapi import APIRouter, Query, Response, UploadFile, WebSocket, WebSocketDisconnect, status
from pydantic import UUID4, BaseModel, Field

from tragent import accounts, gateway
from tragent.api.auth import CurrentUserDependency, user_from_token
from tragent.api.dependencies import (
    DatabasePoolDependency,
    KafkaProducerDependency,
    RedisDependency,
    SettingsDependency,
)
from tragent.db import DatabasePool
from tragent.notices import Refused, notice
from tragent.quant.sessions import us_market_date
from tragent.research.service import get_research_report_view
from tragent.trading import deployments, futu, history, messaging, orders, schwab

router = APIRouter(prefix="/api/trading", tags=["trading"])

_OAUTH = {"futu": futu, "schwab": schwab}

# The broker looks for a logged-in Gateway every 10 seconds.
_BROKER_CONNECT_SECONDS = 30
_BROKER_POLL_SECONDS = 0.5


class BrokerCredentials(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1)


class DeployRequest(BaseModel):
    broker_account_id: int
    thread_id: UUID4
    capital: float = Field(gt=0)


class StopRequest(BaseModel):
    # Close the final long or short position.
    close_positions: bool


class DownloadLink(BaseModel):
    url: str


class DeploymentList(BaseModel):
    next_run_at: datetime
    futu_run_at: datetime
    deployments: list[deployments.DeploymentView]
    # None when only the available funds hold buys back.
    daily_buy_limit: float | None
    bought_today: float
    # Orders that pausing every deployment would cancel.
    working_orders: int


class BuyLimit(BaseModel):
    limit: float | None = Field(gt=0)


class AccountView(BaseModel):
    broker: accounts.BrokerName
    broker_account_id: int
    username: str
    connection: accounts.Connection
    balances: accounts.Balances | None
    positions: list[accounts.Position]
    priced_at: datetime | None
    synced_at: datetime | None
    authorized_until: datetime | None
    # What Schwab's own orders and trades were lately, since none come from Tragent.
    activity: schwab.SchwabActivity | None


class BrokerChoice(BaseModel):
    id: int
    broker: accounts.BrokerName
    name: str
    authorized_until: datetime | None


@router.get("/accounts")
def trading_accounts(
    user_id: CurrentUserDependency, pool: DatabasePoolDependency
) -> list[BrokerChoice]:
    """The accounts Tragent can trade on."""

    return [
        BrokerChoice(
            id=account.id,
            broker=account.broker,
            name=account.name,
            authorized_until=account.authorized_until,
        )
        for account in accounts.linked_accounts(pool, user_id)
        if account.environment == "paper"
    ]


class AuthorizationCode(BaseModel):
    code: str
    state: str


class AccountChoice(BaseModel):
    state: str
    index: int


@router.post("/{broker}/authorize")
def authorize_broker(
    broker: accounts.OAuthBroker,
    user_id: CurrentUserDependency,
    settings: SettingsDependency,
    redis: RedisDependency,
) -> str:
    return _OAUTH[broker].authorize(settings, redis, user_id)


@router.post("/{broker}/callback")
def broker_callback(
    broker: accounts.OAuthBroker,
    body: AuthorizationCode,
    user_id: CurrentUserDependency,
    settings: SettingsDependency,
    redis: RedisDependency,
) -> list[accounts.Choice]:
    tokens, choices = _OAUTH[broker].exchange(settings, redis, user_id, body.code, body.state)
    return accounts.offer(redis, user_id, broker, body.state, tokens, choices)


@router.put("/{broker}/account", status_code=204)
def choose_account(
    broker: accounts.OAuthBroker,
    body: AccountChoice,
    user_id: CurrentUserDependency,
    pool: DatabasePoolDependency,
    redis: RedisDependency,
) -> None:
    accounts.choose(pool, redis, user_id, broker, body.state, body.index)


@router.get("/account")
def get_account(
    broker: accounts.BrokerName,
    user_id: CurrentUserDependency,
    pool: DatabasePoolDependency,
    redis: RedisDependency,
    settings: SettingsDependency,
) -> AccountView:
    account = accounts.require_account(pool, user_id, broker)
    activity = None
    if broker == "schwab":
        snapshot = synced_at = None
        connection = accounts.Connection(connected=True, error=None)
        try:
            snapshot, activity = schwab.read(settings, pool, account)
            synced_at = datetime.now(UTC)
        except Refused as refused:
            connection = accounts.Connection(connected=False, error=refused.detail)
    else:
        snapshot, synced_at = accounts.last_snapshot(pool, account.id)
        connection = accounts.connection_status(redis, account.id)
    return AccountView(
        broker=broker,
        broker_account_id=account.id,
        username=account.name,
        connection=connection,
        balances=snapshot.balances if snapshot else None,
        positions=list(snapshot.positions) if snapshot else [],
        priced_at=snapshot.priced_at if snapshot else None,
        synced_at=synced_at,
        authorized_until=account.authorized_until,
        activity=activity,
    )


@router.put("/account", status_code=status.HTTP_204_NO_CONTENT)
def link_account(
    body: BrokerCredentials,
    user_id: CurrentUserDependency,
    pool: DatabasePoolDependency,
    redis: RedisDependency,
) -> None:
    """Log a Gateway in with the paper login, and save the login only once IBKR accepts it."""

    with gateway.gateway_lock(redis, user_id):
        saved = accounts.linked_account(pool, user_id, "ibkr")
        if saved and saved.external_id != body.username:
            raise Refused(HTTPStatus.CONFLICT, notice("unlink_first"))
        try:
            gateway.log_in(user_id, body.username, body.password)
        except Refused:
            # A failed change of login brings back the Gateway of the login still saved.
            if saved:
                gateway.run_gateway(user_id, saved.external_id, saved.ibkr_password)
            raise
        accounts.link(pool, user_id, "ibkr", body.username, password=body.password)


@router.post("/account/reconnect", status_code=status.HTTP_204_NO_CONTENT)
def reconnect_account(
    user_id: CurrentUserDependency,
    pool: DatabasePoolDependency,
    redis: RedisDependency,
) -> None:
    """Rebuild a Gateway without IBKR or its market data now, and return once the broker has
    connected to it."""

    with gateway.gateway_lock(redis, user_id):
        account = accounts.require_account(pool, user_id, "ibkr")
        if accounts.connection_status(redis, account.id).error is None:
            return
        gateway.reconnect(user_id, account.external_id, account.ibkr_password)
    deadline = monotonic() + _BROKER_CONNECT_SECONDS
    while accounts.connection_status(redis, account.id).error and monotonic() < deadline:
        sleep(_BROKER_POLL_SECONDS)


@router.delete("/account", status_code=status.HTTP_204_NO_CONTENT)
def unlink_account(
    broker: accounts.BrokerName,
    user_id: CurrentUserDependency,
    pool: DatabasePoolDependency,
    redis: RedisDependency,
    producer: KafkaProducerDependency,
) -> None:
    """Stop all trading on the account, then forget its login and remove its Gateway."""

    account = accounts.require_account(pool, user_id, broker)
    if broker == "ibkr":
        with gateway.gateway_lock(redis, user_id):
            deployments.wind_down(pool, producer, account.id)
            accounts.unlink(pool, account.id)
            gateway.stop_gateway(user_id)
        deployments.abandon_working_orders(pool, producer, account.id)
    else:
        # An order left at Futu would fill unseen.
        if not deployments.wind_down(pool, producer, account.id):
            raise Refused(HTTPStatus.CONFLICT, notice("futu_working"))
        accounts.unlink(pool, account.id)
    redis.delete(accounts.status_key(account.id))


@router.post("/orders", status_code=status.HTTP_201_CREATED)
def place_order(
    body: orders.OrderRequest,
    user_id: CurrentUserDependency,
    pool: DatabasePoolDependency,
    producer: KafkaProducerDependency,
    response: Response,
) -> orders.Order:
    """Save the order and hand it to the broker process; a repeated request returns the same order."""

    order, created = orders.create_order(pool, user_id, body)
    if created:
        messaging.send_commands(producer, [order], "place")
    else:
        response.status_code = status.HTTP_200_OK
    return order


@router.get("/orders")
def list_orders(
    broker: accounts.BrokerName,
    user_id: CurrentUserDependency,
    pool: DatabasePoolDependency,
    limit: Annotated[int, Query(ge=1)] = 50,
) -> list[orders.Order]:
    account = accounts.require_account(pool, user_id, broker)
    return orders.list_orders(pool, account.id, limit)


@router.delete("/orders/{order_id}", status_code=status.HTTP_202_ACCEPTED)
def cancel_order(
    order_id: int,
    user_id: CurrentUserDependency,
    pool: DatabasePoolDependency,
    producer: KafkaProducerDependency,
) -> orders.Order:
    """Ask the broker process to cancel the order; the WebSocket reports when it is cancelled."""

    order = orders.get_order(pool, order_id)
    if order is None or order.user_id != user_id:
        raise Refused(HTTPStatus.NOT_FOUND, notice("order_not_found"))
    if order.status in orders.FINAL_STATUSES:
        raise Refused(HTTPStatus.CONFLICT, notice("order_final"))
    messaging.send_commands(producer, [order], "cancel")
    return order


@router.post("/deployments", status_code=status.HTTP_201_CREATED)
def deploy_strategy(
    body: DeployRequest,
    user_id: CurrentUserDependency,
    settings: SettingsDependency,
    pool: DatabasePoolDependency,
) -> deployments.Deployment:
    """Deploy what a research task's Critic accepted to the paper account."""

    thread_id = str(body.thread_id)
    report = get_research_report_view(thread_id, user_id=user_id, settings=settings, pool=pool)
    return deployments.deploy(
        pool, user_id, thread_id, report, body.capital, body.broker_account_id
    )


@router.get("/deployments")
def list_deployments(
    user_id: CurrentUserDependency, pool: DatabasePoolDependency
) -> DeploymentList:
    now = datetime.now(UTC)
    with pool.connection() as connection:
        working = orders.deployed_orders(connection, user_id)
    return DeploymentList(
        next_run_at=deployments.next_run(now),
        futu_run_at=deployments.next_run(now, deployments.FUTU_RUN_TIME),
        deployments=deployments.list_deployments(pool, user_id),
        daily_buy_limit=deployments.buy_limit(pool, user_id),
        bought_today=deployments.bought(pool, user_id, us_market_date()),
        working_orders=len(working),
    )


@router.put("/buy-limit", status_code=status.HTTP_204_NO_CONTENT)
def set_buy_limit(
    body: BuyLimit, user_id: CurrentUserDependency, pool: DatabasePoolDependency
) -> None:
    """Cap what all the user's deployments buy in a trading day, or clear the cap with null."""

    deployments.set_buy_limit(pool, user_id, body.limit)


@router.post("/deployments/pause-all", status_code=status.HTTP_204_NO_CONTENT)
def pause_all_deployments(
    user_id: CurrentUserDependency,
    pool: DatabasePoolDependency,
    producer: KafkaProducerDependency,
) -> None:
    """Pause every active deployment and cancel the orders they have working."""

    deployments.pause_all(pool, producer, user_id)


@router.get("/deployments/{deployment_id}/runs")
def list_runs(
    deployment_id: int, user_id: CurrentUserDependency, pool: DatabasePoolDependency
) -> list[deployments.Run]:
    _own_deployment(pool, deployment_id, user_id)
    return deployments.list_runs(pool, deployment_id)


@router.post("/deployments/{deployment_id}/pause", status_code=status.HTTP_204_NO_CONTENT)
def pause_deployment(
    deployment_id: int, user_id: CurrentUserDependency, pool: DatabasePoolDependency
) -> None:
    _own_deployment(pool, deployment_id, user_id)
    if not deployments.set_status(pool, deployment_id, "paused", "active"):
        raise Refused(HTTPStatus.CONFLICT, notice("deployment_not_active"))


@router.post("/deployments/{deployment_id}/resume", status_code=status.HTTP_204_NO_CONTENT)
def resume_deployment(
    deployment_id: int, user_id: CurrentUserDependency, pool: DatabasePoolDependency
) -> None:
    _own_deployment(pool, deployment_id, user_id)
    if not deployments.set_status(pool, deployment_id, "active", "paused"):
        raise Refused(HTTPStatus.CONFLICT, notice("deployment_not_paused"))


@router.post("/deployments/{deployment_id}/stop", status_code=status.HTTP_204_NO_CONTENT)
def stop_deployment(
    deployment_id: int,
    body: StopRequest,
    user_id: CurrentUserDependency,
    pool: DatabasePoolDependency,
    producer: KafkaProducerDependency,
    redis: RedisDependency,
) -> None:
    """Cancel working orders and optionally close the final position before stopping."""
    deployment = _own_deployment(pool, deployment_id, user_id)
    deployments.stop(pool, producer, redis, deployment, close_positions=body.close_positions)


def _own_deployment(pool: DatabasePool, deployment_id: int, user_id: int) -> deployments.Deployment:
    deployment = deployments.get_deployment(pool, deployment_id)
    if deployment is None or deployment.user_id != user_id:
        raise Refused(HTTPStatus.NOT_FOUND, notice("deployment_not_found"))
    return deployment


@router.post("/statements", status_code=status.HTTP_201_CREATED)
def upload_statement(
    file: UploadFile, user_id: CurrentUserDependency, pool: DatabasePoolDependency
) -> history.Statement:
    """Import the stock trades of an IBKR Activity Statement CSV, each trade once."""

    data = file.file.read(history.MAX_STATEMENT_BYTES + 1)
    if len(data) > history.MAX_STATEMENT_BYTES:
        raise Refused(HTTPStatus.CONTENT_TOO_LARGE, notice("statement_too_large"))
    account = accounts.require_account(pool, user_id, "ibkr")
    return history.import_statement(pool, account, file.filename or "statement.csv", data)


@router.get("/statements")
def list_statements(
    user_id: CurrentUserDependency, pool: DatabasePoolDependency
) -> list[history.Statement]:
    return history.list_statements(pool, accounts.require_account(pool, user_id, "ibkr").id)


@router.get("/statements/{statement_id}/download")
def download_statement(
    statement_id: int, user_id: CurrentUserDependency, pool: DatabasePoolDependency
) -> DownloadLink:
    account = accounts.require_account(pool, user_id, "ibkr")
    return DownloadLink(url=history.statement_download_url(pool, account.id, statement_id))


@router.get("/history")
def trade_history(
    broker: accounts.BrokerName,
    user_id: CurrentUserDependency,
    pool: DatabasePoolDependency,
    limit: Annotated[int, Query(ge=1)] = 50,
) -> list[history.HistoryTrade]:
    account = accounts.require_account(pool, user_id, broker)
    return history.trade_history(pool, account.id, limit)


@router.post("/history/sync")
def sync_history(
    user_id: CurrentUserDependency, pool: DatabasePoolDependency, redis: RedisDependency
) -> history.Sync:
    """Bring in the last days' trades of the account that Tragent did not place."""

    account = accounts.require_account(pool, user_id, "ibkr")
    if not accounts.connection_status(redis, account.id).connected:
        raise Refused(HTTPStatus.SERVICE_UNAVAILABLE, notice("gateway_not_connected"))
    return history.sync_fills(pool, account)


@router.get("/history.csv", response_class=Response, responses={200: {"content": {"text/csv": {}}}})
def export_history(
    broker: accounts.BrokerName, user_id: CurrentUserDependency, pool: DatabasePoolDependency
) -> Response:
    """The trade history as a CSV, which the browser saves under its own name."""

    account = accounts.require_account(pool, user_id, broker)
    return Response(history.history_csv(pool, account.id), media_type="text/csv")


@router.websocket("/ws")
async def trading_events(websocket: WebSocket, token: str) -> None:
    """The user's orders as they change and their balances and positions as IBKR updates them.

    Orders come as the REST API returns them, and account snapshots as balances, positions, and
    the time they were read.

    Browsers cannot set headers on a WebSocket, so the access token comes in the query string.
    """

    user_id = user_from_token(token, websocket.app.state.settings)
    if user_id is None:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    # Subscribed before accepting, so no event between the two is missed.
    with websocket.app.state.trading_feed.subscribe(user_id, websocket):
        await websocket.accept()
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
