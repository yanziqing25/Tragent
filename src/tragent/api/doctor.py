"""Small live checks of the services the application needs, for signed-in users."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from http import HTTPStatus
from time import perf_counter

from fastapi import APIRouter, Depends
from ib_async import MarketDataType
from langgraph.checkpoint.postgres import PostgresSaver
from langsmith import Client

from tragent import accounts, gateway, ibkr
from tragent.api import auth
from tragent.api.auth import CurrentUserDependency
from tragent.api.dependencies import DatabasePoolDependency, SettingsDependency
from tragent.config import Settings
from tragent.db import DatabasePool
from tragent.notices import Refused
from tragent.research.llm import build_llm
from tragent.research.semantic_store import build_embeddings
from tragent.trading import futu
from tragent.worker import celery_app

_LLM_PROBE_REPLY = "TRADING_DOCTOR_OK"
# IBKR's answers to a real-time quote of a user without a market-data subscription.
_NOT_SUBSCRIBED = frozenset({354, 10089, 10168})
# A Gateway cut off from IBKR can take minutes to notice, and answers nothing until then.
_CONTRACT_WAIT_SECONDS = 10
_QUOTE_WAIT_SECONDS = 3
_BARS_WAIT_SECONDS = 10
logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/api/doctor",
    tags=["doctor"],
    dependencies=[Depends(auth.get_current_user)],
)


class CheckFailure(Exception):
    """A failure whose message is safe and useful to show; other errors show their type only."""


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    ok: bool
    duration: float
    detail: str


def _check(name: str, operation: Callable[[], str]) -> CheckResult:
    started = perf_counter()
    ok = False
    try:
        detail = operation()
        ok = True
    except CheckFailure as failure:
        detail = str(failure)
    except Exception as error:
        # The message may carry an address or a credential, so the page gets the type and the
        # log the whole traceback.
        logger.exception("The %s check failed", name)
        detail = f"Check failed: {type(error).__name__}."
    return CheckResult(name=name, ok=ok, duration=perf_counter() - started, detail=detail)


def check_postgres(pool: DatabasePool) -> CheckResult:
    def operation() -> str:
        checkpointer = PostgresSaver(pool)
        next(checkpointer.list(None, limit=1), None)
        with pool.connection() as connection:
            vector = connection.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
        if vector is None:
            raise RuntimeError("pgvector extension is not installed")
        return f"Checkpoint tables and pgvector {vector['extversion']} are ready."

    return _check("PostgreSQL", operation)


def check_langsmith(settings: Settings) -> CheckResult:
    def operation() -> str:
        client = Client(api_key=settings.langsmith_api_key.get_secret_value())
        try:
            next(iter(client.list_projects(limit=1)), None)
        finally:
            client.close()
        return "Authentication succeeded."

    return _check("LangSmith", operation)


def check_llm(settings: Settings) -> CheckResult:
    def operation() -> str:
        response = build_llm(settings).invoke(
            f"Reply with exactly {_LLM_PROBE_REPLY} and nothing else."
        )
        response_text = response.text.strip()
        if not response_text:
            raise ValueError

        metadata = response.response_metadata
        api = "Responses API" if metadata.get("object") == "response" else "Chat Completions API"
        model = metadata.get("model_name") or metadata.get("model") or settings.llm_model

        usage = response.usage_metadata or {}
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
            raise ValueError

        reply_status = "matched" if response_text == _LLM_PROBE_REPLY else "changed"
        return (
            f"Model: {model}; API: {api}; tokens: {input_tokens} input / "
            f"{output_tokens} output; instructions field: "
            f"{_instruction_field_status(metadata)}; probe reply {reply_status}."
        )

    return _check("LLM", operation)


def _instruction_field_status(metadata: dict) -> str:
    if "instructions" in metadata:
        value = metadata["instructions"]
        return "empty" if not value else f"present (length {len(str(value))})"
    return "not exposed"


def check_embedding(settings: Settings) -> CheckResult:
    def operation() -> str:
        vector = build_embeddings(settings).embed_query("Embedding connectivity check.")
        if len(vector) != settings.embedding_dimensions:
            raise ValueError
        return f"Received a {len(vector)}-dimensional vector."

    return _check("Embedding", operation)


def check_workers() -> CheckResult:
    """Ping the Celery workers through the Redis broker and read the waiting runs."""

    def operation() -> str:
        replies = celery_app.control.ping()
        with celery_app.connection_for_read() as connection:
            waiting = connection.default_channel.queue_declare(
                queue=celery_app.conf.task_default_queue
            ).message_count
        if not replies:
            raise CheckFailure(
                f"No worker replied; {waiting} runs are waiting. "
                "Start one with: celery -A tragent.worker worker"
            )
        return f"{len(replies)} worker(s) online; {waiting} runs waiting."

    return _check("Workers", operation)


def check_market_data(user_id: int) -> CheckResult:
    """Ask the user's Gateway for a real-time SPY quote, read IBKR's answer, then ask for minute
    bars, which come from another IBKR data farm that a Gateway can lose alone."""

    async def quote() -> str:
        codes: set[int] = set()
        try:
            ib = await ibkr.connect(*gateway.gateway_address(user_id))
        except OSError:
            raise CheckFailure("The IB Gateway is not reachable; link an IBKR account.") from None
        with ib:
            try:
                async with asyncio.timeout(_CONTRACT_WAIT_SECONDS):
                    [spy] = await ib.qualifyContractsAsync(ibkr.stock("SPY"))
            except TimeoutError:
                raise CheckFailure("The IB Gateway is running, but IBKR does not answer.") from None
            if spy is None:
                raise CheckFailure("IBKR could not identify SPY.")
            ib.errorEvent += lambda _request, code, _message, _contract: codes.add(code)
            ib.reqMarketDataType(MarketDataType.LIVE)
            ticker = ib.reqMktData(spy)
            # A market data type callback may precede a subscription or session error.
            await asyncio.sleep(_QUOTE_WAIT_SECONDS)
            if codes & _NOT_SUBSCRIBED:
                raise CheckFailure(
                    "No real-time US stock data; minute deployments use another user's if one has "
                    "it."
                )
            if ticker.marketDataType is None:
                raise CheckFailure("No market data response from IBKR.")
            bars = await ib.reqHistoricalDataAsync(
                spy,
                endDateTime="",
                durationStr="1 D",
                barSizeSetting="1 min",
                whatToShow="TRADES",
                useRTH=True,
                timeout=_BARS_WAIT_SECONDS,
            )
        if not bars:
            raise CheckFailure(
                "Real-time quotes arrive, but IBKR sent no minute bars; minute deployments wait "
                "for them."
            )
        return "Real-time US stock quotes and minute bars."

    return _check("Market data", lambda: asyncio.run(quote()))


def check_futu(settings: Settings, account: accounts.Account) -> CheckResult:
    """List the user's US paper accounts, which needs their authorization to be in force."""

    def operation() -> str:
        try:
            found = futu.paper_accounts(settings, account.oauth_tokens)
        except Refused as refused:
            if refused.status_code == HTTPStatus.SERVICE_UNAVAILABLE:
                raise CheckFailure("Futu did not answer.") from None
            raise CheckFailure("Futu refused the authorization; authorize it again.") from None
        if not found:
            raise CheckFailure("Futu answers, but the user has no US paper account.")
        return f"Futu answers; {len(found)} US paper account(s)."

    return _check("Futu", operation)


def run_doctor(settings: Settings, pool: DatabasePool, user_id: int) -> tuple[CheckResult, ...]:
    checks = (
        check_postgres(pool),
        check_workers(),
        check_langsmith(settings),
        check_llm(settings),
        check_embedding(settings),
        check_market_data(user_id),
    )
    if account := accounts.linked_account(pool, user_id, "futu"):
        checks += (check_futu(settings, account),)
    return checks


@router.post("")
def doctor(
    settings: SettingsDependency,
    pool: DatabasePoolDependency,
    user_id: CurrentUserDependency,
) -> tuple[CheckResult, ...]:
    return run_doctor(settings, pool, user_id)
