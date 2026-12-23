"""Focused tests for the Web doctor checks."""

import asyncio
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from conftest import make_account, make_test_settings
from ib_async import IB, ContractDetails, MarketDataType, Stock

import tragent.api.doctor as doctor
from tragent import accounts, ibkr
from tragent.config import Settings
from tragent.notices import Refused, notice
from tragent.trading import futu


def settings() -> Settings:
    return make_test_settings()


def test_run_doctor_returns_the_service_checks(monkeypatch) -> None:
    monkeypatch.setattr(doctor, "check_postgres", lambda _settings: "postgres")
    monkeypatch.setattr(doctor, "check_workers", lambda: "workers")
    monkeypatch.setattr(doctor, "check_langsmith", lambda _settings: "langsmith")
    monkeypatch.setattr(doctor, "check_llm", lambda _settings: "llm")
    monkeypatch.setattr(doctor, "check_embedding", lambda _settings: "embedding")
    monkeypatch.setattr(doctor, "check_market_data", lambda user_id: f"market data of {user_id}")

    monkeypatch.setattr(doctor, "check_futu", lambda _settings, account: f"futu of {account.id}")
    linked = {4: [make_account(4), make_account(5, 4, broker="futu")]}
    monkeypatch.setattr(accounts, "linked_accounts", lambda _pool, user_id: linked.get(user_id, []))
    services = ("postgres", "workers", "langsmith", "llm", "embedding")

    assert doctor.run_doctor(settings(), object(), 3) == (*services, "market data of 3")
    # Only a user who linked Futu has it checked.
    assert doctor.run_doctor(settings(), object(), 4) == (
        *services,
        "market data of 4",
        "futu of 5",
    )


@pytest.mark.parametrize(
    ("answer", "ok", "says"),
    [
        (["1234"], True, "1 US paper account"),
        ([], False, "no US paper account"),
        (Refused(503, notice("futu_unavailable")), False, "did not answer"),
        (Refused(409, notice("futu_authorize")), False, "authorize it again"),
    ],
)
def test_the_futu_check_says_what_is_wrong(monkeypatch, answer, ok, says) -> None:
    monkeypatch.setattr(futu, "paper_accounts", Mock(side_effect=[answer]))

    result = doctor.check_futu(settings(), make_account(5, broker="futu"))

    assert result.ok is ok and says in result.detail


def test_postgres_check_requires_pgvector(monkeypatch) -> None:
    class FakeCheckpointer:
        def list(self, _config, *, limit: int):
            assert limit == 1
            return iter(())

    class FakeConnection:
        def execute(self, query: str):
            assert "pg_extension" in query
            return SimpleNamespace(fetchone=lambda: {"extversion": "0.8.6"})

    class FakePool:
        @contextmanager
        def connection(self):
            yield FakeConnection()

    monkeypatch.setattr(doctor, "PostgresSaver", lambda _pool: FakeCheckpointer())

    result = doctor.check_postgres(FakePool())

    assert result.ok
    assert result.detail == "Checkpoint tables and pgvector 0.8.6 are ready."


def _fake_celery(monkeypatch, replies: list[dict[str, object]], waiting: int) -> None:
    @contextmanager
    def connection_for_read():
        channel = SimpleNamespace(
            queue_declare=lambda queue: SimpleNamespace(queue=queue, message_count=waiting)
        )
        yield SimpleNamespace(default_channel=channel)

    monkeypatch.setattr(
        doctor,
        "celery_app",
        SimpleNamespace(
            control=SimpleNamespace(ping=lambda: replies),
            connection_for_read=connection_for_read,
            conf=SimpleNamespace(task_default_queue="celery"),
        ),
    )


def test_worker_check_counts_online_workers_and_waiting_runs(monkeypatch) -> None:
    _fake_celery(monkeypatch, [{"celery@a": {"ok": "pong"}}, {"celery@b": {"ok": "pong"}}], 3)

    result = doctor.check_workers()

    assert result.ok
    assert result.detail == "2 worker(s) online; 3 runs waiting."


def test_worker_check_explains_how_to_start_a_missing_worker(monkeypatch) -> None:
    _fake_celery(monkeypatch, [], 1)

    result = doctor.check_workers()

    assert not result.ok
    assert result.detail == (
        "No worker replied; 1 runs are waiting. Start one with: celery -A tragent.worker worker"
    )


def test_a_failed_check_names_its_error_type_but_not_its_message(monkeypatch) -> None:
    monkeypatch.setattr(
        doctor,
        "build_llm",
        lambda _settings: SimpleNamespace(
            invoke=lambda _prompt: (_ for _ in ()).throw(RuntimeError("secret detail"))
        ),
    )

    result = doctor.check_llm(settings())

    assert not result.ok
    assert result.detail == "Check failed: RuntimeError."


def test_llm_check_reports_success(monkeypatch) -> None:
    response = SimpleNamespace(
        text="TRADING_DOCTOR_OK",
        response_metadata={"object": "response", "model": "test-model"},
        usage_metadata={"input_tokens": 2, "output_tokens": 1},
    )
    monkeypatch.setattr(
        doctor,
        "build_llm",
        lambda _settings: SimpleNamespace(invoke=lambda _prompt: response),
    )

    result = doctor.check_llm(settings())

    assert result.ok
    assert "Responses API" in result.detail


def test_embedding_check_verifies_vector_dimensions(monkeypatch) -> None:
    monkeypatch.setattr(
        doctor,
        "build_embeddings",
        lambda _settings: SimpleNamespace(embed_query=lambda _text: [0.0] * 1536),
    )

    result = doctor.check_embedding(settings())

    assert result.ok
    assert result.detail == "Received a 1536-dimensional vector."


def test_market_data_requires_a_reachable_gateway(monkeypatch) -> None:
    monkeypatch.setattr(ibkr, "connect", AsyncMock(side_effect=ConnectionRefusedError))
    result = doctor.check_market_data(1)
    assert not result.ok and "not reachable" in result.detail


def test_market_data_does_not_wait_for_a_gateway_cut_off_from_ibkr(monkeypatch) -> None:
    ib = IB()
    ib.reqContractDetailsAsync = lambda _contract: asyncio.get_running_loop().create_future()
    monkeypatch.setattr(ibkr, "connect", AsyncMock(return_value=ib))
    monkeypatch.setattr(doctor, "_CONTRACT_WAIT_SECONDS", 0.01)

    result = doctor.check_market_data(1)

    assert not result.ok and "IBKR does not answer" in result.detail


def test_market_data_requires_a_qualified_contract(monkeypatch) -> None:
    ib = IB()
    ib.reqContractDetailsAsync = AsyncMock(return_value=[])
    monkeypatch.setattr(ibkr, "connect", AsyncMock(return_value=ib))

    result = doctor.check_market_data(1)

    assert not result.ok and "identify SPY" in result.detail


@pytest.mark.parametrize(
    ("data_type", "code", "bars", "ok", "says"),
    [
        (MarketDataType.LIVE, None, [object()], True, "Real-time US stock quotes and minute bars."),
        (None, None, [object()], False, "No market data response"),
        (MarketDataType.LIVE, 10089, [object()], False, "No real-time US stock data"),
        (MarketDataType.LIVE, 10168, [object()], False, "No real-time US stock data"),
        # The historical data farm lost while the quote farm still answers.
        (MarketDataType.LIVE, None, [], False, "IBKR sent no minute bars"),
    ],
)
def test_the_market_data_check_reads_ibkrs_answers_to_a_quote_and_minute_bars(
    monkeypatch, data_type, code, bars, ok, says
) -> None:
    ib = IB()
    spy = Stock("SPY", "SMART", "USD", conId=123)
    ib.reqContractDetailsAsync = AsyncMock(return_value=[ContractDetails(contract=spy)])

    def quote(req_id, *_args):
        ib.wrapper.marketDataType(req_id, data_type)
        if code:
            asyncio.get_running_loop().call_soon(ib.wrapper.error, req_id, code, "", "")

    # Exercise ib_async's streaming subscription, which requires a qualified contract.
    ib.client.getReqId = lambda: 1
    ib.client.reqMarketDataType = lambda _mode: None
    ib.client.reqMktData = quote
    ib.reqHistoricalDataAsync = AsyncMock(return_value=bars)
    monkeypatch.setattr(ibkr, "connect", AsyncMock(return_value=ib))
    monkeypatch.setattr(doctor, "_QUOTE_WAIT_SECONDS", 0)

    result = doctor.check_market_data(1)

    assert result.ok is ok and says in result.detail
