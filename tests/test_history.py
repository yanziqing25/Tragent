"""Syncing trades from IBKR, importing its statements, and exporting trade history."""

from contextlib import nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from conftest import make_account
from ib_async import (
    CommissionReport,
    Contract,
    Execution,
    ExecutionFilter,
    Fill,
    RequestError,
    Stock,
)

from tragent import accounts
from tragent.notices import Refused
from tragent.trading import history

STATEMENT = """\
Statement,Header,Field Name,Field Value
Statement,Data,BrokerName,Interactive Brokers LLC
Trades,Header,DataDiscriminator,Asset Category,Currency,Symbol,Date/Time,Quantity,T. Price,C. Price,Proceeds,Comm/Fee,Basis,Realized P/L,MTM P/L,Code
Trades,Data,Order,Stocks,USD,AAPL,"2026-10-23, 11:00:03",10,347.82,347.73,-3478.2,-1.00003,3479.20003,0,-0.9,O
Trades,Data,Order,Stocks,USD,AAPL,"2026-10-23, 12:48:16","-1,000",347.18,347.73,347180,-1.007155,-347.89,-0.71,-0.55,C
Trades,Data,Order,Stocks,HKD,700,"2026-10-23, 02:00:00",100,600,601,-60000,-20,60020,0,100,O
Trades,SubTotal,,Stocks,USD,AAPL,,9,,,-3131.02,-2.007185,,,,
Trades,Total,,Stocks,USD,,,,,,-3131.02,-2.007185,,,,
Trades,Header,DataDiscriminator,Asset Category,Currency,Symbol,Date/Time,Quantity,T. Price,Proceeds,Comm in USD,MTM in USD,Code
Trades,Data,Order,Forex,USD,EUR.USD,"2026-10-22, 10:00:00",1000,1.08,-1080,-2,0,
"""


def test_only_us_stock_executions_are_read_with_their_times_in_utc() -> None:
    bought, sold = history.parse_trades(STATEMENT)

    assert bought == history.StatementTrade(
        "AAPL", datetime(2026, 10, 23, 15, 0, 3, tzinfo=UTC), 10, 347.82, 1.00003
    )
    assert (sold.quantity, sold.commission) == (-1000, 1.007155)


# A statement downloaded from the Chinese Client Portal: its Trades header names the symbol and the
# trade code both "代码".
CHINESE_STATEMENT = """\
\ufeffStatement,Header,Field Name,Field Value
交易,Header,DataDiscriminator,资产分类,货币,代码,日期/时间,数量,交易价格,收盘价格,收益,佣金/税,基础,已实现的损益,按市值计算的损益,代码
交易,Data,Order,股票,USD,MSFT,"2026-05-06, 10:39:35",3,285.23,287.51,-855.69,-0.34696625,856.03696625,0,6.84,O
交易,Data,Order,股票和指数期权,USD,AAPL 260619C00300000,"2026-06-01, 10:00:00",1,2.5,2.4,-250,-0.7,250.7,0,-10,O
交易,SubTotal,,股票,USD,MSFT,,3,,,-855.69,-0.34696625,,0,6.84,
"""


def test_chinese_statements_read_the_first_column_of_a_repeated_name() -> None:
    (trade,) = history.parse_trades(CHINESE_STATEMENT.removeprefix("\ufeff"))

    assert trade == history.StatementTrade(
        "MSFT", datetime(2026, 5, 6, 14, 39, 35, tzinfo=UTC), 3, 285.23, 0.34696625
    )


@pytest.mark.parametrize(
    "data",
    [
        b"Statement,Header,Field Name,Field Value\n",
        b"Trades,Header,Symbol\nTrades,Data,AAPL\n",
        (STATEMENT.split("Trades,Data")[0] + "Trades,Data,Order,Stocks,USD,AAPL").encode(),
        b"\xff\xfe\x00",
    ],
)
def test_files_without_stock_trades_are_refused(data: bytes) -> None:
    with pytest.raises(Refused):
        history.import_statement(None, make_account(8, 5), "statement.csv", data)


@pytest.fixture
def linked(monkeypatch: pytest.MonkeyPatch) -> accounts.Account:
    account = make_account(8, 5)
    monkeypatch.setattr(accounts, "linked_accounts", lambda *_args: [account])
    return account


def test_uploads_are_size_limited_and_report_what_they_imported(
    monkeypatch: pytest.MonkeyPatch, api, linked
) -> None:
    imported: list[tuple] = []

    def import_statement(_pool, account, filename, data):
        imported.append((account, filename, data))
        return history.Statement(1, filename, 2, 0)

    monkeypatch.setattr(history, "import_statement", import_statement)
    monkeypatch.setattr(history, "MAX_STATEMENT_BYTES", 10)

    accepted = api.http.post("/api/trading/statements", files={"file": ("u.csv", b"0123456789")})
    too_large = api.http.post(
        "/api/trading/statements", files={"file": ("big.csv", b"01234567890")}
    )

    assert accepted.status_code == 201
    assert accepted.json()["imported"] == 2
    assert imported == [(linked, "u.csv", b"0123456789")]
    assert too_large.status_code == 413


def test_a_file_that_is_not_a_statement_is_unprocessable(api, linked) -> None:
    response = api.http.post(
        "/api/trading/statements", files={"file": ("notes.csv", b"a,b\n1,2\n")}
    )

    assert response.status_code == 422
    assert response.json()["detail"] == {"code": "statement_without_trades", "params": {}}


def test_the_history_downloads_as_a_csv(monkeypatch: pytest.MonkeyPatch, api, linked) -> None:
    monkeypatch.setattr(
        history,
        "trade_history",
        lambda _pool, _account_id: [
            history.HistoryTrade(
                datetime(2026, 10, 23, 15, tzinfo=UTC),
                "platform",
                "AAPL",
                "buy",
                1,
                347.5,
                None,
                None,
            )
        ],
    )

    response = api.http.get("/api/trading/history.csv", params={"broker": "ibkr"})

    assert response.headers["content-type"].startswith("text/csv")
    assert response.text.splitlines() == [
        "traded_at,source,symbol,side,quantity,price,commission,realized",
        "2026-10-23T15:00:00+00:00,platform,AAPL,buy,1,347.5,,",
    ]


def _realized(*trades: tuple, splits: list[dict] | None = None) -> list[float | None]:
    """What each trade realized, given its deployment, shares, price and commission, a day apart."""

    rows = [
        {
            "traded_at": datetime(2026, 12, day, 15, tzinfo=UTC),
            "source": "platform",
            "deployment_id": deployment_id,
            "symbol": "ANT",
            "side": "buy" if shares > 0 else "sell",
            "quantity": abs(shares),
            "price": price,
            "commission": commission,
        }
        for day, (deployment_id, shares, price, commission) in enumerate(trades, 1)
    ]
    return [trade.realized for trade in history._with_realized(rows, splits or [])]


def test_a_sale_realizes_its_profit_over_the_average_cost_after_both_commissions() -> None:
    assert _realized((5, 100, 10, 1), (5, 100, 12, 1), (5, -50, 13, 1), (5, -150, 10, None)) == [
        None,
        None,
        pytest.approx(50 * (13 - 11.01) - 1),
        pytest.approx(150 * (10 - 11.01)),
    ]


def test_a_short_realizes_its_profit_when_covered_and_a_reversal_only_on_what_it_closes() -> None:
    assert _realized((5, -100, 10, 1), (5, 150, 8, 3), (5, -50, 9, 1)) == [
        None,
        pytest.approx(100 * 2 - 1 - 2),
        pytest.approx(50 * 1 - 1 - 1),
    ]


def test_deployments_and_trades_by_hand_of_one_symbol_keep_their_own_costs() -> None:
    trades = (
        (5, 10, 10, 0),
        (None, 10, 20, 0),
        (6, 10, 30, 0),
        (None, -10, 25, 0),
        (5, -10, 25, 0),
    )

    assert _realized(*trades) == [None, None, None, 50, 150]


def test_a_sale_by_hand_of_shares_bought_before_the_history_has_no_known_profit() -> None:
    trades = ((None, 10, 10, 0), (None, -50, 12, 0), (None, 10, 10, 0), (None, -10, 12, 0))

    assert _realized(*trades) == [None, None, None, 20]


def test_a_split_spreads_the_cost_over_the_new_shares() -> None:
    split = {"deployment_id": 5, "shares": 90.0, "traded_at": datetime(2026, 12, 2, 5, tzinfo=UTC)}

    assert _realized((5, 10, 100, 0), (5, -100, 11, 0), splits=[split]) == [None, 100]


def _fill(exec_id: str, contract: Contract, commission: CommissionReport) -> Fill:
    time = datetime(2026, 12, 11, 15, tzinfo=UTC)
    execution = Execution(execId=exec_id, permId=9, side="SLD", shares=3, price=400.5, time=time)
    return Fill(contract, execution, commission, time)


def test_a_sync_keeps_only_stock_fills_and_preserves_pending_commissions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stock = Stock("MSFT", "SMART", "USD")
    ib = MagicMock()
    ib.reqExecutionsAsync = AsyncMock(
        return_value=[
            _fill("manual.01", stock, CommissionReport(execId="manual.01", commissionAndFees=1)),
            _fill("option.01", Contract(secType="OPT", symbol="MSFT"), CommissionReport()),
            _fill("uncharged.01", stock, CommissionReport()),
        ]
    )
    monkeypatch.setattr(history.ibkr, "connect", AsyncMock(return_value=nullcontext(ib)))
    monkeypatch.setattr(history, "_outside_trades", MagicMock(side_effect=[4, 5]))
    connection = MagicMock()
    pool = SimpleNamespace(connection=lambda: nullcontext(connection))

    synced = history.sync_fills(pool, make_account(8, 5))

    ib.reqExecutionsAsync.assert_awaited_once_with(ExecutionFilter(lastNDays=7))
    _, rows = connection.cursor().__enter__().executemany.call_args.args
    assert synced == history.Sync(1)
    assert [(row["exec_id"], row["side"], row["commission"]) for row in rows] == [
        ("manual.01", "sell", 1),
        ("uncharged.01", "sell", None),
    ]


def test_a_refused_sync_does_not_report_an_empty_history(monkeypatch) -> None:
    ib = MagicMock()
    ib.reqExecutionsAsync = AsyncMock(side_effect=RequestError(7, 321, "Refused"))
    monkeypatch.setattr(history.ibkr, "connect", AsyncMock(return_value=nullcontext(ib)))
    with pytest.raises(Refused) as failure:
        history.sync_fills(None, make_account(8, 5))
    assert ib.RaiseRequestErrors is True
    assert failure.value.detail["code"] == "account_sync_failed"


@pytest.mark.parametrize("connected", [True, False])
def test_only_a_connected_gateway_is_asked_for_trades(
    monkeypatch: pytest.MonkeyPatch, api, linked, connected: bool
) -> None:
    connection = accounts.Connection(connected=connected, error=None)
    monkeypatch.setattr(accounts, "connection_status", lambda *_args: connection)
    monkeypatch.setattr(history, "sync_fills", lambda *_args: history.Sync(2))

    response = api.http.post("/api/trading/history/sync")

    if connected:
        assert response.json() == {"added": 2}
    else:
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "gateway_not_connected"
