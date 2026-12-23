"""A share class is written BRK.B in Tragent, BRK B at IBKR, and BRK-B at Yahoo."""

from uuid import uuid4

import pytest
from ib_async import Contract, PortfolioItem
from pydantic import ValidationError

from tragent import ibkr
from tragent.quant.market_data import yahoo_symbol
from tragent.research.agent.goal import _symbol
from tragent.trading import history, orders
from tragent.trading.broker import ibkr_account


def test_each_source_gets_a_share_class_as_it_writes_it() -> None:
    assert ibkr.stock("BRK.B").symbol == "BRK B"
    assert yahoo_symbol("BRK.B") == "BRK-B"
    assert (ibkr.stock("AAPL").symbol, yahoo_symbol("^VIX")) == ("AAPL", "^VIX")


def test_positions_and_statements_name_a_share_class_as_tragent_does() -> None:
    item = PortfolioItem(Contract(symbol="BRK B"), 2, 500.0, 1000.0, 480.0, 40.0, 0.0, "DU1")
    (trade,) = history.parse_trades(
        "Trades,Header,DataDiscriminator,Asset Category,Currency,Symbol,Date/Time,Quantity,"
        "T. Price,Comm/Fee\n"
        'Trades,Data,Order,Stocks,USD,BRK B,"2026-10-23, 11:00:03",2,480,-1\n'
    )

    assert ibkr_account._position(item, None).symbol == "BRK.B"
    assert trade.symbol == "BRK.B"


@pytest.mark.parametrize(
    ("asked", "symbol"),
    [("brk-b", "BRK.B"), ("BRK B", "BRK.B"), ("BRK.B", "BRK.B")]
    + [("aapl", "AAPL"), ("APPLE INC", None), ("BTC-USD", None)]
    + [("a" * 15 + "1", "A" * 15 + "1"), ("A" * 17, None)],
)
def test_goals_and_orders_accept_the_same_symbols(asked: str, symbol: str | None) -> None:
    assert _symbol(asked) == symbol
    fields = dict(
        client_order_id=uuid4(),
        broker_account_id=8,
        symbol=asked,
        side="buy",
        quantity=1,
        order_type="market",
    )
    if symbol is None:
        with pytest.raises(ValidationError):
            orders.OrderRequest(**fields)
    else:
        assert orders.OrderRequest(**fields).symbol == symbol
