"""Shared IB Gateway connections, stock symbols and execution requests."""

import random

from ib_async import IB, ExecutionFilter, Fill, StartupFetchNONE, Stock

# Asking for more than seven days, including today, can return no fills at all.
# Reconciliation could then mark a filled order as cancelled.
FILL_DAYS = 7
# IBKR takes about 15 seconds to gather them when first asked.
FILLS_TIMEOUT_SECONDS = 30


async def connect(host: str, port: int) -> IB:
    """A connection that fetches nothing by itself; leaving it as a context manager closes it."""

    return await IB().connectAsync(
        host,
        port,
        # The broker holds client 1 of the same Gateway, and other questions may be open.
        clientId=random.randrange(2, 2**31),
        timeout=10,
        readonly=True,
        fetchFields=StartupFetchNONE,
    )


def stock(symbol: str) -> Stock:
    """The US stock of a symbol. IBKR writes a share class after a space: BRK.B is its BRK B."""

    return Stock(symbol.replace(".", " "), "SMART", "USD")


def own_symbol(ibkr_symbol: str) -> str:
    """IBKR's symbol as Tragent writes it."""

    return ibkr_symbol.replace(" ", ".")


async def recent_fills(ib: IB) -> list[Fill]:
    """Fetch the executions used for order reconciliation and trade history."""
    return await ib.reqExecutionsAsync(ExecutionFilter(lastNDays=FILL_DAYS))
