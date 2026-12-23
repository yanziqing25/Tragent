"""The VIX and the 10-year Treasury yield beside a stock's bars, for rules that read them."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from tragent.quant.market_data import MarketDataProvider
from tragent.quant.rules import MARKET_FIELDS
from tragent.quant.sessions import bar_sessions, is_minute

_SYMBOLS = {"vix": "^VIX", "ten_year_yield": "^TNX"}


def market_closes(provider: MarketDataProvider, start: date, end: date) -> pd.DataFrame:
    """Daily closes of the VIX and the 10-year yield, from a week before ``start``."""
    first = start - timedelta(days=7)
    return pd.DataFrame(
        {
            name: provider.get_daily_bars(symbol, first, end)["close"]
            for name, symbol in _SYMBOLS.items()
        }
    )


def with_market_closes(bars: pd.DataFrame, closes: pd.DataFrame) -> pd.DataFrame:
    """The bars with the market closes beside them.

    A daily bar reads its own session's close, which is known at that close; a minute bar reads
    the session before, since the VIX and the yield close only after the stock market.
    """
    known = closes.shift(1) if is_minute(bars) else closes
    aligned = known.reindex(bar_sessions(bars), method="ffill")
    return bars.assign(**{name: aligned[name].to_numpy() for name in MARKET_FIELDS})
