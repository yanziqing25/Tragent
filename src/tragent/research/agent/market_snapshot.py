"""The immutable market-data snapshot saved once among each task's artifacts.

One parquet file holds the asset's bars and the benchmark's beside them; the rest of the study's
data rides in the frame's attrs.
"""

from __future__ import annotations

import io
from dataclasses import asdict

import pandas as pd

from tragent import storage
from tragent.quant.models import AlignedMarketData, DataWarning, MarketData

MARKET_DATA_FILENAME = "market_data.parquet"


def save_market_data(artifacts: str, data: AlignedMarketData) -> None:
    """Freeze the downloaded bars so every later Agent turn reads identical data."""

    markets = {"asset": data.asset}
    if data.benchmark is not None:
        markets["benchmark"] = data.benchmark
    frame = pd.concat({role: market.bars for role, market in markets.items()}, axis=1)
    frame.attrs = {
        "symbols": {role: market.symbol for role, market in markets.items()},
        "training_sessions": data.training_sessions,
        "warnings": [asdict(warning) for warning in data.warnings],
    }
    storage.put(f"{artifacts}/{MARKET_DATA_FILENAME}", frame.to_parquet())


def load_market_data(artifacts: str) -> AlignedMarketData:
    """Restore the frozen bars without another provider download."""

    frame = pd.read_parquet(io.BytesIO(storage.get(f"{artifacts}/{MARKET_DATA_FILENAME}")))
    study = frame.attrs
    return AlignedMarketData(
        **{role: MarketData(symbol, frame[role]) for role, symbol in study["symbols"].items()},
        training_sessions=study["training_sessions"],
        warnings=tuple(DataWarning(**warning) for warning in study["warnings"]),
    )
