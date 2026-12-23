"""Statistics of an equity path and of an asset's closes: return, volatility, Sharpe ratio, and
drawdown."""

from __future__ import annotations

from math import sqrt

import numpy as np
import pandas as pd

from tragent.quant.models import Decline, DrawdownAnalysis, ReturnStatistics

TRADING_DAYS_PER_YEAR = 252


def drawdown(equity: pd.Series) -> pd.Series:
    """The fall from the running peak, against a starting high-water mark of 1.0."""
    return equity / equity.cummax().clip(lower=1.0) - 1.0


def return_statistics(equity: pd.Series, *, annualize: bool) -> ReturnStatistics:
    """Statistics of an equity path that holds 1.0 just before its first bar."""
    returns = equity.pct_change()
    returns.iloc[0] = equity.iloc[0] - 1.0
    total_return = float(equity.iloc[-1] - 1.0)
    max_drawdown = float(drawdown(equity).min())
    if not annualize:
        return ReturnStatistics(total_return, None, None, None, max_drawdown)
    # A single bar has no sample volatility.
    std = float(returns.std(ddof=1)) if len(returns) > 1 else None
    return ReturnStatistics(
        total_return=total_return,
        annualized_return=float(equity.iloc[-1] ** (TRADING_DAYS_PER_YEAR / len(equity)) - 1.0),
        annualized_volatility=None if std is None else std * sqrt(TRADING_DAYS_PER_YEAR),
        sharpe_ratio=float(returns.mean()) / std * sqrt(TRADING_DAYS_PER_YEAR) if std else None,
        max_drawdown=max_drawdown,
    )


def holding_statistics(close: pd.Series, *, annualize: bool) -> ReturnStatistics:
    """Close-to-close statistics of holding an asset from its first close."""
    return return_statistics((close / close.iloc[0]).iloc[1:], annualize=annualize)


def analyze_drawdown(equity: pd.Series) -> DrawdownAnalysis:
    """The deepest fall, from its last high to its trough, and when the high was regained."""
    fall = drawdown(equity).to_numpy()
    trough = int(fall.argmin())
    at_high = np.flatnonzero(fall == 0)
    # A path that starts below 1.0 fell from just before its first bar.
    peak = int(at_high[at_high <= trough].max(initial=0))
    regained = at_high[at_high >= trough]
    recovery = int(regained[0]) if len(regained) else None
    dates = equity.index
    return DrawdownAnalysis(
        max_drawdown=float(fall[trough]),
        peak_date=dates[peak],
        trough_date=dates[trough],
        recovery_date=None if recovery is None else dates[recovery],
        underwater_bars=(len(fall) - 1 if recovery is None else recovery) - peak,
    )


def largest_declines(close: pd.Series, count: int) -> tuple[Decline, ...]:
    """The deepest falls of the close from a high, deepest first."""

    underwater = close / close.cummax() - 1.0
    # Each close at a new high starts the next episode, and ends the one before.
    episodes = list(underwater.groupby((underwater == 0).cumsum()))
    declines = [
        Decline(
            depth=float(fall.min()),
            peak=fall.index[0],
            trough=fall.idxmin(),
            recovery=episodes[number + 1][1].index[0] if number + 1 < len(episodes) else None,
        )
        for number, (_, fall) in enumerate(episodes)
        if fall.min() < 0
    ]
    return tuple(sorted(declines, key=lambda decline: decline.depth)[:count])
