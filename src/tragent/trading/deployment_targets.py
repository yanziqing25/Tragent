"""What a deployed strategy wants, and its backtest on the prices it read.

A daily deployment reads the latest completed daily bar each morning. A minute deployment reads
each completed minute bar of the session, with the rest of the session left empty: a fixed
intraday policy then sees the session length it was tested on, and since every strategy reads
only the bars up to each one, the weight on a completed bar is the one the backtest gives it. The
decision on a session's last bar trades after hours, which the backtest fills at that bar's close.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from math import ceil

import pandas as pd
from pydantic import BaseModel, ConfigDict

from tragent.quant.backtest import rebalance_targets, simulate
from tragent.quant.bar_cache import CachedMinuteBars
from tragent.quant.events import EventWindow, event_windows, with_events
from tragent.quant.macro import market_closes, with_market_closes
from tragent.quant.market_data import MarketDataProvider
from tragent.quant.models import (
    BacktestCosts,
    BarInterval,
    Direction,
    IntradayRsiConfig,
    RuleConfig,
    StrategyConfig,
)
from tragent.quant.rules import MARKET_FIELDS, reads
from tragent.quant.sessions import XNYS, bar_sessions, is_minute
from tragent.quant.strategies import required_warmup_bars, target_weights


class Policy(BaseModel):
    """The strategy a deployment froze from its research."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # The research costs, which sizing and the replay assume.
    costs: BacktestCosts
    symbol: str
    # The Research Agent's rule, or on minute bars one of the fixed intraday RSI policies.
    strategy: StrategyConfig
    direction: Direction
    bar_interval: BarInterval
    # The events the research held nothing over, which the deployment holds nothing over too.
    avoid_earnings: bool
    avoid_fed_decisions: bool


@dataclass(frozen=True, slots=True)
class Targets:
    """What the strategy wants this morning, with the bars it read."""

    weight: float
    bars: pd.DataFrame
    # The strategy's backtest equity at the latest close.
    replay_equity: float


@dataclass(frozen=True, slots=True)
class MinuteHistory:
    """What a minute strategy reads besides the session's own bars."""

    # The bars of the sessions before it that the strategy's windows reach back to, if any.
    warmup: pd.DataFrame | None
    # The VIX and 10-year yield closes, for a rule that reads them.
    closes: pd.DataFrame | None
    # The events some of these strategies hold nothing over.
    events: tuple[EventWindow, ...]


def strategy_targets(
    provider: MarketDataProvider,
    policy: Policy,
    latest: date,
    first: date,
    capital: float,
) -> Targets:
    rule = policy.strategy
    # Trading days of history: the rule's windows, three times over so that recursive averages
    # such as an EMA, RSI, or ATR settle to the values the backtest read; then calendar days.
    history = 3 * required_warmup_bars(rule) + 50
    start = min(first, latest) - timedelta(days=2 * history + 30)
    bars = provider.get_daily_bars(policy.symbol, start, latest)
    closes = market_closes(provider, start, latest) if _reads_market(rule) else None
    weights = _weights(policy, bars, closes, _windows([policy], start))
    # The weight decided at each close trades at the next open, once it changes.
    decided = weights.shift(1)[bars.index >= pd.Timestamp(first)]
    replay = rebalance_targets(decided)
    return Targets(float(weights.iloc[-1]), bars, _replay(bars, replay, policy, capital))


def minute_history(
    provider: MarketDataProvider,
    minute_bars: CachedMinuteBars,
    policies: list[Policy],
    symbol: str,
    session: date,
) -> MinuteHistory:
    """The earlier sessions, market closes and events these minute strategies read during
    ``session``."""

    strategies = [policy.strategy for policy in policies]
    sessions = max(map(_warmup_sessions, strategies))
    previous = XNYS.previous_session(session).date()
    warmup = minute_bars.get_minute_bars(symbol, previous, sessions) if sessions else None
    first = session if warmup is None else bar_sessions(warmup)[0].date()
    closes = (
        market_closes(provider, first, session) if any(map(_reads_market, strategies)) else None
    )
    return MinuteHistory(warmup, closes, _windows(policies, first))


def minute_weights(
    policy: Policy, history: MinuteHistory, today: pd.DataFrame, session: date
) -> tuple[float, float]:
    """The weights the strategy decided on the bar before the latest of ``today``'s completed
    minute bars and on the latest; a session without history before it starts flat."""

    bars = pd.concat([history.warmup, today.reindex(XNYS.session_minutes(session))])
    weights = _weights(policy, bars, history.closes, history.events)
    latest = weights.index.get_loc(today.index[-1])
    return float(weights.iloc[latest - 1]) if latest else 0.0, float(weights.iloc[latest])


def minute_replay(
    provider: MarketDataProvider,
    minute_bars: CachedMinuteBars,
    policy: Policy,
    first: date,
    latest: date,
    capital: float,
) -> tuple[float, float]:
    """The latest close, and the backtest equity at it of trading from ``first``'s open."""

    traded = len(XNYS.sessions_in_range(first, latest))
    bars = minute_bars.get_minute_bars(
        policy.symbol, latest, traded + _warmup_sessions(policy.strategy)
    )
    sessions = bar_sessions(bars)
    start = sessions[0].date()
    closes = market_closes(provider, start, latest) if _reads_market(policy.strategy) else None
    weights = _weights(policy, bars, closes, _windows([policy], start))
    # The weight decided at each bar's close trades at the next bar's open, once it changes. Live
    # opens a position only on the bar the strategy enters it, so the replay holds nothing while
    # the strategy keeps the position it started the first session with.
    decided = weights.shift(1, fill_value=0.0)[sessions >= pd.Timestamp(first)]
    decided[decided.eq(decided.iloc[0]).cummin()] = 0.0
    replay = rebalance_targets(decided)
    return float(bars["close"].iloc[-1]), _replay(bars, replay, policy, capital)


def _warmup_sessions(strategy: StrategyConfig) -> int:
    """The sessions before the current one that a minute strategy's windows read."""

    if isinstance(strategy, IntradayRsiConfig):
        return 0
    # The rule's windows three times over, as on daily bars, in sessions of 390 minutes.
    return ceil((3 * required_warmup_bars(strategy) + 50) / 390)


def _reads_market(strategy: StrategyConfig) -> bool:
    return isinstance(strategy, RuleConfig) and any(
        reads(condition, MARKET_FIELDS) for condition in strategy.conditions
    )


def _weights(
    policy: Policy,
    bars: pd.DataFrame,
    closes: pd.DataFrame | None,
    events: tuple[EventWindow, ...],
) -> pd.Series:
    """The strategy's target weights, holding nothing over the events this policy avoids."""

    if closes is not None:
        bars = with_market_closes(bars, closes)
    kinds = {"earnings": policy.avoid_earnings, "fed_decision": policy.avoid_fed_decisions}
    windows = tuple(window for window in events if kinds[window.kind])
    if windows:
        bars = with_events(bars, windows)
    return target_weights(bars, policy.strategy, policy.direction)


def _windows(policies: list[Policy], first: date) -> tuple[EventWindow, ...]:
    """The windows of the events any of these policies avoid, from ``first`` on."""

    earnings = any(policy.avoid_earnings for policy in policies)
    fed_decisions = any(policy.avoid_fed_decisions for policy in policies)
    if not earnings and not fed_decisions:
        return ()
    symbol = policies[0].symbol
    return event_windows(symbol, first, earnings=earnings, fed_decisions=fed_decisions)


def _replay(bars: pd.DataFrame, targets: pd.Series, policy: Policy, capital: float) -> float:
    """The backtest equity at the latest close of trading to these targets from their first row."""
    if targets.empty:
        return capital
    window = bars.loc[targets.index[0] :]
    ledger = simulate(
        window,
        targets.reindex(window.index),
        policy.symbol,
        costs=policy.costs,
        fills_at_close=is_minute(window),
    )
    return float(ledger.equity.iloc[-1]) * capital
