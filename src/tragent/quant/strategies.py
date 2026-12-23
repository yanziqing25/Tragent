"""Target weights from the Research Agent's rules and the fixed intraday RSI policies."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tragent.quant import rules
from tragent.quant.indicators import calculate_rsi, vwap
from tragent.quant.models import (
    EVENT_FLAT,
    Direction,
    IntradayRsiConfig,
    RuleConfig,
    StrategyConfig,
)
from tragent.quant.sessions import bar_sessions, is_minute

_INTRADAY_RSI_WINDOW = 14
_INTRADAY_OVERSOLD = 30
_INTRADAY_OVERBOUGHT = 70
_INTRADAY_FIRST_SIGNAL = 59
_INTRADAY_ENTRY_CUTOFF = 30
_INTRADAY_COOLDOWN = 5


def required_warmup_bars(config: RuleConfig) -> int:
    """The bars a rule's conditions read before their first value."""
    return max(rules.lookback(condition) for condition in config.conditions) + 1


def validate_training_length(config: RuleConfig, training_rows: int) -> None:
    """Require two evaluable bars after a rule's first valid signal."""
    minimum_rows = required_warmup_bars(config) + 2
    if training_rows < minimum_rows:
        raise ValueError(f"training_rows must be at least {minimum_rows}; got {training_rows}")


def rule_weights(bars: pd.DataFrame, config: RuleConfig) -> pd.Series:
    """Hold each side from its entry condition to its exit condition, an entry closing the other.

    An exit that reads the position's state is evaluated for each position from its entry. A bar
    that must be flat over an event ends a position as an exit does.
    """
    evaluator = rules.Evaluator(bars)
    sides = {
        side: (entry, exit)
        for side, entry, exit in (
            (1, config.long_entry, config.long_exit),
            (-1, config.short_entry, config.short_exit),
        )
        if entry is not None
    }
    entries = {side: evaluator.condition(entry) for side, (entry, _) in sides.items()}
    opens = bars["open"].to_numpy(dtype=float)
    close = bars["close"]
    bars_count = len(bars)
    minute = is_minute(bars)
    sessions = bar_sessions(bars)

    def exits(side: int, signal: int) -> np.ndarray:
        exit = sides[side][1]
        fill = signal + 1
        if fill >= bars_count:
            return np.zeros(bars_count, dtype=bool)
        if not rules.reads(exit, (*rules.POSITION_FIELDS, "at_entry")):
            hits = evaluator.condition(exit)
        else:
            # At a minute session boundary the ledger fills at the signal close.
            entry_price = opens[fill]
            if minute and sessions[signal] != sessions[fill]:
                entry_price = close.iloc[signal]
            held = pd.Series(np.nan, index=bars.index)
            held.iloc[fill:] = np.arange(1, bars_count - fill + 1)
            since = close.where(held.notna())
            position = rules.Position(
                signal=signal,
                fields={
                    "entry_price": held.where(held.isna(), entry_price),
                    "bars_held": held,
                    "high_since_entry": since.cummax(),
                    "low_since_entry": since.cummin(),
                },
            )
            hits = evaluator.condition(exit, position)
        hits[:fill] = False
        return hits

    flat = _event_flat(bars)
    targets = np.zeros(bars_count)
    side, exit_hits = 0, np.zeros(bars_count, dtype=bool)
    armed = dict.fromkeys(sides, True)
    for bar in range(bars_count):
        if flat[bar]:
            side, armed = 0, dict.fromkeys(sides, False)
            continue
        if side and exit_hits[bar]:
            armed[side], side = False, 0
        for each, entry in entries.items():
            armed[each] = armed[each] or not entry[bar]
        if side and entries[side][bar]:
            targets[bar] = side
            continue
        for each, entry in entries.items():
            if each != side and entry[bar] and armed[each]:
                side, exit_hits = each, exits(each, bar)
                break
        targets[bar] = side
    return pd.Series(targets, index=bars.index, name="target_weight")


def target_weights(bars: pd.DataFrame, config: StrategyConfig, direction: Direction) -> pd.Series:
    """Completed-bar target weights in [-1, 1] for backtests and deployments."""
    if isinstance(config, IntradayRsiConfig):
        return intraday_rsi_targets(bars, config, direction)
    validate_training_length(config, len(bars))
    allowed = {"long": {"long"}, "short": {"short"}, "both": {"long", "short"}}[direction]
    if not config.sides <= allowed:
        raise ValueError(f"a {direction} study trades only {' and '.join(sorted(allowed))}")
    return rule_weights(bars, config)


def _event_flat(bars: pd.DataFrame) -> np.ndarray:
    if EVENT_FLAT not in bars:
        return np.zeros(len(bars), dtype=bool)
    return bars[EVENT_FLAT].to_numpy(dtype=bool)


def intraday_rsi_targets(
    bars: pd.DataFrame, config: IntradayRsiConfig, direction: Direction
) -> pd.Series:
    """Reset indicators and trade state independently for each complete session."""
    result = pd.Series(0.0, index=bars.index, name="target_weight")
    for _, session in bars.groupby(bar_sessions(bars)):
        result.loc[session.index] = _intraday_rsi_session(session, config, direction)
    return result.where(~_event_flat(bars), 0.0)


def _intraday_rsi_session(
    bars: pd.DataFrame, config: IntradayRsiConfig, direction: Direction
) -> np.ndarray:
    """Hold the full position between an RSI entry and the exit rule locked at that entry.

    A short mirrors a long: it opens as RSI crosses above 70, above VWAP where a long needs to be
    below it, and covers as RSI crosses below 30 or at VWAP.
    """
    rsi = calculate_rsi(bars["close"], _INTRADAY_RSI_WINDOW)
    lower, upper = _INTRADAY_OVERSOLD, _INTRADAY_OVERBOUGHT
    crosses_down = ((rsi < lower) & (rsi.shift(1) >= lower)).to_numpy()
    crosses_up = ((rsi > upper) & (rsi.shift(1) <= upper)).to_numpy()
    session_vwap = vwap(bars)
    close = bars["close"]
    below, above = (close < session_vwap).to_numpy(), (close > session_vwap).to_numpy()
    at_or_above = (close >= session_vwap).to_numpy()
    at_or_below = (close <= session_vwap).to_numpy()
    long, short = direction != "short", direction != "long"
    vwap_entry = config.policy == "rsi_vwap_exit"
    last_entry_fill = len(bars) - _INTRADAY_ENTRY_CUTOFF
    targets = np.zeros(len(bars))
    side, vwap_exit, last_exit = 0, False, -_INTRADAY_COOLDOWN
    # The last two targets stay flat: the position closes at the session's final minute open and
    # the next session starts from cash.
    for signal in range(_INTRADAY_FIRST_SIGNAL, len(bars) - 2):
        fill = signal + 1
        if side == 1 and (at_or_above[signal] if vwap_exit else crosses_up[signal]):
            side, last_exit = 0, fill
        elif side == -1 and (at_or_below[signal] if vwap_exit else crosses_down[signal]):
            side, last_exit = 0, fill
        if side == 0 and fill < last_entry_fill and fill - last_exit >= _INTRADAY_COOLDOWN:
            if long and crosses_down[signal] and (not vwap_entry or below[signal]):
                side, vwap_exit = 1, config.policy != "intraday_rsi" and below[signal]
            elif short and crosses_up[signal] and (not vwap_entry or above[signal]):
                side, vwap_exit = -1, config.policy != "intraday_rsi" and above[signal]
        targets[signal] = side
    return targets
