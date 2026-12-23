"""Trading rules the Research Agent writes as conditions over completed bars.

A rule has an entry and an exit condition for each side it trades. A condition is an expression:
a field, a number, or ``{"op": name, "args": [...], "window": n}``, over arithmetic, indicators,
comparisons, and logic, and, in an exit, the open position's state. Every operator looks only
backward, and nothing is evaluated as code.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from tragent.quant import indicators
from tragent.quant.sessions import is_minute

FIELDS = ("open", "high", "low", "close", "volume")
# The VIX and the 10-year Treasury yield, in percent, at their daily close: a daily bar reads its
# own session's close, and a minute bar the session before, since both close after the stocks.
MARKET_FIELDS = ("vix", "ten_year_yield")
# Only an exit reads them: the next open the entry filled at, the bars completed since the entry
# signal, and the highest and lowest close since the fill.
POSITION_FIELDS = ("entry_price", "bars_held", "high_since_entry", "low_since_entry")
MAX_DEPTH = 8
MAX_NODES = 80
MAX_WINDOW = 500

type Expression = str | float | int | dict
type Kind = Literal["number", "condition"]
type Value = pd.Series | float


class RuleError(ValueError):
    """A rule is malformed or outside the language's limits."""


def _rolling(name: str) -> Callable[[pd.Series, int], pd.Series]:
    return lambda x, w: getattr(x.rolling(w, min_periods=w), name)()


TIME_SERIES = {
    "ts_mean": _rolling("mean"),
    "ts_std": _rolling("std"),
    "ts_sum": _rolling("sum"),
    "ts_min": _rolling("min"),
    "ts_max": _rolling("max"),
    "delay": lambda x, w: x.shift(w),
    "delta": lambda x, w: x - x.shift(w),
    "ts_return": lambda x, w: x / x.shift(w) - 1,
}
UNARY = {
    "neg": lambda x: -x,
    "abs": lambda x: x.abs(),
    "sign": np.sign,
    "log": lambda x: np.log(x.where(x > 0)),
}
BINARY = {
    "add": lambda x, y: x + y,
    "sub": lambda x, y: x - y,
    "mul": lambda x, y: x * y,
    "div": lambda x, y: x / y,
}


@dataclass(frozen=True, slots=True)
class _Operator:
    # The kind of each argument; a variadic operator repeats its one kind two or more times.
    args: tuple[Kind, ...]
    result: Kind
    # The least window, or None for an operator that takes none.
    window: int | None = None
    variadic: bool = False
    # Bars before the window that the value also reads, such as the close before a true range.
    extra: int = 0


_NUMBER, _CONDITION = "number", "condition"
_OPERATORS: dict[str, _Operator] = {
    **{name: _Operator((_NUMBER,), _NUMBER, 1) for name in TIME_SERIES},
    "ts_std": _Operator((_NUMBER,), _NUMBER, 2),
    "ts_rank": _Operator((_NUMBER,), _NUMBER, 2),
    "ema": _Operator((_NUMBER,), _NUMBER, 2),
    "rsi": _Operator((_NUMBER,), _NUMBER, 2),
    "atr": _Operator((), _NUMBER, 1, extra=1),
    "vwap": _Operator((), _NUMBER),
    "stoch": _Operator((), _NUMBER, 2),
    **{name: _Operator((), _NUMBER, 2) for name in ("kdj_k", "kdj_d", "kdj_j", "cci", "mfi")},
    "plus_di": _Operator((), _NUMBER, 2, extra=1),
    "minus_di": _Operator((), _NUMBER, 2, extra=1),
    "adx": _Operator((), _NUMBER, 2, extra=1),
    "obv": _Operator((), _NUMBER, extra=1),
    "sar": _Operator((_NUMBER, _NUMBER), _NUMBER, extra=2),
    "supertrend": _Operator((_NUMBER,), _NUMBER, 1, extra=1),
    "td_buy_countdown": _Operator((), _NUMBER, extra=13),
    "td_sell_countdown": _Operator((), _NUMBER, extra=13),
    **{name: _Operator((_NUMBER,), _NUMBER) for name in UNARY},
    **{name: _Operator((_NUMBER, _NUMBER), _NUMBER) for name in BINARY},
    "max": _Operator((_NUMBER,), _NUMBER, variadic=True),
    "min": _Operator((_NUMBER,), _NUMBER, variadic=True),
    "where": _Operator((_CONDITION, _NUMBER, _NUMBER), _NUMBER),
    "cumsum": _Operator((_NUMBER,), _NUMBER),
    "count": _Operator((_CONDITION,), _NUMBER, variadic=True),
    "streak": _Operator((_CONDITION,), _NUMBER),
    "at_entry": _Operator((_NUMBER,), _NUMBER),
    "gt": _Operator((_NUMBER, _NUMBER), _CONDITION),
    "lt": _Operator((_NUMBER, _NUMBER), _CONDITION),
    "cross_above": _Operator((_NUMBER, _NUMBER), _CONDITION),
    "cross_below": _Operator((_NUMBER, _NUMBER), _CONDITION),
    "and": _Operator((_CONDITION,), _CONDITION, variadic=True),
    "or": _Operator((_CONDITION,), _CONDITION, variadic=True),
    "not": _Operator((_CONDITION,), _CONDITION),
    "ts_any": _Operator((_CONDITION,), _CONDITION, 1),
}
OPERATORS = tuple(_OPERATORS)


def operator_reference() -> str:
    """Group the operators by the argument and window types the validator accepts."""
    groups: dict[str, list[str]] = {}
    for name, spec in _OPERATORS.items():
        args = ", ".join(spec.args) if not spec.variadic else f"{spec.args[0]}, {spec.args[0]}, ..."
        window = f", window >= {spec.window}" if spec.window is not None else ""
        signature = f"{spec.result} from [{args}]{window}"
        groups.setdefault(signature, []).append(name)
    return "\n".join(f"{signature}: {', '.join(names)}" for signature, names in groups.items())


# Indicators computed from the bars themselves, by window and any numbers they take.
_FROM_BARS: dict[str, Callable[[pd.DataFrame, int | None, list[float]], pd.Series]] = {
    "atr": lambda bars, window, _: indicators.average_true_range(bars, window),
    "stoch": lambda bars, window, _: indicators.stochastic(bars, window),
    "kdj_k": lambda bars, window, _: indicators.kdj(bars, window, "k"),
    "kdj_d": lambda bars, window, _: indicators.kdj(bars, window, "d"),
    "kdj_j": lambda bars, window, _: indicators.kdj(bars, window, "j"),
    "cci": lambda bars, window, _: indicators.commodity_channel_index(bars, window),
    "mfi": lambda bars, window, _: indicators.money_flow_index(bars, window),
    "plus_di": lambda bars, window, _: indicators.directional_movement(bars, window, "plus"),
    "minus_di": lambda bars, window, _: indicators.directional_movement(bars, window, "minus"),
    "adx": lambda bars, window, _: indicators.directional_movement(bars, window, "adx"),
    "obv": lambda bars, _, __: indicators.on_balance_volume(bars),
    "sar": lambda bars, _, numbers: indicators.parabolic_sar(bars, *numbers),
    "supertrend": lambda bars, window, numbers: indicators.supertrend(bars, window, *numbers),
    "td_buy_countdown": lambda bars, _, __: indicators.td_countdown(bars, "buy"),
    "td_sell_countdown": lambda bars, _, __: indicators.td_countdown(bars, "sell"),
}
# The numbers an indicator takes as its arguments, each a literal within its range.
_SETTINGS: dict[str, tuple[tuple[str, float, float], ...]] = {
    "sar": (("step", 0.001, 0.5), ("maximum", 0.01, 1.0)),
    "supertrend": (("multiplier", 0.1, 20.0),),
}


def validate(expression: Expression, kind: Kind, *, exit: bool = False) -> None:
    """Raise RuleError unless the expression is a well-formed number or condition.

    Only an exit condition may read the position's state.
    """
    nodes = _check(expression, kind, depth=1, exit=exit)
    if nodes > MAX_NODES:
        raise RuleError(f"an expression has at most {MAX_NODES} nodes; this one has {nodes}")
    if not _reads_bars(expression):
        raise RuleError("an expression must depend on market data")


def kind(expression: Expression) -> Kind:
    """Whether an expression is a number or a condition, by its outermost operator."""
    if isinstance(expression, dict) and expression.get("op") in _OPERATORS:
        return _OPERATORS[expression["op"]].result
    return _NUMBER


def lookback(expression: Expression) -> int:
    """Bars of history before a bar that its value can depend on, beyond recursive smoothing."""
    if not isinstance(expression, dict):
        return 0
    operator = _OPERATORS[expression["op"]]
    own = (expression.get("window") or 0) + operator.extra
    return own + max((lookback(arg) for arg in expression["args"]), default=0)


def reads(expression: Expression, names: tuple[str, ...]) -> bool:
    """Whether the expression reads any of the named fields or operators."""
    if isinstance(expression, str):
        return expression in names
    if isinstance(expression, dict):
        return expression["op"] in names or any(reads(arg, names) for arg in expression["args"])
    return False


def canonical(expression: Expression) -> Expression:
    """The expression with every number as a float, so 30 and 30.0 are one rule."""
    if isinstance(expression, int | float) and not isinstance(expression, bool):
        return float(expression)
    if isinstance(expression, dict) and isinstance(expression.get("args"), list):
        return {**expression, "args": [canonical(arg) for arg in expression["args"]]}
    return expression


def fingerprint(expression: Expression) -> str:
    """A canonical text of the expression, for identities and cache keys."""
    return json.dumps(expression, sort_keys=True, separators=(",", ":"))


@dataclass(slots=True)
class Evaluator:
    """Evaluate expressions on one bar frame, keeping every value that no position reads."""

    bars: pd.DataFrame
    _cache: dict[str, Value] = field(default_factory=dict)

    def condition(self, expression: Expression, position: Position | None = None) -> np.ndarray:
        """Bars where a condition holds; a bar whose inputs are unknown does not hold."""
        return (_series(self.value(expression, position), self.bars.index) == 1.0).to_numpy(
            copy=True
        )

    def value(self, expression: Expression, position: Position | None = None) -> Value:
        """A number per bar, or for a condition 1.0, 0.0, or NaN while its inputs are unknown."""
        stateful = reads(expression, (*POSITION_FIELDS, "at_entry"))
        key = fingerprint(expression)
        if not stateful and key in self._cache:
            return self._cache[key]
        result = self._compute(expression, position)
        if not stateful:
            self._cache[key] = result
        return result

    def _compute(self, expression: Expression, position: Position | None) -> Value:
        if isinstance(expression, int | float):
            return float(expression)
        if isinstance(expression, str):
            if expression in POSITION_FIELDS:
                assert position is not None
                return position.fields[expression]
            if expression in MARKET_FIELDS and expression not in self.bars:
                raise RuleError(f"{expression} needs the market context loaded beside the bars")
            return self.bars[expression].astype(float)
        op, window = expression["op"], expression.get("window")
        if op == "at_entry":
            assert position is not None
            return position.at_entry(self.value(expression["args"][0]))
        args = [self.value(arg, position) for arg in expression["args"]]
        close = self.bars["close"]
        if op in _FROM_BARS:
            return _FROM_BARS[op](self.bars, window, [float(arg) for arg in args])
        if op == "vwap":
            if not is_minute(self.bars):
                raise RuleError("vwap needs minute bars")
            return indicators.vwap(self.bars)
        series = [_series(arg, close.index) for arg in args]
        if op in TIME_SERIES:
            return TIME_SERIES[op](series[0], window)
        if op in UNARY:
            return UNARY[op](series[0])
        if op in BINARY:
            return BINARY[op](*series).replace([np.inf, -np.inf], np.nan)
        return _COMPUTED[op](series, window)


@dataclass(frozen=True, slots=True)
class Position:
    """An open position's state, known from the bar its entry filled."""

    # The bar whose close signalled the entry; it filled at the next open.
    signal: int
    fields: Mapping[str, pd.Series]

    def at_entry(self, value: Value) -> Value:
        """A value as it stood at the entry signal, from the fill on."""
        if not isinstance(value, pd.Series):
            return value
        held = self.fields["bars_held"].notna()
        return value.where(~held, value.iloc[self.signal]).where(held)


def _series(value: Value, index: pd.Index) -> pd.Series:
    if isinstance(value, pd.Series):
        return value
    return pd.Series(value, index=index)


def _known(*values: pd.Series) -> pd.Series:
    return pd.concat(values, axis=1).notna().all(axis=1)


def _truth(holds: pd.Series, known: pd.Series) -> pd.Series:
    return holds.astype(float).where(known)


def _cross(above: bool) -> Callable[[list[pd.Series], int | None], pd.Series]:
    def cross(args: list[pd.Series], _: int | None) -> pd.Series:
        x, y = args
        before_x, before_y = x.shift(1), y.shift(1)
        holds = (x > y) & (before_x <= before_y) if above else (x < y) & (before_x >= before_y)
        return _truth(holds, _known(x, y, before_x, before_y))

    return cross


def _streak(args: list[pd.Series], _: int | None) -> pd.Series:
    holds = args[0].eq(1.0)
    run = holds.groupby((~holds).cumsum()).cumsum().astype(float)
    return run.where(args[0].notna())


_COMPUTED: dict[str, Callable[[list[pd.Series], int | None], pd.Series]] = {
    "ts_rank": lambda a, w: a[0].rolling(w, min_periods=w).rank(pct=True),
    "ema": lambda a, w: a[0].ewm(span=w, adjust=False, min_periods=w).mean(),
    "rsi": lambda a, w: _rsi(a[0], w),
    "count": lambda a, _: pd.concat(a, axis=1).sum(axis=1, skipna=False),
    "max": lambda a, _: pd.concat(a, axis=1).max(axis=1, skipna=False),
    "min": lambda a, _: pd.concat(a, axis=1).min(axis=1, skipna=False),
    "where": lambda a, _: a[1].where(a[0].eq(1.0), a[2]).where(a[0].notna()),
    "cumsum": lambda a, _: a[0].cumsum(),
    "streak": _streak,
    "gt": lambda a, _: _truth(a[0] > a[1], _known(*a)),
    "lt": lambda a, _: _truth(a[0] < a[1], _known(*a)),
    "cross_above": _cross(True),
    "cross_below": _cross(False),
    "and": lambda a, _: pd.concat(a, axis=1).min(axis=1, skipna=False),
    "or": lambda a, _: pd.concat(a, axis=1).max(axis=1, skipna=False),
    "not": lambda a, _: 1.0 - a[0],
    "ts_any": lambda a, w: a[0].rolling(w, min_periods=w).max(),
}


def _rsi(values: pd.Series, window: int) -> pd.Series:
    """Wilder RSI from the first known value, so an RSI of a derived series starts after it."""
    known = values.dropna()
    if len(known) <= window:
        return pd.Series(np.nan, index=values.index)
    return indicators.calculate_rsi(known, window).reindex(values.index)


def _check(expression: Expression, kind: Kind, *, depth: int, exit: bool) -> int:
    """The node count of a well-formed expression of the given kind."""
    if depth > MAX_DEPTH:
        raise RuleError(f"an expression nests at most {MAX_DEPTH} levels")
    if isinstance(expression, bool):
        raise RuleError("booleans are not values; compare numbers with gt or lt")
    if isinstance(expression, str | int | float):
        if kind == _CONDITION:
            raise RuleError(f"{expression!r} is a number where a condition is needed")
        if isinstance(expression, str):
            _check_field(expression, exit=exit)
        elif not np.isfinite(expression):
            raise RuleError("numbers must be finite")
        return 1
    if not isinstance(expression, dict) or set(expression) - {"op", "args", "window"}:
        raise RuleError('an operation is {"op": ..., "args": [...], "window": ...}')
    op, args, window = expression.get("op"), expression.get("args"), expression.get("window")
    operator = _OPERATORS.get(op) if isinstance(op, str) else None
    if operator is None:
        raise RuleError(f"unknown operator {op!r}; use one of {', '.join(OPERATORS)}")
    if operator.result != kind:
        raise RuleError(f"{op} gives a {operator.result} where a {kind} is needed")
    if op == "at_entry" and not exit:
        raise RuleError("at_entry is only for exit conditions")
    if not isinstance(args, list):
        raise RuleError(f'{op} takes its arguments as a list, "args": [] for none')
    if operator.variadic:
        if len(args) < 2:
            raise RuleError(f"{op} takes two or more arguments")
        kinds = operator.args * len(args)
    else:
        if len(args) != len(operator.args):
            raise RuleError(f"{op} takes {len(operator.args)} argument(s)")
        kinds = operator.args
    if operator.window is None:
        if window is not None:
            raise RuleError(f"{op} takes no window")
    elif (
        isinstance(window, bool)
        or not isinstance(window, int)
        or not operator.window <= window <= MAX_WINDOW
    ):
        raise RuleError(f"{op} needs an integer window from {operator.window} to {MAX_WINDOW}")
    for arg, (name, low, high) in zip(args, _SETTINGS.get(op, ()), strict=False):
        if isinstance(arg, bool) or not isinstance(arg, int | float) or not low <= arg <= high:
            raise RuleError(f"{op} takes its {name} as a number from {low:g} to {high:g}")
    if op == "sar" and args[0] > args[1]:
        raise RuleError("sar's step cannot exceed its maximum")
    if op == "at_entry" and reads(args[0], (*POSITION_FIELDS, "at_entry")):
        raise RuleError("at_entry reads a value at the entry, not the position's state")
    return 1 + sum(
        _check(arg, arg_kind, depth=depth + 1, exit=exit)
        for arg, arg_kind in zip(args, kinds, strict=True)
    )


def _check_field(name: str, *, exit: bool) -> None:
    if name in FIELDS or name in MARKET_FIELDS:
        return
    if name in POSITION_FIELDS:
        if not exit:
            raise RuleError(f"{name} is only for exit conditions")
        return
    names = ", ".join((*FIELDS, *MARKET_FIELDS, *POSITION_FIELDS))
    raise RuleError(f"unknown field {name!r}; use one of {names}")


def _reads_bars(expression: Expression) -> bool:
    if isinstance(expression, str):
        return True
    if isinstance(expression, dict):
        return expression["op"] in (*_FROM_BARS, "vwap") or any(
            _reads_bars(arg) for arg in expression["args"]
        )
    return False
