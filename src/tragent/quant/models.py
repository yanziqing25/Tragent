"""Small immutable data contracts shared by the quantitative modules."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Annotated, Literal, Self

from pandas import DataFrame, Series, Timestamp
from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic.dataclasses import dataclass as validated_dataclass

from tragent.quant import rules

STANDARD_COLUMNS = ("open", "high", "low", "close", "volume")
# The bars a strategy must hold nothing on, over an event the study avoids (see quant.events).
EVENT_FLAT = "event_flat"

# Both the order book and the bar cache store up to 16 characters. A share class
# written BRK-B at Yahoo or BRK B at IBKR is BRK.B throughout the application.
Symbol = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        to_upper=True,
        max_length=16,
        pattern=r"^[A-Za-z][A-Za-z0-9.]*([ -][A-Za-z])?$",
    ),
    AfterValidator(lambda symbol: symbol.replace("-", ".").replace(" ", ".")),
]

type BarInterval = Literal["1d", "1m"]
# Which sides a study trades: long buys and sells, short sells short and buys to cover, and both
# holds either side.
type Direction = Literal["long", "short", "both"]
# A cost of trading, in basis points of the traded value; the two together stay below all of it.
TradingCost = Annotated[float, Field(ge=0, lt=5_000)]
# The yearly fee to borrow shares for a short, in basis points of their value.
BorrowFee = Annotated[float, Field(ge=0)]

_Config = ConfigDict(extra="forbid")


type Condition = Annotated[
    dict[str, object],
    Field(description='A condition: {"op": ..., "args": [...], "window": n}.'),
]


@validated_dataclass(frozen=True, slots=True, config=_Config)
class RuleConfig:
    """A rule's name, and the entry and exit condition of each side it trades."""

    name: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=60),
        Field(description="A short plain-English title, such as 'New 50-day high, 3-ATR stop'."),
    ]
    long_entry: Condition | None = None
    long_exit: Condition | None = None
    short_entry: Condition | None = None
    short_exit: Condition | None = None

    @field_validator("long_entry", "long_exit", "short_entry", "short_exit", mode="before")
    @classmethod
    def numbers_are_floats(cls, condition: object) -> object:
        return rules.canonical(condition)  # type: ignore[arg-type]

    @model_validator(mode="after")
    def conditions_are_valid(self) -> Self:
        sides = [(self.long_entry, self.long_exit), (self.short_entry, self.short_exit)]
        if all(entry is None and exit is None for entry, exit in sides):
            raise ValueError("a rule trades at least one side")
        for side, (entry, exit) in zip(("long", "short"), sides, strict=True):
            if (entry is None) != (exit is None):
                raise ValueError(f"the {side} side needs both an entry and an exit condition")
            if entry is not None:
                rules.validate(entry, "condition")
                rules.validate(exit, "condition", exit=True)
        return self

    @property
    def conditions(self) -> tuple[dict[str, object], ...]:
        return tuple(
            condition
            for condition in (self.long_entry, self.long_exit, self.short_entry, self.short_exit)
            if condition is not None
        )

    @property
    def exits_read_the_position(self) -> bool:
        """Whether every exit can end a losing trade on the position alone, not only on a signal."""
        stops = (*rules.POSITION_FIELDS, "at_entry")
        return all(
            rules.reads(exit, stops)  # type: ignore[arg-type]
            for exit in (self.long_exit, self.short_exit)
            if exit is not None
        )

    @property
    def sides(self) -> frozenset[Literal["long", "short"]]:
        return frozenset(
            side
            for side, entry in (("long", self.long_entry), ("short", self.short_entry))
            if entry is not None
        )


type IntradayRsiName = Literal["intraday_rsi", "rsi_price_exit", "rsi_vwap_exit"]
INTRADAY_RSI_BASELINE = "intraday_rsi"
INTRADAY_RSI_VARIANTS = ("rsi_price_exit", "rsi_vwap_exit")
INTRADAY_RSI_STRATEGIES = (INTRADAY_RSI_BASELINE, *INTRADAY_RSI_VARIANTS)


@validated_dataclass(frozen=True, slots=True, config=_Config)
class IntradayRsiConfig:
    """Fixed RSI(14,30,70) daily-reset policies that hold the full position or nothing."""

    policy: IntradayRsiName


type StrategyConfig = RuleConfig | IntradayRsiConfig
type StrategyName = Literal["rule", "intraday_rsi", "rsi_price_exit", "rsi_vwap_exit"]


def strategy_name(config: StrategyConfig) -> StrategyName:
    """Return the stable external name for a supported strategy configuration."""

    return config.policy if isinstance(config, IntradayRsiConfig) else "rule"


def strategy_parameters(config: StrategyConfig) -> dict[str, object]:
    """Return the rule's JSON parameters for reports and Agent observations."""

    return {} if isinstance(config, IntradayRsiConfig) else asdict(config)


def build_strategy_config(
    requested_strategy: StrategyName,
    parameters: Mapping[str, object],
) -> StrategyConfig:
    """Construct one supported strategy config from its external name and parameters."""

    if requested_strategy == "rule":
        return RuleConfig(**parameters)  # type: ignore[arg-type]
    return IntradayRsiConfig(policy=requested_strategy)


@validated_dataclass(frozen=True, slots=True, config=_Config)
class BacktestCosts:
    """What a strategy pays to trade, and to hold a short."""

    transaction_cost_bps: TradingCost
    slippage_bps: TradingCost
    # Charged on the value of a short held past a session's close, one 252nd per session; about
    # what a broker charges for an easy-to-borrow large cap.
    borrow_bps: BorrowFee = 50.0

    @property
    def cost_rate(self) -> float:
        """Both costs of trading, as a fraction of the traded value."""
        return (self.transaction_cost_bps + self.slippage_bps) / 10_000


@dataclass(frozen=True, slots=True)
class DataWarning:
    """One caveat about a study's data, which the Web app words."""

    code: Literal["minute_bars_missing", "alignment_removed", "same_asset_and_benchmark"]
    symbol: str
    # The bars missing or removed.
    count: int | None = None


@dataclass(frozen=True, slots=True)
class MarketData:
    """One symbol's bars: daily ones indexed by session date, minute ones by UTC minute."""

    symbol: str
    bars: DataFrame


@dataclass(frozen=True, slots=True)
class AlignedMarketData:
    """A study's asset, and its benchmark over the same sessions if it has one."""

    asset: MarketData
    benchmark: MarketData | None = None
    # The first sessions of a minute study, which train it; the rest test it.
    training_sessions: int | None = None
    warnings: tuple[DataWarning, ...] = ()


@dataclass(frozen=True, slots=True)
class Decline:
    """One fall of the close from a high, until it closes at that high again."""

    depth: float
    peak: Timestamp
    trough: Timestamp
    recovery: Timestamp | None


@dataclass(frozen=True, slots=True)
class ReturnStatistics:
    """What an equity path returned, and at what risk."""

    total_return: float
    # None for minute bars, which are not annualized.
    annualized_return: float | None
    annualized_volatility: float | None
    # Also None when the bar returns never vary, or there is only one.
    sharpe_ratio: float | None
    max_drawdown: float


@dataclass(frozen=True, slots=True)
class PerformanceMetrics(ReturnStatistics):
    """Metrics for one independently funded backtest segment."""

    trade_count: int
    turnover: float
    asset_buy_and_hold_return: float
    benchmark_return: float | None


# The dates of a drawdown and a trade are pandas Timestamps, typed as the datetimes they are so
# that checkpoints and reports serialize them.
@dataclass(frozen=True, slots=True)
class DrawdownAnalysis:
    """Dates and duration of the maximum drawdown episode."""

    max_drawdown: float
    peak_date: datetime
    trough_date: datetime
    recovery_date: datetime | None
    underwater_bars: int


@dataclass(frozen=True, slots=True)
class TradeEvent:
    """One deterministic transaction and its post-trade balances; a short holds negative shares."""

    date: datetime
    symbol: str
    action: Literal["buy", "sell", "short", "cover"]
    price: float
    quantity: float
    trading_cost: float
    net_cash: float
    realized_profit: float | None
    average_cost_after: float | None
    position_quantity_after: float
    cash_balance_after: float


type SegmentName = Literal["training", "test", "walk_forward"]


@dataclass(frozen=True, slots=True)
class SegmentBacktestResult:
    """Series and metrics produced for one segment of the bars."""

    segment: SegmentName
    equity_curve: Series
    # The weight each bar filled at its open.
    positions: Series
    asset_buy_and_hold_equity_curve: Series
    benchmark_equity_curve: Series | None
    metrics: PerformanceMetrics
    drawdown: DrawdownAnalysis
    mean_exposure: float
    trades: tuple[TradeEvent, ...]
