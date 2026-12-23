"""Compact JSON-facing contracts for the Research and Critic Agents."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from tragent.quant.models import (
    BacktestCosts,
    BarInterval,
    BorrowFee,
    DataWarning,
    Direction,
    StrategyName,
    Symbol,
    TradingCost,
)

type RequestIssue = Literal[
    "ambiguous_fields",
    "unsupported_request",
    "unrelated_request",
]
type ObservationStatus = Literal["success", "rejected", "error"]
type ContextSourceType = Literal["official", "news", "community"]
ResearchStatus = Literal[
    "selected",
    "no_strategy",
    "critic_rejected",
    "failed",
    "budget_exhausted",
]
type ResearchOutcome = Literal["selected", "no_strategy"]
type CriticVerdict = Literal["accept", "revise", "reject"]
# Before the lock, the Critic locks the proposed candidate or asks for more research.
type LockVerdict = Literal["accept", "revise"]
type Fingerprint = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
type Metrics = dict[str, int | float | None]
# Prose a model or the user wrote.
type LongText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2_000)
]
# Half the 2,000-character request, so an answer always fits beside the original request.
type ClarificationAnswer = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1_000)
]

# About nine months of XNYS sessions.
MAX_MINUTE_SESSIONS = 180
# Each Critic review round's budget.
MAX_CRITIC_AGENT_STEPS = 10
MAX_CRITIC_TOOL_CALLS = 8
# Proposals the Critic reviews before each round's lock; the last one is locked.
MAX_LOCK_REVIEWS = 3
# Drafts the Critic reviews; the last one is accepted or rejected.
MAX_DRAFT_REVIEWS = 2


DrawdownLimit = Annotated[float, Field(ge=0, lt=1)]


class _FrozenContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# The Goal Parser's benchmark_symbol for a daily request that drops the benchmark.
NO_BENCHMARK = "NONE"


class GoalDraft(BaseModel):
    """What the user has stated of a goal so far."""

    model_config = ConfigDict(extra="forbid")

    symbol: str | None = Field(default=None, description="The ticker of the stock or ETF.")
    bar_interval: BarInterval | None = None
    direction: Direction | None = Field(
        default=None, description="The side to trade: long, short, or both."
    )
    start_date: date | None = Field(default=None, description="The first day of a daily study.")
    end_date: date | None = Field(
        default=None,
        description="The last day of a daily study, or the latest day a minute study may use.",
    )
    training_sessions: int | None = Field(
        default=None, ge=1, description="Sessions in a minute study's in-sample (training) segment."
    )
    test_sessions: int | None = Field(
        default=None, ge=1, description="Sessions in a minute study's out-of-sample (test) segment."
    )
    allowed_strategies: list[StrategyName] | None = Field(
        default=None,
        max_length=4,
        description="rule, the strategies the Research Agent writes on either bar interval, covers "
        "any indicator or trading idea that reads only the stock's own price and volume, the VIX, "
        "and the 10-year Treasury yield. The other three are ready-made for 1m bars, where a "
        "request may name them: intraday_rsi, the baseline, exits on RSI, rsi_vwap_exit at VWAP, "
        "and rsi_price_exit at either, by its entry price.",
    )
    max_drawdown_limit: DrawdownLimit | None = Field(
        default=None, description="The deepest fall allowed, as a fraction: 15% is 0.15."
    )
    transaction_cost_bps: TradingCost | None = Field(
        default=None, description="In basis points of the traded value: 1% is 100."
    )
    slippage_bps: TradingCost | None = Field(
        default=None, description="In basis points of the traded value."
    )
    borrow_bps: BorrowFee | None = Field(
        default=None, description="The yearly fee to borrow shares for a short, in basis points."
    )
    avoid_earnings: bool | None = Field(
        default=None, description="Hold no position over the company's earnings releases."
    )
    avoid_fed_decisions: bool | None = Field(
        default=None, description="Hold no position over the Federal Reserve's rate decisions."
    )
    benchmark_symbol: str | None = Field(
        default=None,
        description="The US stock or ETF a daily study compares its return with, which no strategy "
        f"reads, or {NO_BENCHMARK} when the user wants none.",
    )
    request_issue: RequestIssue | None = Field(
        default=None,
        description="What keeps the request from becoming a goal: ambiguous_fields, wording with "
        "more than one reading, such as a cost without its unit; unsupported_request, a finance "
        "goal other than such a study, or an idea on data no strategy reads; unrelated_request, "
        "text that is not equity research. A field the request leaves out is not an issue.",
    )
    # Shown to the user, so a mistaken issue is plain to see and a real one says what to change.
    request_issue_detail: str | None = Field(
        default=None,
        description="With a request_issue, one short English sentence naming the part at issue.",
    )

    @property
    def benchmark(self) -> str | None:
        """The benchmark symbol, or None when the request dropped it."""
        return None if self.benchmark_symbol == NO_BENCHMARK else self.benchmark_symbol


class ResearchGoal(_FrozenContract):
    """The research goal the user confirmed.

    A daily study covers ``start_date`` through ``end_date``; a minute study covers the last
    ``training_sessions`` + ``test_sessions`` sessions up to ``end_date``, without a benchmark.
    """

    objective: LongText
    symbol: Symbol
    bar_interval: BarInterval
    direction: Direction
    start_date: date | None = None
    end_date: date
    training_sessions: int | None = None
    test_sessions: int | None = None
    benchmark_symbol: Symbol | None = None
    allowed_strategies: tuple[StrategyName, ...]
    max_drawdown_limit: DrawdownLimit | None = None
    costs: BacktestCosts
    # Every backtest and the deployment hold nothing over these events (see quant.events).
    avoid_earnings: bool
    avoid_fed_decisions: bool


class AgentBudget(_FrozenContract):
    """The Research Agent's budgets for one task."""

    max_agent_steps: int = 90
    max_tool_calls: int = 75
    max_training_backtests: int = 24


class MarketContextEvidence(_FrozenContract):
    """One external source excerpt returned by the context Tool."""

    id: str
    source_type: ContextSourceType
    source: str
    title: str
    excerpt: str
    published_at: str
    # IBKR's news has no link.
    url: str | None


class ToolObservation(_FrozenContract):
    """A Tool result returned to the model."""

    status: ObservationStatus
    summary: str
    identifiers: dict[str, str] = {}
    metrics: Metrics = {}
    warnings: tuple[DataWarning, ...] = ()
    evidence: tuple[MarketContextEvidence, ...] = ()

    @classmethod
    def success(cls, summary: str, **fields: object) -> ToolObservation:
        return cls(status="success", summary=summary, **fields)

    @classmethod
    def rejected(cls, summary: str) -> ToolObservation:
        """A call the Tool refused, saying why, so the model can correct it."""

        return cls(status="rejected", summary=summary)

    @classmethod
    def error(cls, summary: str) -> ToolObservation:
        """A call that failed for a reason outside the model's arguments."""

        return cls(status="error", summary=summary)


class ResearchDraft(_FrozenContract):
    """A frozen Research submission awaiting independent Critic review."""

    outcome: ResearchOutcome
    selected_fingerprint: str
    conclusion: str
    limitations: tuple[str, ...]
    market_context_summary: LongText
    cited_evidence_ids: tuple[str, ...]


class CriticReview(_FrozenContract):
    """One evidence-grounded Critic verdict."""

    verdict: CriticVerdict
    summary: str
    issues: tuple[str, ...]
    required_revision: str | None


# Why a run ended without an accepted result; the Web app words each one.
type StopReason = Literal[
    "no_strategy",
    "critic_rejected",
    "market_data_download_failed",
    "market_data_invalid",
    "tool_budget_exhausted",
    "step_budget_exhausted",
    "critic_budget_exhausted",
]


class ResearchResult(_FrozenContract):
    """How a research run ended; the report holds its evidence."""

    status: ResearchStatus
    stop_reason: StopReason | None
