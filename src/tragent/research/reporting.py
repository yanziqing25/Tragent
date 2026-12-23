"""The report a finished study leaves among its artifacts.

The Web app draws it, and a deployment takes the selected strategy from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from pydantic import TypeAdapter

from tragent import storage
from tragent.quant.models import (
    BacktestCosts,
    BarInterval,
    DataWarning,
    Direction,
    PerformanceMetrics,
    RuleConfig,
    SegmentName,
    StrategyName,
    TradeEvent,
)
from tragent.research.agent.models import CriticReview, MarketContextEvidence


@dataclass(frozen=True, slots=True)
class ReportReferenceSegment:
    """Holding the asset, and its benchmark, over one segment."""

    segment: SegmentName
    timestamps: tuple[datetime, ...]
    asset_equity: tuple[float, ...]
    benchmark_equity: tuple[float, ...] | None


@dataclass(frozen=True, slots=True)
class ReportCandidateSegment:
    """One candidate's result on the training bars or the last round's test window."""

    segment: SegmentName
    equity: tuple[float, ...]
    metrics: PerformanceMetrics
    trades: tuple[TradeEvent, ...]
    mean_exposure: float


@dataclass(frozen=True, slots=True)
class ReportCandidate:
    """One Agent-tested strategy identified by its backtest fingerprint."""

    id: str
    strategy_name: StrategyName
    # The Research Agent's rule and the idea it tests; a fixed intraday policy has neither.
    rule: RuleConfig | None
    hypothesis: str | None
    segments: tuple[ReportCandidateSegment, ...]


@dataclass(frozen=True, slots=True)
class ReportRound:
    """One round's locked candidate and its result on the round's test window."""

    round: int
    candidate_id: str
    start: datetime
    end: datetime
    metrics: PerformanceMetrics


@dataclass(frozen=True, slots=True)
class ReportWalkForward:
    """Each round's locked candidate trading its window, in one account across them all."""

    rounds: tuple[ReportRound, ...]
    reference: ReportReferenceSegment
    equity: tuple[float, ...]
    metrics: PerformanceMetrics
    trades: tuple[TradeEvent, ...]
    mean_exposure: float


@dataclass(frozen=True, slots=True)
class ReportLockReview:
    """The Critic's verdict on a candidate proposed for its round's test."""

    round: int
    review: CriticReview


@dataclass(frozen=True, slots=True)
class ResearchReportView:
    """Semantic Agent report returned to the Vue application."""

    symbol: str
    benchmark_symbol: str | None
    bar_interval: BarInterval
    direction: Direction
    # The study's costs, which every candidate was backtested with.
    costs: BacktestCosts
    # The events every candidate held nothing over.
    avoid_earnings: bool
    avoid_fed_decisions: bool
    # The candidate the Critic accepted, which only a selected study has.
    selected_candidate_id: str | None
    # The candidate the last round locked, whether or not it was selected.
    locked_candidate_id: str | None
    # The study's out-of-sample result; a study stopped before its last lock has none.
    walk_forward: ReportWalkForward | None
    # Each candidate segment's buy-and-hold paths: the last round's training bars and window.
    references: tuple[ReportReferenceSegment, ...]
    candidates: tuple[ReportCandidate, ...]
    warnings: tuple[DataWarning, ...]
    limitations: tuple[str, ...]
    # The Critic's verdicts on each candidate proposed before a lock, then on each draft.
    lock_reviews: tuple[ReportLockReview, ...]
    critic_reviews: tuple[CriticReview, ...]
    market_context_summary: str | None
    market_context_sources: tuple[MarketContextEvidence, ...]


_FILENAME = "report.json"
_ADAPTER = TypeAdapter(ResearchReportView)


def save_report(artifacts: str, report: ResearchReportView) -> None:
    storage.put(f"{artifacts}/{_FILENAME}", _ADAPTER.dump_json(report), "application/json")


def load_report(artifacts: str) -> ResearchReportView:
    return _ADAPTER.validate_json(storage.get(f"{artifacts}/{_FILENAME}"))
