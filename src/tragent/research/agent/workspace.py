"""The durable research workspace shared by the Research and Critic Agents."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, PrivateAttr

from tragent.quant.backtest import study_rounds
from tragent.quant.market_data import MarketDataProvider, MinuteBarsProvider
from tragent.quant.models import (
    AlignedMarketData,
    DrawdownAnalysis,
    PerformanceMetrics,
    SegmentBacktestResult,
    StrategyConfig,
    StrategyName,
    build_strategy_config,
)
from tragent.research.agent.market_snapshot import load_market_data, save_market_data
from tragent.research.agent.models import (
    MAX_CRITIC_AGENT_STEPS,
    MAX_CRITIC_TOOL_CALLS,
    AgentBudget,
    CriticReview,
    MarketContextEvidence,
    ResearchDraft,
    ResearchGoal,
    ResearchResult,
    ToolObservation,
)
from tragent.research.agent.retrieval import MarketContextRetriever

type WorkspacePhase = Literal["researching", "locked", "completed"]
type AgentName = Literal["research", "critic"]


@dataclass(frozen=True, slots=True)
class ResearchGraphContext:
    """Run-scoped integrations that must never enter checkpoint State."""

    # Market-data services used once; later turns read the frozen snapshot among the artifacts.
    provider: MarketDataProvider
    # None for a user without a source of them, whose minute study cannot be approved.
    minute_bars: MinuteBarsProvider | None
    # Object-store key prefix of the task's market-data snapshot and report.
    artifacts: str
    # PostgreSQL semantic context service; runtime-only like the market provider.
    retriever: MarketContextRetriever


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCallRecord(_Record):
    """One Tool call and its bounded Observation, in a Research or Critic journal."""

    at: datetime
    step: int
    tool_name: str
    arguments: dict[str, object]
    observation: ToolObservation


class AgentTurns(_Record):
    """The work an Agent has done against its budget."""

    agent_steps: int = 0
    tool_calls: int = 0
    journal: list[ToolCallRecord] = []


class SegmentRecord(_Record):
    """The deterministic evidence Agents may read about one evaluated segment."""

    metrics: PerformanceMetrics
    drawdown: DrawdownAnalysis
    mean_exposure: float

    @classmethod
    def from_result(cls, segment: SegmentBacktestResult) -> Self:
        return cls(
            metrics=segment.metrics,
            drawdown=segment.drawdown,
            mean_exposure=segment.mean_exposure,
        )


class CandidateRecord(_Record):
    """One trained strategy and its evidence on the current round's training bars."""

    fingerprint: str
    strategy_name: StrategyName
    parameters: dict[str, object]
    # The idea a rule tests, in the Research Agent's words; a fixed policy has none.
    hypothesis: str | None
    # The round whose training bars the strategy was designed on.
    round: int
    # Its evidence on the current round's training bars, retrained as each round opens.
    training: SegmentRecord
    # The strategy's and buy-and-hold's returns over each half of the training bars.
    training_halves: dict[str, float]

    @property
    def config(self) -> StrategyConfig:
        return build_strategy_config(self.strategy_name, self.parameters)


class ReviewRound(AgentTurns):
    """The Critic's work on one submission, and its verdict."""

    review: CriticReview | None = None


class LockRound(ReviewRound):
    """One candidate proposed for its round's test, reviewed on its training evidence."""

    round: int
    selected_fingerprint: str
    rationale: str


class TestWindow(_Record):
    """The first and last bar of one round's test window."""

    start: datetime
    end: datetime


class RoundLock(_Record):
    """The candidate a round locked, and its result on the round's test window."""

    round: int
    fingerprint: str
    test: SegmentRecord


class CriticRound(ReviewRound):
    """One frozen Research draft and the Critic work performed against it."""

    draft: ResearchDraft


class ResearchWorkspace(AgentTurns):
    """Everything a confirmed research run decides and observes, checkpointed after each action.

    The turns it counts itself are the Research Agent's; each review round counts the Critic's.
    Runtime services are bound privately for one Agent turn and never enter the checkpoint.
    The immutable market-data snapshot is stored once in the task directory.
    """

    goal: ResearchGoal
    budget: AgentBudget
    # Which ReAct Agent owns the next decision; None once the run has its result.
    active_agent: AgentName | None = "research"
    candidates: list[CandidateRecord] = []
    # Every round's window, known once the market data is loaded.
    test_windows: list[TestWindow] = []
    lock_rounds: list[LockRound] = []
    round_locks: list[RoundLock] = []
    # Each round's locked strategy trading its window, once the last round is locked.
    walk_forward: SegmentRecord | None = None
    critic_rounds: list[CriticRound] = []
    result: ResearchResult | None = None

    _context: ResearchGraphContext | None = PrivateAttr(default=None)
    _aligned_data: AlignedMarketData | None = PrivateAttr(default=None)

    def bind(self, context: ResearchGraphContext) -> Self:
        self._context = context
        return self

    @property
    def context(self) -> ResearchGraphContext:
        assert self._context is not None, "the workspace is not bound to a run context"
        return self._context

    @property
    def aligned_data(self) -> AlignedMarketData:
        if self._aligned_data is None:
            self._aligned_data = load_market_data(self.context.artifacts)
        return self._aligned_data

    def store_market_data(self, data: AlignedMarketData) -> None:
        save_market_data(self.context.artifacts, data)
        self._aligned_data = data

    def candidate(self, fingerprint: str | None) -> CandidateRecord | None:
        return next((item for item in self.candidates if item.fingerprint == fingerprint), None)

    @property
    def active_review(self) -> LockRound | CriticRound:
        """The Critic's round: a proposal before the lock, a draft after it."""
        return self.lock_rounds[-1] if self.phase == "researching" else self.critic_rounds[-1]

    @property
    def active_turns(self) -> AgentTurns:
        """What the active Agent's next step and Tool call count against."""
        return self if self.active_agent == "research" else self.active_review

    @property
    def phase(self) -> WorkspacePhase:
        if self.result is not None:
            return "completed"
        return "researching" if self.walk_forward is None else "locked"

    @property
    def rounds(self) -> int:
        return study_rounds(self.goal.bar_interval)

    @property
    def round(self) -> int:
        """The round whose training bars the study reads; each lock before the last opens the
        next."""
        return min(len(self.round_locks) + 1, self.rounds)

    @property
    def training_backtests_allowed(self) -> int:
        """The backtests the study may have run by the end of its current round: each round adds
        an equal share of the budget, and a share left unspent carries forward."""
        return self.budget.max_training_backtests * self.round // self.rounds

    @property
    def locked_fingerprint(self) -> str | None:
        """The last round's lock: the study's candidate, once every round is locked."""
        return self.round_locks[-1].fingerprint if self.walk_forward is not None else None

    @property
    def round_lock_reviews(self) -> int:
        """The proposals of the current round."""
        return sum(item.round == self.round for item in self.lock_rounds)

    def completed_calls(self, tool_name: str) -> list[ToolCallRecord]:
        """The Research Agent's calls of one Tool that succeeded."""
        return [
            record
            for record in self.journal
            if record.tool_name == tool_name and record.observation.status == "success"
        ]

    @property
    def context_searches(self) -> list[ToolCallRecord]:
        return self.completed_calls("search_market_context")

    @property
    def retrieved_evidence(self) -> dict[str, MarketContextEvidence]:
        return {
            evidence.id: evidence
            for search in self.context_searches
            for evidence in search.observation.evidence
        }


def research_budget(workspace: ResearchWorkspace) -> dict[str, dict[str, int]]:
    """Each Research Agent counter against its allowance, as its prompt shows them."""

    budget = workspace.budget
    return {
        "agent_steps": _allowance(workspace.agent_steps, budget.max_agent_steps),
        "tool_calls": _allowance(workspace.tool_calls, budget.max_tool_calls),
        "training_backtests": {
            **_allowance(len(workspace.candidates), workspace.training_backtests_allowed),
            "added_each_round": budget.max_training_backtests // workspace.rounds,
        },
    }


def critic_budget(review_round: ReviewRound) -> dict[str, dict[str, int]]:
    """The review round's counters against the Critic's allowance, as its prompt shows them."""

    return {
        "agent_steps": _allowance(review_round.agent_steps, MAX_CRITIC_AGENT_STEPS),
        "tool_calls": _allowance(review_round.tool_calls, MAX_CRITIC_TOOL_CALLS),
    }


def _allowance(used: int, limit: int) -> dict[str, int]:
    return {"used": used, "remaining": limit - used}


def canonical_json(payload: object) -> str:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
