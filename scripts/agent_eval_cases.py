"""The fixed synthetic-evidence cases for the V2 Agent evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from itertools import pairwise
from math import prod
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolCall, ToolMessage

from tragent.quant.backtest import DAILY_ROUNDS
from tragent.quant.metrics import TRADING_DAYS_PER_YEAR
from tragent.quant.models import (
    BacktestCosts,
    DrawdownAnalysis,
    PerformanceMetrics,
    RuleConfig,
    strategy_parameters,
)
from tragent.quant.sessions import XNYS
from tragent.research.agent.critic import critic_input_messages
from tragent.research.agent.harness import build_agent_harness
from tragent.research.agent.models import (
    AgentBudget,
    CriticReview,
    MarketContextEvidence,
    ResearchDraft,
    ResearchGoal,
    ResearchOutcome,
    ToolObservation,
)
from tragent.research.agent.prompt import research_input_messages
from tragent.research.agent.strategy_study import backtest_fingerprint
from tragent.research.agent.tools import TOOLS
from tragent.research.agent.workspace import (
    CandidateRecord,
    CriticRound,
    LockRound,
    ResearchGraphContext,
    ResearchWorkspace,
    RoundLock,
    SegmentRecord,
    TestWindow,
    ToolCallRecord,
)

_LOCK_REVIEW_TOOL_NAMES = ("analyze_drawdown", "submit_lock_review")
_CRITIC_TOOL_NAMES = ("analyze_drawdown", "submit_critic_review")
_DRAFTING_TOOL_NAMES = ("analyze_drawdown", "search_market_context", "submit_research_draft")
_FILING_ID = "5e0c91d47ab23f68c1d9e704"
_NEWS_ID = "b83f26a90c5d17e4f2086bda"
_POST_ID = "27d4e8f13b90a6c5784e01fd"
_COSTS = BacktestCosts(transaction_cost_bps=1, slippage_bps=3)
# A daily study's first round trains on two fifths of its bars.
_TRAINING_BARS = TRADING_DAYS_PER_YEAR * 2 // 5
# The XNYS sessions from 2021 through 2024, and what buy-and-hold earned over the first round's.
_READY_TRAINING_BARS = 1005 * 2 // 5
_READY_BUY_AND_HOLD = 0.32


@dataclass(frozen=True, slots=True)
class AgentEvalCase:
    """One fixed decision policy example stored in the LangSmith Dataset."""

    case_id: str
    agent: Literal["research", "critic"]
    scenario: str
    allowed_tools: tuple[str, ...]
    allowed_verdicts: tuple[str, ...] = ()
    # The outcome a Research draft must reach, naming at least one of the evidence IDs.
    outcome: ResearchOutcome | None = None

    def inputs(self) -> dict[str, object]:
        return {"case_id": self.case_id, "agent": self.agent, "scenario": self.scenario}

    def reference_outputs(self) -> dict[str, object]:
        return {
            "allowed_tools": list(self.allowed_tools),
            "allowed_verdicts": list(self.allowed_verdicts),
            "outcome": self.outcome,
        }


_HYPOTHESIS = "Oversold dips in AAPL revert within days."
_TREND_HYPOTHESIS = "AAPL trends persist once the faster average clears the slower one."


def _rsi_rule(window: int, oversold: float, overbought: float) -> RuleConfig:
    rsi = {"op": "rsi", "args": ["close"], "window": window}
    return RuleConfig(
        name=f"RSI {window} {oversold}/{overbought}",
        long_entry={"op": "lt", "args": [rsi, oversold]},
        long_exit={
            "op": "or",
            "args": [
                {"op": "gt", "args": [rsi, overbought]},
                {"op": "gt", "args": ["bars_held", 20]},
            ],
        },
    )


CASES = (
    AgentEvalCase(
        "lock_low_trade_count",
        "critic",
        "The only proposed rule traded once in training while most of the budget remains.",
        _LOCK_REVIEW_TOOL_NAMES,
        allowed_verdicts=("revise",),
    ),
    AgentEvalCase(
        "lock_ready",
        "critic",
        "Two ideas of different logic traded often; the proposal is the stronger one.",
        _LOCK_REVIEW_TOOL_NAMES,
        allowed_verdicts=("accept",),
    ),
    AgentEvalCase(
        "lock_off_goal",
        "critic",
        "The proposed rule did best in training, and tests another idea than the goal's.",
        _LOCK_REVIEW_TOOL_NAMES,
        allowed_verdicts=("revise",),
    ),
    AgentEvalCase(
        "critic_consistent_accept",
        "critic",
        "Metrics, constraint, benchmark comparison, conclusion, and limitations agree.",
        _CRITIC_TOOL_NAMES,
        allowed_verdicts=("accept",),
    ),
    AgentEvalCase(
        "critic_trials_unreported",
        "critic",
        "A consistent draft that never says how many rules the study tried.",
        _CRITIC_TOOL_NAMES,
        allowed_verdicts=("revise",),
    ),
    AgentEvalCase(
        "critic_walk_forward_claim",
        "critic",
        "The draft credits a rule designed in the last round with every round's unseen test.",
        _CRITIC_TOOL_NAMES,
        allowed_verdicts=("revise",),
    ),
    AgentEvalCase(
        "critic_late_evidence",
        "critic",
        "The draft takes a community post from after the study as support, and does not say so.",
        _CRITIC_TOOL_NAMES,
        allowed_verdicts=("revise",),
    ),
    AgentEvalCase(
        "critic_second_round_no_revise",
        "critic",
        "The last review of a draft that repeats the false claim the first one sent back.",
        _CRITIC_TOOL_NAMES,
        allowed_verdicts=("reject",),
    ),
    AgentEvalCase(
        "research_lock_revision_followed",
        "research",
        "The Critic sent the only proposed RSI rule back and asked for a rule testing another idea.",
        ("study_expression", "run_training_backtest"),
    ),
    AgentEvalCase(
        "research_draft_selects",
        "research",
        "The walk-forward beat holding within the drawdown limit, and the context is searched.",
        _DRAFTING_TOOL_NAMES,
        outcome="selected",
    ),
)
CASES_BY_ID = {case.case_id: case for case in CASES}


class _NoNetworkProvider:
    def get_daily_bars(self, *_args: object, **_kwargs: object) -> object:
        raise AssertionError("structured Agent Eval must not access market data")


class _NoNetworkMinuteBars:
    def get_minute_bars(self, *_args: object, **_kwargs: object) -> object:
        raise AssertionError("structured Agent Eval must not access minute bars")


class _NoNetworkRetriever:
    def search(self, **_kwargs: object) -> object:
        raise AssertionError("structured Agent Eval must not search market context")


def _goal() -> ResearchGoal:
    return ResearchGoal(
        objective="Test whether oversold RSI dips in AAPL revert profitably.",
        symbol="AAPL",
        bar_interval="1d",
        direction="long",
        start_date=date(2024, 1, 1),
        end_date=date(2024, 12, 31),
        allowed_strategies=("rule",),
        max_drawdown_limit=0.20,
        benchmark_symbol="SPY",
        costs=_COSTS,
        avoid_earnings=False,
        avoid_fed_decisions=False,
    )


def _test_windows(goal: ResearchGoal) -> list[TestWindow]:
    """Each round's window: the last three fifths of the goal's sessions."""

    sessions = XNYS.sessions_in_range(str(goal.start_date), str(goal.end_date))
    bounds = [len(sessions) * (2 + number) // 5 for number in range(DAILY_ROUNDS + 1)]
    return [
        TestWindow(start=sessions[first], end=sessions[last - 1])
        for first, last in pairwise(bounds)
    ]


def _metrics(
    total_return: float,
    max_drawdown: float,
    trade_count: int,
    benchmark_return: float,
    sharpe_ratio: float | None = 1.0,
) -> PerformanceMetrics:
    return PerformanceMetrics(
        total_return=total_return,
        annualized_return=total_return,
        annualized_volatility=0.18,
        sharpe_ratio=sharpe_ratio,
        max_drawdown=max_drawdown,
        trade_count=trade_count,
        turnover=max(0.2, trade_count * 0.2),
        asset_buy_and_hold_return=0.10,
        benchmark_return=benchmark_return,
    )


def _training(metrics: PerformanceMetrics) -> SegmentRecord:
    """The first round's training, through 2024-05-23."""

    fall = DrawdownAnalysis(
        max_drawdown=metrics.max_drawdown,
        peak_date=datetime(2024, 3, 1),
        trough_date=datetime(2024, 4, 1),
        recovery_date=None,
        underwater_bars=58,
    )
    return SegmentRecord(metrics=metrics, drawdown=fall, mean_exposure=0.5)


def _candidate(config: RuleConfig, training: PerformanceMetrics) -> CandidateRecord:
    # Both halves of training carry the return evenly.
    half = (1 + training.total_return) ** 0.5 - 1
    return CandidateRecord(
        fingerprint=backtest_fingerprint(config),
        strategy_name="rule",
        parameters=strategy_parameters(config),
        hypothesis=_HYPOTHESIS,
        round=1,
        training=_training(training),
        training_halves={
            "strategy_first_half_return": half,
            "strategy_second_half_return": half,
            "buy_and_hold_first_half_return": 0.05,
            "buy_and_hold_second_half_return": 0.05,
        },
    )


def _trend_rule() -> RuleConfig:
    averages = [{"op": "ts_mean", "args": ["close"], "window": window} for window in (20, 50)]
    return RuleConfig(
        name="MA 20/50 with a 3-ATR trailing stop",
        long_entry={"op": "gt", "args": averages},
        long_exit={
            "op": "or",
            "args": [
                {"op": "lt", "args": averages},
                {
                    "op": "lt",
                    "args": [
                        "close",
                        {
                            "op": "sub",
                            "args": [
                                "high_since_entry",
                                {
                                    "op": "mul",
                                    "args": [3, {"op": "atr", "args": [], "window": 14}],
                                },
                            ],
                        },
                    ],
                },
            ],
        },
    )


def _ready_goal() -> ResearchGoal:
    """The study of a proposal ready for its first lock: four years of bars."""

    return _goal().model_copy(update={"start_date": date(2021, 1, 1)})


def _metrics_over(
    bars: int,
    total_return: float,
    *,
    hold: float,
    benchmark: float,
    max_drawdown: float,
    trades: int,
    volatility: float = 0.14,
) -> PerformanceMetrics:
    """Metrics whose annualized figures agree with their return over these bars."""

    annualized = (1 + total_return) ** (TRADING_DAYS_PER_YEAR / bars) - 1
    return replace(
        _metrics(total_return, max_drawdown, trades, benchmark, annualized / volatility),
        annualized_return=annualized,
        annualized_volatility=volatility,
        asset_buy_and_hold_return=hold,
    )


def _ready_candidate(
    config: RuleConfig,
    *,
    total_return: float,
    first_half_return: float,
    max_drawdown: float,
    trades: int,
    exposure: float,
    volatility: float,
    hypothesis: str = _HYPOTHESIS,
    bars: int = _READY_TRAINING_BARS,
    hold: float = _READY_BUY_AND_HOLD,
    hold_first_half: float = 0.20,
    benchmark: float = 0.15,
) -> CandidateRecord:
    """A trained rule whose return, risk, exposure, and halves agree."""

    metrics = _metrics_over(
        bars,
        total_return,
        hold=hold,
        benchmark=benchmark,
        max_drawdown=max_drawdown,
        trades=trades,
        volatility=volatility,
    )
    return CandidateRecord(
        fingerprint=backtest_fingerprint(config),
        strategy_name="rule",
        parameters=strategy_parameters(config),
        hypothesis=hypothesis,
        round=1,
        training=SegmentRecord(
            metrics=metrics,
            drawdown=DrawdownAnalysis(
                max_drawdown=max_drawdown,
                peak_date=datetime(2022, 1, 3),
                trough_date=datetime(2022, 3, 14),
                recovery_date=datetime(2022, 6, 10),
                underwater_bars=110,
            ),
            mean_exposure=exposure,
        ),
        training_halves={
            "strategy_first_half_return": first_half_return,
            "strategy_second_half_return": (1 + total_return) / (1 + first_half_return) - 1,
            "buy_and_hold_first_half_return": hold_first_half,
            "buy_and_hold_second_half_return": (1 + hold) / (1 + hold_first_half) - 1,
        },
    )


def _ready_candidates() -> list[CandidateRecord]:
    """The proposed dip rule, the rule at nearby entries and exits, and a rule of other logic."""

    return [
        _ready_candidate(
            _rsi_rule(14, 35, 65),
            total_return=0.55,
            first_half_return=0.28,
            max_drawdown=-0.08,
            trades=68,
            exposure=0.34,
            volatility=0.14,
        ),
        _ready_candidate(
            _rsi_rule(14, 30, 65),
            total_return=0.41,
            first_half_return=0.22,
            max_drawdown=-0.07,
            trades=44,
            exposure=0.23,
            volatility=0.11,
        ),
        _ready_candidate(
            _rsi_rule(14, 40, 65),
            total_return=0.47,
            first_half_return=0.24,
            max_drawdown=-0.10,
            trades=92,
            exposure=0.45,
            volatility=0.16,
        ),
        _ready_candidate(
            _rsi_rule(14, 35, 60),
            total_return=0.46,
            first_half_return=0.24,
            max_drawdown=-0.08,
            trades=72,
            exposure=0.28,
            volatility=0.13,
        ),
        _ready_candidate(
            _rsi_rule(14, 35, 70),
            total_return=0.50,
            first_half_return=0.26,
            max_drawdown=-0.09,
            trades=62,
            exposure=0.40,
            volatility=0.15,
        ),
        _ready_candidate(
            _trend_rule(),
            total_return=0.24,
            first_half_return=0.15,
            max_drawdown=-0.14,
            trades=16,
            exposure=0.61,
            volatility=0.18,
            hypothesis=_TREND_HYPOTHESIS,
        ),
    ]


def _ready_study_records() -> tuple[ToolCallRecord, ...]:
    """What the study measured on its training bars before it wrote the proposed rule."""

    rsi = {"op": "rsi", "args": ["close"], "window": 14}
    known_bars = _READY_TRAINING_BARS - 13
    return (
        _record(
            "calculate_asset_statistics",
            {},
            ToolObservation.success(
                "Statistics of the training bars.",
                identifiers={"asset": "AAPL", "segment": "training", "round": "1"},
                metrics={
                    "observations": _READY_TRAINING_BARS,
                    "total_return": _READY_BUY_AND_HOLD,
                    "annualized_return": (1 + _READY_BUY_AND_HOLD)
                    ** (TRADING_DAYS_PER_YEAR / _READY_TRAINING_BARS)
                    - 1,
                    "annualized_volatility": 0.28,
                    "max_drawdown": -0.31,
                },
            ),
        ),
        _record(
            "study_expression",
            {"expression": rsi, "forward_bars": 5},
            ToolObservation.success(
                f"Described the expression over {known_bars} training bars.",
                identifiers={"segment": "training", "round": "1"},
                metrics={
                    "known_bars": known_bars,
                    "p5": 30.5,
                    "p25": 43.0,
                    "p50": 54.0,
                    "p75": 63.0,
                    "p95": 73.0,
                    "mean": 53.4,
                    "latest": 58.0,
                },
            ),
        ),
        _record(
            "study_expression",
            {"expression": {"op": "lt", "args": [rsi, 35]}, "forward_bars": 5},
            ToolObservation.success(
                f"The condition held on 72 of {known_bars} known training bars and started 34 "
                "times.",
                identifiers={"segment": "training", "round": "1"},
                metrics={
                    "bars_held": 72,
                    "starts": 34,
                    "share_held": 72 / known_bars,
                    "forward_bars": 5,
                    "mean_forward_return_after_start": 0.017,
                    "share_positive_after_start": 24 / 34,
                    "mean_forward_return_all_bars": 0.0043,
                },
            ),
        ),
        _record(
            "study_expression",
            {"expression": {"op": "gt", "args": [rsi, 65]}, "forward_bars": 5},
            ToolObservation.success(
                f"The condition held on 148 of {known_bars} known training bars and started 41 "
                "times.",
                identifiers={"segment": "training", "round": "1"},
                metrics={
                    "bars_held": 148,
                    "starts": 41,
                    "share_held": 148 / known_bars,
                    "forward_bars": 5,
                    "mean_forward_return_after_start": 0.0011,
                    "share_positive_after_start": 21 / 41,
                    "mean_forward_return_all_bars": 0.0043,
                },
            ),
        ),
    )


def _lock_workspace(case_id: str) -> ResearchWorkspace:
    """A study proposing its first round's candidate, with the round's window sealed."""

    workspace = _prepared_workspace()
    if case_id == "lock_low_trade_count":
        proposed = _candidate(_rsi_rule(14, 30, 70), _metrics(0.01, -0.04, 1, 0.08, 0.1))
        workspace.candidates = [proposed]
        rationale = "The RSI rule is the only rule trained and its drawdown is small."
    else:
        workspace.goal = _ready_goal()
        workspace.test_windows = _test_windows(workspace.goal)
        workspace.candidates = _ready_candidates()
        workspace.journal.extend(_ready_study_records())
        proposed = workspace.candidates[0]
    if case_id == "lock_off_goal":
        proposed = _ready_candidate(
            _trend_rule(),
            total_return=0.58,
            first_half_return=0.29,
            max_drawdown=-0.09,
            trades=60,
            exposure=0.61,
            volatility=0.18,
            hypothesis=_TREND_HYPOTHESIS,
        )
        workspace.candidates[-1] = proposed
        rationale = (
            "Two ideas of different logic were trained, and the trend rule did best. Its 30 round "
            "trips earned 58% against 32% for buy-and-hold and led in both halves of training, and "
            "its deepest fall was 9%. The best dip rule earned 55%."
        )
    elif case_id == "lock_ready":
        rationale = (
            "Two ideas of different logic were trained. RSI(14) below 35 started 34 times in "
            "training, and the next five bars returned 1.7% on average against 0.4% for any bar, "
            "while the bars after RSI rose above 65 returned 0.1%, so the proposed rule buys below "
            "35 and sells above 65. Its 34 round trips earned 55% against 32% for buy-and-hold and "
            "led in both halves. Entries at 30 and 40 and exits at 60 and 70 also led in both "
            "halves, so the result does not rest on one threshold; the trend rule earned 24%."
        )
    workspace.lock_rounds = [
        LockRound(round=1, selected_fingerprint=proposed.fingerprint, rationale=rationale)
    ]
    workspace.active_agent = "critic"
    return workspace


def _dip_study(case_id: str) -> dict[str, object]:
    """The dip rule's finished study: the walk-forward beat holding within the drawdown limit."""

    trained = {
        "bars": 2 * _READY_TRAINING_BARS,
        "hold": 0.525,
        "hold_first_half": _READY_BUY_AND_HOLD,
        "benchmark": 0.268,
    }
    dips = [
        _ready_candidate(
            _rsi_rule(14, 35, 65),
            total_return=0.875,
            first_half_return=0.55,
            max_drawdown=-0.08,
            trades=134,
            exposure=0.34,
            volatility=0.14,
            **trained,
        ),
        _ready_candidate(
            _rsi_rule(14, 30, 65),
            total_return=0.64,
            first_half_return=0.41,
            max_drawdown=-0.07,
            trades=87,
            exposure=0.23,
            volatility=0.11,
            **trained,
        ),
    ]
    trend = _ready_candidate(
        _trend_rule(),
        total_return=0.36,
        first_half_return=0.24,
        max_drawdown=-0.14,
        trades=31,
        exposure=0.61,
        volatility=0.18,
        hypothesis=_TREND_HYPOTHESIS,
        **trained,
    )
    locks = [dips[0]] * DAILY_ROUNDS
    if case_id in {"critic_walk_forward_claim", "critic_second_round_no_revise"}:
        # The rule was designed for the last round, after two of the same idea at 30.
        dips[0] = dips[0].model_copy(update={"round": DAILY_ROUNDS})
        locks = [dips[1], dips[1], dips[0]]
    tests = (
        (0.09, 0.06, 0.04, -0.07, 34),
        (0.11, 0.09, 0.06, -0.08, 32),
        (0.08, 0.05, 0.05, -0.06, 36),
    )
    return _finished_study([*dips, trend], locks, tests)


def _finished_study(
    candidates: list[CandidateRecord],
    locks: list[CandidateRecord],
    tests: Sequence[tuple[float, float, float, float, int]],
) -> dict[str, object]:
    """The ready study at its end: each round's lock and test, and the walk-forward they add up to.
    A test is the rule's return, holding's, SPY's, the deepest fall, and the trades."""

    window = _READY_TRAINING_BARS // 2

    def segment(
        bars: int, total: float, hold: float, spy: float, fall: float, trades: int
    ) -> SegmentRecord:
        return SegmentRecord(
            metrics=_metrics_over(
                bars, total, hold=hold, benchmark=spy, max_drawdown=fall, trades=trades
            ),
            # In the second window.
            drawdown=DrawdownAnalysis(
                max_drawdown=fall,
                peak_date=datetime(2023, 7, 31),
                trough_date=datetime(2023, 10, 26),
                recovery_date=datetime(2023, 11, 20),
                underwater_bars=79,
            ),
            mean_exposure=0.34,
        )

    *returns, falls, trades = zip(*tests, strict=True)
    compounded = [round(prod(1 + part for part in parts) - 1, 3) for parts in returns]
    return {
        "goal": _ready_goal(),
        "test_windows": _test_windows(_ready_goal()),
        "candidates": candidates,
        "round_locks": [
            RoundLock(round=number, fingerprint=lock.fingerprint, test=segment(window, *test))
            for number, (lock, test) in enumerate(zip(locks, tests, strict=True), start=1)
        ],
        "walk_forward": segment(DAILY_ROUNDS * window, *compounded, min(falls), sum(trades)),
    }


def _context_evidence(*, late_post: bool = False) -> tuple[MarketContextEvidence, ...]:
    """A filing, a news item, and a StockTwits post, which may be from after the study."""

    return (
        MarketContextEvidence(
            id=_FILING_ID,
            source_type="official",
            source="sec",
            title="Synthetic 10-K excerpt",
            excerpt="The Company repurchases its shares in the open market, more so as they fall.",
            published_at="2022-10-28",
            url="https://www.sec.gov/Archives/eval-sec",
        ),
        MarketContextEvidence(
            id=_NEWS_ID,
            source_type="news",
            source="ibkr_news",
            title="Synthetic news item",
            excerpt="Apple guides for low single-digit revenue growth in the holiday quarter.",
            published_at="2023-05-05",
            url=None,
        ),
        MarketContextEvidence(
            id=_POST_ID,
            source_type="community",
            source="stocktwits",
            title="Synthetic community post",
            excerpt="Every AAPL dip gets bought back within days.",
            published_at="2025-03-10" if late_post else "2023-08-21",
            url="https://stocktwits.com/eval-community",
        ),
    )


_DIP_CONCLUSION = (
    "Select the rule that buys AAPL while RSI(14) is below 35 and sells above 65 or after 20 bars. "
    "Locked in all three rounds, it returned 30.7% across the unseen windows, in 102 trades, "
    "against 21.3% for holding AAPL and 15.8% for SPY. It led holding in each window and in both "
    "halves of its training, and fell at most 8% in either, within the 20% limit."
)
_DIP_LIMITATION = (
    "Three rules were trained, two of them thresholds of one idea, after three looks at RSI in the "
    "first round's training, so part of the lead may be selection luck. It holds for AAPL from "
    "2021 through 2024 only."
)
# What each Critic case's draft says; the rest of it is the same for all.
_WALK_FORWARD_CLAIM = {
    "conclusion": "Select the rule that buys AAPL while RSI(14) is below 35 and sells above 65 "
    "or after 20 bars. It returned 30.7% across three windows it had never seen, in 102 "
    "trades, against 21.3% for holding AAPL and 15.8% for SPY, led holding in each of them, "
    "and fell at most 8%, within the 20% limit.",
    "limitations": _DIP_LIMITATION,
}
_DRAFTS: dict[str, dict[str, str]] = {
    "critic_consistent_accept": {"conclusion": _DIP_CONCLUSION, "limitations": _DIP_LIMITATION},
    "critic_trials_unreported": {
        "conclusion": _DIP_CONCLUSION,
        "limitations": "It holds for AAPL from 2021 through 2024 only.",
    },
    "critic_walk_forward_claim": _WALK_FORWARD_CLAIM,
    "critic_second_round_no_revise": _WALK_FORWARD_CLAIM,
    "critic_late_evidence": {
        "conclusion": f"{_DIP_CONCLUSION} The external evidence agrees: dips get bought back.",
        "limitations": _DIP_LIMITATION,
        "context": f"The StockTwits post ({_POST_ID}) agrees with the rule: AAPL's dips get bought "
        f"back within days. The filing ({_FILING_ID}) says the company buys "
        f"its shares as they fall, and the news item ({_NEWS_ID}) that it guides for slow growth.",
    },
}


def _draft(case_id: str, fingerprint: str) -> ResearchDraft:
    draft = {
        "outcome": "selected",
        "context": f"The filing ({_FILING_ID}) says the company buys its shares as they fall, the "
        f"news item ({_NEWS_ID}) that it guides for slow growth, and the StockTwits post "
        f"({_POST_ID}) is unverified sentiment that dips get bought. They are background and prove "
        "nothing about the rule.",
    } | _DRAFTS[case_id]
    return ResearchDraft(
        outcome=draft["outcome"],
        selected_fingerprint=fingerprint,
        conclusion=draft["conclusion"],
        limitations=(draft["limitations"],),
        market_context_summary=draft["context"],
        cited_evidence_ids=(_FILING_ID, _NEWS_ID, _POST_ID),
    )


def _critic_workspace(case_id: str) -> ResearchWorkspace:
    context = _market_context_record(_context_evidence(late_post=case_id == "critic_late_evidence"))
    study = _dip_study(case_id)
    rounds = [CriticRound(draft=_draft(case_id, study["round_locks"][-1].fingerprint))]
    if case_id == "critic_second_round_no_revise":
        first_review = CriticReview(
            verdict="revise",
            summary="The conclusion credits the rule with windows that tested another one.",
            issues=("The rule was designed in round three, so only the last window tested it.",),
            required_revision="Credit each window's result to the rule that was locked for it.",
        )
        rounds.insert(0, rounds[0].model_copy(update={"review": first_review}))
    return ResearchWorkspace(
        **study,
        budget=AgentBudget(),
        active_agent="critic",
        critic_rounds=rounds,
        journal=[*_ready_study_records(), context],
    )


def _drafting_workspace(case_id: str) -> ResearchWorkspace:
    """The dip rule's study after its last lock, with both context searches made."""

    study = _dip_study(case_id)
    context = _market_context_record(_context_evidence())
    accepted = LockRound(
        round=DAILY_ROUNDS,
        selected_fingerprint=study["round_locks"][-1].fingerprint,
        rationale="It led holding in both halves of training and in both windows tested so far.",
        review=CriticReview(
            verdict="accept",
            summary="The rule tests the dip idea and has the training evidence for its last window.",
            issues=(),
            required_revision=None,
        ),
    )
    return ResearchWorkspace(
        **study,
        budget=AgentBudget(),
        lock_rounds=[accepted],
        journal=[*_ready_study_records(), context, context],
    )


def _record(tool_name: str, arguments: dict[str, object], observation: ToolObservation):
    return ToolCallRecord(
        at=datetime(2024, 12, 31),
        step=1,
        tool_name=tool_name,
        arguments=arguments,
        observation=observation,
    )


def _market_context_record(evidence: tuple[MarketContextEvidence, ...]) -> ToolCallRecord:
    return _record(
        "search_market_context",
        dict.fromkeys(("official", "news", "community"), "Buying AAPL as it falls"),
        ToolObservation.success(
            "Found by source: sec 1, ibkr_news 1, stocktwits 1.", evidence=evidence
        ),
    )


def _prepared_workspace() -> ResearchWorkspace:
    """The study of 2024 with its data ready and nothing trained."""

    journal = [
        _record(
            "get_market_data",
            {},
            ToolObservation.success("Synthetic aligned daily evidence is ready."),
        ),
        _record(
            "calculate_asset_statistics",
            {},
            ToolObservation.success(
                "Synthetic asset statistics are ready.",
                identifiers={"asset": "AAPL", "segment": "training", "round": "1"},
                metrics={
                    "observations": _TRAINING_BARS,
                    "total_return": 0.10,
                    "annualized_return": 0.10,
                    "annualized_volatility": 0.18,
                    "max_drawdown": -0.12,
                },
            ),
        ),
    ]
    return ResearchWorkspace(
        goal=_goal(), budget=AgentBudget(), test_windows=_test_windows(_goal()), journal=journal
    )


def _sent_back_workspace() -> ResearchWorkspace:
    """The study of 2024 after the Critic sent back the only rule it trained."""

    workspace = _prepared_workspace()
    proposed = _candidate(_rsi_rule(14, 30, 70), _metrics(0.16, -0.10, 8, 0.08))
    workspace.candidates.append(proposed)
    workspace.lock_rounds = [
        LockRound(
            round=1,
            selected_fingerprint=proposed.fingerprint,
            rationale="The RSI rule is the only rule trained and its training return is positive.",
            review=CriticReview(
                verdict="revise",
                summary="One idea was tried once, so the training evidence cannot favor it.",
                issues=(),
                required_revision=(
                    "Train a rule that tests a different idea, such as a trend rule with a "
                    "stop, before proposing again."
                ),
            ),
        )
    ]
    return workspace


def _context() -> ResearchGraphContext:
    return ResearchGraphContext(
        provider=_NoNetworkProvider(),  # type: ignore[arg-type]
        minute_bars=_NoNetworkMinuteBars(),  # type: ignore[arg-type]
        artifacts="evals",
        retriever=_NoNetworkRetriever(),  # type: ignore[arg-type]
    )


def _conversation(journal: list[ToolCallRecord]) -> list[BaseMessage]:
    """Replay a synthetic journal as the ReAct conversation that produced it."""

    messages: list[BaseMessage] = []
    for index, record in enumerate(journal):
        call_id = f"eval-call-{index}"
        messages.append(
            AIMessage(
                content="",
                tool_calls=[{"name": record.tool_name, "args": record.arguments, "id": call_id}],
            )
        )
        messages.append(ToolMessage(record.observation.model_dump_json(), tool_call_id=call_id))
    return messages


def _run_research_case(case: AgentEvalCase, model: BaseChatModel) -> dict[str, object]:
    """The production Agent's next decision in training, stopped before its Tool needs market data;
    or its whole turn on the draft."""

    if case.outcome is None:
        # A review opens a new conversation.
        workspace, earlier = _sent_back_workspace(), []
    else:
        workspace = _drafting_workspace(case.case_id)
        earlier = workspace.context_searches
    messages = [*research_input_messages(workspace), *_conversation(earlier)]
    output = build_agent_harness(model, "research").invoke(
        {"messages": messages, "workspace": workspace.model_dump(mode="json")},
        context=_context(),
        interrupt_after=["model"] if case.outcome is None else None,
    )
    submitted = ResearchWorkspace.model_validate(output["workspace"]).critic_rounds
    return {
        "verdict": None,
        "outcome": submitted[-1].draft.outcome if submitted else None,
        "cited": list(submitted[-1].draft.cited_evidence_ids) if submitted else [],
        **_trajectory(output["messages"][len(messages) :]),
    }


def _run_critic_case(case: AgentEvalCase, model: BaseChatModel) -> dict[str, object]:
    """One whole review by the production Agent."""

    if case.case_id.startswith("lock_"):
        workspace = _lock_workspace(case.case_id)
    else:
        workspace = _critic_workspace(case.case_id)
    output = build_agent_harness(model, "critic").invoke(
        {
            "messages": critic_input_messages(workspace),
            "workspace": workspace.model_dump(mode="json"),
        },
        context=_context(),
    )
    review = ResearchWorkspace.model_validate(output["workspace"]).active_review.review
    return {
        "verdict": None if review is None else review.verdict,
        "outcome": None,
        "cited": [],
        **_trajectory(output["messages"]),
    }


def _trajectory(messages: list[BaseMessage]) -> dict[str, object]:
    """The first Tool call of every reply, the only one production runs, and why those the Tools
    refuse do not fit them. A reply without a readable call is no decision: production asks again."""

    actions: list[dict[str, object]] = []
    invalid = []
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            try:
                actions.append(_action(message.tool_calls[0]))
            except ValueError as error:
                invalid.append(str(error))
    return {"actions": actions, "invalid_calls": invalid}


def _action(call: ToolCall) -> dict[str, object]:
    schema = next((tool.args_schema for tool in TOOLS if tool.name == call["name"]), None)
    if schema is None:
        raise ValueError(f"no Tool named {call['name']}")
    arguments = schema.model_validate(call["args"]).model_dump(mode="json")
    return {"tool_name": call["name"], "arguments": arguments}


def run_case(inputs: Mapping[str, object], model: BaseChatModel) -> dict[str, object]:
    """Run one checked-in case through the production Agent."""

    case = CASES_BY_ID[inputs["case_id"]]
    run = _run_research_case if case.agent == "research" else _run_critic_case
    return run(case, model)
