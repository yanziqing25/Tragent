"""The end of a research run: its result and its report.

Every confirmed study ends with a report. The object store failing to take it stops the run where
it stands, so the task can be resumed once the store is back.
"""

from __future__ import annotations

from typing import Literal

from pandas import Series

from tragent.quant.backtest import run_training, run_walk_forward, run_window_test
from tragent.quant.models import RuleConfig, SegmentBacktestResult
from tragent.research.agent.models import (
    ResearchDraft,
    ResearchResult,
    ResearchStatus,
    StopReason,
)
from tragent.research.agent.workspace import CandidateRecord, ResearchWorkspace
from tragent.research.reporting import (
    ReportCandidate,
    ReportCandidateSegment,
    ReportLockReview,
    ReportReferenceSegment,
    ReportRound,
    ReportWalkForward,
    ResearchReportView,
    save_report,
)


def finalize_critic_review(workspace: ResearchWorkspace) -> None:
    """Finish the run the Critic accepted or rejected, with its report."""

    reviewed = workspace.critic_rounds[-1]
    status: ResearchStatus = (
        reviewed.draft.outcome if reviewed.review.verdict == "accept" else "critic_rejected"
    )
    stop_reason = None if status == "selected" else status
    _finish(workspace, ResearchResult(status=status, stop_reason=stop_reason), reviewed.draft)


def finish_stopped(
    workspace: ResearchWorkspace,
    status: Literal["failed", "budget_exhausted"],
    stop_reason: StopReason,
) -> None:
    """Finish a run that could not load its data or ran out of budget, with what it reached."""

    _finish(workspace, ResearchResult(status=status, stop_reason=stop_reason), None)


def _finish(
    workspace: ResearchWorkspace, result: ResearchResult, draft: ResearchDraft | None
) -> None:
    save_report(workspace.context.artifacts, _report(workspace, result, draft))
    workspace.result = result
    workspace.active_agent = None


def _report(
    workspace: ResearchWorkspace, result: ResearchResult, draft: ResearchDraft | None
) -> ResearchReportView:
    goal, locked = workspace.goal, workspace.locked_fingerprint
    evidence = workspace.retrieved_evidence
    replays = [(candidate, _replay(workspace, candidate)) for candidate in workspace.candidates]
    return ResearchReportView(
        symbol=goal.symbol,
        benchmark_symbol=goal.benchmark_symbol,
        bar_interval=goal.bar_interval,
        direction=goal.direction,
        costs=goal.costs,
        avoid_earnings=goal.avoid_earnings,
        avoid_fed_decisions=goal.avoid_fed_decisions,
        selected_candidate_id=locked if result.status == "selected" else None,
        locked_candidate_id=locked,
        walk_forward=_walk_forward(workspace) if locked else None,
        # Every candidate is held beside the same asset and benchmark.
        references=tuple(_reference(segment) for segment in replays[0][1]) if locked else (),
        candidates=tuple(_candidate(candidate, segments) for candidate, segments in replays),
        warnings=workspace.aligned_data.warnings if workspace.test_windows else (),
        limitations=draft.limitations if draft else (),
        lock_reviews=tuple(
            ReportLockReview(round=item.round, review=item.review)
            for item in workspace.lock_rounds
            if item.review
        ),
        critic_reviews=tuple(item.review for item in workspace.critic_rounds if item.review),
        market_context_summary=draft.market_context_summary if draft else None,
        market_context_sources=tuple(evidence[key] for key in draft.cited_evidence_ids)
        if draft
        else (),
    )


def _replay(
    workspace: ResearchWorkspace, candidate: CandidateRecord
) -> tuple[SegmentBacktestResult, ...]:
    """The full series behind a candidate's figures: its training, and once the last round is
    locked, that round's window."""

    goal = workspace.goal
    study = {"round": workspace.round, "costs": goal.costs, "direction": goal.direction}
    training = run_training(workspace.aligned_data, candidate.config, **study)
    if workspace.walk_forward is None:
        return (training,)
    return training, run_window_test(workspace.aligned_data, candidate.config, **study)


def _walk_forward(workspace: ResearchWorkspace) -> ReportWalkForward:
    goal, locks = workspace.goal, workspace.round_locks
    segment = run_walk_forward(
        workspace.aligned_data,
        [workspace.candidate(lock.fingerprint).config for lock in locks],
        costs=goal.costs,
        direction=goal.direction,
    )
    return ReportWalkForward(
        rounds=tuple(
            ReportRound(
                round=lock.round,
                candidate_id=lock.fingerprint,
                start=window.start,
                end=window.end,
                metrics=lock.test.metrics,
            )
            for lock, window in zip(locks, workspace.test_windows, strict=True)
        ),
        reference=_reference(segment),
        equity=_values(segment.equity_curve),
        metrics=segment.metrics,
        trades=segment.trades,
        mean_exposure=segment.mean_exposure,
    )


def _candidate(
    candidate: CandidateRecord, segments: tuple[SegmentBacktestResult, ...]
) -> ReportCandidate:
    config = candidate.config
    return ReportCandidate(
        id=candidate.fingerprint,
        strategy_name=candidate.strategy_name,
        rule=config if isinstance(config, RuleConfig) else None,
        hypothesis=candidate.hypothesis,
        segments=tuple(
            ReportCandidateSegment(
                segment=segment.segment,
                equity=_values(segment.equity_curve),
                metrics=segment.metrics,
                trades=segment.trades,
                mean_exposure=segment.mean_exposure,
            )
            for segment in segments
        ),
    )


def _reference(segment: SegmentBacktestResult) -> ReportReferenceSegment:
    benchmark = segment.benchmark_equity_curve
    return ReportReferenceSegment(
        segment=segment.segment,
        timestamps=tuple(segment.asset_buy_and_hold_equity_curve.index),
        asset_equity=_values(segment.asset_buy_and_hold_equity_curve),
        benchmark_equity=None if benchmark is None else _values(benchmark),
    )


def _values(series: Series) -> tuple[float, ...]:
    return tuple(series.tolist())
