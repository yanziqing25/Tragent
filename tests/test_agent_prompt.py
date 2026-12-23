"""What each Agent reads: its rules, the study's state, and the message that opens its turn."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from conftest import make_goal, moving_average_parameters, rsi_parameters

from tragent.quant import rules
from tragent.quant.models import DrawdownAnalysis, PerformanceMetrics
from tragent.research.agent.models import (
    AgentBudget,
    CriticReview,
    MarketContextEvidence,
    ResearchDraft,
    ToolObservation,
)
from tragent.research.agent.prompt import (
    research_input_messages,
    research_rules,
    research_system_prompt,
    study_method,
)
from tragent.research.agent.workspace import (
    CandidateRecord,
    CriticRound,
    ResearchWorkspace,
    RoundLock,
    SegmentRecord,
    ToolCallRecord,
)

LOCKED, OTHER = "a" * 64, "b" * 64


def segment(total_return: float) -> SegmentRecord:
    return SegmentRecord(
        metrics=PerformanceMetrics(
            total_return=total_return,
            annualized_return=total_return / 2,
            annualized_volatility=0.15,
            sharpe_ratio=0.5,
            max_drawdown=-0.1,
            trade_count=4,
            turnover=7.0,
            asset_buy_and_hold_return=0.09,
            benchmark_return=0.07,
        ),
        drawdown=DrawdownAnalysis(
            max_drawdown=-0.1,
            peak_date=datetime(2021, 1, 4),
            trough_date=datetime(2021, 3, 1),
            recovery_date=None,
            underwater_bars=40,
        ),
        mean_exposure=0.2,
    )


def candidate(fingerprint: str, parameters: dict, total_return: float) -> CandidateRecord:
    return CandidateRecord(
        fingerprint=fingerprint,
        strategy_name="rule",
        parameters=parameters,
        hypothesis="An idea.",
        round=1,
        training=segment(total_return),
        training_halves={"strategy_first_half_return": 0.05},
    )


def workspace(**work: object) -> ResearchWorkspace:
    return ResearchWorkspace(goal=make_goal(), budget=AgentBudget(), **work)


def locked_workspace(**work: object) -> ResearchWorkspace:
    return workspace(
        candidates=[
            candidate(LOCKED, moving_average_parameters(20, 100), 0.12),
            candidate(OTHER, rsi_parameters(14, 30, 70), 0.20),
        ],
        round_locks=[
            RoundLock(round=1, fingerprint=OTHER, test=segment(0.03)),
            RoundLock(round=2, fingerprint=LOCKED, test=segment(0.04)),
            RoundLock(round=3, fingerprint=LOCKED, test=segment(0.06)),
        ],
        walk_forward=segment(0.14),
        **work,
    )


def record(tool_name: str, summary: str, **fields: object) -> ToolCallRecord:
    arguments = fields.pop("arguments", {})
    return ToolCallRecord(
        at=datetime(2026, 1, 2, tzinfo=UTC),
        step=1,
        tool_name=tool_name,
        arguments=arguments,
        observation=ToolObservation.success(summary, **fields),
    )


def opening(research: ResearchWorkspace) -> dict[str, object]:
    (message,) = research_input_messages(research)
    return json.loads(message.text)


def state(research: ResearchWorkspace) -> dict[str, object]:
    """The state the system prompt ends with, after the rules of the current phase."""

    text, payload = research_system_prompt(research).rsplit("\n\n", 1)
    assert text == research_rules(research.goal, training=research.phase == "researching")
    return json.loads(payload)["current_state"]


def test_a_research_turn_opens_with_the_confirmed_goal() -> None:
    assert opening(workspace()) == {
        "confirmed_research_goal": workspace().goal.model_dump(mode="json")
    }


def test_the_state_shows_the_training_evidence_and_budget_and_no_test() -> None:
    researching = workspace(
        candidates=[candidate(LOCKED, moving_average_parameters(20, 100), 0.12)],
        agent_steps=4,
        tool_calls=3,
        journal=[record("study_expression", "A result the conversation already holds.")],
    )

    shown = state(researching)

    assert shown["phase"] == "researching"
    (tested,) = shown["tested_candidates"]
    assert tested["hypothesis"] == "An idea."
    assert tested["training_metrics"]["total_return"] == 0.12
    assert tested["training_mean_exposure"] == 0.2
    assert tested["training_halves"] == {"strategy_first_half_return": 0.05}
    assert shown["locked_candidate"] is None
    assert "test_metrics" not in json.dumps(shown)
    assert "already holds" not in json.dumps(shown)
    assert shown["budget"]["tool_calls"] == {"used": 3, "remaining": 72}
    assert shown["budget"]["training_backtests"]["used"] == 1


def test_a_locked_study_shows_each_rounds_test_and_the_walk_forward() -> None:
    shown = state(locked_workspace())

    assert (shown["phase"], shown["round"]) == ("locked", 3)
    assert [lock["test_metrics"]["total_return"] for lock in shown["round_locks"]] == [
        0.03,
        0.04,
        0.06,
    ]
    assert shown["locked_candidate"]["fingerprint"] == LOCKED
    assert shown["locked_candidate"]["walk_forward_metrics"]["total_return"] == 0.14
    assert shown["locked_candidate"]["walk_forward_mean_exposure"] == 0.2


def test_a_revision_opens_with_the_review_its_draft_and_what_each_search_found() -> None:
    evidence = MarketContextEvidence(
        id="c" * 24,
        source_type="official",
        source="sec",
        title="10-Q",
        excerpt="A bounded excerpt.",
        published_at="2024-01-15",
        url="https://example.com/sec",
    )
    summary = "Found by source: sec 1, ibkr_news failed."
    queries = {"official": "Risks", "news": "Outlook", "community": "Mood"}
    search = record("search_market_context", summary, arguments=queries, evidence=(evidence,))
    draft = ResearchDraft(
        outcome="selected",
        selected_fingerprint=LOCKED,
        conclusion="Select the frozen candidate.",
        limitations=("Daily bars only.",),
        market_context_summary="All sources were assessed.",
        cited_evidence_ids=(evidence.id,),
    )
    review = CriticReview(
        verdict="revise",
        summary="The context summary omits a failed source.",
        issues=("The news search failed.",),
        required_revision="Disclose the news gap.",
    )

    shown = opening(
        locked_workspace(journal=[search], critic_rounds=[CriticRound(draft=draft, review=review)])
    )

    assert shown["critic_revision"] == review.model_dump(mode="json")
    assert shown["submitted_draft"] == draft.model_dump(mode="json")
    assert shown["retrieved_context"] == [
        {"queries": queries, "summary": summary, "evidence": [evidence.model_dump(mode="json")]}
    ]


def test_each_role_reads_only_the_method_its_study_uses() -> None:
    daily = make_goal()
    minute = make_goal(
        bar_interval="1m",
        start_date=None,
        training_sessions=2,
        test_sessions=1,
        benchmark_symbol=None,
        allowed_strategies=("rule", "intraday_rsi"),
    )

    # Only the Agent that writes rules, and only while it does, reads their language.
    assert all(operator in study_method(daily, writes_rules=True) for operator in rules.OPERATORS)
    for reading in (study_method(daily), research_rules(daily, training=False)):
        assert rules.operator_reference() not in reading
    assert "intraday_rsi" in study_method(minute)
    assert "intraday_rsi" not in study_method(daily)
    # Both Agents judge fills by the interval's own execution model.
    assert study_method(minute) != study_method(daily)
    avoiding = make_goal(avoid_earnings=True)
    assert "earnings" in study_method(avoiding) and "earnings" not in study_method(daily)
