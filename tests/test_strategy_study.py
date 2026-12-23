"""The research operations on a study's workspace, without LangChain or external services."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, replace
from datetime import UTC, date, datetime

import pandas as pd
import pytest
from conftest import make_goal, moving_average_parameters, moving_average_rule, rsi_parameters

from tragent.quant.models import BacktestCosts, DataWarning, RuleConfig, build_strategy_config
from tragent.research.agent import finalization, strategy_study
from tragent.research.agent.critic import critic_input_messages, submit_lock_review
from tragent.research.agent.draft import search_market_context, submit_research_draft
from tragent.research.agent.events import task_progress
from tragent.research.agent.finalization import finalize_critic_review, finish_stopped
from tragent.research.agent.models import (
    MAX_LOCK_REVIEWS,
    AgentBudget,
    CriticReview,
    MarketContextEvidence,
    ResearchGoal,
    ToolObservation,
)
from tragent.research.agent.strategy_study import (
    analyze_drawdown,
    backtest_fingerprint,
    calculate_asset_statistics,
    get_market_data,
    lock_accepted_candidate,
    propose_candidate,
    run_training_backtest,
    study_expression,
)
from tragent.research.agent.strategy_study import test_locked_candidate as lock_round
from tragent.research.agent.tools import offered_tools
from tragent.research.agent.workspace import (
    ResearchGraphContext,
    ResearchWorkspace,
    ToolCallRecord,
    research_budget,
)
from tragent.research.reporting import load_report


def research_goal(**changes: object) -> ResearchGoal:
    values = {"end_date": date(2024, 1, 20), "max_drawdown_limit": 0.99}
    return make_goal(**values | changes)


def daily_bars(*, scale: float = 1.0) -> pd.DataFrame:
    closes = [100, 101, 102, 101, 103, 104, 103, 105, 106, 105, 107, 108, 107, 109]
    # The test bars rise, dip, and fall, so the crossover gains while holding the symbol loses.
    closes += [112, 116, 120, 110, 114, 104]
    close = pd.Series(closes, index=pd.date_range("2024-01-01", periods=20, freq="D")) * scale
    return pd.DataFrame(
        {"open": close, "high": close + scale, "low": close - scale, "close": close, "volume": 1e3}
    )


class FakeProvider:
    def __init__(self, bars: Mapping[str, pd.DataFrame] | None = None) -> None:
        self.bars = bars or {"AAPL": daily_bars(), "SPY": daily_bars(scale=2.0)}
        self.calls: list[tuple[str, date, date]] = []

    def get_daily_bars(self, symbol: str, start_date: date, end_date: date) -> pd.DataFrame:
        self.calls.append((symbol, start_date, end_date))
        return self.bars[symbol]


class FakeRetriever:
    """Market-context sources that hold what the test gives them, whatever the query."""

    def __init__(self, **found: tuple[MarketContextEvidence, ...] | None) -> None:
        self.found = found

    def search(self, _symbol: str, _as_of: date, _queries: Mapping[str, str]) -> dict:
        return self.found


def evidence(evidence_id: str) -> MarketContextEvidence:
    return MarketContextEvidence(
        id=evidence_id,
        source_type="official",
        source="SEC",
        title="10-Q",
        excerpt="A bounded excerpt.",
        published_at="2024-01-15",
        url=f"https://example.com/{evidence_id}",
    )


def workspace(
    *,
    goal: ResearchGoal | None = None,
    provider: FakeProvider | None = None,
    budget: AgentBudget | None = None,
    retriever: FakeRetriever | None = None,
) -> ResearchWorkspace:
    return ResearchWorkspace(goal=goal or research_goal(), budget=budget or AgentBudget()).bind(
        ResearchGraphContext(
            provider=provider or FakeProvider(),
            minute_bars=None,
            artifacts="research/t",
            retriever=retriever or FakeRetriever(),
        )
    )


def act(research: ResearchWorkspace, operation, **arguments: object) -> ToolObservation:
    """Run one Tool operation and journal it, as the Agent harness does."""

    observation = operation(research, **arguments)
    research.journal.append(
        ToolCallRecord(
            at=datetime(2026, 1, 2, tzinfo=UTC),
            step=research.agent_steps,
            tool_name=operation.__name__,
            arguments=arguments,
            observation=observation,
        )
    )
    return observation


def train(research: ResearchWorkspace, rule: RuleConfig) -> ToolObservation:
    return act(
        research,
        run_training_backtest,
        strategy_name="rule",
        rule=rule,
        hypothesis="Trends persist.",
    )


def trained(research: ResearchWorkspace, short_window: int = 2, long_window: int = 3) -> str:
    """Load the data if it is not yet, train one crossover, and return its fingerprint."""

    if not research.test_windows:
        assert act(research, get_market_data).status == "success"
    observation = train(research, moving_average_rule(short_window, long_window))
    assert observation.status == "success", observation.summary
    return observation.identifiers["fingerprint"]


def lock_every_round(research: ResearchWorkspace, fingerprint: str) -> ToolObservation:
    """Lock the candidate in every round, and return the last round's test."""

    for _ in range(research.rounds):
        observation = lock_round(research, selected_fingerprint=fingerprint)
    return observation


def submit_draft(research: ResearchWorkspace, outcome: str, **draft: object) -> ToolObservation:
    values = {
        "conclusion": "What the frozen evidence shows.",
        "limitations": ("Daily bars only.",),
        "market_context_summary": "No source had relevant evidence.",
    }
    return submit_research_draft(research, outcome=outcome, **values | draft)


def finalize_latest_review(research: ResearchWorkspace, verdict: str = "accept") -> None:
    research.critic_rounds[-1].review = CriticReview(
        verdict=verdict, summary="Reviewed.", issues=(), required_revision=None
    )
    finalize_critic_review(research)


def test_strategy_construction_is_exact_and_fingerprint_is_canonical() -> None:
    ints = build_strategy_config("rule", rsi_parameters(14, 30, 70))
    floats = build_strategy_config("rule", rsi_parameters(14, 30.0, 70.0))
    reordered = build_strategy_config(
        "rule", dict(reversed(moving_average_parameters(5, 20).items()))
    )

    assert reordered == moving_average_rule(5, 20)
    assert ints.long_entry == floats.long_entry
    # The names differ: "RSI 14 30/70" and "RSI 14 30.0/70.0".
    assert backtest_fingerprint(ints) == backtest_fingerprint(floats)
    with pytest.raises(ValueError, match="Unexpected keyword argument"):
        build_strategy_config("rule", {**moving_average_parameters(5, 20), "extra": 1})
    with pytest.raises(ValueError, match="both an entry and an exit"):
        build_strategy_config("rule", {**moving_average_parameters(5, 20), "long_exit": None})


def test_fingerprint_identifies_the_strategy_and_its_parameters() -> None:
    configs = [
        moving_average_rule(2, 3),
        moving_average_rule(2, 4),
        build_strategy_config("rule", rsi_parameters(2, 30, 70)),
        build_strategy_config("intraday_rsi", {}),
    ]

    assert len({backtest_fingerprint(config) for config in configs}) == len(configs)


def test_loading_the_goals_data_opens_the_other_research_tools() -> None:
    provider = FakeProvider()
    research = workspace(provider=provider)
    assert offered_tools(research) == ("get_market_data",)

    observation = act(research, get_market_data)

    assert observation.status == "success"
    assert observation.summary == (
        "Loaded 20 daily bars over 20 sessions, from 2024-01-01 to 2024-01-20."
    )
    assert observation.identifiers == {"asset": "AAPL", "interval": "1d", "benchmark": "SPY"}
    dates = (date(2024, 1, 1), date(2024, 1, 20))
    assert provider.calls == [("AAPL", *dates), ("SPY", *dates)]
    assert [(window.start.day, window.end.day) for window in research.test_windows] == [
        (9, 12),
        (13, 16),
        (17, 20),
    ]
    assert "get_market_data" not in offered_tools(research)


def test_too_few_bars_end_the_study_with_a_report() -> None:
    research = workspace(
        provider=FakeProvider({symbol: daily_bars()[:3] for symbol in ("AAPL", "SPY")})
    )

    observation = get_market_data(research)

    assert observation.status == "error"
    assert research.phase == "completed" and research.active_agent is None
    assert research.result.stop_reason == "market_data_invalid"
    assert load_report("research/t").candidates == ()


def test_asset_statistics_see_only_the_current_rounds_training_bars() -> None:
    changed = daily_bars()
    changed.loc[changed.index[8:], ["open", "high", "low", "close"]] *= 0.5

    observations = []
    for asset in (daily_bars(), changed):
        research = workspace(provider=FakeProvider({"AAPL": asset, "SPY": daily_bars(scale=2.0)}))
        get_market_data(research)
        observations.append(calculate_asset_statistics(research))

    assert observations[0] == observations[1]
    assert observations[0].identifiers == {"asset": "AAPL", "segment": "training", "round": "1"}
    assert observations[0].metrics["observations"] == 8
    assert observations[0].summary.endswith(
        "Largest declines of its close: -1.0% from 2024-01-03 to 2024-01-04, recovered 2024-01-05; "
        "-1.0% from 2024-01-06 to 2024-01-07, recovered 2024-01-08."
    )

    # A new round's statistics include the window its lock opened.
    lock_round(research, selected_fingerprint=trained(research))
    later = calculate_asset_statistics(research)
    assert later.identifiers["round"] == "2"
    assert later.metrics["observations"] == 12


def test_a_study_of_its_own_benchmark_downloads_it_once_and_says_so() -> None:
    provider = FakeProvider({"SPY": daily_bars()})

    observation = get_market_data(workspace(goal=research_goal(symbol="SPY"), provider=provider))

    assert observation.warnings == (DataWarning("same_asset_and_benchmark", symbol="SPY"),)


def test_training_runs_an_exact_strategy_once_and_never_shows_a_test() -> None:
    research = workspace()
    act(research, get_market_data)

    first = train(research, moving_average_rule(2, 3))
    renamed = train(research, replace(moving_average_rule(2, 3), name="The same trades"))

    assert first.status == "success"
    assert first.identifiers["segment"] == "training"
    assert renamed.status == "rejected" and "already has" in renamed.summary
    assert len(research.candidates) == 1
    bars = daily_bars()[:8]["close"]
    assert first.metrics["asset_buy_and_hold_return"] == pytest.approx(
        bars.iloc[-1] / bars.iloc[0] - 1, abs=0.002
    )


def test_each_round_tests_only_its_lock_and_retrains_every_candidate() -> None:
    research = workspace()
    selected, other = trained(research, 2, 3), trained(research, 2, 4)
    before = research.candidate(selected).training

    first = lock_round(research, selected_fingerprint=other)

    assert first.identifiers == {
        "fingerprint": other,
        "strategy_name": "rule",
        "segment": "test",
        "round": "1",
    }
    assert research.phase == "researching" and research.round == 2
    assert research.locked_fingerprint is None
    assert research.candidate(selected).training != before

    lock_round(research, selected_fingerprint=selected)
    last = lock_round(research, selected_fingerprint=selected)

    assert last.identifiers["round"] == "3"
    assert research.phase == "locked"
    assert research.locked_fingerprint == selected
    assert [lock.fingerprint for lock in research.round_locks] == [other, selected, selected]
    test, walk_forward = research.round_locks[-1].test, research.walk_forward
    assert last.metrics == {
        **asdict(test.metrics),
        "mean_exposure": test.mean_exposure,
        **{f"walk_forward_{name}": value for name, value in asdict(walk_forward.metrics).items()},
    }


def test_a_drawdown_is_a_candidates_training_or_the_opened_walk_forward() -> None:
    research = workspace()
    selected, other = trained(research, 2, 3), trained(research, 2, 4)

    training = analyze_drawdown(research, result=other)
    assert training.identifiers == {"fingerprint": other, "segment": "training"}
    assert analyze_drawdown(research, result="walk_forward").status == "rejected"
    assert analyze_drawdown(research, result="f" * 64).status == "rejected"

    lock_every_round(research, selected)
    walk_forward = analyze_drawdown(research, result="walk_forward")
    assert walk_forward.identifiers == {"fingerprint": selected, "segment": "walk_forward"}
    assert walk_forward.metrics["max_drawdown"] == research.walk_forward.metrics.max_drawdown


def test_a_draft_ends_the_study_only_once_the_critic_accepts_it() -> None:
    research = workspace()
    selected = trained(research)
    lock_every_round(research, selected)

    assert submit_draft(research, "selected").status == "success"
    assert research.phase == "locked" and research.active_agent == "critic"
    assert research.result is None

    finalize_latest_review(research)

    assert research.phase == "completed" and research.active_agent is None
    assert (research.result.status, research.result.stop_reason) == ("selected", None)
    report = load_report("research/t")
    assert report.selected_candidate_id == report.locked_candidate_id == selected
    assert report.limitations == ("Daily bars only.",)


def test_each_round_measures_the_asset_once_for_the_critic_to_read() -> None:
    research = workspace()
    fingerprint = trained(research)
    assert "calculate_asset_statistics" in offered_tools(research)
    first = act(research, calculate_asset_statistics)
    assert "calculate_asset_statistics" not in offered_tools(research)
    lock_round(research, selected_fingerprint=fingerprint)
    assert "calculate_asset_statistics" in offered_tools(research)
    second = act(research, calculate_asset_statistics)
    propose_candidate(research, selected_fingerprint=fingerprint, rationale="Still the best.")

    packet = json.loads(critic_input_messages(research)[0].content)["critic_review_packet"]

    assert packet["sample_in_asset_statistics"] == [
        {"round": "1", "metrics": first.metrics},
        {"round": "2", "metrics": second.metrics},
    ]


QUERIES = {"official": "risks", "news": "outlook", "community": "mood"}


def test_a_search_says_what_each_source_found_and_which_failed() -> None:
    first, second = evidence("a" * 24), evidence("b" * 24)
    research = workspace(
        retriever=FakeRetriever(sec=(first,), ibkr_news=None, stocktwits=(second,), morningstar=())
    )
    lock_every_round(research, trained(research))

    found = act(research, search_market_context, **QUERIES)

    assert found.summary == "Found by source: sec 1, ibkr_news failed, stocktwits 1, morningstar 0."
    assert found.evidence == (first, second)
    submit_draft(research, "selected", market_context_summary=f"Assessed [{first.id}].")
    packet = json.loads(critic_input_messages(research)[0].content)["critic_review_packet"]
    (context,) = packet["retrieved_context"]
    assert context["queries"] == QUERIES
    assert context["summary"] == found.summary
    assert [item["id"] for item in context["evidence"]] == [first.id, second.id]

    finalize_latest_review(research)
    report = load_report("research/t")
    assert [item.id for item in report.market_context_sources] == [first.id]
    assert report.market_context_summary.startswith("Assessed")


def test_a_study_searches_once_before_its_draft_and_may_search_once_more() -> None:
    research = workspace()
    lock_every_round(research, trained(research))
    assert offered_tools(research) == ("analyze_drawdown", "search_market_context")

    act(research, search_market_context, **QUERIES)
    assert offered_tools(research) == (
        "analyze_drawdown",
        "search_market_context",
        "submit_research_draft",
    )
    act(research, search_market_context, **QUERIES)
    assert offered_tools(research) == ("analyze_drawdown", "submit_research_draft")


def test_draft_cites_exactly_the_retrieved_evidence_its_summary_names() -> None:
    held = (evidence("a" * 24), evidence("b" * 24))
    research = workspace(retriever=FakeRetriever(sec=held))
    lock_every_round(research, trained(research))
    act(research, search_market_context, **QUERIES)

    def submit(summary: str) -> ToolObservation:
        return submit_draft(research, "selected", market_context_summary=summary)

    rejected = submit(f"Both filings note risks ({'a' * 24}, {'c' * 24}).")

    assert rejected.status == "rejected"
    assert "c" * 24 in rejected.summary and "a" * 24 not in rejected.summary
    assert submit(f"The first filing notes risks ({'a' * 24}, again {'a' * 24}).").status == (
        "success"
    )
    assert research.critic_rounds[-1].draft.cited_evidence_ids == ("a" * 24,)


def test_a_drawdown_limit_binds_a_selection_only_where_the_goal_sets_one() -> None:
    for limit, status in ((0.0, "rejected"), (None, "success")):
        research = workspace(goal=research_goal(max_drawdown_limit=limit))
        lock_every_round(research, trained(research))

        assert submit_draft(research, "selected").status == status
        assert research.active_agent == ("research" if status == "rejected" else "critic")


def test_only_a_walk_forward_that_beat_holding_can_be_selected() -> None:
    research = workspace()
    # The slower crossover holds through the last window's fall, losing as much as holding does.
    lock_every_round(research, trained(research, 3, 5))
    test = research.walk_forward.metrics
    assert test.total_return < 0 and test.total_return <= test.asset_buy_and_hold_return

    assert submit_draft(research, "selected").status == "rejected"
    assert research.active_agent == "research"

    # A walk-forward that lost less than holding beats it, so it can be selected.
    metrics = replace(test, total_return=-0.05, asset_buy_and_hold_return=-0.10)
    research.walk_forward = research.walk_forward.model_copy(update={"metrics": metrics})
    assert submit_draft(research, "selected").status == "success"


@pytest.mark.parametrize(
    ("outcome", "verdict", "status"),
    [("no_strategy", "accept", "no_strategy"), ("selected", "reject", "critic_rejected")],
)
def test_a_study_without_a_selection_reports_what_it_locked(
    outcome: str, verdict: str, status: str
) -> None:
    research = workspace()
    locked = trained(research)
    lock_every_round(research, locked)
    submit_draft(research, outcome)

    finalize_latest_review(research, verdict)

    assert research.result.status == research.result.stop_reason == status
    report = load_report("research/t")
    assert report.selected_candidate_id is None and report.locked_candidate_id == locked
    assert [review.verdict for review in report.critic_reviews] == [verdict]


def test_a_report_the_store_refuses_stops_the_run_before_it_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    research = workspace()
    lock_every_round(research, trained(research))
    submit_draft(research, "selected")

    def refuse(*_args: object) -> None:
        raise ConnectionError("store unreachable")

    monkeypatch.setattr(finalization, "save_report", refuse)

    # The run stops with its verdict checkpointed, so a resume writes the report again.
    with pytest.raises(ConnectionError):
        finalize_latest_review(research)
    assert research.result is None
    assert research.phase == "locked"


def test_a_study_out_of_budget_reports_what_it_reached() -> None:
    research = workspace()
    fingerprint = trained(research)
    finish_stopped(research, "budget_exhausted", "tool_budget_exhausted")

    assert (research.result.status, research.phase) == ("budget_exhausted", "completed")
    report = load_report("research/t")
    assert report.references == () and report.walk_forward is None
    (segment,) = report.candidates[0].segments
    assert segment.segment == "training"
    assert segment.metrics == research.candidates[0].training.metrics

    research = workspace()
    trained(research)
    lock_every_round(research, fingerprint)
    finish_stopped(research, "budget_exhausted", "tool_budget_exhausted")

    report = load_report("research/t")
    assert [reference.segment for reference in report.references] == ["training", "test"]
    assert [segment.segment for segment in report.candidates[0].segments] == ["training", "test"]
    assert [item.candidate_id for item in report.walk_forward.rounds] == [fingerprint] * 3
    assert report.walk_forward.metrics == research.walk_forward.metrics


def test_study_expression_describes_training_numbers_and_conditions() -> None:
    provider = FakeProvider(
        {
            "AAPL": daily_bars(),
            "SPY": daily_bars(scale=2.0),
            "^VIX": daily_bars(scale=0.2),
            "^TNX": daily_bars(scale=0.04),
        }
    )
    research = workspace(provider=provider)
    get_market_data(research)

    def study(expression: object, forward_bars: int = 1) -> ToolObservation:
        return study_expression(research, expression=expression, forward_bars=forward_bars)

    number = study("close")
    rising = study({"op": "gt", "args": ["close", {"op": "delay", "args": ["close"], "window": 1}]})
    position = study({"op": "gt", "args": ["entry_price", 1]})
    vix = study({"op": "gt", "args": ["vix", 20.5]})

    # Only the first round's 8 training bars count: the latest training close is 105.
    assert number.metrics["known_bars"] == 8 and number.metrics["latest"] == 105.0
    assert number.metrics["p50"] == pytest.approx(102.5)
    assert number.identifiers == {"kind": "number", "segment": "training", "round": "1"}
    assert rising.metrics["bars_held"] == 5 and rising.metrics["starts"] == 3
    # Each bar opens at its close here, so a one-bar forward return is nothing.
    assert rising.metrics["mean_forward_return_after_start"] == 0.0
    assert position.status == "rejected" and "only for exit" in position.summary
    # The VIX closes download the first time an expression reads them and join the snapshot.
    assert vix.status == "success" and vix.metrics["starts"] >= 1
    assert "vix" in research.aligned_data.asset.bars
    study("vix")
    assert [call[0] for call in provider.calls].count("^VIX") == 1


def test_training_reports_both_halves_of_training() -> None:
    research = workspace()
    act(research, get_market_data)

    metrics = train(research, moving_average_rule(2, 3)).metrics

    first, second = metrics["strategy_first_half_return"], metrics["strategy_second_half_return"]
    assert (1 + first) * (1 + second) - 1 == pytest.approx(metrics["total_return"])
    assert "buy_and_hold_second_half_return" in metrics
    # The Critic and later turns read the halves from the candidate, as the Observation showed.
    (candidate,) = research.candidates
    assert candidate.hypothesis == "Trends persist."
    assert candidate.training_halves.items() <= metrics.items()
    assert len(candidate.training_halves) == 4


def test_a_rule_without_a_stop_or_without_a_trade_spends_no_budget() -> None:
    research = workspace()
    act(research, get_market_data)
    crossover = moving_average_rule(2, 3)
    averages = crossover.long_entry["args"]
    high = {"op": "ts_max", "args": ["close"], "window": 3}

    signal_only = train(research, replace(crossover, long_exit={"op": "lt", "args": averages}))
    never = train(research, replace(crossover, long_entry={"op": "gt", "args": ["close", high]}))

    assert signal_only.status == "rejected" and "stop" in signal_only.summary
    assert never.status == "rejected" and "never traded" in never.summary
    assert research.candidates == []


def test_a_proposal_is_reviewed_before_the_lock_and_the_last_one_is_locked() -> None:
    research = workspace(budget=AgentBudget(max_training_backtests=6))
    fingerprint = trained(research)
    review = {"summary": "s", "issues": (), "required_revision": "Train more."}

    def propose(proposed: str = fingerprint) -> ToolObservation:
        return propose_candidate(research, selected_fingerprint=proposed, rationale="The best.")

    assert propose("f" * 64).status == "rejected"
    for sent_back in range(1, MAX_LOCK_REVIEWS):
        assert propose().status == "success" and research.active_agent == "critic"
        assert task_progress(research).lock_request is None
        assert submit_lock_review(research, verdict="revise", **review).status == "success"
        # A sent-back proposal is Research's again, which trains more.
        assert research.active_agent == "research"
        progress = task_progress(research)
        assert (progress.sent_back, progress.lock_request) == (sent_back, "Train more.")
    propose()
    last = submit_lock_review(research, verdict="revise", **review)
    assert last.status == "rejected" and "accept" in last.summary

    assert "round_1" not in task_progress(research).completed_steps
    accepted = {**review, "required_revision": None}
    assert submit_lock_review(research, verdict="accept", **accepted).status == "success"
    lock_accepted_candidate(research)
    assert research.journal[-1].tool_name == "test_locked_candidate"
    # The lock tests the first round and opens the second, whose proposals count afresh.
    opened = task_progress(research)
    assert opened.round == 2 and "round_1" in opened.completed_steps
    assert opened.sent_back == 0 and opened.lock_request is None
    propose()
    assert submit_lock_review(research, verdict="revise", **review).status == "success"


def test_each_round_adds_its_share_of_the_training_budget() -> None:
    research = workspace(budget=AgentBudget(max_training_backtests=6))
    fingerprint = trained(research, 2, 3)
    assert "run_training_backtest" in offered_tools(research)

    # The first round may run two of the six, and a lock review cannot ask for a third.
    trained(research, 2, 4)
    assert "run_training_backtest" not in offered_tools(research)
    propose_candidate(research, selected_fingerprint=fingerprint, rationale="The best of two.")
    refused = submit_lock_review(
        research, verdict="revise", summary="s", issues=(), required_revision="Train more."
    )
    assert refused.status == "rejected" and "No training backtests remain" in refused.summary

    # Each later round adds two more.
    submit_lock_review(research, verdict="accept", summary="s", issues=(), required_revision=None)
    lock_accepted_candidate(research)
    assert "run_training_backtest" in offered_tools(research)
    assert research_budget(research)["training_backtests"] == {
        "used": 2,
        "remaining": 2,
        "added_each_round": 2,
    }


def test_a_daily_study_without_a_benchmark_compares_with_holding_the_asset() -> None:
    provider = FakeProvider({"AAPL": daily_bars()})
    research = workspace(goal=research_goal(benchmark_symbol=None), provider=provider)

    loaded = act(research, get_market_data)
    final = lock_every_round(research, trained(research))

    assert "benchmark" not in loaded.identifiers
    assert final.metrics["benchmark_return"] is None
    assert final.metrics["asset_buy_and_hold_return"] is not None


def test_the_backtest_uses_the_goals_costs_and_direction(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []
    real_run = strategy_study.run_training

    def spy_run(data, config, **study):
        calls.append(study)
        return real_run(data, config, **study)

    monkeypatch.setattr(strategy_study, "run_training", spy_run)
    goal = research_goal(costs=BacktestCosts(1, 2, 3), direction="both")

    trained(workspace(goal=goal))

    assert calls == [{"round": 1, "costs": goal.costs, "direction": "both"}]
