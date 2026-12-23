"""The goal parser: what a request states, the defaults that complete it, and what it must ask."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace

import httpx2
import pytest
from fake_agents import GoalModel

from tragent.quant.models import INTRADAY_RSI_STRATEGIES, BacktestCosts
from tragent.research.agent.goal import (
    CompletedGoal,
    apply_goal_answer,
    complete_goal,
    materialize_goal,
    parse_goal,
)
from tragent.research.agent.models import AgentBudget
from tragent.research.agent.state import GraphState

DAILY = {
    "symbol": "AAPL",
    "bar_interval": "1d",
    "start_date": "2024-01-02",
    "end_date": "2024-06-28",
}
MINUTE = {"symbol": "AAPL", "bar_interval": "1m", "training_sessions": 2, "test_sessions": 1}


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tenacity.nap.time", SimpleNamespace(sleep=lambda _seconds: None))


def task(request: str = "Research AAPL.") -> GraphState:
    return GraphState(
        thread_id="t",
        user_id=1,
        request=request,
        reference_date=date(2026, 7, 13),
        status="running",
        cost_defaults=BacktestCosts(5, 4),
        budget=AgentBudget(),
    )


def parsed(**draft: object) -> GraphState:
    return parse_goal(task(), model=GoalModel(draft))


def answered(state: GraphState, answer: str = "An answer.", **draft: object) -> GraphState:
    return apply_goal_answer(state, answer, model=GoalModel(draft))


def test_a_request_is_read_in_one_call_as_the_goal_to_confirm() -> None:
    stated = {
        **DAILY,
        "direction": "both",
        "benchmark_symbol": "QQQ",
        "allowed_strategies": ["rule"],
        "max_drawdown_limit": 0.15,
        "transaction_cost_bps": 2.0,
        "slippage_bps": 3.0,
        "borrow_bps": 30.0,
        "avoid_earnings": True,
        "avoid_fed_decisions": False,
    }
    model = GoalModel(stated)

    state = parse_goal(task("Research AAPL with a maximum drawdown of 15%."), model=model)

    assert state.status == "awaiting_confirmation"
    goal = complete_goal(state)
    assert (goal.defaulted, goal.missing) == ((), ())
    assert goal.draft.model_dump(mode="json", exclude_none=True) == stated
    ((rules, payload),) = model.requests
    assert "goal_schema" in rules.text
    assert json.loads(payload.text) == {
        "request": "Research AAPL with a maximum drawdown of 15%.",
        "reference_date": "2026-07-13",
    }

    confirmed = materialize_goal(state)
    assert confirmed.objective == state.request
    assert confirmed.costs == BacktestCosts(2, 3, 30)
    assert (confirmed.benchmark_symbol, confirmed.avoid_earnings) == ("QQQ", True)


@pytest.mark.parametrize(
    "reply",
    [
        httpx2.ConnectError("unsafe-provider-detail"),
        "   ",
        "Not a draft.",
        {**DAILY, "unexpected": 1},
        {**DAILY, "end_date": "June 30"},
        {**DAILY, "max_drawdown_limit": 15},
        {**DAILY, "slippage_bps": -1},
        {**DAILY, "allowed_strategies": ["momentum"]},
    ],
)
def test_a_reply_that_is_not_a_draft_is_asked_for_again_then_fails_safely(reply: object) -> None:
    model = GoalModel(reply, DAILY)
    assert parse_goal(task(), model=model).status == "awaiting_confirmation"
    assert len(model.requests) == 2

    failed = parse_goal(task(), model=GoalModel(reply, reply, reply))
    assert failed.status == "failed" and failed.draft_goal is None

    state = parsed(symbol="AAPL")
    unchanged = apply_goal_answer(state, "Daily.", model=GoalModel(reply, reply, reply))
    assert unchanged == state.model_copy(update={"answer_not_applied": True})


def test_an_unexpected_model_error_is_not_hidden() -> None:
    with pytest.raises(RuntimeError, match="unexpected"):
        parse_goal(task(), model=GoalModel(RuntimeError("unexpected")))


@pytest.mark.parametrize(
    ("stated", "missing"),
    [
        ({}, ("symbol", "bar_interval")),
        (
            {"symbol": "AAPL,MSFT", "bar_interval": "1m"},
            ("symbol", "training_sessions", "test_sessions"),
        ),
        ({"symbol": "AAPL"}, ("bar_interval",)),
        ({"symbol": "AAPL", "bar_interval": "1d"}, ("start_date", "end_date")),
        ({**DAILY, "start_date": "2024-07-01"}, ("start_date", "end_date")),
        ({**DAILY, "start_date": "2026-07-14", "end_date": None}, ("start_date", "end_date")),
        ({**DAILY, "benchmark_symbol": "Q/Q"}, ("benchmark_symbol",)),
        # A minute study has no benchmark, and a daily one no session counts or fixed policies.
        ({**MINUTE, "benchmark_symbol": "QQQ"}, ("benchmark_symbol",)),
        ({**DAILY, "training_sessions": 2}, ("bar_interval",)),
        ({**DAILY, "allowed_strategies": ["intraday_rsi"]}, ("bar_interval",)),
        ({**MINUTE, "training_sessions": 180}, ("training_sessions", "test_sessions")),
        # Wording with two readings stays a question even when every field has a value.
        ({"symbol": "SNDK", "request_issue": "ambiguous_fields"}, ("bar_interval",)),
        ({**DAILY, "request_issue": "ambiguous_fields"}, ("request_details",)),
        ({"request_issue": "unrelated_request"}, ("request_details",)),
        ({**DAILY, "request_issue": "unsupported_request"}, ("request_details",)),
    ],
)
def test_what_only_the_user_can_settle_is_asked(
    stated: dict[str, object], missing: tuple[str, ...]
) -> None:
    state = parsed(**stated)

    assert state.status == "awaiting_clarification"
    assert complete_goal(state).missing == missing


def test_a_daily_goal_is_completed_with_the_systems_defaults() -> None:
    goal = complete_goal(parsed(**DAILY, slippage_bps=7.5))

    assert goal.missing == ()
    assert set(goal.defaulted) == {
        "direction",
        "allowed_strategies",
        "transaction_cost_bps",
        "borrow_bps",
        "avoid_earnings",
        "avoid_fed_decisions",
        "benchmark_symbol",
    }
    draft = goal.draft
    assert (draft.direction, draft.benchmark_symbol) == ("long", "SPY")
    assert draft.allowed_strategies == ["rule"]
    assert draft.transaction_cost_bps == 5
    assert (draft.slippage_bps, draft.borrow_bps) == (7.5, 50)
    assert draft.max_drawdown_limit is None


def test_a_minute_goal_is_completed_up_to_the_latest_session_without_a_benchmark() -> None:
    # A minute study counts its sessions back from its end, so a start date does nothing.
    state = parsed(**MINUTE, start_date="2026-01-02", allowed_strategies=[])

    goal = complete_goal(state)

    assert goal.missing == ()
    assert {"end_date", "allowed_strategies"} <= set(goal.defaulted)
    assert goal.draft.end_date == date(2026, 7, 13)
    assert goal.draft.start_date is None and goal.draft.benchmark_symbol is None
    assert goal.draft.allowed_strategies == ["rule", *INTRADAY_RSI_STRATEGIES]


def test_a_fixed_exit_brings_the_baseline_it_is_measured_against() -> None:
    goal = complete_goal(parsed(**MINUTE, allowed_strategies=["rsi_vwap_exit", "rsi_price_exit"]))

    assert goal.draft.allowed_strategies == list(INTRADAY_RSI_STRATEGIES)
    assert "allowed_strategies" not in goal.defaulted


@pytest.mark.parametrize("end_date", ["2026-12-31", None])
def test_a_study_ends_by_the_latest_completed_session(end_date: str | None) -> None:
    goal = complete_goal(parsed(**{**DAILY, "end_date": end_date}))

    assert goal.draft.end_date == date(2026, 7, 13)
    assert goal.missing == ()
    assert ("end_date" in goal.defaulted) == (end_date is None)


def test_an_issue_the_system_cannot_study_keeps_what_was_stated_and_adds_no_defaults() -> None:
    detail = "Options are not supported."
    issue = {"request_issue": "unsupported_request", "request_issue_detail": detail}
    state = parsed(**DAILY, **issue)
    assert complete_goal(state) == CompletedGoal(state.draft_goal, (), ("request_details",))
    assert state.draft_goal.request_issue_detail == detail

    corrected = answered(state, symbol="MSFT", **issue)
    assert corrected.status == "awaiting_clarification"
    assert corrected.draft_goal.symbol == "MSFT"

    settled = answered(corrected, **DAILY)
    assert settled.status == "awaiting_confirmation"
    assert settled.draft_goal.request_issue_detail is None


def test_a_dropped_benchmark_stays_dropped() -> None:
    state = parsed(**DAILY, benchmark_symbol="None")
    later = answered(state, slippage_bps=2)

    for goal in (complete_goal(state), complete_goal(later)):
        assert goal.missing == () and "benchmark_symbol" not in goal.defaulted
        assert goal.draft.benchmark is None
    assert materialize_goal(later).benchmark_symbol is None


def test_an_answer_changes_only_what_differs_from_the_draft_it_was_shown() -> None:
    state = parsed(symbol="ZS", bar_interval="1m")
    shown = complete_goal(state).draft.model_dump(mode="json")
    model = GoalModel({**shown, "training_sessions": 3, "test_sessions": 1})

    # The model returns the whole draft: both sessions from one answer, every default copied.
    later = apply_goal_answer(state, "3内1外", model=model)

    assert later.status == "awaiting_confirmation"
    assert later.request == "Research AAPL.\nClarification: 3内1外"
    ((_, payload),) = model.requests
    assert json.loads(payload.text) == {
        "current_draft": shown,
        "missing_fields": ["training_sessions", "test_sessions"],
        "answer": "3内1外",
        "reference_date": "2026-07-13",
    }
    assert later.draft_goal.model_dump(exclude_none=True) == {
        "symbol": "ZS",
        "bar_interval": "1m",
        "training_sessions": 3,
        "test_sessions": 1,
    }


def test_an_answer_that_settles_nothing_says_it_was_not_applied() -> None:
    state = parsed(symbol="NOW", bar_interval="1m")

    unrelated = answered(state, "What is the weather?", request_issue="unrelated_request")

    assert unrelated == state.model_copy(update={"answer_not_applied": True})
    assert not answered(unrelated, training_sessions=2, test_sessions=1).answer_not_applied


def test_settling_the_interval_drops_what_only_the_other_one_takes() -> None:
    minute = parsed(**MINUTE, allowed_strategies=["rule", "intraday_rsi"])

    daily = answered(minute, bar_interval="1d")
    assert daily.draft_goal.training_sessions is None and daily.draft_goal.test_sessions is None
    assert daily.draft_goal.allowed_strategies == ["rule"]
    assert complete_goal(daily).missing == ("start_date", "end_date")

    with_dates = answered(
        daily, start_date="2024-01-02", end_date="2024-06-28", benchmark_symbol="QQQ"
    )
    assert with_dates.status == "awaiting_confirmation"
    back = answered(with_dates, bar_interval="1m", training_sessions=2, test_sessions=1)
    assert back.status == "awaiting_confirmation"
    assert back.draft_goal.benchmark_symbol is None


def test_the_longest_answer_fits_beside_a_full_length_request() -> None:
    state = parse_goal(task("R" * 2_000), model=GoalModel({"symbol": "AAPL"}))

    later = answered(state, "A" * 1_000, bar_interval="1d")

    assert len(later.request) == 2_000
    assert later.request.endswith("\nClarification: " + "A" * 1_000)
