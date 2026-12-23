"""What each step offers the Agents, and one Tool call's arguments, bookkeeping, and events."""

from __future__ import annotations

import json
from typing import Any

import pytest
from conftest import make_goal, moving_average_parameters
from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from tragent.research.agent.models import (
    MAX_CRITIC_AGENT_STEPS,
    MAX_CRITIC_TOOL_CALLS,
    AgentBudget,
)
from tragent.research.agent.tools import (
    TOOLS,
    SubmitCriticReviewArgs,
    SubmitLockReviewArgs,
    offered_tools,
)
from tragent.research.agent.workspace import LockRound, ResearchGraphContext, ResearchWorkspace

FINGERPRINT = "a" * 64
MA = moving_average_parameters(20, 100)


def study(**work: object) -> ResearchWorkspace:
    return ResearchWorkspace(goal=make_goal(), budget=AgentBudget(), **work)


def reviewed() -> ResearchWorkspace:
    """A study whose proposal is with the Critic."""

    proposal = LockRound(round=1, selected_fingerprint=FINGERPRINT, rationale="It traded the most.")
    return study(active_agent="critic", lock_rounds=[proposal])


def call(
    workspace: ResearchWorkspace, name: str, events: list[dict] | None = None, **arguments: object
) -> Any:
    """Invoke a Tool the way ToolNode does, with the injected ToolRuntime."""

    runtime = ToolRuntime(
        state={"workspace": workspace.model_dump(mode="json")},
        context=ResearchGraphContext(
            provider=None, minute_bars=None, artifacts="research/t", retriever=None
        ),
        config={},
        stream_writer=(events if events is not None else []).append,
        tool_call_id="call-1",
        store=None,
    )
    tool = next(tool for tool in TOOLS if tool.name == name)
    arguments["tool_runtime"] = runtime
    return tool.invoke({"name": name, "args": arguments, "id": "call-1", "type": "tool_call"})


@pytest.mark.parametrize(
    ("arguments", "problem"),
    [
        ({"strategy_name": "rule", "rule": MA}, "a rule needs its rule and hypothesis"),
        ({"strategy_name": "intraday_rsi", "rule": MA}, "fixed intraday policies take no rule"),
        ({"strategy_name": "rule", "rule": {**MA, "stop": {}}, "hypothesis": "x"}, "rule.stop"),
        ({"strategy_name": "rule", "rule": {**MA, "name": " "}, "hypothesis": "x"}, "rule.name"),
        (
            {"strategy_name": "rule", "rule": {**MA, "long_exit": None}, "hypothesis": "x"},
            "the long side needs both an entry and an exit condition",
        ),
        (
            {
                "strategy_name": "rule",
                "rule": {**MA, "long_entry": {"op": "above", "args": ["close", 1]}},
                "hypothesis": "x",
            },
            "above",
        ),
    ],
)
def test_arguments_the_schema_refuses_come_back_with_the_problem(
    arguments: dict[str, object], problem: str
) -> None:
    answer = call(study(), "run_training_backtest", **arguments)

    assert isinstance(answer, ToolMessage)
    observation = json.loads(answer.content)
    assert observation["status"] == "rejected"
    assert problem in observation["summary"]


def test_a_tool_call_is_counted_journaled_and_streamed() -> None:
    events: list[dict] = []
    rationale = "It traded the most."

    result = call(
        reviewed().model_copy(update={"agent_steps": 3}),
        "submit_lock_review",
        events,
        verdict="revise",
        summary="Too few trades.",
        required_revision="Train a rule that trades more.",
    )

    updated = ResearchWorkspace.model_validate(result.update["workspace"])
    # The Critic's call counts against its own review, and hands the study back.
    (review,) = updated.lock_rounds
    assert (review.tool_calls, updated.tool_calls) == (1, 0)
    assert review.rationale == rationale
    assert updated.active_agent == "research"
    (record,) = review.journal
    assert record.tool_name == "submit_lock_review"
    assert record.arguments["required_revision"] == "Train a rule that trades more."
    (message,) = result.update["messages"]
    assert message.tool_call_id == "call-1"
    assert json.loads(message.content) == record.observation.model_dump(mode="json")
    before, after = events
    assert before["tool_name"] == after["tool_name"] == "submit_lock_review"
    assert before["source"] == after["source"] == "critic_agent"
    assert before["activity"] is None
    assert after["activity"]["text"] == "Train a rule that trades more."


def test_the_model_sees_no_runtime_argument() -> None:
    for tool in TOOLS:
        assert "tool_runtime" not in tool.tool_call_schema.model_json_schema()["properties"]


def test_the_critics_last_call_is_its_verdict() -> None:
    workspace = reviewed()
    (review,) = workspace.lock_rounds
    assert offered_tools(workspace) == ("analyze_drawdown", "submit_lock_review")

    review.tool_calls = MAX_CRITIC_TOOL_CALLS - 1
    assert offered_tools(workspace) == ("submit_lock_review",)

    review.tool_calls, review.agent_steps = 0, MAX_CRITIC_AGENT_STEPS
    assert offered_tools(workspace) == ("submit_lock_review",)


@pytest.mark.parametrize("schema", [SubmitLockReviewArgs, SubmitCriticReviewArgs])
def test_a_revision_names_its_changes_and_an_accepted_review_none(schema: type) -> None:
    assert schema(verdict="revise", summary="Incomplete.", required_revision="Do more.")
    with pytest.raises(ValidationError, match="revise requires"):
        schema(verdict="revise", summary="Incomplete.")
    with pytest.raises(ValidationError, match="nothing to revise"):
        schema(verdict="accept", summary="Complete.", required_revision="Do more.")
