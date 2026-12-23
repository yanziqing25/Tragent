"""The durable research workflow: its goal decision, both Agents' loops, and its recovery."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date
from types import SimpleNamespace

import httpx2
import pytest
from conftest import artifact_names
from fake_agents import (
    GOAL,
    AgentModel,
    DailyBars,
    GoalModel,
    Policy,
    Turn,
    accept,
    study,
    train,
)
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langsmith import tracing_context

from tragent.quant.backtest import DAILY_ROUNDS
from tragent.quant.models import BacktestCosts
from tragent.research.agent.critic import final_review_rules, lock_review_rules
from tragent.research.agent.events import AgentEvent
from tragent.research.agent.graph import build_research_graph
from tragent.research.agent.harness import RecoverableResearchError
from tragent.research.agent.models import MAX_CRITIC_TOOL_CALLS, AgentBudget
from tragent.research.agent.prompt import research_rules
from tragent.research.agent.state import GraphState
from tragent.research.reporting import load_report

# What one study journals: each round's lock is a proposal the Critic accepts, then its test.
STUDY = [
    "get_market_data",
    "run_training_backtest",
    *("propose_candidate", "test_locked_candidate") * DAILY_ROUNDS,
    "search_market_context",
    "submit_research_draft",
]


@pytest.fixture(autouse=True)
def no_tracing() -> Iterator[None]:
    with tracing_context(enabled=False):
        yield


@pytest.fixture(autouse=True)
def backoffs(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The waits between model retries, recorded instead of slept."""

    waits: list[float] = []
    clock = SimpleNamespace(sleep=waits.append)
    monkeypatch.setattr("langchain.agents.middleware.model_retry.time", clock)
    monkeypatch.setattr("tenacity.nap.time", clock)
    return waits


class Task:
    """One task's workflow, advanced from pause to pause as the service does."""

    def __init__(
        self,
        model: GoalModel,
        *,
        provider: DailyBars | None = None,
        saver: InMemorySaver | None = None,
    ) -> None:
        self.provider = provider or DailyBars()
        self.saver = saver or InMemorySaver()
        self.graph = build_research_graph(model).copy({"checkpointer": self.saver})
        self.config = {"configurable": {"thread_id": "t"}}

    def run(self, value: object) -> list[AgentEvent]:
        """Advance the task to its next pause, and return what it streamed."""

        parts = self.graph.stream(
            value,
            self.config,
            context={
                "provider": self.provider,
                "minute_bars": None,
                "artifacts": "research/t",
                "retriever": SimpleNamespace(search=lambda *_study: {}),
            },
            durability="sync",
            stream_mode="custom",
            version="v2",
            subgraphs=True,
        )
        return [AgentEvent.model_validate(part["data"]) for part in parts]

    def start(self, budget: AgentBudget | None = None) -> None:
        state = GraphState(
            thread_id="t",
            user_id=1,
            request="Research AAPL.",
            reference_date=date(2024, 1, 30),
            status="running",
            cost_defaults=BacktestCosts(5, 5),
            budget=budget or AgentBudget(),
        )
        self.run(state.model_dump(mode="json"))

    def approve(self) -> list[AgentEvent]:
        return self.run(Command(resume={"action": "approve"}))

    @property
    def state(self) -> GraphState:
        return GraphState.model_validate(self.graph.get_state(self.config).values)

    @property
    def next(self) -> tuple[str, ...]:
        return self.graph.get_state(self.config).next


def revise(turn: Turn) -> tuple[str, dict[str, object]]:
    return turn.tools[-1], {
        "verdict": "revise",
        "summary": "The evidence is incomplete.",
        "required_revision": "Fill the gap.",
    }


def started(
    research: Policy = study,
    critic: Policy = accept,
    *,
    provider: DailyBars | None = None,
    budget: AgentBudget | None = None,
) -> tuple[Task, AgentModel]:
    """A task whose goal waits for its approval."""

    model = AgentModel(GOAL, research=research, critic=critic)
    task = Task(model, provider=provider)
    task.start(budget)
    return task, model


def journal(task: Task) -> list[str]:
    return [record.tool_name for record in task.state.workspace.journal]


def test_nothing_is_researched_before_the_user_approves_the_goal() -> None:
    task = Task(GoalModel(GOAL, {"symbol": "MSFT"}))

    task.start()
    assert task.next == ("confirm_goal",)
    assert task.state.status == "awaiting_confirmation"

    task.run(Command(resume={"answer": "Use MSFT instead."}))
    assert task.next == ("confirm_goal",)
    assert task.state.draft_goal.symbol == "MSFT"
    assert task.state.request.endswith("Use MSFT instead.")
    assert task.state.reference_date == date(2024, 1, 30)

    task.run(Command(resume={"action": "reject"}))
    assert task.next == ()
    assert task.state.status == "rejected" and task.state.workspace is None
    assert task.provider.calls == [] and artifact_names("research/t") == set()


def test_a_goal_the_model_cannot_read_ends_the_task() -> None:
    task = Task(GoalModel("", "", ""))

    task.start()

    assert task.next == ()
    assert task.state.status == "failed" and task.state.workspace is None


def test_a_study_runs_from_its_goal_to_its_report() -> None:
    task, model = started()

    events = task.approve()

    assert task.next == ()
    state = task.state
    assert state.status == "selected"
    assert journal(task) == STUDY
    assert task.provider.calls == ["AAPL", "SPY"]
    assert artifact_names("research/t") == {"market_data.parquet", "report.json"}
    report = load_report("research/t")
    assert report.selected_candidate_id == state.workspace.locked_fingerprint
    assert [item.review.verdict for item in report.lock_reviews] == ["accept"] * DAILY_ROUNDS
    assert [review.verdict for review in report.critic_reviews] == ["accept"]

    # The page follows both Agents, and lists each call that succeeded once.
    assert {event.source for event in events} == {"workflow", "research_agent", "critic_agent"}
    listed = [event.activity.tool_name for event in events if event.activity]
    assert [name for name in listed if name in STUDY] == STUDY
    final = events[-1].progress
    assert final.completed_steps == (
        "market_data",
        "round_1",
        "round_2",
        "round_3",
        "context",
        "draft",
    )
    assert (final.tested, len(final.round_returns)) == (1, DAILY_ROUNDS)


def test_each_agent_reads_its_own_rules_and_no_test_before_its_lock() -> None:
    task, model = started()

    task.approve()

    goal = task.state.workspace.goal
    research, critic = model.turns["research"], model.turns["critic"]
    for turn in research:
        assert turn.rules == research_rules(goal, training=turn.state["phase"] == "researching")
    *lock_reviews, final_review = critic
    for tested, turn in enumerate(lock_reviews):
        assert turn.rules == lock_review_rules(goal)
        packet = turn.opening["critic_review_packet"]
        assert len(packet["round_locks"]) == tested
        assert "out_of_sample_metrics" not in json.dumps(packet)
    assert final_review.rules == final_review_rules(goal)
    walk_forward = final_review.opening["critic_review_packet"]["walk_forward"]
    assert walk_forward["out_of_sample_metrics"]["total_return"] == pytest.approx(
        task.state.workspace.walk_forward.metrics.total_return
    )


def test_a_proposal_sent_back_is_researched_further_before_the_lock() -> None:
    def research(turn: Turn) -> tuple[str, dict[str, object]]:
        sent_back = turn.opening.get("lock_review", {}).get("verdict") == "revise"
        if sent_back and len(turn.state["tested_candidates"]) == 1:
            return train(2, 4)
        # Look at the asset once the data is loaded.
        if len(turn.results) == 1 and not turn.state["tested_candidates"]:
            return "calculate_asset_statistics", {}
        return study(turn)

    def critic(turn: Turn) -> tuple[str, dict[str, object]]:
        packet = turn.opening["critic_review_packet"]
        first = packet.get("lock_round") == 1 and packet["round"] == 1
        return (revise if first else accept)(turn)

    task, model = started(research, critic)
    task.approve()

    workspace = task.state.workspace
    assert [(item.round, item.review.verdict) for item in workspace.lock_rounds] == [
        (1, "revise"),
        (1, "accept"),
        (2, "accept"),
        (3, "accept"),
    ]
    second = workspace.candidates[1].fingerprint
    assert [lock.fingerprint for lock in workspace.round_locks] == [second] * DAILY_ROUNDS
    # Research reopens with the Critic's request and what it had looked at.
    reopened = next(
        turn.opening for turn in model.turns["research"] if "lock_review" in turn.opening
    )
    assert reopened["lock_review"]["required_revision"] == "Fill the gap."
    (statistics,) = reopened["sample_in_asset_statistics"]
    assert (statistics["round"], statistics["metrics"]["observations"]) == ("1", 12)


def test_a_revised_draft_rests_on_the_frozen_evidence() -> None:
    def critic(turn: Turn) -> tuple[str, dict[str, object]]:
        first = turn.opening["critic_review_packet"].get("review_round") == 1
        return (revise if first else accept)(turn)

    task, model = started(critic=critic)
    task.approve()

    assert task.state.status == "selected"
    assert journal(task) == [*STUDY, "submit_research_draft"]
    revision = model.turns["research"][-1]
    assert revision.tools == ("analyze_drawdown", "submit_research_draft")
    assert revision.opening["critic_revision"]["required_revision"] == "Fill the gap."
    assert revision.opening["submitted_draft"]["outcome"] == "selected"
    second = model.turns["critic"][-1].opening["critic_review_packet"]
    assert [review["verdict"] for review in second["previous_critic_reviews"]] == ["revise"]


def test_a_step_runs_one_call_and_answers_the_rest() -> None:
    def research(turn: Turn) -> object:
        # A provider may ignore parallel_tool_calls=False.
        if "get_market_data" in turn.tools:
            names = ("get_market_data", "calculate_asset_statistics")
            return AIMessage(
                "", tool_calls=[{"name": name, "args": {}, "id": name} for name in names]
            )
        return study(turn)

    task, model = started(research)
    task.approve()

    assert journal(task) == STUDY
    loaded, skipped = model.turns["research"][1].results
    assert (loaded["status"], skipped["status"]) == ("success", "rejected")
    assert "next step" in skipped["summary"]


def test_a_call_of_a_tool_the_step_does_not_offer_is_refused() -> None:
    def research(turn: Turn) -> object:
        # A model may name a Tool it knows from its rules or saw in another phase.
        early = "get_market_data" in turn.tools and not turn.results
        return ("submit_critic_review", accept(turn)[1]) if early else study(turn)

    task, model = started(research)
    task.approve()

    assert journal(task) == STUDY
    (refused,) = model.turns["research"][1].results
    assert refused["status"] == "rejected" and "not offered" in refused["summary"]


def test_a_reply_without_a_usable_call_is_answered_and_the_loop_goes_on() -> None:
    broken = {"id": "broken", "name": "study_expression", "args": '{"expression": [', "error": None}
    replies = [
        AIMessage("", invalid_tool_calls=[{**broken, "type": "invalid_tool_call"}]),
        AIMessage("Let me think about the rule first."),
    ]

    def research(turn: Turn) -> object:
        return replies.pop(0) if replies else study(turn)

    task, model = started(research)
    task.approve()

    workspace = task.state.workspace
    assert journal(task) == STUDY
    _, after_broken, after_prose, *_ = model.turns["research"]
    assert "valid JSON" in after_broken.results[-1]["summary"]
    assert after_prose.messages[-1] == HumanMessage(
        "Reply with exactly one Tool call.", id=after_prose.messages[-1].id
    )
    # Each retry is a step of its own; the tests the workflow runs are none.
    assert workspace.agent_steps == len(STUDY) - DAILY_ROUNDS + 2
    assert workspace.tool_calls == len(STUDY) - DAILY_ROUNDS


@pytest.mark.parametrize(
    "error",
    # A refused connection, and a streamed reply whose connection closes before it ends.
    [httpx2.ConnectError, httpx2.RemoteProtocolError],
)
def test_a_lost_model_connection_is_retried_within_its_decision(
    error: type[Exception], backoffs: list[float]
) -> None:
    failed: set[str] = set()

    def once(name: str, policy: Policy) -> Policy:
        def decide(turn: Turn) -> object:
            if name not in failed:
                failed.add(name)
                raise error("unsafe-provider-detail")
            return policy(turn)

        return decide

    task, _ = started(once("research", study), once("critic", accept))
    task.approve()

    assert task.state.status == "selected"
    assert journal(task) == STUDY
    assert task.state.workspace.agent_steps == len(STUDY) - DAILY_ROUNDS
    assert task.state.workspace.lock_rounds[0].agent_steps == 1
    assert len(backoffs) == 2


def test_a_model_that_stays_down_stops_the_run_where_a_resume_goes_on(
    backoffs: list[float],
) -> None:
    def down_after_the_locks(turn: Turn) -> tuple[str, dict[str, object]]:
        if turn.state["phase"] == "locked":
            raise httpx2.ConnectError("unsafe-provider-detail")
        return study(turn)

    task, _ = started(down_after_the_locks)

    with pytest.raises(RecoverableResearchError) as stopped:
        task.approve()

    assert stopped.value.__context__ is None
    assert len(backoffs) == 2
    assert task.next == ("research_agent",)
    assert "unsafe-provider-detail" not in repr(task.saver.get_tuple(task.config))
    locked = task.state.workspace
    assert (locked.phase, locked.result) == ("locked", None)

    # A new process compiles the workflow again over the same checkpoints.
    model = AgentModel(GOAL, research=study, critic=accept)
    resumed = Task(model, saver=task.saver)
    resumed.run(None)

    assert resumed.state.status == "selected"
    assert resumed.provider.calls == []
    assert resumed.state.workspace.round_locks == locked.round_locks
    assert resumed.state.workspace.agent_steps == len(STUDY) - DAILY_ROUNDS
    assert journal(resumed) == STUDY


def test_an_interrupted_tool_runs_again_without_another_decision() -> None:
    task, model = started(provider=DailyBars(RuntimeError("the worker stopped")))

    with pytest.raises(RuntimeError, match="the worker stopped"):
        task.approve()
    assert task.next == ("research_agent",)
    assert len(model.turns["research"]) == 1

    task.run(None)

    assert task.state.status == "selected"
    assert journal(task) == STUDY
    assert sum("get_market_data" in turn.tools for turn in model.turns["research"]) == 1


@pytest.mark.parametrize(
    ("budget", "stop_reason"),
    [
        (AgentBudget(max_tool_calls=2), "tool_budget_exhausted"),
        (AgentBudget(max_agent_steps=2), "step_budget_exhausted"),
    ],
)
def test_a_spent_budget_ends_the_study_with_what_it_reached(
    budget: AgentBudget, stop_reason: str
) -> None:
    task, _ = started(budget=budget)

    task.approve()

    assert task.next == ()
    assert journal(task) == STUDY[:2]
    result = task.state.workspace.result
    assert (result.status, result.stop_reason) == ("budget_exhausted", stop_reason)
    assert len(load_report("research/t").candidates) == 1


def test_a_critic_that_never_reaches_a_verdict_ends_the_study() -> None:
    def undecided(turn: Turn) -> tuple[str, dict[str, object]]:
        if len(turn.tools) > 1:
            return "analyze_drawdown", {"result": "walk_forward"}
        # Its last call may only be the verdict, and this one asks for nothing.
        return turn.tools[0], {"verdict": "revise", "summary": "Not yet."}

    task, model = started(critic=undecided)
    task.approve()

    assert task.state.workspace.result.stop_reason == "critic_budget_exhausted"
    (review,) = task.state.workspace.lock_rounds
    assert review.review is None and review.tool_calls <= MAX_CRITIC_TOOL_CALLS
