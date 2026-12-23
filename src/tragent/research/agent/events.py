"""Progress events streamed from the durable Agent workflow, for the task page."""

from datetime import datetime
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

from tragent.quant.models import StrategyName
from tragent.quant.rules import Expression
from tragent.research.agent.models import Metrics
from tragent.research.agent.workspace import AgentName, ResearchWorkspace, ToolCallRecord

type StudyStep = Literal["market_data", "round_1", "round_2", "round_3", "context", "draft"]
_STEPS: tuple[StudyStep, ...] = get_args(StudyStep.__value__)


class TaskProgress(BaseModel):
    """Where a confirmed study stands, in the steps the task page shows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    active_agent: AgentName | None
    critic_round: int
    # The round whose training bars the study reads; a round is complete once its test is.
    round: int
    # Each tested round's return on its test window.
    round_returns: tuple[float, ...]
    completed_steps: tuple[StudyStep, ...]
    # Strategies evaluated on the training data so far.
    tested: int
    # Proposals the Critic sent back for more research, and its latest request while research
    # goes on before the lock.
    sent_back: int
    lock_request: str | None


class Activity(BaseModel):
    """One completed Tool call, which the task page words from its Tool and fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    at: datetime
    agent: AgentName
    tool_name: str
    # The strategy the call concerns, and its rule's name when it has one.
    strategy_name: StrategyName | None
    rule_name: str | None
    # The expression a study looked at.
    expression: Expression | None
    # The model's own words: a strategy's hypothesis, a proposal's rationale, or the Critic's
    # request or summary.
    text: str | None
    identifiers: dict[str, str]
    metrics: Metrics


class AgentEvent(BaseModel):
    """One step of Agent work: the page names it from its source and Tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["goal_parser", "workflow", "research_agent", "critic_agent"]
    tool_name: str | None = None
    progress: TaskProgress | None = None
    # The call that just finished, for the page to add to its list.
    activity: Activity | None = None


def activity_item(
    workspace: ResearchWorkspace, record: ToolCallRecord, agent: AgentName
) -> Activity | None:
    """The page's entry for a call that succeeded; a rejected or failed call is left out."""

    observation = record.observation
    if observation.status != "success":
        return None
    arguments = record.arguments
    candidate = workspace.candidate(observation.identifiers.get("fingerprint"))
    if record.tool_name == "run_training_backtest":
        text = arguments.get("hypothesis")
    elif record.tool_name == "propose_candidate":
        text = arguments["rationale"]
    elif record.tool_name in ("submit_lock_review", "submit_critic_review"):
        text = arguments.get("required_revision") or arguments["summary"]
    else:
        text = None
    return Activity(
        at=record.at,
        agent=agent,
        tool_name=record.tool_name,
        strategy_name=candidate.strategy_name if candidate else None,
        rule_name=candidate.parameters.get("name") if candidate else None,
        expression=arguments.get("expression"),
        text=text,
        identifiers=observation.identifiers,
        metrics=observation.metrics,
    )


def activity(workspace: ResearchWorkspace) -> tuple[Activity, ...]:
    """Every call that succeeded, Research and Critic, in the order they finished."""

    records = [(record, "research") for record in workspace.journal] + [
        (record, "critic")
        for review in (*workspace.lock_rounds, *workspace.critic_rounds)
        for record in review.journal
    ]
    items = (activity_item(workspace, record, agent) for record, agent in records)
    return tuple(sorted((item for item in items if item), key=lambda item: item.at))


def task_progress(workspace: ResearchWorkspace) -> TaskProgress:
    researching = workspace.phase == "researching" and workspace.active_agent == "research"
    # The Critic's requests in the current round.
    sent_back = [
        item.review
        for item in workspace.lock_rounds
        if item.round == workspace.round and item.review and item.review.verdict == "revise"
    ]
    tested = len(workspace.round_locks)
    done = {
        "market_data": bool(workspace.test_windows),
        "round_1": tested >= 1,
        "round_2": tested >= 2,
        "round_3": tested >= 3,
        "context": bool(workspace.context_searches),
        "draft": bool(workspace.critic_rounds),
    }
    return TaskProgress(
        active_agent=workspace.active_agent,
        critic_round=len(workspace.critic_rounds),
        round=workspace.round,
        round_returns=tuple(lock.test.metrics.total_return for lock in workspace.round_locks),
        completed_steps=tuple(step for step in _STEPS if done[step]),
        tested=len(workspace.candidates),
        sent_back=len(sent_back),
        lock_request=sent_back[-1].required_revision if sent_back and researching else None,
    )
