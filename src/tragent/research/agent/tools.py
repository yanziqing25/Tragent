"""LangChain Tools that run deterministic research operations against the durable workspace."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self

from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.types import Command
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from tragent.quant.models import INTRADAY_RSI_STRATEGIES, RuleConfig, StrategyName
from tragent.research.agent import critic, draft, strategy_study
from tragent.research.agent.events import AgentEvent, activity_item, task_progress
from tragent.research.agent.models import (
    MAX_CRITIC_AGENT_STEPS,
    MAX_CRITIC_TOOL_CALLS,
    CriticVerdict,
    Fingerprint,
    LockVerdict,
    LongText,
    ResearchOutcome,
    ToolObservation,
)
from tragent.research.agent.workspace import ResearchWorkspace, ToolCallRecord

type ContextQuery = Annotated[str, StringConstraints(min_length=2, max_length=300)]


class _ToolArgs(BaseModel):
    """Strict JSON-facing base schema shared by all Research Tools."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    # Injected by ToolNode; LangChain hides it from the schema the model sees.
    tool_runtime: ToolRuntime = Field(default=None, exclude=True)


class NoArgs(_ToolArgs):
    """Input for Tools whose scope comes entirely from the confirmed goal."""


class RunTrainingBacktestArgs(_ToolArgs):
    """One strategy to evaluate on the training bars."""

    strategy_name: StrategyName
    rule: RuleConfig | None = None
    hypothesis: LongText | None = None

    @model_validator(mode="after")
    def a_rule_states_its_hypothesis(self) -> Self:
        fixed = self.strategy_name in INTRADAY_RSI_STRATEGIES
        if fixed and (self.rule is not None or self.hypothesis is not None):
            raise ValueError("fixed intraday policies take no rule or hypothesis")
        if not fixed and (self.rule is None or self.hypothesis is None):
            raise ValueError("a rule needs its rule and hypothesis")
        return self


class ProposeCandidateArgs(_ToolArgs):
    """The trained candidate proposed for the round's test, and why."""

    selected_fingerprint: Fingerprint
    rationale: Annotated[
        LongText,
        Field(description="Why the training evidence favors it, and what the study tried."),
    ]


class StudyExpressionArgs(_ToolArgs):
    """A number or a condition to describe on the training bars."""

    expression: dict[str, Any] | str = Field(
        description='A field name, or {"op": ..., "args": [...], "window": n}.'
    )
    forward_bars: Annotated[int, Field(ge=1, le=60)] = Field(
        default=5,
        description="For a condition, the bars from its start over which to measure the return.",
    )


class AnalyzeDrawdownArgs(_ToolArgs):
    """The result whose deepest fall to look into."""

    result: Fingerprint | Literal["walk_forward"] = Field(
        description="A candidate's fingerprint, for its training result, or walk_forward."
    )


class SearchMarketContextArgs(_ToolArgs):
    """One query for each kind of source."""

    official: ContextQuery = Field(description="For the company's SEC filings.")
    news: ContextQuery = Field(description="For news and analysts' reports.")
    community: ContextQuery = Field(description="For investors' posts.")


class SubmitResearchDraftArgs(_ToolArgs):
    """Submit one frozen Research conclusion and its market-context assessment for review."""

    outcome: ResearchOutcome
    conclusion: LongText = Field(
        description="The answer to the goal and the figures that decide it, in at most 200 words."
    )
    limitations: tuple[LongText, ...] = ()
    market_context_summary: LongText = Field(
        description="What the external evidence says and which sources had none, citing each "
        "item used by its id in square brackets."
    )


class SubmitCriticReviewArgs(_ToolArgs):
    """Submit one Critic verdict."""

    verdict: CriticVerdict
    summary: LongText = Field(description="The main reason, in one or two sentences.")
    issues: tuple[LongText, ...] = Field(
        default=(), description="Each distinct problem, in one or two sentences."
    )
    required_revision: (
        Annotated[LongText, Field(description="The changes a revise verdict asks for.")] | None
    ) = None

    @model_validator(mode="after")
    def the_changes_fit_the_verdict(self) -> Self:
        if self.verdict == "revise" and self.required_revision is None:
            raise ValueError("revise requires required_revision")
        if self.verdict == "accept" and self.required_revision is not None:
            raise ValueError("accept leaves nothing to revise")
        return self


class SubmitLockReviewArgs(SubmitCriticReviewArgs):
    """Lock the proposed candidate, or ask for the research that would settle what is missing."""

    verdict: LockVerdict


def offered_tools(workspace: ResearchWorkspace) -> tuple[str, ...]:
    """The names of the Tools the active Agent may call at this step."""

    training = workspace.phase == "researching"
    if workspace.active_agent == "critic":
        review = workspace.active_review
        submit = "submit_lock_review" if training else "submit_critic_review"
        # The last call its budget allows is the verdict.
        last = (
            review.tool_calls >= MAX_CRITIC_TOOL_CALLS - 1
            or review.agent_steps >= MAX_CRITIC_AGENT_STEPS
        )
        return (submit,) if last else ("analyze_drawdown", submit)
    if training:
        if not workspace.test_windows:
            return ("get_market_data",)
        # A round's training bars never change, so neither do the asset's statistics over them.
        described = any(
            call.observation.identifiers["round"] == str(workspace.round)
            for call in workspace.completed_calls("calculate_asset_statistics")
        )
        # A round that spent its share of the training budget has only its lock left.
        spent = len(workspace.candidates) >= workspace.training_backtests_allowed
        return (
            *(() if described else ("calculate_asset_statistics",)),
            "study_expression",
            *(() if spent else ("run_training_backtest",)),
            "analyze_drawdown",
            "propose_candidate",
        )
    if workspace.critic_rounds:
        # A revision rests on the frozen evidence.
        return ("analyze_drawdown", "submit_research_draft")
    return (
        "analyze_drawdown",
        *(("search_market_context",) if len(workspace.context_searches) < 2 else ()),
        *(("submit_research_draft",) if workspace.context_searches else ()),
    )


def _make_tool(
    *,
    name: str,
    description: str,
    args_schema: type[BaseModel],
    operation: Callable[..., ToolObservation],
) -> StructuredTool:
    """Create one Tool that counts, journals, and checkpoints its own Action."""

    def invalid_arguments(error: ValidationError) -> str:
        problems = "; ".join(
            f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in error.errors()
        )
        return ToolObservation.rejected(
            f"Arguments did not match the declared Tool schema: {problems}"
        ).model_dump_json()

    def invoke_operation(tool_runtime: ToolRuntime, **arguments: Any) -> Command:
        workspace = ResearchWorkspace.model_validate(tool_runtime.state["workspace"]).bind(
            tool_runtime.context
        )
        # The operation may hand the turn to the other Agent.
        agent, turns = workspace.active_agent, workspace.active_turns
        turns.tool_calls += 1

        def publish(**fields: object) -> None:
            event = AgentEvent(
                source=f"{agent}_agent",
                tool_name=name,
                progress=task_progress(workspace),
                **fields,
            )
            tool_runtime.stream_writer(event.model_dump(mode="json"))

        publish()
        observation = operation(workspace, **arguments)
        record = ToolCallRecord(
            at=datetime.now(UTC),
            step=turns.agent_steps,
            tool_name=name,
            arguments=arguments,
            observation=observation,
        )
        turns.journal.append(record)
        publish(activity=activity_item(workspace, record, agent))
        return Command(
            update={
                "workspace": workspace.model_dump(mode="json"),
                "messages": [
                    ToolMessage(
                        observation.model_dump_json(), tool_call_id=tool_runtime.tool_call_id
                    )
                ],
            }
        )

    return StructuredTool.from_function(
        func=invoke_operation,
        name=name,
        description=description,
        args_schema=args_schema,
        infer_schema=False,
        handle_validation_error=invalid_arguments,
    )


# Every Tool of both Agents; each step offers those ``offered_tools`` names.
TOOLS = (
    _make_tool(
        name="get_market_data",
        description="Load the confirmed asset and benchmark data into the workspace.",
        args_schema=NoArgs,
        operation=strategy_study.get_market_data,
    ),
    _make_tool(
        name="calculate_asset_statistics",
        description="Describe holding the asset over the current training bars.",
        args_schema=NoArgs,
        operation=strategy_study.calculate_asset_statistics,
    ),
    _make_tool(
        name="study_expression",
        description=(
            "Describe a number or a condition on the training bars: a number's distribution, or "
            "how often a condition starts and the return after it starts."
        ),
        args_schema=StudyExpressionArgs,
        operation=strategy_study.study_expression,
    ),
    _make_tool(
        name="run_training_backtest",
        description=(
            "Backtest one strategy on the training bars: a rule with the hypothesis it tests, or "
            "a fixed policy, which takes neither."
        ),
        args_schema=RunTrainingBacktestArgs,
        operation=strategy_study.run_training_backtest,
    ),
    _make_tool(
        name="propose_candidate",
        description=(
            "Propose one candidate from tested_candidates for the Critic's review before the "
            "round's test."
        ),
        args_schema=ProposeCandidateArgs,
        operation=strategy_study.propose_candidate,
    ),
    _make_tool(
        name="analyze_drawdown",
        description=(
            "Date the deepest fall of a candidate's training result or of the walk-forward, and "
            "count the bars until it recovered."
        ),
        args_schema=AnalyzeDrawdownArgs,
        operation=strategy_study.analyze_drawdown,
    ),
    _make_tool(
        name="search_market_context",
        description=(
            "Search what filings, news and community posts say about the company. Each source ranks "
            "its own items on the symbol by the query for its kind. A second search may ask what "
            "the first left open."
        ),
        args_schema=SearchMarketContextArgs,
        operation=draft.search_market_context,
    ),
    _make_tool(
        name="submit_research_draft",
        description="Submit the study's draft, or its revision, for the Critic's review.",
        args_schema=SubmitResearchDraftArgs,
        operation=draft.submit_research_draft,
    ),
    _make_tool(
        name="submit_lock_review",
        description="Submit the verdict on the proposed candidate.",
        args_schema=SubmitLockReviewArgs,
        operation=critic.submit_lock_review,
    ),
    _make_tool(
        name="submit_critic_review",
        description="Submit the verdict on the draft.",
        args_schema=SubmitCriticReviewArgs,
        operation=critic.submit_critic_review,
    ),
)
