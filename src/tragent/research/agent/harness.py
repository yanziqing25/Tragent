"""Standard ``create_agent`` ReAct harness with narrow trading policies."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ModelRetryMiddleware,
    ToolCallRequest,
    dynamic_prompt,
    hook_config,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from tragent.research.agent.critic import critic_system_prompt
from tragent.research.agent.events import AgentEvent, task_progress
from tragent.research.agent.finalization import finish_stopped
from tragent.research.agent.models import (
    MAX_CRITIC_AGENT_STEPS,
    MAX_CRITIC_TOOL_CALLS,
    StopReason,
    ToolObservation,
)
from tragent.research.agent.prompt import research_system_prompt
from tragent.research.agent.tools import TOOLS, offered_tools
from tragent.research.agent.workspace import AgentName, ResearchGraphContext, ResearchWorkspace
from tragent.research.llm import TRANSIENT_MODEL_ERRORS

logger = logging.getLogger(__name__)


@dynamic_prompt
def research_prompt(request: ModelRequest[Any]) -> str:
    return research_system_prompt(ResearchWorkspace.model_validate(request.state["workspace"]))


@dynamic_prompt
def critic_prompt(request: ModelRequest[Any]) -> str:
    return critic_system_prompt(ResearchWorkspace.model_validate(request.state["workspace"]))


class TradingAgentState(AgentState):
    """The standard ReAct conversation plus the durable research workspace."""

    workspace: dict[str, object]


class RecoverableResearchError(RuntimeError):
    """Fixed safe error after model retries; the latest subgraph checkpoint can be resumed."""

    def __init__(self) -> None:
        super().__init__("The research model call failed safely.")


class TradingLoopMiddleware(AgentMiddleware[TradingAgentState, Any]):
    """Charge one Agent's budget, run one offered Tool a step, and end the loop at a handoff."""

    state_schema = TradingAgentState

    def __init__(self, *, kind: AgentName) -> None:
        super().__init__()
        self.kind = kind

    @hook_config(can_jump_to=["end"])
    def before_model(
        self,
        state: TradingAgentState,
        runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        workspace = ResearchWorkspace.model_validate(state["workspace"]).bind(runtime.context)
        if workspace.active_agent != self.kind:
            return {"jump_to": "end"}
        spent = _spent_budget(workspace)
        if spent is not None:
            finish_stopped(workspace, "budget_exhausted", spent)
            return {"workspace": workspace.model_dump(mode="json"), "jump_to": "end"}
        workspace.active_turns.agent_steps += 1
        runtime.stream_writer(
            AgentEvent(source=f"{self.kind}_agent", progress=task_progress(workspace)).model_dump(
                mode="json"
            )
        )
        return {"workspace": workspace.model_dump(mode="json")}

    @hook_config(can_jump_to=["model"])
    def after_model(
        self,
        state: TradingAgentState,
        runtime: Runtime[Any],
    ) -> dict[str, Any] | None:
        """Answer a reply without a usable Tool call, so the loop ends only at a handoff.

        A call whose arguments are not valid JSON gets its parse error back as the Tool's result;
        a reply with no call at all is asked for one. Either retry is charged as a new step.
        """
        reply = state["messages"][-1]
        if not isinstance(reply, AIMessage) or reply.tool_calls:
            return None
        answers: list[AnyMessage] = [
            _refused(
                call,
                "The arguments were not valid JSON; check every bracket and send the call again.",
            )
            for call in reply.invalid_tool_calls
        ]
        return {
            "messages": answers or [HumanMessage("Reply with exactly one Tool call.")],
            "jump_to": "model",
        }

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse],
    ) -> ModelResponse:
        """Offer the model this step's Tools only, and ask for one call."""

        offered = offered_tools(ResearchWorkspace.model_validate(request.state["workspace"]))
        try:
            return handler(
                request.override(
                    tools=[tool for tool in request.tools if tool.name in offered],
                    model_settings={"parallel_tool_calls": False},
                )
            )
        except TRANSIENT_MODEL_ERRORS as error:
            logger.warning(
                "Agent model request interrupted: agent=%s error_type=%s status_code=%s",
                self.kind,
                type(error).__name__,
                getattr(error, "status_code", None),
            )
        # Raised outside the handler so provider details never chain into the checkpoint.
        raise RecoverableResearchError()

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """Run a step's first Tool call when the step offers it: a provider may still return
        several, and a model may name one it saw earlier."""

        call = request.tool_call
        if call["id"] != request.state["messages"][-1].tool_calls[0]["id"]:
            return _refused(
                call, "Only the first Tool call of a step runs; call this Tool again next step."
            )
        workspace = ResearchWorkspace.model_validate(request.state["workspace"])
        if call["name"] not in offered_tools(workspace):
            return _refused(call, "This Tool is not offered at this step.")
        return handler(request)


def _spent_budget(workspace: ResearchWorkspace) -> StopReason | None:
    """The budget that leaves the active Agent no further step."""

    turns = workspace.active_turns
    if workspace.active_agent == "critic":
        spent = (
            turns.agent_steps >= MAX_CRITIC_AGENT_STEPS or turns.tool_calls >= MAX_CRITIC_TOOL_CALLS
        )
        return "critic_budget_exhausted" if spent else None
    if turns.tool_calls >= workspace.budget.max_tool_calls:
        return "tool_budget_exhausted"
    if turns.agent_steps >= workspace.budget.max_agent_steps:
        return "step_budget_exhausted"
    return None


def _refused(call: dict[str, Any], reason: str) -> ToolMessage:
    """A call that did not run, answered with why."""

    return ToolMessage(
        ToolObservation.rejected(reason).model_dump_json(),
        tool_call_id=call["id"],
        name=call["name"],
        status="error",
    )


def build_agent_harness(model: BaseChatModel, kind: AgentName) -> Any:
    """Compile one standard ReAct subgraph for an Agent; each step offers the Tools it may call."""

    return create_agent(
        model=model,
        tools=TOOLS,
        middleware=[
            TradingLoopMiddleware(kind=kind),
            # The one retry of a decision, which also covers a stream that drops midway, before
            # the run stops resumable.
            ModelRetryMiddleware(
                max_retries=2, retry_on=TRANSIENT_MODEL_ERRORS, on_failure="error"
            ),
            research_prompt if kind == "research" else critic_prompt,
        ],
        context_schema=ResearchGraphContext,
        name=f"{kind}_react_agent",
    )
