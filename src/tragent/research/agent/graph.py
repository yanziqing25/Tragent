"""Durable HITL workflow containing Research and Critic ReAct Agents."""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

from tragent.research.agent.critic import critic_input_messages
from tragent.research.agent.events import AgentEvent, activity_item, task_progress
from tragent.research.agent.finalization import finalize_critic_review
from tragent.research.agent.goal import apply_goal_answer, materialize_goal, parse_goal
from tragent.research.agent.harness import build_agent_harness
from tragent.research.agent.prompt import research_input_messages
from tragent.research.agent.state import AWAITING_STATUSES, GraphState
from tragent.research.agent.strategy_study import lock_accepted_candidate
from tragent.research.agent.workspace import ResearchGraphContext, ResearchWorkspace


def build_research_graph(model: BaseChatModel) -> Any:
    """Compile the outer HITL workflow around the two standard ``create_agent`` subgraphs.

    Each Agent node runs its compiled Agent, so LangGraph knows it as the node's subgraph and
    ``get_state(subgraphs=True)`` reads the Agent's own checkpoint.
    """

    research = build_agent_harness(model, "research")
    critic = build_agent_harness(model, "critic")

    def parse_goal_node(
        state: GraphState, runtime: Runtime[ResearchGraphContext]
    ) -> dict[str, object]:
        runtime.stream_writer(AgentEvent(source="goal_parser").model_dump(mode="json"))
        return parse_goal(state, model=model).model_dump(mode="json")

    def confirm_goal_node(state: GraphState, runtime: Runtime[ResearchGraphContext]) -> Command:
        runtime.stream_writer(AgentEvent(source="workflow").model_dump(mode="json"))
        # The task view shows the draft from the state; the API resumes with an answer, a
        # reject, or the approval of a complete goal.
        response = interrupt(None)
        if "answer" in response:
            updated = apply_goal_answer(state, response["answer"], model=model)
            return Command(update=updated.model_dump(mode="json"), goto="confirm_goal")
        if response["action"] == "reject":
            return Command(update={"status": "rejected"}, goto=END)
        workspace = ResearchWorkspace(goal=materialize_goal(state), budget=state.budget)
        return Command(update=_adopted(state, workspace), goto="research_agent")

    def research_agent_node(state: GraphState, runtime: Runtime[ResearchGraphContext]) -> Command:
        """Run the Research Agent until it hands its work to the Critic or the run ends."""

        workspace = state.workspace.bind(runtime.context)
        researched = _run_agent(
            research, workspace, research_input_messages(workspace), runtime.context
        )
        return Command(
            update=_adopted(state, researched), goto=END if researched.result else "critic_agent"
        )

    def critic_agent_node(state: GraphState, runtime: Runtime[ResearchGraphContext]) -> Command:
        """Run the isolated Critic Agent and act on its verdict.

        Before the lock, research goes on: with the accepted candidate locked and tested, or to do
        more. After it, an accepted or rejected draft ends the study.
        """

        workspace = state.workspace.bind(runtime.context)
        reviewed = _run_agent(critic, workspace, critic_input_messages(workspace), runtime.context)
        if reviewed.result is None:
            verdict = reviewed.active_review.review.verdict
            if reviewed.phase == "locked" and verdict != "revise":
                finalize_critic_review(reviewed)
            elif verdict == "accept":
                lock_accepted_candidate(reviewed)
                runtime.stream_writer(
                    AgentEvent(
                        source="research_agent",
                        progress=task_progress(reviewed),
                        activity=activity_item(reviewed, reviewed.journal[-1], "research"),
                    ).model_dump(mode="json")
                )
        return Command(
            update=_adopted(state, reviewed), goto=END if reviewed.result else "research_agent"
        )

    builder = StateGraph(state_schema=GraphState, context_schema=ResearchGraphContext)
    builder.add_node("parse_goal", parse_goal_node)
    builder.add_node(
        "confirm_goal", confirm_goal_node, destinations=("confirm_goal", "research_agent", END)
    )
    builder.add_node("research_agent", research_agent_node, destinations=("critic_agent", END))
    builder.add_node("critic_agent", critic_agent_node, destinations=("research_agent", END))
    builder.add_edge(START, "parse_goal")
    builder.add_conditional_edges("parse_goal", _route_after_parse)
    return builder.compile(name="durable_research_critic_agents")


def _route_after_parse(state: GraphState) -> Literal["confirm_goal", "__end__"]:
    return "confirm_goal" if state.status in AWAITING_STATUSES else END


def _adopted(state: GraphState, workspace: ResearchWorkspace) -> dict[str, object]:
    """The update a run of research makes: its workspace and the task status that follows."""

    return state.with_workspace(workspace).model_dump(mode="json", include={"workspace", "status"})


def _run_agent(
    agent: Any,
    workspace: ResearchWorkspace,
    messages: list[BaseMessage],
    context: ResearchGraphContext,
) -> ResearchWorkspace:
    """One Agent's turn, in a conversation of its own; it runs under the node's own config."""

    output = agent.invoke({"messages": messages, "workspace": workspace.model_dump(mode="json")})
    return ResearchWorkspace.model_validate(output["workspace"]).bind(context)
