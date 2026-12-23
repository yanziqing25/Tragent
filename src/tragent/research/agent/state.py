"""The validated Pydantic State checkpointed by the outer Research workflow."""

from __future__ import annotations

from datetime import date
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

from tragent.quant.models import BacktestCosts
from tragent.research.agent.models import AgentBudget, GoalDraft, ResearchStatus
from tragent.research.agent.workspace import ResearchWorkspace

type TaskStatus = Literal[
    "awaiting_clarification", "awaiting_confirmation", "running", ResearchStatus, "rejected"
]
# A task waits on the user at its goal, and never runs again once it has a result or was rejected.
AWAITING_STATUSES = frozenset({"awaiting_clarification", "awaiting_confirmation"})
UNFINISHED_STATUSES = AWAITING_STATUSES | {"running"}
TERMINAL_STATUSES = frozenset(get_args(ResearchStatus)) | {"rejected"}


class GraphState(BaseModel):
    """One task: the request, its HITL goal, and the confirmed research workspace."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str
    user_id: int
    request: str
    reference_date: date
    status: TaskStatus
    cost_defaults: BacktestCosts
    budget: AgentBudget
    # What the user has stated of the goal; ``complete_goal`` adds the defaults.
    draft_goal: GoalDraft | None = None
    # Whether the user's last answer changed nothing because the model could not apply it.
    answer_not_applied: bool = False
    workspace: ResearchWorkspace | None = None

    def with_workspace(self, workspace: ResearchWorkspace) -> GraphState:
        """Adopt an Agent's workspace; its terminal result decides the task status."""

        status = "running" if workspace.result is None else workspace.result.status
        return self.model_copy(update={"workspace": workspace, "status": status})
