"""User-facing projection of one durable Research Agent task."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import ConfigDict

from tragent.research.agent.events import Activity, TaskProgress, activity, task_progress
from tragent.research.agent.goal import complete_goal
from tragent.research.agent.models import GoalDraft, StopReason
from tragent.research.agent.state import (
    AWAITING_STATUSES,
    UNFINISHED_STATUSES,
    GraphState,
    TaskStatus,
)
from tragent.research.task_runs import RunState

# Why a task needs attention; the Web app words each one.
type TaskError = Literal["task_failed", "goal_parsing_failed", "answer_not_applied"]


class ResearchGoalView(GoalDraft):
    """The goal a task shows: its draft while it is being confirmed, then the confirmed goal."""

    # Every field is sent, so the Web app reads an unset one as null.
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    objective: str


@dataclass(frozen=True, slots=True)
class ResearchTaskView:
    """Detached task information returned by the API."""

    thread_id: str
    status: TaskStatus
    # Whether a background worker has this task queued or running right now.
    run_state: RunState | None
    can_resume: bool
    goal: ResearchGoalView | None
    missing_goal_fields: tuple[str, ...]
    defaulted_fields: tuple[str, ...]
    # None until the goal is confirmed and research begins.
    progress: TaskProgress | None
    # What the Agents have done so far, oldest first.
    activity: tuple[Activity, ...]
    stop_reason: StopReason | None
    report_exists: bool
    safe_error: TaskError | None


def can_resume(status: TaskStatus, run_state: RunState | None) -> bool:
    """Whether the user can go on with a task: it is unfinished and no worker has it."""

    return run_state is None and status in UNFINISHED_STATUSES


def build_task_view(state: GraphState, run_state: RunState | None) -> ResearchTaskView:
    """Project durable Graph State into the task information shown by the Web UI."""

    workspace = state.workspace
    result = workspace.result if workspace else None
    completed = complete_goal(state) if state.draft_goal else None
    goal = None
    if workspace is not None:
        confirmed = workspace.goal.model_dump()
        costs = confirmed.pop("costs")
        goal = ResearchGoalView(**confirmed, **costs)
    elif completed is not None:
        draft = completed.draft
        goal = ResearchGoalView(
            **draft.model_dump() | {"benchmark_symbol": draft.benchmark}, objective=state.request
        )
    safe_error: TaskError | None = None
    if state.status == "failed":
        safe_error = "task_failed" if workspace else "goal_parsing_failed"
    elif state.status in AWAITING_STATUSES and state.answer_not_applied:
        safe_error = "answer_not_applied"
    return ResearchTaskView(
        thread_id=state.thread_id,
        status=state.status,
        run_state=run_state,
        can_resume=can_resume(state.status, run_state),
        goal=goal,
        missing_goal_fields=completed.missing if completed else (),
        defaulted_fields=completed.defaulted if completed else (),
        progress=task_progress(workspace) if workspace else None,
        activity=activity(workspace) if workspace else (),
        stop_reason=result.stop_reason if result else None,
        report_exists=result is not None,
        safe_error=safe_error,
    )
