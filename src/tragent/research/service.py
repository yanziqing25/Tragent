"""Application commands for durable Research Agent tasks run by background workers."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import datetime
from functools import cache, partial
from http import HTTPStatus
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.base import SearchItem
from langgraph.store.postgres import PostgresStore
from langgraph.types import Command, StateSnapshot
from langsmith import Client, tracing_context
from pydantic import BaseModel, ConfigDict
from redis import Redis

from tragent import accounts, gateway
from tragent.config import Settings
from tragent.db import DatabasePool
from tragent.notices import Refused, notice
from tragent.quant.bar_cache import CachedMinuteBars, CachedProvider
from tragent.quant.market_data import AlpacaMinuteBars, MinuteBarsProvider, download_minutes
from tragent.quant.models import BacktestCosts
from tragent.quant.sessions import latest_completed_us_market_session
from tragent.research import task_runs
from tragent.research.agent.events import AgentEvent
from tragent.research.agent.graph import build_research_graph
from tragent.research.agent.harness import RecoverableResearchError
from tragent.research.agent.models import AgentBudget
from tragent.research.agent.retrieval import MarketContextRetriever
from tragent.research.agent.state import (
    AWAITING_STATUSES,
    TERMINAL_STATUSES,
    UNFINISHED_STATUSES,
    GraphState,
    TaskStatus,
)
from tragent.research.agent.workspace import ResearchGraphContext, ResearchWorkspace
from tragent.research.llm import build_llm
from tragent.research.reporting import ResearchReportView, load_report
from tragent.research.task_runs import RunState
from tragent.research.task_view import ResearchTaskView, build_task_view, can_resume

# Hands one run to the background queue: thread ID, owner, and an optional HITL resume value.
type Enqueue = Callable[[str, int, dict[str, str] | None], None]
logger = logging.getLogger(__name__)

_TASK_SUMMARY_NAMESPACE = "research_tasks"
# More unfinished tasks than this per status stay reachable through the paged history.
_UNFINISHED_LIMIT = 100
_TRY_TASK_LOCK = "SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS acquired"
_UNLOCK_TASK = "SELECT pg_advisory_unlock(hashtextextended(%s, 0))"


class ResearchTaskSummary(BaseModel):
    """A task's history row, stored apart from its Graph State and ordered by update."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    thread_id: str
    # A one-line preview of the original request.
    request_summary: str
    status: TaskStatus
    updated_at: datetime
    can_resume: bool
    # Whether a worker holds the task now; the stored status catches up when its run ends.
    run_state: RunState | None
    # Once the study is tested out of sample: its return, and holding its symbol over the same bars.
    symbol: str | None = None
    test_return: float | None = None
    hold_return: float | None = None


def start_research(
    request: str,
    *,
    user_id: int,
    settings: Settings,
    pool: DatabasePool,
    redis: Redis,
    enqueue: Enqueue,
) -> ResearchTaskView:
    """Checkpoint a new task and queue its Goal Parser run."""

    thread_id = str(uuid4())
    state = GraphState(
        thread_id=thread_id,
        user_id=user_id,
        request=request,
        reference_date=latest_completed_us_market_session(),
        status="running",
        cost_defaults=BacktestCosts(
            transaction_cost_bps=settings.default_transaction_cost_bps,
            slippage_bps=settings.default_slippage_bps,
        ),
        budget=AgentBudget(),
    )
    # The user's slot comes first, so a full quota creates nothing.
    with _claimed(redis, thread_id, user_id=user_id, settings=settings):
        # Persist the task before any model call so it is visible while it waits in the queue.
        _graph(settings, pool).invoke(
            state.model_dump(mode="json"),
            _graph_config(thread_id),
            interrupt_before=["parse_goal"],
            durability="sync",
        )
        _save_task_summary(pool, state)
        enqueue(thread_id, user_id, None)
    return build_task_view(state, task_runs.run_state(redis, thread_id))


def resume_research(
    thread_id: str,
    *,
    user_id: int,
    settings: Settings,
    pool: DatabasePool,
    redis: Redis,
    enqueue: Enqueue,
    action: str | None,
    answer: str | None,
) -> ResearchTaskView:
    """Validate a HITL decision or continuation and queue the run that applies it."""

    state = _read_state(thread_id, user_id=user_id, settings=settings, pool=pool)
    resume = _resume_value(state, action=action, answer=answer)
    if (
        resume == {"action": "approve"}
        and state.draft_goal.bar_interval == "1m"
        and _minute_bars(user_id, settings, pool) is None
    ):
        raise Refused(HTTPStatus.CONFLICT, notice("minute_bars_need_ibkr"))
    if state.status not in TERMINAL_STATUSES:
        with _claimed(redis, thread_id, user_id=user_id, settings=settings):
            enqueue(thread_id, user_id, resume)
    return build_task_view(state, task_runs.run_state(redis, thread_id))


@contextmanager
def _claimed(redis: Redis, thread_id: str, *, user_id: int, settings: Settings) -> Iterator[None]:
    """Take one of the user's run slots for a task, and give it back if its run is not queued."""

    limit = settings.max_active_runs_per_user
    claim = task_runs.claim_run(redis, thread_id, user_id=user_id, limit=limit)
    if claim == "busy":
        raise Refused(HTTPStatus.CONFLICT, notice("task_busy"))
    if claim == "full":
        raise Refused(HTTPStatus.TOO_MANY_REQUESTS, notice("task_limit", limit=limit))
    try:
        yield
    except Exception:
        task_runs.finish_run(redis, thread_id, user_id=user_id)
        raise


def run_research(
    thread_id: str,
    *,
    user_id: int,
    resume: dict[str, str] | None,
    settings: Settings,
    pool: DatabasePool,
    redis: Redis,
) -> None:
    """Advance one task to its next pause, publishing live Agent events for subscribers."""

    try:
        with _task_lock(pool, thread_id):
            try:
                _advance(
                    thread_id,
                    user_id=user_id,
                    resume=resume,
                    settings=settings,
                    pool=pool,
                    redis=redis,
                )
            finally:
                task_runs.finish_run(redis, thread_id, user_id=user_id)
                _save_task_summary(
                    pool, _read_state(thread_id, user_id=user_id, settings=settings, pool=pool)
                )
    except Refused as error:
        # A redelivered or duplicated run whose task moved on; the current owner reports it.
        logger.warning("Skipped research run: thread_id=%s reason=%s", thread_id, error)


def _advance(
    thread_id: str,
    *,
    user_id: int,
    resume: dict[str, str] | None,
    settings: Settings,
    pool: DatabasePool,
    redis: Redis,
) -> None:
    task_runs.mark_running(redis, thread_id, user_id=user_id)
    config = _graph_config(thread_id)
    graph = _graph(settings, pool)
    state = _own_state(graph.get_state(config), user_id)
    # A redelivered or duplicated run finds its task finished, or past the goal decision it
    # carries; the API already checked that decision against the task.
    if state.status in TERMINAL_STATUSES or (resume is None) == (state.status in AWAITING_STATUSES):
        return
    with _research_tracing(settings, state):
        parts = graph.stream(
            None if resume is None else Command(resume=resume),
            config,
            context=_build_graph_context(thread_id, user_id, settings=settings, pool=pool),
            durability="sync",
            stream_mode="custom",
            version="v2",
            subgraphs=True,
        )
        try:
            with closing(parts):
                for part in parts:
                    event = AgentEvent.model_validate(part["data"])
                    task_runs.publish(
                        redis, thread_id, "agent", event.model_dump_json(), user_id=user_id
                    )
        except RecoverableResearchError:
            # The failed decision stays checkpointed; the task view offers a manual resume.
            pass


def get_research_status(
    thread_id: str,
    *,
    user_id: int,
    settings: Settings,
    pool: DatabasePool,
    redis: Redis,
) -> ResearchTaskView:
    """Read one checkpoint and its run marker as a detached safe view."""

    state = _read_state(thread_id, user_id=user_id, settings=settings, pool=pool)
    return build_task_view(state, task_runs.run_state(redis, thread_id))


def list_research_tasks(
    *,
    user_id: int,
    pool: DatabasePool,
    redis: Redis,
    limit: int,
    offset: int,
) -> tuple[ResearchTaskSummary, ...]:
    """Return ordered, pageable task cards from the application store with their run markers."""

    items = PostgresStore(pool).search(
        (_TASK_SUMMARY_NAMESPACE, str(user_id)),
        limit=limit,
        offset=offset,
    )
    return _summaries(redis, items)


def list_unfinished_research_tasks(
    *,
    user_id: int,
    pool: DatabasePool,
    redis: Redis,
) -> tuple[ResearchTaskSummary, ...]:
    """Return every task still waiting on its user or running, newest first."""

    store = PostgresStore(pool)
    items = sorted(
        (
            item
            for status in sorted(UNFINISHED_STATUSES)
            for item in store.search(
                (_TASK_SUMMARY_NAMESPACE, str(user_id)),
                filter={"status": status},
                limit=_UNFINISHED_LIMIT,
            )
        ),
        key=lambda item: item.updated_at,
        reverse=True,
    )
    return _summaries(redis, items)


def _summaries(redis: Redis, items: list[SearchItem]) -> tuple[ResearchTaskSummary, ...]:
    states = task_runs.run_states(redis, [item.key for item in items])
    return tuple(
        ResearchTaskSummary(
            thread_id=item.key,
            updated_at=item.updated_at,
            run_state=state,
            can_resume=can_resume(item.value["status"], state),
            **item.value,
        )
        for item, state in zip(items, states, strict=True)
    )


def get_research_report_view(
    thread_id: str,
    *,
    user_id: int,
    settings: Settings,
    pool: DatabasePool,
) -> ResearchReportView:
    """Return the report of a task that finished with one."""

    state = _read_state(thread_id, user_id=user_id, settings=settings, pool=pool)
    if state.workspace is None or state.workspace.result is None:
        raise Refused(HTTPStatus.NOT_FOUND, notice("report_not_found"))
    return load_report(_artifacts(thread_id))


@contextmanager
def _task_lock(pool: DatabasePool, thread_id: str) -> Iterator[None]:
    """Hold a PostgreSQL session lock so only one worker advances a task at a time."""

    # The lock lives as long as this connection, so a crashed process releases it too.
    with pool.connection() as connection:
        row = connection.execute(_TRY_TASK_LOCK, (thread_id,)).fetchone()
        if not row or not row["acquired"]:
            raise Refused(HTTPStatus.CONFLICT, notice("task_busy"))
        try:
            yield
        finally:
            connection.execute(_UNLOCK_TASK, (thread_id,))


@contextmanager
def _research_tracing(settings: Settings, state: GraphState) -> Iterator[None]:
    """Trace a run to LangSmith, filed under its task and where that stood when the run began."""

    metadata = {"thread_id": state.thread_id, "status": state.status}
    if state.workspace is not None:
        metadata["phase"] = state.workspace.phase
    client = Client(
        api_key=settings.langsmith_api_key.get_secret_value(),
        omit_traced_runtime_info=True,
    )
    try:
        with tracing_context(
            enabled=True,
            client=client,
            project_name=settings.langsmith_project,
            metadata=metadata,
            parent=False,
        ):
            yield
    finally:
        try:
            client.flush(timeout=5.0)
        finally:
            client.close(timeout=0.0)


def _build_graph_context(
    thread_id: str, user_id: int, *, settings: Settings, pool: DatabasePool
) -> ResearchGraphContext:
    return ResearchGraphContext(
        provider=CachedProvider(pool),
        minute_bars=_minute_bars(user_id, settings, pool),
        artifacts=_artifacts(thread_id),
        retriever=MarketContextRetriever(pool, settings, user_id),
    )


def _minute_bars(user_id: int, settings: Settings, pool: DatabasePool) -> MinuteBarsProvider | None:
    """The user's own IB Gateway if an IBKR account is linked, or else Alpaca if it has a key."""

    if accounts.linked_account(pool, user_id, "ibkr") is not None:
        download = partial(download_minutes, gateway.gateway_address(user_id))
        return CachedMinuteBars(pool, download, CachedProvider(pool))
    if settings.alpaca_api_key:
        return AlpacaMinuteBars(
            settings.alpaca_api_key, settings.alpaca_secret_key.get_secret_value()
        )
    return None


def _resume_value(
    state: GraphState,
    *,
    action: str | None,
    answer: str | None,
) -> dict[str, str] | None:
    """The goal decision a run resumes with; None continues a task from its checkpoint."""

    if state.status not in AWAITING_STATUSES:
        if action is not None or answer is not None:
            raise Refused(HTTPStatus.BAD_REQUEST, notice("goal_decision_not_expected"))
        return None
    if answer is not None:
        return {"answer": answer}
    if action == "reject" or (action == "approve" and state.status == "awaiting_confirmation"):
        return {"action": action}
    raise Refused(HTTPStatus.BAD_REQUEST, notice("goal_decision_required"))


def _save_task_summary(pool: DatabasePool, state: GraphState) -> None:
    summary: dict[str, object] = {
        "request_summary": " ".join(state.request.split())[:160],
        "status": state.status,
    }
    if state.workspace is not None and state.workspace.walk_forward is not None:
        tested = state.workspace.walk_forward.metrics
        summary |= {
            "symbol": state.workspace.goal.symbol,
            "test_return": tested.total_return,
            "hold_return": tested.asset_buy_and_hold_return,
        }
    PostgresStore(pool).put(
        (_TASK_SUMMARY_NAMESPACE, str(state.user_id)), state.thread_id, summary, index=False
    )


def _read_state(
    thread_id: str, *, user_id: int, settings: Settings, pool: DatabasePool
) -> GraphState:
    """A task as it stands: an unfinished Agent's own workspace is newer than the task's."""

    snapshot = _graph(settings, pool).get_state(_graph_config(thread_id), subgraphs=True)
    state = _own_state(snapshot, user_id)
    for task in snapshot.tasks:
        if isinstance(task.state, StateSnapshot) and "workspace" in task.state.values:
            return state.with_workspace(
                ResearchWorkspace.model_validate(task.state.values["workspace"])
            )
    return state


def _own_state(snapshot: StateSnapshot, user_id: int) -> GraphState:
    # A thread that was never started has an empty checkpoint.
    if not snapshot.values or snapshot.values["user_id"] != user_id:
        raise Refused(HTTPStatus.NOT_FOUND, notice("task_not_found"))
    return GraphState.model_validate(snapshot.values)


@cache
def _workflow(settings: Settings) -> Any:
    """The research workflow, compiled once per process."""

    return build_research_graph(build_llm(settings))


def _graph(settings: Settings, pool: DatabasePool) -> Any:
    """The workflow checkpointed in PostgreSQL; a saver runs one query at a time, so each use
    has its own."""

    return _workflow(settings).copy({"checkpointer": PostgresSaver(pool)})


def _graph_config(thread_id: str) -> dict[str, object]:
    return {"configurable": {"thread_id": thread_id}, "run_name": "research_workflow"}


def _artifacts(thread_id: str) -> str:
    return f"research/{thread_id}"
