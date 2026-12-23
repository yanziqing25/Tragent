"""The application's commands for durable research tasks, and the worker's run of one."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from datetime import date
from types import SimpleNamespace

import fakeredis
import httpx2
import pytest
from conftest import make_account
from fake_agents import GOAL, AgentModel, DailyBars, GoalModel, Turn, accept, study
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import SecretStr

from tragent import accounts
from tragent.config import Settings
from tragent.notices import Refused, notice
from tragent.quant.bar_cache import CachedMinuteBars
from tragent.quant.market_data import AlpacaMinuteBars
from tragent.research import service, task_runs
from tragent.research.agent.events import AgentEvent
from tragent.research.task_view import ResearchTaskView


class App:
    """The commands of user 1 over in-memory storage, with the queue run by hand."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
        self.settings = settings
        self.redis = fakeredis.FakeRedis(decode_responses=True)
        self.store = InMemoryStore()
        self.saver = InMemorySaver()
        self.bars = DailyBars()
        self.queue: list[tuple[str, int, dict[str, str] | None]] = []
        self.traced: list[str] = []
        self._monkeypatch = monkeypatch
        monkeypatch.setattr(service, "PostgresSaver", lambda _pool: self.saver)
        monkeypatch.setattr(service, "PostgresStore", lambda _pool: self.store)
        monkeypatch.setattr(service, "_task_lock", lambda _pool, _thread_id: nullcontext())
        monkeypatch.setattr(service, "_research_tracing", self._tracing)
        monkeypatch.setattr(
            service,
            "_build_graph_context",
            lambda thread_id, _user_id, **_services: {
                "provider": self.bars,
                "minute_bars": None,
                "artifacts": f"research/{thread_id}",
                "retriever": SimpleNamespace(search=lambda *_study: {}),
            },
        )
        monkeypatch.setattr(
            service, "latest_completed_us_market_session", lambda: date(2024, 1, 30)
        )
        self.use(AgentModel(GOAL, research=study, critic=accept))

    @contextmanager
    def _tracing(self, _settings: Settings, state) -> Iterator[None]:
        self.traced.append(state.status)
        yield

    def use(self, model: GoalModel) -> None:
        """Answer from now on with this model, as a new worker process would."""

        self.model = model
        self._monkeypatch.setattr(service, "build_llm", lambda _settings: model)
        service._workflow.cache_clear()

    @property
    def _stored(self) -> dict[str, object]:
        return {"settings": self.settings, "pool": None, "redis": self.redis}

    def enqueue(self, *run: object) -> None:
        self.queue.append(run)

    def start(self, request: str = "Research AAPL.") -> ResearchTaskView:
        return service.start_research(request, user_id=1, enqueue=self.enqueue, **self._stored)

    def resume(self, thread_id: str, user_id: int = 1, **decision: str) -> ResearchTaskView:
        decision = {"action": None, "answer": None} | decision
        return service.resume_research(
            thread_id, user_id=user_id, enqueue=self.enqueue, **decision, **self._stored
        )

    def work(self) -> None:
        """Run the oldest queued run, as a worker does."""

        thread_id, user_id, resume = self.queue.pop(0)
        service.run_research(thread_id, user_id=user_id, resume=resume, **self._stored)

    def view(self, thread_id: str, user_id: int = 1) -> ResearchTaskView:
        return service.get_research_status(thread_id, user_id=user_id, **self._stored)

    def report(self, thread_id: str, user_id: int = 1):
        return service.get_research_report_view(
            thread_id, user_id=user_id, settings=self.settings, pool=None
        )

    def history(self, limit: int = 20, offset: int = 0):
        return service.list_research_tasks(
            user_id=1, pool=None, redis=self.redis, limit=limit, offset=offset
        )

    def unfinished(self):
        return service.list_unfinished_research_tasks(user_id=1, pool=None, redis=self.redis)

    def awaiting(self) -> str:
        """A task whose goal waits for its approval."""

        thread_id = self.start().thread_id
        self.work()
        return thread_id


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> App:
    monkeypatch.setattr(
        "langchain.agents.middleware.model_retry.time", SimpleNamespace(sleep=lambda _wait: None)
    )
    monkeypatch.setattr("tenacity.nap.time", SimpleNamespace(sleep=lambda _wait: None))
    return App(monkeypatch, settings)


def test_a_new_task_is_saved_and_queued_before_any_model_call(app: App) -> None:
    view = app.start("Research AAPL\ndaily strategies.")

    assert app.queue == [(view.thread_id, 1, None)]
    assert app.model.requests == []
    assert (view.status, view.run_state, view.can_resume) == ("running", "queued", False)
    assert view.goal is None and view.progress is None
    assert app.view(view.thread_id) == view
    (row,) = app.history()
    assert (row.thread_id, row.request_summary) == (
        view.thread_id,
        "Research AAPL daily strategies.",
    )
    assert (row.status, row.run_state, row.can_resume) == ("running", "queued", False)


def test_a_user_out_of_run_slots_starts_nothing(app: App) -> None:
    for _ in range(app.settings.max_active_runs_per_user):
        app.start()
    queued = list(app.queue)

    with pytest.raises(Refused, match="task_limit"):
        app.start()

    assert app.queue == queued
    assert len(app.history()) == len(queued)


def test_a_run_the_queue_refuses_gives_its_slot_back(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_run: object) -> None:
        raise ConnectionError("broker unavailable")

    monkeypatch.setattr(app, "enqueue", refuse)
    with pytest.raises(ConnectionError):
        app.start()

    # The saved task waits in the history, where the user can go on with it.
    (row,) = app.history()
    assert (row.run_state, row.can_resume) == (None, True)
    with pytest.raises(ConnectionError):
        app.resume(row.thread_id)
    assert task_runs.active_runs(app.redis, 1) == 0


def test_a_run_streams_its_events_then_frees_the_slot_and_updates_the_history(app: App) -> None:
    thread_id = app.start().thread_id
    subscriber = app.redis.pubsub(ignore_subscribe_messages=True)
    subscriber.subscribe(task_runs.events_channel(thread_id))
    subscriber.get_message()

    app.work()

    published = [message["data"] for message in iter(subscriber.get_message, None)]
    *agent, done = (item.split("\n", 1) for item in published)
    assert [AgentEvent.model_validate_json(data).source for _, data in agent] == [
        "goal_parser",
        "workflow",
    ]
    assert done == ["done", "{}"]
    (row,) = app.history()
    assert (row.status, row.run_state, row.can_resume) == ("awaiting_confirmation", None, True)
    assert app.traced == ["running"]


def test_the_view_completes_the_draft_and_says_what_was_filled_in(app: App) -> None:
    view = app.view(app.awaiting())

    assert view.goal.model_dump(mode="json", exclude_none=True) == {
        **GOAL,
        "objective": "Research AAPL.",
        "direction": "long",
        "transaction_cost_bps": 7.5,
        "slippage_bps": 2.5,
        "borrow_bps": 50.0,
        "avoid_earnings": False,
        "avoid_fed_decisions": False,
    }
    assert view.missing_goal_fields == ()
    assert set(view.defaulted_fields) == set(view.goal.model_dump(exclude_none=True)) - {
        *GOAL,
        "objective",
    }
    assert view.safe_error is None


def test_an_approved_study_runs_to_its_report(app: App) -> None:
    thread_id = app.awaiting()
    with pytest.raises(Refused, match="report_not_found"):
        app.report(thread_id)

    app.resume(thread_id, action="approve")
    app.work()

    view = app.view(thread_id)
    assert (view.status, view.stop_reason, view.can_resume) == ("selected", None, False)
    assert view.report_exists
    assert view.goal.symbol == "AAPL" and view.goal.transaction_cost_bps == 7.5
    assert view.progress.completed_steps[-1] == "draft"
    assert view.activity[0].tool_name == "get_market_data"
    tested = app.report(thread_id).walk_forward.metrics
    (row,) = app.history()
    assert (row.symbol, row.test_return, row.hold_return) == (
        "AAPL",
        tested.total_return,
        tested.asset_buy_and_hold_return,
    )
    # A finished task has nothing to resume.
    assert app.resume(thread_id) == view
    assert app.queue == []


@pytest.mark.parametrize(
    ("decision", "queued"),
    [
        ({"action": "approve"}, {"action": "approve"}),
        ({"action": "reject"}, {"action": "reject"}),
        ({"answer": "Use MSFT."}, {"answer": "Use MSFT."}),
    ],
)
def test_a_goal_decision_is_queued_once(
    app: App, decision: dict[str, str], queued: dict[str, str]
) -> None:
    thread_id = app.awaiting()

    view = app.resume(thread_id, **decision)

    assert view.run_state == "queued"
    with pytest.raises(Refused, match="task_busy"):
        app.resume(thread_id, **decision)
    assert app.queue == [(thread_id, 1, queued)]


def test_a_decision_the_task_does_not_wait_for_is_refused(app: App) -> None:
    app.use(GoalModel({"symbol": "AAPL"}))
    incomplete = app.awaiting()
    for decision in ({}, {"action": "approve"}):
        with pytest.raises(Refused, match="goal_decision_required"):
            app.resume(incomplete, **decision)

    app.use(GoalModel("", "", ""))
    failed = app.awaiting()
    assert app.view(failed).safe_error == "goal_parsing_failed"
    with pytest.raises(Refused, match="goal_decision_not_expected"):
        app.resume(failed, action="approve")
    assert app.queue == []


@pytest.mark.parametrize(
    ("linked", "alpaca_key", "source"),
    [
        (True, "key", CachedMinuteBars),
        (True, None, CachedMinuteBars),
        (False, "key", AlpacaMinuteBars),
        (False, None, None),
    ],
)
def test_a_minute_study_reads_a_linked_ibkr_account_or_else_alpaca(
    app: App,
    monkeypatch: pytest.MonkeyPatch,
    linked: bool,
    alpaca_key: str | None,
    source: type | None,
) -> None:
    alpaca = {"alpaca_api_key": alpaca_key, "alpaca_secret_key": SecretStr("secret")}
    app.settings = app.settings.model_copy(update=alpaca)
    app.use(
        GoalModel(
            {"symbol": "AAPL", "bar_interval": "1m", "training_sessions": 2, "test_sessions": 1}
        )
    )
    thread_id = app.awaiting()
    monkeypatch.setattr(
        accounts, "linked_accounts", lambda *_args: [make_account(1)] if linked else []
    )

    if source is not None:
        app.resume(thread_id, action="approve")
        assert app.queue == [(thread_id, 1, {"action": "approve"})]
        assert isinstance(service._minute_bars(1, app.settings, None), source)
    else:
        with pytest.raises(Refused, match="minute_bars_need_ibkr"):
            app.resume(thread_id, action="approve")
        assert app.queue == []


def test_an_answer_the_model_cannot_apply_is_reported(app: App) -> None:
    app.use(GoalModel({"symbol": "AAPL"}, {"request_issue": "unrelated_request"}))
    thread_id = app.awaiting()

    app.resume(thread_id, answer="What is the weather?")
    app.work()

    view = app.view(thread_id)
    assert view.status == "awaiting_clarification"
    assert view.missing_goal_fields == ("bar_interval",)
    assert view.safe_error == "answer_not_applied"


def test_a_study_the_model_leaves_midway_is_resumed_from_where_it_stopped(
    app: App, caplog: pytest.LogCaptureFixture
) -> None:
    def down(turn: Turn) -> tuple[str, dict[str, object]]:
        if turn.state["tested_candidates"]:
            raise httpx2.ConnectError("unsafe-provider-detail")
        return study(turn)

    app.use(AgentModel(GOAL, research=down, critic=accept))
    thread_id = app.awaiting()
    app.resume(thread_id, action="approve")
    app.work()

    # The view reads the unfinished Agent's own work, which the task has not adopted yet.
    view = app.view(thread_id)
    assert (view.status, view.run_state, view.can_resume) == ("running", None, True)
    assert view.progress.tested == 1
    assert "unsafe-provider-detail" not in repr(view) + caplog.text

    app.use(AgentModel(GOAL, research=study, critic=accept))
    app.resume(thread_id)
    app.work()
    assert app.view(thread_id).status == "selected"
    assert app.bars.calls == ["AAPL", "SPY"]


def test_a_run_delivered_again_after_its_task_moved_on_does_nothing(app: App) -> None:
    thread_id = app.awaiting()
    app.resume(thread_id, action="approve")
    (approval,) = app.queue
    app.work()
    done = app.view(thread_id)

    for run in ((thread_id, 1, None), approval):
        app.enqueue(*run)
        app.work()

    assert app.view(thread_id) == done
    # Only the two runs that did something are traced.
    assert app.traced == ["running", "awaiting_confirmation"]


def test_a_run_of_a_task_another_worker_holds_is_skipped(
    app: App, monkeypatch: pytest.MonkeyPatch
) -> None:
    thread_id = app.start().thread_id
    task_runs.mark_running(app.redis, thread_id, user_id=1)

    @contextmanager
    def busy(_pool: object, _thread_id: str) -> Iterator[None]:
        raise Refused(409, notice("task_busy"))
        yield  # pragma: no cover

    monkeypatch.setattr(service, "_task_lock", busy)
    app.work()

    assert app.model.requests == []
    assert task_runs.run_state(app.redis, thread_id) == "running"


def test_a_task_belongs_to_its_user(app: App) -> None:
    thread_id = app.awaiting()

    for unknown, user_id in ((thread_id, 2), ("never-started", 1)):
        for command in (app.view, app.resume, app.report):
            with pytest.raises(Refused, match="task_not_found"):
                command(unknown, user_id)


def test_the_history_is_paged_and_the_unfinished_tasks_come_newest_first(app: App) -> None:
    app.use(GoalModel(GOAL, GOAL, GOAL))
    finished = app.awaiting()
    app.resume(finished, action="reject")
    app.work()
    waiting = [app.awaiting() for _ in range(2)]

    assert {row.thread_id for row in app.history()} == {finished, *waiting}
    pages = [app.history(limit=2, offset=offset) for offset in (0, 2)]
    assert [len(page) for page in pages] == [2, 1]
    assert [row.thread_id for row in app.unfinished()] == waiting[::-1]


class _LockConnection:
    def __init__(self, acquired: bool) -> None:
        self.acquired = acquired
        self.statements: list[str] = []

    def execute(self, sql: str, _params: tuple[str]) -> SimpleNamespace:
        self.statements.append(sql.split("(")[0])
        return SimpleNamespace(fetchone=lambda: {"acquired": self.acquired})


def test_the_task_lock_is_released_after_a_failure_and_refuses_a_busy_task() -> None:
    held = _LockConnection(acquired=True)
    with pytest.raises(RuntimeError, match="interrupted"):
        with service._task_lock(SimpleNamespace(connection=lambda: nullcontext(held)), "t"):
            raise RuntimeError("interrupted")
    assert held.statements == ["SELECT pg_try_advisory_lock", "SELECT pg_advisory_unlock"]

    busy = _LockConnection(acquired=False)
    with pytest.raises(Refused, match="task_busy"):
        with service._task_lock(SimpleNamespace(connection=lambda: nullcontext(busy)), "t"):
            raise AssertionError("a busy task must not run")
    assert busy.statements == ["SELECT pg_try_advisory_lock"]
