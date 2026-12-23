"""The worker's shared run resources."""

from __future__ import annotations

from datetime import date, datetime
from types import SimpleNamespace

import pytest
from conftest import make_test_settings

from tragent import worker
from tragent.config import Settings
from tragent.quant.sessions import EASTERN


def test_the_worker_opens_its_shared_resources_once_as_it_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[object] = []

    class Pool:
        def open(self, **kwargs: object) -> None:
            opened.append(kwargs)

    pool, redis, producer = Pool(), object(), object()
    monkeypatch.setattr(worker, "load_settings", make_test_settings)
    monkeypatch.setattr(worker, "build_connection_pool", lambda _settings: pool)
    monkeypatch.setattr(worker.redis_client, "connect", lambda _settings: redis)
    monkeypatch.setattr(worker.messaging, "producer", lambda _settings: producer)

    worker._open_resources(sender=None)

    assert opened == [{"wait": True}]
    resources = worker._resources
    assert (resources.pool, resources.redis, resources.producer) == (pool, redis, producer)


def test_the_postgres_pool_holds_two_connections_for_each_running_task() -> None:
    pool = Settings.model_fields["postgres_pool_max_size"].default
    assert pool == 2 * worker.celery_app.conf.worker_concurrency


def test_a_late_futu_run_trades_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = []
    monkeypatch.setattr(worker, "_resources", SimpleNamespace(pool=None, producer=None))
    monkeypatch.setattr(worker.deployment_runs, "run_all", lambda *args: ran.append(args[3:]))
    session = date(2026, 12, 22)
    # Beat sends each broker's run at its own time; a queue may deliver it later.
    for broker, hour, minute in (("futu", 9, 30), ("futu", 9, 31), ("ibkr", 8, 0), ("ibkr", 8, 5)):
        now = datetime(2026, 12, 22, hour, minute, 40, tzinfo=EASTERN)
        monkeypatch.setattr(worker, "datetime", SimpleNamespace(now=lambda _zone, now=now: now))
        worker.run_deployments_task(broker)
    assert ran == [(session, "futu"), (session, "ibkr"), (session, "ibkr")]


def test_each_broker_has_its_own_run_each_morning() -> None:
    schedule = worker.celery_app.conf.beat_schedule
    assert {
        entry["args"]: (entry["schedule"].hour, entry["schedule"].minute)
        for entry in schedule.values()
        if entry["task"] == "tragent.run_deployments"
    } == {("ibkr",): ({8}, {0}), ("futu",): ({9}, {30})}
