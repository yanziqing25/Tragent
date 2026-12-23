"""Celery workers that run durable research tasks and each morning's strategy deployments.

Start one with: ``celery -A tragent.worker worker --loglevel=info``, and the one scheduler of the
morning runs with: ``celery -A tragent.worker beat --loglevel=info``
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from celery import Celery
from celery.schedules import crontab
from celery.signals import worker_init
from confluent_kafka import Producer
from redis import Redis

from tragent import redis_client
from tragent.accounts import BrokerName
from tragent.config import Settings, load_settings
from tragent.db import DatabasePool, build_connection_pool
from tragent.quant.bar_cache import CachedProvider
from tragent.quant.sessions import EASTERN
from tragent.research.service import run_research
from tragent.trading import deployment_runs, deployments, messaging

celery_app = Celery("tragent")
celery_app.conf.update(
    # Runs spend nearly all their time waiting on model responses, so one process runs them
    # on threads that share its connections instead of giving each run a process.
    worker_pool="threads",
    worker_concurrency=16,
    # Acknowledge after the run, so a lost worker's tasks are delivered again and resume
    # from their LangGraph checkpoints; the task lock keeps redeliveries from overlapping.
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    # Only IBKR uses the opening auction. Futu paper orders trade during regular hours.
    timezone="America/New_York",
    beat_schedule={
        "run-ibkr-deployments": {
            "task": "tragent.run_deployments",
            "args": ("ibkr",),
            "schedule": crontab(
                hour=deployments.RUN_TIME[0],
                minute=deployments.RUN_TIME[1],
                day_of_week="mon-fri",
            ),
        },
        "run-futu-deployments": {
            "task": "tragent.run_deployments",
            "args": ("futu",),
            "schedule": crontab(
                hour=deployments.FUTU_RUN_TIME[0],
                minute=deployments.FUTU_RUN_TIME[1],
                day_of_week="mon-fri",
            ),
        },
    },
)


@celery_app.on_configure.connect
def _configure(sender: Celery, **_kwargs: object) -> None:
    sender.conf.broker_url = str(load_settings().redis_url)


@dataclass(frozen=True, slots=True)
class _Resources:
    settings: Settings
    pool: DatabasePool
    redis: Redis
    producer: Producer


# The worker's one database pool, Redis client, and Kafka producer, shared by its run threads.
_resources: _Resources


@worker_init.connect
def _open_resources(**_kwargs: object) -> None:
    """Open the shared connections once, as the worker starts and before it takes a run."""

    global _resources
    settings = load_settings()
    pool = build_connection_pool(settings)
    pool.open(wait=True)
    _resources = _Resources(
        settings, pool, redis_client.connect(settings), messaging.producer(settings)
    )


@celery_app.task(name="tragent.run_research")
def run_research_task(thread_id: str, user_id: int, resume: dict[str, str] | None) -> None:
    run_research(
        thread_id,
        user_id=user_id,
        resume=resume,
        settings=_resources.settings,
        pool=_resources.pool,
        redis=_resources.redis,
    )


def enqueue_research_run(thread_id: str, user_id: int, resume: dict[str, str] | None) -> None:
    run_research_task.delay(thread_id, user_id, resume)


@celery_app.task(name="tragent.run_deployments")
def run_deployments_task(broker: BrokerName) -> None:
    now = datetime.now(EASTERN)
    # A delayed task must not turn an opening decision into a mid-session order.
    if broker == "futu" and (now.hour, now.minute) != deployments.FUTU_RUN_TIME:
        return
    deployment_runs.run_all(
        _resources.pool, _resources.producer, CachedProvider(_resources.pool), now.date(), broker
    )
