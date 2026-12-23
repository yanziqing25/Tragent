"""Process-wide broker metrics. No account, order or symbol identifiers."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from prometheus_client import Counter, Gauge, Histogram

logger = logging.getLogger(__name__)

connected = Gauge("tragent_broker_connected", "Gateways connected to IBKR")
lag = Histogram("tragent_broker_loop_lag_seconds", "Delay of the one-second publish tick")
sync = Histogram(
    "tragent_broker_sync_seconds",
    "Time to sync one account",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60),
)
reports = Histogram("tragent_broker_report_seconds", "Time to persist an order report")
commands = Histogram("tragent_broker_command_seconds", "Time to carry out an order command")
pool_wait = Counter(
    "tragent_broker_pool_wait_seconds", "Time spent waiting for PostgreSQL connections"
)
errors = Counter("tragent_broker_errors", "Broker failures", ["operation"])
# Expose a zero for each operation before the first failure, so rate() sees the increase.
for _operation in (
    "command",
    "connect",
    "discovery",
    "feeds",
    "minute",
    "publish",
    "report",
    "settlement",
    "status",
    "sync",
):
    errors.labels(_operation)


@contextmanager
def isolated(operation: str, what: str) -> Iterator[None]:
    """Log and count a failure instead of letting it stop the rest of the broker."""

    try:
        yield
    except Exception:
        errors.labels(operation).inc()
        logger.exception("%s failed", what)
