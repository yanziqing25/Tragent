"""Run the broker process until it is interrupted."""

import asyncio
import logging
import sys
from logging.handlers import TimedRotatingFileHandler

from prometheus_client import start_http_server

from tragent import redis_client
from tragent.config import PROJECT_ROOT, Settings, load_settings
from tragent.db import build_async_connection_pool, build_connection_pool
from tragent.trading import messaging
from tragent.trading.broker.process import Broker

_METRICS_PORT = 9108
_LOG_DIRECTORY = PROJECT_ROOT / "logs"


def main() -> None:
    # Kept in a file too, a day per file for a month, since a terminal's lines are lost with it.
    _LOG_DIRECTORY.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            TimedRotatingFileHandler(
                _LOG_DIRECTORY / "broker.log", when="midnight", backupCount=30, utc=True
            ),
        ],
    )
    settings = load_settings()
    messaging.ensure_topics(settings)
    # psycopg requires a selector event loop on Windows.
    loop = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    asyncio.run(_serve(settings), loop_factory=loop)


async def _serve(settings: Settings) -> None:
    pool = build_async_connection_pool(settings)
    # The minute strategies' history is read on a worker thread through the shared synchronous bar
    # cache. No connection is opened until a feed needs it.
    cache_pool = build_connection_pool(settings, size=(0, 1))
    producer = messaging.producer(settings)
    start_http_server(_METRICS_PORT, addr=settings.broker_metrics_host)
    try:
        with cache_pool:
            async with (
                pool,
                redis_client.connect_async(settings) as redis,
                messaging.consumer(settings, "tragent-broker", [messaging.COMMANDS]) as commands,
            ):
                await pool.wait()
                async with asyncio.TaskGroup() as tasks:
                    await Broker(pool, cache_pool, redis, producer, tasks).run(commands)
    finally:
        await asyncio.to_thread(producer.flush, 5)


if __name__ == "__main__":
    main()
