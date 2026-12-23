"""FastAPI application lifecycle.

Serve it with: ``uvicorn tragent.api.app:create_app --factory``
"""

import asyncio
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from langgraph.checkpoint.postgres import PostgresSaver

from tragent import redis_client
from tragent.api import auth, doctor, status
from tragent.config import Settings, load_settings
from tragent.db import DatabasePool, build_connection_pool
from tragent.notices import Refused
from tragent.research import api as research_api
from tragent.research.semantic_store import build_semantic_store
from tragent.trading import api as trading_api
from tragent.trading import messaging
from tragent.trading.feed import TradingFeed


def setup_persistence(pool: DatabasePool, settings: Settings) -> None:
    """Create LangGraph's own tables for research checkpoints and the semantic store."""

    PostgresSaver(pool).setup()
    build_semantic_store(pool, settings).setup()


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with (
            build_connection_pool(resolved_settings) as pool,
            redis_client.connect(resolved_settings) as redis,
        ):
            pool.wait()
            setup_persistence(pool, resolved_settings)
            messaging.ensure_topics(resolved_settings)
            producer = messaging.producer(resolved_settings)
            feed = TradingFeed()
            async with (
                redis_client.connect_async(resolved_settings) as async_redis,
                # A group of its own gives this process every event, starting from now.
                messaging.consumer(
                    resolved_settings,
                    f"tragent-api-{uuid4()}",
                    [messaging.ORDER_EVENTS, messaging.ACCOUNT_SNAPSHOTS],
                    latest=True,
                ) as events,
            ):
                relay = asyncio.create_task(feed.relay(events))
                app.state.settings = resolved_settings
                app.state.database_pool = pool
                app.state.redis = redis
                app.state.async_redis = async_redis
                app.state.kafka_producer = producer
                app.state.trading_feed = feed
                try:
                    yield
                finally:
                    relay.cancel()
                    producer.flush()

    app = FastAPI(title="Tragent API", lifespan=lifespan)
    # An app served from another subdomain calls the API across origins, sending the refresh
    # cookie with the auth routes.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Authorization"],
    )
    # A report carries every candidate's curves and trades, several hundred kilobytes of JSON.
    # Event streams pass through uncompressed.
    app.add_middleware(GZipMiddleware)

    @app.exception_handler(Refused)
    async def answer_refusal(_request: Request, refusal: Refused) -> JSONResponse:
        return JSONResponse({"detail": refusal.detail}, refusal.status_code)

    app.include_router(auth.router)
    app.include_router(doctor.router)
    app.include_router(research_api.router)
    app.include_router(trading_api.router)
    app.include_router(status.router)
    return app
