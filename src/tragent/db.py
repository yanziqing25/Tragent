"""The PostgreSQL connection pool shared by every module."""

from psycopg import AsyncConnection, Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from tragent.config import Settings

type DatabaseConnection = Connection[DictRow]
type DatabasePool = ConnectionPool[DatabaseConnection]
type AsyncDatabasePool = AsyncConnectionPool[AsyncConnection[DictRow]]


def _options(settings: Settings) -> dict:
    return dict(
        kwargs={
            "host": settings.postgres_host,
            "port": settings.postgres_port,
            "user": settings.postgres_user,
            "password": settings.postgres_password.get_secret_value(),
            "dbname": settings.postgres_database,
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
        min_size=1,
        max_size=settings.postgres_pool_max_size,
        open=False,
        name="trading-postgres",
    )


def build_connection_pool(
    settings: Settings, *, size: tuple[int, int] | None = None
) -> DatabasePool:
    options = _options(settings)
    if size is not None:
        options["min_size"], options["max_size"] = size
    return ConnectionPool(**options, check=ConnectionPool.check_connection)


def build_async_connection_pool(settings: Settings) -> AsyncDatabasePool:
    return AsyncConnectionPool(**_options(settings), check=AsyncConnectionPool.check_connection)
