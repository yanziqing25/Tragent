"""Typed configuration loaded from the project ``.env`` file."""

from functools import cache
from pathlib import Path

from pydantic import AnyHttpUrl, Field, RedisDsn, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """External-service settings and deterministic backtest defaults."""

    # A validation error names the field but never echoes its value, which may be a secret.
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        hide_input_in_errors=True,
        frozen=True,
    )

    llm_api_key: SecretStr = Field(min_length=1)
    llm_model: str = Field(min_length=1)
    llm_base_url: AnyHttpUrl
    embedding_api_key: SecretStr = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    embedding_base_url: AnyHttpUrl
    embedding_dimensions: int = Field(ge=1)
    sec_user_agent: str = Field(min_length=1)
    alpaca_api_key: str | None = None
    alpaca_secret_key: SecretStr | None = None
    langsmith_api_key: SecretStr = Field(min_length=1)
    langsmith_project: str = Field(min_length=1)
    postgres_host: str = Field(min_length=1)
    postgres_port: int = Field(ge=1, le=65535)
    postgres_user: str = Field(min_length=1)
    postgres_password: SecretStr = Field(min_length=1)
    postgres_database: str = Field(min_length=1)
    # A running research task holds one connection for its lock, so this is twice the worker's concurrency.
    postgres_pool_max_size: int = Field(default=32, ge=1)
    # A password, when the server asks for one, goes in the URL: redis://:password@host:6379/0
    redis_url: RedisDsn
    # Queued or running research tasks one user may have at a time.
    max_active_runs_per_user: int = Field(default=2, ge=1)
    # Carries order commands to the broker process and order events back to the API.
    kafka_bootstrap_servers: str = Field(min_length=1)
    broker_metrics_host: str = "127.0.0.1"
    # S3-compatible object store for research artifacts, statements, and exports.
    s3_endpoint_url: AnyHttpUrl
    s3_access_key: str = Field(min_length=1)
    s3_secret_key: SecretStr = Field(min_length=1)
    s3_bucket: str = Field(min_length=3)
    # Where browsers reach the store when it differs from the API's address, as behind Nginx.
    s3_public_url: AnyHttpUrl | None = None
    # A Docker network the Gateways join, so a containerized broker reaches them by name.
    gateway_network: str | None = None
    # The OAuth client registered with Futu, and the web app's account page it returns to.
    futu_client_id: str | None = None
    futu_callback_url: str | None = None
    schwab_user_id: int | None = None
    schwab_app_key: str | None = None
    schwab_app_secret: SecretStr | None = None
    schwab_callback_url: str | None = None
    jwt_secret: SecretStr = Field(min_length=32)
    # Browser origins allowed to call the API from another domain, as a JSON list.
    cors_origins: tuple[str, ...] = ()
    default_transaction_cost_bps: float = Field(ge=0)
    default_slippage_bps: float = Field(ge=0)


@cache
def load_settings() -> Settings:
    """The process's settings, read once from the environment and the project ``.env`` file."""

    return Settings()
