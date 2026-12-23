from pathlib import Path

import pytest
from pydantic import ValidationError

from tragent.config import Settings

VALID_VALUES = {
    "LLM_API_KEY": "test-llm-secret",
    "LLM_MODEL": "test-model",
    "LLM_BASE_URL": "https://api.example.test/v1",
    "EMBEDDING_API_KEY": "test-embedding-secret",
    "EMBEDDING_MODEL": "test-embedding-model",
    "EMBEDDING_BASE_URL": "https://embeddings.example.test/v1",
    "EMBEDDING_DIMENSIONS": "1536",
    "SEC_USER_AGENT": "Test User test@example.test",
    "LANGSMITH_API_KEY": "test-langsmith-secret",
    "LANGSMITH_PROJECT": "test-project",
    "POSTGRES_HOST": "localhost",
    "POSTGRES_PORT": "5432",
    "POSTGRES_USER": "test_user",
    "POSTGRES_PASSWORD": "test-db-secret",
    "POSTGRES_DATABASE": "test_db",
    "REDIS_URL": "redis://localhost:6379/0",
    "KAFKA_BOOTSTRAP_SERVERS": "localhost:9092",
    "JWT_SECRET": "test-jwt-secret-with-at-least-32-characters",
    "S3_ENDPOINT_URL": "http://localhost:8333",
    "S3_ACCESS_KEY": "test-s3-key",
    "S3_SECRET_KEY": "test-s3-secret",
    "S3_BUCKET": "test-bucket",
    "DEFAULT_TRANSACTION_COST_BPS": "1.5",
    "DEFAULT_SLIPPAGE_BPS": "7.25",
}


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def write_env_file(tmp_path: Path, **changes: str | None) -> Path:
    values = VALID_VALUES.copy()
    for key, value in changes.items():
        if value is None:
            values.pop(key)
        else:
            values[key] = value

    env_file = tmp_path / ".env.test"
    env_file.write_text(
        "\n".join(f"{key}={value}" for key, value in values.items()) + "\n",
        encoding="utf-8",
    )
    return env_file


def test_loads_valid_settings_from_supplied_env_file(tmp_path: Path) -> None:
    settings = Settings(_env_file=write_env_file(tmp_path))

    assert settings.llm_api_key.get_secret_value() == VALID_VALUES["LLM_API_KEY"]
    assert settings.llm_model == "test-model"
    assert str(settings.llm_base_url) == "https://api.example.test/v1"
    assert settings.embedding_model == "test-embedding-model"
    assert settings.embedding_dimensions == 1536
    assert settings.langsmith_api_key.get_secret_value() == VALID_VALUES["LANGSMITH_API_KEY"]
    assert settings.langsmith_project == "test-project"
    assert settings.postgres_host == "localhost"
    assert settings.postgres_port == 5432
    assert settings.postgres_user == "test_user"
    assert settings.postgres_password.get_secret_value() == "test-db-secret"
    assert settings.postgres_database == "test_db"
    assert settings.postgres_pool_max_size == 32
    assert str(settings.redis_url) == "redis://localhost:6379/0"
    assert settings.jwt_secret.get_secret_value() == VALID_VALUES["JWT_SECRET"]
    assert settings.cors_origins == ()
    assert settings.default_transaction_cost_bps == 1.5
    assert settings.default_slippage_bps == 7.25


def test_cors_origins_are_read_as_a_json_list(tmp_path: Path) -> None:
    origins = '["https://app.example.test","http://localhost:3000"]'

    settings = Settings(_env_file=write_env_file(tmp_path, CORS_ORIGINS=origins))

    assert settings.cors_origins == ("https://app.example.test", "http://localhost:3000")


def test_process_environment_overrides_supplied_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_MODEL", "environment-model")

    settings = Settings(_env_file=write_env_file(tmp_path, LLM_MODEL="file-model"))

    assert settings.llm_model == "environment-model"


def test_the_postgres_pool_can_be_enlarged(tmp_path: Path) -> None:
    settings = Settings(_env_file=write_env_file(tmp_path, POSTGRES_POOL_MAX_SIZE="20"))

    assert settings.postgres_pool_max_size == 20


@pytest.mark.parametrize("field", ["LLM_API_KEY", "KAFKA_BOOTSTRAP_SERVERS"])
def test_reports_a_missing_field_without_showing_other_values(tmp_path: Path, field: str) -> None:
    env_file = write_env_file(tmp_path, **{field: None})

    with pytest.raises(ValidationError) as error:
        Settings(_env_file=env_file)

    message = str(error.value)
    assert f"{field.lower()}\n  Field required" in message
    assert all(secret not in message for secret in VALID_VALUES.values())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("LLM_BASE_URL", "not-a-url/hidden-value"),
        ("POSTGRES_PORT", "70000"),
        ("POSTGRES_POOL_MAX_SIZE", "0"),
        ("JWT_SECRET", "too-short"),
        ("DEFAULT_TRANSACTION_COST_BPS", "-0.1"),
    ],
)
def test_rejects_invalid_settings_without_echoing_input(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    env_file = write_env_file(tmp_path, **{field: value})

    with pytest.raises(ValidationError) as error:
        Settings(_env_file=env_file)

    message = str(error.value)
    assert f"\n{field.lower()}\n" in message
    assert "input_value" not in message
    assert "test-llm-secret" not in message
    assert "test-langsmith-secret" not in message
    assert "test-db-secret" not in message
