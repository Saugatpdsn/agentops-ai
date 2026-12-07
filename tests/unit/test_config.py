from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_defaults_do_not_invent_models_or_keys() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_api_key=None,
        openrouter_model=None,
        openrouter_answer_model=None,
        openrouter_evaluation_model=None,
    )

    assert settings.agent_model is None
    assert settings.answer_model is None
    assert settings.evaluation_model is None
    assert settings.has_openrouter_api_key is False


def test_role_models_fall_back_to_primary() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_model="provider/primary",
        openrouter_answer_model=None,
        openrouter_evaluation_model=None,
    )

    assert settings.answer_model == "provider/primary"
    assert settings.evaluation_model == "provider/primary"


def test_role_specific_models_override_primary() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_model="provider/primary",
        openrouter_answer_model="provider/answer",
        openrouter_evaluation_model="provider/eval",
    )

    assert settings.answer_model == "provider/answer"
    assert settings.evaluation_model == "provider/eval"


def test_secret_is_not_serialized() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_api_key="super-secret-key",
        openrouter_model="provider/model",
    )

    dumped = settings.model_dump_json()
    assert "super-secret-key" not in dumped
    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == "super-secret-key"


def test_empty_values_become_none() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_api_key="  ",
        openrouter_model="  ",
        openrouter_fallback_model="",
    )

    assert settings.openrouter_api_key is None
    assert settings.agent_model is None
    assert settings.fallback_model is None
    assert settings.has_openrouter_api_key is False


def test_empty_token_limits_become_none() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_default_max_tokens="",
        rag_answer_max_tokens="  ",
    )

    assert settings.openrouter_default_max_tokens is None
    assert settings.rag_answer_max_tokens is None


def test_shipped_env_example_builds_settings() -> None:
    """Copying .env.example to .env must not prevent startup."""

    example = Path(__file__).resolve().parents[2] / ".env.example"
    values: dict[str, str] = {}
    for raw_line in example.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip().lower()] = value.strip()

    settings = Settings(_env_file=None, **values)

    assert settings.openrouter_default_max_tokens is None
    assert settings.rag_answer_max_tokens is None
    assert settings.has_openrouter_api_key is False
    assert settings.has_api_key is False


def test_cors_origins_are_split() -> None:
    settings = Settings(
        _env_file=None,
        cors_origins="http://localhost:8501, http://127.0.0.1:8501",
    )

    assert settings.cors_origin_list == [
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ]


def test_api_prefix_is_normalized() -> None:
    assert Settings(_env_file=None, api_prefix="/api/v1/").api_prefix == "/api/v1"


def test_invalid_log_level_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="verbose")


def test_invalid_base_url_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, openrouter_base_url="not-a-url")


def test_invalid_timeout_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, openrouter_timeout_seconds=0)


def test_rag_defaults_are_configured() -> None:
    settings = Settings(_env_file=None)

    assert settings.rag_enabled is True
    assert settings.embedding_provider == "fastembed"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.rag_chunk_overlap < settings.rag_chunk_size
    assert settings.rag_top_k <= settings.rag_max_top_k


def test_rag_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, rag_chunk_size=200, rag_chunk_overlap=200)


def test_rag_top_k_must_not_exceed_max() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, rag_top_k=10, rag_max_top_k=5)


def test_invalid_embedding_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_provider="remote")


def test_invalid_collection_name_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chroma_collection="bad name!")


def test_empty_chroma_path_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chroma_path="   ")


def test_mcp_defaults_are_configured() -> None:
    settings = Settings(_env_file=None)

    assert settings.mcp_enabled is True
    assert settings.mcp_knowledge_enabled is True
    assert settings.mcp_research_enabled is True
    assert settings.mcp_server_api_prefix == "/api/v1"
    assert settings.mcp_research_allow_private_hosts is False
    assert settings.mcp_connect_timeout_seconds > 0


def test_mcp_server_prefix_is_normalized() -> None:
    settings = Settings(_env_file=None, mcp_server_api_prefix="/internal/v1/")

    assert settings.mcp_server_api_prefix == "/internal/v1"


def test_invalid_mcp_server_prefix_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, mcp_server_api_prefix="internal/v1")


def test_invalid_mcp_server_base_url_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, mcp_server_api_base_url="ftp://127.0.0.1:8000")


def test_invalid_mcp_timeouts_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, mcp_connect_timeout_seconds=0)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, mcp_tool_timeout_seconds=0)


def test_semantic_cache_defaults_are_safe() -> None:
    settings = Settings(_env_file=None)

    assert settings.semantic_cache_enabled is False
    assert settings.redis_url == "redis://localhost:6379/0"
    assert settings.semantic_cache_ttl_seconds == 86_400
    assert 0 <= settings.semantic_cache_similarity_threshold <= 1


def test_invalid_redis_url_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, redis_url="http://localhost:6379/0")


def test_invalid_cache_index_and_prefix_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, semantic_cache_index="bad index!")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, semantic_cache_key_prefix="bad prefix!")


def test_empty_cache_prompt_version_becomes_none() -> None:
    settings = Settings(_env_file=None, semantic_cache_prompt_version="   ")

    assert settings.semantic_cache_prompt_version is None


def test_observability_defaults_are_safe() -> None:
    settings = Settings(_env_file=None)

    assert settings.observability_enabled is False
    assert settings.observability_capture_content is False
    assert settings.langfuse_enabled is False
    assert settings.langfuse_configured is False
    assert settings.observability_exporters == []


def test_langfuse_requires_both_credentials() -> None:
    partial = Settings(
        _env_file=None,
        observability_enabled=True,
        langfuse_enabled=True,
        langfuse_public_key="pk-test",
    )
    assert partial.has_langfuse_credentials is False
    assert partial.langfuse_configured is False
    assert partial.observability_exporters == []

    complete = Settings(
        _env_file=None,
        observability_enabled=True,
        langfuse_enabled=True,
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",
    )
    assert complete.has_langfuse_credentials is True
    assert complete.langfuse_configured is True
    assert complete.observability_exporters == ["langfuse"]


def test_observability_exporters_include_otlp_when_configured() -> None:
    settings = Settings(
        _env_file=None,
        observability_enabled=True,
        otel_exporter_otlp_endpoint="http://localhost:4318",
    )

    assert settings.observability_exporters == ["otlp"]


def test_invalid_otel_endpoint_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, otel_exporter_otlp_endpoint="not-a-url")


def test_production_requires_an_api_key_and_disables_debug() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="production", api_key=None)

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            environment="production",
            api_key="secret",
            debug=True,
        )

    settings = Settings(
        _env_file=None,
        environment="production",
        api_key="secret",
        debug=False,
    )
    assert settings.has_api_key is True


def test_database_url_is_normalized_and_validated() -> None:
    postgres = Settings(_env_file=None, database_url="postgresql://user:pw@db:5432/app")
    assert postgres.database_url == "postgresql+asyncpg://user:pw@db:5432/app"

    sqlite = Settings(_env_file=None, database_url="sqlite:///./data/test.db")
    assert sqlite.database_url == "sqlite+aiosqlite:///./data/test.db"

    with pytest.raises(ValidationError):
        Settings(_env_file=None, database_url="mysql://user:pw@db/app")
