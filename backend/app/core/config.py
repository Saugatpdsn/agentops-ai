"""Environment-backed application settings.

Secrets are held as ``SecretStr`` and are never serialized by the API.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_VALID_LOG_LEVELS = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables and ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "AgentOps AI"
    app_version: str = "0.1.0"
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = False
    log_level: str = "INFO"
    api_prefix: str = "/api/v1"
    cors_origins: str = "http://localhost:8501"

    # OpenRouter
    openrouter_api_key: SecretStr | None = None
    openrouter_model: str | None = None
    openrouter_answer_model: str | None = None
    openrouter_evaluation_model: str | None = None
    openrouter_fallback_model: str | None = None
    openrouter_allow_fallback: bool = True
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_site_url: str = "http://localhost:8000"
    openrouter_app_name: str = "AgentOps AI"
    openrouter_timeout_seconds: float = Field(default=120.0, gt=0, le=600)
    openrouter_max_retries: int = Field(default=2, ge=0, le=10)
    openrouter_validate_models: bool = True
    openrouter_catalog_url: str = "https://openrouter.ai/api/v1/models"
    openrouter_catalog_cache_seconds: int = Field(default=600, ge=0)
    openrouter_default_temperature: float = Field(default=0.0, ge=0, le=2)
    openrouter_default_max_tokens: int | None = Field(default=None, ge=1)

    # RAG / knowledge base (Phase 2)
    rag_enabled: bool = True
    chroma_path: str = "./data/chroma"
    chroma_host: str | None = None
    chroma_port: int = Field(default=8000, ge=1, le=65_535)
    chroma_ssl: bool = False
    chroma_collection: str = "agentops_documents"
    embedding_provider: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: str = "./data/embeddings"
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    rag_chunk_size: int = Field(default=900, ge=100, le=8000)
    rag_chunk_overlap: int = Field(default=150, ge=0, le=4000)
    rag_top_k: int = Field(default=4, ge=1, le=50)
    rag_max_top_k: int = Field(default=20, ge=1, le=100)
    rag_min_similarity: float = Field(default=0.0, ge=-1, le=1)
    rag_max_context_chars: int = Field(default=12_000, ge=1000, le=200_000)
    rag_max_document_chars: int = Field(default=2_000_000, ge=1000, le=50_000_000)
    rag_max_upload_bytes: int = Field(default=10_000_000, ge=1000, le=100_000_000)
    rag_citation_excerpt_chars: int = Field(default=320, ge=80, le=2000)
    rag_answer_max_tokens: int | None = Field(default=None, ge=1, le=100_000)

    # MCP / tool servers (Phase 3)
    mcp_enabled: bool = True
    mcp_knowledge_enabled: bool = True
    mcp_research_enabled: bool = True
    mcp_connect_timeout_seconds: float = Field(default=10.0, gt=0, le=120)
    mcp_tool_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    mcp_tool_cache_seconds: int = Field(default=300, ge=0, le=86_400)
    mcp_server_api_base_url: str = "http://127.0.0.1:8000"
    mcp_server_api_prefix: str = "/api/v1"
    mcp_server_http_timeout_seconds: float = Field(default=15.0, gt=0, le=120)
    mcp_research_allow_private_hosts: bool = False
    mcp_research_timeout_seconds: float = Field(default=15.0, gt=0, le=120)
    mcp_research_max_bytes: int = Field(default=2_000_000, ge=1000, le=50_000_000)
    mcp_research_max_chars: int = Field(default=20_000, ge=1000, le=200_000)
    mcp_research_user_agent: str = "AgentOpsAI/0.1 (+local research tool)"

    # LangGraph agent (Phase 4)
    agent_enabled: bool = True
    agent_max_steps: int = Field(default=4, ge=1, le=12)

    # Semantic cache (Phase 5)
    semantic_cache_enabled: bool = False
    redis_url: str = "redis://localhost:6379/0"
    semantic_cache_index: str = "agentops_semantic_cache"
    semantic_cache_key_prefix: str = "agentops:cache"
    semantic_cache_ttl_seconds: int = Field(default=86_400, ge=60, le=2_592_000)
    semantic_cache_similarity_threshold: float = Field(default=0.95, ge=0.0, le=1.0)
    semantic_cache_timeout_seconds: float = Field(default=1.5, gt=0, le=30)
    semantic_cache_prompt_version: str | None = None
    # Tenant/user namespacing of cached answers. Disabling this is only safe for
    # single-tenant local deployments.
    semantic_cache_tenant_isolation: bool = True

    # Observability (Phase 6)
    observability_enabled: bool = False
    observability_capture_content: bool = False
    observability_timeout_seconds: float = Field(default=5.0, gt=0, le=60)
    # Privacy-safe in-process trace buffer used by the dashboard. It records
    # span metadata only; content capture still follows OBSERVABILITY_CAPTURE_CONTENT.
    observability_local_traces: bool = True
    observability_local_trace_limit: int = Field(default=200, ge=10, le=5_000)
    otel_service_name: str = "agentops-ai"
    otel_exporter_otlp_endpoint: str | None = None
    otel_exporter_otlp_headers: str | None = None
    otel_traces_sampler_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    otel_metrics_enabled: bool = True
    otel_metrics_export_interval_ms: int = Field(default=60_000, ge=1_000, le=3_600_000)
    langfuse_enabled: bool = False
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_environment: str | None = None
    langfuse_release: str | None = None

    # Evaluations (Phase 7)
    evaluations_enabled: bool = True
    evaluations_llm_judge_default: bool = False
    evaluations_ragas_enabled: bool = False
    evaluations_data_dir: str = "./data/evaluations"
    evaluations_max_batch_size: int = Field(default=100, ge=1, le=1_000)
    evaluations_max_history: int = Field(default=1_000, ge=10, le=100_000)
    evaluations_regression_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    evaluations_pass_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    # Persistence (Phase 9)
    database_url: str | None = None
    database_auto_create: bool = False
    database_echo: bool = False

    # API protection (Phase 9)
    api_key: SecretStr | None = None
    api_key_header: str = "X-API-Key"
    rate_limit_enabled: bool = False
    rate_limit_requests: int = Field(default=120, ge=1, le=100_000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=86_400)

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        normalized = value.upper().strip()
        if normalized not in _VALID_LOG_LEVELS:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(_VALID_LOG_LEVELS)}")
        return normalized

    @field_validator("api_prefix", "mcp_server_api_prefix")
    @classmethod
    def _validate_api_prefix(cls, value: str) -> str:
        prefix = value.strip()
        if prefix and not prefix.startswith("/"):
            raise ValueError("API_PREFIX must start with '/'")
        return prefix.rstrip("/")

    @field_validator("cors_origins")
    @classmethod
    def _validate_cors_origins(cls, value: str) -> str:
        return value.strip()

    @field_validator(
        "openrouter_model",
        "openrouter_answer_model",
        "openrouter_evaluation_model",
        "openrouter_fallback_model",
        "langfuse_environment",
        "langfuse_release",
        mode="before",
    )
    @classmethod
    def _empty_model_to_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator(
        "openrouter_api_key",
        "langfuse_public_key",
        "langfuse_secret_key",
        "api_key",
        mode="before",
    )
    @classmethod
    def _empty_key_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "openrouter_default_max_tokens",
        "rag_answer_max_tokens",
        mode="before",
    )
    @classmethod
    def _empty_token_limit_to_none(cls, value: object) -> object:
        """Treat blank optional integer settings as unset.

        ``.env.example`` intentionally ships these keys with empty values so
        users can discover them without forcing a token limit. An empty string
        would otherwise fail integer parsing and prevent the app from starting.
        """

        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("database_url", mode="before")
    @classmethod
    def _empty_database_url_to_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            if stripped.startswith("postgresql://") or stripped.startswith("postgres://"):
                stripped = "postgresql+asyncpg://" + stripped.split("://", 1)[1]
            if stripped.startswith("sqlite:///"):
                stripped = "sqlite+aiosqlite:///" + stripped.split(":///", 1)[1]
            return stripped
        return value

    @field_validator("database_url")
    @classmethod
    def _validate_database_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlparse(value)
        if not parsed.scheme.startswith(("postgresql", "sqlite")):
            raise ValueError(
                "DATABASE_URL must use postgresql+asyncpg://, postgresql://, "
                "sqlite+aiosqlite:///, or sqlite:///"
            )
        return value

    @field_validator("api_key_header")
    @classmethod
    def _validate_api_key_header(cls, value: str) -> str:
        header = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9-]{1,64}", header):
            raise ValueError("API_KEY_HEADER must be a valid HTTP header name")
        return header

    @field_validator("otel_exporter_otlp_endpoint", mode="before")
    @classmethod
    def _empty_endpoint_to_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("otel_exporter_otlp_headers", mode="before")
    @classmethod
    def _empty_headers_to_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator(
        "openrouter_base_url",
        "openrouter_catalog_url",
        "mcp_server_api_base_url",
        "langfuse_host",
    )
    @classmethod
    def _validate_http_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        parsed = urlparse(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("URL must be an absolute http(s) URL")
        return normalized

    @field_validator("otel_exporter_otlp_endpoint")
    @classmethod
    def _validate_optional_http_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return cls._validate_http_url(value)

    @field_validator("embedding_provider")
    @classmethod
    def _validate_embedding_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized != "fastembed":
            raise ValueError("EMBEDDING_PROVIDER must be 'fastembed'")
        return normalized

    @field_validator("chroma_path", "embedding_cache_dir")
    @classmethod
    def _validate_local_path(cls, value: str) -> str:
        path = value.strip()
        if not path:
            raise ValueError("Path must not be empty")
        return path

    @field_validator("chroma_collection")
    @classmethod
    def _validate_collection_name(cls, value: str) -> str:
        name = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{1,61}[A-Za-z0-9]", name):
            raise ValueError(
                "CHROMA_COLLECTION must be 3-63 characters using letters, digits, "
                "underscores, or hyphens, and must start and end with a letter or digit"
            )
        return name

    @field_validator("redis_url")
    @classmethod
    def _validate_redis_url(cls, value: str) -> str:
        url = value.strip()
        parsed = urlparse(url)
        if parsed.scheme not in {"redis", "rediss"} or not parsed.netloc:
            raise ValueError("REDIS_URL must be an absolute redis:// or rediss:// URL")
        return url

    @field_validator("semantic_cache_index")
    @classmethod
    def _validate_cache_index(cls, value: str) -> str:
        name = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
            raise ValueError(
                "SEMANTIC_CACHE_INDEX must be 1-64 characters using letters, digits, "
                "underscores, or hyphens, and must start with a letter or digit"
            )
        return name

    @field_validator("semantic_cache_key_prefix")
    @classmethod
    def _validate_cache_prefix(cls, value: str) -> str:
        prefix = value.strip().rstrip(":")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9:_-]{0,127}", prefix):
            raise ValueError(
                "SEMANTIC_CACHE_KEY_PREFIX must be 1-128 characters using letters, "
                "digits, colons, underscores, or hyphens"
            )
        return prefix

    @field_validator("semantic_cache_prompt_version", mode="before")
    @classmethod
    def _empty_prompt_version_to_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @model_validator(mode="after")
    def _validate_rag_limits(self) -> Settings:
        if self.rag_chunk_overlap >= self.rag_chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE")
        if self.rag_top_k > self.rag_max_top_k:
            raise ValueError("RAG_TOP_K must not exceed RAG_MAX_TOP_K")
        if self.environment == "production":
            if not self.has_api_key:
                raise ValueError(
                    "API_KEY must be set when ENVIRONMENT=production. The API must "
                    "not be exposed without authentication."
                )
            if self.debug:
                raise ValueError("DEBUG must be false when ENVIRONMENT=production")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]
        return origins or ["http://localhost:8501"]

    @property
    def has_openrouter_api_key(self) -> bool:
        return self.openrouter_api_key is not None and bool(
            self.openrouter_api_key.get_secret_value().strip()
        )

    @property
    def has_langfuse_credentials(self) -> bool:
        if self.langfuse_public_key is None or self.langfuse_secret_key is None:
            return False
        return bool(
            self.langfuse_public_key.get_secret_value().strip()
            and self.langfuse_secret_key.get_secret_value().strip()
        )

    @property
    def langfuse_configured(self) -> bool:
        return self.langfuse_enabled and self.has_langfuse_credentials

    @property
    def has_api_key(self) -> bool:
        return self.api_key is not None and bool(self.api_key.get_secret_value().strip())

    @property
    def database_configured(self) -> bool:
        return bool(self.database_url)

    @property
    def evaluations_judge_available(self) -> bool:
        return self.has_openrouter_api_key and bool(self.evaluation_model)

    @property
    def observability_exporters(self) -> list[str]:
        exporters: list[str] = []
        if self.langfuse_configured:
            exporters.append("langfuse")
        if self.observability_enabled and self.otel_exporter_otlp_endpoint:
            exporters.append("otlp")
        return exporters

    @property
    def agent_model(self) -> str | None:
        return self.openrouter_model

    @property
    def answer_model(self) -> str | None:
        return self.openrouter_answer_model or self.openrouter_model

    @property
    def evaluation_model(self) -> str | None:
        return self.openrouter_evaluation_model or self.openrouter_model

    @property
    def fallback_model(self) -> str | None:
        return self.openrouter_fallback_model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""

    return Settings()


def reset_settings_cache() -> None:
    """Clear the settings cache. Intended for tests and reload workflows."""

    get_settings.cache_clear()


def logging_level(settings: Settings) -> int:
    """Convert the configured log level to a stdlib logging level."""

    return getattr(logging, settings.log_level, logging.INFO)
