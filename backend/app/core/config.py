"""Environment-backed application settings.

Secrets are held as ``SecretStr`` and are never serialized by the API.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator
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

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        normalized = value.upper().strip()
        if normalized not in _VALID_LOG_LEVELS:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(_VALID_LOG_LEVELS)}")
        return normalized

    @field_validator("api_prefix")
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
        mode="before",
    )
    @classmethod
    def _empty_model_to_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("openrouter_api_key", mode="before")
    @classmethod
    def _empty_key_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("openrouter_base_url", "openrouter_catalog_url")
    @classmethod
    def _validate_http_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        parsed = urlparse(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("URL must be an absolute http(s) URL")
        return normalized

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
