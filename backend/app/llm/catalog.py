"""OpenRouter model catalog access with an in-process cache.

The catalog is public and is used only to validate configured model IDs and
discover which optional capabilities (tools, structured output) are advertised.
Capabilities are never guessed when validation is disabled or the catalog is
unreachable.
"""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import Settings
from app.core.errors import CatalogUnavailableError, sanitize_provider_message
from app.core.logging import get_logger
from app.llm.types import ModelCapabilities

logger = get_logger(__name__)


class CatalogModel(BaseModel):
    """Subset of the OpenRouter model catalog we rely on."""

    model_config = ConfigDict(extra="ignore")

    id: str
    name: str | None = None
    context_length: int | None = None
    supported_parameters: list[str] = Field(default_factory=list)
    pricing: dict[str, Any] = Field(default_factory=dict)
    architecture: dict[str, Any] = Field(default_factory=dict)


class CatalogResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data: list[CatalogModel] = Field(default_factory=list)


class ModelCatalog:
    """Fetch and cache ``https://openrouter.ai/api/v1/models``."""

    def __init__(self, settings: Settings, *, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._client = client
        self._owns_client = client is None
        self._models: dict[str, CatalogModel] = {}
        self._fetched_at: float | None = None
        self._last_error: str | None = None
        self._lock = asyncio.Lock()

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def has_cache(self) -> bool:
        return bool(self._models)

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._settings.openrouter_timeout_seconds,
                headers={
                    "User-Agent": f"{self._settings.app_name}/{self._settings.app_version}",
                    "Accept": "application/json",
                },
            )
        return self._client

    def _cache_is_fresh(self) -> bool:
        if self._fetched_at is None:
            return False
        ttl = self._settings.openrouter_catalog_cache_seconds
        return (time.monotonic() - self._fetched_at) < ttl

    async def _fetch(self, *, refresh: bool = False) -> None:
        if not refresh and self._cache_is_fresh():
            return

        async with self._lock:
            if not refresh and self._cache_is_fresh():
                return

            try:
                client = await self._get_client()
                response = await client.get(self._settings.openrouter_catalog_url)
                response.raise_for_status()
                payload = CatalogResponse.model_validate(response.json())
                models = {model.id: model for model in payload.data}
                if not models:
                    raise ValueError("OpenRouter catalog returned no models")
                self._models = models
                self._fetched_at = time.monotonic()
                self._last_error = None
                logger.info("model_catalog_refreshed", extra={"model_count": len(models)})
            except Exception as exc:
                sanitized = sanitize_provider_message(exc, limit=300)
                self._last_error = sanitized
                if self._models:
                    logger.warning(
                        "model_catalog_refresh_failed_using_stale_cache",
                        extra={"error": sanitized},
                    )
                    return
                raise CatalogUnavailableError(
                    "Unable to load the OpenRouter model catalog.",
                    details={"error": sanitized},
                ) from exc

    async def ping(self, *, refresh: bool = False) -> bool:
        await self._fetch(refresh=refresh)
        return True

    async def list_models(self, *, refresh: bool = False) -> list[CatalogModel]:
        await self._fetch(refresh=refresh)
        return list(self._models.values())

    async def get_model(self, model_id: str, *, refresh: bool = False) -> CatalogModel | None:
        await self._fetch(refresh=refresh)
        return self._models.get(model_id)

    @staticmethod
    def capabilities_for_model(model: CatalogModel) -> ModelCapabilities:
        parameters = set(model.supported_parameters)
        return ModelCapabilities(
            tool_calling="tools" in parameters,
            structured_output="structured_outputs" in parameters,
            json_mode="response_format" in parameters,
            source="catalog",
            verified_at=datetime.now(tz=UTC),
            supported_parameters=tuple(sorted(parameters)),
        )

    async def capabilities(
        self, model_id: str, *, refresh: bool = False
    ) -> ModelCapabilities:
        model = await self.get_model(model_id, refresh=refresh)
        if model is None:
            return ModelCapabilities(source="not_in_catalog")
        return self.capabilities_for_model(model)

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None
