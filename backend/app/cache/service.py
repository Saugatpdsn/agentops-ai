"""Semantic-cache policy on top of a vector store.

The cache is intentionally fail-open: a Redis outage degrades to uncached
answers instead of failing user requests. Only explicit admin endpoints report
cache errors.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from app.cache.store import VectorCacheStore
from app.cache.types import CacheEntry, CacheLookup, CacheStats
from app.core.config import Settings
from app.core.context import get_tenant_id
from app.core.errors import CacheDisabledError, CacheUnavailableError
from app.core.logging import get_logger
from app.observability.service import ObservabilityService
from app.rag.embeddings import EmbeddingProvider
from app.rag.prompts import rag_prompt_version

logger = get_logger(__name__)

BACKEND = "redis-stack"


class SemanticCacheService:
    """Embedding-similarity cache with TTL, versions, and analytics."""

    def __init__(
        self,
        settings: Settings,
        embeddings: EmbeddingProvider,
        *,
        store: VectorCacheStore | None = None,
        observability: ObservabilityService | None = None,
    ) -> None:
        self._settings = settings
        self._embeddings = embeddings
        self._store = store
        self._observability = observability or ObservabilityService(settings, enabled=False)
        if self._store is None and settings.semantic_cache_enabled:
            # Imported lazily so a disabled cache does not require the redis
            # package to be importable in minimal deployments.
            from app.cache.redis_store import RedisVectorCacheStore

            self._store = RedisVectorCacheStore(settings)

    @property
    def enabled(self) -> bool:
        return self._settings.semantic_cache_enabled and self._store is not None

    @property
    def index(self) -> str:
        return self._settings.semantic_cache_index

    @property
    def ttl_seconds(self) -> int:
        return self._settings.semantic_cache_ttl_seconds

    @property
    def similarity_threshold(self) -> float:
        return self._settings.semantic_cache_similarity_threshold

    @property
    def prompt_version(self) -> str:
        return self._settings.semantic_cache_prompt_version or rag_prompt_version()

    @property
    def model(self) -> str:
        return self._settings.answer_model or "unconfigured"

    def _scoped_namespace(self, namespace: str) -> str:
        """Prevent cross-tenant cache reads when isolation is enabled."""

        if not self._settings.semantic_cache_tenant_isolation:
            return namespace
        tenant = get_tenant_id().strip() or "public"
        return f"{namespace}:tenant:{tenant}"

    async def lookup(
        self,
        namespace: str,
        question: str,
        *,
        model: str | None = None,
        context_hash: str,
        params_hash: str,
    ) -> CacheLookup:
        """Look up an answer by embedding plus version filters."""

        namespace = self._scoped_namespace(namespace)
        with self._observability.span(
            "cache.lookup",
            attributes={
                "cache.namespace": namespace,
                "cache.model": model or self.model,
                "cache.threshold": self.similarity_threshold,
            },
            metadata={"namespace": namespace},
        ) as span:
            if not self.enabled:
                span.set_attribute("cache.reason", "disabled")
                self._observability.record_cache(
                    hit=False, reason="disabled", latency_ms=0.0
                )
                return CacheLookup(hit=False, reason="disabled", available=False)
            clean_question = question.strip()
            if not clean_question:
                span.set_attribute("cache.reason", "empty")
                self._observability.record_cache(
                    hit=False, reason="empty", latency_ms=0.0
                )
                return CacheLookup(hit=False, reason="empty", available=True)

            started = time.perf_counter()
            try:
                vector = await self._embeddings.embed_query(clean_question)
                record = await self._store.search(
                    vector,
                    namespace=namespace,
                    model=model or self.model,
                    prompt_version=self.prompt_version,
                    context_hash=context_hash,
                    params_hash=params_hash,
                )
                latency_ms = round((time.perf_counter() - started) * 1000, 2)
                if record is None:
                    await self._store.record_miss()
                    span.set_attribute("cache.reason", "miss")
                    span.set_attribute("cache.hit", False)
                    span.set_attribute("cache.latency_ms", latency_ms)
                    self._observability.record_cache(
                        hit=False, reason="miss", latency_ms=latency_ms
                    )
                    return CacheLookup(
                        hit=False,
                        reason="miss",
                        latency_ms=latency_ms,
                        vector=vector,
                    )
                if record.similarity < self.similarity_threshold:
                    await self._store.record_miss()
                    span.set_attribute("cache.reason", "below_threshold")
                    span.set_attribute("cache.hit", False)
                    span.set_attribute("cache.similarity", record.similarity)
                    span.set_attribute("cache.latency_ms", latency_ms)
                    self._observability.record_cache(
                        hit=False,
                        reason="below_threshold",
                        latency_ms=latency_ms,
                        similarity=record.similarity,
                    )
                    return CacheLookup(
                        hit=False,
                        reason="below_threshold",
                        record=record,
                        similarity=record.similarity,
                        latency_ms=latency_ms,
                        vector=vector,
                    )
                await self._store.record_hit(record.key)
                span.set_attribute("cache.reason", "hit")
                span.set_attribute("cache.hit", True)
                span.set_attribute("cache.similarity", record.similarity)
                span.set_attribute("cache.latency_ms", latency_ms)
                self._observability.record_cache(
                    hit=True,
                    reason="hit",
                    latency_ms=latency_ms,
                    similarity=record.similarity,
                )
                logger.info(
                    "semantic_cache_hit",
                    extra={
                        "namespace": namespace,
                        "similarity": round(record.similarity, 4),
                        "latency_ms": latency_ms,
                    },
                )
                return CacheLookup(
                    hit=True,
                    reason="hit",
                    record=record,
                    similarity=record.similarity,
                    latency_ms=latency_ms,
                    vector=vector,
                )
            except Exception as exc:
                latency_ms = round((time.perf_counter() - started) * 1000, 2)
                await self._safe_record_error()
                span.record_error(exc)
                span.set_attribute("cache.reason", "unavailable")
                span.set_attribute("cache.latency_ms", latency_ms)
                self._observability.record_cache(
                    hit=False, reason="unavailable", latency_ms=latency_ms
                )
                logger.warning(
                    "semantic_cache_lookup_failed",
                    extra={
                        "namespace": namespace,
                        "error": type(exc).__name__,
                        "latency_ms": latency_ms,
                    },
                )
                return CacheLookup(
                    hit=False,
                    reason="unavailable",
                    available=False,
                    latency_ms=latency_ms,
                )

    async def store(
        self,
        namespace: str,
        question: str,
        *,
        model: str | None = None,
        context_hash: str,
        params_hash: str,
        payload: dict[str, Any],
        vector: Sequence[float] | None = None,
    ) -> bool:
        """Store one answer. Failures are logged and never break the request."""

        namespace = self._scoped_namespace(namespace)
        with self._observability.span(
            "cache.store",
            attributes={
                "cache.namespace": namespace,
                "cache.model": model or self.model,
                "cache.ttl_seconds": self.ttl_seconds,
            },
            metadata={"namespace": namespace},
        ) as span:
            if not self.enabled:
                span.set_attribute("cache.stored", False)
                span.set_attribute("cache.reason", "disabled")
                return False
            clean_question = question.strip()
            if not clean_question:
                span.set_attribute("cache.stored", False)
                span.set_attribute("cache.reason", "empty")
                return False

            try:
                effective_vector = (
                    list(vector)
                    if vector is not None
                    else await self._embeddings.embed_query(clean_question)
                )
                await self._store.store(
                    vector=effective_vector,
                    namespace=namespace,
                    model=model or self.model,
                    prompt_version=self.prompt_version,
                    context_hash=context_hash,
                    params_hash=params_hash,
                    payload=payload,
                    ttl_seconds=self.ttl_seconds,
                )
                span.set_attribute("cache.stored", True)
                logger.info(
                    "semantic_cache_stored",
                    extra={
                        "namespace": namespace,
                        "ttl_seconds": self.ttl_seconds,
                    },
                )
                return True
            except Exception as exc:
                await self._safe_record_error()
                span.record_error(exc)
                span.set_attribute("cache.stored", False)
                logger.warning(
                    "semantic_cache_store_failed",
                    extra={"namespace": namespace, "error": type(exc).__name__},
                )
                return False

    async def stats(self) -> CacheStats:
        if not self.enabled:
            return CacheStats(
                enabled=False,
                available=False,
                backend=BACKEND,
                index=self.index,
                ttl_seconds=self.ttl_seconds,
                similarity_threshold=self.similarity_threshold,
                prompt_version=self.prompt_version,
                tenant_isolation=self._settings.semantic_cache_tenant_isolation,
            )
        try:
            raw = await self._store.stats()
        except Exception as exc:
            logger.warning(
                "semantic_cache_stats_failed",
                extra={"error": type(exc).__name__},
            )
            return CacheStats(
                enabled=True,
                available=False,
                backend=BACKEND,
                index=self.index,
                ttl_seconds=self.ttl_seconds,
                similarity_threshold=self.similarity_threshold,
                prompt_version=self.prompt_version,
                tenant_isolation=self._settings.semantic_cache_tenant_isolation,
            )
        return CacheStats(
            enabled=True,
            available=raw.available,
            backend=BACKEND,
            index=self.index,
            ttl_seconds=self.ttl_seconds,
            similarity_threshold=self.similarity_threshold,
            prompt_version=self.prompt_version,
            hits=raw.hits,
            misses=raw.misses,
            stores=raw.stores,
            errors=raw.errors,
            entries=raw.entries,
            tenant_isolation=self._settings.semantic_cache_tenant_isolation,
        )

    async def entries(self, *, limit: int = 50) -> list[CacheEntry]:
        if not self.enabled:
            return []
        try:
            return await self._store.list_entries(limit=limit)
        except Exception as exc:
            logger.warning(
                "semantic_cache_entries_failed",
                extra={"error": type(exc).__name__},
            )
            raise CacheUnavailableError(
                "The semantic cache is enabled but Redis is unavailable.",
                details={"index": self.index},
            ) from exc

    async def delete_entry(self, key: str) -> bool:
        if not self.enabled:
            raise CacheDisabledError(
                "The semantic cache is disabled. Set SEMANTIC_CACHE_ENABLED=true."
            )
        try:
            deleted = await self._store.delete_entry(key)
        except Exception as exc:
            logger.warning(
                "semantic_cache_delete_entry_failed",
                extra={"error": type(exc).__name__},
            )
            raise CacheUnavailableError(
                "The semantic cache is enabled but Redis is unavailable.",
                details={"index": self.index},
            ) from exc
        if deleted:
            logger.info("semantic_cache_entry_deleted", extra={"key": key})
        return deleted

    async def clear(self) -> int:
        if not self.enabled:
            raise CacheDisabledError(
                "The semantic cache is disabled. Set SEMANTIC_CACHE_ENABLED=true."
            )
        try:
            deleted = await self._store.clear()
        except Exception as exc:
            logger.warning(
                "semantic_cache_clear_failed",
                extra={"error": type(exc).__name__},
            )
            raise CacheUnavailableError(
                "The semantic cache is enabled but Redis is unavailable.",
                details={"index": self.index},
            ) from exc
        logger.info("semantic_cache_cleared", extra={"deleted": deleted})
        return deleted

    async def health(self) -> tuple[bool, str]:
        if not self.enabled:
            return False, "disabled"
        return await self._store.health()

    async def _safe_record_error(self) -> None:
        try:
            await self._store.record_error()
        except Exception:  # pragma: no cover - Redis is already failing
            return None

    async def aclose(self) -> None:
        if self._store is not None:
            await self._store.aclose()
