"""Backing-store protocol for the semantic cache."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from app.cache.types import CacheEntry, CacheRecord, CacheStoreStats


class VectorCacheStore(Protocol):
    """Vector-capable cache backend.

    The service owns cache policy (thresholds, prompt versions, payloads); the
    store only performs vector search and counter updates.
    """

    @property
    def index_name(self) -> str: ...

    async def ensure_index(self, dimension: int) -> None: ...

    async def search(
        self,
        vector: Sequence[float],
        *,
        namespace: str,
        model: str,
        prompt_version: str,
        context_hash: str,
        params_hash: str,
    ) -> CacheRecord | None: ...

    async def store(
        self,
        *,
        vector: Sequence[float],
        namespace: str,
        model: str,
        prompt_version: str,
        context_hash: str,
        params_hash: str,
        payload: dict[str, Any],
        ttl_seconds: int,
    ) -> str: ...

    async def record_hit(self, key: str) -> None: ...

    async def record_miss(self) -> None: ...

    async def record_error(self) -> None: ...

    async def stats(self) -> CacheStoreStats: ...

    async def list_entries(self, *, limit: int = 50) -> list[CacheEntry]: ...

    async def delete_entry(self, key: str) -> bool: ...

    async def clear(self) -> int: ...

    async def health(self) -> tuple[bool, str]: ...

    async def aclose(self) -> None: ...
