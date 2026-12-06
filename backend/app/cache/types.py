"""Phase 5 semantic-cache domain types."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CacheRecord:
    """One vector-search result from the cache store."""

    key: str
    payload: dict[str, Any]
    similarity: float
    created_at: float
    hit_count: int = 0


@dataclass(frozen=True)
class CacheLookup:
    """Outcome of a semantic-cache lookup."""

    hit: bool
    reason: str
    record: CacheRecord | None = None
    similarity: float | None = None
    latency_ms: float = 0.0
    available: bool = True
    # Kept so a miss can be stored without embedding the question twice.
    vector: list[float] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class CacheStoreStats:
    """Raw counters and entry count from the backing store."""

    available: bool
    hits: int = 0
    misses: int = 0
    stores: int = 0
    errors: int = 0
    entries: int | None = None


@dataclass(frozen=True)
class CacheStats:
    """Cache configuration plus analytics for the API."""

    enabled: bool
    available: bool
    backend: str
    index: str
    ttl_seconds: int
    similarity_threshold: float
    prompt_version: str
    hits: int = 0
    misses: int = 0
    stores: int = 0
    errors: int = 0
    entries: int | None = None
    tenant_isolation: bool = True

    @property
    def hit_rate(self) -> float | None:
        total = self.hits + self.misses
        if total == 0:
            return None
        return round(self.hits / total, 4)


@dataclass(frozen=True)
class CacheEntry:
    """Privacy-safe metadata for one cached answer."""

    key: str
    namespace: str
    model: str
    prompt_version: str
    created_at: float
    hit_count: int
    answer_chars: int
    ttl_seconds: int | None = None

    @property
    def age_seconds(self) -> float | None:
        if self.created_at <= 0:
            return None
        return max(0.0, round(time.time() - self.created_at, 2))
