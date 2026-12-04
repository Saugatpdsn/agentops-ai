"""Phase 5 semantic cache."""

from __future__ import annotations

from typing import Any

__all__ = [
    "CacheLookup",
    "CacheRecord",
    "CacheStats",
    "CacheStoreStats",
    "SemanticCacheService",
]


def __getattr__(name: str) -> Any:
    """Import cache classes lazily to avoid package import cycles."""

    if name == "SemanticCacheService":
        from app.cache.service import SemanticCacheService

        return SemanticCacheService
    if name in {"CacheLookup", "CacheRecord", "CacheStats", "CacheStoreStats"}:
        import app.cache.types as cache_types

        return getattr(cache_types, name)
    raise AttributeError(name)
