"""Semantic-cache analytics and administration endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query

from app.api.deps import CacheServiceDep, ObservabilityDep
from app.schemas import (
    CacheAnalyticsResponse,
    CacheClearResponse,
    CacheDeleteEntryResponse,
    CacheEntriesResponse,
    CacheStatsResponse,
)
from app.schemas.mappers import (
    cache_analytics_response,
    cache_entries_response,
    cache_stats_response,
)

router = APIRouter(tags=["cache"], prefix="/cache")


@router.get("/stats", response_model=CacheStatsResponse)
async def stats(service: CacheServiceDep) -> CacheStatsResponse:
    return cache_stats_response(await service.stats())


@router.get("/entries", response_model=CacheEntriesResponse)
async def entries(
    service: CacheServiceDep,
    limit: int = Query(default=50, ge=1, le=500),
) -> CacheEntriesResponse:
    return cache_entries_response(await service.entries(limit=limit))


@router.delete("/entries/{key}", response_model=CacheDeleteEntryResponse)
async def delete_entry(key: str, service: CacheServiceDep) -> CacheDeleteEntryResponse:
    return CacheDeleteEntryResponse(key=key, deleted=await service.delete_entry(key))


@router.get("/analytics", response_model=CacheAnalyticsResponse)
async def analytics(
    service: CacheServiceDep,
    observability: ObservabilityDep,
    limit: int = Query(default=50, ge=1, le=500),
) -> CacheAnalyticsResponse:
    stats_value = await service.stats()
    entries_value = await service.entries(limit=limit)
    snapshot = observability.runtime_snapshot()
    return cache_analytics_response(
        stats_value,
        entries_value,
        snapshot.recent_cache_lookups,
    )


@router.post("/clear", response_model=CacheClearResponse)
async def clear(service: CacheServiceDep) -> CacheClearResponse:
    return CacheClearResponse(deleted=await service.clear())
