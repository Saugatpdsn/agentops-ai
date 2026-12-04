"""Semantic-cache analytics and administration endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import CacheServiceDep
from app.schemas import CacheClearResponse, CacheStatsResponse
from app.schemas.mappers import cache_stats_response

router = APIRouter(tags=["cache"], prefix="/cache")


@router.get("/stats", response_model=CacheStatsResponse)
async def stats(service: CacheServiceDep) -> CacheStatsResponse:
    return cache_stats_response(await service.stats())


@router.post("/clear", response_model=CacheClearResponse)
async def clear(service: CacheServiceDep) -> CacheClearResponse:
    return CacheClearResponse(deleted=await service.clear())
