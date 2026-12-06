"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Response

from app.api.deps import CacheServiceDep, DatabaseDep, RAGServiceDep, SettingsDep
from app.core.context import get_request_id
from app.schemas import HealthResponse, ReadinessCheck, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(settings: SettingsDep) -> HealthResponse:
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        request_id=get_request_id(),
    )


@router.get("/health/ready", response_model=ReadinessResponse)
async def readiness(
    settings: SettingsDep,
    rag_service: RAGServiceDep,
    cache_service: CacheServiceDep,
    database: DatabaseDep,
    response: Response,
) -> ReadinessResponse:
    checks = [
        ReadinessCheck(
            name="openrouter_api_key",
            ok=settings.has_openrouter_api_key,
            detail="configured" if settings.has_openrouter_api_key else "missing",
        ),
        ReadinessCheck(
            name="agent_model",
            ok=bool(settings.agent_model),
            detail=settings.agent_model or "OPENROUTER_MODEL is not set",
        ),
    ]
    if settings.rag_enabled:
        rag_ok, rag_detail = await rag_service.health()
        checks.append(
            ReadinessCheck(
                name="knowledge_base",
                ok=rag_ok,
                detail=rag_detail,
            )
        )
    if settings.semantic_cache_enabled:
        cache_ok, cache_detail = await cache_service.health()
        checks.append(
            ReadinessCheck(
                name="semantic_cache",
                ok=cache_ok,
                detail=cache_detail,
            )
        )
    if database.enabled:
        database_ok, database_detail = await database.health()
        checks.append(
            ReadinessCheck(
                name="database",
                ok=database_ok,
                detail=database_detail,
            )
        )
    ready = all(check.ok for check in checks)
    if not ready:
        response.status_code = 503
    return ReadinessResponse(
        status="ready" if ready else "not_ready",
        checks=checks,
        request_id=get_request_id(),
    )
