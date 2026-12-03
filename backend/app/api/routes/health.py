"""Health and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Response

from app.api.deps import SettingsDep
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
async def readiness(settings: SettingsDep, response: Response) -> ReadinessResponse:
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
    ready = all(check.ok for check in checks)
    if not ready:
        response.status_code = 503
    return ReadinessResponse(
        status="ready" if ready else "not_ready",
        checks=checks,
        request_id=get_request_id(),
    )
