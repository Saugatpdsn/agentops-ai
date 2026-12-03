"""Application information and model catalog endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query

from app.api.deps import ModelRegistryDep, SettingsDep
from app.schemas import (
    FeatureFlags,
    InfoResponse,
    LLMInfo,
    ModelListResponse,
)
from app.schemas.mappers import model_list_response

router = APIRouter(tags=["system"])


@router.get("/info", response_model=InfoResponse)
async def info(settings: SettingsDep) -> InfoResponse:
    return InfoResponse(
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        api_prefix=settings.api_prefix,
        llm=LLMInfo(
            configured=settings.has_openrouter_api_key and bool(settings.agent_model),
            agent_model=settings.agent_model,
            answer_model=settings.answer_model,
            evaluation_model=settings.evaluation_model,
            fallback_model=settings.fallback_model,
            allow_fallback=settings.openrouter_allow_fallback,
            base_url=settings.openrouter_base_url,
            catalog_validation=settings.openrouter_validate_models,
        ),
        features=FeatureFlags(),
    )


@router.get("/models", response_model=ModelListResponse)
async def list_models(
    registry: ModelRegistryDep,
    refresh: bool = Query(default=False, description="Bypass the catalog cache"),
) -> ModelListResponse:
    description = await registry.describe_models(refresh=refresh)
    return model_list_response(description)
