"""FastAPI dependencies backed by application state."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from app.agent.service import AgentService
from app.cache.service import SemanticCacheService
from app.core.config import Settings
from app.evaluations.service import EvaluationService
from app.llm.catalog import ModelCatalog
from app.llm.registry import ModelRegistry
from app.llm.service import OpenRouterLLMService
from app.mcp.client import MCPClientService
from app.observability.service import ObservabilityService
from app.persistence.database import Database
from app.rag.service import RAGService


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_model_catalog(request: Request) -> ModelCatalog:
    return request.app.state.model_catalog


def get_model_registry(request: Request) -> ModelRegistry:
    return request.app.state.model_registry


def get_llm_service(request: Request) -> OpenRouterLLMService:
    return request.app.state.llm_service


def get_rag_service(request: Request) -> RAGService:
    return request.app.state.rag_service


def get_mcp_service(request: Request) -> MCPClientService:
    return request.app.state.mcp_service


def get_agent_service(request: Request) -> AgentService:
    return request.app.state.agent_service


def get_cache_service(request: Request) -> SemanticCacheService:
    return request.app.state.cache_service


def get_observability_service(request: Request) -> ObservabilityService:
    return request.app.state.observability


def get_evaluations_service(request: Request) -> EvaluationService:
    return request.app.state.evaluations_service


def get_database(request: Request) -> Database:
    return request.app.state.database


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
ModelCatalogDep = Annotated[ModelCatalog, Depends(get_model_catalog)]
ModelRegistryDep = Annotated[ModelRegistry, Depends(get_model_registry)]
LLMServiceDep = Annotated[OpenRouterLLMService, Depends(get_llm_service)]
RAGServiceDep = Annotated[RAGService, Depends(get_rag_service)]
MCPServiceDep = Annotated[MCPClientService, Depends(get_mcp_service)]
AgentServiceDep = Annotated[AgentService, Depends(get_agent_service)]
CacheServiceDep = Annotated[SemanticCacheService, Depends(get_cache_service)]
ObservabilityDep = Annotated[ObservabilityService, Depends(get_observability_service)]
EvaluationsServiceDep = Annotated[
    EvaluationService, Depends(get_evaluations_service)
]
DatabaseDep = Annotated[Database, Depends(get_database)]
