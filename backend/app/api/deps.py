"""FastAPI dependencies backed by application state."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings
from app.llm.catalog import ModelCatalog
from app.llm.registry import ModelRegistry
from app.llm.service import OpenRouterLLMService
from app.mcp.client import MCPClientService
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


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
ModelCatalogDep = Annotated[ModelCatalog, Depends(get_model_catalog)]
ModelRegistryDep = Annotated[ModelRegistry, Depends(get_model_registry)]
LLMServiceDep = Annotated[OpenRouterLLMService, Depends(get_llm_service)]
RAGServiceDep = Annotated[RAGService, Depends(get_rag_service)]
MCPServiceDep = Annotated[MCPClientService, Depends(get_mcp_service)]
