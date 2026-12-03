"""AgentOps AI FastAPI application factory.

Phase 1 exposes the centralized OpenRouter gateway, model metadata, and health
endpoints. Later phases add RAG, MCP, LangGraph, caching, observability, evals,
and the Streamlit dashboard.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.errors import register_exception_handlers
from app.api.routes import chat, health, info
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.core.request_context import RequestContextMiddleware
from app.llm.catalog import ModelCatalog
from app.llm.registry import ModelRegistry
from app.llm.service import OpenRouterLLMService

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the ASGI application. Accepts settings so tests can isolate config."""

    settings = settings or get_settings()
    configure_logging(settings.log_level)

    catalog = ModelCatalog(settings)
    registry = ModelRegistry(settings, catalog)
    llm_service = OpenRouterLLMService(settings, registry, catalog)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        logger.info(
            "app_started",
            extra={
                "service": settings.app_name,
                "version": settings.app_version,
                "environment": settings.environment,
                "llm_configured": settings.has_openrouter_api_key
                and bool(settings.agent_model),
            },
        )
        try:
            yield
        finally:
            await llm_service.aclose()
            logger.info("app_stopped", extra={"service": settings.app_name})

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "AI knowledge assistant backend. Phase 1 provides the centralized "
            "OpenRouter LLM gateway with verified model capabilities."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.state.settings = settings
    app.state.model_catalog = catalog
    app.state.model_registry = registry
    app.state.llm_service = llm_service

    app.add_middleware(RequestContextMiddleware)
    origins = settings.cors_origin_list
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials="*" not in origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    app.include_router(health.router)
    app.include_router(info.router, prefix=settings.api_prefix)
    app.include_router(chat.router, prefix=settings.api_prefix)

    register_exception_handlers(app)

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "name": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
        }

    return app


app = create_app()
