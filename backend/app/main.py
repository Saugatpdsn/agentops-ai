"""AgentOps AI FastAPI application factory.

Phase 1 exposes the centralized OpenRouter gateway, model metadata, and health
endpoints. Phase 2 adds local document ingestion, ChromaDB retrieval, and
grounded answers with citations. Phase 3 adds MCP server discovery and tool
invocation. Phase 4 adds a bounded LangGraph agent that orchestrates those
tools. Phase 5 adds a Redis semantic cache for grounded answers. Phase 6 adds
optional Langfuse and OpenTelemetry tracing and metrics. Later phases add
evaluations and the Streamlit dashboard.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent.service import AgentService
from app.api.errors import register_exception_handlers
from app.api.routes import (
    agent,
    cache,
    chat,
    evaluations,
    health,
    info,
    knowledge,
    mcp,
    rag,
)
from app.api.routes import observability as observability_routes
from app.cache.service import SemanticCacheService
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.core.request_context import RequestContextMiddleware
from app.core.security import ApiKeyMiddleware, RateLimitMiddleware
from app.evaluations.datasets import DatasetStore
from app.evaluations.repository import (
    MemoryEvaluationRepository,
    SqlEvaluationRepository,
)
from app.evaluations.service import EvaluationService
from app.llm.catalog import ModelCatalog
from app.llm.registry import ModelRegistry
from app.llm.service import OpenRouterLLMService
from app.mcp.client import MCPClientService
from app.observability.service import ObservabilityService
from app.persistence.database import Database
from app.rag.embeddings import build_embedding_provider
from app.rag.service import RAGService
from app.rag.store import ChromaChunkStore

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    observability: ObservabilityService | None = None,
) -> FastAPI:
    """Build the ASGI application. Accepts settings so tests can isolate config."""

    settings = settings or get_settings()
    configure_logging(settings.log_level)

    observability = observability or ObservabilityService(settings)
    catalog = ModelCatalog(settings)
    registry = ModelRegistry(settings, catalog)
    llm_service = OpenRouterLLMService(
        settings, registry, catalog, observability=observability
    )
    embeddings = build_embedding_provider(settings)
    rag_store = ChromaChunkStore(settings, embeddings)
    cache_service = SemanticCacheService(
        settings, embeddings, observability=observability
    )
    rag_service = RAGService(
        settings,
        rag_store,
        embeddings,
        llm_service,
        cache_service,
        observability=observability,
    )
    mcp_service = MCPClientService(
        settings, registry, observability=observability
    )
    agent_service = AgentService(
        settings, llm_service, mcp_service, observability=observability
    )
    database = Database(settings)
    if database.enabled:
        evaluation_repository = SqlEvaluationRepository(
            database, max_history=settings.evaluations_max_history
        )
        persistence_backend = database.backend
    else:
        evaluation_repository = MemoryEvaluationRepository(
            max_history=settings.evaluations_max_history
        )
        persistence_backend = "memory"
    evaluation_service = EvaluationService(
        settings,
        datasets=DatasetStore(settings.evaluations_data_dir),
        repository=evaluation_repository,
        llm=llm_service,
        persistence_backend=persistence_backend,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await database.init()
        logger.info(
            "app_started",
            extra={
                "service": settings.app_name,
                "version": settings.app_version,
                "environment": settings.environment,
                "llm_configured": settings.has_openrouter_api_key
                and bool(settings.agent_model),
                "rag_enabled": settings.rag_enabled,
                "embedding_model": settings.embedding_model,
                "mcp_enabled": settings.mcp_enabled,
                "mcp_servers": (
                    [server.name for server in mcp_service.servers]
                    if settings.mcp_enabled
                    else []
                ),
                "agent_enabled": settings.agent_enabled,
                "agent_max_steps": settings.agent_max_steps,
                "semantic_cache_enabled": settings.semantic_cache_enabled,
                "semantic_cache_index": settings.semantic_cache_index,
                "observability_enabled": observability.enabled,
                "observability_exporters": observability.exporters,
                "observability_capture_content": observability.capture_content,
                "otel_service_name": observability.service_name,
                "langfuse_enabled": observability.langfuse_enabled,
                "evaluations_enabled": evaluation_service.enabled,
                "evaluation_persistence": persistence_backend,
                "api_key_protected": settings.has_api_key,
            },
        )
        try:
            yield
        finally:
            await cache_service.aclose()
            await rag_service.aclose()
            await llm_service.aclose()
            await database.aclose()
            await observability.aclose()
            logger.info("app_stopped", extra={"service": settings.app_name})

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "AI knowledge assistant backend. Phase 1 provides the centralized "
            "OpenRouter LLM gateway with verified model capabilities. Phase 2 "
            "adds local document ingestion, semantic search, and grounded "
            "answers with citations. Phase 3 adds MCP tool discovery and "
            "invocation. Phase 4 adds a bounded LangGraph agent that orchestrates "
            "MCP tools. Phase 5 adds a Redis semantic cache for grounded answers. "
            "Phase 6 adds optional Langfuse and OpenTelemetry tracing and metrics."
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
    app.state.rag_store = rag_store
    app.state.rag_service = rag_service
    app.state.cache_service = cache_service
    app.state.mcp_service = mcp_service
    app.state.agent_service = agent_service
    app.state.observability = observability
    app.state.database = database
    app.state.evaluations_service = evaluation_service

    # Starlette applies the last-added middleware first, so the request context
    # stays outermost (request IDs and access logs cover auth failures) and CORS
    # runs before authentication so browser preflight requests succeed.
    app.add_middleware(ApiKeyMiddleware, settings=settings)
    app.add_middleware(RateLimitMiddleware, settings=settings)
    origins = settings.cors_origin_list
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials="*" not in origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    app.add_middleware(RequestContextMiddleware, observability=observability)

    app.include_router(health.router)
    app.include_router(info.router, prefix=settings.api_prefix)
    app.include_router(chat.router, prefix=settings.api_prefix)
    app.include_router(knowledge.router, prefix=settings.api_prefix)
    app.include_router(rag.router, prefix=settings.api_prefix)
    app.include_router(mcp.router, prefix=settings.api_prefix)
    app.include_router(agent.router, prefix=settings.api_prefix)
    app.include_router(cache.router, prefix=settings.api_prefix)
    app.include_router(evaluations.router, prefix=settings.api_prefix)
    app.include_router(observability_routes.router, prefix=settings.api_prefix)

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
