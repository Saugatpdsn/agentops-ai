"""Application information and model catalog endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query

from app.api.deps import (
    DatabaseDep,
    EvaluationsServiceDep,
    ModelRegistryDep,
    ObservabilityDep,
    SettingsDep,
)
from app.rag.prompts import rag_prompt_version
from app.schemas import (
    AgentInfo,
    CacheInfo,
    EvaluationsInfo,
    FeatureFlags,
    InfoResponse,
    LLMInfo,
    MCPInfo,
    ModelListResponse,
    ObservabilityInfo,
    PersistenceInfo,
    RAGInfo,
)
from app.schemas.mappers import model_list_response

router = APIRouter(tags=["system"])


@router.get("/info", response_model=InfoResponse)
async def info(
    settings: SettingsDep,
    observability: ObservabilityDep,
    evaluations: EvaluationsServiceDep,
    database: DatabaseDep,
) -> InfoResponse:
    mcp_servers: list[str] = []
    if settings.mcp_enabled:
        if settings.mcp_knowledge_enabled:
            mcp_servers.append("knowledge")
        if settings.mcp_research_enabled:
            mcp_servers.append("research")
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
        rag=RAGInfo(
            enabled=settings.rag_enabled,
            embedding_model=settings.embedding_model,
            collection=settings.chroma_collection,
            chunk_size=settings.rag_chunk_size,
            chunk_overlap=settings.rag_chunk_overlap,
            top_k=settings.rag_top_k,
        ),
        mcp=MCPInfo(
            enabled=settings.mcp_enabled,
            servers=mcp_servers,
            knowledge_server=settings.mcp_knowledge_enabled,
            research_server=settings.mcp_research_enabled,
            tool_calling_model=settings.agent_model,
        ),
        agent=AgentInfo(
            enabled=settings.agent_enabled,
            max_steps=settings.agent_max_steps,
        ),
        cache=CacheInfo(
            enabled=settings.semantic_cache_enabled,
            index=settings.semantic_cache_index,
            ttl_seconds=settings.semantic_cache_ttl_seconds,
            similarity_threshold=settings.semantic_cache_similarity_threshold,
            prompt_version=(
                settings.semantic_cache_prompt_version or rag_prompt_version()
            ),
        ),
        observability=ObservabilityInfo(
            enabled=observability.enabled,
            langfuse_enabled=observability.langfuse_enabled,
            opentelemetry_enabled=observability.otel_enabled,
            service_name=observability.service_name,
            sample_ratio=observability.sample_ratio,
            capture_content=observability.capture_content,
            exporters=observability.exporters,
            local_traces=observability.local_traces_enabled,
            local_trace_limit=observability.local_trace_limit,
        ),
        evaluations=EvaluationsInfo(
            enabled=settings.evaluations_enabled,
            llm_judge_default=settings.evaluations_llm_judge_default,
            llm_judge_available=evaluations.llm_judge_available,
            ragas_enabled=settings.evaluations_ragas_enabled,
            ragas_installed=evaluations.ragas_installed,
            max_batch_size=settings.evaluations_max_batch_size,
            regression_threshold=settings.evaluations_regression_threshold,
            pass_threshold=settings.evaluations_pass_threshold,
            persistence=evaluations.persistence_backend,
        ),
        persistence=PersistenceInfo(
            database_configured=database.enabled,
            backend=database.backend,
            auto_create=settings.database_auto_create,
        ),
        features=FeatureFlags(
            rag=settings.rag_enabled,
            mcp=settings.mcp_enabled,
            langgraph_agent=settings.agent_enabled,
            semantic_cache=settings.semantic_cache_enabled,
            langfuse=observability.langfuse_enabled,
            opentelemetry=observability.otel_enabled,
            evaluations=settings.evaluations_enabled,
            streamlit_dashboard=True,
        ),
    )


@router.get("/models", response_model=ModelListResponse)
async def list_models(
    registry: ModelRegistryDep,
    refresh: bool = Query(default=False, description="Bypass the catalog cache"),
) -> ModelListResponse:
    description = await registry.describe_models(refresh=refresh)
    return model_list_response(description)
