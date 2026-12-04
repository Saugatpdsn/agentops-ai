"""Schema conversion helpers."""

from __future__ import annotations

from app.agent.types import AgentRunResult, AgentToolExecution, AgentTraceEvent
from app.cache.types import CacheStats
from app.core.config import Settings
from app.llm.types import (
    LLMResult,
    ModelCapabilities,
    ModelDescriptor,
    ModelListDescription,
)
from app.mcp.types import (
    MCPBindability,
    MCPServerStatus,
    MCPToolDescriptor,
    MCPToolList,
    MCPToolResult,
)
from app.rag.types import (
    CacheInfo,
    Chunk,
    Citation,
    DocumentRecord,
    IngestResult,
    RAGAnswer,
    SearchHit,
    SearchResult,
    StoreStats,
)
from app.schemas import (
    AgentRunResponse,
    AgentToolExecutionResponse,
    AgentTraceEventResponse,
    CacheInfoResponse,
    CacheStatsResponse,
    CatalogStatusResponse,
    ChatResponse,
    CitationResponse,
    DocumentChunkResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentSummaryResponse,
    IngestDocumentResponse,
    KnowledgeStatsResponse,
    LLMMetadataResponse,
    MCPServerListResponse,
    MCPServerResponse,
    MCPToolCallResponse,
    MCPToolListResponse,
    MCPToolResponse,
    ModelCapabilitiesResponse,
    ModelDescriptorResponse,
    ModelListResponse,
    RAGQueryResponse,
    SearchHitResponse,
    SearchResponse,
    TokenUsageResponse,
)


def chat_response_from_result(result: LLMResult) -> ChatResponse:
    return ChatResponse(
        answer=result.text,
        metadata=LLMMetadataResponse(
            requested_model=result.requested_model,
            model=result.model,
            provider=result.provider,
            role=result.role.value,
            latency_ms=result.latency_ms,
            finish_reason=result.finish_reason,
            fallback_used=result.fallback_used,
            fallback_reason=result.fallback_reason,
            generation_id=result.generation_id,
            request_id=result.request_id,
        ),
        usage=TokenUsageResponse(
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            total_tokens=result.usage.total_tokens,
            cached_tokens=result.usage.cached_tokens,
            cost_credits=result.usage.cost_credits,
            cost_source=result.usage.cost_source,
        ),
    )


def capabilities_response(capabilities: ModelCapabilities) -> ModelCapabilitiesResponse:
    return ModelCapabilitiesResponse(
        tool_calling=capabilities.tool_calling,
        structured_output=capabilities.structured_output,
        json_mode=capabilities.json_mode,
        source=capabilities.source,
        verified_at=capabilities.verified_at,
        supported_parameters=list(capabilities.supported_parameters),
    )


def descriptor_response(descriptor: ModelDescriptor) -> ModelDescriptorResponse:
    return ModelDescriptorResponse(
        role=descriptor.role,
        env_var=descriptor.env_var,
        model_id=descriptor.model_id,
        configured=descriptor.configured,
        capabilities=capabilities_response(descriptor.capabilities),
        catalog_name=descriptor.catalog_name,
        context_length=descriptor.context_length,
        error=descriptor.error,
    )


def document_summary_response(record: DocumentRecord) -> DocumentSummaryResponse:
    return DocumentSummaryResponse(
        document_id=record.document_id,
        title=record.title,
        source=record.source,
        content_hash=record.content_hash,
        chunk_count=record.chunk_count,
        created_at=record.created_at,
        mime_type=record.mime_type,
        metadata=record.metadata,
    )


def document_detail_response(
    record: DocumentRecord,
    chunks: list[Chunk],
) -> DocumentDetailResponse:
    return DocumentDetailResponse(
        **document_summary_response(record).model_dump(),
        chunks=[
            DocumentChunkResponse(
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.index,
                text=chunk.text,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
            )
            for chunk in chunks
        ],
    )


def document_list_response(records: list[DocumentRecord]) -> DocumentListResponse:
    return DocumentListResponse(
        documents=[document_summary_response(record) for record in records],
        count=len(records),
    )


def ingest_document_response(result: IngestResult) -> IngestDocumentResponse:
    record = result.document
    return IngestDocumentResponse(
        document_id=record.document_id,
        title=record.title,
        source=record.source,
        chunk_count=record.chunk_count,
        created=result.created,
        replaced=result.replaced,
        previous_document_id=result.previous_document_id,
        content_hash=record.content_hash,
        created_at=record.created_at,
        chunk_size=result.chunk_size,
        chunk_overlap=result.chunk_overlap,
        embedding_model=result.embedding_model,
        metadata=record.metadata,
    )


def search_hit_response(hit: SearchHit) -> SearchHitResponse:
    chunk = hit.chunk
    return SearchHitResponse(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        title=chunk.title,
        source=chunk.source,
        chunk_index=chunk.index,
        text=chunk.text,
        score=hit.score,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
    )


def search_response(result: SearchResult) -> SearchResponse:
    return SearchResponse(
        query=result.query,
        results=[search_hit_response(hit) for hit in result.hits],
        count=len(result.hits),
        top_k=result.top_k,
        embedding_model=result.embedding_model,
        latency_ms=result.latency_ms,
    )


def citation_response(citation: Citation) -> CitationResponse:
    chunk = citation.chunk
    return CitationResponse(
        marker=citation.marker,
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        title=chunk.title,
        source=chunk.source,
        chunk_index=chunk.index,
        score=citation.score,
        excerpt=citation.excerpt,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
    )


def cache_info_response(info: CacheInfo) -> CacheInfoResponse:
    return CacheInfoResponse(
        hit=info.hit,
        reason=info.reason,
        similarity=info.similarity,
        age_seconds=info.age_seconds,
    )


def cache_stats_response(stats: CacheStats) -> CacheStatsResponse:
    return CacheStatsResponse(
        enabled=stats.enabled,
        available=stats.available,
        backend=stats.backend,
        index=stats.index,
        ttl_seconds=stats.ttl_seconds,
        similarity_threshold=stats.similarity_threshold,
        prompt_version=stats.prompt_version,
        hits=stats.hits,
        misses=stats.misses,
        stores=stats.stores,
        errors=stats.errors,
        entries=stats.entries,
        hit_rate=stats.hit_rate,
    )


def rag_query_response(answer: RAGAnswer) -> RAGQueryResponse:
    llm = answer.llm
    return RAGQueryResponse(
        answer=answer.answer,
        grounded=answer.grounded,
        citations=[citation_response(citation) for citation in answer.citations],
        retrieved_count=answer.retrieved_count,
        retrieval_latency_ms=answer.retrieval_latency_ms,
        total_latency_ms=answer.total_latency_ms,
        cache=cache_info_response(answer.cache) if answer.cache is not None else None,
        metadata=(
            LLMMetadataResponse(
                requested_model=llm.requested_model,
                model=llm.model,
                provider=llm.provider,
                role=llm.role.value,
                latency_ms=llm.latency_ms,
                finish_reason=llm.finish_reason,
                fallback_used=llm.fallback_used,
                fallback_reason=llm.fallback_reason,
                generation_id=llm.generation_id,
                request_id=llm.request_id,
            )
            if llm is not None
            else None
        ),
        usage=(
            TokenUsageResponse(
                input_tokens=llm.usage.input_tokens,
                output_tokens=llm.usage.output_tokens,
                total_tokens=llm.usage.total_tokens,
                cached_tokens=llm.usage.cached_tokens,
                cost_credits=llm.usage.cost_credits,
                cost_source=llm.usage.cost_source,
            )
            if llm is not None
            else None
        ),
    )


def agent_tool_execution_response(
    execution: AgentToolExecution,
) -> AgentToolExecutionResponse:
    return AgentToolExecutionResponse(
        step=execution.step,
        tool=execution.tool,
        arguments=execution.arguments,
        is_error=execution.is_error,
        text=execution.text,
        latency_ms=execution.latency_ms,
    )


def agent_trace_event_response(event: AgentTraceEvent) -> AgentTraceEventResponse:
    return AgentTraceEventResponse(
        type=event.type,
        name=event.name,
        detail=event.detail,
        latency_ms=event.latency_ms,
    )


def agent_run_response(result: AgentRunResult) -> AgentRunResponse:
    llm = result.llm
    return AgentRunResponse(
        answer=result.answer,
        stopped_reason=result.stopped_reason,
        steps=result.steps,
        tool_calls=[
            agent_tool_execution_response(execution) for execution in result.tool_calls
        ],
        trace=[agent_trace_event_response(event) for event in result.trace],
        metadata=(
            LLMMetadataResponse(
                requested_model=llm.requested_model,
                model=llm.model,
                provider=llm.provider,
                role=llm.role.value,
                latency_ms=llm.latency_ms,
                finish_reason=llm.finish_reason,
                fallback_used=llm.fallback_used,
                fallback_reason=llm.fallback_reason,
                generation_id=llm.generation_id,
                request_id=llm.request_id,
            )
            if llm is not None
            else None
        ),
        usage=TokenUsageResponse(
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            total_tokens=result.usage.total_tokens,
            cached_tokens=result.usage.cached_tokens,
            cost_credits=result.usage.cost_credits,
            cost_source=result.usage.cost_source,
        ),
        model_calls=result.model_calls,
        total_latency_ms=result.total_latency_ms,
    )


def knowledge_stats_response(
    stats: StoreStats,
    settings: Settings,
) -> KnowledgeStatsResponse:
    return KnowledgeStatsResponse(
        enabled=settings.rag_enabled,
        document_count=stats.document_count,
        chunk_count=stats.chunk_count,
        collection=stats.collection,
        chroma_path=stats.chroma_path,
        embedding_model=stats.embedding_model,
        embedding_dimension=stats.embedding_dimension,
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
    )


def mcp_server_response(status: MCPServerStatus) -> MCPServerResponse:
    return MCPServerResponse(
        name=status.name,
        description=status.description,
        enabled=status.enabled,
        connected=status.connected,
        tool_count=status.tool_count,
        error=status.error,
    )


def mcp_server_list_response(
    statuses: list[MCPServerStatus],
    *,
    enabled: bool,
) -> MCPServerListResponse:
    return MCPServerListResponse(
        enabled=enabled,
        servers=[mcp_server_response(status) for status in statuses],
        count=len(statuses),
    )


def mcp_tool_response(
    tool: MCPToolDescriptor,
    bindability: MCPBindability,
) -> MCPToolResponse:
    return MCPToolResponse(
        server=tool.server,
        name=tool.name,
        qualified_name=tool.qualified_name,
        description=tool.description,
        input_schema=tool.input_schema,
        output_schema=tool.output_schema,
        bindable=bindability.bindable,
        tool_calling=bindability.tool_calling,
        capability_source=bindability.capability_source,
    )


def mcp_tool_list_response(
    listing: MCPToolList,
    bindability: MCPBindability,
    *,
    enabled: bool,
) -> MCPToolListResponse:
    return MCPToolListResponse(
        enabled=enabled,
        tools=[mcp_tool_response(tool, bindability) for tool in listing.tools],
        count=len(listing.tools),
        servers=[mcp_server_response(status) for status in listing.servers],
        agent_model=bindability.agent_model,
        bindable=bindability.bindable,
        tool_calling=bindability.tool_calling,
        capability_source=bindability.capability_source,
        capability_error=bindability.error,
        discovered_at=listing.discovered_at,
    )


def mcp_tool_call_response(result: MCPToolResult) -> MCPToolCallResponse:
    return MCPToolCallResponse(
        server=result.server,
        tool=result.tool,
        qualified_name=result.qualified_name,
        is_error=result.is_error,
        text=result.text,
        structured=result.structured,
        latency_ms=result.latency_ms,
    )


def model_list_response(description: ModelListDescription) -> ModelListResponse:
    return ModelListResponse(
        configured=description.configured,
        models=[descriptor_response(item) for item in description.models],
        catalog=CatalogStatusResponse(
            enabled=description.catalog.enabled,
            reachable=description.catalog.reachable,
            stale=description.catalog.stale,
            url=description.catalog.url,
            error=description.catalog.error,
        ),
    )
