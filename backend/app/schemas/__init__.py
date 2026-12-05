"""Pydantic request/response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    retry_after: float | None = None
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str
    environment: str
    request_id: str


class ReadinessCheck(BaseModel):
    name: str
    ok: bool
    detail: str | None = None


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: list[ReadinessCheck]
    request_id: str


class TokenUsageResponse(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_tokens: int = 0
    cost_credits: float | None = None
    cost_source: Literal["provider_reported", "unavailable"] = "unavailable"


class LLMMetadataResponse(BaseModel):
    requested_model: str
    model: str
    provider: str
    role: str
    latency_ms: float
    finish_reason: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    generation_id: str | None = None
    request_id: str


class ChatTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=50_000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=50_000)
    system: str | None = Field(default=None, max_length=20_000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=100)
    role: Literal["agent", "answer"] = "agent"
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1, le=100_000)


class ChatResponse(BaseModel):
    answer: str
    metadata: LLMMetadataResponse
    usage: TokenUsageResponse


class ModelCapabilitiesResponse(BaseModel):
    tool_calling: bool | None = None
    structured_output: bool | None = None
    json_mode: bool | None = None
    source: Literal["catalog", "unverified", "not_in_catalog"]
    verified_at: datetime | None = None
    supported_parameters: list[str] = Field(default_factory=list)


class ModelDescriptorResponse(BaseModel):
    role: str
    env_var: str
    model_id: str | None = None
    configured: bool
    capabilities: ModelCapabilitiesResponse
    catalog_name: str | None = None
    context_length: int | None = None
    error: str | None = None


class CatalogStatusResponse(BaseModel):
    enabled: bool
    reachable: bool | None = None
    stale: bool
    url: str
    error: str | None = None


class ModelListResponse(BaseModel):
    configured: bool
    models: list[ModelDescriptorResponse]
    catalog: CatalogStatusResponse


class LLMInfo(BaseModel):
    configured: bool
    agent_model: str | None = None
    answer_model: str | None = None
    evaluation_model: str | None = None
    fallback_model: str | None = None
    allow_fallback: bool
    base_url: str
    catalog_validation: bool


class DocumentChunkResponse(BaseModel):
    chunk_id: str
    chunk_index: int
    text: str
    char_start: int
    char_end: int


class DocumentSummaryResponse(BaseModel):
    document_id: str
    title: str
    source: str
    content_hash: str
    chunk_count: int
    created_at: str
    mime_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentDetailResponse(DocumentSummaryResponse):
    chunks: list[DocumentChunkResponse] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummaryResponse]
    count: int


class IngestDocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=1, max_length=2_000_000)
    source: str = Field(min_length=1, max_length=500)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class IngestDocumentResponse(BaseModel):
    document_id: str
    title: str
    source: str
    chunk_count: int
    created: bool
    replaced: bool
    previous_document_id: str | None = None
    content_hash: str
    created_at: str
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DeleteDocumentResponse(BaseModel):
    document_id: str
    deleted_chunks: int
    deleted: bool


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=10_000)
    top_k: int | None = Field(default=None, ge=1, le=100)
    source: str | None = Field(default=None, max_length=500)
    document_ids: list[str] = Field(default_factory=list, max_length=50)


class SearchHitResponse(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    source: str
    chunk_index: int
    text: str
    score: float
    char_start: int
    char_end: int


class SearchResponse(BaseModel):
    query: str
    results: list[SearchHitResponse]
    count: int
    top_k: int
    embedding_model: str
    latency_ms: float


class CitationResponse(BaseModel):
    marker: int
    chunk_id: str
    document_id: str
    title: str
    source: str
    chunk_index: int
    score: float
    excerpt: str
    char_start: int
    char_end: int


class RAGQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=10_000)
    top_k: int | None = Field(default=None, ge=1, le=100)
    source: str | None = Field(default=None, max_length=500)
    document_ids: list[str] = Field(default_factory=list, max_length=50)
    history: list[ChatTurn] = Field(default_factory=list, max_length=50)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1, le=100_000)


class CacheInfoResponse(BaseModel):
    hit: bool
    reason: str
    similarity: float | None = None
    age_seconds: float | None = None


class RAGQueryResponse(BaseModel):
    answer: str
    grounded: bool
    citations: list[CitationResponse]
    retrieved_count: int
    retrieval_latency_ms: float
    total_latency_ms: float
    metadata: LLMMetadataResponse | None = None
    usage: TokenUsageResponse | None = None
    cache: CacheInfoResponse | None = None


class CacheStatsResponse(BaseModel):
    enabled: bool
    available: bool
    backend: str
    index: str
    ttl_seconds: int
    similarity_threshold: float
    prompt_version: str
    hits: int
    misses: int
    stores: int
    errors: int
    entries: int | None = None
    hit_rate: float | None = None


class CacheClearResponse(BaseModel):
    deleted: int


class KnowledgeStatsResponse(BaseModel):
    enabled: bool
    document_count: int
    chunk_count: int
    collection: str
    chroma_path: str
    embedding_model: str
    embedding_dimension: int | None = None
    chunk_size: int
    chunk_overlap: int


class AgentRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=50_000)
    system: str | None = Field(default=None, max_length=20_000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=50)
    use_tools: bool = True
    max_steps: int | None = Field(default=None, ge=1, le=12)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1, le=100_000)


class AgentToolExecutionResponse(BaseModel):
    step: int
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    is_error: bool
    text: str
    latency_ms: float


class AgentTraceEventResponse(BaseModel):
    type: Literal["agent", "tool", "answer"]
    name: str
    detail: str | None = None
    latency_ms: float | None = None


class AgentRunResponse(BaseModel):
    answer: str
    stopped_reason: Literal["final_answer", "max_steps", "no_tools", "direct_answer"]
    steps: int
    tool_calls: list[AgentToolExecutionResponse] = Field(default_factory=list)
    trace: list[AgentTraceEventResponse] = Field(default_factory=list)
    metadata: LLMMetadataResponse | None = None
    usage: TokenUsageResponse | None = None
    model_calls: int
    total_latency_ms: float


class RAGInfo(BaseModel):
    enabled: bool
    backend: str = "chromadb"
    embedding_model: str
    collection: str
    chunk_size: int
    chunk_overlap: int
    top_k: int


class MCPInfo(BaseModel):
    enabled: bool
    transport: Literal["stdio"] = "stdio"
    servers: list[str] = Field(default_factory=list)
    knowledge_server: bool = False
    research_server: bool = False
    tool_calling_model: str | None = None


class AgentInfo(BaseModel):
    enabled: bool
    max_steps: int
    endpoint: str = "/api/v1/agent/run"


class CacheInfo(BaseModel):
    enabled: bool
    backend: str = "redis-stack"
    index: str
    ttl_seconds: int
    similarity_threshold: float
    prompt_version: str


class ObservabilityInfo(BaseModel):
    enabled: bool
    langfuse_enabled: bool
    opentelemetry_enabled: bool
    service_name: str
    sample_ratio: float
    capture_content: bool
    exporters: list[str] = Field(default_factory=list)


class MCPServerResponse(BaseModel):
    name: str
    description: str
    transport: Literal["stdio"] = "stdio"
    enabled: bool
    connected: bool
    tool_count: int = 0
    error: str | None = None


class MCPServerListResponse(BaseModel):
    enabled: bool
    servers: list[MCPServerResponse]
    count: int


class MCPToolResponse(BaseModel):
    server: str
    name: str
    qualified_name: str
    description: str | None = None
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] | None = None
    bindable: bool
    tool_calling: bool | None = None
    capability_source: str


class MCPToolListResponse(BaseModel):
    enabled: bool
    tools: list[MCPToolResponse]
    count: int
    servers: list[MCPServerResponse]
    agent_model: str | None = None
    bindable: bool
    tool_calling: bool | None = None
    capability_source: str
    capability_error: str | None = None
    discovered_at: str


class MCPToolCallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server: str | None = Field(default=None, max_length=100)
    tool: str = Field(min_length=1, max_length=200)
    arguments: dict[str, Any] = Field(default_factory=dict)


class MCPToolCallResponse(BaseModel):
    server: str
    tool: str
    qualified_name: str
    is_error: bool
    text: str
    structured: Any | None = None
    latency_ms: float


class FeatureFlags(BaseModel):
    rag: bool = False
    mcp: bool = False
    langgraph_agent: bool = False
    semantic_cache: bool = False
    langfuse: bool = False
    opentelemetry: bool = False
    evaluations: bool = False
    streamlit_dashboard: bool = False


class InfoResponse(BaseModel):
    app_name: str
    version: str
    environment: str
    api_prefix: str
    llm: LLMInfo
    rag: RAGInfo
    mcp: MCPInfo
    agent: AgentInfo
    cache: CacheInfo
    observability: ObservabilityInfo
    features: FeatureFlags
