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
    tenant_isolation: bool = True


class CacheEntryResponse(BaseModel):
    key: str
    namespace: str
    model: str
    prompt_version: str
    created_at: float
    age_seconds: float | None = None
    hit_count: int
    answer_chars: int
    ttl_seconds: float | None = None


class CacheEntriesResponse(BaseModel):
    entries: list[CacheEntryResponse]
    count: int


class CacheLookupSampleResponse(BaseModel):
    timestamp: str
    hit: bool
    reason: str
    similarity: float | None = None
    latency_ms: float


class CacheAnalyticsResponse(BaseModel):
    stats: CacheStatsResponse
    entries: list[CacheEntryResponse]
    recent_lookups: list[CacheLookupSampleResponse] = Field(default_factory=list)


class CacheClearResponse(BaseModel):
    deleted: int


class CacheDeleteEntryResponse(BaseModel):
    key: str
    deleted: bool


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
    local_traces: bool = True
    local_trace_limit: int = 200


class EvaluationsInfo(BaseModel):
    enabled: bool
    llm_judge_default: bool
    llm_judge_available: bool
    ragas_enabled: bool
    ragas_installed: bool
    max_batch_size: int
    regression_threshold: float
    pass_threshold: float
    persistence: str


class PersistenceInfo(BaseModel):
    database_configured: bool
    backend: str
    auto_create: bool


class TraceSpanResponse(BaseModel):
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    depth: int = 0
    name: str
    kind: str
    started_at: str
    ended_at: str
    duration_ms: float
    status: str
    error: str | None = None
    request_id: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class TraceSummaryResponse(BaseModel):
    trace_id: str
    root_name: str
    started_at: str
    duration_ms: float
    span_count: int
    error_count: int
    request_id: str | None = None


class TraceListResponse(BaseModel):
    enabled: bool
    traces: list[TraceSummaryResponse]
    count: int
    limit: int
    reason: str | None = None


class TraceDetailResponse(BaseModel):
    trace_id: str
    started_at: str
    duration_ms: float
    span_count: int
    error_count: int
    request_id: str | None = None
    spans: list[TraceSpanResponse] = Field(default_factory=list)


class RuntimeMetricsResponse(BaseModel):
    started_at: str
    uptime_seconds: float
    http_requests: int
    http_errors: int
    error_rate: float | None = None
    http_latency_ms_avg: float | None = None
    llm_calls: int
    llm_errors: int
    llm_tokens: int
    llm_cost_credits: float | None = None
    llm_cost_available: bool
    llm_latency_ms_avg: float | None = None
    tool_calls: int
    tool_errors: int
    tool_latency_ms_avg: float | None = None
    retrieval_calls: int
    retrieval_errors: int
    retrieval_hits: int
    retrieval_latency_ms_avg: float | None = None
    cache_lookups: int
    cache_hits: int
    cache_errors: int
    cache_hit_rate: float | None = None
    cache_latency_ms_avg: float | None = None
    recent_cache_lookups: list[CacheLookupSampleResponse] = Field(default_factory=list)


class ClearTracesResponse(BaseModel):
    cleared: int


class EvalCaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str | None = Field(default=None, max_length=128)
    question: str = Field(min_length=1, max_length=8_000)
    ground_truth: str | None = Field(default=None, max_length=50_000)
    retrieved_contexts: list[str] = Field(default_factory=list, max_length=100)
    generated_answer: str = Field(default="", max_length=50_000)
    expected_tools: list[str] | None = Field(default=None, max_length=50)
    actual_tools: list[str] | None = Field(default=None, max_length=50)
    expected_citations: list[int] | None = Field(default=None, max_length=100)
    actual_citations: list[int] | None = Field(default=None, max_length=100)
    request_id: str | None = Field(default=None, max_length=128)
    model: str | None = Field(default=None, max_length=200)
    prompt_version: str | None = Field(default=None, max_length=64)
    latency_ms: float | None = Field(default=None, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SingleEvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case: EvalCaseInput
    dataset_id: str | None = Field(default=None, max_length=64)
    use_llm_judge: bool | None = None


class BatchEvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str | None = Field(default=None, max_length=64)
    cases: list[EvalCaseInput] | None = Field(default=None, max_length=1_000)
    use_llm_judge: bool | None = None
    model: str | None = Field(default=None, max_length=200)
    prompt_version: str | None = Field(default=None, max_length=64)


class DatasetCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2_000)
    cases: list[EvalCaseInput] = Field(min_length=1, max_length=1_000)


class MetricValueResponse(BaseModel):
    name: str
    value: float | None = None
    available: bool
    method: str
    explanation: str | None = None
    evaluator_model: str | None = None
    latency_ms: float | None = None
    sample_count: int = 1


class CaseResultResponse(BaseModel):
    case_id: str
    question: str
    metrics: list[MetricValueResponse]
    composite_score: float | None = None
    passed: bool | None = None
    failed: bool
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    dataset_id: str | None = None
    request_id: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    latency_ms: float | None = None
    created_at: str


class RegressionResponse(BaseModel):
    metric: str
    baseline: float | None = None
    current: float | None = None
    delta: float | None = None
    threshold: float
    direction: str
    explanation: str


class EvaluationRunResponse(BaseModel):
    run_id: str
    kind: str
    created_at: str
    dataset_id: str | None = None
    dataset_name: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    judge_model: str | None = None
    case_count: int
    failed_count: int
    composite_score: float | None = None
    pass_rate: float | None = None
    latency_ms: float
    metrics: list[MetricValueResponse]
    cases: list[CaseResultResponse]
    regressions: list[RegressionResponse] = Field(default_factory=list)
    baseline_run_id: str | None = None
    warnings: list[str] = Field(default_factory=list)
    request_id: str | None = None


class RunSummaryResponse(BaseModel):
    run_id: str
    kind: str
    created_at: str
    dataset_id: str | None = None
    dataset_name: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    judge_model: str | None = None
    case_count: int
    failed_count: int
    composite_score: float | None = None
    pass_rate: float | None = None
    latency_ms: float
    request_id: str | None = None


class RunListResponse(BaseModel):
    runs: list[RunSummaryResponse]
    count: int
    limit: int


class MetricAggregateResponse(BaseModel):
    name: str
    average: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    sample_count: int
    unavailable_count: int
    methods: list[str] = Field(default_factory=list)
    explanation: str | None = None


class MetricsSummaryResponse(BaseModel):
    run_count: int
    case_count: int
    failed_case_count: int
    pass_rate: float | None = None
    composite_average: float | None = None
    metrics: list[MetricAggregateResponse]
    window: int
    notes: list[str] = Field(default_factory=list)


class DatasetSummaryResponse(BaseModel):
    dataset_id: str
    name: str
    description: str
    case_count: int
    version: str
    created_at: str
    updated_at: str
    sample_questions: list[str] = Field(default_factory=list)


class DatasetListResponse(BaseModel):
    datasets: list[DatasetSummaryResponse]
    count: int


class DatasetDetailResponse(DatasetSummaryResponse):
    cases: list[EvalCaseInput]


class DeleteDatasetResponse(BaseModel):
    dataset_id: str
    deleted: bool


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
    evaluations: EvaluationsInfo
    persistence: PersistenceInfo
    features: FeatureFlags
