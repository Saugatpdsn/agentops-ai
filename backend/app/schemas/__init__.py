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
    features: FeatureFlags
