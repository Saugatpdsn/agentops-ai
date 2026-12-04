"""LLM service domain types."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from app.core.errors import AppError


class ModelRole(StrEnum):
    """Logical model roles. Each role can point at a different OpenRouter model."""

    AGENT = "agent"
    ANSWER = "answer"
    EVALUATION = "evaluation"


@dataclass(frozen=True)
class ModelConfig:
    """A configured model for a role, including where the value came from."""

    role: ModelRole
    model_id: str
    env_var: str


@dataclass(frozen=True)
class ModelCapabilities:
    """Capabilities verified against the OpenRouter model catalog.

    ``None`` means unverified, not unsupported. Callers must not treat an
    unverified capability as supported.
    """

    tool_calling: bool | None = None
    structured_output: bool | None = None
    json_mode: bool | None = None
    source: Literal["catalog", "unverified", "not_in_catalog"] = "unverified"
    verified_at: datetime | None = None
    supported_parameters: tuple[str, ...] = ()


@dataclass(frozen=True)
class CatalogStatus:
    """Health of the OpenRouter model catalog lookup."""

    enabled: bool
    reachable: bool | None
    stale: bool
    url: str
    error: str | None = None


@dataclass(frozen=True)
class ModelDescriptor:
    """Public description of one configured role."""

    role: str
    env_var: str
    model_id: str | None
    configured: bool
    capabilities: ModelCapabilities
    catalog_name: str | None = None
    context_length: int | None = None
    error: str | None = None


@dataclass(frozen=True)
class ModelListDescription:
    configured: bool
    models: list[ModelDescriptor]
    catalog: CatalogStatus


@dataclass(frozen=True)
class TokenUsage:
    """Token and cost usage reported by OpenRouter."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    cost_credits: float | None = None
    cost_source: Literal["provider_reported", "unavailable"] = "unavailable"


@dataclass(frozen=True)
class LLMResult:
    """Normalized result of a single LLM call."""

    text: str
    requested_model: str
    model: str
    provider: str
    role: ModelRole
    usage: TokenUsage
    latency_ms: float
    finish_reason: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    generation_id: str | None = None
    request_id: str = "-"


@dataclass(frozen=True)
class ConversationTurn:
    """A prior conversation turn supplied by the caller."""

    role: str
    content: str


@dataclass(frozen=True)
class StructuredResult:
    """A parsed structured response plus the underlying LLM metadata."""

    value: Any
    llm: LLMResult


@dataclass(frozen=True)
class ToolCall:
    """A tool call requested by an agent-model response."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolTurnResult:
    """One agent-model turn, including any requested tool calls."""

    text: str
    tool_calls: list[ToolCall]
    llm: LLMResult
    message: Any


@dataclass(frozen=True)
class StreamEvent:
    """One event in a streaming LLM response."""

    type: Literal["token", "done", "error"]
    text: str | None = None
    result: LLMResult | None = None
    error: AppError | None = None


@dataclass
class _AttemptState:
    """Mutable internal accumulator for streaming attempts."""

    text_parts: list[str] = field(default_factory=list)
    usage_metadata: dict[str, Any] = field(default_factory=dict)
    response_metadata: dict[str, Any] = field(default_factory=dict)
    emitted: bool = False
