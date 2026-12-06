"""Privacy-safe in-process observability records.

These records back the dashboard's trace and metrics pages. They contain span
metadata only. Prompt, answer, tool-argument, and document content are added
only when ``OBSERVABILITY_CAPTURE_CONTENT=true``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SpanRecord:
    """One completed span held in the bounded local trace buffer."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    kind: str
    started_at: float
    ended_at: float
    duration_ms: float
    status: str = "unset"
    error: str | None = None
    request_id: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TraceSummary:
    """Aggregated view of one trace."""

    trace_id: str
    root_name: str
    started_at: str
    duration_ms: float
    span_count: int
    error_count: int
    request_id: str | None = None


@dataclass(frozen=True)
class TraceDetail:
    """A trace plus its spans ordered for display."""

    trace_id: str
    started_at: str
    duration_ms: float
    span_count: int
    error_count: int
    request_id: str | None
    spans: list[dict[str, Any]]


@dataclass(frozen=True)
class CacheLookupSample:
    """A recent cache lookup sample for the analytics page."""

    timestamp: str
    hit: bool
    reason: str
    similarity: float | None
    latency_ms: float


@dataclass(frozen=True)
class RuntimeSnapshot:
    """Honest in-process counters and averages."""

    started_at: str
    uptime_seconds: float
    http_requests: int
    http_errors: int
    error_rate: float | None
    http_latency_ms_avg: float | None
    llm_calls: int
    llm_errors: int
    llm_tokens: int
    llm_cost_credits: float | None
    llm_cost_available: bool
    llm_latency_ms_avg: float | None
    tool_calls: int
    tool_errors: int
    tool_latency_ms_avg: float | None
    retrieval_calls: int
    retrieval_errors: int
    retrieval_hits: int
    retrieval_latency_ms_avg: float | None
    cache_lookups: int
    cache_hits: int
    cache_errors: int
    cache_hit_rate: float | None
    cache_latency_ms_avg: float | None
    recent_cache_lookups: list[CacheLookupSample]
