"""In-process metrics and a bounded trace buffer.

The runtime counters are always available and contain no content. The trace
buffer is only populated while observability is enabled. Both are intentionally
small: they exist for the local dashboard, not as a durable telemetry backend.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import UTC, datetime

from app.observability.types import (
    CacheLookupSample,
    RuntimeSnapshot,
    SpanRecord,
    TraceDetail,
    TraceSummary,
)

_MAX_CACHE_SAMPLES = 100


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


class RuntimeMetrics:
    """Thread-safe counters for the dashboard overview."""

    def __init__(self) -> None:
        self._started_at = time.time()
        self._lock = threading.Lock()
        self._http_requests = 0
        self._http_errors = 0
        self._http_latency_total = 0.0
        self._llm_calls = 0
        self._llm_errors = 0
        self._llm_tokens = 0
        self._llm_cost_total = 0.0
        self._llm_cost_samples = 0
        self._llm_latency_total = 0.0
        self._tool_calls = 0
        self._tool_errors = 0
        self._tool_latency_total = 0.0
        self._retrieval_calls = 0
        self._retrieval_errors = 0
        self._retrieval_hits = 0
        self._retrieval_latency_total = 0.0
        self._cache_lookups = 0
        self._cache_hits = 0
        self._cache_errors = 0
        self._cache_latency_total = 0.0
        self._recent_cache: deque[CacheLookupSample] = deque(maxlen=_MAX_CACHE_SAMPLES)

    def record_http(self, *, status_code: int, latency_ms: float) -> None:
        with self._lock:
            self._http_requests += 1
            self._http_latency_total += max(0.0, latency_ms)
            if status_code >= 500:
                self._http_errors += 1

    def record_llm(
        self,
        *,
        total_tokens: int,
        cost_credits: float | None,
        latency_ms: float,
        status: str,
    ) -> None:
        with self._lock:
            self._llm_calls += 1
            self._llm_tokens += max(0, total_tokens)
            self._llm_latency_total += max(0.0, latency_ms)
            if cost_credits is not None:
                self._llm_cost_total += max(0.0, cost_credits)
                self._llm_cost_samples += 1
            if status == "error":
                self._llm_errors += 1

    def record_tool(self, *, is_error: bool, latency_ms: float) -> None:
        with self._lock:
            self._tool_calls += 1
            self._tool_latency_total += max(0.0, latency_ms)
            if is_error:
                self._tool_errors += 1

    def record_retrieval(self, *, hits: int, latency_ms: float) -> None:
        with self._lock:
            self._retrieval_calls += 1
            self._retrieval_hits += max(0, hits)
            self._retrieval_latency_total += max(0.0, latency_ms)

    def record_retrieval_error(self) -> None:
        with self._lock:
            self._retrieval_errors += 1

    def record_cache(
        self,
        *,
        hit: bool,
        reason: str,
        latency_ms: float,
        similarity: float | None = None,
    ) -> None:
        with self._lock:
            self._cache_lookups += 1
            self._cache_latency_total += max(0.0, latency_ms)
            if hit:
                self._cache_hits += 1
            if reason == "unavailable":
                self._cache_errors += 1
            self._recent_cache.append(
                CacheLookupSample(
                    timestamp=_iso(time.time()),
                    hit=hit,
                    reason=reason,
                    similarity=(
                        round(float(similarity), 6) if similarity is not None else None
                    ),
                    latency_ms=round(max(0.0, latency_ms), 2),
                )
            )

    @staticmethod
    def _average(total: float, count: int) -> float | None:
        if count <= 0:
            return None
        return round(total / count, 2)

    def snapshot(self) -> RuntimeSnapshot:
        now = time.time()
        with self._lock:
            http_requests = self._http_requests
            http_errors = self._http_errors
            llm_calls = self._llm_calls
            llm_cost_samples = self._llm_cost_samples
            cache_lookups = self._cache_lookups
            cache_hits = self._cache_hits
            return RuntimeSnapshot(
                started_at=_iso(self._started_at),
                uptime_seconds=round(now - self._started_at, 2),
                http_requests=http_requests,
                http_errors=http_errors,
                error_rate=(
                    round(http_errors / http_requests, 4) if http_requests else None
                ),
                http_latency_ms_avg=self._average(
                    self._http_latency_total, http_requests
                ),
                llm_calls=llm_calls,
                llm_errors=self._llm_errors,
                llm_tokens=self._llm_tokens,
                llm_cost_credits=(
                    round(self._llm_cost_total, 8) if llm_cost_samples else None
                ),
                llm_cost_available=llm_cost_samples > 0,
                llm_latency_ms_avg=self._average(self._llm_latency_total, llm_calls),
                tool_calls=self._tool_calls,
                tool_errors=self._tool_errors,
                tool_latency_ms_avg=self._average(
                    self._tool_latency_total, self._tool_calls
                ),
                retrieval_calls=self._retrieval_calls,
                retrieval_errors=self._retrieval_errors,
                retrieval_hits=self._retrieval_hits,
                retrieval_latency_ms_avg=self._average(
                    self._retrieval_latency_total, self._retrieval_calls
                ),
                cache_lookups=cache_lookups,
                cache_hits=cache_hits,
                cache_errors=self._cache_errors,
                cache_hit_rate=(
                    round(cache_hits / cache_lookups, 4) if cache_lookups else None
                ),
                cache_latency_ms_avg=self._average(
                    self._cache_latency_total, cache_lookups
                ),
                recent_cache_lookups=list(self._recent_cache),
            )


class LocalTraceStore:
    """Bounded ring buffer of completed spans."""

    def __init__(self, limit: int) -> None:
        self._spans: deque[SpanRecord] = deque(maxlen=limit)
        self._lock = threading.Lock()

    @property
    def limit(self) -> int:
        return self._spans.maxlen or 0

    def add(self, span: SpanRecord) -> None:
        with self._lock:
            self._spans.append(span)

    def clear(self) -> int:
        with self._lock:
            count = len(self._spans)
            self._spans.clear()
            return count

    def list_traces(
        self,
        *,
        limit: int = 50,
        name: str | None = None,
        request_id: str | None = None,
    ) -> list[TraceSummary]:
        with self._lock:
            spans = list(self._spans)

        matching: set[str] = set()
        for span in spans:
            if name and name.lower() not in span.name.lower():
                continue
            if request_id and span.request_id != request_id:
                continue
            matching.add(span.trace_id)

        grouped: dict[str, list[SpanRecord]] = {}
        for span in spans:
            if span.trace_id in matching:
                grouped.setdefault(span.trace_id, []).append(span)

        summaries: list[TraceSummary] = []
        for trace_id, trace_spans in grouped.items():
            ordered = sorted(trace_spans, key=lambda item: item.started_at)
            start = ordered[0].started_at
            end = max(item.ended_at for item in ordered)
            roots = [item for item in ordered if item.parent_span_id is None]
            root = roots[0] if roots else ordered[0]
            summaries.append(
                TraceSummary(
                    trace_id=trace_id,
                    root_name=root.name,
                    started_at=_iso(start),
                    duration_ms=round((end - start) * 1000, 2),
                    span_count=len(ordered),
                    error_count=sum(1 for item in ordered if item.status == "error"),
                    request_id=root.request_id,
                )
            )
        summaries.sort(key=lambda item: item.started_at, reverse=True)
        return summaries[: max(1, min(limit, 500))]

    def get_trace(self, trace_id: str) -> TraceDetail | None:
        with self._lock:
            spans = [span for span in self._spans if span.trace_id == trace_id]
        if not spans:
            return None

        ordered = sorted(spans, key=lambda item: (item.started_at, item.span_id))
        by_id = {span.span_id: span for span in ordered}
        start = ordered[0].started_at
        end = max(item.ended_at for item in ordered)
        roots = [item for item in ordered if item.parent_span_id is None]
        root = roots[0] if roots else ordered[0]

        def depth_for(span: SpanRecord) -> int:
            depth = 0
            current = span
            seen: set[str] = set()
            while (
                current.parent_span_id
                and current.parent_span_id in by_id
                and current.parent_span_id not in seen
                and depth < 32
            ):
                seen.add(current.span_id)
                current = by_id[current.parent_span_id]
                depth += 1
            return depth

        payload = []
        for span in ordered:
            payload.append(
                {
                    "trace_id": span.trace_id,
                    "span_id": span.span_id,
                    "parent_span_id": span.parent_span_id,
                    "depth": depth_for(span),
                    "name": span.name,
                    "kind": span.kind,
                    "started_at": _iso(span.started_at),
                    "ended_at": _iso(span.ended_at),
                    "duration_ms": round(span.duration_ms, 2),
                    "status": span.status,
                    "error": span.error,
                    "request_id": span.request_id,
                    "attributes": dict(span.attributes),
                }
            )

        return TraceDetail(
            trace_id=trace_id,
            started_at=_iso(start),
            duration_ms=round((end - start) * 1000, 2),
            span_count=len(ordered),
            error_count=sum(1 for item in ordered if item.status == "error"),
            request_id=root.request_id,
            spans=payload,
        )
