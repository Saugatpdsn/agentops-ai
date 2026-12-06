"""Optional Langfuse + OpenTelemetry instrumentation.

The observability layer is deliberately fail-open and content-private by
default. When disabled, every helper is a no-op and no SDK is imported. When
enabled, one OpenTelemetry ``TracerProvider`` is shared by the Langfuse
exporter and an optional OTLP exporter so both see the same trace tree.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any

from app.core.config import Settings
from app.core.context import get_request_id
from app.core.logging import get_logger
from app.observability.local import LocalTraceStore, RuntimeMetrics
from app.observability.types import RuntimeSnapshot, SpanRecord, TraceDetail, TraceSummary

logger = get_logger(__name__)

_TRACER_NAME = "agentops.observability"

# (trace_id, span_id) of the current local span. Used only to build the
# privacy-safe span hierarchy shown in the dashboard.
_current_local_span: ContextVar[tuple[str, str] | None] = ContextVar(
    "agentops_current_local_span", default=None
)


def _json(value: Any) -> str:
    return json.dumps(value, default=str, ensure_ascii=False)


def _clean_attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in (attributes or {}).items():
        if value is None:
            continue
        if isinstance(value, (str, bool, int, float)):
            cleaned[key] = value
        elif isinstance(value, (list, tuple)) and all(
            isinstance(item, (str, bool, int, float)) for item in value
        ):
            cleaned[key] = list(value)
        else:
            cleaned[key] = _json(value)
    return cleaned


def _parse_headers(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    headers: dict[str, str] = {}
    for part in raw.split(","):
        if not part.strip():
            continue
        key, separator, value = part.partition("=")
        if separator and key.strip():
            headers[key.strip()] = value.strip()
    return headers


def _signal_endpoint(base: str, signal: str) -> str:
    clean = base.rstrip("/")
    suffix = f"/v1/{signal}"
    return clean if clean.endswith(suffix) else f"{clean}{suffix}"


class SpanHandle:
    """Small wrapper over an OTel span and an optional Langfuse observation."""

    def __init__(
        self,
        otel_span: Any | None,
        langfuse_span: Any | None = None,
        *,
        capture_content: bool = False,
        local_record: SpanRecord | None = None,
    ) -> None:
        self._otel_span = otel_span
        self._langfuse_span = langfuse_span
        self._capture_content = capture_content
        self.local_record = local_record

    @classmethod
    def noop(cls) -> SpanHandle:
        return cls(None, None, capture_content=False)

    def set_attribute(self, key: str, value: Any) -> None:
        if value is None:
            return
        try:
            cleaned = _clean_attributes({key: value})[key]
        except Exception:  # pragma: no cover - defensive guard
            cleaned = str(value)
        if self.local_record is not None:
            self.local_record.attributes[key] = cleaned
        if self._otel_span is None:
            return
        try:
            self._otel_span.set_attribute(key, cleaned)
        except Exception:  # pragma: no cover - defensive SDK guard
            logger.debug("observability_attribute_failed", extra={"key": key})

    def set_attributes(self, attributes: Mapping[str, Any] | None) -> None:
        for key, value in (attributes or {}).items():
            self.set_attribute(key, value)

    def update(self, **kwargs: Any) -> None:
        """Update a Langfuse observation and mirror key fields to OTel."""

        if self._langfuse_span is not None:
            try:
                self._langfuse_span.update(**kwargs)
            except Exception:  # pragma: no cover - defensive SDK guard
                logger.debug("observability_update_failed", extra={"error": "langfuse"})

        model = kwargs.get("model")
        if model:
            self.set_attribute("gen_ai.response.model", model)

        usage = kwargs.get("usage_details")
        if isinstance(usage, Mapping):
            for source, target in (
                ("input", "gen_ai.usage.input_tokens"),
                ("output", "gen_ai.usage.output_tokens"),
                ("total", "gen_ai.usage.total_tokens"),
            ):
                if source in usage:
                    self.set_attribute(target, usage[source])

        cost = kwargs.get("cost_details")
        if isinstance(cost, Mapping) and "total" in cost:
            self.set_attribute("gen_ai.usage.cost", cost["total"])

        metadata = kwargs.get("metadata")
        if metadata is not None:
            self.set_attribute("langfuse.observation.metadata", _json(metadata))

        if self._capture_content:
            output = kwargs.get("output")
            if output is not None:
                self.set_attribute("langfuse.observation.output", _json(output))

    def set_output(self, output: Any) -> None:
        if not self._capture_content or output is None:
            return
        if self._langfuse_span is not None:
            try:
                self._langfuse_span.update(output=output)
            except Exception:  # pragma: no cover - defensive SDK guard
                logger.debug("observability_output_failed")
        self.set_attribute("langfuse.observation.output", _json(output))

    @property
    def trace_id(self) -> str | None:
        if self.local_record is not None:
            return self.local_record.trace_id
        if self._otel_span is None:
            return None
        try:
            context = self._otel_span.get_span_context()
        except Exception:  # pragma: no cover - defensive SDK guard
            return None
        if not context.is_valid:
            return None
        return format(context.trace_id, "032x")

    @property
    def span_id(self) -> str | None:
        if self.local_record is not None:
            return self.local_record.span_id
        if self._otel_span is None:
            return None
        try:
            context = self._otel_span.get_span_context()
        except Exception:  # pragma: no cover - defensive SDK guard
            return None
        if not context.is_valid:
            return None
        return format(context.span_id, "016x")

    def record_error(self, error: BaseException) -> None:
        if self.local_record is not None:
            self.local_record.status = "error"
            self.local_record.error = f"{type(error).__name__}: {error}"[:500]
        if self._otel_span is not None:
            from opentelemetry.trace import Status, StatusCode

            try:
                self._otel_span.record_exception(error)
                self._otel_span.set_status(Status(StatusCode.ERROR, str(error)[:500]))
            except Exception:  # pragma: no cover - defensive SDK guard
                logger.debug("observability_error_record_failed")
        if self._langfuse_span is not None:
            try:
                self._langfuse_span.update(
                    level="ERROR",
                    status_message=str(error)[:500],
                )
            except Exception:  # pragma: no cover - defensive SDK guard
                logger.debug("observability_langfuse_error_failed")

    def set_status(self, ok: bool, description: str | None = None) -> None:
        if self.local_record is not None:
            self.local_record.status = "ok" if ok else "error"
            if not ok and description:
                self.local_record.error = description[:500]
        if self._otel_span is None:
            return
        from opentelemetry.trace import Status, StatusCode

        try:
            self._otel_span.set_status(
                Status(StatusCode.OK if ok else StatusCode.ERROR, description or "")
            )
        except Exception:  # pragma: no cover - defensive SDK guard
            logger.debug("observability_status_failed")


class _SpanContext:
    def __init__(
        self,
        service: ObservabilityService,
        name: str,
        *,
        kind: str,
        attributes: Mapping[str, Any] | None,
        input: Any | None,
        metadata: Mapping[str, Any] | None,
    ) -> None:
        self._service = service
        self._name = name
        self._kind = kind
        self._attributes = dict(attributes or {})
        self._input = input
        self._metadata = dict(metadata or {})
        self._context: Any | None = None
        self._handle = SpanHandle.noop()
        self._record: SpanRecord | None = None
        self._token: Any | None = None
        self._started_at = 0.0

    def __enter__(self) -> SpanHandle:
        if not self._service.enabled:
            return SpanHandle.noop()

        parent = _current_local_span.get()
        trace_id = parent[0] if parent else uuid.uuid4().hex
        span_id = uuid.uuid4().hex[:16]
        self._started_at = time.time()
        if self._service.local_traces_enabled:
            self._record = SpanRecord(
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent[1] if parent else None,
                name=self._name,
                kind=self._kind,
                started_at=self._started_at,
                ended_at=self._started_at,
                duration_ms=0.0,
                request_id=get_request_id() if get_request_id() != "-" else None,
                attributes={},
            )

        if self._service._langfuse is not None:
            try:
                self._context = self._service._langfuse.start_as_current_observation(
                    name=self._name,
                    as_type=self._kind,
                    input=self._input if self._service.capture_content else None,
                    metadata=self._metadata or None,
                )
                wrapper = self._context.__enter__()
                otel_span = getattr(wrapper, "_otel_span", None)
                self._handle = SpanHandle(
                    otel_span,
                    wrapper,
                    capture_content=self._service.capture_content,
                    local_record=self._record,
                )
                if self._record is not None:
                    self._token = _current_local_span.set(
                        (self._record.trace_id, self._record.span_id)
                    )
                self._handle.set_attributes(self._attributes)
                return self._handle
            except Exception as exc:  # pragma: no cover - defensive SDK guard
                logger.warning(
                    "observability_langfuse_span_failed",
                    extra={"error": type(exc).__name__, "span_name": self._name},
                )
                self._context = None

        if self._service._tracer is not None:
            attributes = dict(self._attributes)
            attributes.setdefault("langfuse.observation.type", self._kind)
            try:
                self._context = self._service._tracer.start_as_current_span(
                    self._name,
                    attributes=_clean_attributes(attributes),
                )
                span = self._context.__enter__()
            except Exception as exc:  # pragma: no cover - defensive SDK guard
                logger.warning(
                    "observability_otel_span_failed",
                    extra={"error": type(exc).__name__, "span_name": self._name},
                )
                self._context = None
                self._finish_record(exc_type=None, exc=None)
                return SpanHandle.noop()
            self._handle = SpanHandle(
                span,
                None,
                capture_content=self._service.capture_content,
                local_record=self._record,
            )
            if self._record is not None:
                try:
                    span_context = span.get_span_context()
                    if span_context.is_valid:
                        self._record.trace_id = format(span_context.trace_id, "032x")
                        self._record.span_id = format(span_context.span_id, "016x")
                        self._token = _current_local_span.set(
                            (self._record.trace_id, self._record.span_id)
                        )
                except Exception:  # pragma: no cover - defensive SDK guard
                    pass
            self._handle.set_attributes(self._attributes)
            if self._metadata:
                self._handle.set_attribute(
                    "langfuse.observation.metadata",
                    _json(self._metadata),
                )
            return self._handle

        self._finish_record(exc_type=None, exc=None)
        return SpanHandle.noop()

    def _finish_record(self, *, exc_type: Any, exc: Any) -> None:
        record = self._record
        if record is None:
            return
        record.ended_at = time.time()
        record.duration_ms = round((record.ended_at - record.started_at) * 1000, 2)
        if exc is not None and record.status != "error":
            record.status = "error"
            record.error = f"{exc_type.__name__}: {exc}"[:500] if exc_type else str(exc)[:500]
        elif record.status == "unset":
            record.status = "ok"
        self._service._local_traces.add(record)
        if self._token is not None:
            _current_local_span.reset(self._token)
            self._token = None
        self._record = None

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        result = False
        try:
            if self._context is not None:
                result = bool(self._context.__exit__(exc_type, exc, traceback))
        finally:
            self._finish_record(exc_type=exc_type, exc=exc)
        return result

    async def __aenter__(self) -> SpanHandle:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        return self.__exit__(exc_type, exc, traceback)


class _Metrics:
    """Thin metric facade; all instruments are optional."""

    def __init__(self, meter: Any | None = None) -> None:
        self._llm_calls = None
        self._llm_tokens = None
        self._llm_cost = None
        self._llm_latency = None
        self._tool_calls = None
        self._tool_latency = None
        self._retrieval_calls = None
        self._retrieval_hits = None
        self._retrieval_latency = None
        self._cache_lookups = None
        self._cache_hits = None
        self._cache_latency = None
        if meter is None:
            return
        self._llm_calls = meter.create_counter(
            "agentops.llm.calls", description="LLM calls by role, model, and status"
        )
        self._llm_tokens = meter.create_counter(
            "agentops.llm.tokens", description="Total LLM tokens"
        )
        self._llm_cost = meter.create_counter(
            "agentops.llm.cost", description="Provider-reported cost credits"
        )
        self._llm_latency = meter.create_histogram(
            "agentops.llm.latency_ms", unit="ms", description="LLM latency"
        )
        self._tool_calls = meter.create_counter(
            "agentops.tool.calls", description="MCP tool calls"
        )
        self._tool_latency = meter.create_histogram(
            "agentops.tool.latency_ms", unit="ms", description="MCP tool latency"
        )
        self._retrieval_calls = meter.create_counter(
            "agentops.retrieval.calls", description="RAG retrieval calls"
        )
        self._retrieval_hits = meter.create_histogram(
            "agentops.retrieval.hits", description="RAG chunks returned"
        )
        self._retrieval_latency = meter.create_histogram(
            "agentops.retrieval.latency_ms", unit="ms", description="RAG retrieval latency"
        )
        self._cache_lookups = meter.create_counter(
            "agentops.cache.lookups", description="Semantic-cache lookups"
        )
        self._cache_hits = meter.create_counter(
            "agentops.cache.hits", description="Semantic-cache hits"
        )
        self._cache_latency = meter.create_histogram(
            "agentops.cache.latency_ms", unit="ms", description="Semantic-cache latency"
        )

    @property
    def enabled(self) -> bool:
        return self._llm_calls is not None

    def record_llm(
        self,
        *,
        role: str,
        model: str,
        provider: str,
        total_tokens: int,
        cost_credits: float | None,
        latency_ms: float,
        fallback_used: bool,
        status: str = "ok",
    ) -> None:
        if self._llm_calls is None:
            return
        attributes = {
            "role": role,
            "model": model,
            "provider": provider,
            "status": status,
            "fallback_used": fallback_used,
        }
        self._llm_calls.add(1, attributes)
        self._llm_tokens.add(max(0, total_tokens), attributes)
        if cost_credits is not None:
            self._llm_cost.add(max(0.0, cost_credits), attributes)
        self._llm_latency.record(max(0.0, latency_ms), attributes)

    def record_tool(
        self,
        *,
        server: str,
        tool: str,
        is_error: bool,
        latency_ms: float,
    ) -> None:
        if self._tool_calls is None:
            return
        attributes = {"server": server, "tool": tool, "is_error": is_error}
        self._tool_calls.add(1, attributes)
        self._tool_latency.record(max(0.0, latency_ms), attributes)

    def record_retrieval(self, *, hits: int, top_k: int, latency_ms: float) -> None:
        if self._retrieval_calls is None:
            return
        attributes = {"top_k": top_k}
        self._retrieval_calls.add(1, attributes)
        self._retrieval_hits.record(max(0, hits), attributes)
        self._retrieval_latency.record(max(0.0, latency_ms), attributes)

    def record_cache(self, *, hit: bool, reason: str, latency_ms: float) -> None:
        if self._cache_lookups is None:
            return
        attributes = {"hit": hit, "reason": reason}
        self._cache_lookups.add(1, attributes)
        if hit:
            self._cache_hits.add(1, attributes)
        self._cache_latency.record(max(0.0, latency_ms), attributes)


class ObservabilityService:
    """Process-wide tracing and metrics facade.

    Disabled by default. When enabled, the same ``TracerProvider`` feeds the
    Langfuse exporter (official SDK) and an optional OTLP/HTTP exporter.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        enabled: bool | None = None,
        tracer_provider: Any | None = None,
        meter_provider: Any | None = None,
        langfuse_client: Any | None = None,
    ) -> None:
        self._settings = settings
        self._enabled = settings.observability_enabled if enabled is None else enabled
        self._tracer_provider = tracer_provider
        self._meter_provider = meter_provider
        self._langfuse = langfuse_client
        self._tracer = None
        self._metrics = _Metrics()
        self._runtime = RuntimeMetrics()
        self._local_traces = LocalTraceStore(settings.observability_local_trace_limit)
        self._owns_tracer_provider = False
        self._owns_meter_provider = False
        if self._enabled:
            self._configure()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def langfuse_enabled(self) -> bool:
        return self._langfuse is not None

    @property
    def otel_enabled(self) -> bool:
        return self._enabled and bool(self._settings.otel_exporter_otlp_endpoint)

    @property
    def exporters(self) -> list[str]:
        exporters: list[str] = []
        if self._langfuse is not None:
            exporters.append("langfuse")
        if self.otel_enabled:
            exporters.append("otlp")
        return exporters

    @property
    def metrics_enabled(self) -> bool:
        return self._metrics.enabled

    @property
    def capture_content(self) -> bool:
        return self._settings.observability_capture_content

    @property
    def local_traces_enabled(self) -> bool:
        return self._enabled and self._settings.observability_local_traces

    @property
    def service_name(self) -> str:
        return self._settings.otel_service_name

    @property
    def sample_ratio(self) -> float:
        return self._settings.otel_traces_sampler_ratio

    @property
    def local_trace_limit(self) -> int:
        return self._local_traces.limit

    def trace_list(
        self,
        *,
        limit: int = 50,
        name: str | None = None,
        request_id: str | None = None,
    ) -> list[TraceSummary]:
        if not self.local_traces_enabled:
            return []
        return self._local_traces.list_traces(
            limit=limit, name=name, request_id=request_id
        )

    def trace_detail(self, trace_id: str) -> TraceDetail | None:
        if not self.local_traces_enabled:
            return None
        return self._local_traces.get_trace(trace_id)

    def clear_local_traces(self) -> int:
        return self._local_traces.clear()

    def runtime_snapshot(self) -> RuntimeSnapshot:
        return self._runtime.snapshot()

    def record_http(self, *, status_code: int, latency_ms: float) -> None:
        self._runtime.record_http(status_code=status_code, latency_ms=latency_ms)

    def span(
        self,
        name: str,
        *,
        kind: str = "span",
        attributes: Mapping[str, Any] | None = None,
        input: Any | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> _SpanContext:
        # Every child span inherits the active request ID, so logs, traces, and
        # later evaluation records can be joined on one key.
        span_attributes = dict(attributes or {})
        span_metadata = dict(metadata or {})
        request_id = get_request_id()
        if request_id and request_id != "-":
            span_attributes.setdefault("request.id", request_id)
            span_metadata.setdefault("request_id", request_id)
        return _SpanContext(
            self,
            name,
            kind=kind,
            attributes=span_attributes,
            input=input,
            metadata=span_metadata,
        )

    def record_llm(
        self,
        *,
        role: str,
        model: str,
        provider: str,
        total_tokens: int,
        cost_credits: float | None,
        latency_ms: float,
        fallback_used: bool,
        status: str = "ok",
    ) -> None:
        self._metrics.record_llm(
            role=role,
            model=model,
            provider=provider,
            total_tokens=total_tokens,
            cost_credits=cost_credits,
            latency_ms=latency_ms,
            fallback_used=fallback_used,
            status=status,
        )
        self._runtime.record_llm(
            total_tokens=total_tokens,
            cost_credits=cost_credits,
            latency_ms=latency_ms,
            status=status,
        )

    def record_tool(
        self,
        *,
        server: str,
        tool: str,
        is_error: bool,
        latency_ms: float,
    ) -> None:
        self._metrics.record_tool(
            server=server,
            tool=tool,
            is_error=is_error,
            latency_ms=latency_ms,
        )
        self._runtime.record_tool(is_error=is_error, latency_ms=latency_ms)

    def record_retrieval(self, *, hits: int, top_k: int, latency_ms: float) -> None:
        self._metrics.record_retrieval(hits=hits, top_k=top_k, latency_ms=latency_ms)
        self._runtime.record_retrieval(hits=hits, latency_ms=latency_ms)

    def record_retrieval_error(self) -> None:
        self._runtime.record_retrieval_error()

    def record_cache(
        self,
        *,
        hit: bool,
        reason: str,
        latency_ms: float,
        similarity: float | None = None,
    ) -> None:
        self._metrics.record_cache(hit=hit, reason=reason, latency_ms=latency_ms)
        self._runtime.record_cache(
            hit=hit,
            reason=reason,
            latency_ms=latency_ms,
            similarity=similarity,
        )

    def health(self) -> tuple[bool, str]:
        if not self._enabled:
            return False, "disabled"
        return True, "+".join(self.exporters) or "in-process"

    def _configure(self) -> None:
        try:
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

            resource = Resource.create(
                {
                    "service.name": self._settings.otel_service_name,
                    "service.version": self._settings.app_version,
                    "deployment.environment": self._settings.environment,
                }
            )

            if self._tracer_provider is None:
                self._tracer_provider = TracerProvider(
                    resource=resource,
                    sampler=ParentBased(
                        TraceIdRatioBased(self._settings.otel_traces_sampler_ratio)
                    ),
                )
                self._owns_tracer_provider = True

            if self._langfuse is None and self._settings.langfuse_configured:
                try:
                    self._langfuse = self._build_langfuse()
                except Exception as exc:  # pragma: no cover - optional backend
                    logger.warning(
                        "langfuse_init_failed",
                        extra={"error": type(exc).__name__, "detail": str(exc)[:200]},
                    )

            if self._settings.otel_exporter_otlp_endpoint:
                self._add_otlp_exporter()

            self._tracer = self._tracer_provider.get_tracer(
                _TRACER_NAME, self._settings.app_version
            )

            if self._meter_provider is None and self._settings.otel_metrics_enabled:
                self._meter_provider = self._build_meter_provider(resource)
            if self._meter_provider is not None:
                self._metrics = _Metrics(self._meter_provider.get_meter(_TRACER_NAME))
        except Exception as exc:  # pragma: no cover - observability must not break startup
            logger.warning(
                "observability_init_failed",
                extra={"error": type(exc).__name__, "detail": str(exc)[:200]},
            )
            self._enabled = False
            self._tracer = None
            self._metrics = _Metrics()

    def _build_langfuse(self) -> Any:
        from langfuse import Langfuse

        public_key = self._settings.langfuse_public_key
        secret_key = self._settings.langfuse_secret_key
        if public_key is None or secret_key is None:  # pragma: no cover - guarded by property
            return None
        logger.info(
            "langfuse_enabled",
            extra={"host": self._settings.langfuse_host},
        )
        return Langfuse(
            public_key=public_key.get_secret_value(),
            secret_key=secret_key.get_secret_value(),
            base_url=self._settings.langfuse_host,
            environment=self._settings.langfuse_environment or self._settings.environment,
            release=self._settings.langfuse_release or self._settings.app_version,
            tracer_provider=self._tracer_provider,
            timeout=int(self._settings.observability_timeout_seconds),
        )

    def _add_otlp_exporter(self) -> None:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        endpoint = self._settings.otel_exporter_otlp_endpoint
        if not endpoint:  # pragma: no cover - guarded by caller
            return
        exporter = OTLPSpanExporter(
            endpoint=_signal_endpoint(endpoint, "traces"),
            headers=_parse_headers(self._settings.otel_exporter_otlp_headers),
            timeout=self._settings.observability_timeout_seconds,
        )
        self._tracer_provider.add_span_processor(BatchSpanProcessor(exporter))
        logger.info("otlp_trace_exporter_enabled", extra={"endpoint": endpoint})

    def _build_meter_provider(self, resource: Any) -> Any:
        endpoint = self._settings.otel_exporter_otlp_endpoint
        if not endpoint:
            return None
        try:
            from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
                OTLPMetricExporter,
            )
            from opentelemetry.sdk.metrics import MeterProvider
            from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

            reader = PeriodicExportingMetricReader(
                OTLPMetricExporter(
                    endpoint=_signal_endpoint(endpoint, "metrics"),
                    headers=_parse_headers(self._settings.otel_exporter_otlp_headers),
                    timeout=self._settings.observability_timeout_seconds,
                ),
                export_interval_millis=self._settings.otel_metrics_export_interval_ms,
            )
            provider = MeterProvider(resource=resource, metric_readers=[reader])
            self._owns_meter_provider = True
            logger.info("otlp_metric_exporter_enabled", extra={"endpoint": endpoint})
            return provider
        except Exception as exc:  # pragma: no cover - optional exporter
            logger.warning(
                "otlp_metric_exporter_failed",
                extra={"error": type(exc).__name__},
            )
            return None

    async def aclose(self) -> None:
        if self._langfuse is not None:
            try:
                self._langfuse.shutdown()
            except Exception as exc:  # pragma: no cover - shutdown best effort
                logger.debug("langfuse_shutdown_failed", extra={"error": type(exc).__name__})
        if self._owns_meter_provider and self._meter_provider is not None:
            try:
                self._meter_provider.shutdown()
            except Exception as exc:  # pragma: no cover - shutdown best effort
                logger.debug(
                    "meter_provider_shutdown_failed", extra={"error": type(exc).__name__}
                )
        if self._owns_tracer_provider and self._tracer_provider is not None:
            try:
                self._tracer_provider.shutdown()
            except Exception as exc:  # pragma: no cover - shutdown best effort
                logger.debug(
                    "tracer_provider_shutdown_failed", extra={"error": type(exc).__name__}
                )
