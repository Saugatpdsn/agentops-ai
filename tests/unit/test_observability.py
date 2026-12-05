"""Phase 6 observability tests using in-memory OpenTelemetry exporters."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from tests.fakes import (
    FakeCatalog,
    FakeEmbeddings,
    FakeLLMService,
    FakeMCPService,
    FakeMessage,
    FakeModel,
    FakeVectorCacheStore,
)

from app.agent.service import AgentService
from app.cache.service import SemanticCacheService
from app.core.config import Settings
from app.core.context import reset_request_id, set_request_id
from app.llm.registry import ModelRegistry
from app.llm.service import OpenRouterLLMService
from app.llm.types import ModelRole
from app.main import create_app
from app.mcp.client import MCPClientService
from app.mcp.types import MCPServerConfig
from app.observability.service import ObservabilityService
from app.rag.service import RAGService
from app.rag.store import ChromaChunkStore


def _settings(**overrides: Any) -> Settings:
    values = {
        "_env_file": None,
        "environment": "test",
        "openrouter_api_key": "test-key",
        "openrouter_model": "test/primary",
        "openrouter_validate_models": False,
        "openrouter_max_retries": 0,
        "rag_enabled": False,
        "mcp_enabled": False,
        "observability_enabled": True,
    }
    values.update(overrides)
    return Settings(**values)


class _Collector:
    def __init__(self) -> None:
        self.exporter = InMemorySpanExporter()
        self.tracer_provider = TracerProvider()
        self.tracer_provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.metric_reader = InMemoryMetricReader()
        self.meter_provider = MeterProvider(metric_readers=[self.metric_reader])

    def service(self, settings: Settings, **kwargs: Any) -> ObservabilityService:
        return ObservabilityService(
            settings,
            enabled=True,
            tracer_provider=self.tracer_provider,
            meter_provider=self.meter_provider,
            **kwargs,
        )

    def span_names(self) -> list[str]:
        return [span.name for span in self.exporter.get_finished_spans()]

    def span(self, name: str) -> Any:
        spans = self.spans(name)
        if spans:
            return spans[0]
        raise AssertionError(f"span {name!r} not found in {self.span_names()}")

    def spans(self, name: str) -> list[Any]:
        return [span for span in self.exporter.get_finished_spans() if span.name == name]

    def metric_names(self) -> set[str]:
        data = self.metric_reader.get_metrics_data()
        names: set[str] = set()
        for resource_metrics in data.resource_metrics:
            for scope_metrics in resource_metrics.scope_metrics:
                for metric in scope_metrics.metrics:
                    names.add(metric.name)
        return names


def test_disabled_observability_is_a_noop() -> None:
    service = ObservabilityService(_settings(observability_enabled=False), enabled=False)

    assert service.enabled is False
    assert service.langfuse_enabled is False
    assert service.otel_enabled is False
    assert service.exporters == []
    assert service.health() == (False, "disabled")

    with service.span("unit.noop") as span:
        span.set_attribute("key", "value")
        span.update(model="test/model")
        span.set_output("not captured")
        span.set_status(True)

    assert span.trace_id is None
    service.record_llm(
        role="answer",
        model="test/model",
        provider="test",
        total_tokens=10,
        cost_credits=0.1,
        latency_ms=1.0,
        fallback_used=False,
    )
    service.record_tool(server="test", tool="test", is_error=False, latency_ms=1.0)
    service.record_retrieval(hits=1, top_k=1, latency_ms=1.0)
    service.record_cache(hit=False, reason="disabled", latency_ms=1.0)


def test_enabled_observability_records_spans_and_metrics() -> None:
    collector = _Collector()
    service = collector.service(_settings())

    token = set_request_id("req-1")
    try:
        with service.span(
            "unit.span",
            attributes={"custom.attribute": "yes"},
        ) as span:
            span.set_attribute("custom.number", 7)
            span.update(
                model="test/actual-model",
                usage_details={"input": 10, "output": 4, "total": 14},
                cost_details={"total": 0.0005},
            )
            span.set_output("private answer")
            span.set_status(True)
            trace_id = span.trace_id
            span_id = span.span_id
    finally:
        reset_request_id(token)

    recorded = collector.span("unit.span")
    assert recorded.attributes["custom.attribute"] == "yes"
    assert recorded.attributes["custom.number"] == 7
    assert recorded.attributes["request.id"] == "req-1"
    assert recorded.attributes["gen_ai.response.model"] == "test/actual-model"
    assert recorded.attributes["gen_ai.usage.total_tokens"] == 14
    assert "langfuse.observation.output" not in recorded.attributes
    assert trace_id and len(trace_id) == 32
    assert span_id and len(span_id) == 16

    service.record_llm(
        role="answer",
        model="test/actual-model",
        provider="TestProvider",
        total_tokens=14,
        cost_credits=0.0005,
        latency_ms=12.5,
        fallback_used=False,
    )
    service.record_tool(server="knowledge", tool="search", is_error=False, latency_ms=2.0)
    service.record_retrieval(hits=3, top_k=4, latency_ms=4.0)
    service.record_cache(hit=True, reason="hit", latency_ms=1.0)

    assert {
        "agentops.llm.calls",
        "agentops.llm.tokens",
        "agentops.llm.cost",
        "agentops.llm.latency_ms",
        "agentops.tool.calls",
        "agentops.tool.latency_ms",
        "agentops.retrieval.calls",
        "agentops.retrieval.hits",
        "agentops.retrieval.latency_ms",
        "agentops.cache.lookups",
        "agentops.cache.hits",
        "agentops.cache.latency_ms",
    }.issubset(collector.metric_names())


def test_capture_content_records_output_when_opted_in() -> None:
    collector = _Collector()
    service = collector.service(_settings(observability_capture_content=True))

    with service.span("unit.generation", kind="generation") as span:
        span.set_output("captured answer")

    recorded = collector.span("unit.generation")
    assert recorded.attributes["langfuse.observation.type"] == "generation"
    assert recorded.attributes["langfuse.observation.output"] == '"captured answer"'


async def test_llm_service_emits_generation_span_and_metrics() -> None:
    collector = _Collector()
    settings = _settings()
    service = collector.service(settings)
    catalog = FakeCatalog()
    registry = ModelRegistry(settings, catalog)
    model = FakeModel(
        message=FakeMessage(
            "The answer.",
            usage={
                "input_tokens": 100,
                "output_tokens": 25,
                "total_tokens": 125,
            },
            metadata={
                "cost": 0.00123,
                "provider": "TestProvider",
                "model_name": "test/actual-model",
            },
        )
    )
    llm = OpenRouterLLMService(
        settings,
        registry,
        catalog,
        model_factory=lambda *_: model,
        observability=service,
    )

    result = await llm.chat(ModelRole.ANSWER, "Question?")

    assert result.text == "The answer."
    recorded = collector.span("llm.chat")
    assert recorded.attributes["llm.role"] == "answer"
    assert recorded.attributes["gen_ai.request.model"] == "test/primary"
    assert recorded.attributes["gen_ai.response.model"] == "test/actual-model"
    assert recorded.attributes["gen_ai.usage.input_tokens"] == 100
    assert recorded.attributes["gen_ai.usage.output_tokens"] == 25
    assert recorded.attributes["gen_ai.usage.total_tokens"] == 125
    assert recorded.attributes["gen_ai.usage.cost"] == 0.00123
    assert "agentops.llm.calls" in collector.metric_names()


async def test_rag_and_cache_emit_spans(tmp_path: Any) -> None:
    collector = _Collector()
    settings = _settings(
        rag_enabled=True,
        chroma_path=str(tmp_path / "chroma"),
        chroma_collection="observability_tests",
        embedding_model="test/hash-64",
        rag_chunk_size=220,
        rag_chunk_overlap=40,
        rag_top_k=3,
        openrouter_answer_model="test/answer",
        semantic_cache_enabled=True,
        semantic_cache_prompt_version="test-v1",
        semantic_cache_similarity_threshold=0.9,
    )
    service = collector.service(settings)
    embeddings = FakeEmbeddings()
    store = ChromaChunkStore(settings, embeddings)
    llm = FakeLLMService()
    cache_store = FakeVectorCacheStore()
    cache = SemanticCacheService(
        settings, embeddings, store=cache_store, observability=service
    )
    rag = RAGService(settings, store, embeddings, llm, cache, observability=service)
    try:
        await rag.ingest(
            title="Refunds",
            content="Refund policy: return items within 30 days.",
            source="refunds.md",
        )
        await rag.answer("What is the refund policy?")
    finally:
        await rag.aclose()

    names = collector.span_names()
    assert "rag.answer" in names
    assert "rag.retrieval" in names
    assert "cache.lookup" in names
    assert "cache.store" in names

    retrieval = collector.span("rag.retrieval")
    assert retrieval.attributes["rag.hits"] == 1
    lookup = collector.span("cache.lookup")
    assert lookup.attributes["cache.reason"] == "miss"
    assert lookup.attributes["cache.hit"] is False
    assert "agentops.retrieval.calls" in collector.metric_names()
    assert "agentops.cache.lookups" in collector.metric_names()


async def test_cache_hit_is_recorded_as_a_hit_decision(tmp_path: Any) -> None:
    collector = _Collector()
    settings = _settings(
        rag_enabled=True,
        chroma_path=str(tmp_path / "chroma"),
        chroma_collection="observability_cache_tests",
        embedding_model="test/hash-64",
        rag_chunk_size=220,
        rag_chunk_overlap=40,
        rag_top_k=3,
        openrouter_answer_model="test/answer",
        semantic_cache_enabled=True,
        semantic_cache_prompt_version="test-v1",
        semantic_cache_similarity_threshold=0.9,
    )
    service = collector.service(settings)
    embeddings = FakeEmbeddings()
    store = ChromaChunkStore(settings, embeddings)
    llm = FakeLLMService()
    cache = SemanticCacheService(
        settings,
        embeddings,
        store=FakeVectorCacheStore(),
        observability=service,
    )
    rag = RAGService(settings, store, embeddings, llm, cache, observability=service)
    try:
        await rag.ingest(
            title="Refunds",
            content="Refund policy: return items within 30 days.",
            source="refunds.md",
        )
        first = await rag.answer("What is the refund policy?")
        second = await rag.answer("What is the refund policy?")
    finally:
        await rag.aclose()

    assert first.cache is not None and first.cache.hit is False
    assert second.cache is not None and second.cache.hit is True
    assert llm.chat_calls == 1

    lookups = collector.spans("cache.lookup")
    assert [span.attributes["cache.reason"] for span in lookups] == ["miss", "hit"]
    assert lookups[1].attributes["cache.hit"] is True
    assert collector.spans("rag.answer")[1].attributes["rag.cache_hit"] is True
    assert "agentops.cache.hits" in collector.metric_names()


async def test_mcp_tool_call_emits_span_and_metric(monkeypatch: Any) -> None:
    collector = _Collector()
    settings = _settings(mcp_enabled=True)
    service = collector.service(settings)
    registry = ModelRegistry(settings, FakeCatalog())
    config = MCPServerConfig(name="test", description="Test server", command="python")
    mcp = MCPClientService(
        settings,
        registry,
        servers=[config],
        observability=service,
    )

    async def resolve_tool(tool: str, server: str | None) -> tuple[MCPServerConfig, str]:
        return config, tool.split(".")[-1]

    async def with_client(config: MCPServerConfig, action: Any) -> Any:
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="tool output")],
            is_error=False,
            structured_content={"ok": True},
        )

    monkeypatch.setattr(mcp, "_resolve_tool", resolve_tool)
    monkeypatch.setattr(mcp, "_with_client", with_client)

    result = await mcp.call_tool("test.echo", {"message": "hello"})

    assert result.text == "tool output"
    recorded = collector.span("mcp.tool.call")
    assert recorded.attributes["mcp.server"] == "test"
    assert recorded.attributes["mcp.tool"] == "echo"
    assert recorded.attributes["mcp.is_error"] is False
    assert "agentops.tool.calls" in collector.metric_names()
    assert "agentops.tool.latency_ms" in collector.metric_names()


def test_http_request_span_correlates_request_id() -> None:
    collector = _Collector()
    settings = _settings()
    service = collector.service(settings)
    app = create_app(settings, observability=service)

    with TestClient(app) as client:
        response = client.get("/health", headers={"X-Request-ID": "req-phase6"})

    assert response.status_code == 200
    assert response.headers["x-request-id"] == "req-phase6"
    recorded = collector.span("http.request")
    assert recorded.attributes["request.id"] == "req-phase6"
    assert recorded.attributes["http.request.method"] == "GET"
    assert recorded.attributes["http.response.status_code"] == 200
    assert recorded.context.trace_id


async def test_agent_emits_run_span() -> None:
    collector = _Collector()
    settings = _settings(agent_enabled=True)
    service = collector.service(settings)
    agent = AgentService(
        settings,
        FakeLLMService(),
        FakeMCPService(enabled=False),
        observability=service,
    )

    result = await agent.run("What is AgentOps AI?", use_tools=False)

    assert result.answer == "Hello from the model."
    recorded = collector.span("agent.run")
    assert recorded.attributes["agent.use_tools"] is False
    assert recorded.attributes["agent.stopped_reason"] == "direct_answer"
    assert recorded.attributes["agent.model_calls"] == 1


def test_info_reports_observability_configuration() -> None:
    collector = _Collector()
    settings = _settings(
        observability_capture_content=True,
        otel_service_name="agentops-test",
        langfuse_enabled=True,
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",
    )
    service = collector.service(settings, langfuse_client=object())
    app = create_app(settings, observability=service)

    with TestClient(app) as client:
        response = client.get("/api/v1/info")

    assert response.status_code == 200
    body = response.json()
    assert body["observability"]["enabled"] is True
    assert body["observability"]["langfuse_enabled"] is True
    assert body["observability"]["opentelemetry_enabled"] is False
    assert body["observability"]["service_name"] == "agentops-test"
    assert body["observability"]["capture_content"] is True
    assert body["observability"]["exporters"] == ["langfuse"]
    assert body["features"]["langfuse"] is True
    assert body["features"]["opentelemetry"] is False
    assert "pk-test" not in response.text
    assert "sk-test" not in response.text
