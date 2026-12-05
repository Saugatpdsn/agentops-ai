# Phase 6 — Langfuse + OpenTelemetry observability

Phase 6 adds optional tracing and metrics across the API, LLM gateway, MCP client, RAG service, semantic cache, and LangGraph agent. One shared observability service owns the OpenTelemetry `TracerProvider`, the Langfuse exporter, and the metric instruments.

The layer is **off by default** and **fail-open**. A fresh checkout, the offline test suite, and a deployment without Langfuse or an OTLP collector all work unchanged.

---

## What was implemented

### Central observability service

`backend/app/observability/service.py` provides:

- a disabled no-op mode that does not import the Langfuse or OpenTelemetry exporter packages;
- one `TracerProvider` with a configurable parent-based sampling ratio and service resource attributes;
- a Langfuse exporter using the official SDK and the same tracer provider;
- an optional OTLP/HTTP trace exporter and a periodic OTLP/HTTP metric reader;
- a small `SpanHandle` wrapper that writes to the OpenTelemetry span and, when present, the matching Langfuse observation;
- best-effort initialization and shutdown: SDK failures log a warning and leave the request path working.

The service is injected into `OpenRouterLLMService`, `MCPClientService`, `SemanticCacheService`, `RAGService`, `AgentService`, and the raw ASGI request middleware. All constructor arguments are optional, so existing tests and callers do not need to change.

### Span tree

```text
http.request
├── llm.chat | llm.stream | llm.chat_with_tools | llm.structured   (generation)
├── agent.run                                                      (agent)
│   ├── llm.chat_with_tools
│   └── mcp.tool.call                                              (tool)
├── rag.answer                                                     (chain)
│   ├── rag.retrieval                                              (retriever)
│   ├── cache.lookup
│   └── cache.store
└── mcp.list_tools
```

| Span | Kind | Useful attributes |
|---|---|---|
| `http.request` | span | method, path, status code, `request.id` |
| `llm.chat`, `llm.stream`, `llm.chat_with_tools`, `llm.structured` | generation | requested/actual model, provider, temperature, max tokens, token usage, cost, finish reason, fallback state, latency |
| `mcp.list_tools` | span | server count, cache hit, connected servers, tool count |
| `mcp.tool.call` | tool | server, tool, qualified name, error flag, latency |
| `rag.retrieval` | retriever | top-k, query length, filters, hits, minimum similarity, latency |
| `rag.answer` | chain | retrieved count, citations, grounded flag, cache decision, latency |
| `cache.lookup` | span | namespace, model, threshold, hit/miss reason, similarity, latency |
| `cache.store` | span | namespace, model, TTL, stored flag |
| `agent.run` | agent | use-tools flag, max steps, stopped reason, steps, tool calls, model calls, latency |

### Request correlation

- `RequestContextMiddleware` resolves or generates `X-Request-ID` and echoes it on the response.
- The ID is bound to a context variable for logs.
- Every child span created during the request inherits `request.id` automatically, unless the caller supplied one explicitly.
- The access log includes the OpenTelemetry trace ID, joining JSON logs to the trace.
- LLM results continue to carry `request_id`, so Phase 7 evaluation records can use the same key as logs and traces.

### Metrics

Metrics are created when observability is enabled and an OTLP endpoint is configured, or when a meter provider is injected by a test.

| Metric | Type |
|---|---|
| `agentops.llm.calls` | counter |
| `agentops.llm.tokens` | counter |
| `agentops.llm.cost` | counter |
| `agentops.llm.latency_ms` | histogram |
| `agentops.tool.calls` | counter |
| `agentops.tool.latency_ms` | histogram |
| `agentops.retrieval.calls` | counter |
| `agentops.retrieval.hits` | histogram |
| `agentops.retrieval.latency_ms` | histogram |
| `agentops.cache.lookups` | counter |
| `agentops.cache.hits` | counter |
| `agentops.cache.latency_ms` | histogram |

LLM metric attributes are role, model, provider, status, and fallback state. Tool metrics carry server, tool, and error state. Cache metrics carry hit and reason.

### Privacy defaults

`OBSERVABILITY_CAPTURE_CONTENT` defaults to `false`. In that mode:

- prompts and chat history are not put on spans;
- model answers are not put on spans;
- tool arguments and tool output are not put on spans;
- retrieval queries and chunk text are not put on spans;
- document and fetched-page text are never traced.

Only structured metadata needed for operations is recorded: models, token counts, cost, latency, hit/miss reasons, counts, names, and status.

When capture is explicitly enabled, prompts and outputs are sent to the configured backend. This is the operator's choice and should not be enabled for backends that are not approved to store content.

### Fail-open behavior

| Failure | Behavior |
|---|---|
| Observability disabled | Every span helper is a no-op; no exporter is created. |
| Langfuse keys missing or partial | Langfuse is not enabled; OTel spans still work if enabled. |
| Langfuse SDK initialization fails | Warning is logged; request processing continues. |
| OTLP collector unreachable | Export failures are contained by the SDK; requests continue. |
| Span attribute or observation update fails | The exception is swallowed and logged at debug level. |
| Metric provider unavailable | Metric instruments stay disabled; spans and requests continue. |

### API surface

`GET /api/v1/info` now includes:

```json
{
  "observability": {
    "enabled": true,
    "langfuse_enabled": true,
    "opentelemetry_enabled": false,
    "service_name": "agentops-ai",
    "sample_ratio": 1.0,
    "capture_content": false,
    "exporters": ["langfuse"]
  },
  "features": {
    "langfuse": true,
    "opentelemetry": false
  }
}
```

`features.opentelemetry` reflects OTLP export configuration; Langfuse-only mode still produces OpenTelemetry spans and exports them through Langfuse. Credentials are never returned.

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `OBSERVABILITY_ENABLED` | `false` | Master switch for tracing and metrics. |
| `OBSERVABILITY_CAPTURE_CONTENT` | `false` | Opt in to prompts, answers, tool input, and tool output in spans. |
| `OBSERVABILITY_TIMEOUT_SECONDS` | `5` | Exporter timeout. |
| `OTEL_SERVICE_NAME` | `agentops-ai` | Resource service name. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | unset | OTLP/HTTP base URL; enables trace and metric export. |
| `OTEL_EXPORTER_OTLP_HEADERS` | unset | Comma-separated `key=value` pairs. |
| `OTEL_TRACES_SAMPLER_RATIO` | `1.0` | Parent-based trace sampling ratio. |
| `OTEL_METRICS_ENABLED` | `true` | Create metric instruments when OTLP is configured. |
| `OTEL_METRICS_EXPORT_INTERVAL_MS` | `60000` | Metric export interval. |
| `LANGFUSE_ENABLED` | `false` | Enable the Langfuse exporter. Requires both keys. |
| `LANGFUSE_PUBLIC_KEY` | unset | Langfuse public key. |
| `LANGFUSE_SECRET_KEY` | unset | Langfuse secret key. |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Cloud or self-hosted Langfuse URL. |
| `LANGFUSE_ENVIRONMENT` | `ENVIRONMENT` | Optional override. |
| `LANGFUSE_RELEASE` | `APP_VERSION` | Optional override. |

The base OTLP URL is normalized with `/v1/traces` and `/v1/metrics` unless it already contains the signal suffix.

### Langfuse quickstart

```dotenv
OBSERVABILITY_ENABLED=true
LANGFUSE_ENABLED=true
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```

### OTLP quickstart

```dotenv
OBSERVABILITY_ENABLED=true
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
```

For a collector requiring authentication:

```dotenv
OTEL_EXPORTER_OTLP_HEADERS=authorization=Bearer token,x-environment=local
```

---

## Dependencies

Added to `pyproject.toml`:

```text
langfuse>=5.3,<6
opentelemetry-api>=1.45,<1.46
opentelemetry-sdk>=1.45,<1.46
opentelemetry-exporter-otlp-proto-http>=1.45,<1.46
```

The installed versions are `langfuse 5.3.0` and OpenTelemetry `1.45.3`. OpenTelemetry is intentionally held below 1.46: the installed FastAPI version still calls the older `opentelemetry._logs.get_logger` signature that 1.46 removed. `pip check` reports no broken requirements.

---

## Verification

Default suite:

```text
221 passed, 3 skipped
All checks passed!
```

The three skips remain the opt-in live tests: real OpenRouter completion, real embedding download, and the Redis Stack cache round trip.

Phase 6 adds 14 tests:

- **unit/observability (10):** disabled no-op behavior; in-memory span and metric collection; content-capture privacy; request-ID inheritance; LLM generation spans; RAG/cache spans; cache hit/miss decisions; MCP tool spans; agent run spans; HTTP request correlation and `/api/v1/info` reporting.
- **unit/config (4):** safe defaults, Langfuse credential requirements, exporter detection, and OTLP URL validation.

The tests use `InMemorySpanExporter` and `InMemoryMetricReader`; they make no Langfuse or OTLP network calls.

### Commands

```powershell
# Phase 6 tests only
.\.venv\Scripts\python.exe -m pytest tests/unit/test_observability.py tests/unit/test_config.py -v

# Full offline suite
.\.venv\Scripts\python.exe -m pytest

# Lint
.\.venv\Scripts\python.exe -m ruff check backend tests
```

### Live verification status

A real Langfuse project and a live OTLP collector were **not** available in this environment, so Phase 6 was verified with the official SDK APIs, in-memory exporters, and configuration validation rather than a live trace upload. The Langfuse constructor and `start_as_current_observation` signature were checked against the installed `langfuse 5.3.0` package.

---

## Known limitations

- Langfuse and OTLP export are optional. Without an exporter, spans exist only in-process and are not persisted.
- Metrics are exported only when an OTLP endpoint or an injected meter provider is present.
- The HTTP span covers request duration, but FastAPI/Starlette internals are not separately instrumented; service spans provide the useful breakdown.
- Trace sampling is parent-based and applies to the whole process. Per-tenant sampling or tail sampling would require a collector.
- Prompt and output capture is all-or-nothing. There is no per-field redaction policy yet.
- Long-running background queues do not exist yet; when Phase 9 adds them, they will need explicit span links or context propagation.
- Evaluation records are Phase 7. The request ID is already carried through so they can be correlated with traces later.
