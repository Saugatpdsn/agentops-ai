# AgentOps AI — Architecture

This document describes the target system and the boundaries that Phase 1 establishes. It separates what is implemented from what is planned so the repository never implies capabilities that do not exist yet.

---

## 1. Target system

AgentOps AI is a knowledge assistant that answers questions over ingested documents while exposing its own operations as observable, evaluable, cacheable pipelines.

```text
┌──────────────────────────────┐
│  Streamlit dashboard         │  Phase 8
│  chat, sources, traces,      │
│  cache + eval analytics      │
└──────────────┬───────────────┘
               │ HTTP (never holds provider keys)
┌──────────────▼───────────────┐
│  FastAPI backend             │  Phase 1 (implemented)
│  auth boundary, validation,  │
│  SSE streaming, errors       │
└───┬──────────┬───────────┬───┘
    │          │           │
    │          │           └──────────────┐
    │          │                          │
┌───▼──────┐ ┌─▼─────────────┐ ┌──────────▼─────────┐
│ LangGraph│ │ RAG pipeline  │ │ Redis semantic     │
│ agent    │ │ ChromaDB      │ │ cache              │
│ Phase 4  │ │ Phase 2       │ │ Phase 5            │
└───┬──────┘ └───────┬───────┘ └────────────────────┘
    │                │
    │        ┌───────▼────────┐
    │        │ Embeddings     │
    │        │ (OpenRouter or │
    │        │ local model)   │
    │        └───────┬────────┘
    │                │
┌───▼────────────────▼─────────┐
│  Central LLM gateway         │  Phase 1 (implemented)
│  role-based models, fallback,│
│  capabilities, usage/cost    │
└──────────────┬───────────────┘
               │ HTTPS
┌──────────────▼───────────────┐
│  OpenRouter                  │  single LLM provider gateway
└──────────────────────────────┘

MCP servers (Phase 3) ──> LangGraph agent (Phase 4)
Langfuse + OpenTelemetry (Phase 6) observe API, agent, LLM, RAG, cache
Ragas + custom evals (Phase 7) consume datasets and traces
PostgreSQL (Phase 9) stores documents, sessions, eval runs
```

### Component responsibilities

| Component | Responsibility | Phase |
|---|---|---|
| Streamlit dashboard | Human interface; calls only FastAPI; renders citations, traces, cache and eval metrics | 8 |
| FastAPI backend | Public API, validation, SSE, error envelopes, request IDs, CORS | 1 |
| LLM gateway | Model roles, capability gating, fallback, usage/cost/latency capture | 1 |
| Model catalog | OpenRouter catalog cache and capability truth source | 1 |
| RAG pipeline | Ingestion, chunking, embeddings, retrieval, citations | 2 |
| MCP servers | Knowledge search and research tools exposed over MCP | 3 |
| LangGraph agent | Stateful tool selection and orchestration | 4 |
| Semantic cache | Embedding-similarity cache with TTL and version keys | 5 |
| Observability | Langfuse traces and OpenTelemetry spans/metrics | 6 |
| Evaluations | Ragas and custom metrics, datasets, regression gates | 7 |
| Persistence | PostgreSQL + Alembic for durable records | 9 |
| Runtime | Docker Compose for API, dashboard, Redis Stack, Postgres, optional Langfuse | 9 |

---

## 2. Architectural principles

1. **One provider gateway.** All model traffic goes through OpenRouter. No module instantiates a direct OpenAI, Anthropic, or Gemini client.
2. **One LLM service.** Prompt construction, retries, fallback, capability checks, and usage accounting live in `backend/app/llm/service.py`. Feature code calls the service, not provider SDKs.
3. **No invented configuration.** Model IDs come from environment variables. The application refuses to start a model call when the key or model is missing.
4. **Capabilities are verified, not assumed.** Tool calling and structured output are enabled only when the OpenRouter catalog confirms support. Unknown means refused.
5. **Fallback is explicit and recorded.** Retryable failures may switch to a configured fallback. The response identifies the requested model, the actual model, and the reason.
6. **Costs are reported, not guessed.** Provider-reported credits are surfaced; missing cost is reported as unavailable.
7. **Secrets stay in the backend.** The dashboard never receives the OpenRouter key. Logs redact bearer tokens and keys.
8. **Honest status.** Feature flags in `/api/v1/info` report later phases as disabled. Documentation marks planned work as planned.

---

## 3. Phase 1 request flow

### Non-streaming chat

```text
Client
  │ POST /api/v1/chat
  ▼
RequestContextMiddleware        generate/propagate X-Request-ID
  ▼
FastAPI route                   Pydantic validation
  ▼
OpenRouterLLMService.chat()
  ├─ assert_ready()             key + model present
  ├─ resolve_chain()            primary → optional fallback
  ├─ build messages             system, history, user turn
  ├─ _get_model()               ChatOpenRouter per attempt
  ├─ ainvoke()                  callbacks capture usage/metadata
  ├─ classify_provider_error()  map provider failure
  ├─ maybe fallback             only retryable errors
  └─ _make_result()             text, model, usage, latency, IDs
  ▼
ChatResponse                    answer + metadata + usage
```

### Streaming chat

```text
Client
  │ POST /api/v1/chat/stream
  ▼
Route calls service.assert_ready() before opening the stream
  ▼
StreamingResponse (text/event-stream)
  ├─ event: token   incremental visible text
  ├─ event: done    final answer + metadata + usage
  └─ event: error   classified error envelope
```

Streaming uses `astream()`. Fallback is allowed only before the first token. After a token is sent, a provider failure terminates the stream with an error event instead of switching models mid-response.

---

## 4. LLM gateway design

### Model roles

| Role | Environment variable | Fallback when unset |
|---|---|---|
| `agent` | `OPENROUTER_MODEL` | none — required |
| `answer` | `OPENROUTER_ANSWER_MODEL` | primary model |
| `evaluation` | `OPENROUTER_EVALUATION_MODEL` | primary model |
| fallback | `OPENROUTER_FALLBACK_MODEL` | none — optional |

The fallback chain is `[role model, fallback model]`, de-duplicated. `OPENROUTER_ALLOW_FALLBACK=false` disables the second entry.

### Capability gating

The catalog maps OpenRouter parameters to capabilities:

| Catalog parameter | Capability |
|---|---|
| `tools` | tool calling |
| `structured_outputs` | structured output |
| `response_format` | JSON mode |

`structured()` and `bind_tools()` walk the fallback chain and use the first model whose capability is `True`. If none qualifies, they raise `model_capability_not_supported` without calling the provider. Disabling catalog validation makes capabilities `unverified`, which is treated as unsupported for gated features.

### Failure classification

| Provider condition | Domain error | Fallback eligible |
|---|---|---|
| 401/403 | `OpenRouterAuthenticationError` | no |
| 402 / credit messages | `OpenRouterPaymentRequiredError` | yes |
| 429 | `OpenRouterRateLimitError` | yes |
| 404 / no endpoints | `OpenRouterModelUnavailableError` | yes |
| timeout | `OpenRouterTimeoutError` | yes |
| 5xx | `OpenRouterUpstreamError` | yes |
| other 4xx | `InvalidRequestError` | no |

Classification inspects the exception chain, so wrapped SDK errors are still mapped. `Retry-After` is preserved when present. Provider text is sanitized before it is logged or returned.

### Usage and cost

For each attempt the service records:

- `requested_model` and actual `model`
- `provider`
- input, output, and total tokens
- cached input tokens when reported
- `cost_credits` when reported
- `cost_source` (`provider_reported` or `unavailable`)
- latency in milliseconds
- finish reason and generation ID when available
- fallback state and reason
- request ID

OpenRouter returns usage and cost automatically. Phase 1 deliberately does not send the deprecated `usage` or `stream_options` request parameters.

---

## 5. API boundary

| Endpoint | Notes |
|---|---|
| `GET /health` | Liveness; always returns version, environment, request ID. |
| `GET /health/ready` | 503 until key and primary model are configured. |
| `GET /api/v1/info` | Sanitized configuration and feature flags. |
| `GET /api/v1/models` | Role models, catalog status, verified capabilities. |
| `POST /api/v1/chat` | JSON response. |
| `POST /api/v1/chat/stream` | SSE response. |

Errors share one envelope:

```json
{
  "error": {
    "code": "openrouter_rate_limited",
    "message": "The model provider is rate limiting requests.",
    "details": {},
    "request_id": "…",
    "retry_after": 3
  }
}
```

`request_id` is generated or propagated by `RequestContextMiddleware` and also returned in `X-Request-ID`.

---

## 6. Cross-cutting concerns

### Configuration

`pydantic-settings` loads `.env` and environment variables into a validated `Settings` object. API keys use `SecretStr`. Model fields normalize empty strings to `None`. URLs are validated as absolute HTTP(S). Log level and API prefix are validated.

### Logging

One JSON object per line with timestamp, level, logger, message, request ID, and event-specific fields. LLM calls log model, tokens, credits, latency, fallback state, and error code. Prompts, completions, headers, and keys are not logged. Noisy transport loggers are reduced to `WARNING`.

### Request context

A raw ASGI middleware assigns a request ID, stores it in a context variable, and emits access logs with method, path, status, and duration. Using ASGI rather than a response-buffering middleware keeps SSE incremental.

### Security

- The OpenRouter key is only read by the backend.
- `GET /api/v1/info` never serializes the key.
- Error messages are sanitized for bearer tokens.
- CORS defaults to the local dashboard origin; it is configurable.
- Phase 1 has no user authentication. The API is intended for local development until an auth layer is added.

---

## 7. Planned phase interactions

### Phase 2 — RAG

- Ingest documents, chunk with overlap, embed, store in ChromaDB.
- Retrieve top-k passages, build grounded prompts, return citations.
- Answer generation uses the `answer` role through the existing service.
- Ingestion records source hashes so re-indexing is idempotent.

### Phase 3 — MCP

- A knowledge MCP server exposes document search and lookup tools.
- A research MCP server exposes external retrieval with timeouts and source attribution.
- The backend acts as a real MCP client; tools are discovered at runtime.
- Tool definitions are only bound when the catalog confirms tool-calling support.

### Phase 4 — LangGraph agent

- Graph nodes: classify, retrieve, call tool, reflect, answer.
- State includes messages, tool results, retrieved chunks, and trace metadata.
- Every LLM step still goes through the centralized service.
- Tool loops are bounded to prevent runaway cost.

### Phase 5 — Semantic cache

- Cache key includes embedding, model, prompt version, and retrieval context hash.
- Redis Stack provides vector similarity search.
- TTL and versioning prevent stale answers after document or prompt changes.
- Cache hits and misses are recorded for analytics.

### Phase 6 — Observability

- Langfuse traces for LLM calls, tool calls, retrieval, and cache decisions.
- OpenTelemetry spans and metrics for the API and background work.
- Request IDs correlate logs, traces, and evaluation records.

### Phase 7 — Evaluations

- Ragas metrics for faithfulness, answer relevancy, and context precision/recall.
- Custom metrics for citation validity, tool selection, latency, and cost.
- Versioned datasets and regression thresholds.
- The `evaluation` model role isolates evaluator traffic from user traffic.

### Phase 8 — Dashboard

- Multipage Streamlit app: chat, knowledge base, traces, cache analytics, evaluations.
- Calls only FastAPI.
- Displays provider-reported cost units honestly and labels them as credits.

### Phase 9 — Persistence and runtime

- PostgreSQL for documents, sessions, eval runs, and cache metadata (Redis remains the hot cache).
- Alembic migrations.
- Docker Compose with API, dashboard, Redis Stack, Postgres, and optional Langfuse.
- Integration tests against real containers.

---

## 8. Known architectural risks

| Risk | Mitigation |
|---|---|
| `langchain-openrouter` is Beta | Exact pin; isolated behind the LLM service; adapter tests. |
| LangChain 1.x churn | Pin core-compatible versions; validate LangGraph/Ragas before adding them. |
| Model capability variance | Catalog verification; refuse unknown capabilities. |
| Streaming cannot safely switch models | Fallback only before first token; explicit error event otherwise. |
| Windows host lacks `uvloop` | Standard asyncio; containerize heavy phases if needed. |
| ChromaDB/PyTorch on Windows | Validate in Phase 2 or run Linux containers. |
| Redis vector search | Require Redis Stack, not plain Redis. |
| Cost unit confusion | Report `cost_credits` and `cost_source`; no USD conversion. |
| No auth in Phase 1 | Local-only use; add auth before exposing the API. |
