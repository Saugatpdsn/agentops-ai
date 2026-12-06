# AgentOps AI — Architecture

This document describes the target system and the boundaries that Phases 1–6 establish. It separates what is implemented from what is planned so the repository never implies capabilities that do not exist yet.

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
│ (impl.)  │ │ (implemented) │ │ (implemented)      │
└───┬──────┘ └───────┬───────┘ └────────────────────┘
    │                │
    │        ┌───────▼────────┐
    │        │ Embeddings     │
    │        │ local FastEmbed│
    │        │ (ONNX, Phase 2)│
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
| RAG pipeline | Ingestion, chunking, local embeddings, Chroma retrieval, citations | 2 (implemented) |
| MCP servers | Knowledge search and research tools exposed over MCP | 3 (implemented) |
| LangGraph agent | Stateful tool selection and orchestration | 4 (implemented) |
| Semantic cache | Embedding-similarity cache with TTL and version keys | 5 (implemented) |
| Observability | Langfuse traces and OpenTelemetry spans/metrics | 6 (implemented) |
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

### Phase 2 ingestion

```text
Client
  │ POST /api/v1/knowledge/documents[/upload]
  ▼
FastAPI route                    Pydantic/form validation
  ▼
loaders.extract_document()       txt/md decode or PDF text extraction
  ▼
RAGService.ingest()
  ├─ normalize_text()            line endings, whitespace, blank lines
  ├─ content_hash() + doc id     content-addressed identity
  ├─ find_by_source()            detect exact duplicate or stale source
  ├─ chunk_text()                bounded windows + sentence/word boundaries
  ├─ embeddings.embed_documents() local FastEmbed ONNX
  ├─ store.add_chunks()          Chroma upsert with metadata JSON
  └─ delete old source chunks    only when content changed
  ▼
IngestDocumentResponse           created/replaced flags + chunk metadata
```

### Phase 2 retrieval and answer

```text
Client
  │ POST /api/v1/rag/query
  ▼
RAGService.answer()
  ├─ search()                    embed query, Chroma cosine top-k
  ├─ no hits?                    deterministic no-evidence answer, no LLM call
  ├─ build_grounded_prompt()     numbered, bounded source block
  ├─ OpenRouterLLMService.chat(ModelRole.ANSWER)
  ├─ build_citations()           only markers the answer actually used
  └─ RAGAnswer                   answer, citations, grounded, latencies, usage
  ▼
RAGQueryResponse
```

Search filters (`source`, `document_ids`) are translated into a Chroma `where` clause. Scores are cosine similarity in `[-1, 1]`, floored/clamped before the configured threshold is applied.

### Phase 3 MCP discovery and tool call

```text
Client
  │ GET /api/v1/mcp/tools
  ▼
MCPClientService.list_tools()
  ├─ cache hit?                  return cached discovery
  ├─ spawn knowledge server      stdio subprocess (sys.executable -m ...)
  ├─ spawn research server       stdio subprocess
  ├─ list_tools() per server     MCP handshake + schemas
  ├─ normalize names             server.tool
  └─ bindability()               OpenRouter catalog tool_calling gate
  ▼
MCPToolListResponse

Client
  │ POST /api/v1/mcp/tools/call
  ▼
MCPClientService.call_tool()
  ├─ resolve server + tool       qualified or unambiguous short name
  ├─ spawn server                fresh subprocess connection
  ├─ call_tool(arguments)        MCP request with timeout
  ├─ normalize content           text blocks + structured content
  └─ MCPToolResult               is_error, text, latency
  ▼
MCPToolCallResponse
```

The knowledge server calls back into FastAPI at `MCP_SERVER_API_BASE_URL`; the research server performs outbound HTTP(S) after URL validation. Failed tools return `is_error=true` and a readable reason rather than crashing the API.

### Phase 4 LangGraph agent

```text
Client
  │ POST /api/v1/agent/run
  ▼
AgentService.run()
  ├─ AGENT_ENABLED?              otherwise agent_disabled
  ├─ use_tools=false?            direct answer through answer role
  ├─ discover MCP tools          MCPClientService.list_tools()
  ├─ bindability gate            catalog tool_calling=true required
  ├─ build tool definitions      safe aliases + MCP descriptors
  ▼
LangGraph
  ├─ agent node                  OpenRouterLLMService.chat_with_tools()
  │    ├─ tool calls?            -> tools node
  │    └─ final text?            -> answer node
  ├─ tools node                  MCPClientService.call_tool() per call
  │    ├─ observation            ToolMessage back to agent
  │    └─ error                  readable observation, run continues
  ├─ loop bound                  AGENT_MAX_STEPS
  └─ answer node                 final text or synthesis from observations
  ▼
AgentRunResponse                 answer, trace, tool calls, usage, latency
```

The agent never calls MCP or a provider SDK directly. Tool binding is capability-gated, tool errors become observations, and the step limit is enforced before another model turn.

### Phase 5 semantic cache

```text
Client
  │ POST /api/v1/rag/query
  ▼
RAGService.answer()
  ├─ search()                    embed query, Chroma cosine top-k
  ├─ no hits?                    deterministic no-evidence answer, no cache
  ├─ history present?            bypass cache, answer conversationally
  ├─ SemanticCacheService.lookup()
  │    ├─ embed question         local FastEmbed (reused on miss)
  │    ├─ FT.SEARCH KNN 1        filter: model, prompt, context, params
  │    ├─ similarity >= threshold? -> cached answer, no LLM call
  │    └─ Redis failure?         fail open and continue uncached
  ├─ OpenRouterLLMService.chat(ModelRole.ANSWER)
  ├─ build_citations()           only markers the answer actually used
  └─ SemanticCacheService.store() payload + vector + TTL, best effort
  ▼
RAGQueryResponse                 answer, citations, cache metadata
```

Cache keys combine the question embedding with the answer model, prompt version, retrieved-context hash, and generation parameters. A different document set, prompt, model, temperature, or token limit is a different key, so stale or mismatched answers are unreachable rather than merely unlikely. Entries expire by TTL, and `POST /api/v1/cache/clear` removes them immediately.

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
| `GET /health/ready` | 503 until key and primary model are configured; when RAG is enabled, checks the Chroma collection too; when the cache is enabled, checks Redis. |
| `GET /api/v1/info` | Sanitized configuration and feature flags. |
| `GET /api/v1/models` | Role models, catalog status, verified capabilities. |
| `POST /api/v1/chat` | JSON response. |
| `POST /api/v1/chat/stream` | SSE response. |
| `POST /api/v1/knowledge/documents` | JSON document ingestion. |
| `POST /api/v1/knowledge/documents/upload` | Multipart txt/md/pdf ingestion. |
| `GET /api/v1/knowledge/documents` | Document list. |
| `GET /api/v1/knowledge/documents/{id}` | Document detail with chunks. |
| `DELETE /api/v1/knowledge/documents/{id}` | Delete document chunks. |
| `POST /api/v1/knowledge/search` | Semantic retrieval only. |
| `GET /api/v1/knowledge/stats` | Index counts and configuration. |
| `POST /api/v1/rag/query` | Grounded answer with citations. |
| `POST /api/v1/agent/run` | Bounded LangGraph agent with optional MCP tools. |
| `GET /api/v1/cache/stats` | Cache configuration, availability, counters, entries, and hit rate. |
| `POST /api/v1/cache/clear` | Delete all cache entries and reset counters. |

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
- MCP research tools allow only HTTP(S), block private/loopback/internal hosts by default, revalidate redirects, cap response bytes and text, and reject unsupported content types.
- Fetched web content is treated as untrusted data, never as instructions.
- Phase 1 has no user authentication. The API is intended for local development until an auth layer is added.

---

## 7. Phase interactions and implementation status

### Phase 2 — RAG (implemented)

- Ingest text, Markdown, and PDF documents through JSON or multipart upload.
- Normalize and chunk with paragraph/sentence-aware character windows and overlap.
- Embed locally with FastEmbed ONNX; store vectors and metadata in a persistent ChromaDB collection.
- Retrieve top-k chunks with cosine similarity and optional source/document filters.
- Build grounded prompts, call the `answer` role through the existing service, and return only citations the answer references.
- Content-addressed document IDs make identical re-ingestion idempotent; changed content for the same source replaces old chunks.
- Return a deterministic no-evidence answer without an LLM call when retrieval is empty.

### Phase 3 — MCP (implemented)

- The backend is a real MCP client using the official `mcp` SDK. Servers are launched locally over stdio.
- A knowledge MCP server exposes document search, lookup, listing, and stats. It proxies the FastAPI knowledge endpoints so only the API process owns ChromaDB.
- A research MCP server exposes bounded external retrieval with attribution, timeouts, byte/character caps, and private-host blocking.
- Tools are discovered at runtime with a short cache; names are normalized to `server.tool`.
- Tool definitions are only reported as bindable when the OpenRouter catalog confirms `tool_calling=true`. Unverified is treated as unsupported.
- Every discovery or call uses a fresh subprocess connection, so a crashed server cannot poison later requests.

### Phase 4 — LangGraph agent (implemented)

- Graph nodes: `agent` (reason and choose tools), `tools` (MCP execution), and `answer` (final text or synthesis).
- State includes messages, discovered tool definitions, tool results, trace metadata, and aggregated usage.
- Every model step still goes through the centralized service; every tool call goes through the MCP client.
- Tool loops are bounded by `AGENT_MAX_STEPS`; exhausted runs synthesize an answer from observations.
- Tool errors are observations, not crashes. Missing tools or disabled MCP fall back to a direct answer.

### Phase 5 — Semantic cache (implemented)

- Redis Stack (RediSearch) stores one hash per answer plus a stats hash; plain Redis is not sufficient.
- The key includes the question embedding, answer model, prompt version, retrieved-context hash, and generation parameters.
- The prompt version is derived from the grounded prompt text unless `SEMANTIC_CACHE_PROMPT_VERSION` overrides it, so prompt edits invalidate old entries.
- Cache lookup happens after retrieval, so the retrieved context is part of the key; no-evidence answers and conversational requests with history bypass the cache.
- Entries expire by TTL. Cache hits do not call the model and report `cache.hit=true`, similarity, and age.
- Redis failures fail open: RAG answers continue uncached. `/health/ready` reports the cache only when it is enabled.
- Hits, misses, stores, errors, entries, and hit rate are exposed through `/api/v1/cache/stats`.
- Cache state is per-index; `POST /api/v1/cache/clear` removes entries and resets counters.

### Phase 6 — Observability (implemented)

- One optional observability service in `backend/app/observability/` is injected into the LLM gateway, MCP client, RAG service, semantic cache, agent, and HTTP middleware. It is disabled by default and fail-open.
- A single OpenTelemetry `TracerProvider` feeds the Langfuse exporter and an optional OTLP/HTTP exporter, so both backends see the same trace tree.
- Langfuse observations cover LLM generations, tool calls, retrieval, cache decisions, answer chains, and agent runs.
- OpenTelemetry spans cover `http.request` plus every service operation; OTLP metrics cover LLM calls/tokens/cost/latency, tool calls/latency, retrieval, and cache decisions.
- `X-Request-ID` is echoed on responses, propagated into child spans as `request.id`, and written to logs. Access logs also include the OpenTelemetry trace ID.
- Prompts, answers, tool arguments, tool output, and document text are not exported unless `OBSERVABILITY_CAPTURE_CONTENT=true`.
- `/api/v1/info` reports observability configuration and honest Langfuse/OTLP feature flags without exposing credentials.
- The default test suite uses in-memory span exporters and metric readers, so no Langfuse account or collector is required.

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
| ChromaDB/FastEmbed on Windows | Verified embedded on this host; ONNX CPU only; no PyTorch dependency. |
| Local embedding model download | Lazy load; first ingest needs network or a pre-populated cache; cache path is configurable. |
| Retrieval quality | Configurable chunking, top-k, and similarity threshold; Phase 7 evals will measure faithfulness and recall. |
| Single-process ingestion lock | Ingestion is serialized in-process; multi-worker deployment would need an external lock or queue. |
| Redis vector search | Require Redis Stack, not plain Redis. |
| Observability backend outage | Optional exporters are fail-open; requests continue with logs only. Content capture is off by default. |
| Cost unit confusion | Report `cost_credits` and `cost_source`; no USD conversion. |
| No auth in Phase 1 | Optional API-key middleware now protects non-public routes; production mode refuses to start without `API_KEY`. |

---

## 9. Implementation status (Phases 7-9)

- **Phase 7 implemented.** Deterministic metrics, optional OpenRouter LLM judge,
  optional Ragas adapter, JSON datasets, single/batch runs, append-only history,
  regression comparison, metrics aggregation, and the required `/evaluations`
  endpoints. Unavailable metrics stay null with explanations.
- **Phase 8 implemented.** Multipage Streamlit dashboard backed only by live
  FastAPI calls, with timeouts, error envelopes, empty states, and Plotly charts.
- **Phase 9 implemented.** Docker Compose for API/dashboard/Postgres/Redis/Chroma,
  persistent volumes, health checks, Alembic migrations, SQLAlchemy evaluation
  history, API-key authentication, rate limiting, tenant-isolated cache keys,
  DOCX upload validation, database readiness checks, and graceful shutdown.
- Langfuse/OTLP remain optional and fail-open; the local privacy-safe trace
  buffer powers the dashboard without external credentials.
- See `docs/phase-7.md`, `docs/phase-8.md`, and `docs/phase-9.md` for operations.

