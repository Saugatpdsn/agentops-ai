# AgentOps AI

AgentOps AI is an AI engineering portfolio project that will combine **MCP tool use, LLM observability, evaluations, RAG, and semantic caching** into one integrated knowledge assistant.

This repository currently contains **Phase 1 (the centralized OpenRouter LLM gateway), Phase 2 (local document RAG with citations), Phase 3 (MCP client plus knowledge and research tool servers), Phase 4 (a bounded LangGraph agent that orchestrates those tools), Phase 5 (a Redis semantic cache for grounded answers), and Phase 6 (optional Langfuse and OpenTelemetry tracing and metrics)**. Later phases add Ragas evaluations, the Streamlit dashboard, PostgreSQL, and Docker Compose.

> Phases 1–6 are real, runnable, and tested. The roadmap and current limitations are listed below.

---

## Phase status

### Phase 1 — foundation and OpenRouter gateway

Implemented and verified:

- Python 3.12 project scaffold with `pyproject.toml`, editable install, and dev tooling.
- Environment-backed settings with `SecretStr` API keys and no hardcoded models.
- Centralized OpenRouter service using the official `langchain-openrouter` integration.
- Role-based model selection: `agent`, `answer`, `evaluation`.
- Explicit, recorded fallback model behavior (no silent switching).
- Non-streaming chat and SSE streaming.
- OpenRouter error classification: auth, payment/credits, rate limit, unavailable model, timeout, upstream, invalid request.
- Token usage, cached-token count, provider-reported cost, model identity, provider, generation ID, and latency capture.
- OpenRouter model-catalog validation and capability discovery:
  - `tools` → tool calling
  - `structured_outputs` → structured output
  - `response_format` → JSON mode
- Capability-gated tool binding and structured-output helpers.
- FastAPI health, readiness, info, model metadata, chat, and streaming endpoints.
- Request IDs, CORS, consistent error envelopes, and structured JSON logging.
- Live smoke check against the real public OpenRouter model catalog passed.

### Phase 2 — local RAG with citations

Implemented and verified:

- Text, Markdown, and PDF ingestion through JSON and multipart upload.
- Paragraph/sentence-aware character chunking with word-boundary overlap.
- Local CPU embeddings via FastEmbed (`BAAI/bge-small-en-v1.5`, 384 dimensions), no embeddings API key.
- ChromaDB persistent local collection with cosine similarity.
- Idempotent re-ingestion and source-based replacement of stale chunks.
- Semantic search with source and document filters, similarity threshold, and top-k limits.
- Grounded answer generation through the existing `answer` role and OpenRouter service.
- Citations limited to the sources the model actually references, with excerpts and character offsets.
- Deterministic no-evidence answer that skips the LLM when retrieval is empty.
- Document listing, detail, deletion, and knowledge-base statistics endpoints.
- RAG readiness check and honest feature flags in `/api/v1/info`.
- Real FastEmbed + Chroma end-to-end smoke test passed on this Windows host.

### Phase 3 — MCP client and tool servers

Implemented and verified:

- Real MCP client over stdio using the official `mcp` SDK, launched by the backend.
- Runtime tool discovery with a configurable cache and per-operation connections.
- Knowledge MCP server exposing search, document detail, listing, and stats tools.
- Research MCP server exposing bounded URL fetching with attribution.
- SSRF protections: HTTP(S) only, private/loopback hosts blocked by default, redirect revalidation, response byte caps, and text caps.
- HTML-to-text extraction without a browser dependency.
- Qualified tool names, argument forwarding, and normalized text/structured results.
- Capability-gated bindability using the OpenRouter catalog: unverified models are not reported as tool-capable.
- `GET /api/v1/mcp/servers`, `GET /api/v1/mcp/tools`, and `POST /api/v1/mcp/tools/call`.
- MCP readiness/feature reporting in `/api/v1/info`.
- Real end-to-end smoke test: API → MCP client → knowledge server → HTTP API → FastEmbed → Chroma retrieval.

### Phase 4 — LangGraph agent orchestration

Implemented and verified:

- Bounded LangGraph state machine: `agent → tools → agent → … → answer`.
- Tool discovery and binding through the existing MCP client, with the OpenRouter catalog tool-calling gate.
- MCP tools exposed to the model as OpenAI-compatible function definitions with safe aliases.
- Tool calls executed through `MCPClientService`, with per-call traces, errors, and latency.
- Automatic fallback to a direct answer when tools are disabled, unavailable, or not requested.
- Final-answer synthesis from tool observations when the step limit is reached.
- Aggregated token usage, provider-reported cost, model calls, and total latency per run.
- `POST /api/v1/agent/run` and agent fields in `/api/v1/info`.
- Real end-to-end smoke test: LangGraph → MCP client → knowledge server → FastAPI → FastEmbed → ChromaDB.

### Phase 5 — Redis semantic cache

Implemented and verified:

- Redis Stack (RediSearch) vector index for embedding-similarity cache lookups.
- Cache key includes the question embedding, answer model, prompt version, retrieved-context hash, and generation parameters.
- TTL-based expiry plus version filters that make old prompt/context entries unreachable.
- Fail-open behavior: a Redis outage degrades to uncached answers instead of failing requests.
- Per-entry hit counts plus aggregate hits, misses, stores, errors, entries, and hit rate.
- `cache` metadata on RAG responses (`hit`, `reason`, `similarity`, `age_seconds`).
- `GET /api/v1/cache/stats`, `POST /api/v1/cache/clear`, and cache fields in `/api/v1/info`.
- Optional readiness check for Redis when the cache is enabled.
- Real end-to-end smoke test: FastEmbed → ChromaDB retrieval → Redis Stack KNN → cached answer with one LLM call across two identical queries.

### Phase 6 — Langfuse + OpenTelemetry observability

Implemented and tested:

- One optional observability layer shared by the API, LLM gateway, MCP client, RAG service, semantic cache, and agent.
- Langfuse observations for LLM generations, tool calls, retrieval, cache decisions, chains, and agent runs.
- OpenTelemetry spans for HTTP requests and every service operation, using a single `TracerProvider` shared with Langfuse.
- Optional OTLP/HTTP trace and metric export, plus in-process metrics for LLM tokens/cost/latency, tool calls, retrieval, and cache hits.
- Request-ID correlation: every request gets `X-Request-ID`, child spans carry `request.id`, and access logs include the trace ID.
- Content capture is off by default, so prompts, answers, document text, tool arguments, and tool output are not exported unless explicitly enabled.
- Fail-open behavior: missing credentials, an unavailable collector, or SDK initialization errors never break an API request. The default suite needs no Langfuse account or collector.

Not implemented yet (later phases): Ragas evaluations, Streamlit dashboard, PostgreSQL/Alembic, Docker Compose.

---

## Quickstart (Windows PowerShell)

### 1. Create the environment

The project requires **Python 3.12**. This machine also has Python 3.13 as the default `python`, so invoke 3.12 explicitly.

```powershell
cd C:\Users\A C E R\Desktop\agentops-ai
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

If you prefer activating the venv:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Configure OpenRouter

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set at least:

```dotenv
OPENROUTER_API_KEY=your-key
OPENROUTER_MODEL=<provider>/<model>
```

`OPENROUTER_MODEL` deliberately has **no default**. Choose a model from <https://openrouter.ai/models>. Validate it with the API after starting the server:

```powershell
Invoke-RestMethod http://localhost:8000/api/v1/models | ConvertTo-Json -Depth 6
```

### 3. Run the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 8000
```

- Swagger UI: <http://localhost:8000/docs>
- Health: <http://localhost:8000/health>
- Readiness: <http://localhost:8000/health/ready>

### 4. Test a chat call

```powershell
$body = @{ message = "Explain what AgentOps AI is." } | ConvertTo-Json
Invoke-RestMethod -Method Post `
  -Uri http://localhost:8000/api/v1/chat `
  -ContentType "application/json" `
  -Body $body
```

Streaming with `curl.exe`:

```powershell
curl.exe -N -X POST http://localhost:8000/api/v1/chat/stream `
  -H "Content-Type: application/json" `
  -d "{\"message\":\"Hello\"}"
```

### 5. Ingest a document and ask a grounded question

The first ingestion downloads the embedding model (about 90 MB) and caches it under `./data/embeddings`.

```powershell
$body = @{
  title = "Refund policy"
  source = "refunds.md"
  content = "Customers may request a refund within 30 days of purchase. Shipping damage must be reported within seven days."
  metadata = @{ team = "support" }
} | ConvertTo-Json -Depth 4

Invoke-RestMethod -Method Post `
  -Uri http://localhost:8000/api/v1/knowledge/documents `
  -ContentType "application/json" `
  -Body $body
```

Search the indexed chunks:

```powershell
$query = @{ query = "How long do refunds take?"; top_k = 3 } | ConvertTo-Json
Invoke-RestMethod -Method Post `
  -Uri http://localhost:8000/api/v1/knowledge/search `
  -ContentType "application/json" `
  -Body $query
```

Ask a grounded question. This step needs `OPENROUTER_API_KEY` and `OPENROUTER_MODEL`:

```powershell
$question = @{ question = "What is the refund window?" } | ConvertTo-Json
Invoke-RestMethod -Method Post `
  -Uri http://localhost:8000/api/v1/rag/query `
  -ContentType "application/json" `
  -Body $question
```

You can also upload a file:

```powershell
curl.exe -X POST http://localhost:8000/api/v1/knowledge/documents/upload `
  -F "file=@C:\path\to\policy.pdf" `
  -F "metadata={\"team\":\"support\"}"
```

### 6. Discover and call MCP tools

The backend launches both MCP servers locally as stdio subprocesses.

```powershell
Invoke-RestMethod http://localhost:8000/api/v1/mcp/tools?refresh=true | ConvertTo-Json -Depth 8
```

Call the knowledge tool. It reaches the API through `MCP_SERVER_API_BASE_URL`, so keep the address in sync with uvicorn.

```powershell
$body = @{
  tool = "knowledge.search_documents"
  arguments = @{ query = "How long do refunds take?"; top_k = 3 }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post `
  -Uri http://localhost:8000/api/v1/mcp/tools/call `
  -ContentType "application/json" `
  -Body $body
```

Call the research tool:

```powershell
$body = @{
  tool = "research.fetch_url"
  arguments = @{ url = "https://example.com" }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post `
  -Uri http://localhost:8000/api/v1/mcp/tools/call `
  -ContentType "application/json" `
  -Body $body
```

The first discovery or call starts the servers and takes a few seconds. Tool discovery is cached for `MCP_TOOL_CACHE_SECONDS`.

### 7. Run the LangGraph agent

The agent discovers MCP tools, lets the configured agent model choose tools, executes them, and returns a final answer with a trace.

```powershell
$body = @{
  question = "What is the refund window?"
  max_steps = 4
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
  -Uri http://localhost:8000/api/v1/agent/run `
  -ContentType "application/json" `
  -Body $body
```

Set `use_tools = false` for a direct answer without MCP tools. If MCP is disabled or no tools are discovered, the agent falls back to a direct answer and reports `stopped_reason = "no_tools"`.

### 8. Enable the semantic cache (optional)

The cache requires **Redis Stack** (RediSearch), not plain Redis.

```powershell
docker run -d --name agentops-redis -p 6379:6379 redis/redis-stack-server:latest
```

Set `SEMANTIC_CACHE_ENABLED=true` in `.env`. The first identical RAG query is a miss and calls the model; the second is a hit and skips the model. Responses include a `cache` object.

```powershell
Invoke-RestMethod http://localhost:8000/api/v1/cache/stats | ConvertTo-Json
Invoke-RestMethod -Method Post http://localhost:8000/api/v1/cache/clear
```

The cache fails open: if Redis is unavailable, RAG answers continue uncached. `GET /health/ready` reports a failed `semantic_cache` check only when the cache is enabled.

### 9. Enable observability (optional)

Observability is disabled by default. To export to Langfuse, set:

```dotenv
OBSERVABILITY_ENABLED=true
LANGFUSE_ENABLED=true
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```

To send OpenTelemetry traces and metrics to any OTLP/HTTP collector, set:

```dotenv
OBSERVABILITY_ENABLED=true
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
```

The base URL is normalized to `/v1/traces` and `/v1/metrics`. Optional headers use comma-separated `key=value` pairs in `OTEL_EXPORTER_OTLP_HEADERS`. `GET /api/v1/info` reports the active exporters without exposing credentials.

Prompts and outputs are **not** captured by default. Set `OBSERVABILITY_CAPTURE_CONTENT=true` only when the trace backend is approved to store that content.

### 10. Run tests and lint

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check backend tests
```

Expected: **221 passed, 3 skipped**. The skipped tests are opt-in live tests (OpenRouter completion, real embedding download, and Redis Stack cache). No Langfuse or OTLP collector is required.

---

## Configuration

All settings are environment variables, loaded from `.env` when present.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `OPENROUTER_API_KEY` | Yes, to call the LLM | — | OpenRouter API key. Held as `SecretStr`. |
| `OPENROUTER_MODEL` | Yes | — | Primary agent model identifier. No hardcoded default. |
| `OPENROUTER_ANSWER_MODEL` | No | primary | Optional final-answer model. |
| `OPENROUTER_EVALUATION_MODEL` | No | primary | Optional LLM-evaluator model (Phase 7). |
| `OPENROUTER_FALLBACK_MODEL` | No | — | Explicit fallback for retryable failures. |
| `OPENROUTER_ALLOW_FALLBACK` | No | `true` | Enable fallback when a fallback model is set. |
| `OPENROUTER_BASE_URL` | No | `https://openrouter.ai/api/v1` | OpenRouter API base URL. |
| `OPENROUTER_SITE_URL` | No | `http://localhost:8000` | Sent as `HTTP-Referer` attribution. |
| `OPENROUTER_APP_NAME` | No | `AgentOps AI` | Sent as `X-Title` attribution. |
| `OPENROUTER_TIMEOUT_SECONDS` | No | `120` | Provider timeout. |
| `OPENROUTER_MAX_RETRIES` | No | `2` | SDK retries per model. |
| `OPENROUTER_VALIDATE_MODELS` | No | `true` | Validate models against the public catalog. |
| `OPENROUTER_CATALOG_URL` | No | `https://openrouter.ai/api/v1/models` | Catalog endpoint. |
| `OPENROUTER_CATALOG_CACHE_SECONDS` | No | `600` | In-process catalog cache TTL. |
| `OPENROUTER_DEFAULT_TEMPERATURE` | No | `0.0` | Default sampling temperature. |
| `OPENROUTER_DEFAULT_MAX_TOKENS` | No | unset | Let the provider choose when unset. |
| `API_PREFIX` | No | `/api/v1` | Versioned API prefix. |
| `CORS_ORIGINS` | No | `http://localhost:8501` | Comma-separated CORS origins. |
| `LOG_LEVEL` | No | `INFO` | JSON log level. |
| `ENVIRONMENT` | No | `development` | `development`, `test`, or `production`. |
| `RAG_ENABLED` | No | `true` | Enable the knowledge base and RAG endpoints. |
| `EMBEDDING_PROVIDER` | No | `fastembed` | Only `fastembed` is supported. |
| `EMBEDDING_MODEL` | No | `BAAI/bge-small-en-v1.5` | Local FastEmbed ONNX model (384 dimensions). |
| `EMBEDDING_CACHE_DIR` | No | `./data/embeddings` | Model download/cache directory. |
| `EMBEDDING_BATCH_SIZE` | No | `32` | Documents per embedding batch (1–256). |
| `CHROMA_PATH` | No | `./data/chroma` | Local ChromaDB persistence directory. |
| `CHROMA_COLLECTION` | No | `agentops_documents` | Chroma collection name. |
| `RAG_CHUNK_SIZE` | No | `900` | Maximum characters per chunk (100–8000). |
| `RAG_CHUNK_OVERLAP` | No | `150` | Overlap characters; must be below chunk size. |
| `RAG_TOP_K` | No | `4` | Default retrieval count. |
| `RAG_MAX_TOP_K` | No | `20` | Hard upper bound for retrieval. |
| `RAG_MIN_SIMILARITY` | No | `0.0` | Minimum cosine similarity for a hit. |
| `RAG_MAX_CONTEXT_CHARS` | No | `12000` | Prompt context budget. |
| `RAG_MAX_DOCUMENT_CHARS` | No | `2000000` | Maximum normalized document size. |
| `RAG_MAX_UPLOAD_BYTES` | No | `10000000` | Maximum upload size. |
| `RAG_CITATION_EXCERPT_CHARS` | No | `320` | Citation excerpt length. |
| `RAG_ANSWER_MAX_TOKENS` | No | unset | Answer token limit; provider default when unset. |
| `MCP_ENABLED` | No | `true` | Enable MCP discovery and invocation. |
| `MCP_KNOWLEDGE_ENABLED` | No | `true` | Launch the knowledge MCP server. |
| `MCP_RESEARCH_ENABLED` | No | `true` | Launch the research MCP server. |
| `MCP_CONNECT_TIMEOUT_SECONDS` | No | `10` | MCP startup/connect timeout. |
| `MCP_TOOL_TIMEOUT_SECONDS` | No | `30` | MCP tool read timeout. |
| `MCP_TOOL_CACHE_SECONDS` | No | `300` | Tool-discovery cache TTL. |
| `MCP_SERVER_API_BASE_URL` | No | `http://127.0.0.1:8000` | API base URL used by the knowledge server. |
| `MCP_SERVER_API_PREFIX` | No | `/api/v1` | API prefix used by the knowledge server. |
| `MCP_SERVER_HTTP_TIMEOUT_SECONDS` | No | `15` | Knowledge server HTTP timeout. |
| `MCP_RESEARCH_ALLOW_PRIVATE_HOSTS` | No | `false` | Allow private/local research targets. Keep false. |
| `MCP_RESEARCH_TIMEOUT_SECONDS` | No | `15` | Research request timeout. |
| `MCP_RESEARCH_MAX_BYTES` | No | `2000000` | Maximum research response bytes. |
| `MCP_RESEARCH_MAX_CHARS` | No | `20000` | Maximum extracted research characters. |
| `MCP_RESEARCH_USER_AGENT` | No | `AgentOpsAI/0.1 (+local research tool)` | Outbound research user agent. |
| `AGENT_ENABLED` | No | `true` | Enable the LangGraph agent endpoint. |
| `AGENT_MAX_STEPS` | No | `4` | Hard upper bound for agent turns before final-answer synthesis. |
| `SEMANTIC_CACHE_ENABLED` | No | `false` | Enable the Redis semantic cache. |
| `REDIS_URL` | No | `redis://localhost:6379/0` | Redis Stack connection URL. |
| `SEMANTIC_CACHE_INDEX` | No | `agentops_semantic_cache` | RediSearch index name. |
| `SEMANTIC_CACHE_KEY_PREFIX` | No | `agentops:cache` | Key prefix for entries and stats. |
| `SEMANTIC_CACHE_TTL_SECONDS` | No | `86400` | Entry TTL (60–2,592,000). |
| `SEMANTIC_CACHE_SIMILARITY_THRESHOLD` | No | `0.95` | Minimum cosine similarity for a hit. |
| `SEMANTIC_CACHE_TIMEOUT_SECONDS` | No | `1.5` | Redis connect/command timeout. |
| `SEMANTIC_CACHE_PROMPT_VERSION` | No | derived | Optional override; empty derives from the grounded prompt text. |
| `OBSERVABILITY_ENABLED` | No | `false` | Enable tracing and metrics. |
| `OBSERVABILITY_CAPTURE_CONTENT` | No | `false` | Include prompts, answers, tool input, and tool output in spans. |
| `OBSERVABILITY_TIMEOUT_SECONDS` | No | `5` | Exporter timeout. |
| `OTEL_SERVICE_NAME` | No | `agentops-ai` | OpenTelemetry resource service name. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | No | unset | OTLP/HTTP base URL; enables trace and metric export. |
| `OTEL_EXPORTER_OTLP_HEADERS` | No | unset | Comma-separated `key=value` exporter headers. |
| `OTEL_TRACES_SAMPLER_RATIO` | No | `1.0` | Parent-based trace sampling ratio. |
| `OTEL_METRICS_ENABLED` | No | `true` | Create metric instruments when OTLP is configured. |
| `OTEL_METRICS_EXPORT_INTERVAL_MS` | No | `60000` | OTLP metric export interval. |
| `LANGFUSE_ENABLED` | No | `false` | Enable the Langfuse exporter. Requires both keys. |
| `LANGFUSE_PUBLIC_KEY` | No | unset | Langfuse public key. Held as `SecretStr`. |
| `LANGFUSE_SECRET_KEY` | No | unset | Langfuse secret key. Held as `SecretStr`. |
| `LANGFUSE_HOST` | No | `https://cloud.langfuse.com` | Langfuse host (cloud or self-hosted). |
| `LANGFUSE_ENVIRONMENT` | No | `ENVIRONMENT` | Optional Langfuse environment override. |
| `LANGFUSE_RELEASE` | No | `APP_VERSION` | Optional Langfuse release override. |

`DATABASE_URL` remains a later-phase setting and is not consumed yet.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness with version and request ID. |
| `GET` | `/health/ready` | Checks API key and primary model; when RAG is enabled, also checks the Chroma collection; when the cache is enabled, checks Redis. Returns `503` when not ready. |
| `GET` | `/api/v1/info` | Sanitized runtime configuration and honest feature flags. |
| `GET` | `/api/v1/models` | Configured roles, catalog metadata, and verified capabilities. `?refresh=true` bypasses the catalog cache. |
| `POST` | `/api/v1/chat` | Non-streaming chat through OpenRouter. |
| `POST` | `/api/v1/chat/stream` | SSE stream of `token`, `done`, and `error` events. |
| `POST` | `/api/v1/knowledge/documents` | Ingest raw text/Markdown as a document. |
| `POST` | `/api/v1/knowledge/documents/upload` | Upload a `.txt`, `.md`, or `.pdf` file. |
| `GET` | `/api/v1/knowledge/documents` | List ingested documents. |
| `GET` | `/api/v1/knowledge/documents/{id}` | Document summary plus ordered chunks. |
| `DELETE` | `/api/v1/knowledge/documents/{id}` | Delete a document and its chunks. |
| `POST` | `/api/v1/knowledge/search` | Semantic chunk search with optional filters. |
| `GET` | `/api/v1/knowledge/stats` | Document/chunk counts and index configuration. |
| `POST` | `/api/v1/rag/query` | Retrieve evidence and produce a grounded, cited answer. |
| `GET` | `/api/v1/mcp/servers` | MCP server connection status and tool counts. |
| `GET` | `/api/v1/mcp/tools` | Discovered MCP tools, schemas, and model bindability. `?refresh=true` bypasses the cache. |
| `POST` | `/api/v1/mcp/tools/call` | Invoke an MCP tool with JSON arguments. |
| `POST` | `/api/v1/agent/run` | Run the bounded LangGraph agent with optional MCP tools. |
| `GET` | `/api/v1/cache/stats` | Cache configuration, availability, counters, entries, and hit rate. |
| `POST` | `/api/v1/cache/clear` | Delete all cache entries and reset counters. |
| `GET` | `/docs` | Swagger UI. |
| `GET` | `/openapi.json` | OpenAPI schema. |

### Chat request

```json
{
  "message": "What is AgentOps AI?",
  "system": "You are a concise assistant.",
  "history": [
    { "role": "user", "content": "Earlier question" },
    { "role": "assistant", "content": "Earlier answer" }
  ],
  "role": "agent",
  "temperature": 0,
  "max_tokens": 512
}
```

`history` accepts only `user` and `assistant` turns. Hidden reasoning/chain-of-thought is never returned; only user-visible text is streamed or stored in the answer.

### Chat response shape

```json
{
  "answer": "…",
  "metadata": {
    "requested_model": "…",
    "model": "…",
    "provider": "…",
    "role": "agent",
    "latency_ms": 812.4,
    "finish_reason": "stop",
    "fallback_used": false,
    "fallback_reason": null,
    "generation_id": "…",
    "request_id": "…"
  },
  "usage": {
    "input_tokens": 42,
    "output_tokens": 18,
    "total_tokens": 60,
    "cached_tokens": 0,
    "cost_credits": 0.00012,
    "cost_source": "provider_reported"
  }
}
```

Values above illustrate the shape, not a real response.

### SSE events

```text
event: token
data: {"text":"Hello"}

event: done
data: {"answer":"Hello","metadata":{...},"usage":{...}}

event: error
data: {"error":{"code":"openrouter_rate_limited","message":"…","details":{},"request_id":"…"}}
```

### Agent request and response

```json
{
  "question": "What is the refund window?",
  "history": [],
  "use_tools": true,
  "max_steps": 4,
  "temperature": 0,
  "max_tokens": 512
}
```

The response includes the answer, why the run stopped, the MCP tool calls with arguments/results/latency, a compact trace, aggregated usage, and final model metadata.

```json
{
  "answer": "Refunds are available within 30 days [1].",
  "stopped_reason": "final_answer",
  "steps": 2,
  "tool_calls": [
    {
      "step": 1,
      "tool": "knowledge.search_documents",
      "arguments": {"query": "refund window", "top_k": 4},
      "is_error": false,
      "text": "…",
      "latency_ms": 2841.2
    }
  ],
  "trace": [
    {"type": "agent", "name": "agent", "detail": "1 tool call(s)", "latency_ms": 812.0},
    {"type": "tool", "name": "knowledge.search_documents", "detail": "ok", "latency_ms": 2841.2},
    {"type": "agent", "name": "agent", "detail": "final answer", "latency_ms": 640.1},
    {"type": "answer", "name": "answer", "detail": "final_answer", "latency_ms": 0.1}
  ],
  "metadata": {"requested_model": "…", "model": "…", "provider": "…", "role": "agent", "latency_ms": 640.1, "fallback_used": false, "generation_id": "…", "request_id": "…"},
  "usage": {"input_tokens": 120, "output_tokens": 32, "total_tokens": 152, "cached_tokens": 0, "cost_credits": 0.0004, "cost_source": "provider_reported"},
  "model_calls": 2,
  "total_latency_ms": 4302.7
}
```

Values above illustrate the shape, not a real response.

---

## OpenRouter behavior

### Centralized gateway

All model calls go through `backend/app/llm/service.py`. The Streamlit dashboard (Phase 8) will only talk to FastAPI; the API key never leaves the backend.

### Model roles

`OPENROUTER_MODEL` is the agent model. `OPENROUTER_ANSWER_MODEL` and `OPENROUTER_EVALUATION_MODEL` are optional overrides. If either is unset, that role uses the primary model. This lets the project use different models for reasoning, answer generation, and LLM-based evaluation without code changes.

### Capability validation

OpenRouter models do not all support tools or structured output. The service never assumes they do.

- `GET /api/v1/models` reads the public catalog and reports `tool_calling`, `structured_output`, and `json_mode`.
- A capability of `null` means **unverified**, not supported.
- `structured()` and `bind_tools()` refuse to run unless the required capability is confirmed.
- If catalog validation is disabled or the catalog is unreachable, plain chat still works, but tools/structured output remain unverified and are refused.
- Catalog entries are cached in-process; the response reports `source`, `reachable`, `stale`, and errors.

### Fallback semantics

Fallback is attempted only for retryable failures: rate limit, insufficient credits, unavailable model, timeout, and upstream 5xx.

Fallback is **not** attempted for authentication failures, invalid requests, content/policy errors, or unsupported capabilities.

When fallback happens:

- `metadata.requested_model` is the model originally requested.
- `metadata.model` is the model that actually produced the response.
- `metadata.fallback_used` is `true`.
- `metadata.fallback_reason` records the triggering error code.

Streaming fallback is only allowed **before the first token is emitted**. Once bytes are sent, switching models would corrupt the response, so the stream ends with an `error` event instead.

### Usage and cost

OpenRouter returns usage and cost automatically. The service records:

- input, output, and total tokens
- cached input tokens when available
- `cost_credits` when OpenRouter reports it
- `cost_source` = `provider_reported` or `unavailable`

No cost is estimated or fabricated. `cost_credits` uses OpenRouter's reported credit unit; the dashboard should label it accordingly.

---

## Knowledge base and RAG behavior

### Ingestion

`POST /knowledge/documents` accepts JSON with `title`, `content`, `source`, and optional flat `metadata`. `POST /knowledge/documents/upload` accepts `.txt`, `.md`, and `.pdf` files plus optional form fields for title, source, and metadata (JSON object).

- Text is normalized (line endings, trailing spaces, excess blank lines).
- PDFs are parsed with `pypdf`; scanned/image-only PDFs have no extractable text and are rejected with `empty_document`.
- Document IDs are content-addressed from the source plus content hash.
- Re-ingesting identical content for the same source is idempotent and returns `created=false`.
- Re-ingesting changed content for the same source stores the new chunks and removes the old document.
- Metadata values must be flat strings, numbers, or booleans.

### Chunking and embeddings

Chunking uses a character window with paragraph/sentence-aware break points and word-boundary overlap. Offsets in responses refer to the normalized text.

Embeddings run locally on CPU through FastEmbed (`BAAI/bge-small-en-v1.5`, 384 dimensions). The model downloads once on first use into `EMBEDDING_CACHE_DIR`. ChromaDB receives supplied vectors and does not download or call an embedding model.

### Retrieval and citations

`POST /knowledge/search` returns the top chunks with cosine similarity scores and optional `source` / `document_ids` filters.

`POST /rag/query`:

1. Retrieves the top-k chunks.
2. Returns a deterministic no-evidence answer **without calling the LLM** when nothing is retrieved.
3. Builds a bounded source block, numbered `[1]…[n]`.
4. Calls the existing `answer` role through `OpenRouterLLMService`.
5. Returns only citations the model actually references with `[n]`, including source, chunk, score, excerpt, and offsets.

`grounded` is `true` only when at least one valid citation is present. A model answer without citations is returned as `grounded=false`.

### Persistence and concurrency

ChromaDB persists to `CHROMA_PATH` using a cosine HNSW collection. Ingestion is serialized in-process to keep source replacement consistent. The collection records the embedding model; starting with a different model raises `knowledge_base_unavailable` until a new collection is used or the index is rebuilt.

---

## MCP behavior

### Servers and tools

The backend is a real MCP client. It launches configured servers as local stdio subprocesses with `sys.executable`.

| Server | Tools | Purpose |
|---|---|---|
| `knowledge` | `search_documents`, `get_document`, `list_documents`, `knowledge_stats` | Proxy the local knowledge API. |
| `research` | `fetch_url`, `fetch_urls` | Bounded public URL retrieval with attribution. |

The knowledge server calls FastAPI instead of opening ChromaDB directly, so only one process owns the local index.

### Discovery and invocation

- `GET /api/v1/mcp/tools` starts each server, lists tools, and normalizes names to `server.tool`.
- Discovery is cached for `MCP_TOOL_CACHE_SECONDS`; `?refresh=true` bypasses the cache.
- Each discovery or call uses a fresh subprocess connection. A crashed server cannot break later requests, at the cost of a few seconds of startup latency.
- `POST /api/v1/mcp/tools/call` accepts a qualified name (`research.fetch_url`), or an unqualified name when exactly one tool matches.

### Bindability

Tool discovery and tool binding are separate:

- Tools are always discoverable when MCP is enabled.
- `bindable` is `true` only when an `OPENROUTER_MODEL` is configured and the OpenRouter catalog confirms `tool_calling=true`.
- An unverified capability is treated as unsupported, never assumed.
- `capability_source` and `capability_error` explain the decision.

The Phase 4 agent uses this gate before binding tools.

### Research safety

The research server is conservative by default:

- Only HTTP and HTTPS are allowed.
- `localhost`, loopback, private, link-local, multicast, reserved, and internal hosts are blocked.
- Redirects are followed manually (maximum five) and every target is revalidated.
- Response bytes and extracted characters are capped.
- Unsupported content types are rejected.
- Scripts, styles, and templates are removed from HTML.
- Fetched content is treated as untrusted data, never as instructions.
- `MCP_RESEARCH_ALLOW_PRIVATE_HOSTS=true` exists for local testing only.

Expected tool failures are returned as MCP tool errors (`is_error=true`) with a readable reason. Unexpected Python exceptions are replaced by the MCP SDK with a generic message so internals are not leaked.

---

## Agent behavior

### Graph

```text
agent (reason / choose tools) ──> tools (MCP) ──> agent ──> … ──> answer
```

- `agent` calls the `agent` model role with discovered MCP tools bound as function definitions.
- `tools` executes requested tools through `MCPClientService` and feeds normalized results back as tool messages.
- `answer` returns the model's final answer, or synthesizes one from tool observations when `AGENT_MAX_STEPS` is reached.
- Every model call still goes through `OpenRouterLLMService`; no provider SDK is called from the agent.

### Bounded execution

- `AGENT_MAX_STEPS` is a hard upper bound; a request may ask for fewer steps but cannot exceed the setting.
- Tool errors are returned to the model as observations instead of crashing the run.
- The final response records `stopped_reason`: `final_answer`, `max_steps`, `no_tools`, or `direct_answer`.

### Tool binding

- Tools are only bound when the OpenRouter catalog confirms `tool_calling=true` for the configured agent model.
- MCP qualified names such as `knowledge.search_documents` are exposed to the model with safe aliases such as `knowledge__search_documents`; traces report the qualified name.
- If MCP is disabled or no tools are discovered, the agent answers directly and reports `no_tools`.
- `use_tools=false` skips MCP discovery entirely and answers through the `answer` role.

---

## Error handling

| Condition | HTTP status | Error code |
|---|---|---|
| Missing key or model | `503` | `openrouter_not_configured` |
| Invalid/unauthorized key | `502` | `openrouter_authentication_failed` |
| Insufficient credits/quota | `502` | `openrouter_insufficient_credits` |
| Rate limited | `429` | `openrouter_rate_limited` (includes `Retry-After` when available) |
| Model unavailable | `502` | `openrouter_model_unavailable` |
| Timeout | `504` | `openrouter_timeout` |
| Upstream provider failure | `502` | `openrouter_upstream_error` |
| Unverified/unsupported capability | `503` | `model_capability_not_supported` |
| RAG disabled | `503` | `rag_disabled` |
| Chroma/collection unavailable | `503` | `knowledge_base_unavailable` |
| Embedding model unavailable | `503` | `embedding_model_unavailable` |
| Document not found | `404` | `document_not_found` |
| Unsupported upload type | `415` | `unsupported_document_type` |
| Upload or document too large | `413` | `document_too_large` |
| PDF parse failure | `422` | `document_parse_error` |
| Empty/unreadable document | `422` | `empty_document` |
| MCP disabled | `503` | `mcp_disabled` |
| MCP server unavailable | `503` | `mcp_server_unavailable` |
| MCP server timeout | `504` | `mcp_timeout` |
| MCP tool not found | `404` | `mcp_tool_not_found` |
| MCP tool call failed | `502` | `mcp_tool_call_failed` |
| Agent disabled | `503` | `agent_disabled` |
| Invalid request | `400` | `invalid_request` |
| Request validation failure | `422` | `request_validation_error` |
| Unknown route | `404` | `http_error` |
| Unexpected server error | `500` | `internal_error` |

All error responses share this envelope:

```json
{
  "error": {
    "code": "…",
    "message": "…",
    "details": {},
    "request_id": "…"
  }
}
```

API keys and bearer tokens are redacted from provider error messages before logging or returning them.

---

## Observability

Phase 6 adds optional Langfuse and OpenTelemetry instrumentation on top of the existing structured logs. The integration is centralized in `backend/app/observability/` and is disabled by default.

### Correlation

- Every request gets an `X-Request-ID` (caller-supplied or generated) and echoes it in the response.
- The request ID is propagated through a context variable into service logs and every child span as `request.id`.
- Access logs include the OpenTelemetry `trace_id`, so a log line can be joined to the full trace.
- The LLM result carries the same request ID for later evaluation records.
- Logs are one JSON object per line on stdout with timestamp, level, logger, message, request ID, and request metadata.

### Span tree

When enabled, the API request span is the parent of the service spans created during that request:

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

LLM spans record requested and actual model, provider, temperature, max tokens, token usage, provider-reported cost, finish reason, fallback state, latency, and status. Tool spans record server, tool, error status, and latency. Retrieval spans record filters, hit count, and latency. Cache spans record namespace, hit/miss reason, similarity, and latency.

### Metrics

OpenTelemetry metrics are created when `OBSERVABILITY_ENABLED=true` and an OTLP endpoint is configured:

| Metric | Type | Purpose |
|---|---|---|
| `agentops.llm.calls` | counter | Calls by role, model, provider, status, fallback state. |
| `agentops.llm.tokens` | counter | Total tokens. |
| `agentops.llm.cost` | counter | Provider-reported cost credits. |
| `agentops.llm.latency_ms` | histogram | LLM latency. |
| `agentops.tool.calls` | counter | MCP tool calls and error state. |
| `agentops.tool.latency_ms` | histogram | MCP tool latency. |
| `agentops.retrieval.calls` | counter | RAG retrieval calls. |
| `agentops.retrieval.hits` | histogram | Chunks returned per retrieval. |
| `agentops.retrieval.latency_ms` | histogram | Retrieval latency. |
| `agentops.cache.lookups` | counter | Cache lookups by hit/reason. |
| `agentops.cache.hits` | counter | Cache hits. |
| `agentops.cache.latency_ms` | histogram | Cache lookup latency. |

### Langfuse and OTLP

- Langfuse uses the official SDK and the same `TracerProvider` as the OTel spans, so a trace appears as one tree in both backends.
- Langfuse observations use the semantic types `generation`, `tool`, `retriever`, `chain`, and `agent`.
- The optional OTLP/HTTP exporter is attached to the same provider. Metrics use a periodic reader.
- Initialization and shutdown are best effort. Bad credentials, an unreachable collector, or a missing exporter package degrade to logging-only behavior instead of failing startup.
- Prompts, completions, document text, fetched page text, tool arguments, headers, and keys are **not** captured by default. `OBSERVABILITY_CAPTURE_CONTENT=true` is the explicit opt-in.

`GET /api/v1/info` reports `observability` configuration (`enabled`, `langfuse_enabled`, `opentelemetry_enabled`, `service_name`, `sample_ratio`, `capture_content`, and `exporters`) and sets `features.langfuse` / `features.opentelemetry` from the active service state. Keys are never returned.

---

## Project layout

```text
agentops-ai/
├── backend/
│   └── app/
│       ├── api/
│       │   ├── deps.py
│       │   ├── errors.py
│       │   └── routes/
│       │       ├── agent.py
│       │       ├── chat.py
│       │       ├── health.py
│       │       ├── info.py
│       │       ├── knowledge.py
│       │       ├── mcp.py
│       │       └── rag.py
│       ├── agent/
│       │   ├── service.py
│       │   └── types.py
│       ├── cache/
│       │   ├── redis_store.py
│       │   ├── service.py
│       │   └── types.py
│       ├── core/
│       │   ├── config.py
│       │   ├── context.py
│       │   ├── errors.py
│       │   ├── logging.py
│       │   └── request_context.py
│       ├── llm/
│       │   ├── catalog.py
│       │   ├── errors.py
│       │   ├── registry.py
│       │   ├── service.py
│       │   └── types.py
│       ├── mcp/
│       │   ├── client.py
│       │   ├── servers/
│       │   │   ├── knowledge_server.py
│       │   │   └── research_server.py
│       │   └── types.py
│       ├── observability/
│       │   ├── __init__.py
│       │   └── service.py
│       ├── rag/
│       │   ├── chunking.py
│       │   ├── embeddings.py
│       │   ├── loaders.py
│       │   ├── prompts.py
│       │   ├── service.py
│       │   ├── store.py
│       │   └── types.py
│       ├── schemas/
│       │   ├── __init__.py
│       │   └── mappers.py
│       └── main.py
├── tests/
│   ├── integration/
│   │   ├── test_agent_api.py
│   │   ├── test_api.py
│   │   ├── test_cache_api.py
│   │   ├── test_chroma_store.py
│   │   ├── test_knowledge_api.py
│   │   ├── test_mcp_api.py
│   │   ├── test_mcp_service.py
│   │   ├── test_rag_cache.py
│   │   └── test_rag_service.py
│   ├── unit/
│   │   ├── test_agent_service.py
│   │   ├── test_cache_redis_store.py
│   │   ├── test_catalog.py
│   │   ├── test_chunking.py
│   │   ├── test_config.py
│   │   ├── test_errors.py
│   │   ├── test_loaders.py
│   │   ├── test_mcp_knowledge.py
│   │   ├── test_mcp_research.py
│   │   ├── test_observability.py
│   │   ├── test_prompts.py
│   │   ├── test_registry.py
│   │   ├── test_semantic_cache.py
│   │   └── test_service.py
│   ├── live/
│   │   ├── test_embeddings_live.py
│   │   ├── test_openrouter_live.py
│   │   └── test_redis_cache_live.py
│   ├── fakes.py
│   └── conftest.py
├── docs/
│   ├── architecture.md
│   ├── phase-1.md
│   ├── phase-2.md
│   ├── phase-3.md
│   ├── phase-4.md
│   ├── phase-5.md
│   └── phase-6.md
├── data/                       # local Chroma + embedding cache (gitignored)
├── .env.example
├── .gitattributes
├── .gitignore
├── pyproject.toml
└── README.md
```

---

## Tests

The default suite uses mocks and fake embeddings, and makes **no real API calls or model downloads**:

- Phase 1: settings parsing and secret handling, OpenRouter error classification and redaction, catalog parsing/caching/refresh, role and fallback resolution, usage/cost capture, streaming behavior, capability refusal, and API envelopes/request IDs.
- Phase 2: text normalization, chunk bounds/overlap/offsets, loader decoding and PDF handling, prompt budgeting and citation extraction, real Chroma persistence with fake embeddings, idempotent ingestion, source replacement, retrieval filters, grounded/no-evidence answers, document lifecycle, upload APIs, RAG-disabled behavior, and readiness.
- Phase 3: research URL validation and private-host blocking, HTML extraction and truncation, knowledge server API-error mapping, real stdio MCP discovery, tool caching/refresh, real tool invocation and error propagation, disabled/unknown-tool behavior, catalog-gated bindability, MCP API responses, and configuration validation.
- Phase 4: LangGraph tool-call/final-answer flow, MCP tool argument forwarding, tool-error observations, step-limit synthesis, direct-answer fallback when tools are absent or disabled, bindability refusal, agent-disabled behavior, agent API response shape, validation errors, and aggregated usage/trace metadata.
- Phase 5: cache policy (disabled, miss, hit, threshold, version/context/parameter matching, fail-open), Redis command construction and replies, RAG cache integration, history bypass, cache API, readiness, and cache metadata.
- Phase 6: disabled/no-op behavior, in-memory span and metric collection, content-capture privacy, LLM/agent/RAG/cache/MCP instrumentation, request-ID and trace-ID correlation, configuration validation, and `/api/v1/info` reporting.

### Live smoke tests

Real calls are opt-in because completions are billable and the first embedding run downloads a model:

```powershell
# Real FastEmbed model download + normalized vectors (no OpenRouter key needed)
$env:RUN_LIVE_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest -m live tests/live/test_embeddings_live.py

# Real OpenRouter completion (billable, requires credentials)
$env:RUN_LIVE_TESTS = "1"
$env:OPENROUTER_API_KEY = "your-key"
$env:OPENROUTER_MODEL = "<provider>/<model>"
.\.venv\Scripts\python.exe -m pytest -m live tests/live/test_openrouter_live.py
```

In this environment, the public model catalog was verified live, and the real FastEmbed + Chroma ingestion/search/citation pipeline was smoke-tested end-to-end. No real OpenRouter completion was run because no `OPENROUTER_API_KEY` / `OPENROUTER_MODEL` was present.

---

## Compatibility and dependency notes

- **Python 3.12 is enforced** (`requires-python = ">=3.12,<3.13"`). The machine's default `python` is 3.13.7, so use `py -3.12` or `.venv\Scripts\python.exe`.
- Installed core versions during Phase 1/2 verification:
  - `langchain-openrouter 0.3.0`
  - `langchain-core 1.8.5`
  - `openrouter 1.3.235`
  - `fastapi 0.165.0`
  - `starlette 1.10.0`
  - `pydantic 2.14.4`
  - `httpx 0.29.0`
  - `chromadb 1.5.9`
  - `fastembed 0.9.1`
  - `pypdf 7.2.0`
  - `numpy 2.5.5`
  - `mcp 2.3.0`
  - `langgraph 1.2.25`
  - `redis 6.4.0`
  - `langfuse 5.3.0`
  - `opentelemetry-api 1.45.3`
  - `opentelemetry-sdk 1.45.3`
  - `opentelemetry-exporter-otlp-proto-http 1.45.3`
- `langchain-openrouter` is classified as **Beta** upstream. It is pinned exactly to `0.3.0` so future releases do not change behavior silently.
- `langchain-openrouter 0.3.0` requires `langchain-core >= 1.8.3` and `openrouter >= 0.9.2`. `langgraph 1.2.25` was verified against the installed `langchain-core 1.8.5`; Ragas must still be checked against this LangChain 1.x line before Phase 7.
- OpenRouter's current Chat Completions API returns usage and cost automatically. The deprecated `usage`/`stream_options` request parameters are intentionally not sent.
- The catalog's `pricing.overrides` field is a list, not a string map; the parser treats pricing as opaque because it is not used.
- Windows does not support `uvloop`; standard asyncio/uvicorn is used.
- ChromaDB runs embedded (`PersistentClient`) with telemetry disabled and does not download an embedding model. FastEmbed provides local ONNX vectors, so no PyTorch or embeddings API key is required.
- FastEmbed and Chroma were verified on this Windows host with the real `BAAI/bge-small-en-v1.5` model (384 dimensions) and a persistent collection.
- `mcp 2.3.0` is pinned exactly. The bundled servers use `MCPServer` from `mcp.server.mcpserver`; the client launches them over stdio with `sys.executable`.
- MCP discovery and calls start fresh subprocesses. Expect a few seconds of latency per operation on Windows; discovery results are cached but call results are not.
- The semantic cache requires **Redis Stack** (`redis/redis-stack-server`), not a plain Redis image, because it uses RediSearch vector search.
- Langfuse 5.3.0 and the OpenTelemetry SDK are installed. OpenTelemetry is pinned below 1.46 because the installed FastAPI version expects the older `opentelemetry._logs.get_logger` signature.
- Ragas and Streamlit are deliberately **not installed yet** to avoid premature dependency conflicts. They will be added phase by phase with compatibility checks.

---

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Foundation, OpenRouter gateway, model registry, API, tests | **Implemented** |
| 2 | Document ingestion, chunking, ChromaDB RAG, citations | **Implemented** |
| 3 | Knowledge and Research MCP servers, real MCP client | **Implemented** |
| 4 | LangGraph stateful agent with MCP tool orchestration | **Implemented** |
| 5 | Redis semantic cache with TTL, versioning, analytics | **Implemented** |
| 6 | Langfuse + OpenTelemetry traces, metrics, request correlation | **Implemented** |
| 7 | Ragas + custom evaluations, datasets, regressions | Planned |
| 8 | Streamlit multipage dashboard | Planned |
| 9 | PostgreSQL/Alembic, Docker Compose, integration tests | Planned |

See `docs/architecture.md` for the target system architecture, `docs/phase-1.md` for Phase 1 decisions, `docs/phase-2.md` for the RAG implementation, `docs/phase-3.md` for the MCP client and tool-server details, `docs/phase-4.md` for the LangGraph agent, `docs/phase-5.md` for the Redis semantic cache, and `docs/phase-6.md` for observability.
