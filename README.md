# AgentOps AI

AgentOps AI is an AI engineering portfolio project that will combine **MCP tool use, LLM observability, evaluations, RAG, and semantic caching** into one integrated knowledge assistant.

This repository currently contains **Phase 1: the project foundation and the centralized OpenRouter LLM gateway**. Later phases add RAG, MCP servers, LangGraph orchestration, Redis semantic caching, Langfuse/OpenTelemetry, Ragas evaluations, the Streamlit dashboard, PostgreSQL, and Docker Compose.

> Phase 1 is real, runnable, and tested. It is not a full implementation of the final system yet. The roadmap and current limitations are listed below.

---

## Phase 1 status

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
- 67 automated tests passing; 1 credential-gated live test skipped by default.
- Live smoke check against the real public OpenRouter model catalog passed.
- README, architecture notes, and `.env.example`.

Not implemented yet (later phases): RAG/ChromaDB, MCP servers and client, LangGraph agent, Redis semantic cache, Langfuse, OpenTelemetry, Ragas evaluations, Streamlit dashboard, PostgreSQL/Alembic, Docker Compose.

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

### 5. Run tests and lint

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check backend tests
```

Expected: **67 passed, 1 skipped** (the live test is skipped without credentials).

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

Later-phase variables (`DATABASE_URL`, `REDIS_URL`, embedding settings, Langfuse keys) are present in `.env.example` with comments and are not consumed by Phase 1.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness with version and request ID. |
| `GET` | `/health/ready` | Checks API key and primary model are configured. Returns `503` when not ready. |
| `GET` | `/api/v1/info` | Sanitized runtime configuration and honest feature flags. |
| `GET` | `/api/v1/models` | Configured roles, catalog metadata, and verified capabilities. `?refresh=true` bypasses the catalog cache. |
| `POST` | `/api/v1/chat` | Non-streaming chat through OpenRouter. |
| `POST` | `/api/v1/chat/stream` | SSE stream of `token`, `done`, and `error` events. |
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

## Observability in Phase 1

Phase 1 establishes the correlation foundation:

- Every request gets an `X-Request-ID` (caller-supplied or generated).
- The request ID is propagated through a context variable into service logs.
- Logs are one JSON object per line on stdout with timestamp, level, logger, message, request ID, and request metadata.
- Tokens, cost, latency, model, fallback state, and errors are logged per LLM call.
- Prompts, completions, headers, and keys are **not** logged.

Langfuse and OpenTelemetry spans are Phase 6. The current `GET /api/v1/info` feature flags explicitly report them as disabled.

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
│       │       ├── chat.py
│       │       ├── health.py
│       │       └── info.py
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
│       ├── schemas/
│       │   ├── __init__.py
│       │   └── mappers.py
│       └── main.py
├── tests/
│   ├── integration/test_api.py
│   ├── unit/
│   │   ├── test_catalog.py
│   │   ├── test_config.py
│   │   ├── test_errors.py
│   │   ├── test_registry.py
│   │   └── test_service.py
│   ├── live/test_openrouter_live.py
│   ├── fakes.py
│   └── conftest.py
├── docs/
│   ├── architecture.md
│   └── phase-1.md
├── .env.example
├── .gitattributes
├── .gitignore
├── pyproject.toml
└── README.md
```

---

## Tests

The default suite uses mocks and makes **no real API calls**:

- Settings parsing and secret handling.
- OpenRouter error classification and redaction.
- Catalog parsing, caching, refresh, stale-cache fallback, and unknown models.
- Role resolution and fallback chains.
- Non-streaming usage/cost/model/latency capture.
- Fallback on rate limits; no fallback on auth errors.
- Streaming tokens, usage, pre-first-token fallback, and no post-token model switching.
- Capability refusal for tools/structured output.
- API health, readiness, info, models, chat, SSE, validation, rate-limit envelopes, request IDs, and 404 handling.

### Live smoke test

A real call is opt-in because it is billable:

```powershell
$env:RUN_LIVE_TESTS = "1"
$env:OPENROUTER_API_KEY = "your-key"
$env:OPENROUTER_MODEL = "<provider>/<model>"
.\.venv\Scripts\python.exe -m pytest -m live
```

In this environment, the public **model catalog** was verified live, but no real completion was run because no OpenRouter API key was present. The live completion test is therefore implemented but not executed here.

---

## Compatibility and dependency notes

- **Python 3.12 is enforced** (`requires-python = ">=3.12,<3.13"`). The machine's default `python` is 3.13.7, so use `py -3.12` or `.venv\Scripts\python.exe`.
- Installed core versions during Phase 1 verification:
  - `langchain-openrouter 0.3.0`
  - `langchain-core 1.8.5`
  - `openrouter 1.3.235`
  - `fastapi 0.165.0`
  - `starlette 1.10.0`
  - `pydantic 2.14.4`
  - `httpx 0.29.0`
- `langchain-openrouter` is classified as **Beta** upstream. It is pinned exactly to `0.3.0` so future releases do not change behavior silently.
- `langchain-openrouter 0.3.0` requires `langchain-core >= 1.8.3` and `openrouter >= 0.9.2`. Future LangGraph/Ragas integrations must be checked against this LangChain 1.x line before Phases 4 and 7.
- OpenRouter's current Chat Completions API returns usage and cost automatically. The deprecated `usage`/`stream_options` request parameters are intentionally not sent.
- The catalog's `pricing.overrides` field is a list, not a string map; the parser treats pricing as opaque because it is not used in Phase 1.
- Windows does not support `uvloop`; standard asyncio/uvicorn is used. Later phases with Sentence Transformers/PyTorch and ChromaDB should be validated on this Windows host or run in Linux containers.
- Later Redis vector search requires **Redis Stack** (`redis/redis-stack-server`), not a plain Redis image.
- Langfuse v3, OpenTelemetry, Ragas, ChromaDB, and Sentence Transformers are deliberately **not installed yet** to avoid premature dependency conflicts. They will be added phase by phase with compatibility checks.

---

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Foundation, OpenRouter gateway, model registry, API, tests | **Implemented** |
| 2 | Document ingestion, chunking, ChromaDB RAG, citations | Planned |
| 3 | Knowledge and Research MCP servers, real MCP client | Planned |
| 4 | LangGraph stateful agent with MCP tool orchestration | Planned |
| 5 | Redis semantic cache with TTL, versioning, analytics | Planned |
| 6 | Langfuse + OpenTelemetry traces and spans | Planned |
| 7 | Ragas + custom evaluations, datasets, regressions | Planned |
| 8 | Streamlit multipage dashboard | Planned |
| 9 | PostgreSQL/Alembic, Docker Compose, integration tests | Planned |

See `docs/architecture.md` for the target system architecture and `docs/phase-1.md` for Phase 1 decisions and verification details.
