# Phase 1 — Foundation and OpenRouter Gateway

Phase 1 delivers the runnable base of AgentOps AI: configuration, the centralized OpenRouter LLM gateway, model capability validation, HTTP endpoints, streaming, logging, tests, and documentation. It intentionally does not include RAG, MCP, LangGraph, caching, observability backends, evaluations, the dashboard, or Docker.

This document records what was built, the decisions behind it, how it was verified, and what remains unverified.

---

## 1. Scope delivered

| Area | Delivered |
|---|---|
| Project | Python 3.12 package, editable install, pytest, ruff, `.gitignore`, `.gitattributes` |
| Configuration | Environment/`.env` settings, `SecretStr` key, role-based models, validation |
| LLM gateway | `ChatOpenRouter` calls, streaming, fallback, structured output, tool binding |
| Model catalog | Public OpenRouter catalog, TTL cache, stale fallback, capability mapping |
| API | Health, readiness, info, model metadata, chat, SSE streaming |
| Errors | Classified provider errors, sanitized messages, consistent envelope, `Retry-After` |
| Observability | Request IDs, JSON logs, per-call usage/cost/latency/fallback fields |
| Verification | 67 passing tests, 1 skipped live test, live public-catalog smoke check |
| Documentation | README, architecture, this phase report, `.env.example` |

Out of scope and not represented as working: RAG, ChromaDB, MCP, LangGraph, Redis, Langfuse, OpenTelemetry, Ragas, Streamlit, PostgreSQL, Docker Compose.

---

## 2. Files

```text
backend/app/
├── __init__.py
├── main.py                     app factory, lifespan, middleware, routers
├── api/
│   ├── __init__.py
│   ├── deps.py                 state-backed FastAPI dependencies
│   ├── errors.py               exception handlers and error envelope
│   └── routes/
│       ├── __init__.py
│       ├── chat.py             JSON chat + SSE streaming
│       ├── health.py           liveness + readiness
│       └── info.py             runtime info + model catalog
├── core/
│   ├── __init__.py
│   ├── config.py               Settings, role resolution, secret handling
│   ├── context.py              request ID context variable
│   ├── errors.py               AppError hierarchy + sanitization
│   ├── logging.py              JSON formatter and logger configuration
│   └── request_context.py      raw ASGI request ID + access log middleware
├── llm/
│   ├── __init__.py
│   ├── catalog.py              OpenRouter catalog client + cache + capabilities
│   ├── errors.py               provider error classification + fallback rules
│   ├── registry.py             model roles, chains, descriptions
│   ├── service.py              central LLM gateway
│   └── types.py                domain dataclasses and enums
└── schemas/
    ├── __init__.py             Pydantic API models
    └── mappers.py              domain → API conversions

tests/
├── conftest.py                 settings isolation
├── fakes.py                    fake models, chunks, catalog, service, registry
├── unit/
│   ├── test_catalog.py
│   ├── test_config.py
│   ├── test_errors.py
│   ├── test_registry.py
│   └── test_service.py
├── integration/test_api.py
└── live/test_openrouter_live.py

docs/
├── architecture.md
└── phase-1.md

pyproject.toml
README.md
.env.example
.gitignore
.gitattributes
```

---

## 3. Key decisions

### Python 3.12

`requires-python = ">=3.12,<3.13"`. The host's default `python` is 3.13.7, so all commands use `py -3.12` or `.venv\Scripts\python.exe`. This avoids validating against an interpreter the project does not target.

### OpenRouter as the only gateway

`langchain-openrouter==0.3.0` is pinned exactly. No direct OpenAI/Gemini SDK is used. The package is Beta upstream, so the exact pin and the service abstraction limit blast radius.

### No default model

`OPENROUTER_MODEL` has no fallback value in code. A missing key or model produces `openrouter_not_configured` before any provider call. The model catalog is public and does not require a key, so model validation still works without credentials.

### Role models

`agent`, `answer`, and `evaluation` roles share the primary model unless overridden. This supports later separation of reasoning, answer generation, and LLM evaluation without code changes.

### Verified capabilities

The catalog's `supported_parameters` drives capability checks:

- `tools` → tool calling
- `structured_outputs` → structured output
- `response_format` → JSON mode

`None` means unverified and is refused by gated methods. When catalog validation is disabled, chat still works but tools/structured output are refused. This matches OpenRouter's heterogeneous model support.

### Explicit fallback

Fallback applies only to retryable errors: 429, 402, model unavailable, timeout, 5xx. Auth errors and invalid requests do not fall back. Each result records `requested_model`, actual `model`, `fallback_used`, and `fallback_reason`.

Streaming fallback is allowed only before the first token. After that, switching would corrupt output, so an `error` event ends the stream.

### Usage and cost

OpenRouter returns usage and cost automatically; deprecated request parameters are not sent. The service records tokens, cached tokens, `cost_credits`, and `cost_source`. No USD conversion is fabricated. If cost is absent, it is `null` with `cost_source="unavailable"`.

### Logging and privacy

Logs are JSON lines with request IDs. Prompts, completions, headers, and API keys are not logged. Bearer tokens and keys are redacted from provider error messages. `GET /api/v1/info` reports configuration without serializing the key.

### Raw ASGI middleware

Request-ID and access logging use raw ASGI rather than a response-buffering middleware, so SSE tokens are delivered incrementally.

---

## 4. API summary

| Method | Path | Behavior |
|---|---|---|
| `GET` | `/health` | 200 liveness with version, environment, request ID |
| `GET` | `/health/ready` | 200 only when key and primary model are configured; otherwise 503 |
| `GET` | `/api/v1/info` | Sanitized config and feature flags (later phases `false`) |
| `GET` | `/api/v1/models` | Roles, catalog status, capabilities; `?refresh=true` bypasses cache |
| `POST` | `/api/v1/chat` | Answer, metadata, usage |
| `POST` | `/api/v1/chat/stream` | SSE `token`, `done`, `error` events |
| `GET` | `/docs` | Swagger UI |

Error codes: `openrouter_not_configured`, `openrouter_authentication_failed`, `openrouter_insufficient_credits`, `openrouter_rate_limited`, `openrouter_model_unavailable`, `openrouter_timeout`, `openrouter_upstream_error`, `model_capability_not_supported`, `request_validation_error`, `http_error`, `internal_error`.

---

## 5. Verification

Environment:

- Windows, PowerShell
- Python 3.12.4 in `.venv`
- Installed: `langchain-openrouter 0.3.0`, `langchain-core 1.8.5`, `openrouter 1.3.235`, `fastapi 0.165.0`, `starlette 1.10.0`, `pydantic 2.14.4`, `pydantic-settings 2.16.3`, `httpx 0.29.0`, `uvicorn 0.55.0`, `pytest 9.2.0`, `pytest-asyncio 1.5.0`, `respx 0.23.1`, `ruff 0.17.6`

Commands:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check backend tests
```

Result:

```text
67 passed, 1 skipped in 2.80s
All checks passed!
```

The skipped test is the credential-gated real completion test.

### What the tests cover

- Settings defaults, empty-value normalization, role overrides, secret serialization, CORS parsing, URL/prefix/log-level validation.
- Error status mapping, exception-chain inspection, `Retry-After`, token redaction.
- Catalog parsing, capability mapping, caching, forced refresh, unknown models, failure without cache, stale-cache fallback, `pricing.overrides` list shape.
- Role chains, fallback de-duplication, fallback disablement, missing model errors, unverified capability reporting.
- Usage/cost/model/latency capture; fallback on rate limit; no fallback on auth failure; missing key/model refusal; stream token ordering; pre-token fallback; no post-token switch; structured-output and tool-binding gates; request ID propagation.
- Health, readiness, info secrecy, model listing and refresh, chat success, validation errors, rate-limit envelope, unconfigured chat, SSE token/done/error events, history conversion, 404 envelope.

### Live public-catalog check

The real public catalog at `https://openrouter.ai/api/v1/models` was fetched without credentials. `openai/gpt-4o-mini` resolved successfully:

```text
found: True
name: OpenAI: GPT-4o-mini
context: 128000
tools: True structured: True json_mode: True
supported_parameters: 17
catalog_error: None
```

This check caught a real bug: `pricing.overrides` is a list, not a string map. The parser now treats pricing as opaque, and a regression test covers the list shape.

### Real completion status

A real OpenRouter completion was **not executed** because no `OPENROUTER_API_KEY` / `OPENROUTER_MODEL` was available in this environment. The live test is implemented and skipped by default. It becomes billable when enabled:

```powershell
$env:RUN_LIVE_TESTS = "1"
$env:OPENROUTER_API_KEY = "your-key"
$env:OPENROUTER_MODEL = "<provider>/<model>"
.\.venv\Scripts\python.exe -m pytest -m live
```

The `ChatOpenRouter` construction path was verified without network calls: it produces a `ChatOpenRouter` instance with the configured model, attribution URL/title, temperature, token limit, timeout, and retries. No claim is made that a real completion succeeded.

---

## 6. Remaining limitations

1. **No live completion was run.** Provider request/response behavior beyond the catalog is covered by fakes and the SDK contract, not by a billable call.
2. **No authentication.** Phase 1 is intended for local use. Do not expose it publicly without adding auth.
3. **No budget enforcement.** Usage is recorded; there is no hard spend cap or per-user quota.
4. **No distributed state.** The catalog cache is in-process. Multiple workers each fetch independently.
5. **No persisted traces.** Langfuse/OpenTelemetry are later phases; correlation is limited to request IDs and logs.
6. **No RAG or citations.** Answers are ungrounded in Phase 1.
7. **No agent tools.** Tool binding is implemented and capability-gated, but no tool loop or MCP client exists yet.
8. **Streaming cost timing.** Usage/cost arrive with the final chunk; very early client disconnects may end before a completion record is produced.
9. **Beta dependency.** `langchain-openrouter` is Beta. Exact pinning mitigates, but upgrades require re-verification.
10. **Windows-only verification.** No Linux container verification in Phase 1. Later phases with ChromaDB/PyTorch should be validated in Docker.
11. **Cost unit.** `cost_credits` is OpenRouter's credit unit, not a USD conversion.
12. **Catalog dependency.** Capability gating depends on the public catalog; with validation disabled, tools/structured output are unavailable by design.

---

## 7. Entry criteria for Phase 2

Before RAG work begins:

1. Provide `OPENROUTER_API_KEY` and `OPENROUTER_MODEL`, then run the live test once to confirm real completions and usage capture.
2. Confirm the chosen models' catalog capabilities via `GET /api/v1/models?refresh=true`.
3. Verify one real streaming call with `curl.exe` or the dashboard later.
4. Decide the embedding path (OpenRouter-hosted vs local) and pin it.
5. Validate ChromaDB and embedding dependencies on this Windows host or move to Linux containers.
6. Keep ingestion behind the existing service boundary; do not add direct provider clients.
