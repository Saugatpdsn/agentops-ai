# Phase 9 - Deployment, persistence, and hardening

Phase 9 turns the local application into a deployable stack while keeping the
local single-process mode working without Docker or a database.

## Docker Compose stack

```powershell
Copy-Item .env.example .env
# Edit .env: OPENROUTER_API_KEY, OPENROUTER_MODEL, POSTGRES_PASSWORD, API_KEY
docker compose up --build
```

Services:

| Service | Image / build | Port | Persistence |
|---|---|---|---|
| `api` | Root `Dockerfile` | 8000 | `agentops_data` volume (`data/`) |
| `streamlit` | `frontend/Dockerfile` | 8501 | None |
| `postgres` | `postgres:16-alpine` | internal | `postgres_data` |
| `redis` | `redis/redis-stack-server` | internal | `redis_data` |
| `chroma` | `chromadb/chroma` | internal | `chroma_data` |

Startup order is enforced with health checks: Postgres, Redis, and Chroma must
be healthy before the API starts. The API runs `alembic upgrade head` before
uvicorn when `DATABASE_URL` is set. The dashboard waits for the API health
check.

## Persistence

- `DATABASE_URL` unset: evaluation history is in memory; datasets remain JSON.
- `DATABASE_URL=sqlite+aiosqlite:///./data/agentops.db`: no external database.
- `DATABASE_URL=postgresql+asyncpg://...`: durable evaluation runs and cases.

Run migrations manually when needed:

```powershell
.\.venv\Scripts\python.exe -m alembic -c backend/alembic.ini upgrade head
```

Tables:

- `evaluation_runs` - one row per run, indexed by dataset/model/request/time.
- `evaluation_cases` - one row per case with a cascading foreign key.

## Security

- `API_KEY` enables `X-API-Key` (configurable) authentication. When unset the
  API is open for local development. `ENVIRONMENT=production` refuses to start
  without `API_KEY` and with `DEBUG=true`.
- Health, readiness, docs, and OpenAPI stay public so container and browser
  checks work.
- Secrets are held as `SecretStr`; `/api/v1/info` never serializes them.
- Uploads validate extension, size, archive structure, and DOCX XML.
- The research MCP server blocks private hosts by default (SSRF guard).
- Semantic-cache namespaces are scoped by `X-Tenant-ID` when
  `SEMANTIC_CACHE_TENANT_ISOLATION=true` (default).
- CORS origins come from `CORS_ORIGINS`; credentials are disabled for `*`.
- Unexpected errors return a safe envelope and never leak stack traces.

## Reliability

- OpenRouter calls have explicit timeouts; retryable failures may use the
  configured fallback and record the reason.
- Redis cache operations are fail-open; outages degrade to uncached answers.
- MCP calls have connect/tool timeouts and return structured errors.
- API rate limiting is opt-in with a fixed-window limiter.
- Request IDs and trace IDs correlate logs, traces, and stored runs.
- Locally buffered traces and runtime metrics work without Langfuse/OTLP.
- Graceful shutdown closes Redis, the RAG store, LLM clients, the database
  engine, and observability providers.
- Evaluation judge/Ragas failures fall back to deterministic metrics.

## Readiness

`GET /health/ready` reports OpenRouter configuration, the agent model, and the
knowledge base, semantic cache, and database when enabled. Any failed check
returns HTTP 503.

## Langfuse and OTLP

Both integrations are optional. With credentials/collector configured:

```dotenv
OBSERVABILITY_ENABLED=true
LANGFUSE_ENABLED=true
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://cloud.langfuse.com
OTEL_EXPORTER_OTLP_ENDPOINT=
```

Observability is fail-open: exporter initialization or network failures never
break user requests. The local trace buffer backs the dashboard even when no
external backend exists.
