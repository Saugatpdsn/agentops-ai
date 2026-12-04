# Phase 5 — Redis semantic cache

Phase 5 adds an embedding-similarity cache for grounded RAG answers, backed by **Redis Stack** (RediSearch vector search). A repeated or near-identical question can reuse a recent answer without another model call, while document, prompt, model, or parameter changes automatically make old entries unreachable.

The cache is deliberately fail-open. Redis is an optimization, not a dependency: if Redis is down, RAG answers continue uncached and the API keeps working.

---

## What was implemented

### Cache key

A cache hit requires all of the following to match:

| Component | Source |
|---|---|
| Question embedding | FastEmbed, the same provider used by RAG retrieval |
| Namespace | `rag` for grounded answers |
| Answer model | `OPENROUTER_ANSWER_MODEL` (or the primary model) |
| Prompt version | Derived from the grounded prompt text, or `SEMANTIC_CACHE_PROMPT_VERSION` |
| Retrieved-context hash | Ordered chunk IDs and content hashes actually placed in the prompt |
| Generation-parameter hash | Temperature and max tokens |

The vector search uses cosine similarity with a configurable threshold (default `0.95`). The scalar filters are applied first, so a near-identical question cannot return an answer generated from different evidence, a different model, or different settings.

### Lifecycle

```text
RAGService.answer()
  ├─ retrieve top-k chunks
  ├─ no hits?                     deterministic answer, no cache interaction
  ├─ history present?             bypass cache, conversational answer
  ├─ lookup(namespace, question)
  │    ├─ embed question          vector reused if the lookup misses
  │    ├─ FT.SEARCH KNN 1        threshold + version filters
  │    ├─ hit                     return cached answer, no LLM call
  │    └─ Redis error             fail open, continue uncached
  ├─ call the answer model
  ├─ build citations
  └─ store(answer payload, vector, TTL)   best effort
```

A cache hit returns `llm = null` and includes `cache.hit = true`, the similarity, and the entry age. Misses report why they missed: `miss`, `below_threshold`, `bypassed_history`, `disabled`, `invalid_payload`, or `unavailable`.

### Redis layout

One Redis hash per answer:

| Field | Type | Purpose |
|---|---|---|
| `namespace` | TAG | Cache partition (`rag`). |
| `model` | TAG | Answer model used for generation. |
| `prompt_version` | TAG | Prompt compatibility. |
| `context_hash` | TAG | Retrieved evidence identity. |
| `params_hash` | TAG | Temperature/max-token identity. |
| `answer` | TEXT | Plain answer text for inspection. |
| `payload` | TEXT | JSON answer, citations, and model metadata. |
| `created_at` | NUMERIC | Entry timestamp. |
| `hit_count` | NUMERIC | Per-entry reuse count. |
| `last_hit_at` | NUMERIC | Last reuse timestamp. |
| `embedding` | VECTOR | FLOAT32, cosine, dimension from FastEmbed. |

Aggregate counters live in a separate stats hash: `hits`, `misses`, `stores`, `errors`. Entry keys and the stats hash share `SEMANTIC_CACHE_KEY_PREFIX`.

The RediSearch index is created lazily on first use and is scoped to the entry prefix. Creating it only when needed means the API starts and serves uncached traffic even if Redis is unavailable.

### TTL and invalidation

- Every entry gets `SEMANTIC_CACHE_TTL_SECONDS` (default 24 hours).
- A hit refreshes the TTL without resetting the creation timestamp, so age reporting stays honest.
- Changing the prompt text changes the derived prompt version, making old entries unreachable without a manual flush.
- Changing documents changes the retrieved-context hash, which has the same effect.
- `POST /api/v1/cache/clear` deletes entries and resets counters.

### Fail-open behavior

| Failure | Behavior |
|---|---|
| Redis unreachable at lookup | `cache.reason = "unavailable"`; answer is generated normally. |
| Redis unreachable at store | Logged and counted; the answer is still returned. |
| Redis unreachable at stats | `/cache/stats` reports `available = false`. |
| Redis unreachable at clear | `503 cache_unavailable`. |
| Cache disabled | `503 cache_disabled` for clear; stats report `enabled = false`. |

Errors are counted through a best-effort `record_error` call that is itself guarded, so a failing Redis cannot raise out of the cache layer.

### API surface

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/cache/stats` | Configuration, availability, counters, entry count, hit rate. |
| `POST` | `/api/v1/cache/clear` | Delete entries and reset counters. |

`/api/v1/info` now reports cache configuration under `cache`, and `features.semantic_cache` reflects `SEMANTIC_CACHE_ENABLED`. `GET /health/ready` includes a `semantic_cache` check only when the cache is enabled.

RAG responses gain an optional `cache` object:

```json
{
  "answer": "Refunds are available within 30 days [1].",
  "cache": {
    "hit": true,
    "reason": "hit",
    "similarity": 1.0,
    "age_seconds": 12.4
  }
}
```

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `SEMANTIC_CACHE_ENABLED` | `false` | Enable cache lookup and storage. |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis Stack connection URL (`redis://` or `rediss://`). |
| `SEMANTIC_CACHE_INDEX` | `agentops_semantic_cache` | RediSearch index name. |
| `SEMANTIC_CACHE_KEY_PREFIX` | `agentops:cache` | Entry and stats key prefix. |
| `SEMANTIC_CACHE_TTL_SECONDS` | `86400` | Entry TTL (60–2,592,000). |
| `SEMANTIC_CACHE_SIMILARITY_THRESHOLD` | `0.95` | Minimum cosine similarity for a hit. |
| `SEMANTIC_CACHE_TIMEOUT_SECONDS` | `1.5` | Redis connect/command timeout. |
| `SEMANTIC_CACHE_PROMPT_VERSION` | derived | Optional override; empty derives from the prompt text. |

The default is disabled so the offline test suite and a fresh checkout do not require Redis. `redis>=5,<7` was added to `pyproject.toml`; the installed version is `redis 6.4.0`.

Redis Stack is required. Plain Redis lacks the RediSearch vector commands (`FT.CREATE`, `FT.SEARCH`).

---

## Verification

Default suite:

```text
205 passed, 3 skipped
All checks passed!
```

The three skips are opt-in live tests: real OpenRouter completion, real embedding download, and the Redis Stack cache round trip.

Phase 5 adds 28 tests covering:

- cache policy: disabled behavior, miss, hit, threshold rejection, version/context/parameter mismatches, fail-open, stats, clear, derived prompt version;
- Redis command construction: TAG escaping, FLOAT32 encoding, KNN query filters, `FT.SEARCH` reply parsing;
- RAG integration: identical-answer reuse, parameter-sensitive keys, history bypass, disabled cache, no-evidence bypass;
- API integration: stats, clear, disabled errors, `/api/v1/info` fields, readiness, and cache metadata on `/api/v1/rag/query`.

### Real Redis Stack verification

Docker Desktop was started on this host and a temporary container was run:

```powershell
docker run -d --name agentops-redis-test -p 6390:6379 redis/redis-stack-server:latest
$env:RUN_LIVE_TESTS = "1"
$env:REDIS_URL = "redis://localhost:6390/0"
.\.venv\Scripts\python.exe -m pytest tests/live/test_redis_cache_live.py -q
```

Result:

```text
1 passed
```

The live test exercised a real `FT.CREATE`, `HSET`, `FT.SEARCH` KNN lookup, hit counter update, stats read, and clear.

### Real end-to-end smoke test

A temporary script combined real FastEmbed, real ChromaDB, real Redis Stack, and a fake model (so no billable call). Two identical queries were issued after one ingest:

```text
ingested: True chunks: 1
first: miss llm_calls: 1 citations: 1
second: hit llm_calls: 1 similarity: 1.0 llm_none: True citations: 1
answer_equal: True
stats: hits 1 misses 1 stores 1 entries 1 hit_rate 0.5
```

This verifies:

- real FastEmbed query embedding into the cache;
- real RediSearch KNN lookup with version filters;
- a second request served without a model call;
- citation payload round-trip;
- analytics counters and entry count;
- cleanup of the temporary index and keys.

The temporary container was removed and Docker Desktop was stopped afterward.

### Commands

```powershell
# Full offline suite
.\.venv\Scripts\python.exe -m pytest

# Phase 5 tests only
.\.venv\Scripts\python.exe -m pytest `
  tests/unit/test_semantic_cache.py `
  tests/unit/test_cache_redis_store.py `
  tests/integration/test_rag_cache.py `
  tests/integration/test_cache_api.py -v

# Lint
.\.venv\Scripts\python.exe -m ruff check backend tests
```

Run Redis Stack and enable the cache:

```powershell
docker run -d --name agentops-redis -p 6379:6379 redis/redis-stack-server:latest
$env:SEMANTIC_CACHE_ENABLED = "true"
```

Then query the same RAG question twice:

```powershell
$body = @{ question = "What is the refund window?" } | ConvertTo-Json
Invoke-RestMethod -Method Post `
  -Uri http://localhost:8000/api/v1/rag/query `
  -ContentType "application/json" `
  -Body $body
```

---

## Known limitations

- The cache requires Redis Stack. Plain Redis is rejected at runtime by the missing RediSearch commands.
- Similarity is embedding-based. A threshold of `0.95` is conservative, but very short or ambiguous questions may still collide. Tune the threshold against Phase 7 evaluations.
- Conversation turns bypass the cache entirely. Multi-turn answers are context-dependent and are not currently cached per conversation.
- The context hash covers chunks placed in the prompt, not the full corpus. Ingesting unrelated documents does not invalidate entries, which is intentional.
- Cache state is per Redis index and prefix. Multiple API instances can share one index; there is no cross-instance invalidation beyond TTL and version keys.
- Analytics are process-independent counters in Redis. They reset on `POST /api/v1/cache/clear`.
- The question is embedded twice: once for Chroma retrieval and once for the cache lookup. Both are local CPU operations, but a future optimization could reuse the retrieval vector.
- Changing the embedding model changes vector dimensions. Use a new `SEMANTIC_CACHE_INDEX` or drop the old index; mismatched dimensions fail open rather than corrupting results.
- Langfuse tracing, OpenTelemetry metrics, Ragas evaluations, and the Streamlit dashboard remain later phases.
