# Phase 2 — Local RAG with Citations

Phase 2 turns the Phase 1 gateway into a knowledge assistant: documents are ingested, chunked, embedded locally, persisted in ChromaDB, retrieved semantically, and used to produce grounded answers with citations.

This document records what was built, the decisions behind it, how it was verified, and what remains unverified.

---

## 1. Scope delivered

| Area | Delivered |
|---|---|
| Ingestion | Raw text/Markdown JSON ingestion and `.txt`/`.md`/`.pdf` multipart upload |
| Loaders | UTF-8/UTF-8 BOM/Windows-1252 decoding, PDF text extraction, size/type/empty checks |
| Chunking | Normalization, content hashing, sentence/paragraph-aware character windows, word-boundary overlap |
| Embeddings | Local FastEmbed ONNX provider (`BAAI/bge-small-en-v1.5`, 384 dimensions), lazy load, cache dir, batching |
| Storage | ChromaDB `PersistentClient`, cosine HNSW collection, supplied embeddings, JSON metadata |
| Retrieval | Top-k semantic search, cosine similarity, source and document filters, similarity threshold |
| Answering | Grounded prompt, existing `answer` role, citation parsing, excerpt/offset mapping, no-evidence path |
| Documents | List, detail with chunks, delete, stats |
| API | Knowledge and RAG routers, request/response schemas, mappers |
| Operations | RAG readiness check, feature flags, structured logs |
| Verification | 116 passing tests, 2 skipped live tests, real FastEmbed + Chroma smoke test |

Out of scope and not represented as working: MCP, LangGraph, Redis cache, Langfuse, OpenTelemetry, Ragas, Streamlit, PostgreSQL, Docker Compose.

---

## 2. Files

```text
backend/app/
├── api/
│   ├── deps.py                     RAG service dependency
│   └── routes/
│       ├── knowledge.py            ingest, upload, list, detail, delete, search, stats
│       └── rag.py                  grounded query endpoint
├── core/
│   ├── config.py                   RAG/Chroma/embedding/chunking settings + validators
│   └── errors.py                   RAG, embedding, document, and parse errors
├── rag/
│   ├── __init__.py
│   ├── chunking.py                 normalization, hashing, chunking
│   ├── embeddings.py               embedding protocol + FastEmbed implementation
│   ├── loaders.py                  txt/md/pdf extraction and upload validation
│   ├── prompts.py                  grounded prompt, citation extraction, no-evidence text
│   ├── service.py                  orchestration: ingest, search, answer, document lifecycle
│   ├── store.py                    Chroma persistence, retrieval, deletion, stats
│   └── types.py                    domain dataclasses
├── schemas/
│   ├── __init__.py                 document, search, citation, RAG, stats models
│   └── mappers.py                  domain → API conversions
└── main.py                         service construction, state, lifespan, routers

tests/
├── unit/
│   ├── test_chunking.py
│   ├── test_loaders.py
│   └── test_prompts.py
├── integration/
│   ├── test_chroma_store.py
│   ├── test_knowledge_api.py
│   └── test_rag_service.py
├── live/test_embeddings_live.py
└── fakes.py                        deterministic hashing embeddings + LLM fake

docs/phase-2.md
```

---

## 3. Key decisions

### Local embeddings instead of an invented OpenRouter endpoint

OpenRouter is the single LLM gateway, but it does not expose a general embeddings endpoint in this project's contract. Phase 2 therefore uses **FastEmbed** with the ONNX `BAAI/bge-small-en-v1.5` model. This keeps embeddings local, free, deterministic across runs, and available without an API key. All answer generation still goes through `OpenRouterLLMService` using the `answer` role.

### Chroma stores vectors, not model downloads

The Chroma collection is created with `embedding_function=None`, and the application supplies vectors from FastEmbed. This avoids Chroma downloading its own model and keeps one embedding implementation as the source of truth. Telemetry is disabled to keep tests offline.

### Content-addressed document IDs

A document ID is derived from the source plus the normalized content hash. Identical re-ingestion returns `created=false` without writing again. If the same source has different content, the new chunks are written first and the previous document's chunks are deleted, so a source has one active document.

### Character-window chunking with safe boundaries

Chunks are bounded by `RAG_CHUNK_SIZE`, prefer paragraph/newline/sentence boundaries, and overlap on word boundaries. Offsets refer to the normalized text, and every chunk's text equals the normalized slice at its reported offsets. Overlap must be smaller than the chunk size.

### Citations reflect what the model used

Retrieved chunks are numbered `[1]…[n]` in the prompt. The answer is parsed for markers, invalid or duplicate markers are ignored, and only referenced chunks become citations. `grounded` is `true` only when at least one citation survives. A model answer with no citations is returned honestly with `grounded=false`.

### No-evidence answers skip the LLM

When retrieval returns nothing, the service returns a deterministic message and does not call OpenRouter. This avoids fabricated answers and unnecessary cost.

### Metadata stays flat and inspectable

User metadata is validated as flat strings, numbers, and booleans, then stored as JSON in Chroma metadata (`metadata_json`). This avoids Chroma's metadata type restrictions while preserving the original shape in API responses.

---

## 4. API summary

| Method | Path | Behavior |
|---|---|---|
| `POST` | `/api/v1/knowledge/documents` | Ingest JSON `title`, `content`, `source`, `metadata`; `201` when created, `200` when idempotent |
| `POST` | `/api/v1/knowledge/documents/upload` | Multipart `.txt`/`.md`/`.pdf`; optional `title`, `source`, JSON `metadata` form fields |
| `GET` | `/api/v1/knowledge/documents` | List document summaries |
| `GET` | `/api/v1/knowledge/documents/{id}` | Summary plus ordered chunks |
| `DELETE` | `/api/v1/knowledge/documents/{id}` | Delete chunks; `404` when absent |
| `POST` | `/api/v1/knowledge/search` | Semantic search with `top_k`, `source`, `document_ids` |
| `GET` | `/api/v1/knowledge/stats` | Document/chunk counts, collection, path, embedding model, chunking config |
| `POST` | `/api/v1/rag/query` | Retrieve, answer, and cite; optional history, filters, temperature, max tokens |

New error codes:

`rag_disabled` (503), `knowledge_base_unavailable` (503), `embedding_model_unavailable` (503), `document_not_found` (404), `unsupported_document_type` (415), `document_too_large` (413), `document_parse_error` (422), `empty_document` (422), `invalid_request` (400).

---

## 5. Verification

Environment:

- Windows, PowerShell
- Python 3.12.4 in `.venv`
- Added: `chromadb 1.5.9`, `fastembed 0.9.1`, `pypdf 7.2.0`, `python-multipart 0.0.34`, `numpy 2.5.5`, `onnxruntime 1.32.0`

Commands:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check backend tests
```

Result:

```text
116 passed, 2 skipped in 6.96s
All checks passed!
```

The skipped tests are opt-in live tests:

- `tests/live/test_openrouter_live.py` — real completion (needs credentials, billable)
- `tests/live/test_embeddings_live.py` — real model download (needs `RUN_LIVE_TESTS=1`)

### What the default tests cover

- Normalization, whitespace/blank-line collapsing, chunk bounds, ordering, overlap, offset integrity, sentence-boundary preference, empty text, invalid parameters, stable hashing.
- Text/Markdown decoding, BOM removal, Windows-1252 fallback, title/source overrides, unsupported extensions, oversized/empty uploads, blank PDF rejection, invalid PDF parse errors.
- Prompt source numbering, context budget truncation, citation marker validation/de-duplication, citation mapping and excerpt truncation.
- Real Chroma persistence with deterministic fake embeddings: round-trip document/chunk metadata, cosine search, filters, deletion, stats, health, embedding-model mismatch refusal.
- Service ingestion idempotency, source replacement, search metadata, grounded answers, no-evidence LLM skip, uncited answers, document lifecycle, invalid metadata/limits, disabled-RAG guards.
- API JSON ingestion, duplicate status codes, listing/detail/stats/deletion, multipart upload, invalid metadata JSON, search filters, grounded query, no-evidence query, readiness, and RAG-disabled `503`.

### Live verification performed

The real FastEmbed model was downloaded and the live embedding test passed:

```text
1 passed in 28.74s
```

A real end-to-end smoke test then ran FastEmbed + Chroma with a stub LLM (the LLM is the only fake, because no OpenRouter key is available):

```text
embedding_model=BAAI/bge-small-en-v1.5 dimension=384
first_created=True second_created=False
documents=2 chunks=2
hits=2 top_source=refunds.md
top_score=0.853498
answer='Returns are allowed within 30 days [1].' grounded=True
citations=[(1, 'refunds.md')]
llm_calls=True
live RAG smoke: OK
```

This verifies real local embeddings, real Chroma persistence, idempotent ingestion, semantic retrieval, prompt construction, citation mapping, and cleanup.

### Real completion status

A real OpenRouter completion was **not executed** because no `OPENROUTER_API_KEY` / `OPENROUTER_MODEL` was present. The grounded-answer path is covered by fakes and the stub-LLM smoke test, but real provider output quality and citation-following behavior remain unverified here.

---

## 6. Remaining limitations

1. **No real grounded completion was run.** The answer path is tested with fakes and a stub, not a live model.
2. **Retrieval quality is unmeasured.** There is no golden dataset or faithfulness/recall metric until Phase 7.
3. **No OCR.** Image-only/scanned PDFs have no extractable text and are rejected.
4. **Flat metadata only.** Nested metadata is intentionally refused.
5. **Single-process ingestion lock.** Multi-worker deployments would need an external lock or queue for source replacement.
6. **Local disk persistence.** Chroma is embedded on local disk; there is no shared server, backup, or migration story yet.
7. **No authentication or tenancy.** Documents are global to the process. Do not expose the API publicly.
8. **No document update endpoint.** Updating is re-ingestion with the same `source`.
9. **Embedding model changes require a new collection.** The collection records the model and refuses mismatches.
10. **No chunk-level deduplication across documents.** The same text ingested under two sources is stored twice.
11. **No rate limiting or budget cap.** Ingestion and query endpoints are unbounded beyond size/validation limits.
12. **Windows verification only.** No Linux/container verification for Phase 2 yet.

---

## 7. Entry criteria for Phase 3

Before MCP work begins:

1. Provide OpenRouter credentials and run one real `/rag/query` call to confirm citation following and usage capture.
2. Decide whether the knowledge MCP server should wrap `RAGService.search()` or call the HTTP API.
3. Add a small evaluation set of questions and expected sources so retrieval changes are measurable.
4. Keep the MCP layer behind the existing service boundary; do not bypass `RAGService` or instantiate provider clients.
5. Confirm tool-calling capability for the configured agent model before binding MCP tools.
