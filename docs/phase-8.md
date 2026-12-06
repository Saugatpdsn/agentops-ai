# Phase 8 - Streamlit dashboard

`frontend/` contains a multipage Streamlit dashboard. It calls the FastAPI
backend with `requests`; it never imports backend internals, reads the database,
or fabricates fallback values. A failed call shows the error, HTTP status, error
code, and request ID instead of a chart or number.

## Pages

| Page | File | Contents |
|---|---|---|
| Overview | `frontend/app.py` | Feature flags, runtime counters, latency, cache hit rate, evaluation quality, service status |
| AI Playground | `frontend/pages/1_AI_Playground.py` | Streaming chat, grounded RAG with citations, agent tool calls, optional quick evaluation |
| MCP Explorer | `frontend/pages/2_MCP_Explorer.py` | Server health, discovered tools, input schemas, manual calls, session latency history |
| Observability | `frontend/pages/3_Observability.py` | Privacy-safe local traces, span hierarchy, errors, attributes |
| Evaluations | `frontend/pages/4_Evaluations.py` | Metric summary, datasets, single/batch runs, history, comparison, failed examples |
| Cache Analytics | `frontend/pages/5_Cache_Analytics.py` | Hit rate, recent similarity samples, entries, TTL, invalidation |
| Document Management | `frontend/pages/6_Document_Management.py` | PDF/DOCX/TXT/Markdown upload, pasted text, chunk inspection, deletion, retrieval tests |

## Honest-data rules

- Null or unavailable metrics render as `Unavailable`, never as `0`.
- Loading spinners are shown during every network call.
- Empty states explain what to do next.
- Charts are built only from real API arrays; an empty chart says so.
- Hidden reasoning is never requested or displayed.
- Content fields appear only when the backend has
  `OBSERVABILITY_CAPTURE_CONTENT=true`.

## Run locally

```powershell
# Backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --port 8000

# Dashboard (second terminal)
.\.venv\Scripts\python.exe -m pip install -e ".[dashboard]"
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

Set these in the dashboard process or `.streamlit/secrets.toml`:

```dotenv
AGENTOPS_API_URL=http://localhost:8000
AGENTOPS_API_KEY=
AGENTOPS_API_KEY_HEADER=X-API-Key
```

If the backend sets `API_KEY`, the dashboard must use the same value or every
protected page shows an authentication error.
