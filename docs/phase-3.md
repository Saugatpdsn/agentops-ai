# Phase 3 — MCP client and tool servers

Phase 3 turns the backend into a real **Model Context Protocol (MCP) client** and adds two local stdio MCP servers: one for the knowledge base and one for bounded external research.

The goal is tool infrastructure that Phase 4 can bind to a LangGraph agent. Phase 3 does **not** add the agent loop itself, so the current API exposes discovery and direct invocation only.

---

## What was implemented

### MCP client

`backend/app/mcp/client.py` launches configured servers as subprocesses over stdio and uses the official `mcp` Python SDK.

- Per-operation connections: a crashed or hung server cannot poison later requests.
- Configurable connect/tool timeouts enforced with `asyncio.timeout`.
- Short-lived discovery cache (`MCP_TOOL_CACHE_SECONDS`) so reads do not spawn every server.
- Tools are exposed with stable qualified names: `knowledge.search_documents`, `research.fetch_url`, etc.
- Direct calls accept either a qualified name or an unqualified name when it is unambiguous.
- Unknown servers/tools, disabled MCP, timeouts, and call failures map to typed API errors.
- Tool output is normalized to text plus optional structured content.
- Catalog-backed bindability check: tools are reported as bindable only when the configured agent model is known to support tool calling.

### Knowledge MCP server

`backend/app/mcp/servers/knowledge_server.py` calls the existing FastAPI knowledge endpoints over HTTP instead of opening ChromaDB directly.

This is deliberate: Chroma is an embedded local store, and the backend already owns the index and ingestion lock. A second process writing the same collection would create lock and consistency problems. The MCP server is therefore a thin, independently launchable tool adapter over the public API.

Tools:

| Tool | Purpose |
|---|---|
| `knowledge.search_documents` | Semantic search with `top_k`, `source`, and `document_ids` filters. |
| `knowledge.get_document` | Metadata plus ordered chunks for one document. |
| `knowledge.list_documents` | List ingested documents. |
| `knowledge.knowledge_stats` | Counts, collection, and embedding model information. |

Configuration is passed through environment variables: `AGENTOPS_API_BASE_URL`, `AGENTOPS_API_PREFIX`, and `MCP_HTTP_TIMEOUT_SECONDS`.

### Research MCP server

`backend/app/mcp/servers/research_server.py` provides bounded external retrieval with attribution.

Tools:

| Tool | Purpose |
|---|---|
| `research.fetch_url` | Fetch one public HTTP(S) URL and return readable text. |
| `research.fetch_urls` | Fetch up to five URLs, returning per-URL results and errors. |

Security and resource controls:

- HTTP and HTTPS only; `file:`, `ftp:`, and other schemes are rejected.
- Embedded URL credentials are rejected.
- `localhost`, loopback, private, link-local, multicast, reserved, and internal hostnames are blocked by default.
- Redirects are followed manually (maximum five), and every redirect target is revalidated.
- Response size is capped by `MCP_RESEARCH_MAX_BYTES`.
- Returned text is capped by `MCP_RESEARCH_MAX_CHARS` (per call and by server configuration).
- Unsupported content types are rejected instead of being dumped into the model context.
- HTML is reduced with the standard library parser; scripts, styles, and templates are dropped.
- Fetched text is documented as untrusted data, never instructions.
- `MCP_RESEARCH_ALLOW_PRIVATE_HOSTS=true` exists for deliberate local testing and must not be enabled in production.

No external fetching happens during the default test suite.

### API surface

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/mcp/servers` | Connection status and tool counts for each configured server. |
| `GET` | `/api/v1/mcp/tools` | Discovered tools, schemas, and model bindability. |
| `POST` | `/api/v1/mcp/tools/call` | Invoke a tool with JSON arguments. |

`GET /api/v1/mcp/tools?refresh=true` bypasses the discovery cache. Every tool response includes `bindable`, `tool_calling`, `capability_source`, and an optional `capability_error`, so a client can distinguish “tools exist” from “the configured model may use them.”

`/api/v1/info` now reports MCP enablement, enabled server names, and honest feature flags.

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `MCP_ENABLED` | `true` | Master switch for discovery and invocation. |
| `MCP_KNOWLEDGE_ENABLED` | `true` | Launch the knowledge server. |
| `MCP_RESEARCH_ENABLED` | `true` | Launch the research server. |
| `MCP_CONNECT_TIMEOUT_SECONDS` | `10` | Connection/startup timeout per operation. |
| `MCP_TOOL_TIMEOUT_SECONDS` | `30` | Tool-call read timeout. |
| `MCP_TOOL_CACHE_SECONDS` | `300` | Tool-discovery cache TTL. |
| `MCP_SERVER_API_BASE_URL` | `http://127.0.0.1:8000` | API base URL passed to the knowledge server. |
| `MCP_SERVER_API_PREFIX` | `/api/v1` | API prefix passed to the knowledge server. |
| `MCP_SERVER_HTTP_TIMEOUT_SECONDS` | `15` | Knowledge server’s HTTP timeout. |
| `MCP_RESEARCH_ALLOW_PRIVATE_HOSTS` | `false` | Allow private/local research targets. Keep false. |
| `MCP_RESEARCH_TIMEOUT_SECONDS` | `15` | Per-request research timeout. |
| `MCP_RESEARCH_MAX_BYTES` | `2000000` | Maximum response bytes. |
| `MCP_RESEARCH_MAX_CHARS` | `20000` | Maximum extracted characters. |
| `MCP_RESEARCH_USER_AGENT` | `AgentOpsAI/0.1 (+local research tool)` | Outbound user agent. |

If the API runs on a different port, set `MCP_SERVER_API_BASE_URL` to match or the knowledge server will fail to reach it.

---

## Verification

Default suite:

```text
161 passed, 2 skipped in 22.14s
All checks passed!
```

The two skips remain the opt-in live tests. Phase 3 added 45 tests covering:

- Research URL validation, private-IP blocking, HTML extraction, decoding, collapsing, and truncation.
- Knowledge server API-error mapping, non-JSON/response-shape rejection, and request bodies.
- Real stdio discovery of both bundled servers and all six tools.
- Tool-discovery caching and refresh.
- Real tool invocation and MCP tool-error propagation.
- Unknown-tool, disabled-MCP, and server enable/disable behavior.
- Bindability with configured, unconfigured, unverified, and non-tool-calling models.
- MCP API responses, refresh forwarding, argument forwarding, validation errors, and error envelopes.
- MCP configuration defaults and validation.

### Real end-to-end smoke test

A temporary uvicorn instance was started on port `8765` with a temporary Chroma path. The backend discovered both servers, then invoked the knowledge tool through the MCP client. The knowledge server called the running API over HTTP.

```text
ingested created=True chunks=1
servers=knowledge:True:4,research:True:2
tools=6 bindable=False capability_source=unverified
knowledge_call is_error=False latency_ms=2643.9
results=1 top_source=refunds.md top_score=0.827764
research_call is_error=True text=Error executing tool fetch_url: Private and local hosts are blocked.
```

This verifies:

- real stdio subprocess startup for both servers;
- runtime discovery of all six tools;
- knowledge tool → HTTP API → FastEmbed → ChromaDB retrieval;
- research SSRF protection surfacing as a tool error;
- honest bindability reporting when no OpenRouter key/model is configured.

The temporary Chroma directory was removed after the test.

### Commands

```powershell
# Full offline suite
.\.venv\Scripts\python.exe -m pytest

# Phase 3 tests only
.\.venv\Scripts\python.exe -m pytest tests/unit/test_mcp_research.py tests/integration/test_mcp_api.py tests/integration/test_mcp_service.py -v

# Lint
.\.venv\Scripts\python.exe -m ruff check backend tests
```

Run the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 8000
```

Discover tools:

```powershell
Invoke-RestMethod http://localhost:8000/api/v1/mcp/tools | ConvertTo-Json -Depth 8
```

Call a tool directly:

```powershell
$body = @{
  tool = "knowledge.search_documents"
  arguments = @{ query = "refund window"; top_k = 3 }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post `
  -Uri http://localhost:8000/api/v1/mcp/tools/call `
  -ContentType "application/json" `
  -Body $body
```

---

## Design decisions and tradeoffs

### Why stdio instead of HTTP transport

The servers are launched locally by the backend with `sys.executable`. Stdio avoids exposing additional network listeners and matches the MCP client/server model used by desktop and coding agents. The research server still performs outbound HTTP.

### Why knowledge tools proxy the API

Single ownership of the Chroma directory. The API remains the only writer. The cost is an extra HTTP hop inside the local machine.

### Why connections are per operation

MCP servers are subprocesses. Persistent sessions would reduce latency substantially, but they also introduce lifecycle, restart, and cancellation complexity. Per-operation connections are simpler and safer for the API shape in this phase. The latency cost is visible in the smoke test (about 2.3–2.6 seconds per call on this Windows host, mostly process startup and imports).

### Why tool binding is capability-gated

The MCP tool list is useful even when the model cannot use tools, so discovery is never blocked by model configuration. Binding is separate and requires a confirmed `tool_calling=true` capability from the OpenRouter catalog. Unverified is treated as unsupported.

### Why research failures are returned as tool errors

The research server raises an MCP `ToolError` with the reason. The client receives `is_error=true` and a readable message. Unexpected Python exceptions are not leaked because the MCP SDK replaces them with a generic message.

---

## Limitations

- No agent loop yet. Phase 4 will bind these tools to LangGraph; Phase 3 only discovers and invokes them.
- No persistent MCP session. Each discovery or call pays subprocess startup cost.
- Tool discovery results are cached, but tool call results are not.
- The knowledge server needs the API to be reachable at `MCP_SERVER_API_BASE_URL`; it cannot read Chroma directly.
- No per-role or per-user tool allowlist; all configured tools are visible.
- No authentication on the MCP HTTP endpoints. The API remains a local-development surface.
- Research extraction is a lightweight standard-library HTML parser, not a browser. JavaScript-rendered content is not executed.
- DNS is validated before the request, but HTTP clients resolve again; a determined DNS-rebinding attack remains a residual risk without a pinned transport.
- No robots.txt handling, rate limiting, or domain allowlist for research.
- No persisted audit trail for tool calls beyond structured logs.
- Verified on Windows only with `mcp 2.3.0`.
