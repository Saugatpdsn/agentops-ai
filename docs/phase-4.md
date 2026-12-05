# Phase 4 — LangGraph agent orchestration

Phase 4 adds a bounded **LangGraph** agent that plans, calls the MCP tools built in Phase 3, observes the results, and answers.

The agent is deliberately not a second LLM stack. Every model turn goes through the existing `OpenRouterLLMService`, and every tool call goes through the existing `MCPClientService`. Phase 4 adds orchestration, not new provider or MCP plumbing.

---

## What was implemented

### Graph

`backend/app/agent/service.py` compiles a small state machine:

```text
agent (reason / choose tools) ──> tools (MCP) ──> agent ──> … ──> answer
```

| Node | Responsibility |
|---|---|
| `agent` | Calls the `agent` model role with discovered MCP tools bound as function definitions. Returns either tool calls or final text. |
| `tools` | Executes each requested tool through `MCPClientService` and appends normalized `ToolMessage` observations. |
| `answer` | Returns the model's final text, or synthesizes an answer from observations when the step limit is reached. |

Routing is explicit: `agent` goes to `tools` only while tool calls are pending and the step budget remains; otherwise it goes to `answer`.

### Bounded execution

- `AGENT_MAX_STEPS` (default `4`, max `12`) is a hard ceiling. A request may ask for fewer steps but cannot exceed the configured value.
- The budget is checked before another model turn, so a runaway tool loop cannot continue indefinitely.
- When the budget is exhausted, the `answer` node synthesizes a final answer from the observations collected so far and reports `stopped_reason = "max_steps"`.
- Tool failures are converted into observations and returned to the model instead of aborting the run.

### Tool binding

- Tools are discovered through `MCPClientService.list_tools()`; the agent never opens MCP transports itself.
- Tools are only bound when the OpenRouter catalog confirms `tool_calling = true` for the configured agent model. Unverified or unsupported models raise `ModelCapabilityError` before any tool turn.
- MCP qualified names such as `knowledge.search_documents` are exposed to the model with safe aliases such as `knowledge__search_documents`. Traces and API responses report the qualified name.
- Tool JSON schemas come from the MCP descriptors, with a minimal object schema as fallback.

### Fallbacks

| Condition | Behavior |
|---|---|
| `use_tools = false` | Answer directly through the `answer` role; `stopped_reason = "direct_answer"`. |
| MCP disabled | Answer directly; `stopped_reason = "no_tools"`. |
| No tools discovered | Answer directly; `stopped_reason = "no_tools"`. |
| Model cannot bind tools | `ModelCapabilityError` (`502`, `model_capability_unsupported`). |
| Agent disabled | `AgentDisabledError` (`503`, `agent_disabled`). |

### Result metadata

Each run returns:

- the final answer and `stopped_reason`;
- agent step count and model-call count;
- every MCP tool call with arguments, error flag, text, and latency;
- a compact trace of `agent`, `tool`, and `answer` events;
- aggregated token usage and provider-reported cost across all model calls;
- final model metadata and total latency.

### LLM gateway extension

`OpenRouterLLMService.chat_with_tools()` performs one tool-aware model turn:

- verifies the `tool_calling` capability from the catalog;
- binds tools with `bind_tools`;
- normalizes LangChain and raw OpenAI tool-call shapes into domain `ToolCall` objects;
- applies the same retry/fallback/error-mapping rules as the existing chat path.

Tool execution stays in the agent service, so the gateway never calls MCP and the agent never calls a provider SDK.

### API surface

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/agent/run` | Run the bounded agent with optional MCP tools. |

`/api/v1/info` now reports agent enablement and the configured step limit, and `features.langgraph_agent` reflects `AGENT_ENABLED`.

Request:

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

`history` accepts up to 50 `user`/`assistant` turns. Unknown fields are rejected.

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `AGENT_ENABLED` | `true` | Enable the agent endpoint. |
| `AGENT_MAX_STEPS` | `4` | Hard upper bound for agent turns (1–12). |

`langgraph>=1.2,<2` was added to `pyproject.toml` and verified against the installed `langchain-core 1.8.5` (`langgraph 1.2.25`).

---

## Verification

Default suite:

```text
177 passed, 2 skipped
All checks passed!
```

The two skips remain the opt-in live tests (real OpenRouter call and real embedding download). Phase 4 adds 16 tests covering:

- direct-answer mode without tool discovery;
- tool-call → MCP → final-answer flow and argument forwarding;
- tool errors returned to the model and traced;
- step-limit synthesis from observations;
- fallback when MCP is disabled or no tools are discovered;
- refusal when the model lacks verified tool calling;
- disabled-agent behavior;
- LangChain and raw OpenAI tool-call parsing;
- capability-gated `chat_with_tools`;
- agent API response shape, validation errors, disabled behavior, and `/api/v1/info` fields.

### Real end-to-end smoke test

A temporary uvicorn instance was started with a temporary Chroma path and a fake model (so no billable call). The real LangGraph graph used the real MCP client and the real knowledge server:

```text
ingest: 201 True
answer: Refunds are available within 30 days.
stopped_reason: final_answer steps: 2
tools: [('knowledge.search_documents', False, 3134.02)]
tool_text: {"query": "How long do refunds take?", "results": [{"source": "refunds.md", "score": 0.827764, ...}], "count": 1}
```

A second run against the research server confirmed that unsafe URLs surface as tool observations:

```text
answer: The research tool rejected the unsafe URL.
stopped_reason: final_answer
tools: [('research.fetch_url', True, 3038.31)]
trace: [('agent', 'agent', '1 tool call(s)'), ('tool', 'research.fetch_url', 'error'), ('agent', 'agent', 'final answer'), ('answer', 'answer', 'final_answer')]
```

This verifies:

- real LangGraph execution with the real state machine;
- real stdio MCP startup and tool discovery;
- knowledge tool → HTTP API → FastEmbed → ChromaDB retrieval;
- tool-error propagation as observations;
- trace and usage aggregation.

The temporary Chroma directory was removed after the test.

### Commands

```powershell
# Full offline suite
.\.venv\Scripts\python.exe -m pytest

# Phase 4 tests only
.\.venv\Scripts\python.exe -m pytest tests/unit/test_agent_service.py tests/integration/test_agent_api.py -v

# Lint
.\.venv\Scripts\python.exe -m ruff check backend tests
```

Run the agent:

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

---

## Known limitations

- Live tool selection depends on an `OPENROUTER_API_KEY` and a model whose catalog entry advertises tool calling. Without them the agent still answers directly, but it cannot demonstrate tool use.
- The graph is intentionally single-agent. There is no planner/worker split, parallel tool execution, or human-in-the-loop checkpoint yet.
- Conversation state is per request; there is no durable LangGraph checkpointer. Persistence arrives with later infrastructure phases.
- Redis semantic caching, Langfuse tracing, and OpenTelemetry metrics were added in Phases 5 and 6. Ragas evaluations and the Streamlit dashboard are still later phases.
