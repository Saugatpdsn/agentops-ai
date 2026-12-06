"""AgentOps AI - Streamlit dashboard overview."""

from __future__ import annotations

import streamlit as st

from components.api import ApiError, get_client
from components.charts import cache_donut, latency_bars
from components.ui import (
    empty_state,
    error_box,
    fmt,
    hero,
    inject_css,
    metric_row,
    section,
    status_pill,
)

st.set_page_config(
    page_title="AgentOps AI · Overview",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

client = get_client()

with st.sidebar:
    st.markdown("### AgentOps AI")
    st.caption("Live data only. No fabricated metrics.")
    st.code(client.base_url, language=None)
    if client.api_key:
        st.caption("API key: configured")
    else:
        st.caption("API key: not configured (local mode)")
    if st.button("Refresh data", use_container_width=True):
        st.rerun()
    st.divider()
    st.markdown("[API docs](/docs) · [OpenAPI](/openapi.json)")

hero(
    "AgentOps AI",
    "Operations dashboard for the OpenRouter gateway, RAG, MCP tools, semantic cache, evaluations, and traces.",
)

try:
    info = client.info()
except ApiError as exc:
    error_box(exc)
    st.stop()
except Exception as exc:  # pragma: no cover - defensive UI guard
    error_box(exc)
    st.stop()

features = info.get("features", {})
llm = info.get("llm", {})
rag = info.get("rag", {})
mcp = info.get("mcp", {})
cache = info.get("cache", {})
observability = info.get("observability", {})
evaluations = info.get("evaluations", {})
persistence = info.get("persistence", {})

flags = [
    ("LLM gateway", llm.get("configured", False), llm.get("agent_model") or "not configured"),
    ("RAG", features.get("rag", False), rag.get("embedding_model") or "disabled"),
    ("MCP", features.get("mcp", False), ", ".join(mcp.get("servers") or []) or "no servers"),
    ("LangGraph agent", features.get("langgraph_agent", False), f"max {info.get('agent', {}).get('max_steps', '—')} steps"),
    ("Semantic cache", features.get("semantic_cache", False), cache.get("index") or "disabled"),
    ("Observability", observability.get("enabled", False), ", ".join(observability.get("exporters") or []) or "in-process"),
    ("Evaluations", features.get("evaluations", False), evaluations.get("persistence") or "memory"),
    ("Streamlit", features.get("streamlit_dashboard", False), "this dashboard"),
]

section("System status", "Configuration reported by the live backend.")
columns = st.columns(4)
for index, (label, enabled, detail) in enumerate(flags):
    with columns[index % 4]:
        tone = "ok" if enabled else "neutral"
        st.markdown(
            f"**{label}** {status_pill('enabled' if enabled else 'disabled', tone)}",
            unsafe_allow_html=True,
        )
        st.caption(detail)

runtime: dict | None = None
runtime_error: Exception | None = None
try:
    runtime = client.runtime_metrics()
except Exception as exc:
    runtime_error = exc

section("Runtime", "Counters since the API process started. Null means no samples yet.")
if runtime_error is not None:
    error_box(runtime_error)
elif runtime is None:
    empty_state("No runtime metrics returned.")
else:
    metric_row(
        [
            ("HTTP requests", runtime.get("http_requests"), "All requests handled by this process."),
            ("Error rate", fmt(runtime.get("error_rate"), digits=2, suffix="") if runtime.get("error_rate") is not None else None, "Share of 5xx responses."),
            ("Avg HTTP latency", f"{fmt(runtime.get('http_latency_ms_avg'), digits=1)} ms", None),
            ("LLM calls", runtime.get("llm_calls"), None),
            ("LLM tokens", runtime.get("llm_tokens"), None),
        ]
    )
    metric_row(
        [
            ("LLM cost", runtime.get("llm_cost_credits") if runtime.get("llm_cost_available") else None, "Provider-reported OpenRouter credits."),
            ("Cache hit rate", runtime.get("cache_hit_rate"), "Hits / lookups in this process."),
            ("MCP tool calls", runtime.get("tool_calls"), None),
            ("Retrieval calls", runtime.get("retrieval_calls"), None),
            ("Uptime", f"{fmt(runtime.get('uptime_seconds'), digits=0)} s", None),
        ]
    )
    if not runtime.get("llm_cost_available"):
        st.caption("LLM cost is unavailable until a provider reports cost metadata; it is not shown as zero.")

evaluation_metrics: dict | None = None
try:
    evaluation_metrics = client.evaluation_metrics(window=200)
except Exception as exc:
    st.caption(f"Evaluation metrics unavailable: {exc}")

section("Health indicators", "Latency and cache effectiveness from real samples.")
left, right = st.columns([3, 2])
with left:
    st.plotly_chart(latency_bars(runtime or {}), use_container_width=True)
with right:
    if runtime:
        st.plotly_chart(
            cache_donut(runtime.get("cache_hits", 0), runtime.get("cache_lookups", 0) - runtime.get("cache_hits", 0)),
            use_container_width=True,
        )
    else:
        empty_state("Cache samples are unavailable.")

if evaluation_metrics:
    section("Evaluation quality", "Aggregated from recorded evaluation runs; unavailable metrics stay null.")
    metric_row(
        [
            ("Runs", evaluation_metrics.get("run_count"), "Runs inside the selected window."),
            ("Cases", evaluation_metrics.get("case_count"), None),
            ("Pass rate", evaluation_metrics.get("pass_rate"), "Scored cases that met the pass threshold."),
            ("Composite average", evaluation_metrics.get("composite_average"), "Mean of run composite scores."),
            ("Failed cases", evaluation_metrics.get("failed_case_count"), None),
        ]
    )
    for note in evaluation_metrics.get("notes", []):
        st.caption(note)

section("Services", "External dependencies and optional integrations.")
service_rows = [
    {"service": "OpenRouter", "configured": llm.get("configured"), "detail": llm.get("base_url")},
    {"service": "Chroma / FastEmbed", "configured": rag.get("enabled"), "detail": rag.get("collection")},
    {"service": "MCP servers", "configured": mcp.get("enabled"), "detail": ", ".join(mcp.get("servers") or [])},
    {"service": "Redis semantic cache", "configured": cache.get("enabled"), "detail": cache.get("index")},
    {"service": "Langfuse", "configured": observability.get("langfuse_enabled"), "detail": "optional hosted tracing"},
    {"service": "OpenTelemetry OTLP", "configured": observability.get("opentelemetry_enabled"), "detail": observability.get("service_name")},
    {"service": "Evaluation persistence", "configured": evaluations.get("persistence") not in (None, "memory"), "detail": persistence.get("backend")},
]
st.dataframe(service_rows, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Privacy: content tracing is "
    + ("enabled" if observability.get("capture_content") else "disabled")
    + ". Hidden reasoning is never displayed."
)
