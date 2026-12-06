"""Observability: privacy-safe traces, span hierarchy, and latency breakdown."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from components.api import ApiError, get_client
from components.charts import span_breakdown
from components.ui import empty_state, error_box, fmt, hero, inject_css, json_viewer, section, status_pill

st.set_page_config(page_title="AgentOps AI · Observability", page_icon="🔎", layout="wide")
inject_css()
client = get_client()

hero(
    "Observability",
    "In-process, privacy-safe trace metadata. Prompt and answer content is captured only when explicitly enabled.",
)

with st.sidebar:
    st.markdown("### Trace filters")
    limit = st.slider("Trace limit", 10, 200, 50)
    name_filter = st.text_input("Span name contains")
    request_filter = st.text_input("Request ID")
    if st.button("Refresh", use_container_width=True):
        st.rerun()
    st.divider()
    confirm_clear = st.checkbox("I understand traces will be deleted")
    if st.button("Clear local traces", disabled=not confirm_clear, use_container_width=True):
        try:
            result = client.clear_traces()
            st.success(f"Cleared {result.get('cleared', 0)} spans.")
        except ApiError as exc:
            error_box(exc)

try:
    listing = client.traces(
        limit=limit,
        name=name_filter or None,
        request_id=request_filter or None,
    )
except ApiError as exc:
    error_box(exc)
    st.stop()

if not listing.get("enabled"):
    empty_state(
        "Local traces are unavailable because observability is disabled. "
        "Set OBSERVABILITY_ENABLED=true (and optionally an exporter) to record traces. "
        + (f"Reason: {listing.get('reason')}" if listing.get("reason") else "")
    )
    st.stop()

traces = listing.get("traces", [])
section("Traces", f"{len(traces)} trace(s) in the local ring buffer.")
if not traces:
    empty_state("No traces recorded yet. Send a request, then refresh.")
    st.stop()

st.dataframe(
    [
        {
            "trace_id": item.get("trace_id"),
            "root": item.get("root_name"),
            "started": item.get("started_at"),
            "duration_ms": item.get("duration_ms"),
            "spans": item.get("span_count"),
            "errors": item.get("error_count"),
            "request_id": item.get("request_id"),
        }
        for item in traces
    ],
    use_container_width=True,
    hide_index=True,
)

trace_ids = [item["trace_id"] for item in traces]
selected = st.selectbox("Inspect trace", trace_ids)
try:
    detail = client.trace_detail(selected)
except ApiError as exc:
    error_box(exc)
    st.stop()

section("Trace detail", f"`{detail.get('trace_id')}`")
columns = st.columns(4)
columns[0].metric("Duration", f"{fmt(detail.get('duration_ms'), digits=1)} ms")
columns[1].metric("Spans", fmt(detail.get("span_count")))
columns[2].metric("Errors", fmt(detail.get("error_count")))
columns[3].metric("Request ID", detail.get("request_id") or "—")

spans = detail.get("spans", [])
rows = []
for span in spans:
    depth = int(span.get("depth") or 0)
    rows.append(
        {
            "span": ("  " * depth) + ("↳ " if depth else "") + str(span.get("name")),
            "kind": span.get("kind"),
            "duration_ms": span.get("duration_ms"),
            "status": span.get("status"),
            "error": span.get("error") or "",
            "span_id": span.get("span_id"),
        }
    )
st.dataframe(rows, use_container_width=True, hide_index=True)

st.plotly_chart(span_breakdown(spans), use_container_width=True)

section("Span attributes", "Content fields appear only when OBSERVABILITY_CAPTURE_CONTENT=true.")
for span in spans:
    tone = "bad" if span.get("status") == "error" else "ok"
    label = (
        f"{'  ' * int(span.get('depth') or 0)}{span.get('name')} "
        f"· {fmt(span.get('duration_ms'), digits=1)} ms"
    )
    with st.expander(label):
        st.markdown(status_pill(str(span.get("status")), tone), unsafe_allow_html=True)
        if span.get("error"):
            st.error(span["error"])
        st.json(span.get("attributes") or {})
        json_viewer(span, label="Raw span")
