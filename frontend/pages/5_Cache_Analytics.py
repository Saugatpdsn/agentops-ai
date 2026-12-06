"""Cache Analytics: hits, misses, similarity, entries, TTL, and invalidation."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from components.api import ApiError, get_client
from components.charts import cache_donut, cache_lookup_scatter
from components.ui import empty_state, error_box, fmt, hero, inject_css, json_viewer, section, status_pill

st.set_page_config(page_title="AgentOps AI · Cache", page_icon="⚡", layout="wide")
inject_css()
client = get_client()

hero(
    "Cache Analytics",
    "Redis Stack semantic-cache lookups, entries, TTL, and invalidation. Redis is fail-open: outages never block RAG answers.",
)

with st.sidebar:
    st.markdown("### Cache controls")
    if st.button("Refresh", use_container_width=True):
        st.rerun()
    st.divider()
    confirm = st.checkbox("I understand this deletes every cached answer")
    if st.button("Clear cache", disabled=not confirm, use_container_width=True):
        try:
            result = client.cache_clear()
            st.success(f"Deleted {result.get('deleted', 0)} cache entries.")
        except ApiError as exc:
            error_box(exc)

try:
    analytics = client.cache_analytics(limit=100)
except ApiError as exc:
    error_box(exc)
    st.stop()

stats = analytics.get("stats", {})
entries = analytics.get("entries", [])
samples = analytics.get("recent_lookups", [])

section("Configuration", "Values reported by the backend, not inferred by the dashboard.")
columns = st.columns(4)
columns[0].metric("Enabled", "yes" if stats.get("enabled") else "no")
columns[1].metric("Available", "yes" if stats.get("available") else "no")
columns[2].metric("Backend", stats.get("backend") or "—")
columns[3].metric("Entries", fmt(stats.get("entries")))
columns = st.columns(4)
columns[0].metric("TTL", f"{fmt(stats.get('ttl_seconds'))} s")
columns[1].metric("Similarity threshold", fmt(stats.get("similarity_threshold"), digits=3))
columns[2].metric("Prompt version", stats.get("prompt_version") or "—")
columns[3].metric("Tenant isolation", "on" if stats.get("tenant_isolation") else "off")
if not stats.get("enabled"):
    st.warning("The semantic cache is disabled. Set SEMANTIC_CACHE_ENABLED=true and start Redis Stack.")
elif not stats.get("available"):
    st.warning("Redis is not reachable. RAG answers continue without caching (fail-open).")

section("Hit rate", "Counters from the cache backend plus this process's recent lookups.")
columns = st.columns(5)
columns[0].metric("Hits", fmt(stats.get("hits")))
columns[1].metric("Misses", fmt(stats.get("misses")))
columns[2].metric("Stores", fmt(stats.get("stores")))
columns[3].metric("Errors", fmt(stats.get("errors")))
columns[4].metric("Hit rate", fmt(stats.get("hit_rate"), digits=3))

left, right = st.columns([2, 3])
with left:
    st.plotly_chart(
        cache_donut(int(stats.get("hits") or 0), int(stats.get("misses") or 0)),
        use_container_width=True,
    )
with right:
    st.plotly_chart(cache_lookup_scatter(samples), use_container_width=True)

section("Cached entries", "Content is not shown; only safe metadata such as model, age, and hit count.")
if not entries:
    empty_state("No cache entries are visible. Entries appear after grounded answers are stored.")
else:
    st.dataframe(
        [
            {
                "namespace": item.get("namespace"),
                "model": item.get("model"),
                "prompt_version": item.get("prompt_version"),
                "age_seconds": item.get("age_seconds"),
                "ttl_seconds": item.get("ttl_seconds"),
                "hits": item.get("hit_count"),
                "answer_chars": item.get("answer_chars"),
                "key": item.get("key"),
            }
            for item in entries
        ],
        use_container_width=True,
        hide_index=True,
    )
    keys = [item["key"] for item in entries]
    selected = st.selectbox("Entry to invalidate", keys)
    if st.button("Delete selected entry"):
        try:
            result = client.cache_delete_entry(selected)
            if result.get("deleted"):
                st.success("Entry deleted.")
                st.rerun()
            else:
                st.warning("The entry was not found (it may have expired).")
        except ApiError as exc:
            error_box(exc)
    json_viewer(entries, label="Raw entries")

section("Recent lookups", "Personally identifying content is not stored in these samples.")
if samples:
    st.dataframe(samples, use_container_width=True, hide_index=True)
else:
    empty_state("No cache lookups recorded in this process yet.")
