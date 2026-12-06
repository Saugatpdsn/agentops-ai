"""Reusable Streamlit presentation helpers."""

from __future__ import annotations

import html
import json
from collections.abc import Iterable
from typing import Any

import streamlit as st

from components.api import ApiError

_CSS = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px;}
.agentops-hero {padding: 1.1rem 1.4rem; border-radius: 14px; background:
  linear-gradient(120deg, rgba(37,99,235,0.12), rgba(16,185,129,0.10));
  border: 1px solid rgba(100,116,139,0.22); margin-bottom: 1rem;}
.agentops-hero h1 {margin: 0; font-size: 1.85rem;}
.agentops-hero p {margin: 0.35rem 0 0; color: #64748b;}
.agentops-card {padding: 0.9rem 1rem; border-radius: 12px; border: 1px solid
  rgba(100,116,139,0.20); background: rgba(148,163,184,0.06);}
.agentops-muted {color: #64748b; font-size: 0.86rem;}
.agentops-status {display:inline-block; padding: 0.12rem 0.55rem; border-radius: 999px;
  font-size: 0.75rem; font-weight: 600;}
.agentops-ok {background: rgba(16,185,129,0.15); color: #047857;}
.agentops-warn {background: rgba(245,158,11,0.18); color: #b45309;}
.agentops-bad {background: rgba(239,68,68,0.16); color: #b91c1c;}
.agentops-neutral {background: rgba(100,116,139,0.18); color: #475569;}
div[data-testid="stMetricValue"] {font-size: 1.55rem;}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="agentops-hero"><h1>{html.escape(title)}</h1>'
        f"<p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def section(title: str, description: str | None = None) -> None:
    st.subheader(title)
    if description:
        st.caption(description)


def muted(text: str) -> None:
    st.markdown(f'<div class="agentops-muted">{html.escape(text)}</div>', unsafe_allow_html=True)


def status_pill(label: str, tone: str = "neutral") -> str:
    tone = tone if tone in {"ok", "warn", "bad", "neutral"} else "neutral"
    return f'<span class="agentops-status agentops-{tone}">{html.escape(label)}</span>'


def fmt(value: Any, *, digits: int = 2, suffix: str = "", dash: str = "—") -> str:
    if value is None:
        return dash
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}{suffix}"
    if isinstance(value, float):
        return f"{value:,.{digits}f}{suffix}"
    return f"{value}{suffix}"


def metric_row(items: Iterable[tuple[str, Any, str | None]]) -> None:
    items = list(items)
    if not items:
        return
    columns = st.columns(len(items))
    for column, (label, value, help_text) in zip(columns, items, strict=False):
        with column:
            st.metric(label, value if isinstance(value, str) else fmt(value), help=help_text)


def error_box(error: Exception) -> None:
    if isinstance(error, ApiError):
        st.error(error.message)
        details = []
        if error.status:
            details.append(f"HTTP {error.status}")
        if error.code:
            details.append(f"`{error.code}`")
        if error.request_id:
            details.append(f"request `{error.request_id}`")
        if details:
            st.caption(" · ".join(details))
    else:
        st.error(f"{type(error).__name__}: {error}")


def empty_state(message: str) -> None:
    st.info(message)


def json_viewer(payload: Any, *, label: str = "Raw response", expanded: bool = False) -> None:
    with st.expander(label, expanded=expanded):
        st.json(payload, expanded=False)


def render_metrics_cards(metrics: list[dict[str, Any]], *, columns: int = 4) -> None:
    """Render evaluation metric aggregates without turning null into zero."""

    if not metrics:
        empty_state("No metric values were returned.")
        return
    rows = [metrics[index : index + columns] for index in range(0, len(metrics), columns)]
    for row in rows:
        cols = st.columns(len(row))
        for column, metric in zip(cols, row, strict=False):
            value = metric.get("average")
            label = str(metric.get("name", "")).replace("_", " ").title()
            if value is None:
                display = "Unavailable"
                help_text = metric.get("explanation")
            else:
                display = fmt(value, digits=3)
                methods = ", ".join(metric.get("methods") or [])
                help_text = metric.get("explanation") or methods or None
            with column:
                st.metric(label, display, help=help_text)
                methods = ", ".join(metric.get("methods") or [])
                if methods:
                    st.caption(methods)


def metadata_table(payload: dict[str, Any], *, exclude: set[str] | None = None) -> None:
    exclude = exclude or set()
    rows = [
        {"field": key, "value": value}
        for key, value in payload.items()
        if key not in exclude
    ]
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)


def copy_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, default=str, ensure_ascii=False)
