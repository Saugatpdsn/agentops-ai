"""Plotly chart helpers used by the dashboard pages."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

TEMPLATE = "plotly_white"
ACCENT = "#2563eb"
GREEN = "#059669"
AMBER = "#d97706"
RED = "#dc2626"


def _empty(message: str) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 14, "color": "#64748b"},
    )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    figure.update_layout(template=TEMPLATE, height=260, margin={"l": 10, "r": 10, "t": 30, "b": 10})
    return figure


def latency_bars(metrics: dict[str, Any]) -> go.Figure:
    values = [
        ("HTTP average", metrics.get("http_latency_ms_avg")),
        ("LLM average", metrics.get("llm_latency_ms_avg")),
        ("Tool average", metrics.get("tool_latency_ms_avg")),
        ("Retrieval average", metrics.get("retrieval_latency_ms_avg")),
        ("Cache lookup average", metrics.get("cache_latency_ms_avg")),
    ]
    rows = [{"stage": name, "latency_ms": value} for name, value in values if value is not None]
    if not rows:
        return _empty("No latency samples recorded yet.")
    frame = pd.DataFrame(rows)
    figure = px.bar(
        frame,
        x="stage",
        y="latency_ms",
        text="latency_ms",
        template=TEMPLATE,
        color="latency_ms",
        color_continuous_scale="Blues",
    )
    figure.update_traces(texttemplate="%{text:.1f} ms", textposition="outside")
    figure.update_layout(
        height=320,
        showlegend=False,
        coloraxis_showscale=False,
        yaxis_title="milliseconds",
        xaxis_title="",
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
    )
    return figure


def cache_donut(hits: int, misses: int) -> go.Figure:
    total = hits + misses
    if total == 0:
        return _empty("No cache lookups recorded yet.")
    figure = go.Figure(
        data=[
            go.Pie(
                labels=["Hits", "Misses"],
                values=[hits, misses],
                hole=0.62,
                marker={"colors": [GREEN, "#cbd5e1"]},
            )
        ]
    )
    figure.update_layout(
        template=TEMPLATE,
        height=280,
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
        showlegend=True,
    )
    return figure


def cache_lookup_scatter(samples: list[dict[str, Any]]) -> go.Figure:
    if not samples:
        return _empty("No recent cache lookups recorded yet.")
    frame = pd.DataFrame(samples)
    frame["index"] = range(1, len(frame) + 1)
    frame["status"] = frame["hit"].map({True: "hit", False: "miss"})
    figure = px.scatter(
        frame,
        x="index",
        y="latency_ms",
        color="status",
        symbol="reason",
        hover_data=["reason", "similarity"],
        template=TEMPLATE,
        color_discrete_map={"hit": GREEN, "miss": AMBER},
    )
    figure.update_layout(
        height=300,
        xaxis_title="recent lookup",
        yaxis_title="latency (ms)",
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
    )
    return figure


def evaluation_trend(runs: list[dict[str, Any]]) -> go.Figure:
    rows = []
    for run in reversed(runs):
        if run.get("composite_score") is None:
            continue
        rows.append(
            {
                "created_at": run.get("created_at"),
                "composite": run["composite_score"],
                "model": run.get("model") or "unset",
                "dataset": run.get("dataset_name") or run.get("dataset_id") or "ad-hoc",
            }
        )
    if not rows:
        return _empty("No scored evaluation runs yet.")
    frame = pd.DataFrame(rows)
    figure = px.line(
        frame,
        x="created_at",
        y="composite",
        markers=True,
        color="dataset",
        template=TEMPLATE,
    )
    figure.update_layout(
        height=320,
        yaxis_range=[0, 1],
        yaxis_title="composite score",
        xaxis_title="",
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
    )
    return figure


def evaluation_metric_bars(metrics: list[dict[str, Any]]) -> go.Figure:
    rows = [
        {"metric": metric["name"].replace("_", " "), "value": metric["average"]}
        for metric in metrics
        if metric.get("average") is not None
    ]
    if not rows:
        return _empty("No computable evaluation metrics yet.")
    frame = pd.DataFrame(rows)
    figure = px.bar(
        frame,
        x="value",
        y="metric",
        orientation="h",
        template=TEMPLATE,
        color="value",
        color_continuous_scale="Teal",
        range_x=[0, 1],
    )
    figure.update_traces(texttemplate="%{x:.3f}", textposition="outside")
    figure.update_layout(
        height=max(280, 34 * len(rows) + 80),
        showlegend=False,
        coloraxis_showscale=False,
        xaxis_title="score",
        yaxis_title="",
        margin={"l": 10, "r": 30, "t": 20, "b": 10},
    )
    return figure


def span_breakdown(spans: list[dict[str, Any]]) -> go.Figure:
    rows = [
        {"span": span["name"], "duration_ms": span["duration_ms"], "kind": span.get("kind", "")}
        for span in spans
    ]
    if not rows:
        return _empty("This trace has no spans.")
    frame = pd.DataFrame(rows)
    figure = px.bar(
        frame,
        x="duration_ms",
        y="span",
        orientation="h",
        color="kind",
        template=TEMPLATE,
    )
    figure.update_layout(
        height=max(280, 30 * len(rows) + 90),
        xaxis_title="duration (ms)",
        yaxis_title="",
        margin={"l": 10, "r": 20, "t": 20, "b": 10},
    )
    return figure


def comparison_scatter(runs: list[dict[str, Any]]) -> go.Figure:
    rows = []
    for run in runs:
        if run.get("composite_score") is None:
            continue
        rows.append(
            {
                "model": run.get("model") or "unset",
                "prompt": run.get("prompt_version") or "unset",
                "composite": run["composite_score"],
                "latency": run.get("latency_ms"),
                "created_at": run.get("created_at"),
            }
        )
    if not rows:
        return _empty("No scored runs are available for comparison.")
    frame = pd.DataFrame(rows)
    figure = px.scatter(
        frame,
        x="latency",
        y="composite",
        color="model",
        symbol="prompt",
        hover_data=["created_at"],
        template=TEMPLATE,
    )
    figure.update_layout(
        height=320,
        yaxis_range=[0, 1],
        xaxis_title="run latency (ms)",
        yaxis_title="composite score",
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
    )
    return figure
