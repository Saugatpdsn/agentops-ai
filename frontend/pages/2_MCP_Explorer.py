"""MCP Explorer: server status, discovered tools, and manual execution."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from components.api import ApiError, get_client
from components.ui import empty_state, error_box, fmt, hero, inject_css, json_viewer, section, status_pill

st.set_page_config(page_title="AgentOps AI · MCP Explorer", page_icon="🧰", layout="wide")
inject_css()
client = get_client()

hero(
    "MCP Explorer",
    "Inspect MCP server health, discovered tools and schemas, then invoke a tool and review real latency and errors.",
)

with st.sidebar:
    st.markdown("### Discovery")
    refresh = st.checkbox("Force refresh", value=False, help="Bypass the tool discovery cache.")
    if st.button("Reload tools", use_container_width=True):
        st.rerun()
    st.divider()
    if st.button("Clear execution history", use_container_width=True):
        st.session_state["mcp_history"] = []
        st.rerun()

try:
    tools_payload = client.mcp_tools(refresh=refresh)
except ApiError as exc:
    error_box(exc)
    st.stop()

servers = tools_payload.get("servers", [])
tools = tools_payload.get("tools", [])

section("Server status", "Connection state reported by the MCP client.")
if not tools_payload.get("enabled"):
    empty_state("MCP is disabled in the backend configuration (MCP_ENABLED=false).")
elif not servers:
    empty_state("No MCP servers are configured.")
else:
    columns = st.columns(max(1, len(servers)))
    for column, server in zip(columns, servers, strict=False):
        with column:
            tone = "ok" if server.get("connected") else "bad"
            st.markdown(
                f"**{server.get('name')}** "
                + status_pill("connected" if server.get("connected") else "offline", tone),
                unsafe_allow_html=True,
            )
            st.caption(
                f"{server.get('description', '')} · {server.get('tool_count', 0)} tools · "
                f"{server.get('transport', 'stdio')}"
            )
            if server.get("error"):
                st.warning(server["error"])
    st.caption(
        f"Agent model: `{tools_payload.get('agent_model') or '—'}` · "
        f"bindable: {tools_payload.get('bindable')} · "
        f"tool calling: {tools_payload.get('tool_calling')} "
        f"({tools_payload.get('capability_source')})"
    )
    if tools_payload.get("capability_error"):
        st.warning(tools_payload["capability_error"])

section("Discovered tools", "Input schemas come directly from the MCP servers.")
if not tools:
    empty_state("No tools were discovered.")
else:
    st.dataframe(
        [
            {
                "server": tool.get("server"),
                "tool": tool.get("qualified_name"),
                "description": tool.get("description") or "",
                "bindable": tool.get("bindable"),
            }
            for tool in tools
        ],
        use_container_width=True,
        hide_index=True,
    )

    qualified_names = [tool["qualified_name"] for tool in tools]
    selected = st.selectbox("Tool to inspect or call", qualified_names)
    selected_tool = next(tool for tool in tools if tool["qualified_name"] == selected)
    st.markdown(f"**{selected_tool.get('description') or 'No description'}**")
    st.json(selected_tool.get("input_schema") or {})

    properties = (selected_tool.get("input_schema") or {}).get("properties") or {}
    example = {
        name: (definition.get("default", "" if definition.get("type") == "string" else None))
        for name, definition in properties.items()
        if isinstance(definition, dict)
    }
    with st.form("mcp_call"):
        arguments_text = st.text_area(
            "Arguments (JSON object)",
            value=json.dumps(example, indent=2),
            height=180,
        )
        submitted = st.form_submit_button("Call tool")
    if submitted:
        try:
            arguments = json.loads(arguments_text or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("Arguments must be a JSON object.")
        except ValueError as exc:
            st.error(f"Invalid arguments JSON: {exc}")
        else:
            try:
                with st.spinner(f"Calling {selected}…"):
                    result = client.mcp_call(
                        selected_tool["name"],
                        arguments,
                        server=selected_tool.get("server"),
                    )
                st.session_state.setdefault("mcp_history", []).append(
                    {
                        "timestamp": datetime.now(tz=UTC).isoformat(),
                        "server": result.get("server"),
                        "tool": result.get("tool"),
                        "is_error": result.get("is_error"),
                        "latency_ms": result.get("latency_ms"),
                    }
                )
                if result.get("is_error"):
                    st.error("The tool returned an error result.")
                else:
                    st.success(f"Completed in {fmt(result.get('latency_ms'), digits=1)} ms.")
                st.code(result.get("text") or "", language=None)
                if result.get("structured") is not None:
                    st.json(result["structured"])
                json_viewer(result, label="Full tool result")
            except ApiError as exc:
                error_box(exc)

section("Execution history", "Calls made from this browser session.")
history = st.session_state.get("mcp_history", [])
if not history:
    empty_state("No tool calls yet in this session.")
else:
    st.dataframe(history, use_container_width=True, hide_index=True)
    errors = sum(1 for item in history if item.get("is_error"))
    latencies = [item["latency_ms"] for item in history if item.get("latency_ms") is not None]
    st.caption(
        f"{len(history)} calls · {errors} errors · "
        f"average latency {fmt(sum(latencies) / len(latencies), digits=1) if latencies else '—'} ms"
    )
