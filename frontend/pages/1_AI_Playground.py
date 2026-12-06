"""AI Playground: streaming chat, grounded RAG answers, and the LangGraph agent."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from components.api import ApiError, get_client
from components.ui import empty_state, error_box, fmt, hero, inject_css, json_viewer, section

st.set_page_config(page_title="AgentOps AI · Playground", page_icon="💬", layout="wide")
inject_css()
client = get_client()

hero(
    "AI Playground",
    "Ask the model directly, query the knowledge base with citations, or run the tool-using LangGraph agent.",
)

with st.sidebar:
    st.markdown("### Playground settings")
    mode = st.radio(
        "Mode",
        ["Chat (streaming)", "RAG (grounded)", "Agent (tools)"],
        captions=[
            "Direct OpenRouter chat with token streaming.",
            "Retrieval-augmented answer with citations and cache status.",
            "Bounded agent that can call MCP tools.",
        ],
    )
    system = st.text_area("System prompt (optional)", height=100)
    top_k = st.slider("Retrieval top-k", 1, 12, 4)
    use_tools = st.checkbox("Allow MCP tools", value=True)
    max_steps = st.slider("Max agent steps", 1, 8, 4)
    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.pop("playground_messages", None)
        st.rerun()

history_key = "playground_messages"
if history_key not in st.session_state:
    st.session_state[history_key] = []


def render_details(details: dict) -> None:
    metadata = details.get("metadata") or {}
    usage = details.get("usage") or {}
    if metadata:
        st.markdown(
            f"**Model:** `{metadata.get('model', '—')}` · "
            f"**Role:** `{metadata.get('role', '—')}` · "
            f"**Latency:** {fmt(metadata.get('latency_ms'), digits=1)} ms"
            + (" · **Fallback used**" if metadata.get("fallback_used") else "")
        )
    if usage:
        st.caption(
            f"Tokens: {fmt(usage.get('input_tokens'))} in / "
            f"{fmt(usage.get('output_tokens'))} out / "
            f"{fmt(usage.get('total_tokens'))} total · "
            f"Cost: {fmt(usage.get('cost_credits'), digits=6) if usage.get('cost_source') == 'provider_reported' else 'unavailable'}"
        )
    citations = details.get("citations") or []
    if citations:
        with st.expander(f"Citations ({len(citations)})", expanded=False):
            for citation in citations:
                st.markdown(
                    f"**[{citation.get('marker')}] {citation.get('title')}** "
                    f"· score {fmt(citation.get('score'), digits=3)}"
                )
                st.caption(
                    f"{citation.get('source')} · chunk {citation.get('chunk_index')}"
                )
                st.write(citation.get("excerpt", ""))
    cache = details.get("cache")
    if cache:
        st.caption(
            f"Cache: {'hit' if cache.get('hit') else 'miss'} "
            f"({cache.get('reason')})"
            + (
                f" · similarity {fmt(cache.get('similarity'), digits=4)}"
                if cache.get("similarity") is not None
                else ""
            )
        )
    tool_calls = details.get("tool_calls") or []
    if tool_calls:
        with st.expander(f"MCP tool calls ({len(tool_calls)})", expanded=False):
            for call in tool_calls:
                status = "error" if call.get("is_error") else "ok"
                st.markdown(
                    f"**Step {call.get('step')} · `{call.get('tool')}`** "
                    f"· {status} · {fmt(call.get('latency_ms'), digits=1)} ms"
                )
                st.json(call.get("arguments") or {})
                st.text(call.get("text", "")[:2_000])
    trace = details.get("trace") or []
    if trace:
        with st.expander("Agent trace", expanded=False):
            st.dataframe(trace, use_container_width=True, hide_index=True)
    if details.get("stopped_reason"):
        st.caption(f"Stopped: {details['stopped_reason']}")
    raw = details.get("raw")
    if raw:
        json_viewer(raw, label="Raw API response")


for message in st.session_state[history_key]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("details"):
            render_details(message["details"])

prompt = st.chat_input("Ask a question…")
if prompt:
    st.session_state[history_key].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        details: dict = {}
        answer = ""
        try:
            if mode == "Chat (streaming)":
                api_history = [
                    {"role": item["role"], "content": item["content"]}
                    for item in st.session_state[history_key][:-1]
                    if item["role"] in {"user", "assistant"}
                ]
                with st.spinner("Streaming response…"):
                    for event in client.chat_stream(
                        prompt,
                        history=api_history,
                        system=system or None,
                    ):
                        if event["event"] == "token":
                            answer += event["data"].get("text", "")
                            placeholder.markdown(answer + "▌")
                        elif event["event"] == "done":
                            answer = event["data"].get("answer", answer) or answer
                            details = {
                                "metadata": event["data"].get("metadata"),
                                "usage": event["data"].get("usage"),
                                "raw": event["data"],
                            }
                        elif event["event"] == "error":
                            error = event["data"].get("error", {})
                            raise ApiError(
                                str(error.get("message") or "Streaming failed."),
                                code=error.get("code"),
                                request_id=error.get("request_id"),
                            )
                placeholder.markdown(answer)
            elif mode == "RAG (grounded)":
                with st.spinner("Retrieving context and generating a grounded answer…"):
                    payload = client.rag_query(prompt, top_k=top_k)
                answer = payload.get("answer", "")
                details = {
                    "question": prompt,
                    "citations": payload.get("citations"),
                    "metadata": payload.get("metadata"),
                    "usage": payload.get("usage"),
                    "cache": payload.get("cache"),
                    "raw": payload,
                }
                placeholder.markdown(answer)
                st.caption(
                    f"Grounded: {payload.get('grounded')} · "
                    f"Retrieved: {payload.get('retrieved_count')} · "
                    f"Retrieval: {fmt(payload.get('retrieval_latency_ms'), digits=1)} ms · "
                    f"Total: {fmt(payload.get('total_latency_ms'), digits=1)} ms"
                )
            else:
                with st.spinner("Running the agent…"):
                    payload = client.agent_run(
                        prompt,
                        system=system or None,
                        use_tools=use_tools,
                        max_steps=max_steps,
                    )
                answer = payload.get("answer", "")
                details = {
                    "tool_calls": payload.get("tool_calls"),
                    "trace": payload.get("trace"),
                    "metadata": payload.get("metadata"),
                    "usage": payload.get("usage"),
                    "stopped_reason": payload.get("stopped_reason"),
                    "raw": payload,
                }
                placeholder.markdown(answer)
                st.caption(
                    f"Steps: {payload.get('steps')} · "
                    f"Model calls: {payload.get('model_calls')} · "
                    f"Total: {fmt(payload.get('total_latency_ms'), digits=1)} ms"
                )
            if details:
                render_details(details)
            st.session_state[history_key].append(
                {"role": "assistant", "content": answer or "(empty response)", "details": details}
            )
        except ApiError as exc:
            placeholder.empty()
            error_box(exc)
            st.session_state[history_key].append(
                {"role": "assistant", "content": f"Request failed: {exc.message}"}
            )
        except Exception as exc:  # pragma: no cover - defensive UI guard
            placeholder.empty()
            error_box(exc)

last_answer = next(
    (
        item
        for item in reversed(st.session_state[history_key])
        if item["role"] == "assistant" and item.get("details")
    ),
    None,
)
if last_answer and last_answer["details"].get("citations") is not None:
    section("Evaluate this answer", "Optional quick evaluation of the latest grounded answer.")
    with st.form("quick_eval"):
        ground_truth = st.text_area(
            "Ground-truth answer (optional)",
            help="Leave blank when no reference answer exists. Context recall will stay unavailable.",
        )
        use_judge = st.checkbox(
            "Use the LLM judge",
            help="Requires OPENROUTER_API_KEY and OPENROUTER_EVALUATION_MODEL. Deterministic metrics always run.",
        )
        submitted = st.form_submit_button("Run evaluation")
    if submitted:
        payload = last_answer["details"].get("raw") or {}
        citations = payload.get("citations") or []
        case = {
            "question": last_answer["details"].get("question", ""),
            "ground_truth": ground_truth or None,
            "retrieved_contexts": [item.get("excerpt", "") for item in citations],
            "generated_answer": last_answer["content"],
            "actual_citations": [item.get("marker") for item in citations],
            "expected_citations": [item.get("marker") for item in citations] if ground_truth else None,
            "model": (payload.get("metadata") or {}).get("model"),
            "prompt_version": "rag-v1",
            "latency_ms": payload.get("total_latency_ms"),
        }
        try:
            with st.spinner("Scoring…"):
                result = client.run_single(case, use_llm_judge=use_judge)
            st.success(f"Run `{result['run_id']}` completed.")
            st.metric("Composite score", fmt(result.get("composite_score"), digits=3))
            st.dataframe(result.get("metrics", []), use_container_width=True, hide_index=True)
            if result.get("warnings"):
                for warning in result["warnings"]:
                    st.warning(warning)
        except ApiError as exc:
            error_box(exc)
elif not st.session_state[history_key]:
    empty_state("Start a conversation. Use the sidebar to switch between chat, RAG, and the agent.")
