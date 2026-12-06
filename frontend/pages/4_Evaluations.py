"""Evaluations: datasets, single and batch runs, history, comparison, failures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from components.api import ApiError, get_client
from components.charts import comparison_scatter, evaluation_metric_bars, evaluation_trend
from components.ui import (
    empty_state,
    error_box,
    fmt,
    hero,
    inject_css,
    json_viewer,
    render_metrics_cards,
    section,
    status_pill,
)

st.set_page_config(page_title="AgentOps AI · Evaluations", page_icon="🧪", layout="wide")
inject_css()
client = get_client()

hero(
    "Evaluations",
    "Deterministic metrics always run. Ragas or the OpenRouter LLM judge is optional, labelled, and never reported as zero when unavailable.",
)

try:
    metrics_payload = client.evaluation_metrics(window=500)
    datasets_payload = client.datasets()
    results_payload = client.results(limit=100)
except ApiError as exc:
    error_box(exc)
    st.stop()

datasets = datasets_payload.get("datasets", [])
results = results_payload.get("runs", [])

overview_tab, dataset_tab, run_tab, history_tab, failures_tab = st.tabs(
    ["Overview", "Datasets", "Run evaluation", "History & comparison", "Failed examples"]
)

with overview_tab:
    section("Metric summary", "Average of recorded case-level values in the window.")
    top = st.columns(4)
    top[0].metric("Runs", fmt(metrics_payload.get("run_count")))
    top[1].metric("Cases", fmt(metrics_payload.get("case_count")))
    top[2].metric("Pass rate", fmt(metrics_payload.get("pass_rate"), digits=3))
    top[3].metric("Composite average", fmt(metrics_payload.get("composite_average"), digits=3))
    for note in metrics_payload.get("notes", []):
        st.caption(note)
    render_metrics_cards(metrics_payload.get("metrics", []), columns=4)
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(evaluation_metric_bars(metrics_payload.get("metrics", [])), use_container_width=True)
    with right:
        st.plotly_chart(evaluation_trend(results), use_container_width=True)
    if metrics_payload.get("failed_case_count"):
        st.caption(f"{metrics_payload['failed_case_count']} failed case(s) are preserved in the history.")

with dataset_tab:
    section("Datasets", "Datasets are JSON-backed and versioned; cases can include expected tools and citations.")
    if datasets:
        st.dataframe(
            [
                {
                    "dataset": item.get("name"),
                    "id": item.get("dataset_id"),
                    "cases": item.get("case_count"),
                    "version": item.get("version"),
                    "created": item.get("created_at"),
                }
                for item in datasets
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        empty_state("No datasets yet. Create one below or run an ad-hoc case.")

    with st.expander("Create dataset from JSON", expanded=not datasets):
        with st.form("create_dataset"):
            name = st.text_input("Name")
            description = st.text_area("Description", height=70)
            cases_text = st.text_area(
                "Cases (JSON array)",
                height=260,
                placeholder='[{"question": "...", "ground_truth": "...", "retrieved_contexts": ["..."], "generated_answer": "..."}]',
            )
            submitted = st.form_submit_button("Create dataset")
        if submitted:
            try:
                cases = json.loads(cases_text)
                if not isinstance(cases, list) or not cases:
                    raise ValueError("Cases must be a non-empty JSON array.")
                with st.spinner("Saving dataset…"):
                    created = client.create_dataset(
                        name=name,
                        description=description,
                        cases=cases,
                    )
                st.success(
                    f"Created `{created['name']}` with {created['case_count']} cases "
                    f"(`{created['dataset_id']}`)."
                )
                st.rerun()
            except (ValueError, ApiError) as exc:
                error_box(exc)

    if datasets:
        with st.expander("Dataset details and deletion"):
            selected_dataset = st.selectbox(
                "Dataset", [item["dataset_id"] for item in datasets], key="dataset_detail"
            )
            try:
                detail = client.dataset(selected_dataset)
                st.caption(
                    f"{detail.get('description') or 'No description'} · {detail.get('case_count')} cases · "
                    f"created {detail.get('created_at')}"
                )
                st.dataframe(
                    [
                        {
                            "case_id": case.get("case_id"),
                            "question": case.get("question"),
                            "has_ground_truth": case.get("ground_truth") is not None,
                            "contexts": len(case.get("retrieved_contexts") or []),
                            "expected_tools": ", ".join(case.get("expected_tools") or []),
                        }
                        for case in detail.get("cases", [])
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
                json_viewer(detail.get("cases", []), label="Raw cases")
            except ApiError as exc:
                error_box(exc)
            confirm = st.checkbox("Confirm deletion", key="delete_dataset_confirm")
            if st.button("Delete dataset", disabled=not confirm):
                try:
                    client.delete_dataset(selected_dataset)
                    st.success("Dataset deleted.")
                    st.rerun()
                except ApiError as exc:
                    error_box(exc)

with run_tab:
    section("Single ad-hoc case", "Deterministic metrics run offline; the LLM judge is optional and billable.")
    with st.form("single_eval"):
        question = st.text_input("Question")
        ground_truth = st.text_area("Ground truth (optional)", height=80)
        contexts_text = st.text_area(
            "Retrieved contexts (one per line)",
            height=120,
        )
        generated_answer = st.text_area("Generated answer", height=120)
        expected_tools = st.text_input("Expected tools (comma separated)")
        actual_tools = st.text_input("Actual tools (comma separated)")
        expected_citations = st.text_input("Expected citations (comma separated markers)")
        actual_citations = st.text_input("Actual citations (comma separated markers)")
        latency_ms = st.number_input("Observed latency (ms)", min_value=0.0, value=0.0)
        model = st.text_input("Model")
        prompt_version = st.text_input("Prompt version")
        use_judge = st.checkbox("Use the LLM judge")
        submitted_single = st.form_submit_button("Run single evaluation")

    if submitted_single:
        def split_tools(value: str) -> list[str] | None:
            if not value.strip():
                return None
            return [item.strip() for item in value.split(",") if item.strip()]

        def split_citations(value: str) -> list[int] | None:
            if not value.strip():
                return None
            result = []
            for item in value.split(","):
                item = item.strip()
                if item:
                    result.append(int(item))
            return result

        try:
            case = {
                "question": question,
                "ground_truth": ground_truth or None,
                "retrieved_contexts": [line for line in contexts_text.splitlines() if line.strip()],
                "generated_answer": generated_answer,
                "expected_tools": split_tools(expected_tools),
                "actual_tools": split_tools(actual_tools),
                "expected_citations": split_citations(expected_citations),
                "actual_citations": split_citations(actual_citations),
                "latency_ms": latency_ms or None,
                "model": model or None,
                "prompt_version": prompt_version or None,
            }
            with st.spinner("Scoring…"):
                result = client.run_single(case, use_llm_judge=use_judge)
            st.success(f"Run `{result['run_id']}` recorded.")
            st.metric("Composite score", fmt(result.get("composite_score"), digits=3))
            st.dataframe(result.get("metrics", []), use_container_width=True, hide_index=True)
            for warning in result.get("warnings", []):
                st.warning(warning)
        except (ValueError, ApiError) as exc:
            error_box(exc)

    section("Batch run", "Run every case in a dataset and compare against the previous baseline.")
    if not datasets:
        empty_state("Create a dataset first.")
    else:
        with st.form("batch_eval"):
            selected_dataset = st.selectbox(
                "Dataset", [item["dataset_id"] for item in datasets], key="batch_dataset"
            )
            model_override = st.text_input("Model override (optional)")
            prompt_override = st.text_input("Prompt version override (optional)")
            use_judge_batch = st.checkbox("Use the LLM judge for every case")
            submitted_batch = st.form_submit_button("Run batch")
        if submitted_batch:
            payload: dict = {
                "dataset_id": selected_dataset,
                "use_llm_judge": use_judge_batch,
            }
            if model_override:
                payload["model"] = model_override
            if prompt_override:
                payload["prompt_version"] = prompt_override
            try:
                with st.spinner("Running batch evaluation…"):
                    run = client.run_batch(**payload)
                st.success(
                    f"Run `{run['run_id']}` completed: {run['case_count']} cases, "
                    f"{run['failed_count']} failed."
                )
                st.metric("Composite score", fmt(run.get("composite_score"), digits=3))
                if run.get("regressions"):
                    st.dataframe(run["regressions"], use_container_width=True, hide_index=True)
                for warning in run.get("warnings", []):
                    st.warning(warning)
            except ApiError as exc:
                error_box(exc)

with history_tab:
    section("Run history", "Newest first. Select a run to inspect every case and regression row.")
    if not results:
        empty_state("No evaluation runs yet.")
    else:
        st.dataframe(
            [
                {
                    "run_id": item.get("run_id"),
                    "kind": item.get("kind"),
                    "dataset": item.get("dataset_name") or item.get("dataset_id") or "ad-hoc",
                    "model": item.get("model"),
                    "prompt": item.get("prompt_version"),
                    "cases": item.get("case_count"),
                    "failed": item.get("failed_count"),
                    "composite": item.get("composite_score"),
                    "pass_rate": item.get("pass_rate"),
                    "latency_ms": item.get("latency_ms"),
                    "created": item.get("created_at"),
                }
                for item in results
            ],
            use_container_width=True,
            hide_index=True,
        )
        selected_run = st.selectbox("Inspect run", [item["run_id"] for item in results])
        try:
            run = client.result(selected_run)
        except ApiError as exc:
            error_box(exc)
            run = None
        if run:
            columns = st.columns(5)
            columns[0].metric("Composite", fmt(run.get("composite_score"), digits=3))
            columns[1].metric("Pass rate", fmt(run.get("pass_rate"), digits=3))
            columns[2].metric("Cases", fmt(run.get("case_count")))
            columns[3].metric("Failed", fmt(run.get("failed_count")))
            columns[4].metric("Judge", run.get("judge_model") or "deterministic")
            st.dataframe(run.get("metrics", []), use_container_width=True, hide_index=True)
            if run.get("regressions"):
                st.markdown("**Regression comparison**")
                st.dataframe(run["regressions"], use_container_width=True, hide_index=True)
            st.dataframe(
                [
                    {
                        "case_id": case.get("case_id"),
                        "question": case.get("question"),
                        "composite": case.get("composite_score"),
                        "passed": case.get("passed"),
                        "failed": case.get("failed"),
                        "latency_ms": case.get("latency_ms"),
                    }
                    for case in run.get("cases", [])
                ],
                use_container_width=True,
                hide_index=True,
            )
            json_viewer(run, label="Raw run")

        section("Model / prompt comparison", "Latest batch runs for one dataset.")
        dataset_options = {
            item.get("dataset_id"): item.get("name") for item in datasets if item.get("dataset_id")
        }
        if dataset_options:
            compare_dataset = st.selectbox(
                "Comparison dataset",
                list(dataset_options),
                format_func=lambda value: dataset_options.get(value, value),
            )
            try:
                comparison = client.comparison(compare_dataset, limit=30)
                comparison_runs = comparison.get("runs", [])
                if comparison_runs:
                    st.plotly_chart(comparison_scatter(comparison_runs), use_container_width=True)
                    st.dataframe(
                        [
                            {
                                "model": item.get("model"),
                                "prompt": item.get("prompt_version"),
                                "composite": item.get("composite_score"),
                                "pass_rate": item.get("pass_rate"),
                                "latency_ms": item.get("latency_ms"),
                                "run_id": item.get("run_id"),
                            }
                            for item in comparison_runs
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    empty_state("No batch runs for this dataset yet.")
            except ApiError as exc:
                error_box(exc)

with failures_tab:
    section("Failed examples", "Preserved cases that fell below the pass threshold or raised an error.")
    all_failed = []
    for item in results[:20]:
        try:
            run = client.result(item["run_id"])
        except ApiError:
            continue
        for case in run.get("cases", []):
            if case.get("failed"):
                all_failed.append(
                    {
                        "run_id": item["run_id"],
                        "case_id": case.get("case_id"),
                        "question": case.get("question"),
                        "composite": case.get("composite_score"),
                        "error": case.get("error") or "",
                        "warnings": "; ".join(case.get("warnings") or []),
                        "created": case.get("created_at"),
                    }
                )
    if all_failed:
        st.dataframe(all_failed, use_container_width=True, hide_index=True)
        st.download_button(
            "Download failures as JSON",
            data=json.dumps(all_failed, indent=2),
            file_name="agentops-evaluation-failures.json",
            mime="application/json",
        )
    else:
        empty_state("No failed cases in the inspected runs.")
