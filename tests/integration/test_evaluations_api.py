"""Integration tests for the Phase 7 evaluation API."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _settings(tmp_path, **overrides: Any) -> Settings:
    values = {
        "_env_file": None,
        "environment": "test",
        "openrouter_api_key": None,
        "openrouter_model": None,
        "openrouter_validate_models": False,
        "rag_enabled": False,
        "mcp_enabled": False,
        "evaluations_enabled": True,
        "evaluations_data_dir": str(tmp_path / "evaluations"),
        "evaluations_llm_judge_default": False,
    }
    values.update(overrides)
    return Settings(**values)


def _client(tmp_path, **overrides: Any) -> TestClient:
    return TestClient(create_app(_settings(tmp_path, **overrides)))


def _case(case_id: str = "c1", *, answer: str = "refund window is 30 days") -> dict[str, Any]:
    return {
        "case_id": case_id,
        "question": "refund window",
        "ground_truth": "refund window is 30 days",
        "retrieved_contexts": ["refund window is 30 days"],
        "generated_answer": answer,
        "expected_citations": [1],
        "actual_citations": [1],
        "latency_ms": 42.0,
        "model": "test/model",
        "prompt_version": "v1",
    }


def test_dataset_crud_endpoints(tmp_path) -> None:
    with _client(tmp_path) as client:
        created = client.post(
            "/api/v1/evaluations/datasets",
            json={
                "name": "Refunds",
                "description": "Refund cases",
                "cases": [_case("a"), _case("b")],
            },
        )
        assert created.status_code == 201
        dataset = created.json()
        assert dataset["case_count"] == 2
        assert len(dataset["cases"]) == 2

        listing = client.get("/api/v1/evaluations/datasets")
        assert listing.status_code == 200
        assert listing.json()["count"] == 1

        detail = client.get(f"/api/v1/evaluations/datasets/{dataset['dataset_id']}")
        assert detail.status_code == 200
        assert detail.json()["name"] == "Refunds"

        deleted = client.delete(f"/api/v1/evaluations/datasets/{dataset['dataset_id']}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True

        missing = client.get(f"/api/v1/evaluations/datasets/{dataset['dataset_id']}")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "evaluation_dataset_not_found"


def test_single_run_and_results_endpoints(tmp_path) -> None:
    with _client(tmp_path) as client:
        response = client.post("/api/v1/evaluations/run", json={"case": _case()})
        assert response.status_code == 200
        run = response.json()
        assert run["run_id"].startswith("evr_")
        assert run["kind"] == "single"
        assert run["composite_score"] == 1.0
        assert run["failed_count"] == 0
        assert any(metric["name"] == "faithfulness" for metric in run["metrics"])
        assert all(metric["method"] == "deterministic" for metric in run["metrics"])

        listing = client.get("/api/v1/evaluations/results")
        assert listing.status_code == 200
        assert listing.json()["count"] == 1

        detail = client.get(f"/api/v1/evaluations/results/{run['run_id']}")
        assert detail.status_code == 200
        assert detail.json()["run_id"] == run["run_id"]

        missing = client.get("/api/v1/evaluations/results/evr_missing")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "evaluation_not_found"


def test_batch_run_comparison_and_metrics(tmp_path) -> None:
    with _client(tmp_path, evaluations_pass_threshold=0.9) as client:
        dataset = client.post(
            "/api/v1/evaluations/datasets",
            json={"name": "Batch", "cases": [_case("a"), _case("b", answer="nope")]},
        ).json()

        batch = client.post(
            "/api/v1/evaluations/run-batch",
            json={"dataset_id": dataset["dataset_id"]},
        )
        assert batch.status_code == 200
        run = batch.json()
        assert run["kind"] == "batch"
        assert run["case_count"] == 2
        assert run["failed_count"] == 1

        comparison = client.get(
            "/api/v1/evaluations/comparison",
            params={"dataset_id": dataset["dataset_id"]},
        )
        assert comparison.status_code == 200
        assert comparison.json()["count"] == 1

        metrics = client.get("/api/v1/evaluations/metrics")
        assert metrics.status_code == 200
        body = metrics.json()
        assert body["run_count"] == 1
        assert body["case_count"] == 2
        assert body["failed_case_count"] == 1
        assert body["composite_average"] is not None
        names = {metric["name"] for metric in body["metrics"]}
        assert "faithfulness" in names


def test_missing_ground_truth_is_null_in_api(tmp_path) -> None:
    with _client(tmp_path) as client:
        response = client.post(
            "/api/v1/evaluations/run",
            json={
                "case": {
                    "question": "refund window",
                    "retrieved_contexts": ["refund window is 30 days"],
                    "generated_answer": "refund window is 30 days",
                }
            },
        )
        assert response.status_code == 200
        metrics = {metric["name"]: metric for metric in response.json()["metrics"]}
        assert metrics["context_recall"]["available"] is False
        assert metrics["context_recall"]["value"] is None
        assert metrics["context_recall"]["explanation"]


def test_evaluations_disabled_returns_503(tmp_path) -> None:
    with _client(tmp_path, evaluations_enabled=False) as client:
        response = client.post("/api/v1/evaluations/run", json={"case": _case()})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "evaluations_disabled"


def test_invalid_batch_returns_400(tmp_path) -> None:
    with _client(tmp_path) as client:
        response = client.post("/api/v1/evaluations/run-batch", json={})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_request"


def test_openapi_lists_required_evaluation_endpoints(tmp_path) -> None:
    with _client(tmp_path) as client:
        schema = client.get("/openapi.json").json()

    paths = schema["paths"]
    for path in (
        "/api/v1/evaluations/run",
        "/api/v1/evaluations/run-batch",
        "/api/v1/evaluations/results",
        "/api/v1/evaluations/metrics",
        "/api/v1/evaluations/datasets",
    ):
        assert path in paths, path


def test_info_reports_evaluation_and_persistence_configuration(tmp_path) -> None:
    with _client(tmp_path, evaluations_ragas_enabled=True) as client:
        body = client.get("/api/v1/info").json()

    assert body["features"]["evaluations"] is True
    assert body["features"]["streamlit_dashboard"] is True
    assert body["evaluations"]["enabled"] is True
    assert body["evaluations"]["ragas_enabled"] is True
    assert body["evaluations"]["persistence"] == "memory"
    assert body["persistence"]["database_configured"] is False
    assert body["persistence"]["backend"] == "memory"
    assert "api_key" not in body
