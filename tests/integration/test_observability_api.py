"""Integration tests for dashboard observability endpoints."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _settings(**overrides: Any) -> Settings:
    values = {
        "_env_file": None,
        "environment": "test",
        "openrouter_api_key": "test-key",
        "openrouter_model": "test/primary",
        "openrouter_validate_models": False,
        "rag_enabled": False,
        "mcp_enabled": False,
        "observability_enabled": True,
        "observability_capture_content": False,
        "observability_local_traces": True,
        "observability_local_trace_limit": 50,
    }
    values.update(overrides)
    return Settings(**values)


def _client(**overrides: Any) -> TestClient:
    return TestClient(create_app(_settings(**overrides)))


def test_runtime_metrics_never_report_missing_cost_as_zero() -> None:
    app = create_app(_settings())
    with TestClient(app) as client:
        observability = app.state.observability
        empty = client.get("/api/v1/observability/metrics").json()
        assert empty["llm_calls"] == 0
        assert empty["llm_cost_credits"] is None
        assert empty["llm_cost_available"] is False

        observability.record_http(status_code=500, latency_ms=10.0)
        observability.record_llm(
            role="agent",
            model="test/model",
            provider="TestProvider",
            total_tokens=12,
            cost_credits=None,
            latency_ms=5.0,
            fallback_used=False,
            status="ok",
        )
        observability.record_cache(
            hit=True, reason="hit", latency_ms=1.5, similarity=0.98
        )
        body = client.get("/api/v1/observability/metrics").json()

    assert body["http_requests"] >= 1
    assert body["http_errors"] >= 1
    assert body["llm_calls"] == 1
    assert body["llm_tokens"] == 12
    assert body["llm_cost_credits"] is None
    assert body["llm_cost_available"] is False
    assert body["cache_hits"] == 1
    assert body["recent_cache_lookups"][-1]["similarity"] == 0.98


def test_trace_list_detail_and_clear() -> None:
    app = create_app(_settings())
    with TestClient(app) as client:
        observability = app.state.observability
        with (
            observability.span(
                "unit.work",
                kind="chain",
                attributes={"work.id": "one"},
            ),
            observability.span("unit.child", kind="tool"),
        ):
            pass
        try:
            with observability.span("unit.error", kind="tool"):
                raise RuntimeError("boom")
        except RuntimeError:
            pass

        listing = client.get(
            "/api/v1/observability/traces", params={"name": "unit.work"}
        )
        assert listing.status_code == 200
        body = listing.json()
        assert body["enabled"] is True
        assert body["count"] == 1
        summary = body["traces"][0]
        assert summary["root_name"] == "unit.work"
        assert summary["span_count"] == 2

        detail = client.get(
            f"/api/v1/observability/traces/{summary['trace_id']}"
        )
        assert detail.status_code == 200
        spans = detail.json()["spans"]
        assert [span["name"] for span in spans] == ["unit.work", "unit.child"]
        assert spans[1]["depth"] == 1
        assert spans[0]["attributes"]["work.id"] == "one"

        missing = client.get("/api/v1/observability/traces/nope")
        assert missing.status_code == 404

        cleared = client.delete("/api/v1/observability/traces")
        assert cleared.status_code == 200
        assert cleared.json()["cleared"] >= 3
        assert app.state.observability.trace_list(name="unit.work") == []


def test_trace_endpoints_report_disabled_state() -> None:
    with _client(observability_enabled=False) as client:
        listing = client.get("/api/v1/observability/traces").json()
        assert listing["enabled"] is False
        assert listing["traces"] == []
        assert listing["reason"]

        detail = client.get("/api/v1/observability/traces/anything")
        assert detail.status_code == 404
