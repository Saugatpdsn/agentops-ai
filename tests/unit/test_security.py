"""Optional API-key authentication and rate-limit middleware tests."""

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
        "observability_enabled": False,
    }
    values.update(overrides)
    return Settings(**values)


def _client(**overrides: Any) -> TestClient:
    return TestClient(create_app(_settings(**overrides)))


def test_api_key_is_optional_by_default() -> None:
    with _client() as client:
        assert client.get("/api/v1/info").status_code == 200


def test_api_key_protects_non_public_routes() -> None:
    with _client(api_key="super-secret") as client:
        assert client.get("/health").status_code == 200
        assert client.get("/docs").status_code == 200

        missing = client.get("/api/v1/info")
        assert missing.status_code == 401
        assert missing.json()["error"]["code"] == "unauthorized"

        wrong = client.get("/api/v1/info", headers={"X-API-Key": "nope"})
        assert wrong.status_code == 401

        allowed = client.get("/api/v1/info", headers={"X-API-Key": "super-secret"})
        assert allowed.status_code == 200
        assert "super-secret" not in allowed.text


def test_custom_api_key_header() -> None:
    with _client(api_key="secret", api_key_header="X-AgentOps-Key") as client:
        assert client.get("/api/v1/info", headers={"X-AgentOps-Key": "secret"}).status_code == 200
        assert client.get("/api/v1/info", headers={"X-API-Key": "secret"}).status_code == 401


def test_rate_limit_returns_429_after_the_limit() -> None:
    with _client(
        rate_limit_enabled=True,
        rate_limit_requests=2,
        rate_limit_window_seconds=60,
    ) as client:
        first = client.get("/api/v1/info")
        second = client.get("/api/v1/info")
        third = client.get("/api/v1/info")

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert third.json()["error"]["code"] == "rate_limited"
    assert third.headers["retry-after"]
    assert third.json()["error"]["details"]["limit"] == 2


def test_rate_limit_does_not_block_health_checks() -> None:
    with _client(
        rate_limit_enabled=True,
        rate_limit_requests=1,
        rate_limit_window_seconds=60,
    ) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/info").status_code == 200
        assert client.get("/api/v1/info").status_code == 429
