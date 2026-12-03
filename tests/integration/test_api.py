from __future__ import annotations

import json

from fastapi.testclient import TestClient
from tests.fakes import FakeLLMService, FakeRegistry, make_result

from app.api.deps import get_llm_service, get_model_registry
from app.core.config import Settings
from app.core.errors import OpenRouterRateLimitError
from app.llm.types import StreamEvent
from app.main import create_app


def _settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "environment": "test",
        "openrouter_api_key": "test-key",
        "openrouter_model": "test/primary",
        "openrouter_fallback_model": None,
        "openrouter_validate_models": False,
        "rag_enabled": False,
        "mcp_enabled": False,
    }
    values.update(overrides)
    return Settings(**values)


def _client(
    settings: Settings | None = None,
    *,
    service: FakeLLMService | None = None,
    registry: FakeRegistry | None = None,
) -> TestClient:
    app = create_app(settings or _settings())
    if service is not None:
        app.dependency_overrides[get_llm_service] = lambda: service
    if registry is not None:
        app.dependency_overrides[get_model_registry] = lambda: registry
    return TestClient(app)


def test_health_returns_request_id() -> None:
    with _client() as client:
        response = client.get("/health", headers={"X-Request-ID": "abc-123"})

    assert response.status_code == 200
    assert response.headers["x-request-id"] == "abc-123"
    assert response.json()["request_id"] == "abc-123"
    assert response.json()["status"] == "ok"


def test_readiness_ready() -> None:
    with _client() as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_readiness_not_ready_without_configuration() -> None:
    with _client(_settings(openrouter_api_key=None, openrouter_model=None)) as client:
        response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert {item["name"] for item in response.json()["checks"]} == {
        "openrouter_api_key",
        "agent_model",
    }


def test_info_never_leaks_api_key() -> None:
    with _client(_settings(openrouter_api_key="super-secret-value")) as client:
        response = client.get("/api/v1/info")

    assert response.status_code == 200
    assert "super-secret-value" not in response.text
    body = response.json()
    assert body["llm"]["configured"] is True
    assert body["features"]["mcp"] is False
    assert body["mcp"]["enabled"] is False
    assert body["mcp"]["servers"] == []
    assert body["features"]["langfuse"] is False


def test_models_endpoint_and_refresh() -> None:
    registry = FakeRegistry()
    with _client(registry=registry) as client:
        response = client.get("/api/v1/models")
        assert response.status_code == 200
        assert response.json()["models"][0]["role"] == "agent"
        assert registry.refresh_seen is False

        response = client.get("/api/v1/models?refresh=true")
        assert response.status_code == 200
        assert registry.refresh_seen is True


def test_chat_success() -> None:
    service = FakeLLMService()
    with _client(service=service) as client:
        response = client.post("/api/v1/chat", json={"message": "Question?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Hello from the model."
    assert body["metadata"]["requested_model"] == "test/primary"
    assert body["metadata"]["request_id"] == "req-test"
    assert body["usage"]["cost_source"] == "provider_reported"
    assert service.chat_kwargs is not None
    assert service.chat_kwargs["history"] == []


def test_chat_validation_error_is_wrapped() -> None:
    with _client() as client:
        response = client.post("/api/v1/chat", json={"message": ""})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_error"
    assert response.headers["x-request-id"]


def test_chat_rate_limit_error_envelope() -> None:
    service = FakeLLMService(error=OpenRouterRateLimitError("slow down", retry_after=2))
    with _client(service=service) as client:
        response = client.post("/api/v1/chat", json={"message": "Question?"})

    assert response.status_code == 429
    body = response.json()
    assert body["error"]["code"] == "openrouter_rate_limited"
    assert body["error"]["retry_after"] == 2
    assert response.headers["retry-after"] == "2"


def test_chat_without_api_key_returns_503() -> None:
    with _client(_settings(openrouter_api_key=None)) as client:
        response = client.post("/api/v1/chat", json={"message": "Question?"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "openrouter_not_configured"


def test_chat_stream_emits_sse_events() -> None:
    service = FakeLLMService()
    with (
        _client(service=service) as client,
        client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={"message": "Question?"},
        ) as response,
    ):
        text = "".join(response.iter_text())
        status_code = response.status_code
        content_type = response.headers["content-type"]

    assert status_code == 200
    assert content_type.startswith("text/event-stream")
    assert "event: token" in text
    assert "event: done" in text
    done_payload = next(
        line.removeprefix("data: ")
        for line in text.splitlines()
        if line.startswith("data: ") and '"answer"' in line
    )
    assert json.loads(done_payload)["answer"] == "Hello from the model."


def test_chat_stream_emits_error_event() -> None:
    error = OpenRouterRateLimitError("slow down", retry_after=1)
    service = FakeLLMService(events=[StreamEvent(type="error", error=error)])
    with (
        _client(service=service) as client,
        client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={"message": "Question?"},
        ) as response,
    ):
        text = "".join(response.iter_text())
        status_code = response.status_code

    assert status_code == 200
    assert "event: error" in text
    assert "openrouter_rate_limited" in text


def test_chat_history_is_converted_for_service() -> None:
    service = FakeLLMService()
    with _client(service=service) as client:
        response = client.post(
            "/api/v1/chat",
            json={
                "message": "Follow up",
                "history": [
                    {"role": "user", "content": "First"},
                    {"role": "assistant", "content": "Answer"},
                ],
            },
        )

    assert response.status_code == 200
    history = service.chat_kwargs["history"]
    assert [(turn.role, turn.content) for turn in history] == [
        ("user", "First"),
        ("assistant", "Answer"),
    ]


def test_unknown_route_uses_error_envelope() -> None:
    with _client() as client:
        response = client.get("/api/v1/nope")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "http_error"
    assert response.headers["x-request-id"]


def test_result_contract_is_serializable() -> None:
    result = make_result()
    with _client(service=FakeLLMService(result=result)) as client:
        response = client.post("/api/v1/chat", json={"message": "Question?"})

    assert response.status_code == 200
    assert response.json()["metadata"]["generation_id"] == "gen-test"
