"""Integration tests for the Phase 4 agent endpoint."""

from __future__ import annotations

from fastapi.testclient import TestClient
from tests.fakes import FakeLLMService, FakeMCPService, make_tool_turn

from app.agent.service import AgentService
from app.api.deps import get_agent_service
from app.core.config import Settings
from app.llm.types import ToolCall
from app.main import create_app
from app.mcp.types import MCPToolResult


def _settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "environment": "test",
        "openrouter_api_key": "test-key",
        "openrouter_model": "test/primary",
        "openrouter_validate_models": False,
        "rag_enabled": False,
        "mcp_enabled": False,
        "agent_enabled": True,
        "agent_max_steps": 4,
    }
    values.update(overrides)
    return Settings(**values)


def _client(
    *,
    settings: Settings | None = None,
    llm: FakeLLMService | None = None,
    mcp: FakeMCPService | None = None,
) -> TestClient:
    settings = settings or _settings()
    app = create_app(settings)
    service = AgentService(settings, llm or FakeLLMService(), mcp or FakeMCPService())
    app.dependency_overrides[get_agent_service] = lambda: service
    return TestClient(app)


def test_agent_direct_answer_response_shape() -> None:
    with _client() as client:
        response = client.post(
            "/api/v1/agent/run",
            json={"question": "What is AgentOps AI?", "use_tools": False},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Hello from the model."
    assert body["stopped_reason"] == "direct_answer"
    assert body["steps"] == 0
    assert body["tool_calls"] == []
    assert body["metadata"]["role"] == "agent"
    assert body["usage"]["cost_source"] == "provider_reported"
    assert body["model_calls"] == 1
    assert body["total_latency_ms"] >= 0


def test_agent_tool_run_response_shape() -> None:
    llm = FakeLLMService(
        tool_turns=[
            make_tool_turn(
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="knowledge__search_documents",
                        arguments={"query": "refund"},
                    )
                ]
            ),
            make_tool_turn(text="Refunds are allowed within 30 days."),
        ]
    )
    mcp = FakeMCPService(
        result=MCPToolResult(
            server="knowledge",
            tool="search_documents",
            qualified_name="knowledge.search_documents",
            is_error=False,
            text="found",
            structured=None,
            latency_ms=2.0,
        )
    )
    with _client(llm=llm, mcp=mcp) as client:
        response = client.post(
            "/api/v1/agent/run",
            json={"question": "How long do refunds take?"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Refunds are allowed within 30 days."
    assert body["stopped_reason"] == "final_answer"
    assert body["steps"] == 2
    assert body["tool_calls"][0]["tool"] == "knowledge.search_documents"
    assert body["tool_calls"][0]["is_error"] is False
    assert body["model_calls"] == 2
    assert [event["type"] for event in body["trace"]] == [
        "agent",
        "tool",
        "agent",
        "answer",
    ]


def test_agent_validation_error_is_wrapped() -> None:
    with _client() as client:
        response = client.post("/api/v1/agent/run", json={"question": ""})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_error"


def test_agent_disabled_returns_503() -> None:
    settings = _settings(agent_enabled=False)
    with _client(settings=settings) as client:
        response = client.post("/api/v1/agent/run", json={"question": "Hello"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "agent_disabled"


def test_info_reports_agent_feature() -> None:
    with _client() as client:
        response = client.get("/api/v1/info")

    assert response.status_code == 200
    body = response.json()
    assert body["agent"]["enabled"] is True
    assert body["agent"]["max_steps"] == 4
    assert body["features"]["langgraph_agent"] is True
