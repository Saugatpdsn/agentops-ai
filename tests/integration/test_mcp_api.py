"""API tests for MCP discovery and tool invocation."""

from __future__ import annotations

from fastapi.testclient import TestClient
from tests.fakes import FakeMCPService, make_bindability

from app.api.deps import get_mcp_service
from app.core.config import Settings
from app.core.errors import MCPDisabledError, MCPToolNotFoundError
from app.main import create_app
from app.mcp.types import MCPServerStatus, MCPToolResult


def _settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "environment": "test",
        "openrouter_api_key": "test-key",
        "openrouter_model": "test/primary",
        "openrouter_validate_models": False,
        "rag_enabled": False,
        "mcp_enabled": True,
    }
    values.update(overrides)
    return Settings(**values)


def _client(
    service: FakeMCPService | None = None,
    settings: Settings | None = None,
) -> TestClient:
    app = create_app(settings or _settings())
    if service is not None:
        app.dependency_overrides[get_mcp_service] = lambda: service
    return TestClient(app)


def test_info_reports_mcp_configuration() -> None:
    with _client(
        settings=_settings(mcp_knowledge_enabled=True, mcp_research_enabled=False)
    ) as client:
        response = client.get("/api/v1/info")

    assert response.status_code == 200
    body = response.json()
    assert body["mcp"]["enabled"] is True
    assert body["mcp"]["servers"] == ["knowledge"]
    assert body["mcp"]["knowledge_server"] is True
    assert body["mcp"]["research_server"] is False
    assert body["features"]["mcp"] is True


def test_list_servers_returns_discovery_status() -> None:
    service = FakeMCPService()
    with _client(service) as client:
        response = client.get("/api/v1/mcp/servers")

    assert response.status_code == 200
    body = response.json()
    assert body["enabled"] is True
    assert body["count"] == 2
    assert {server["name"] for server in body["servers"]} == {"knowledge", "research"}
    assert all(server["connected"] for server in body["servers"])
    assert service.list_calls == 1
    assert service.refresh_seen is False


def test_list_tools_reports_bindability_and_schemas() -> None:
    service = FakeMCPService()
    with _client(service) as client:
        response = client.get("/api/v1/mcp/tools?refresh=true")

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert body["bindable"] is True
    assert body["tool_calling"] is True
    assert body["capability_source"] == "catalog"
    assert body["agent_model"] == "test/primary"
    search = next(
        tool for tool in body["tools"] if tool["qualified_name"] == "knowledge.search_documents"
    )
    assert search["input_schema"]["required"] == ["query"]
    assert service.refresh_seen is True


def test_list_tools_reports_unbindable_model() -> None:
    service = FakeMCPService(
        bindability=make_bindability(
            bindable=False,
            tool_calling=None,
            source="unverified",
            error="Tool calling is unverified; enable catalog validation",
        )
    )
    with _client(service) as client:
        response = client.get("/api/v1/mcp/tools")

    assert response.status_code == 200
    body = response.json()
    assert body["bindable"] is False
    assert body["capability_error"] == (
        "Tool calling is unverified; enable catalog validation"
    )


def test_call_tool_forwards_arguments() -> None:
    service = FakeMCPService()
    with _client(service) as client:
        response = client.post(
            "/api/v1/mcp/tools/call",
            json={
                "server": "research",
                "tool": "research.fetch_url",
                "arguments": {"url": "https://example.com"},
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["qualified_name"] == "research.fetch_url"
    assert body["is_error"] is False
    assert body["text"] == "fetched"
    assert service.call_kwargs == {
        "tool": "research.fetch_url",
        "arguments": {"url": "https://example.com"},
        "server": "research",
    }


def test_call_tool_maps_tool_errors_to_envelope() -> None:
    service = FakeMCPService(
        error=MCPToolNotFoundError(
            "MCP tool not found.",
            details={"tool": "research.nope"},
        )
    )
    with _client(service) as client:
        response = client.post(
            "/api/v1/mcp/tools/call",
            json={"tool": "research.nope", "arguments": {}},
        )

    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "mcp_tool_not_found"
    assert body["error"]["details"]["tool"] == "research.nope"


def test_disabled_mcp_returns_503() -> None:
    service = FakeMCPService(
        error=MCPDisabledError("MCP is disabled."),
        enabled=False,
    )
    with _client(service, settings=_settings(mcp_enabled=False)) as client:
        response = client.get("/api/v1/mcp/tools")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "mcp_disabled"


def test_call_tool_request_rejects_extra_fields() -> None:
    with _client(FakeMCPService()) as client:
        response = client.post(
            "/api/v1/mcp/tools/call",
            json={"tool": "research.fetch_url", "unexpected": True},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_error"


def test_tool_result_error_content_is_serialized() -> None:
    service = FakeMCPService(
        result=MCPToolResult(
            server="research",
            tool="fetch_url",
            qualified_name="research.fetch_url",
            is_error=True,
            text="Only http(s) URLs are supported.",
            structured=None,
            latency_ms=2.0,
        )
    )
    with _client(service) as client:
        response = client.post(
            "/api/v1/mcp/tools/call",
            json={"tool": "research.fetch_url", "arguments": {"url": "file:///x"}},
        )

    assert response.status_code == 200
    assert response.json()["is_error"] is True


def test_server_failure_is_reported_as_status_not_raised() -> None:
    service = FakeMCPService(
        listing=FakeMCPService().listing,
    )
    service.listing.servers.append(
        MCPServerStatus(
            name="broken",
            description="Broken server",
            enabled=True,
            connected=False,
            error="server exited",
        )
    )
    with _client(service) as client:
        response = client.get("/api/v1/mcp/servers")

    assert response.status_code == 200
    broken = next(
        server for server in response.json()["servers"] if server["name"] == "broken"
    )
    assert broken["connected"] is False
    assert broken["error"] == "server exited"
