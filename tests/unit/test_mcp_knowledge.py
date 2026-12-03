"""Unit tests for the knowledge MCP server's HTTP adapter.

The MCP transport is not started here; these tests verify that API failures are
mapped to actionable MCP tool errors instead of leaking generic exceptions.
"""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from mcp.server.mcpserver.exceptions import ToolError

from app.mcp.servers import knowledge_server

BASE_URL = "http://knowledge.test"
DOCUMENTS_URL = f"{BASE_URL}/api/v1/knowledge/documents"


@pytest.fixture(autouse=True)
def _stable_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(knowledge_server, "BASE_URL", BASE_URL)
    monkeypatch.setattr(knowledge_server, "API_PREFIX", "/api/v1")


@respx.mock
async def test_api_error_envelope_is_surfaced() -> None:
    route = respx.get(DOCUMENTS_URL).mock(
        return_value=httpx.Response(
            503,
            json={"error": {"code": "knowledge_base_unavailable", "message": "index is down"}},
        )
    )

    with pytest.raises(ToolError, match="index is down"):
        await knowledge_server._request("GET", "/knowledge/documents")

    assert route.called


@respx.mock
async def test_transport_error_is_surfaced() -> None:
    respx.get(DOCUMENTS_URL).mock(side_effect=httpx.ConnectError("connection refused"))

    with pytest.raises(ToolError, match="Knowledge API request failed: ConnectError"):
        await knowledge_server._request("GET", "/knowledge/documents")


@respx.mock
async def test_non_json_success_is_rejected() -> None:
    respx.get(DOCUMENTS_URL).mock(return_value=httpx.Response(200, text="not json"))

    with pytest.raises(ToolError, match="non-JSON"):
        await knowledge_server._request("GET", "/knowledge/documents")


@respx.mock
async def test_non_object_json_is_rejected() -> None:
    respx.get(DOCUMENTS_URL).mock(return_value=httpx.Response(200, json=["unexpected"]))

    with pytest.raises(ToolError, match="unexpected response shape"):
        await knowledge_server._request("GET", "/knowledge/documents")


@respx.mock
async def test_search_posts_expected_body() -> None:
    route = respx.post(f"{BASE_URL}/api/v1/knowledge/search").mock(
        return_value=httpx.Response(200, json={"results": [], "count": 0})
    )

    payload = await knowledge_server._request(
        "POST",
        "/knowledge/search",
        json_body={"query": "refunds", "top_k": 2},
    )

    assert payload == {"results": [], "count": 0}
    request = route.calls[0].request
    assert json.loads(request.content) == {"query": "refunds", "top_k": 2}
