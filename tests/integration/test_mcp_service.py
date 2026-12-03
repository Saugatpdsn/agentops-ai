"""Integration tests for the real MCP stdio client and bundled servers.

The servers are launched as local subprocesses. Discovery and the rejected-URL
tool call do not touch the network.
"""

from __future__ import annotations

import pytest
from tests.fakes import FakeCatalog

from app.core.config import Settings
from app.core.errors import MCPDisabledError, MCPToolNotFoundError
from app.llm.types import ModelCapabilities
from app.mcp.client import MCPClientService


def _settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "environment": "test",
        "openrouter_api_key": "test-key",
        "openrouter_model": "test/primary",
        "openrouter_validate_models": False,
        "rag_enabled": False,
        "mcp_tool_cache_seconds": 0,
        "mcp_connect_timeout_seconds": 15,
        "mcp_tool_timeout_seconds": 15,
    }
    values.update(overrides)
    return Settings(**values)


def _service(**overrides) -> MCPClientService:
    return MCPClientService(_settings(**overrides), FakeCatalog())


async def test_discovers_bundled_servers_and_tools() -> None:
    listing = await _service().list_tools()

    assert [status.name for status in listing.servers] == ["knowledge", "research"]
    assert all(status.connected for status in listing.servers)
    assert all(status.error is None for status in listing.servers)
    counts = {status.name: status.tool_count for status in listing.servers}
    assert counts == {"knowledge": 4, "research": 2}

    names = {tool.qualified_name for tool in listing.tools}
    assert {
        "knowledge.search_documents",
        "knowledge.get_document",
        "knowledge.list_documents",
        "knowledge.knowledge_stats",
        "research.fetch_url",
        "research.fetch_urls",
    } <= names
    search = next(
        tool for tool in listing.tools if tool.qualified_name == "knowledge.search_documents"
    )
    assert search.input_schema["required"] == ["query"]


async def test_tool_listing_is_cached_until_refresh() -> None:
    service = MCPClientService(
        _settings(mcp_tool_cache_seconds=300),
        FakeCatalog(),
    )

    first = await service.list_tools()
    second = await service.list_tools()
    refreshed = await service.list_tools(refresh=True)

    assert first == second
    assert refreshed.discovered_at
    assert {tool.qualified_name for tool in refreshed.tools} == {
        tool.qualified_name for tool in first.tools
    }


async def test_calls_real_tool_and_surfaces_tool_error() -> None:
    result = await _service().call_tool(
        "research.fetch_url",
        {"url": "file:///etc/passwd"},
        server="research",
    )

    assert result.qualified_name == "research.fetch_url"
    assert result.is_error is True
    assert "http" in result.text.lower()
    assert result.latency_ms >= 0


async def test_unknown_tool_raises_not_found() -> None:
    with pytest.raises(MCPToolNotFoundError):
        await _service().call_tool("research.does_not_exist")


async def test_disabled_service_refuses_discovery_and_calls() -> None:
    service = _service(mcp_enabled=False)

    with pytest.raises(MCPDisabledError):
        await service.list_tools()

    with pytest.raises(MCPDisabledError):
        await service.call_tool("research.fetch_url", {"url": "http://8.8.8.8/"})


async def test_server_enable_flags_shape_default_servers() -> None:
    service = _service(mcp_knowledge_enabled=False, mcp_research_enabled=True)

    assert [server.name for server in service.servers] == ["research"]

    service = _service(mcp_knowledge_enabled=True, mcp_research_enabled=False)

    assert [server.name for server in service.servers] == ["knowledge"]


async def test_bindability_requires_configured_model_and_key() -> None:
    service = MCPClientService(
        _settings(openrouter_api_key=None, openrouter_model=None),
        FakeCatalog(),
    )

    bindability = await service.bindability()

    assert bindability.bindable is False
    assert "OPENROUTER_API_KEY" in (bindability.error or "")


async def test_bindability_accepts_catalog_verified_tool_calling() -> None:
    bindability = await _service().bindability()

    assert bindability.bindable is True
    assert bindability.tool_calling is True
    assert bindability.capability_source == "catalog"


async def test_bindability_rejects_model_without_tool_calling() -> None:
    service = MCPClientService(
        _settings(),
        FakeCatalog(
            capabilities=ModelCapabilities(
                tool_calling=False,
                structured_output=False,
                json_mode=False,
                source="catalog",
            )
        ),
    )

    bindability = await service.bindability()

    assert bindability.bindable is False
    assert bindability.tool_calling is False
    assert "does not advertise tool calling" in (bindability.error or "")


async def test_bindability_rejects_unverified_capabilities() -> None:
    service = MCPClientService(
        _settings(),
        FakeCatalog(
            capabilities=ModelCapabilities(
                tool_calling=True,
                structured_output=None,
                json_mode=None,
                source="unverified",
            )
        ),
    )

    bindability = await service.bindability()

    assert bindability.bindable is False
    assert "unverified" in (bindability.error or "").lower()
