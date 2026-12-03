"""Phase 3 MCP domain types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MCPServerConfig:
    """A stdio MCP server launched by the backend."""

    name: str
    description: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None


@dataclass(frozen=True)
class MCPToolDescriptor:
    """A tool discovered from an MCP server at runtime."""

    server: str
    name: str
    qualified_name: str
    description: str | None
    input_schema: dict[str, Any]
    output_schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class MCPServerStatus:
    """Connection status for one configured MCP server."""

    name: str
    description: str
    enabled: bool
    connected: bool
    tool_count: int = 0
    error: str | None = None


@dataclass(frozen=True)
class MCPToolList:
    """Aggregated tools and server statuses from a discovery pass."""

    tools: list[MCPToolDescriptor]
    servers: list[MCPServerStatus]
    discovered_at: str


@dataclass(frozen=True)
class MCPToolResult:
    """Normalized result of an MCP tool call."""

    server: str
    tool: str
    qualified_name: str
    is_error: bool
    text: str
    structured: Any | None
    latency_ms: float


@dataclass(frozen=True)
class MCPBindability:
    """Whether the configured agent model can bind MCP tools."""

    agent_model: str | None
    tool_calling: bool | None
    capability_source: str
    bindable: bool
    error: str | None = None
