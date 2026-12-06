"""MCP client service: launch local stdio servers and call their tools."""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from mcp import Client, StdioServerParameters

from app.core.config import Settings
from app.core.errors import (
    AppError,
    InvalidRequestError,
    MCPDisabledError,
    MCPServerError,
    MCPTimeoutError,
    MCPToolCallError,
    MCPToolNotFoundError,
    sanitize_provider_message,
)
from app.core.logging import get_logger
from app.llm.registry import ModelRegistry
from app.mcp.types import (
    MCPBindability,
    MCPServerConfig,
    MCPServerStatus,
    MCPToolDescriptor,
    MCPToolList,
    MCPToolResult,
)
from app.observability.service import ObservabilityService

logger = get_logger(__name__)


class MCPClientService:
    """Discover and invoke tools exposed by configured MCP servers.

    Connections are opened per operation so a crashed or hung server cannot
    poison later requests. A short-lived tool cache avoids spawning every
    configured server on each API read.
    """

    def __init__(
        self,
        settings: Settings,
        registry: ModelRegistry,
        *,
        servers: list[MCPServerConfig] | None = None,
        observability: ObservabilityService | None = None,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._servers = list(servers) if servers is not None else self._default_servers()
        self._cache: MCPToolList | None = None
        self._cache_at = 0.0
        self._lock = asyncio.Lock()
        self._observability = observability or ObservabilityService(settings, enabled=False)

    @property
    def enabled(self) -> bool:
        return self._settings.mcp_enabled

    @property
    def servers(self) -> list[MCPServerConfig]:
        return list(self._servers)

    def _default_servers(self) -> list[MCPServerConfig]:
        env = self._server_env()
        servers: list[MCPServerConfig] = []
        if self._settings.mcp_knowledge_enabled:
            servers.append(
                MCPServerConfig(
                    name="knowledge",
                    description="Local knowledge-base search and document lookup",
                    command=sys.executable,
                    args=["-m", "app.mcp.servers.knowledge_server"],
                    env=env,
                )
            )
        if self._settings.mcp_research_enabled:
            servers.append(
                MCPServerConfig(
                    name="research",
                    description="External URL retrieval with source attribution",
                    command=sys.executable,
                    args=["-m", "app.mcp.servers.research_server"],
                    env=env,
                )
            )
        return servers

    def _server_env(self) -> dict[str, str]:
        return {
            "AGENTOPS_API_BASE_URL": self._settings.mcp_server_api_base_url,
            "AGENTOPS_API_PREFIX": self._settings.mcp_server_api_prefix,
            "AGENTOPS_API_KEY": (
                self._settings.api_key.get_secret_value()
                if self._settings.api_key is not None
                else ""
            ),
            "AGENTOPS_API_KEY_HEADER": self._settings.api_key_header,
            "MCP_HTTP_TIMEOUT_SECONDS": str(self._settings.mcp_server_http_timeout_seconds),
            "MCP_RESEARCH_TIMEOUT_SECONDS": str(self._settings.mcp_research_timeout_seconds),
            "MCP_RESEARCH_MAX_BYTES": str(self._settings.mcp_research_max_bytes),
            "MCP_RESEARCH_MAX_CHARS": str(self._settings.mcp_research_max_chars),
            "MCP_RESEARCH_ALLOW_PRIVATE_HOSTS": (
                "true" if self._settings.mcp_research_allow_private_hosts else "false"
            ),
            "MCP_RESEARCH_USER_AGENT": self._settings.mcp_research_user_agent,
        }

    def _params(self, config: MCPServerConfig) -> StdioServerParameters:
        return StdioServerParameters(
            command=config.command,
            args=list(config.args),
            env=dict(config.env) if config.env else None,
            cwd=config.cwd,
        )

    def _assert_enabled(self) -> None:
        if not self.enabled:
            raise MCPDisabledError(
                "MCP is disabled. Set MCP_ENABLED=true to enable tool servers."
            )

    async def _with_client(
        self,
        config: MCPServerConfig,
        action: Callable[[Client], Awaitable[Any]],
    ) -> Any:
        timeout = (
            self._settings.mcp_connect_timeout_seconds
            + self._settings.mcp_tool_timeout_seconds
        )
        try:
            async with asyncio.timeout(timeout):
                async with Client(
                    self._params(config),
                    read_timeout_seconds=self._settings.mcp_tool_timeout_seconds,
                ) as client:
                    return await action(client)
        except TimeoutError as exc:
            logger.error(
                "mcp_server_timeout",
                extra={"server": config.name, "timeout_seconds": timeout},
            )
            raise MCPTimeoutError(
                f"MCP server '{config.name}' timed out.",
                details={"server": config.name, "timeout_seconds": timeout},
            ) from exc
        except AppError:
            raise
        except Exception as exc:
            message = sanitize_provider_message(exc)
            logger.error(
                "mcp_server_failed",
                extra={
                    "server": config.name,
                    "error": type(exc).__name__,
                },
            )
            raise MCPServerError(
                f"MCP server '{config.name}' failed: {message}",
                details={"server": config.name, "error": type(exc).__name__},
            ) from exc

    async def list_tools(self, *, refresh: bool = False) -> MCPToolList:
        """Discover tools from every configured server, with a short cache."""

        self._assert_enabled()
        with self._observability.span(
            "mcp.list_tools",
            attributes={
                "mcp.server_count": len(self._servers),
                "mcp.refresh": refresh,
            },
        ) as span:
            async with self._lock:
                now = time.monotonic()
                ttl = self._settings.mcp_tool_cache_seconds
                if not refresh and self._cache is not None and now - self._cache_at < ttl:
                    span.set_attribute("mcp.cache_hit", True)
                    return self._cache

                span.set_attribute("mcp.cache_hit", False)
                outcomes = await asyncio.gather(
                    *(self._discover_server(config) for config in self._servers),
                    return_exceptions=True,
                )
                tools: list[MCPToolDescriptor] = []
                statuses: list[MCPServerStatus] = []
                for config, outcome in zip(self._servers, outcomes, strict=True):
                    if isinstance(outcome, BaseException):
                        statuses.append(
                            MCPServerStatus(
                                name=config.name,
                                description=config.description,
                                enabled=True,
                                connected=False,
                                error=sanitize_provider_message(outcome),
                            )
                        )
                        continue
                    status, discovered = outcome
                    statuses.append(status)
                    tools.extend(discovered)

                tools.sort(key=lambda tool: (tool.server, tool.name))
                result = MCPToolList(
                    tools=tools,
                    servers=statuses,
                    discovered_at=datetime.now(UTC).isoformat(),
                )
                self._cache = result
                self._cache_at = now
                connected = sum(1 for status in statuses if status.connected)
                span.set_attribute("mcp.connected_servers", connected)
                span.set_attribute("mcp.tool_count", len(tools))
                logger.info(
                    "mcp_tools_discovered",
                    extra={
                        "servers": len(statuses),
                        "connected": connected,
                        "tools": len(tools),
                    },
                )
                return result

    async def _discover_server(
        self,
        config: MCPServerConfig,
    ) -> tuple[MCPServerStatus, list[MCPToolDescriptor]]:
        try:
            listing = await self._with_client(config, lambda client: client.list_tools())
        except AppError as exc:
            return (
                MCPServerStatus(
                    name=config.name,
                    description=config.description,
                    enabled=True,
                    connected=False,
                    error=exc.message,
                ),
                [],
            )
        except Exception as exc:  # pragma: no cover - defensive guard
            return (
                MCPServerStatus(
                    name=config.name,
                    description=config.description,
                    enabled=True,
                    connected=False,
                    error=sanitize_provider_message(exc),
                ),
                [],
            )

        discovered = [
            MCPToolDescriptor(
                server=config.name,
                name=tool.name,
                qualified_name=f"{config.name}.{tool.name}",
                description=tool.description,
                input_schema=dict(tool.input_schema or {}),
                output_schema=(
                    dict(tool.output_schema) if tool.output_schema is not None else None
                ),
            )
            for tool in listing.tools
        ]
        return (
            MCPServerStatus(
                name=config.name,
                description=config.description,
                enabled=True,
                connected=True,
                tool_count=len(discovered),
            ),
            discovered,
        )

    async def call_tool(
        self,
        tool: str,
        arguments: dict[str, Any] | None = None,
        *,
        server: str | None = None,
    ) -> MCPToolResult:
        """Resolve a tool and invoke it on its MCP server."""

        self._assert_enabled()
        config, tool_name = await self._resolve_tool(tool, server)
        started = time.perf_counter()
        with self._observability.span(
            "mcp.tool.call",
            kind="tool",
            attributes={
                "mcp.server": config.name,
                "mcp.tool": tool_name,
                "mcp.tool.qualified_name": f"{config.name}.{tool_name}",
            },
            input={"arguments": arguments or {}} if self._observability.capture_content else None,
            metadata={"server": config.name, "tool": tool_name},
        ) as span:
            try:
                response = await self._with_client(
                    config,
                    lambda client: client.call_tool(tool_name, arguments or {}),
                )
            except asyncio.CancelledError:
                raise
            except MCPServerError as exc:
                mapped = MCPToolCallError(
                    f"MCP tool '{config.name}.{tool_name}' failed: {exc.message}",
                    details={"server": config.name, "tool": tool_name},
                )
                span.record_error(mapped)
                span.set_status(False, mapped.message)
                self._observability.record_tool(
                    server=config.name,
                    tool=tool_name,
                    is_error=True,
                    latency_ms=(time.perf_counter() - started) * 1000,
                )
                raise mapped from exc
            except Exception as exc:
                span.record_error(exc)
                span.set_status(False, str(exc))
                self._observability.record_tool(
                    server=config.name,
                    tool=tool_name,
                    is_error=True,
                    latency_ms=(time.perf_counter() - started) * 1000,
                )
                raise

            text = "\n".join(
                block.text
                for block in response.content
                if getattr(block, "type", None) == "text" and getattr(block, "text", None)
            )
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            is_error = bool(response.is_error)
            span.set_attribute("mcp.is_error", is_error)
            span.set_attribute("mcp.latency_ms", latency_ms)
            span.set_output(text)
            span.set_status(not is_error)
            self._observability.record_tool(
                server=config.name,
                tool=tool_name,
                is_error=is_error,
                latency_ms=latency_ms,
            )
            logger.info(
                "mcp_tool_called",
                extra={
                    "server": config.name,
                    "tool": tool_name,
                    "is_error": is_error,
                    "latency_ms": latency_ms,
                },
            )
            return MCPToolResult(
                server=config.name,
                tool=tool_name,
                qualified_name=f"{config.name}.{tool_name}",
                is_error=is_error,
                text=text,
                structured=response.structured_content,
                latency_ms=latency_ms,
            )

    async def _resolve_tool(
        self,
        tool: str,
        server: str | None,
    ) -> tuple[MCPServerConfig, str]:
        clean_tool = tool.strip()
        if not clean_tool:
            raise InvalidRequestError("Tool name must not be empty.")

        if server:
            config = next((item for item in self._servers if item.name == server), None)
            if config is None:
                raise MCPToolNotFoundError(
                    "MCP server not found.",
                    details={"server": server, "configured": [s.name for s in self._servers]},
                )
            prefix = f"{server}."
            tool_name = clean_tool[len(prefix) :] if clean_tool.startswith(prefix) else clean_tool
            if not tool_name:
                raise InvalidRequestError("Tool name must not be empty.")
            return config, tool_name

        listing = await self.list_tools()
        matches = [item for item in listing.tools if item.qualified_name == clean_tool]
        if not matches:
            matches = [item for item in listing.tools if item.name == clean_tool]
        if not matches:
            raise MCPToolNotFoundError(
                "MCP tool not found.",
                details={
                    "tool": clean_tool,
                    "available": [item.qualified_name for item in listing.tools],
                },
            )
        if len(matches) > 1:
            raise InvalidRequestError(
                "MCP tool name is ambiguous. Use a qualified name such as 'server.tool'.",
                details={"tool": clean_tool, "matches": [m.qualified_name for m in matches]},
            )
        chosen = matches[0]
        config = next(item for item in self._servers if item.name == chosen.server)
        return config, chosen.name

    async def bindability(self) -> MCPBindability:
        """Report whether the configured agent model may bind these tools."""

        if not self.enabled:
            return MCPBindability(
                agent_model=None,
                tool_calling=None,
                capability_source="unverified",
                bindable=False,
                error="MCP is disabled",
            )
        model = self._settings.agent_model
        if not model or not self._settings.has_openrouter_api_key:
            return MCPBindability(
                agent_model=model,
                tool_calling=None,
                capability_source="unverified",
                bindable=False,
                error="OPENROUTER_API_KEY and OPENROUTER_MODEL are required to bind tools",
            )
        try:
            capabilities = await self._registry.capabilities(model)
        except Exception as exc:
            return MCPBindability(
                agent_model=model,
                tool_calling=None,
                capability_source="unverified",
                bindable=False,
                error=sanitize_provider_message(exc),
            )

        error = None
        if capabilities.source != "catalog":
            error = "Tool calling is unverified; enable catalog validation"
        elif capabilities.tool_calling is not True:
            error = "The configured agent model does not advertise tool calling"
        bindable = capabilities.source == "catalog" and capabilities.tool_calling is True
        return MCPBindability(
            agent_model=model,
            tool_calling=capabilities.tool_calling,
            capability_source=capabilities.source,
            bindable=bindable,
            error=error,
        )
