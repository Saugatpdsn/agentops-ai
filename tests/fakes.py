"""Small test doubles. No network calls and no real API credits are used."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from app.core.errors import CatalogUnavailableError
from app.llm.catalog import CatalogModel
from app.llm.types import (
    CatalogStatus,
    LLMResult,
    ModelCapabilities,
    ModelDescriptor,
    ModelListDescription,
    ModelRole,
    StreamEvent,
    TokenUsage,
)
from app.mcp.types import (
    MCPBindability,
    MCPServerConfig,
    MCPServerStatus,
    MCPToolDescriptor,
    MCPToolList,
    MCPToolResult,
)


class FakeMessage:
    def __init__(
        self,
        text: str = "Hello from the model.",
        *,
        usage: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.content = text
        self.usage_metadata = usage if usage is not None else {
            "input_tokens": 10,
            "output_tokens": 4,
            "total_tokens": 14,
            "input_token_details": {"cached_tokens": 2},
        }
        self.response_metadata = metadata if metadata is not None else {
            "cost": 0.0005,
            "provider": "TestProvider",
            "model_name": "test/actual-model",
        }
        self.additional_kwargs: dict[str, Any] = {}


class FakeChunk(FakeMessage):
    pass


class FakeEmbeddings:
    """Deterministic hashing embeddings for offline tests."""

    model_name = "test/hash-64"
    dimension = 64

    def __init__(self) -> None:
        self.document_calls = 0
        self.query_calls = 0
        self.closed = False

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            vector[bucket] += 1.0
        norm = sum(value * value for value in vector) ** 0.5
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._embed(text)

    async def aclose(self) -> None:
        self.closed = True


class ProviderFailure(Exception):
    def __init__(
        self,
        message: str = "provider failed",
        *,
        status_code: int = 500,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers or {}
        self.body = message


class FakeModel:
    def __init__(
        self,
        *,
        message: FakeMessage | None = None,
        chunks: list[Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.message = message or FakeMessage()
        self.chunks = chunks or []
        self.error = error
        self.calls = 0
        self.last_config: Any = None

    async def ainvoke(self, messages: list[Any], config: Any = None) -> FakeMessage:
        self.calls += 1
        self.last_config = config
        if self.error is not None:
            raise self.error
        return self.message

    async def astream(self, messages: list[Any], config: Any = None):
        self.calls += 1
        self.last_config = config
        for chunk in self.chunks:
            if isinstance(chunk, BaseException):
                raise chunk
            yield chunk

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> tuple[str, list[Any], dict[str, Any]]:
        return ("bound", tools, kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        return FakeStructuredRunnable(self.message)


class FakeStructuredRunnable:
    def __init__(self, message: FakeMessage) -> None:
        self.message = message
        self.calls = 0
        self.error: BaseException | None = None

    async def ainvoke(self, messages: list[Any], config: Any = None) -> dict[str, Any]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return {"raw": self.message, "parsed": {"status": "ok"}, "parsing_error": None}


class FakeCatalog:
    """Duck-typed stand-in for ``ModelCatalog``."""

    def __init__(
        self,
        *,
        capabilities: ModelCapabilities | None = None,
        model: CatalogModel | None = None,
        error: str | None = None,
        has_cache: bool = True,
    ) -> None:
        self._capabilities = capabilities or ModelCapabilities(
            tool_calling=True,
            structured_output=True,
            json_mode=True,
            source="catalog",
        )
        self._model = model or CatalogModel(
            id="test/primary",
            name="Test Model",
            context_length=128000,
            supported_parameters=["tools", "structured_outputs", "response_format"],
        )
        self.last_error = error
        self.has_cache = has_cache
        self.ping_calls = 0
        self.get_calls = 0

    async def ping(self, *, refresh: bool = False) -> bool:
        self.ping_calls += 1
        if self.last_error:
            raise CatalogUnavailableError(self.last_error)
        return True

    async def get_model(self, model_id: str, *, refresh: bool = False) -> CatalogModel | None:
        self.get_calls += 1
        if self.last_error:
            return None
        return self._model if self._model.id == model_id else None

    def capabilities_for_model(self, model: CatalogModel) -> ModelCapabilities:
        return self._capabilities

    async def capabilities(
        self, model_id: str, *, refresh: bool = False
    ) -> ModelCapabilities:
        return self._capabilities

    async def aclose(self) -> None:
        return None


def make_result(
    *,
    text: str = "Hello from the model.",
    role: ModelRole = ModelRole.AGENT,
    requested_model: str = "test/primary",
    model: str = "test/actual-model",
    fallback_used: bool = False,
    fallback_reason: str | None = None,
) -> LLMResult:
    return LLMResult(
        text=text,
        requested_model=requested_model,
        model=model,
        provider="TestProvider",
        role=role,
        usage=TokenUsage(
            input_tokens=10,
            output_tokens=4,
            total_tokens=14,
            cached_tokens=2,
            cost_credits=0.0005,
            cost_source="provider_reported",
        ),
        latency_ms=12.5,
        finish_reason="stop",
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        generation_id="gen-test",
        request_id="req-test",
    )


class FakeLLMService:
    def __init__(
        self,
        *,
        result: LLMResult | None = None,
        error: BaseException | None = None,
        events: list[StreamEvent] | None = None,
    ) -> None:
        self.result = result or make_result()
        self.error = error
        self.events = events
        self.chat_kwargs: dict[str, Any] | None = None
        self.ready_role: ModelRole | None = None

    def assert_ready(self, role: ModelRole) -> None:
        self.ready_role = role

    async def chat(
        self,
        role: ModelRole | None = None,
        message: str | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        self.chat_kwargs = {"role": role, "message": message, **kwargs}
        if self.error is not None:
            raise self.error
        return self.result

    async def stream(self, **kwargs: Any):
        if self.events is not None:
            for event in self.events:
                yield event
            return
        yield StreamEvent(type="token", text="Hello")
        yield StreamEvent(type="token", text=" world")
        yield StreamEvent(type="done", result=self.result)


class FakeRegistry:
    def __init__(self, description: ModelListDescription | None = None) -> None:
        self.description = description or ModelListDescription(
            configured=True,
            models=[
                ModelDescriptor(
                    role="agent",
                    env_var="OPENROUTER_MODEL",
                    model_id="test/primary",
                    configured=True,
                    capabilities=ModelCapabilities(
                        tool_calling=True,
                        structured_output=True,
                        json_mode=True,
                        source="catalog",
                    ),
                    catalog_name="Test Model",
                    context_length=128000,
                )
            ],
            catalog=CatalogStatus(
                enabled=True,
                reachable=True,
                stale=False,
                url="https://openrouter.ai/api/v1/models",
            ),
        )
        self.refresh_seen: bool | None = None

    async def describe_models(self, *, refresh: bool = False) -> ModelListDescription:
        self.refresh_seen = refresh
        return self.description


def make_tool_listing() -> MCPToolList:
    return MCPToolList(
        tools=[
            MCPToolDescriptor(
                server="knowledge",
                name="search_documents",
                qualified_name="knowledge.search_documents",
                description="Semantically search ingested documents.",
                input_schema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            ),
            MCPToolDescriptor(
                server="research",
                name="fetch_url",
                qualified_name="research.fetch_url",
                description="Fetch a public URL.",
                input_schema={
                    "type": "object",
                    "properties": {"url": {"type": "string"}},
                    "required": ["url"],
                },
            ),
        ],
        servers=[
            MCPServerStatus(
                name="knowledge",
                description="Local knowledge-base search and document lookup",
                enabled=True,
                connected=True,
                tool_count=1,
            ),
            MCPServerStatus(
                name="research",
                description="External URL retrieval with source attribution",
                enabled=True,
                connected=True,
                tool_count=1,
            ),
        ],
        discovered_at="2026-01-01T00:00:00+00:00",
    )


def make_bindability(
    *,
    bindable: bool = True,
    tool_calling: bool | None = True,
    source: str = "catalog",
    error: str | None = None,
) -> MCPBindability:
    return MCPBindability(
        agent_model="test/primary",
        tool_calling=tool_calling,
        capability_source=source,
        bindable=bindable,
        error=error,
    )


class FakeMCPService:
    """Duck-typed stand-in for ``MCPClientService``."""

    def __init__(
        self,
        *,
        listing: MCPToolList | None = None,
        bindability: MCPBindability | None = None,
        result: MCPToolResult | None = None,
        error: BaseException | None = None,
        enabled: bool = True,
        servers: list[MCPServerConfig] | None = None,
    ) -> None:
        self.listing = listing or make_tool_listing()
        self.bindability_result = bindability or make_bindability()
        self.result = result or MCPToolResult(
            server="research",
            tool="fetch_url",
            qualified_name="research.fetch_url",
            is_error=False,
            text="fetched",
            structured=None,
            latency_ms=1.5,
        )
        self.error = error
        self._enabled = enabled
        self._servers = servers or [
            MCPServerConfig(name="knowledge", description="Knowledge", command="python"),
            MCPServerConfig(name="research", description="Research", command="python"),
        ]
        self.list_calls = 0
        self.refresh_seen: bool | None = None
        self.call_kwargs: dict[str, Any] | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def servers(self) -> list[MCPServerConfig]:
        return list(self._servers)

    async def list_tools(self, *, refresh: bool = False) -> MCPToolList:
        self.list_calls += 1
        self.refresh_seen = refresh
        if self.error is not None:
            raise self.error
        return self.listing

    async def bindability(self) -> MCPBindability:
        if self.error is not None:
            raise self.error
        return self.bindability_result

    async def call_tool(
        self,
        tool: str,
        arguments: dict[str, Any] | None = None,
        *,
        server: str | None = None,
    ) -> MCPToolResult:
        self.call_kwargs = {"tool": tool, "arguments": arguments, "server": server}
        if self.error is not None:
            raise self.error
        return self.result
