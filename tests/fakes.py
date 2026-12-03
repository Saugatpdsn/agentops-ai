"""Small test doubles. No network calls and no real API credits are used."""

from __future__ import annotations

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

    async def chat(self, **kwargs: Any) -> LLMResult:
        self.chat_kwargs = kwargs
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
