from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from tests.fakes import (
    FakeCatalog,
    FakeChunk,
    FakeMessage,
    FakeModel,
    ProviderFailure,
    make_result,
)

from app.core.config import Settings
from app.core.errors import (
    ModelCapabilityError,
    OpenRouterAuthenticationError,
    OpenRouterNotConfiguredError,
)
from app.llm.registry import ModelRegistry
from app.llm.service import OpenRouterLLMService
from app.llm.types import ModelCapabilities, ModelRole


def _settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "openrouter_api_key": "test-key",
        "openrouter_model": "test/primary",
        "openrouter_fallback_model": "test/fallback",
        "openrouter_validate_models": False,
        "openrouter_max_retries": 0,
    }
    values.update(overrides)
    return Settings(**values)


def _service(
    settings: Settings,
    models: dict[str, FakeModel],
    catalog: FakeCatalog | None = None,
) -> OpenRouterLLMService:
    catalog = catalog or FakeCatalog()
    registry = ModelRegistry(settings, catalog)

    def factory(spec, temperature, max_tokens):
        return models[spec.model_id]

    return OpenRouterLLMService(settings, registry, catalog, model_factory=factory)


async def test_chat_records_usage_cost_model_and_latency() -> None:
    primary = FakeModel(
        message=FakeMessage(
            "The answer.",
            usage={
                "input_tokens": 100,
                "output_tokens": 25,
                "total_tokens": 125,
                "input_token_details": {"cached_tokens": 40},
            },
            metadata={
                "cost": 0.00123,
                "provider": "TestProvider",
                "model_name": "test/actual-model",
            },
        )
    )
    service = _service(_settings(), {"test/primary": primary, "test/fallback": FakeModel()})

    result = await service.chat(ModelRole.AGENT, "Question?")

    assert result.text == "The answer."
    assert result.requested_model == "test/primary"
    assert result.model == "test/actual-model"
    assert result.provider == "TestProvider"
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 25
    assert result.usage.total_tokens == 125
    assert result.usage.cached_tokens == 40
    assert result.usage.cost_credits == 0.00123
    assert result.usage.cost_source == "provider_reported"
    assert result.latency_ms >= 0
    assert result.fallback_used is False
    assert primary.calls == 1


async def test_chat_falls_back_on_rate_limit_and_records_it() -> None:
    primary = FakeModel(
        error=ProviderFailure("rate limited", status_code=429, headers={"retry-after": "1"})
    )
    fallback = FakeModel(message=FakeMessage("Fallback answer."))
    service = _service(_settings(), {"test/primary": primary, "test/fallback": fallback})

    result = await service.chat(ModelRole.AGENT, "Question?")

    assert result.text == "Fallback answer."
    assert result.requested_model == "test/primary"
    assert result.fallback_used is True
    assert result.fallback_reason == "openrouter_rate_limited"
    assert primary.calls == 1
    assert fallback.calls == 1


async def test_auth_error_does_not_fall_back() -> None:
    primary = FakeModel(error=ProviderFailure("invalid api key", status_code=401))
    fallback = FakeModel(message=FakeMessage("Should not be used."))
    service = _service(_settings(), {"test/primary": primary, "test/fallback": fallback})

    with pytest.raises(OpenRouterAuthenticationError):
        await service.chat(ModelRole.AGENT, "Question?")

    assert primary.calls == 1
    assert fallback.calls == 0


async def test_missing_api_key_fails_before_provider_call() -> None:
    service = _service(
        _settings(openrouter_api_key=None),
        {"test/primary": FakeModel()},
    )

    with pytest.raises(OpenRouterNotConfiguredError):
        await service.chat(ModelRole.AGENT, "Question?")


async def test_missing_model_fails_before_provider_call() -> None:
    service = _service(
        _settings(openrouter_model=None, openrouter_fallback_model=None),
        {"test/primary": FakeModel()},
    )

    with pytest.raises(OpenRouterNotConfiguredError):
        await service.chat(ModelRole.AGENT, "Question?")


async def test_stream_emits_tokens_then_usage() -> None:
    primary = FakeModel(
        chunks=[
            FakeChunk("Hel", usage=None, metadata={}),
            FakeChunk("lo", usage=None, metadata={}),
            FakeChunk(
                "",
                usage={"input_tokens": 8, "output_tokens": 2, "total_tokens": 10},
                metadata={
                    "cost": 0.0002,
                    "provider": "TestProvider",
                    "model_name": "test/actual-model",
                    "finish_reason": "stop",
                },
            ),
        ]
    )
    service = _service(_settings(), {"test/primary": primary, "test/fallback": FakeModel()})

    events = [event async for event in service.stream(ModelRole.AGENT, "Question?")]

    assert [event.text for event in events if event.type == "token"] == ["Hel", "lo"]
    done = next(event for event in events if event.type == "done")
    assert done.result is not None
    assert done.result.text == "Hello"
    assert done.result.usage.total_tokens == 10
    assert done.result.usage.cost_credits == 0.0002
    assert done.result.finish_reason == "stop"
    assert done.result.fallback_used is False


async def test_stream_falls_back_before_first_token() -> None:
    primary = FakeModel(chunks=[ProviderFailure("rate limited", status_code=429)])
    fallback = FakeModel(chunks=[FakeChunk("Fallback")])
    service = _service(_settings(), {"test/primary": primary, "test/fallback": fallback})

    events = [event async for event in service.stream(ModelRole.AGENT, "Question?")]

    assert [event.text for event in events if event.type == "token"] == ["Fallback"]
    done = next(event for event in events if event.type == "done")
    assert done.result is not None
    assert done.result.fallback_used is True
    assert done.result.fallback_reason == "openrouter_rate_limited"
    assert fallback.calls == 1


async def test_stream_does_not_switch_models_after_tokens() -> None:
    primary = FakeModel(
        chunks=[FakeChunk("partial"), ProviderFailure("upstream failed", status_code=500)]
    )
    fallback = FakeModel(chunks=[FakeChunk("should not be used")])
    service = _service(_settings(), {"test/primary": primary, "test/fallback": fallback})

    events = [event async for event in service.stream(ModelRole.AGENT, "Question?")]

    assert events[-1].type == "error"
    assert events[-1].error is not None
    assert fallback.calls == 0


async def test_structured_output_refuses_unverified_capability() -> None:
    catalog = FakeCatalog(
        capabilities=ModelCapabilities(structured_output=False, source="catalog")
    )
    model = FakeModel()
    service = _service(_settings(openrouter_validate_models=True), {"test/primary": model}, catalog)

    with pytest.raises(ModelCapabilityError):
        await service.structured(
            ModelRole.AGENT,
            schema={"type": "object"},
            message="Return JSON",
            method="json_schema",
        )

    assert model.calls == 0


async def test_structured_output_uses_verified_capability() -> None:
    catalog = FakeCatalog(
        capabilities=ModelCapabilities(structured_output=True, source="catalog")
    )
    model = FakeModel()
    service = _service(_settings(openrouter_validate_models=True), {"test/primary": model}, catalog)

    result = await service.structured(
        ModelRole.AGENT,
        schema={"type": "object"},
        message="Return JSON",
        method="json_schema",
    )

    assert result.value == {"status": "ok"}
    assert result.llm.text == "Hello from the model."


async def test_bind_tools_requires_verified_capability() -> None:
    catalog = FakeCatalog(capabilities=ModelCapabilities(tool_calling=False, source="catalog"))
    model = FakeModel()
    service = _service(_settings(openrouter_validate_models=True), {"test/primary": model}, catalog)

    with pytest.raises(ModelCapabilityError):
        await service.bind_tools(ModelRole.AGENT, tools=[{"name": "search"}])


async def test_bind_tools_returns_runnable_when_supported() -> None:
    catalog = FakeCatalog(capabilities=ModelCapabilities(tool_calling=True, source="catalog"))
    model = FakeModel()
    service = _service(_settings(openrouter_validate_models=True), {"test/primary": model}, catalog)

    bound = await service.bind_tools(ModelRole.AGENT, tools=[{"name": "search"}])

    assert bound[0] == "bound"


async def test_chat_with_tools_parses_langchain_tool_calls() -> None:
    catalog = FakeCatalog(capabilities=ModelCapabilities(tool_calling=True, source="catalog"))
    model = FakeModel(
        bound_message=AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "knowledge__search_documents",
                    "args": {"query": "refunds"},
                    "id": "call-1",
                }
            ],
        )
    )
    service = _service(_settings(openrouter_validate_models=True), {"test/primary": model}, catalog)

    turn = await service.chat_with_tools(
        ModelRole.AGENT,
        [HumanMessage(content="Question?")],
        tools=[{"type": "function", "function": {"name": "knowledge__search_documents"}}],
    )

    assert turn.text == ""
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].id == "call-1"
    assert turn.tool_calls[0].name == "knowledge__search_documents"
    assert turn.tool_calls[0].arguments == {"query": "refunds"}
    assert turn.llm.role is ModelRole.AGENT


async def test_chat_with_tools_parses_raw_openai_tool_calls() -> None:
    catalog = FakeCatalog(capabilities=ModelCapabilities(tool_calling=True, source="catalog"))
    model = FakeModel(
        bound_message=AIMessage(
            content="",
            additional_kwargs={
                "tool_calls": [
                    {
                        "id": "call-raw",
                        "function": {
                            "name": "research__fetch_url",
                            "arguments": '{"url": "https://example.com"}',
                        },
                    }
                ]
            },
        )
    )
    service = _service(_settings(openrouter_validate_models=True), {"test/primary": model}, catalog)

    turn = await service.chat_with_tools(
        ModelRole.AGENT,
        [HumanMessage(content="Question?")],
        tools=[{"type": "function", "function": {"name": "research__fetch_url"}}],
    )

    assert turn.tool_calls[0].id == "call-raw"
    assert turn.tool_calls[0].name == "research__fetch_url"
    assert turn.tool_calls[0].arguments == {"url": "https://example.com"}


async def test_chat_with_tools_refuses_unverified_capability() -> None:
    catalog = FakeCatalog(capabilities=ModelCapabilities(tool_calling=False, source="catalog"))
    model = FakeModel()
    service = _service(_settings(openrouter_validate_models=True), {"test/primary": model}, catalog)

    with pytest.raises(ModelCapabilityError):
        await service.chat_with_tools(
            ModelRole.AGENT,
            [HumanMessage(content="Question?")],
            tools=[{"type": "function", "function": {"name": "search"}}],
        )

    assert model.calls == 0


async def test_request_id_and_fallback_metadata_survive_result() -> None:
    service = _service(_settings(), {"test/primary": FakeModel(), "test/fallback": FakeModel()})
    result = await service.chat(ModelRole.AGENT, "Question?")

    assert result.request_id == "-"
    assert result.requested_model == "test/primary"
    assert result.role is ModelRole.AGENT


async def test_stream_result_matches_non_stream_contract() -> None:
    expected = make_result(text="Hello")
    service = _service(_settings(), {"test/primary": FakeModel(), "test/fallback": FakeModel()})
    events = [event async for event in service.stream(ModelRole.AGENT, "Question?")]
    done = next(event for event in events if event.type == "done")

    assert done.result is not None
    assert done.result.requested_model == expected.requested_model
    assert done.result.role is ModelRole.AGENT
