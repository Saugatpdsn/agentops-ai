"""Unit tests for the Phase 4 LangGraph agent service."""

from __future__ import annotations

import pytest
from tests.fakes import (
    FakeLLMService,
    FakeMCPService,
    make_bindability,
    make_tool_turn,
)

from app.agent.service import AgentService
from app.core.config import Settings
from app.core.errors import AgentDisabledError, ModelCapabilityError
from app.llm.types import ToolCall
from app.mcp.types import MCPToolList, MCPToolResult


def _settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "environment": "test",
        "openrouter_api_key": "test-key",
        "openrouter_model": "test/primary",
        "openrouter_validate_models": False,
        "rag_enabled": False,
        "mcp_enabled": True,
        "agent_enabled": True,
        "agent_max_steps": 4,
    }
    values.update(overrides)
    return Settings(**values)


def _service(
    *,
    llm: FakeLLMService | None = None,
    mcp: FakeMCPService | None = None,
    **settings_overrides,
) -> tuple[AgentService, FakeLLMService, FakeMCPService]:
    llm = llm or FakeLLMService()
    mcp = mcp or FakeMCPService()
    return AgentService(_settings(**settings_overrides), llm, mcp), llm, mcp


def _search_call() -> ToolCall:
    return ToolCall(
        id="call-1",
        name="knowledge__search_documents",
        arguments={"query": "refund window", "top_k": 3},
    )


async def test_direct_answer_skips_tools() -> None:
    service, llm, mcp = _service()

    result = await service.run("What is AgentOps AI?", use_tools=False)

    assert result.answer == "Hello from the model."
    assert result.stopped_reason == "direct_answer"
    assert result.tool_calls == []
    assert result.steps == 0
    assert result.model_calls == 1
    assert mcp.list_calls == 0
    assert llm.chat_kwargs["role"].value == "answer"


async def test_agent_calls_mcp_tool_then_answers() -> None:
    llm = FakeLLMService(
        tool_turns=[
            make_tool_turn(tool_calls=[_search_call()]),
            make_tool_turn(text="Refunds are allowed within 30 days [1]."),
        ]
    )
    mcp = FakeMCPService(
        result=MCPToolResult(
            server="knowledge",
            tool="search_documents",
            qualified_name="knowledge.search_documents",
            is_error=False,
            text='{"results":[{"source":"refunds.md"}]}',
            structured=None,
            latency_ms=12.5,
        )
    )
    service, _, _ = _service(llm=llm, mcp=mcp)

    result = await service.run("How long do refunds take?")

    assert result.answer == "Refunds are allowed within 30 days [1]."
    assert result.stopped_reason == "final_answer"
    assert result.steps == 2
    assert result.model_calls == 2
    assert len(result.tool_calls) == 1
    execution = result.tool_calls[0]
    assert execution.tool == "knowledge.search_documents"
    assert execution.arguments == {"query": "refund window", "top_k": 3}
    assert execution.is_error is False
    assert execution.text == '{"results":[{"source":"refunds.md"}]}'
    assert mcp.call_kwargs == {
        "tool": "knowledge.search_documents",
        "arguments": {"query": "refund window", "top_k": 3},
        "server": "knowledge",
    }
    assert result.usage.total_tokens == 28
    assert result.usage.cost_credits == pytest.approx(0.001)
    assert [event.type for event in result.trace] == ["agent", "tool", "agent", "answer"]


async def test_tool_error_is_returned_to_the_model_and_traced() -> None:
    llm = FakeLLMService(
        tool_turns=[
            make_tool_turn(tool_calls=[_search_call()]),
            make_tool_turn(text="I could not retrieve the document."),
        ]
    )
    mcp = FakeMCPService(
        result=MCPToolResult(
            server="knowledge",
            tool="search_documents",
            qualified_name="knowledge.search_documents",
            is_error=True,
            text="knowledge base unavailable",
            structured=None,
            latency_ms=3.0,
        )
    )
    service, _, _ = _service(llm=llm, mcp=mcp)

    result = await service.run("How long do refunds take?")

    assert result.stopped_reason == "final_answer"
    assert result.tool_calls[0].is_error is True
    assert "knowledge base unavailable" in result.tool_calls[0].text
    tool_events = [event for event in result.trace if event.type == "tool"]
    assert tool_events[0].detail == "error"


async def test_max_steps_synthesizes_answer_from_observations() -> None:
    llm = FakeLLMService(
        tool_turns=[
            make_tool_turn(tool_calls=[_search_call()]),
            make_tool_turn(tool_calls=[_search_call()]),
        ]
    )
    service, _, _ = _service(llm=llm, agent_max_steps=2)

    result = await service.run("How long do refunds take?")

    assert result.stopped_reason == "max_steps"
    assert result.steps == 2
    assert result.model_calls == 3
    assert result.answer == "Hello from the model."
    assert len(result.tool_calls) == 1
    assert llm.chat_kwargs is not None
    assert "Tool observations:" in llm.chat_kwargs["message"]


async def test_no_tools_falls_back_to_direct_answer() -> None:
    mcp = FakeMCPService(listing=MCPToolList(tools=[], servers=[], discovered_at="now"))
    service, llm, _ = _service(mcp=mcp)

    result = await service.run("What is AgentOps AI?")

    assert result.stopped_reason == "no_tools"
    assert result.tool_calls == []
    assert llm.chat_kwargs["role"].value == "answer"


async def test_disabled_mcp_falls_back_to_direct_answer() -> None:
    service, _, _ = _service(mcp=FakeMCPService(enabled=False))

    result = await service.run("What is AgentOps AI?")

    assert result.stopped_reason == "no_tools"


async def test_unbindable_model_is_refused() -> None:
    mcp = FakeMCPService(
        bindability=make_bindability(
            bindable=False,
            tool_calling=False,
            source="catalog",
            error="The configured agent model does not advertise tool calling",
        )
    )
    service, _, _ = _service(mcp=mcp)

    with pytest.raises(ModelCapabilityError) as exc_info:
        await service.run("How long do refunds take?")

    assert exc_info.value.details["tool_calling"] is False


async def test_disabled_agent_is_refused() -> None:
    service, _, _ = _service(agent_enabled=False)

    with pytest.raises(AgentDisabledError):
        await service.run("What is AgentOps AI?")
