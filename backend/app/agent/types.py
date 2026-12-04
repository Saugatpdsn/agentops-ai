"""Phase 4 agent domain types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from app.llm.types import LLMResult, TokenUsage

StoppedReason = Literal["final_answer", "max_steps", "no_tools", "direct_answer"]


@dataclass(frozen=True)
class AgentToolExecution:
    """One MCP tool call made by the agent, including errors."""

    step: int
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)
    is_error: bool = False
    text: str = ""
    latency_ms: float = 0.0


@dataclass(frozen=True)
class AgentTraceEvent:
    """A compact, serializable trace of one agent step."""

    type: Literal["agent", "tool", "answer"]
    name: str
    detail: str | None = None
    latency_ms: float | None = None


@dataclass(frozen=True)
class AgentRunResult:
    """Final agent answer plus the evidence needed to inspect the run."""

    answer: str
    stopped_reason: StoppedReason
    steps: int
    tool_calls: list[AgentToolExecution]
    trace: list[AgentTraceEvent]
    llm: LLMResult | None
    usage: TokenUsage
    model_calls: int
    total_latency_ms: float
