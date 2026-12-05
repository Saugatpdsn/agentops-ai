"""Centralized OpenRouter LLM service.

Every LLM call in AgentOps AI goes through this module. It owns:

* role-based model selection (agent / answer / evaluation)
* explicit, recorded fallback (never silent)
* token, cost, and latency capture
* streaming and non-streaming calls
* model capability checks before tools/structured output
* provider error classification
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import Any, Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.core.config import Settings
from app.core.context import get_request_id
from app.core.errors import (
    InvalidProviderResponseError,
    InvalidRequestError,
    ModelCapabilityError,
    OpenRouterNotConfiguredError,
)
from app.core.logging import get_logger
from app.llm.catalog import ModelCatalog
from app.llm.errors import classify_provider_error, is_fallback_eligible
from app.llm.registry import ModelRegistry
from app.llm.types import (
    ConversationTurn,
    LLMResult,
    ModelConfig,
    ModelRole,
    StreamEvent,
    StructuredResult,
    TokenUsage,
    ToolCall,
    ToolTurnResult,
)
from app.observability.service import ObservabilityService, SpanHandle

logger = get_logger(__name__)

ModelFactory = Callable[[ModelConfig, float | None, int | None], Any]


class _CaptureHandler(BaseCallbackHandler):
    """Capture the aggregate LLM result that LangChain hides from ``ainvoke``."""

    def __init__(self) -> None:
        self.llm_output: dict[str, Any] = {}
        self.generation_info: dict[str, Any] = {}

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self.llm_output = dict(getattr(response, "llm_output", None) or {})
        try:
            generation = response.generations[0][0]
            self.generation_info = dict(getattr(generation, "generation_info", None) or {})
        except (AttributeError, IndexError, TypeError):
            self.generation_info = {}


def _extract_text(content: Any) -> str:
    """Extract user-visible text only (never hidden reasoning blocks)."""

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping):
                block_type = block.get("type")
                if block_type in {"text", "output_text"} and isinstance(block.get("text"), str):
                    parts.append(block["text"])
        return "".join(parts)
    return ""


def _message_payload(messages: Sequence[BaseMessage]) -> list[dict[str, str]]:
    """Serialize messages for optional content capture; never used by default."""

    payload: list[dict[str, str]] = []
    for message in messages:
        payload.append(
            {
                "role": str(getattr(message, "type", type(message).__name__)),
                "content": _extract_text(getattr(message, "content", "")),
            }
        )
    return payload


def _extract_tool_calls(message: Any) -> list[ToolCall]:
    """Normalize LangChain or raw OpenAI tool calls into domain objects."""

    calls: list[ToolCall] = []
    raw_calls = getattr(message, "tool_calls", None)
    if isinstance(raw_calls, list):
        for index, item in enumerate(raw_calls):
            if not isinstance(item, Mapping):
                continue
            name = item.get("name")
            if not isinstance(name, str) or not name:
                continue
            arguments = item.get("args")
            calls.append(
                ToolCall(
                    id=str(item.get("id") or f"call_{index}"),
                    name=name,
                    arguments=dict(arguments) if isinstance(arguments, Mapping) else {},
                )
            )

    if calls:
        return calls

    additional = getattr(message, "additional_kwargs", None)
    raw_calls = additional.get("tool_calls") if isinstance(additional, Mapping) else None
    if not isinstance(raw_calls, list):
        return calls

    for index, item in enumerate(raw_calls):
        if not isinstance(item, Mapping):
            continue
        function = item.get("function")
        if not isinstance(function, Mapping):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name:
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {}
        calls.append(
            ToolCall(
                id=str(item.get("id") or f"call_{index}"),
                name=name,
                arguments=dict(arguments) if isinstance(arguments, Mapping) else {},
            )
        )
    return calls


def _as_int(value: Any) -> int:
    try:
        return int(value) if value is not None else 0
    except (TypeError, ValueError):
        return 0


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class OpenRouterLLMService:
    """The single gateway for OpenRouter chat calls."""

    def __init__(
        self,
        settings: Settings,
        registry: ModelRegistry,
        catalog: ModelCatalog,
        *,
        model_factory: ModelFactory | None = None,
        observability: ObservabilityService | None = None,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._catalog = catalog
        self._factory = model_factory or self._build_default_model
        self._model_cache: dict[tuple[str, float | None, int | None], Any] = {}
        self._observability = observability or ObservabilityService(settings, enabled=False)

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    def assert_ready(self, role: ModelRole) -> None:
        """Fail fast when configuration needed for a call is missing."""

        if not self._settings.has_openrouter_api_key:
            raise OpenRouterNotConfiguredError(
                "OPENROUTER_API_KEY is not set. Add it to the environment or .env file."
            )
        self._registry.resolve(role)

    def _api_key(self) -> str:
        if self._settings.openrouter_api_key is None:
            raise OpenRouterNotConfiguredError("OPENROUTER_API_KEY is not set.")
        return self._settings.openrouter_api_key.get_secret_value()

    def _defaults(
        self, temperature: float | None, max_tokens: int | None
    ) -> tuple[float | None, int | None]:
        effective_temperature = (
            temperature
            if temperature is not None
            else self._settings.openrouter_default_temperature
        )
        effective_max_tokens = (
            max_tokens if max_tokens is not None else self._settings.openrouter_default_max_tokens
        )
        return effective_temperature, effective_max_tokens

    def _llm_span(
        self,
        operation: str,
        role: ModelRole,
        spec: ModelConfig,
        requested_model: str,
        temperature: float | None,
        max_tokens: int | None,
        fallback_reason: str | None,
        *,
        input: Any | None = None,
    ) -> Any:
        return self._observability.span(
            f"llm.{operation}",
            kind="generation",
            attributes={
                "gen_ai.operation.name": operation,
                "gen_ai.request.model": spec.model_id,
                "gen_ai.request.temperature": temperature,
                "gen_ai.request.max_tokens": max_tokens,
                "llm.role": role.value,
                "llm.requested_model": requested_model,
                "llm.fallback": fallback_reason is not None,
            },
            input=input,
            metadata={
                "role": role.value,
                "requested_model": requested_model,
                "fallback_reason": fallback_reason,
            },
        )

    def _record_llm_success(self, span: SpanHandle, result: LLMResult) -> None:
        span.update(
            model=result.model,
            usage_details={
                "input": result.usage.input_tokens,
                "output": result.usage.output_tokens,
                "total": result.usage.total_tokens,
            },
            cost_details=(
                {"total": result.usage.cost_credits}
                if result.usage.cost_credits is not None
                else None
            ),
            metadata={
                "provider": result.provider,
                "finish_reason": result.finish_reason,
                "requested_model": result.requested_model,
                "fallback_reason": result.fallback_reason,
            },
        )
        span.set_attribute("gen_ai.provider.name", result.provider)
        span.set_attribute("gen_ai.response.finish_reasons", result.finish_reason)
        span.set_attribute("llm.fallback_used", result.fallback_used)
        span.set_output(result.text)
        span.set_status(True)
        self._observability.record_llm(
            role=result.role.value,
            model=result.model,
            provider=result.provider,
            total_tokens=result.usage.total_tokens,
            cost_credits=result.usage.cost_credits,
            latency_ms=result.latency_ms,
            fallback_used=result.fallback_used,
        )

    def _record_llm_error(
        self,
        span: SpanHandle,
        role: ModelRole,
        spec: ModelConfig,
        error: BaseException,
        latency_ms: float,
        fallback_reason: str | None,
    ) -> None:
        span.record_error(error)
        span.set_attribute("error.code", getattr(error, "code", type(error).__name__))
        span.set_status(False, getattr(error, "message", str(error)))
        self._observability.record_llm(
            role=role.value,
            model=spec.model_id,
            provider="openrouter",
            total_tokens=0,
            cost_credits=None,
            latency_ms=latency_ms,
            fallback_used=fallback_reason is not None,
            status="error",
        )

    def _build_default_model(
        self,
        spec: ModelConfig,
        temperature: float | None,
        max_tokens: int | None,
    ) -> Any:
        from langchain_openrouter import ChatOpenRouter

        return ChatOpenRouter(
            model=spec.model_id,
            api_key=self._api_key(),
            base_url=self._settings.openrouter_base_url,
            app_url=self._settings.openrouter_site_url,
            app_title=self._settings.openrouter_app_name,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=self._settings.openrouter_max_retries,
            timeout=int(self._settings.openrouter_timeout_seconds * 1000),
        )

    def _get_model(
        self,
        spec: ModelConfig,
        temperature: float | None,
        max_tokens: int | None,
    ) -> Any:
        key = (spec.model_id, temperature, max_tokens)
        if key not in self._model_cache:
            self._model_cache[key] = self._factory(spec, temperature, max_tokens)
        return self._model_cache[key]

    def _build_messages(
        self,
        message: str,
        system: str | None,
        history: Sequence[ConversationTurn],
    ) -> list[BaseMessage]:
        messages: list[BaseMessage] = []
        if system and system.strip():
            messages.append(SystemMessage(content=system.strip()))
        for turn in history:
            role = turn.role.strip().lower()
            if role == "user":
                messages.append(HumanMessage(content=turn.content))
            elif role == "assistant":
                messages.append(AIMessage(content=turn.content))
            else:
                raise InvalidRequestError(
                    f"Unsupported conversation role: {turn.role!r}.",
                    details={"allowed_roles": ["user", "assistant"]},
                )
        messages.append(HumanMessage(content=message))
        return messages

    def _make_result(
        self,
        *,
        text: str,
        spec: ModelConfig,
        handler: _CaptureHandler,
        usage_metadata: Mapping[str, Any] | None,
        response_metadata: Mapping[str, Any] | None,
        latency_ms: float,
        requested_model: str,
        fallback_reason: str | None,
    ) -> LLMResult:
        usage_md = dict(usage_metadata or {})
        response_md = dict(response_metadata or {})

        input_tokens = _as_int(usage_md.get("input_tokens"))
        output_tokens = _as_int(usage_md.get("output_tokens"))
        total_tokens = _as_int(usage_md.get("total_tokens")) or (input_tokens + output_tokens)

        input_details = usage_md.get("input_token_details")
        cached_tokens = (
            _as_int(input_details.get("cached_tokens"))
            if isinstance(input_details, Mapping)
            else 0
        )

        cost = _as_float(response_md.get("cost"))
        actual_model = (
            handler.llm_output.get("model_name")
            or response_md.get("model_name")
            or response_md.get("model")
            or spec.model_id
        )
        provider = response_md.get("provider") or "openrouter"
        generation_id = handler.llm_output.get("id") or response_md.get("id")
        finish_reason = (
            handler.generation_info.get("finish_reason")
            or response_md.get("finish_reason")
            or response_md.get("native_finish_reason")
        )

        return LLMResult(
            text=text,
            requested_model=requested_model,
            model=str(actual_model),
            provider=str(provider),
            role=spec.role,
            usage=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                cached_tokens=cached_tokens,
                cost_credits=cost,
                cost_source="provider_reported" if cost is not None else "unavailable",
            ),
            latency_ms=round(latency_ms, 2),
            finish_reason=finish_reason,
            fallback_used=fallback_reason is not None,
            fallback_reason=fallback_reason,
            generation_id=generation_id,
            request_id=get_request_id(),
        )

    async def chat(
        self,
        role: ModelRole,
        message: str,
        *,
        system: str | None = None,
        history: Sequence[ConversationTurn] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult:
        """Run a non-streaming chat completion through OpenRouter."""

        self.assert_ready(role)
        messages = self._build_messages(message, system, history)
        chain = self._registry.resolve_chain(role)
        requested_model = chain[0].model_id
        effective_temperature, effective_max_tokens = self._defaults(temperature, max_tokens)
        overall_started = time.perf_counter()

        fallback_reason: str | None = None
        last_error: Exception | None = None

        for index, spec in enumerate(chain):
            model = self._get_model(spec, effective_temperature, effective_max_tokens)
            handler = _CaptureHandler()
            attempt_started = time.perf_counter()
            with self._llm_span(
                "chat",
                role,
                spec,
                requested_model,
                effective_temperature,
                effective_max_tokens,
                fallback_reason,
                input=(
                    _message_payload(messages)
                    if self._observability.capture_content
                    else None
                ),
            ) as span:
                try:
                    response = await model.ainvoke(messages, config={"callbacks": [handler]})
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    mapped = classify_provider_error(exc, model_id=spec.model_id)
                    last_error = mapped
                    logger.warning(
                        "llm_call_failed",
                        extra={
                            "role": role.value,
                            "model": spec.model_id,
                            "attempt": index + 1,
                            "error_code": mapped.code,
                            "error": mapped.message,
                        },
                    )
                    self._record_llm_error(
                        span,
                        role,
                        spec,
                        mapped,
                        (time.perf_counter() - attempt_started) * 1000,
                        fallback_reason,
                    )
                    if index + 1 < len(chain) and is_fallback_eligible(mapped):
                        fallback_reason = mapped.code
                        logger.warning(
                            "llm_fallback_selected",
                            extra={
                                "requested_model": requested_model,
                                "fallback_model": chain[index + 1].model_id,
                                "reason": mapped.code,
                            },
                        )
                        continue
                    raise mapped from exc

                result = self._make_result(
                    text=_extract_text(getattr(response, "content", "")),
                    spec=spec,
                    handler=handler,
                    usage_metadata=getattr(response, "usage_metadata", None),
                    response_metadata=getattr(response, "response_metadata", None),
                    latency_ms=(time.perf_counter() - overall_started) * 1000,
                    requested_model=requested_model,
                    fallback_reason=fallback_reason,
                )
                logger.info(
                    "llm_call_completed",
                    extra={
                        "role": role.value,
                        "requested_model": requested_model,
                        "model": result.model,
                        "provider": result.provider,
                        "input_tokens": result.usage.input_tokens,
                        "output_tokens": result.usage.output_tokens,
                        "total_tokens": result.usage.total_tokens,
                        "cost_credits": result.usage.cost_credits,
                        "latency_ms": result.latency_ms,
                        "fallback_used": result.fallback_used,
                    },
                )
                self._record_llm_success(span, result)
                return result

        if last_error is not None:
            raise last_error
        raise InvalidProviderResponseError("No model candidates were available.")

    async def stream(
        self,
        role: ModelRole,
        message: str,
        *,
        system: str | None = None,
        history: Sequence[ConversationTurn] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream a chat completion, falling back only before any token is emitted."""

        self.assert_ready(role)
        messages = self._build_messages(message, system, history)
        chain = self._registry.resolve_chain(role)
        requested_model = chain[0].model_id
        effective_temperature, effective_max_tokens = self._defaults(temperature, max_tokens)
        overall_started = time.perf_counter()

        fallback_reason: str | None = None
        last_error: Exception | None = None

        for index, spec in enumerate(chain):
            model = self._get_model(spec, effective_temperature, effective_max_tokens)
            handler = _CaptureHandler()
            text_parts: list[str] = []
            usage_metadata: dict[str, Any] = {}
            response_metadata: dict[str, Any] = {}
            emitted = False
            attempt_started = time.perf_counter()
            with self._llm_span(
                "stream",
                role,
                spec,
                requested_model,
                effective_temperature,
                effective_max_tokens,
                fallback_reason,
                input=(
                    _message_payload(messages)
                    if self._observability.capture_content
                    else None
                ),
            ) as span:
                try:
                    async for chunk in model.astream(
                        messages, config={"callbacks": [handler]}
                    ):
                        text = _extract_text(getattr(chunk, "content", ""))
                        if text:
                            emitted = True
                            text_parts.append(text)
                            yield StreamEvent(type="token", text=text)

                        chunk_usage = getattr(chunk, "usage_metadata", None)
                        if chunk_usage:
                            usage_metadata = dict(chunk_usage)

                        chunk_metadata = getattr(chunk, "response_metadata", None)
                        if chunk_metadata:
                            response_metadata.update(
                                {
                                    key: value
                                    for key, value in chunk_metadata.items()
                                    if value is not None
                                }
                            )

                    result = self._make_result(
                        text="".join(text_parts),
                        spec=spec,
                        handler=handler,
                        usage_metadata=usage_metadata,
                        response_metadata=response_metadata,
                        latency_ms=(time.perf_counter() - overall_started) * 1000,
                        requested_model=requested_model,
                        fallback_reason=fallback_reason,
                    )
                    logger.info(
                        "llm_stream_completed",
                        extra={
                            "role": role.value,
                            "requested_model": requested_model,
                            "model": result.model,
                            "provider": result.provider,
                            "input_tokens": result.usage.input_tokens,
                            "output_tokens": result.usage.output_tokens,
                            "total_tokens": result.usage.total_tokens,
                            "cost_credits": result.usage.cost_credits,
                            "latency_ms": result.latency_ms,
                            "fallback_used": result.fallback_used,
                        },
                    )
                    self._record_llm_success(span, result)
                    yield StreamEvent(type="done", result=result)
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    mapped = classify_provider_error(exc, model_id=spec.model_id)
                    last_error = mapped
                    logger.warning(
                        "llm_stream_failed",
                        extra={
                            "role": role.value,
                            "model": spec.model_id,
                            "attempt": index + 1,
                            "error_code": mapped.code,
                            "error": mapped.message,
                            "tokens_emitted": emitted,
                        },
                    )
                    self._record_llm_error(
                        span,
                        role,
                        spec,
                        mapped,
                        (time.perf_counter() - attempt_started) * 1000,
                        fallback_reason,
                    )
                    if emitted:
                        # Once bytes have been sent we cannot safely restart with
                        # another model without corrupting the response.
                        yield StreamEvent(type="error", error=mapped)
                        return
                    if index + 1 < len(chain) and is_fallback_eligible(mapped):
                        fallback_reason = mapped.code
                        logger.warning(
                            "llm_fallback_selected",
                            extra={
                                "requested_model": requested_model,
                                "fallback_model": chain[index + 1].model_id,
                                "reason": mapped.code,
                            },
                        )
                        continue
                    raise mapped from exc

        if last_error is not None:
            raise last_error
        raise InvalidProviderResponseError("No model candidates were available.")

    async def chat_with_tools(
        self,
        role: ModelRole,
        messages: Sequence[BaseMessage],
        tools: Sequence[Any],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tool_choice: Any = None,
        parallel_tool_calls: bool | None = None,
    ) -> ToolTurnResult:
        """Run one agent-model turn with verified tool-calling support.

        The model may answer directly or request tool calls. Tool execution is
        deliberately left to the caller so every MCP call still goes through
        the existing MCP client service.
        """

        self.assert_ready(role)
        if not messages:
            raise InvalidRequestError("At least one message is required.")
        if not tools:
            raise InvalidRequestError("At least one tool is required.")

        chain = self._registry.resolve_chain(role)
        requested_model = chain[0].model_id
        effective_temperature, effective_max_tokens = self._defaults(temperature, max_tokens)
        overall_started = time.perf_counter()

        fallback_reason: str | None = None
        last_error: Exception | None = None
        last_capability = None

        for index, spec in enumerate(chain):
            capabilities = await self._registry.capabilities(spec.model_id)
            last_capability = capabilities
            if capabilities.tool_calling is not True:
                logger.warning(
                    "model_capability_unverified",
                    extra={
                        "model": spec.model_id,
                        "capability": "tool_calling",
                        "source": capabilities.source,
                    },
                )
                if fallback_reason is None and index + 1 < len(chain):
                    fallback_reason = "model_capability_not_supported"
                continue

            model = self._get_model(spec, effective_temperature, effective_max_tokens)
            handler = _CaptureHandler()
            attempt_started = time.perf_counter()
            with self._llm_span(
                "chat_with_tools",
                role,
                spec,
                requested_model,
                effective_temperature,
                effective_max_tokens,
                fallback_reason,
                input=(
                    _message_payload(messages)
                    if self._observability.capture_content
                    else None
                ),
            ) as span:
                try:
                    bound = model.bind_tools(
                        list(tools),
                        tool_choice=tool_choice,
                        parallel_tool_calls=parallel_tool_calls,
                    )
                    response = await bound.ainvoke(
                        messages, config={"callbacks": [handler]}
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    mapped = classify_provider_error(exc, model_id=spec.model_id)
                    last_error = mapped
                    logger.warning(
                        "llm_tool_turn_failed",
                        extra={
                            "role": role.value,
                            "model": spec.model_id,
                            "attempt": index + 1,
                            "error_code": mapped.code,
                            "error": mapped.message,
                        },
                    )
                    self._record_llm_error(
                        span,
                        role,
                        spec,
                        mapped,
                        (time.perf_counter() - attempt_started) * 1000,
                        fallback_reason,
                    )
                    if index + 1 < len(chain) and is_fallback_eligible(mapped):
                        fallback_reason = mapped.code
                        continue
                    raise mapped from exc

                result = self._make_result(
                    text=_extract_text(getattr(response, "content", "")),
                    spec=spec,
                    handler=handler,
                    usage_metadata=getattr(response, "usage_metadata", None),
                    response_metadata=getattr(response, "response_metadata", None),
                    latency_ms=(time.perf_counter() - overall_started) * 1000,
                    requested_model=requested_model,
                    fallback_reason=fallback_reason,
                )
                tool_calls = _extract_tool_calls(response)
                logger.info(
                    "llm_tool_turn_completed",
                    extra={
                        "role": role.value,
                        "requested_model": requested_model,
                        "model": result.model,
                        "provider": result.provider,
                        "tool_calls": len(tool_calls),
                        "input_tokens": result.usage.input_tokens,
                        "output_tokens": result.usage.output_tokens,
                        "total_tokens": result.usage.total_tokens,
                        "cost_credits": result.usage.cost_credits,
                        "latency_ms": result.latency_ms,
                        "fallback_used": result.fallback_used,
                    },
                )
                self._record_llm_success(span, result)
                span.set_attribute("llm.tool_calls", len(tool_calls))
                return ToolTurnResult(
                    text=result.text,
                    tool_calls=tool_calls,
                    llm=result,
                    message=response,
                )

        if last_error is not None:
            raise last_error
        raise ModelCapabilityError(
            "No configured model has verified tool-calling support.",
            details={
                "capability": "tool_calling",
                "source": last_capability.source if last_capability else "unverified",
                "models": [spec.model_id for spec in chain],
            },
        )

    async def structured(
        self,
        role: ModelRole,
        schema: Any,
        message: str,
        *,
        method: Literal["function_calling", "json_schema"] = "json_schema",
        system: str | None = None,
        history: Sequence[ConversationTurn] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> StructuredResult:
        """Return a schema-validated response, refusing unverified capabilities."""

        self.assert_ready(role)
        chain = self._registry.resolve_chain(role)
        requested_model = chain[0].model_id
        messages = self._build_messages(message, system, history)
        effective_temperature, effective_max_tokens = self._defaults(temperature, max_tokens)
        required = "tool_calling" if method == "function_calling" else "structured_output"
        overall_started = time.perf_counter()

        fallback_reason: str | None = None
        last_error: Exception | None = None
        last_capability = None

        for index, spec in enumerate(chain):
            capabilities = await self._registry.capabilities(spec.model_id)
            last_capability = capabilities
            if getattr(capabilities, required) is not True:
                logger.warning(
                    "model_capability_unverified",
                    extra={
                        "model": spec.model_id,
                        "capability": required,
                        "source": capabilities.source,
                    },
                )
                if fallback_reason is None and index + 1 < len(chain):
                    fallback_reason = "model_capability_not_supported"
                continue

            model = self._get_model(spec, effective_temperature, effective_max_tokens)
            handler = _CaptureHandler()
            runnable = model.with_structured_output(schema, method=method, include_raw=True)
            attempt_started = time.perf_counter()
            with self._llm_span(
                "structured",
                role,
                spec,
                requested_model,
                effective_temperature,
                effective_max_tokens,
                fallback_reason,
                input=(
                    _message_payload(messages)
                    if self._observability.capture_content
                    else None
                ),
            ) as span:
                try:
                    raw = await runnable.ainvoke(
                        messages, config={"callbacks": [handler]}
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    mapped = classify_provider_error(exc, model_id=spec.model_id)
                    last_error = mapped
                    self._record_llm_error(
                        span,
                        role,
                        spec,
                        mapped,
                        (time.perf_counter() - attempt_started) * 1000,
                        fallback_reason,
                    )
                    if index + 1 < len(chain) and is_fallback_eligible(mapped):
                        fallback_reason = mapped.code
                        continue
                    raise mapped from exc

                if isinstance(raw, Mapping) and "raw" in raw:
                    message_obj = raw.get("raw")
                    parsed = raw.get("parsed")
                else:
                    message_obj = raw
                    parsed = raw

                result = self._make_result(
                    text=_extract_text(getattr(message_obj, "content", "")),
                    spec=spec,
                    handler=handler,
                    usage_metadata=getattr(message_obj, "usage_metadata", None),
                    response_metadata=getattr(message_obj, "response_metadata", None),
                    latency_ms=(time.perf_counter() - overall_started) * 1000,
                    requested_model=requested_model,
                    fallback_reason=fallback_reason,
                )
                self._record_llm_success(span, result)
                span.set_attribute("llm.structured.method", method)
                return StructuredResult(value=parsed, llm=result)

        if last_error is not None:
            raise last_error
        raise ModelCapabilityError(
            f"No configured model has verified support for '{required}'.",
            details={
                "capability": required,
                "source": last_capability.source if last_capability else "unverified",
                "models": [spec.model_id for spec in chain],
            },
        )

    async def bind_tools(
        self,
        role: ModelRole,
        tools: Sequence[Any],
        *,
        tool_choice: Any = None,
        parallel_tool_calls: bool | None = None,
    ) -> Any:
        """Bind tools to the first model with verified tool-calling support."""

        self.assert_ready(role)
        chain = self._registry.resolve_chain(role)
        last_capability = None

        for spec in chain:
            capabilities = await self._registry.capabilities(spec.model_id)
            last_capability = capabilities
            if capabilities.tool_calling is True:
                model = self._get_model(spec, *self._defaults(None, None))
                return model.bind_tools(
                    list(tools),
                    tool_choice=tool_choice,
                    parallel_tool_calls=parallel_tool_calls,
                )

        raise ModelCapabilityError(
            "No configured model has verified tool-calling support.",
            details={
                "capability": "tool_calling",
                "source": last_capability.source if last_capability else "unverified",
                "models": [spec.model_id for spec in chain],
            },
        )

    async def aclose(self) -> None:
        """Best-effort cleanup of SDK HTTP clients."""

        for model in self._model_cache.values():
            client = getattr(model, "client", None)
            close = getattr(client, "aclose", None) or getattr(client, "close", None)
            if callable(close):
                try:
                    outcome = close()
                    if inspect.isawaitable(outcome):
                        await outcome
                except Exception as exc:  # pragma: no cover - shutdown best effort
                    logger.debug("llm_client_close_failed", extra={"error": str(exc)})
        self._model_cache.clear()
        await self._catalog.aclose()
