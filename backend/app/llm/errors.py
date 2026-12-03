"""Map provider/SDK exceptions to stable application errors."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import httpx

from app.core.errors import (
    AppError,
    InvalidRequestError,
    ModelCapabilityError,
    OpenRouterAuthenticationError,
    OpenRouterModelUnavailableError,
    OpenRouterPaymentRequiredError,
    OpenRouterRateLimitError,
    OpenRouterTimeoutError,
    OpenRouterUpstreamError,
    sanitize_provider_message,
)


def _exception_chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        yield current
        seen.add(id(current))
        current = current.__cause__ or current.__context__


def _status_code(exc: BaseException) -> int | None:
    for item in _exception_chain(exc):
        value = getattr(item, "status_code", None)
        if isinstance(value, int):
            return value
    return None


def _retry_after(exc: BaseException) -> float | None:
    for item in _exception_chain(exc):
        headers = getattr(item, "headers", None)
        if headers is not None:
            raw = headers.get("retry-after") if hasattr(headers, "get") else None
            if raw:
                try:
                    return float(raw)
                except (TypeError, ValueError):
                    pass
        value = getattr(item, "retry_after", None)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _message(exc: BaseException) -> str:
    parts: list[str] = []
    for item in _exception_chain(exc):
        text = sanitize_provider_message(item, limit=1000)
        if text and text not in parts:
            parts.append(text)
    return " | ".join(parts)[:1500]


def classify_provider_error(exc: BaseException, *, model_id: str | None = None) -> AppError:
    """Convert an arbitrary provider exception into a stable ``AppError``."""

    if isinstance(exc, AppError):
        return exc

    status = _status_code(exc)
    message = _message(exc)
    lowered = message.lower()
    details = {"model_id": model_id, "provider_status": status} if model_id else {
        "provider_status": status
    }

    if (
        isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException))
        or status == 408
    ):
        return OpenRouterTimeoutError("The model provider timed out.", details=details)

    if status == 401 or status == 403 or any(
        token in lowered
        for token in (
            "invalid api key",
            "unauthorized",
            "authentication",
            "no auth",
            "incorrect api key",
        )
    ):
        return OpenRouterAuthenticationError(
            "OpenRouter rejected the configured API key. Check OPENROUTER_API_KEY.",
            details=details,
        )

    if status == 402 or any(
        token in lowered
        for token in (
            "insufficient credit",
            "insufficient quota",
            "payment required",
            "out of credits",
        )
    ):
        return OpenRouterPaymentRequiredError(
            "The OpenRouter account has insufficient credits or quota.",
            details=details,
        )

    if status == 429 or any(
        token in lowered for token in ("rate limit", "too many requests", "capacity")
    ):
        return OpenRouterRateLimitError(
            "OpenRouter rate-limited the request. Retry later.",
            details=details,
            retry_after=_retry_after(exc),
        )

    if status == 404 or any(
        token in lowered
        for token in (
            "model not found",
            "no endpoints found",
            "model is not available",
            "does not exist",
            "not a valid model",
        )
    ):
        return OpenRouterModelUnavailableError(
            "The configured OpenRouter model is unavailable.",
            details=details,
        )

    if any(
        token in lowered
        for token in (
            "does not support tools",
            "tool calling is not supported",
            "does not support structured",
            "structured output is not supported",
            "response_format is not supported",
        )
    ):
        return ModelCapabilityError(
            "The configured model does not support the requested capability.",
            details=details,
        )

    if status == 400 or any(
        token in lowered
        for token in ("context length", "maximum context", "too many tokens", "bad request")
    ):
        return InvalidRequestError(
            "OpenRouter rejected the request. " + sanitize_provider_message(message, limit=300),
            details=details,
        )

    if status is not None and status >= 500:
        return OpenRouterUpstreamError(
            "The OpenRouter upstream provider returned an error.",
            details=details,
        )

    return OpenRouterUpstreamError(
        "The OpenRouter request failed.",
        details=details,
    )


def is_fallback_eligible(error: AppError) -> bool:
    """Return whether trying the configured fallback model is reasonable."""

    return error.retryable
