from __future__ import annotations

import pytest

from app.core.errors import (
    InvalidRequestError,
    OpenRouterAuthenticationError,
    OpenRouterModelUnavailableError,
    OpenRouterPaymentRequiredError,
    OpenRouterRateLimitError,
    OpenRouterTimeoutError,
    OpenRouterUpstreamError,
    sanitize_provider_message,
)
from app.llm.errors import classify_provider_error, is_fallback_eligible


class ProviderError(Exception):
    def __init__(
        self,
        message: str = "provider error",
        *,
        status_code: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers or {}
        self.body = message


def test_auth_error() -> None:
    error = classify_provider_error(ProviderError("invalid api key", status_code=401))
    assert isinstance(error, OpenRouterAuthenticationError)
    assert is_fallback_eligible(error) is False


def test_payment_required_error() -> None:
    error = classify_provider_error(ProviderError("insufficient credits", status_code=402))
    assert isinstance(error, OpenRouterPaymentRequiredError)
    assert is_fallback_eligible(error) is True


def test_rate_limit_keeps_retry_after() -> None:
    error = classify_provider_error(
        ProviderError("too many requests", status_code=429, headers={"retry-after": "3"})
    )
    assert isinstance(error, OpenRouterRateLimitError)
    assert error.retry_after == 3.0
    assert is_fallback_eligible(error) is True


def test_model_unavailable_error() -> None:
    error = classify_provider_error(
        ProviderError("no endpoints found for model", status_code=404)
    )
    assert isinstance(error, OpenRouterModelUnavailableError)
    assert is_fallback_eligible(error) is True


def test_timeout_error() -> None:
    error = classify_provider_error(TimeoutError("timed out"))
    assert isinstance(error, OpenRouterTimeoutError)
    assert is_fallback_eligible(error) is True


def test_upstream_error() -> None:
    error = classify_provider_error(ProviderError("bad gateway", status_code=502))
    assert isinstance(error, OpenRouterUpstreamError)
    assert is_fallback_eligible(error) is True


def test_bad_request_is_not_fallback_eligible() -> None:
    error = classify_provider_error(ProviderError("bad request", status_code=400))
    assert isinstance(error, InvalidRequestError)
    assert is_fallback_eligible(error) is False


def test_exception_chain_is_inspected() -> None:
    cause = ProviderError("rate limit", status_code=429)
    try:
        raise RuntimeError("wrapper") from cause
    except RuntimeError as exc:
        classified = classify_provider_error(exc)

    assert isinstance(classified, OpenRouterRateLimitError)


def test_provider_messages_are_sanitized() -> None:
    sanitized = sanitize_provider_message(
        "Authorization: Bearer sk-or-v1-secretvalue123 failed"
    )
    assert "sk-or-v1-secretvalue123" not in sanitized
    assert "Bearer ***" in sanitized


def test_model_id_is_preserved_in_details() -> None:
    error = classify_provider_error(
        ProviderError("model unavailable", status_code=404), model_id="test/model"
    )
    assert error.details["model_id"] == "test/model"


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, OpenRouterAuthenticationError),
        (402, OpenRouterPaymentRequiredError),
        (429, OpenRouterRateLimitError),
        (404, OpenRouterModelUnavailableError),
        (500, OpenRouterUpstreamError),
    ],
)
def test_status_mapping(status: int, expected: type[Exception]) -> None:
    assert isinstance(classify_provider_error(ProviderError(status_code=status)), expected)
