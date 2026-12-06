"""Application error types.

All expected failures are represented as ``AppError`` subclasses so the API can
return a consistent error envelope without leaking provider internals or
credentials.
"""

from __future__ import annotations

import re
from typing import Any

_KEY_PATTERN = re.compile(r"sk-or-[A-Za-z0-9._-]+")
_BEARER_PATTERN = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")


class AppError(Exception):
    """Base class for expected application errors."""

    code: str = "app_error"
    status_code: int = 500
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}
        self.retry_after = retry_after

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "details": self.details,
        }
        if self.retry_after is not None:
            payload["retry_after"] = self.retry_after
        return payload


class ConfigurationError(AppError):
    code = "configuration_error"
    status_code = 500


class OpenRouterNotConfiguredError(AppError):
    code = "openrouter_not_configured"
    status_code = 503


class OpenRouterAuthenticationError(AppError):
    code = "openrouter_authentication_failed"
    status_code = 502


class OpenRouterPaymentRequiredError(AppError):
    code = "openrouter_insufficient_credits"
    status_code = 502
    retryable = True


class OpenRouterRateLimitError(AppError):
    code = "openrouter_rate_limited"
    status_code = 429
    retryable = True


class OpenRouterModelUnavailableError(AppError):
    code = "openrouter_model_unavailable"
    status_code = 502
    retryable = True


class OpenRouterTimeoutError(AppError):
    code = "openrouter_timeout"
    status_code = 504
    retryable = True


class OpenRouterUpstreamError(AppError):
    code = "openrouter_upstream_error"
    status_code = 502
    retryable = True


class ModelCapabilityError(AppError):
    code = "model_capability_not_supported"
    status_code = 503


class InvalidRequestError(AppError):
    code = "invalid_request"
    status_code = 400


class CatalogUnavailableError(AppError):
    code = "model_catalog_unavailable"
    status_code = 503
    retryable = True


class ModelNotInCatalogError(AppError):
    code = "model_not_in_catalog"
    status_code = 503


class InvalidProviderResponseError(AppError):
    code = "invalid_provider_response"
    status_code = 502


class RagDisabledError(AppError):
    code = "rag_disabled"
    status_code = 503


class KnowledgeBaseUnavailableError(AppError):
    code = "knowledge_base_unavailable"
    status_code = 503
    retryable = True


class EmbeddingModelError(AppError):
    code = "embedding_model_unavailable"
    status_code = 503
    retryable = True


class DocumentNotFoundError(AppError):
    code = "document_not_found"
    status_code = 404


class UnsupportedDocumentError(AppError):
    code = "unsupported_document_type"
    status_code = 415


class DocumentTooLargeError(AppError):
    code = "document_too_large"
    status_code = 413


class DocumentParseError(AppError):
    code = "document_parse_error"
    status_code = 422


class EmptyDocumentError(AppError):
    code = "empty_document"
    status_code = 422


class MCPDisabledError(AppError):
    code = "mcp_disabled"
    status_code = 503


class MCPServerError(AppError):
    code = "mcp_server_unavailable"
    status_code = 503
    retryable = True


class MCPTimeoutError(AppError):
    code = "mcp_timeout"
    status_code = 504
    retryable = True


class MCPToolNotFoundError(AppError):
    code = "mcp_tool_not_found"
    status_code = 404


class MCPToolCallError(AppError):
    code = "mcp_tool_call_failed"
    status_code = 502


class AgentDisabledError(AppError):
    code = "agent_disabled"
    status_code = 503


class CacheDisabledError(AppError):
    code = "cache_disabled"
    status_code = 503


class CacheUnavailableError(AppError):
    code = "cache_unavailable"
    status_code = 503


class EvaluationDisabledError(AppError):
    code = "evaluations_disabled"
    status_code = 503


class EvaluationNotFoundError(AppError):
    code = "evaluation_not_found"
    status_code = 404


class DatasetNotFoundError(AppError):
    code = "evaluation_dataset_not_found"
    status_code = 404


class PersistenceUnavailableError(AppError):
    code = "persistence_unavailable"
    status_code = 503
    retryable = True


def sanitize_provider_message(value: Any, *, limit: int = 500) -> str:
    """Redact credentials and truncate provider messages before logging/returning."""

    text = str(value)
    text = _KEY_PATTERN.sub("sk-or-***", text)
    text = _BEARER_PATTERN.sub("Bearer ***", text)
    return text[:limit]
