"""Request correlation and access logging middleware.

Implemented as raw ASGI middleware so streaming responses are not buffered.
"""

from __future__ import annotations

import re
import time
import uuid
from typing import Any

from app.core.context import (
    reset_request_id,
    reset_tenant_id,
    reset_user_id,
    set_request_id,
    set_tenant_id,
    set_user_id,
)
from app.core.logging import get_logger
from app.observability.service import ObservabilityService

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_IDENTITY_PATTERN = re.compile(r"^[A-Za-z0-9._:@-]{1,128}$")


def _identity(scope: dict[str, Any], header: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key.lower() == header:
            candidate = value.decode("latin-1").strip()
            if _IDENTITY_PATTERN.fullmatch(candidate):
                return candidate
            return None
    return None

logger = get_logger(__name__)


def _resolve_request_id(scope: dict[str, Any]) -> str:
    for key, value in scope.get("headers", []):
        if key.lower() == b"x-request-id":
            candidate = value.decode("latin-1").strip()
            if _REQUEST_ID_PATTERN.fullmatch(candidate):
                return candidate
            break
    return uuid.uuid4().hex


class RequestContextMiddleware:
    """Attach a request ID, emit one access log, and echo ``X-Request-ID``."""

    def __init__(
        self,
        app: Any,
        *,
        observability: ObservabilityService | None = None,
    ) -> None:
        self.app = app
        self._observability = observability

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        request_id = _resolve_request_id(scope)
        token = set_request_id(request_id)
        tenant = _identity(scope, b"x-tenant-id") or "public"
        tenant_token = set_tenant_id(tenant)
        user_token = set_user_id(_identity(scope, b"x-user-id") or "-")
        started = time.perf_counter()
        response_status = 500
        span_context = None
        span = None
        if self._observability is not None and self._observability.enabled:
            span_context = self._observability.span(
                "http.request",
                attributes={
                    "http.request.method": scope.get("method"),
                    "url.path": scope.get("path"),
                    "request.id": request_id,
                },
                metadata={"request_id": request_id},
            )
            span = span_context.__enter__()

        async def send_wrapper(message: dict[str, Any]) -> None:
            nonlocal response_status
            if message.get("type") == "http.response.start":
                response_status = int(message.get("status", 500))
                headers = [
                    (key, value)
                    for key, value in message.get("headers", [])
                    if key.lower() != b"x-request-id"
                ]
                headers.append((b"x-request-id", request_id.encode("ascii")))
                message["headers"] = headers
            await send(message)

        try:
            try:
                await self.app(scope, receive, send_wrapper)
            except BaseException as exc:
                if span is not None:
                    span.record_error(exc)
                raise
            else:
                if span is not None:
                    span.set_attribute("http.response.status_code", response_status)
                    span.set_status(response_status < 500)
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            trace_id = span.trace_id if span is not None else None
            if span_context is not None:
                span_context.__exit__(None, None, None)
            if self._observability is not None:
                self._observability.record_http(
                    status_code=response_status, latency_ms=duration_ms
                )
            logger.info(
                "http_request",
                extra={
                    "http_method": scope.get("method"),
                    "http_path": scope.get("path"),
                    "http_status": response_status,
                    "duration_ms": duration_ms,
                    "trace_id": trace_id,
                    "tenant_id": tenant,
                },
            )
            reset_request_id(token)
            reset_tenant_id(tenant_token)
            reset_user_id(user_token)
