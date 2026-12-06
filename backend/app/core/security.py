"""Optional API-key authentication and in-process rate limiting.

Both middlewares are opt-in. When ``API_KEY`` is unset the API stays open for
local development. Health endpoints remain public so container checks work.
"""

from __future__ import annotations

import hmac
import json
import time
from collections import defaultdict, deque
from typing import Any

from app.core.config import Settings
from app.core.context import get_request_id
from app.core.logging import get_logger

logger = get_logger(__name__)

_PUBLIC_PATHS = {
    "/",
    "/health",
    "/health/ready",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/favicon.ico",
}


class ApiKeyMiddleware:
    """Require ``X-API-Key`` (configurable) on non-public routes."""

    def __init__(self, app: Any, *, settings: Settings) -> None:
        self.app = app
        self._settings = settings
        self._expected = (
            settings.api_key.get_secret_value() if settings.api_key is not None else None
        )
        self._header = settings.api_key_header.lower().encode("ascii")

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or not self._expected:
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if path in _PUBLIC_PATHS or path.startswith("/docs/"):
            await self.app(scope, receive, send)
            return

        supplied = None
        for key, value in scope.get("headers", []):
            if key.lower() == self._header:
                supplied = value.decode("latin-1").strip()
                break

        if supplied is None or not hmac.compare_digest(supplied, self._expected):
            logger.warning(
                "api_key_rejected",
                extra={"path": path, "reason": "missing" if supplied is None else "mismatch"},
            )
            payload = {
                "error": {
                    "code": "unauthorized",
                    "message": "A valid API key is required.",
                    "details": {},
                    "request_id": get_request_id(),
                }
            }
            body = json.dumps(payload).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                        (b"www-authenticate", b"ApiKey"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body, "more_body": False})
            return

        await self.app(scope, receive, send)


class RateLimitMiddleware:
    """Fixed-window limiter keyed by client address and path."""

    def __init__(self, app: Any, *, settings: Settings) -> None:
        self.app = app
        self._enabled = settings.rate_limit_enabled
        self._limit = settings.rate_limit_requests
        self._window = settings.rate_limit_window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._last_cleanup = time.monotonic()

    def _client_key(self, scope: dict[str, Any]) -> str:
        client = scope.get("client")
        address = client[0] if client else "unknown"
        return f"{address}:{scope.get('path', '')}"

    def _allow(self, key: str) -> tuple[bool, float]:
        now = time.monotonic()
        window_start = now - self._window
        bucket = self._buckets[key]
        while bucket and bucket[0] < window_start:
            bucket.popleft()
        if len(bucket) >= self._limit:
            retry_after = max(0.0, self._window - (now - bucket[0]))
            return False, retry_after
        bucket.append(now)
        return True, 0.0

    def _cleanup(self) -> None:
        now = time.monotonic()
        if now - self._last_cleanup < max(30.0, self._window):
            return
        self._last_cleanup = now
        cutoff = now - self._window
        stale = [key for key, bucket in self._buckets.items() if not bucket or bucket[-1] < cutoff]
        for key in stale:
            self._buckets.pop(key, None)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if not self._enabled or scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        if scope.get("path") in _PUBLIC_PATHS:
            await self.app(scope, receive, send)
            return
        self._cleanup()
        allowed, retry_after = self._allow(self._client_key(scope))
        if allowed:
            await self.app(scope, receive, send)
            return
        logger.warning(
            "rate_limit_exceeded",
            extra={"path": scope.get("path"), "limit": self._limit},
        )
        payload = {
            "error": {
                "code": "rate_limited",
                "message": "Too many requests. Retry later.",
                "details": {"limit": self._limit, "window_seconds": self._window},
                "retry_after": round(retry_after, 2),
                "request_id": get_request_id(),
            }
        }
        body = json.dumps(payload).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 429,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"retry-after", str(max(1, int(retry_after))).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body, "more_body": False})
