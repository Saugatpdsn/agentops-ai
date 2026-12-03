"""Request-scoped context values shared by logging and services."""

from __future__ import annotations

from contextvars import ContextVar

_request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


def get_request_id() -> str:
    """Return the current request ID, or ``-`` outside an HTTP request."""

    return _request_id_ctx.get()


def set_request_id(request_id: str) -> object:
    """Bind a request ID to the current context and return the reset token."""

    return _request_id_ctx.set(request_id)


def reset_request_id(token: object) -> None:
    """Restore the previous request ID using a token from ``set_request_id``."""

    _request_id_ctx.reset(token)  # type: ignore[arg-type]
