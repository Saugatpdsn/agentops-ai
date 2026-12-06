"""Request-scoped context values shared by logging and services."""

from __future__ import annotations

from contextvars import ContextVar

_request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")
_tenant_id_ctx: ContextVar[str] = ContextVar("tenant_id", default="public")
_user_id_ctx: ContextVar[str] = ContextVar("user_id", default="-")


def get_request_id() -> str:
    """Return the current request ID, or ``-`` outside an HTTP request."""

    return _request_id_ctx.get()


def set_request_id(request_id: str) -> object:
    """Bind a request ID to the current context and return the reset token."""

    return _request_id_ctx.set(request_id)


def reset_request_id(token: object) -> None:
    """Restore the previous request ID using a token from ``set_request_id``."""

    _request_id_ctx.reset(token)  # type: ignore[arg-type]


def get_tenant_id() -> str:
    """Return the caller-supplied tenant scope, defaulting to ``public``."""

    return _tenant_id_ctx.get()


def set_tenant_id(tenant_id: str) -> object:
    return _tenant_id_ctx.set(tenant_id or "public")


def reset_tenant_id(token: object) -> None:
    _tenant_id_ctx.reset(token)  # type: ignore[arg-type]


def get_user_id() -> str:
    return _user_id_ctx.get()


def set_user_id(user_id: str) -> object:
    return _user_id_ctx.set(user_id or "-")


def reset_user_id(token: object) -> None:
    _user_id_ctx.reset(token)  # type: ignore[arg-type]
