"""Consistent API error envelopes."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.context import get_request_id
from app.core.errors import AppError
from app.core.logging import get_logger

logger = get_logger(__name__)


def _envelope(
    *,
    code: str,
    message: str,
    status_code: int,
    details: dict | None = None,
    retry_after: float | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    payload = {
        "error": {
            "code": code,
            "message": message,
            "details": details or {},
            "request_id": get_request_id(),
        }
    }
    if retry_after is not None:
        payload["error"]["retry_after"] = retry_after
    response_headers = headers or {}
    if retry_after is not None:
        response_headers.setdefault("Retry-After", str(max(1, int(retry_after))))
    return JSONResponse(status_code=status_code, content=payload, headers=response_headers)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        logger.warning(
            "api_error",
            extra={
                "error_code": exc.code,
                "status_code": exc.status_code,
                "path": request.url.path,
            },
        )
        return _envelope(
            code=exc.code,
            message=exc.message,
            status_code=exc.status_code,
            details=exc.details,
            retry_after=exc.retry_after,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _envelope(
            code="request_validation_error",
            message="Request validation failed.",
            status_code=422,
            details={"validation_errors": jsonable_encoder(exc.errors())},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return _envelope(
            code="http_error",
            message=str(exc.detail),
            status_code=exc.status_code,
            headers=dict(exc.headers or {}),
        )

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled_api_error", extra={"path": request.url.path})
        return _envelope(
            code="internal_error",
            message="An unexpected error occurred.",
            status_code=500,
        )
