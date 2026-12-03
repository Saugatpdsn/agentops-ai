"""Chat and streaming chat endpoints for the Phase 1 LLM gateway."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.api.deps import LLMServiceDep
from app.core.context import get_request_id
from app.core.errors import AppError
from app.core.logging import get_logger
from app.llm.types import ConversationTurn, ModelRole
from app.schemas import ChatRequest, ChatResponse
from app.schemas.mappers import chat_response_from_result

logger = get_logger(__name__)
router = APIRouter(tags=["chat"], prefix="/chat")

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _history(request: ChatRequest) -> list[ConversationTurn]:
    return [ConversationTurn(role=turn.role, content=turn.content) for turn in request.history]


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest, service: LLMServiceDep) -> ChatResponse:
    role = ModelRole(request.role)
    result = await service.chat(
        role=role,
        message=request.message,
        system=request.system,
        history=_history(request),
        temperature=request.temperature,
        max_tokens=request.max_tokens,
    )
    return chat_response_from_result(result)


@router.post("/stream")
async def chat_stream(request: ChatRequest, service: LLMServiceDep) -> StreamingResponse:
    role = ModelRole(request.role)
    service.assert_ready(role)
    history = _history(request)

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for event in service.stream(
                role=role,
                message=request.message,
                system=request.system,
                history=history,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            ):
                if event.type == "token":
                    yield _sse("token", {"text": event.text or ""})
                elif event.type == "done" and event.result is not None:
                    payload = chat_response_from_result(event.result).model_dump(mode="json")
                    yield _sse("done", payload)
                elif event.type == "error" and event.error is not None:
                    yield _sse("error", {"error": _error_payload(event.error)})
        except AppError as exc:
            yield _sse("error", {"error": _error_payload(exc)})
        except Exception:
            logger.exception("chat_stream_failed")
            yield _sse(
                "error",
                {
                    "error": {
                        "code": "internal_error",
                        "message": "An unexpected error occurred.",
                        "details": {},
                        "request_id": get_request_id(),
                    }
                },
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


def _error_payload(error: AppError) -> dict[str, Any]:
    payload = error.to_dict()
    payload["request_id"] = get_request_id()
    return payload
