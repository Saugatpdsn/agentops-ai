"""Grounded RAG query endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import RAGServiceDep
from app.llm.types import ConversationTurn
from app.schemas import RAGQueryRequest, RAGQueryResponse
from app.schemas.mappers import rag_query_response

router = APIRouter(tags=["rag"], prefix="/rag")


@router.post("/query", response_model=RAGQueryResponse)
async def query(payload: RAGQueryRequest, service: RAGServiceDep) -> RAGQueryResponse:
    history = [
        ConversationTurn(role=turn.role, content=turn.content)
        for turn in payload.history
    ]
    answer = await service.answer(
        payload.question,
        top_k=payload.top_k,
        source=payload.source,
        document_ids=payload.document_ids,
        history=history,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )
    return rag_query_response(answer)
