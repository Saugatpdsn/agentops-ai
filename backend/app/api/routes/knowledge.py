"""Knowledge base ingestion, document management, and semantic search."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, File, Form, Response, UploadFile

from app.api.deps import RAGServiceDep, SettingsDep
from app.core.errors import InvalidRequestError
from app.rag.loaders import extract_document
from app.schemas import (
    DeleteDocumentResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    IngestDocumentRequest,
    IngestDocumentResponse,
    KnowledgeStatsResponse,
    SearchRequest,
    SearchResponse,
)
from app.schemas.mappers import (
    document_detail_response,
    document_list_response,
    ingest_document_response,
    knowledge_stats_response,
    search_response,
)

router = APIRouter(tags=["knowledge"], prefix="/knowledge")


@router.post(
    "/documents",
    response_model=IngestDocumentResponse,
    status_code=201,
)
async def ingest_document(
    payload: IngestDocumentRequest,
    service: RAGServiceDep,
    response: Response,
) -> IngestDocumentResponse:
    result = await service.ingest(
        title=payload.title,
        content=payload.content,
        source=payload.source,
        metadata=payload.metadata,
        mime_type="text/plain",
    )
    if not result.created:
        response.status_code = 200
    return ingest_document_response(result)


@router.post(
    "/documents/upload",
    response_model=IngestDocumentResponse,
    status_code=201,
)
async def upload_document(
    settings: SettingsDep,
    service: RAGServiceDep,
    response: Response,
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    source: str | None = Form(default=None),
    metadata: str | None = Form(default=None),
) -> IngestDocumentResponse:
    data = await file.read(settings.rag_max_upload_bytes + 1)
    parsed = await asyncio.to_thread(
        extract_document,
        filename=file.filename or "",
        data=data,
        max_bytes=settings.rag_max_upload_bytes,
        title=title,
        source=source,
    )
    result = await service.ingest(
        title=parsed.title,
        content=parsed.text,
        source=parsed.source,
        metadata=_parse_metadata(metadata),
        mime_type=parsed.mime_type,
    )
    if not result.created:
        response.status_code = 200
    return ingest_document_response(result)


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(service: RAGServiceDep) -> DocumentListResponse:
    return document_list_response(await service.list_documents())


@router.get("/documents/{document_id}", response_model=DocumentDetailResponse)
async def get_document(
    document_id: str,
    service: RAGServiceDep,
) -> DocumentDetailResponse:
    record = await service.get_document(document_id)
    chunks = await service.get_document_chunks(document_id)
    return document_detail_response(record, chunks)


@router.delete("/documents/{document_id}", response_model=DeleteDocumentResponse)
async def delete_document(
    document_id: str,
    service: RAGServiceDep,
) -> DeleteDocumentResponse:
    deleted = await service.delete_document(document_id)
    return DeleteDocumentResponse(
        document_id=document_id,
        deleted_chunks=deleted,
        deleted=True,
    )


@router.post("/search", response_model=SearchResponse)
async def search(payload: SearchRequest, service: RAGServiceDep) -> SearchResponse:
    result = await service.search(
        payload.query,
        top_k=payload.top_k,
        source=payload.source,
        document_ids=payload.document_ids,
    )
    return search_response(result)


@router.get("/stats", response_model=KnowledgeStatsResponse)
async def stats(
    service: RAGServiceDep,
    settings: SettingsDep,
) -> KnowledgeStatsResponse:
    return knowledge_stats_response(await service.stats(), settings)


def _parse_metadata(raw: str | None) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise InvalidRequestError(
            "The metadata form field must be a JSON object.",
            details={"field": "metadata"},
        ) from exc
    if not isinstance(value, dict):
        raise InvalidRequestError(
            "The metadata form field must be a JSON object.",
            details={"field": "metadata"},
        )
    return value
