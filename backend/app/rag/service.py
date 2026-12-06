"""RAG orchestration: ingestion, retrieval, and grounded answering."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from app.cache.service import SemanticCacheService
from app.cache.types import CacheLookup
from app.core.config import Settings
from app.core.errors import (
    DocumentNotFoundError,
    DocumentTooLargeError,
    EmptyDocumentError,
    InvalidRequestError,
    RagDisabledError,
)
from app.core.logging import get_logger
from app.llm.service import OpenRouterLLMService
from app.llm.types import ConversationTurn, ModelRole
from app.observability.service import ObservabilityService
from app.rag.chunking import chunk_text, content_hash, normalize_text
from app.rag.embeddings import EmbeddingProvider
from app.rag.prompts import (
    NO_EVIDENCE_ANSWER,
    SYSTEM_PROMPT,
    build_citations,
    build_grounded_prompt,
)
from app.rag.store import ChromaChunkStore
from app.rag.types import (
    CacheInfo,
    Chunk,
    Citation,
    DocumentRecord,
    IngestResult,
    RAGAnswer,
    SearchHit,
    SearchResult,
    StoreStats,
)

logger = get_logger(__name__)


class RAGService:
    """Application service for the Phase 2 knowledge base."""

    def __init__(
        self,
        settings: Settings,
        store: ChromaChunkStore,
        embeddings: EmbeddingProvider,
        llm_service: OpenRouterLLMService,
        cache: SemanticCacheService | None = None,
        observability: ObservabilityService | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._embeddings = embeddings
        self._llm = llm_service
        self._cache = cache
        self._observability = observability or ObservabilityService(settings, enabled=False)
        self._ingest_lock = asyncio.Lock()

    @property
    def store(self) -> ChromaChunkStore:
        return self._store

    @property
    def embedding_model(self) -> str:
        return self._embeddings.model_name

    def assert_enabled(self) -> None:
        if not self._settings.rag_enabled:
            raise RagDisabledError(
                "RAG is disabled. Set RAG_ENABLED=true to enable the knowledge base."
            )

    async def ingest(
        self,
        *,
        title: str,
        content: str,
        source: str,
        metadata: dict[str, Any] | None = None,
        mime_type: str | None = None,
    ) -> IngestResult:
        self.assert_enabled()
        clean_title = title.strip()
        clean_source = source.strip()
        if not clean_title:
            raise InvalidRequestError("Document title must not be empty.")
        if not clean_source:
            raise InvalidRequestError("Document source must not be empty.")
        if len(clean_title) > 300:
            raise InvalidRequestError("Document title exceeds 300 characters.")
        if len(clean_source) > 500:
            raise InvalidRequestError("Document source exceeds 500 characters.")

        normalized = normalize_text(content)
        if not normalized:
            raise EmptyDocumentError("The document contains no readable text.")
        if len(normalized) > self._settings.rag_max_document_chars:
            raise DocumentTooLargeError(
                "The document exceeds the configured text limit.",
                details={
                    "max_chars": self._settings.rag_max_document_chars,
                    "actual_chars": len(normalized),
                },
            )
        clean_metadata = _validate_metadata(metadata)
        digest = content_hash(normalized)
        document_id = _document_id(clean_source, digest)

        async with self._ingest_lock:
            existing = await self._store.find_by_source(clean_source)
            same = next(
                (record for record in existing if record.document_id == document_id),
                None,
            )
            if same is not None:
                return IngestResult(
                    document=same,
                    created=False,
                    replaced=False,
                    previous_document_id=None,
                    chunk_size=self._settings.rag_chunk_size,
                    chunk_overlap=self._settings.rag_chunk_overlap,
                    embedding_model=self.embedding_model,
                )

            chunks = chunk_text(
                normalized,
                document_id=document_id,
                title=clean_title,
                source=clean_source,
                content_hash_value=digest,
                chunk_size=self._settings.rag_chunk_size,
                overlap=self._settings.rag_chunk_overlap,
                metadata=clean_metadata,
            )
            if not chunks:
                raise EmptyDocumentError("The document produced no text chunks.")

            created_at = datetime.now(UTC).isoformat()
            chunks = [
                replace(chunk, created_at=created_at, mime_type=mime_type)
                for chunk in chunks
            ]
            await self._store.add_chunks(
                chunks,
                created_at=created_at,
                mime_type=mime_type,
            )

            previous_document_id: str | None = None
            for old in existing:
                if old.document_id == document_id:
                    continue
                if previous_document_id is None:
                    previous_document_id = old.document_id
                try:
                    await self._store.delete_document(old.document_id)
                except Exception as exc:  # pragma: no cover - local cleanup guard
                    logger.warning(
                        "rag_old_document_cleanup_failed",
                        extra={
                            "source": clean_source,
                            "document_id": old.document_id,
                            "error": type(exc).__name__,
                        },
                    )

            record = DocumentRecord(
                document_id=document_id,
                title=clean_title,
                source=clean_source,
                content_hash=digest,
                chunk_count=len(chunks),
                created_at=created_at,
                mime_type=mime_type,
                metadata=clean_metadata,
            )
            logger.info(
                "rag_document_ingested",
                extra={
                    "document_id": document_id,
                    "chunks": len(chunks),
                    "characters": len(normalized),
                    "replaced": bool(existing),
                    "embedding_model": self.embedding_model,
                },
            )
            return IngestResult(
                document=record,
                created=True,
                replaced=bool(existing),
                previous_document_id=previous_document_id,
                chunk_size=self._settings.rag_chunk_size,
                chunk_overlap=self._settings.rag_chunk_overlap,
                embedding_model=self.embedding_model,
            )

    async def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        source: str | None = None,
        document_ids: Sequence[str] | None = None,
        min_similarity: float | None = None,
    ) -> SearchResult:
        self.assert_enabled()
        clean_query = query.strip()
        if not clean_query:
            raise InvalidRequestError("Search query must not be empty.")
        effective_top_k = min(
            self._settings.rag_top_k if top_k is None else top_k,
            self._settings.rag_max_top_k,
        )
        if effective_top_k < 1:
            raise InvalidRequestError("top_k must be at least 1.")
        clean_ids = [str(value).strip() for value in (document_ids or []) if str(value).strip()]
        threshold = (
            self._settings.rag_min_similarity if min_similarity is None else min_similarity
        )
        started = time.perf_counter()
        with self._observability.span(
            "rag.retrieval",
            kind="retriever",
            attributes={
                "rag.top_k": effective_top_k,
                "rag.query_chars": len(clean_query),
                "rag.source_filter": bool(source),
                "rag.document_filter_count": len(clean_ids),
                "rag.min_similarity": threshold,
            },
            input={"query": clean_query} if self._observability.capture_content else None,
            metadata={"embedding_model": self.embedding_model},
        ) as span:
            try:
                hits = await self._store.search(
                    clean_query,
                    top_k=effective_top_k,
                    source=source.strip() if source else None,
                    document_ids=clean_ids or None,
                    min_similarity=threshold,
                )
            except Exception as exc:
                latency_ms = round((time.perf_counter() - started) * 1000, 2)
                span.record_error(exc)
                self._observability.record_retrieval(
                    hits=0, top_k=effective_top_k, latency_ms=latency_ms
                )
                self._observability.record_retrieval_error()
                raise

            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            span.set_attribute("rag.hits", len(hits))
            span.set_attribute("rag.latency_ms", latency_ms)
            span.set_output(
                [{"chunk_id": hit.chunk.chunk_id, "score": hit.score} for hit in hits]
            )
            span.set_status(True)
            self._observability.record_retrieval(
                hits=len(hits), top_k=effective_top_k, latency_ms=latency_ms
            )
            logger.info(
                "rag_search_completed",
                extra={
                    "query_chars": len(clean_query),
                    "top_k": effective_top_k,
                    "hits": len(hits),
                    "latency_ms": latency_ms,
                },
            )
            return SearchResult(
                query=clean_query,
                hits=hits,
                top_k=effective_top_k,
                latency_ms=latency_ms,
                embedding_model=self.embedding_model,
            )

    async def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        source: str | None = None,
        document_ids: Sequence[str] | None = None,
        history: Sequence[ConversationTurn] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> RAGAnswer:
        """Answer with retrieval, optional caching, and a grounded LLM call."""

        self.assert_enabled()
        with self._observability.span(
            "rag.answer",
            kind="chain",
            attributes={
                "rag.history_turns": len(history),
                "rag.cache_enabled": self._cache is not None and self._cache.enabled,
                "rag.requested_top_k": top_k,
            },
            input={"question": question} if self._observability.capture_content else None,
            metadata={"embedding_model": self.embedding_model},
        ) as span:
            try:
                result = await self._answer(
                    question,
                    top_k=top_k,
                    source=source,
                    document_ids=document_ids,
                    history=history,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception as exc:
                span.record_error(exc)
                raise
            span.set_attribute("rag.retrieved_count", result.retrieved_count)
            span.set_attribute("rag.citations", len(result.citations))
            span.set_attribute("rag.grounded", result.grounded)
            span.set_attribute("rag.latency_ms", result.total_latency_ms)
            span.set_attribute(
                "rag.cache_hit", bool(result.cache.hit) if result.cache else False
            )
            span.set_attribute(
                "rag.cache_reason",
                result.cache.reason if result.cache else "disabled",
            )
            span.set_output(result.answer)
            span.set_status(True)
            return result

    async def _answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        source: str | None = None,
        document_ids: Sequence[str] | None = None,
        history: Sequence[ConversationTurn] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> RAGAnswer:
        self.assert_enabled()
        started = time.perf_counter()
        search_result = await self.search(
            question,
            top_k=top_k,
            source=source,
            document_ids=document_ids,
        )

        if not search_result.hits:
            total_ms = round((time.perf_counter() - started) * 1000, 2)
            return RAGAnswer(
                answer=NO_EVIDENCE_ANSWER,
                citations=[],
                retrieved_count=0,
                grounded=False,
                retrieval_latency_ms=search_result.latency_ms,
                total_latency_ms=total_ms,
                llm=None,
            )

        prompt, used = build_grounded_prompt(
            question,
            search_result.hits,
            max_context_chars=self._settings.rag_max_context_chars,
        )
        effective_temperature = (
            self._settings.openrouter_default_temperature
            if temperature is None
            else temperature
        )
        effective_max_tokens = (
            self._settings.rag_answer_max_tokens if max_tokens is None else max_tokens
        )
        context_hash = _context_hash(used)
        params_hash = _params_hash(effective_temperature, effective_max_tokens)

        cache_lookup: CacheLookup | None = None
        cache_info: CacheInfo | None = None
        if self._cache is not None:
            if history:
                cache_info = CacheInfo(hit=False, reason="bypassed_history")
            else:
                cache_lookup = await self._cache.lookup(
                    "rag",
                    question,
                    context_hash=context_hash,
                    params_hash=params_hash,
                )
                if cache_lookup.hit and cache_lookup.record is not None:
                    cached = _answer_from_cache(cache_lookup, search_result, started)
                    if cached is not None:
                        logger.info(
                            "rag_answer_cache_hit",
                            extra={
                                "similarity": round(cache_lookup.similarity or 0.0, 4),
                                "retrieved": len(search_result.hits),
                                "latency_ms": cached.total_latency_ms,
                            },
                        )
                        return cached
                cache_info = CacheInfo(
                    hit=False,
                    reason=(
                        "invalid_payload"
                        if cache_lookup.hit
                        else cache_lookup.reason
                    ),
                    similarity=cache_lookup.similarity,
                )

        llm_result = await self._llm.chat(
            ModelRole.ANSWER,
            prompt,
            system=SYSTEM_PROMPT,
            history=history,
            temperature=effective_temperature,
            max_tokens=effective_max_tokens,
        )
        citations = build_citations(
            llm_result.text,
            used,
            excerpt_chars=self._settings.rag_citation_excerpt_chars,
        )
        total_ms = round((time.perf_counter() - started) * 1000, 2)
        answer = RAGAnswer(
            answer=llm_result.text,
            citations=citations,
            retrieved_count=len(search_result.hits),
            grounded=bool(citations),
            retrieval_latency_ms=search_result.latency_ms,
            total_latency_ms=total_ms,
            llm=llm_result,
            cache=cache_info,
        )
        if self._cache is not None and not history:
            await self._cache.store(
                "rag",
                question,
                context_hash=context_hash,
                params_hash=params_hash,
                payload=_cache_payload(answer),
                vector=cache_lookup.vector if cache_lookup is not None else None,
            )
        logger.info(
            "rag_answer_completed",
            extra={
                "retrieved": len(search_result.hits),
                "sources_in_prompt": len(used),
                "citations": len(citations),
                "grounded": bool(citations),
                "model": llm_result.model,
                "total_tokens": llm_result.usage.total_tokens,
                "cost_credits": llm_result.usage.cost_credits,
                "latency_ms": total_ms,
                "cache_reason": cache_info.reason if cache_info else "disabled",
            },
        )
        return answer

    async def list_documents(self) -> list[DocumentRecord]:
        self.assert_enabled()
        return await self._store.list_documents()

    async def get_document(self, document_id: str) -> DocumentRecord:
        self.assert_enabled()
        record = await self._store.get_document(document_id)
        if record is None:
            raise DocumentNotFoundError(
                "Document not found.",
                details={"document_id": document_id},
            )
        return record

    async def get_document_chunks(self, document_id: str) -> list[Chunk]:
        self.assert_enabled()
        chunks = await self._store.get_chunks(document_id)
        if not chunks:
            raise DocumentNotFoundError(
                "Document not found.",
                details={"document_id": document_id},
            )
        return chunks

    async def delete_document(self, document_id: str) -> int:
        self.assert_enabled()
        deleted = await self._store.delete_document(document_id)
        if deleted == 0:
            raise DocumentNotFoundError(
                "Document not found.",
                details={"document_id": document_id},
            )
        logger.info(
            "rag_document_deleted",
            extra={"document_id": document_id, "chunks": deleted},
        )
        return deleted

    async def stats(self) -> StoreStats:
        self.assert_enabled()
        return await self._store.stats()

    async def health(self) -> tuple[bool, str]:
        if not self._settings.rag_enabled:
            return False, "disabled"
        return await self._store.health()

    async def aclose(self) -> None:
        await self._store.aclose()
        await self._embeddings.aclose()


def _context_hash(used: list[tuple[int, SearchHit]]) -> str:
    parts = [
        f"{marker}:{hit.chunk.chunk_id}:{hit.chunk.content_hash}"
        for marker, hit in used
    ]
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:24]


def _params_hash(temperature: float, max_tokens: int | None) -> str:
    return hashlib.sha256(f"{temperature}\0{max_tokens}".encode()).hexdigest()[:16]


def _citation_payload(citation: Citation) -> dict[str, Any]:
    chunk = citation.chunk
    return {
        "marker": citation.marker,
        "score": citation.score,
        "excerpt": citation.excerpt,
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "title": chunk.title,
        "source": chunk.source,
        "chunk_index": chunk.index,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "content_hash": chunk.content_hash,
        "text": chunk.text,
        "created_at": chunk.created_at,
        "mime_type": chunk.mime_type,
        "metadata": chunk.metadata,
    }


def _cache_payload(answer: RAGAnswer) -> dict[str, Any]:
    llm = answer.llm
    return {
        "answer": answer.answer,
        "grounded": answer.grounded,
        "retrieved_count": answer.retrieved_count,
        "citations": [_citation_payload(citation) for citation in answer.citations],
        "model": llm.model if llm is not None else None,
        "requested_model": llm.requested_model if llm is not None else None,
        "generated_at": datetime.now(UTC).isoformat(),
    }


def _answer_from_cache(
    lookup: CacheLookup,
    search_result: SearchResult,
    started: float,
) -> RAGAnswer | None:
    record = lookup.record
    if record is None:
        return None
    try:
        payload = record.payload
        citations: list[Citation] = []
        raw_citations = payload.get("citations", [])
        if not isinstance(raw_citations, list):
            raise ValueError("citations must be a list")
        for item in raw_citations:
            if not isinstance(item, dict):
                raise ValueError("citation must be an object")
            metadata = item.get("metadata")
            citations.append(
                Citation(
                    marker=int(item["marker"]),
                    chunk=Chunk(
                        chunk_id=str(item["chunk_id"]),
                        document_id=str(item["document_id"]),
                        title=str(item["title"]),
                        source=str(item["source"]),
                        text=str(item.get("text", "")),
                        index=int(item.get("chunk_index", 0)),
                        char_start=int(item.get("char_start", 0)),
                        char_end=int(item.get("char_end", 0)),
                        content_hash=str(item.get("content_hash", "")),
                        created_at=str(item.get("created_at", "")),
                        mime_type=item.get("mime_type"),
                        metadata=metadata if isinstance(metadata, dict) else {},
                    ),
                    score=float(item["score"]),
                    excerpt=str(item["excerpt"]),
                )
            )
        age_seconds = (
            max(0.0, time.time() - record.created_at)
            if record.created_at > 0
            else None
        )
        return RAGAnswer(
            answer=str(payload["answer"]),
            citations=citations,
            retrieved_count=int(payload.get("retrieved_count", len(search_result.hits))),
            grounded=bool(payload.get("grounded", bool(citations))),
            retrieval_latency_ms=search_result.latency_ms,
            total_latency_ms=round((time.perf_counter() - started) * 1000, 2),
            llm=None,
            cache=CacheInfo(
                hit=True,
                reason="hit",
                similarity=lookup.similarity,
                age_seconds=age_seconds,
            ),
        )
    except (KeyError, TypeError, ValueError):
        logger.warning(
            "semantic_cache_payload_invalid",
            extra={"key": record.key},
        )
        return None


def _document_id(source: str, digest: str) -> str:
    return "doc_" + hashlib.sha256(f"{source}\0{digest}".encode()).hexdigest()[:24]


def _validate_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    if not metadata:
        return {}
    if len(metadata) > 25:
        raise InvalidRequestError("Document metadata supports at most 25 keys.")
    clean: dict[str, Any] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or not key.strip() or len(key) > 64:
            raise InvalidRequestError(
                "Metadata keys must be non-empty strings of at most 64 characters."
            )
        if isinstance(value, bool | int):
            clean[key] = value
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise InvalidRequestError(
                    "Metadata numeric values must be finite.",
                    details={"key": key},
                )
            clean[key] = value
        elif isinstance(value, str):
            if len(value) > 1000:
                raise InvalidRequestError(
                    "Metadata string values must be at most 1000 characters.",
                    details={"key": key},
                )
            clean[key] = value
        else:
            raise InvalidRequestError(
                "Metadata values must be strings, numbers, or booleans.",
                details={"key": key, "type": type(value).__name__},
            )
    encoded = json.dumps(clean, ensure_ascii=False, default=str)
    if len(encoded) > 5000:
        raise InvalidRequestError("Document metadata exceeds the 5000-character limit.")
    return clean
