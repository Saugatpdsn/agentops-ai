"""RAG domain types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.llm.types import LLMResult


@dataclass(frozen=True)
class Chunk:
    """One retrievable chunk of a document."""

    chunk_id: str
    document_id: str
    title: str
    source: str
    text: str
    index: int
    char_start: int
    char_end: int
    content_hash: str
    created_at: str = ""
    mime_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DocumentRecord:
    """Document-level metadata derived from its chunks."""

    document_id: str
    title: str
    source: str
    content_hash: str
    chunk_count: int
    created_at: str
    mime_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IngestResult:
    """Outcome of an idempotent document ingestion."""

    document: DocumentRecord
    created: bool
    replaced: bool
    previous_document_id: str | None
    chunk_size: int
    chunk_overlap: int
    embedding_model: str


@dataclass(frozen=True)
class SearchHit:
    """A chunk plus its similarity score."""

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class SearchResult:
    """Semantic search outcome."""

    query: str
    hits: list[SearchHit]
    top_k: int
    latency_ms: float
    embedding_model: str


@dataclass(frozen=True)
class Citation:
    """A source cited by a grounded answer."""

    marker: int
    chunk: Chunk
    score: float
    excerpt: str


@dataclass(frozen=True)
class CacheInfo:
    """Whether a semantic-cache lookup was used for an answer."""

    hit: bool
    reason: str
    similarity: float | None = None
    age_seconds: float | None = None


@dataclass(frozen=True)
class RAGAnswer:
    """A grounded answer, its citations, and retrieval/LLM metadata."""

    answer: str
    citations: list[Citation]
    retrieved_count: int
    grounded: bool
    retrieval_latency_ms: float
    total_latency_ms: float
    llm: LLMResult | None = None
    cache: CacheInfo | None = None


@dataclass(frozen=True)
class StoreStats:
    """Knowledge base statistics."""

    document_count: int
    chunk_count: int
    collection: str
    chroma_path: str
    embedding_model: str
    embedding_dimension: int | None = None
