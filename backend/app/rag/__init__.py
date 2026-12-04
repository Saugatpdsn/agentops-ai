"""Phase 2 local RAG package."""

from __future__ import annotations

from typing import Any

__all__ = ["ChromaChunkStore", "RAGService"]


def __getattr__(name: str) -> Any:
    """Import heavy RAG classes lazily to avoid package import cycles."""

    if name == "RAGService":
        from app.rag.service import RAGService

        return RAGService
    if name == "ChromaChunkStore":
        from app.rag.store import ChromaChunkStore

        return ChromaChunkStore
    raise AttributeError(name)
