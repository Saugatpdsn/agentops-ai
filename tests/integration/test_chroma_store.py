from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import pytest
from tests.fakes import FakeEmbeddings

from app.core.config import Settings
from app.core.errors import KnowledgeBaseUnavailableError
from app.rag.chunking import chunk_text, content_hash
from app.rag.store import ChromaChunkStore


def _settings(tmp_path, **overrides) -> Settings:
    values = {
        "_env_file": None,
        "rag_enabled": True,
        "chroma_path": str(tmp_path / "chroma"),
        "chroma_collection": "test_documents",
        "embedding_model": "test/hash-64",
        "rag_chunk_size": 160,
        "rag_chunk_overlap": 30,
    }
    values.update(overrides)
    return Settings(**values)


def _chunks(text: str, *, document_id: str = "doc_a", source: str = "a.md"):
    created_at = datetime.now(UTC).isoformat()
    return [
        replace(chunk, created_at=created_at, mime_type="text/markdown")
        for chunk in chunk_text(
            text,
            document_id=document_id,
            title="A document",
            source=source,
            content_hash_value=content_hash(text),
            chunk_size=160,
            overlap=30,
            metadata={"category": "policy"},
        )
    ]


async def test_store_round_trip_search_and_stats(tmp_path) -> None:
    store = ChromaChunkStore(_settings(tmp_path), FakeEmbeddings())
    chunks = _chunks(
        "Refund policy allows returns within 30 days. "
        "Shipping damage must be reported within seven days. " * 4
    )
    try:
        await store.add_chunks(chunks, created_at=chunks[0].created_at)

        document = await store.get_document("doc_a")
        assert document is not None
        assert document.document_id == "doc_a"
        assert document.chunk_count == len(chunks)
        assert document.metadata == {"category": "policy"}
        assert document.mime_type == "text/markdown"

        hits = await store.search("refund policy", top_k=3)
        assert hits
        assert hits[0].chunk.document_id == "doc_a"
        assert 0 < hits[0].score <= 1

        stats = await store.stats()
        assert stats.document_count == 1
        assert stats.chunk_count == len(chunks)
        assert stats.embedding_dimension == 64

        assert await store.health() == (True, f"{len(chunks)} chunks in test_documents")
    finally:
        await store.aclose()


async def test_store_filters_and_deletes(tmp_path) -> None:
    store = ChromaChunkStore(_settings(tmp_path), FakeEmbeddings())
    first = _chunks("Alpha refund policy.", document_id="doc_a", source="a.md")
    second = _chunks("Beta shipping policy.", document_id="doc_b", source="b.md")
    try:
        await store.add_chunks(first, created_at=first[0].created_at)
        await store.add_chunks(second, created_at=second[0].created_at)

        only_second = await store.search("policy", top_k=10, document_ids=["doc_b"])
        assert [hit.chunk.document_id for hit in only_second] == ["doc_b"]

        only_first = await store.search("policy", top_k=10, source="a.md")
        assert [hit.chunk.document_id for hit in only_first] == ["doc_a"]

        assert len(await store.list_documents()) == 2
        assert (await store.find_by_source("a.md"))[0].document_id == "doc_a"

        deleted_docs, deleted_chunks = await store.delete_by_source("a.md")
        assert deleted_docs == ["doc_a"]
        assert deleted_chunks == len(first)
        assert [record.document_id for record in await store.list_documents()] == ["doc_b"]

        assert await store.delete_document("doc_b") == len(second)
        assert await store.delete_document("missing") == 0
    finally:
        await store.aclose()


async def test_store_rejects_embedding_model_mismatch(tmp_path) -> None:
    settings = _settings(tmp_path)
    store = ChromaChunkStore(settings, FakeEmbeddings())
    chunks = _chunks("A document that creates the collection.")
    await store.add_chunks(chunks, created_at=chunks[0].created_at)
    await store.aclose()

    mismatched = ChromaChunkStore(
        settings.model_copy(update={"embedding_model": "other/model"}),
        FakeEmbeddings(),
    )
    try:
        with pytest.raises(KnowledgeBaseUnavailableError):
            await mismatched.stats()
    finally:
        await mismatched.aclose()


async def test_health_reports_new_collection(tmp_path) -> None:
    store = ChromaChunkStore(_settings(tmp_path), FakeEmbeddings())
    try:
        assert await store.health() == (True, "0 chunks in test_documents")
    finally:
        await store.aclose()
