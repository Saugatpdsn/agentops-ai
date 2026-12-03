from __future__ import annotations

import pytest
from tests.fakes import FakeEmbeddings, FakeLLMService, make_result

from app.core.config import Settings
from app.core.errors import (
    DocumentNotFoundError,
    DocumentTooLargeError,
    EmptyDocumentError,
    InvalidRequestError,
    RagDisabledError,
)
from app.llm.types import ModelRole
from app.rag.service import RAGService
from app.rag.store import ChromaChunkStore


def _settings(tmp_path, **overrides) -> Settings:
    values = {
        "_env_file": None,
        "rag_enabled": True,
        "chroma_path": str(tmp_path / "chroma"),
        "chroma_collection": "rag_service_tests",
        "embedding_model": "test/hash-64",
        "rag_chunk_size": 220,
        "rag_chunk_overlap": 40,
        "rag_top_k": 3,
    }
    values.update(overrides)
    return Settings(**values)


def _service(tmp_path, *, text: str = "Refunds are available within 30 days [1].", **overrides):
    settings = _settings(tmp_path, **overrides)
    embeddings = FakeEmbeddings()
    store = ChromaChunkStore(settings, embeddings)
    llm = FakeLLMService(
        result=make_result(text=text, role=ModelRole.ANSWER),
    )
    return RAGService(settings, store, embeddings, llm), llm


async def test_ingest_is_idempotent_for_identical_content(tmp_path) -> None:
    service, _ = _service(tmp_path)
    try:
        first = await service.ingest(
            title="Refund policy",
            content="Refunds are available within 30 days of purchase.",
            source="policy.md",
            metadata={"team": "support"},
        )
        second = await service.ingest(
            title="Refund policy",
            content="Refunds are available within 30 days of purchase.",
            source="policy.md",
            metadata={"team": "support"},
        )

        assert first.created is True
        assert first.document.chunk_count >= 1
        assert second.created is False
        assert second.document.document_id == first.document.document_id
        assert first.document.metadata == {"team": "support"}
    finally:
        await service.aclose()


async def test_reingesting_same_source_replaces_old_document(tmp_path) -> None:
    service, _ = _service(tmp_path)
    try:
        first = await service.ingest(
            title="Policy",
            content="The alphauniqueterm policy is active.",
            source="policy.md",
        )
        second = await service.ingest(
            title="Policy",
            content="The betauniqueterm policy is active.",
            source="policy.md",
        )

        assert second.created is True
        assert second.replaced is True
        assert second.previous_document_id == first.document.document_id
        assert second.document.document_id != first.document.document_id
        hits = await service.search("alphauniqueterm", top_k=5)
        assert all(hit.chunk.document_id != first.document.document_id for hit in hits.hits)
        assert len(await service.list_documents()) == 1
    finally:
        await service.aclose()


async def test_search_returns_citations_with_offsets(tmp_path) -> None:
    service, _ = _service(tmp_path)
    try:
        await service.ingest(
            title="Refunds",
            content="Refund policy: return items within 30 days. Shipping is free.",
            source="refunds.md",
        )
        result = await service.search("refund policy", top_k=2)

        assert result.query == "refund policy"
        assert result.top_k == 2
        assert result.embedding_model == "test/hash-64"
        assert result.hits
        chunk = result.hits[0].chunk
        assert chunk.title == "Refunds"
        assert chunk.source == "refunds.md"
        assert chunk.metadata == {}
        assert 0 < chunk.char_end <= len(
            "Refund policy: return items within 30 days. Shipping is free."
        )
    finally:
        await service.aclose()


async def test_answer_uses_context_and_returns_only_cited_sources(tmp_path) -> None:
    service, llm = _service(tmp_path, text="Refunds are available within 30 days [1].")
    try:
        await service.ingest(
            title="Refunds",
            content="Refund policy: return items within 30 days.",
            source="refunds.md",
        )
        answer = await service.answer("What is the refund policy?")

        assert answer.answer == "Refunds are available within 30 days [1]."
        assert answer.grounded is True
        assert answer.retrieved_count == 1
        assert len(answer.citations) == 1
        assert answer.citations[0].marker == 1
        assert answer.citations[0].chunk.source == "refunds.md"
        assert answer.llm is not None
        assert answer.llm.role is ModelRole.ANSWER
        assert llm.chat_kwargs is not None
        assert "SOURCES" in llm.chat_kwargs["message"]
        assert "[1] Refunds (source: refunds.md)" in llm.chat_kwargs["message"]
    finally:
        await service.aclose()


async def test_answer_without_evidence_skips_the_llm(tmp_path) -> None:
    service, llm = _service(tmp_path)
    try:
        answer = await service.answer("What is the refund policy?")

        assert answer.grounded is False
        assert answer.citations == []
        assert answer.llm is None
        assert "could not find relevant information" in answer.answer
        assert llm.chat_kwargs is None
    finally:
        await service.aclose()


async def test_answer_without_citations_is_not_grounded(tmp_path) -> None:
    service, _ = _service(tmp_path, text="I think it is thirty days.")
    try:
        await service.ingest(
            title="Refunds",
            content="Refund policy: return items within 30 days.",
            source="refunds.md",
        )
        answer = await service.answer("What is the refund policy?")
        assert answer.grounded is False
        assert answer.citations == []
    finally:
        await service.aclose()


async def test_document_lifecycle_and_stats(tmp_path) -> None:
    service, _ = _service(tmp_path)
    try:
        ingested = await service.ingest(
            title="Guide",
            content="A guide to semantic search and citations.",
            source="guide.md",
        )
        document_id = ingested.document.document_id

        document = await service.get_document(document_id)
        assert document.title == "Guide"
        chunks = await service.get_document_chunks(document_id)
        assert len(chunks) == document.chunk_count

        stats = await service.stats()
        assert stats.document_count == 1
        assert stats.chunk_count == document.chunk_count

        deleted = await service.delete_document(document_id)
        assert deleted == document.chunk_count
        with pytest.raises(DocumentNotFoundError):
            await service.get_document(document_id)
        with pytest.raises(DocumentNotFoundError):
            await service.delete_document(document_id)
    finally:
        await service.aclose()


async def test_invalid_ingestion_inputs_are_rejected(tmp_path) -> None:
    service, _ = _service(tmp_path, rag_max_document_chars=1000)
    try:
        with pytest.raises(EmptyDocumentError):
            await service.ingest(title="Empty", content="   ", source="empty.md")
        with pytest.raises(InvalidRequestError):
            await service.ingest(title=" ", content="text", source="x.md")
        with pytest.raises(InvalidRequestError):
            await service.ingest(
                title="Nested",
                content="text",
                source="nested.md",
                metadata={"nested": {"unsupported": "value"}},
            )
        with pytest.raises(DocumentTooLargeError):
            await service.ingest(
                title="Huge",
                content="x" * 2000,
                source="huge.md",
            )
    finally:
        await service.aclose()


async def test_rag_disabled_guards_all_operations(tmp_path) -> None:
    service, _ = _service(tmp_path, rag_enabled=False)
    try:
        with pytest.raises(RagDisabledError):
            await service.list_documents()
        ok, detail = await service.health()
        assert ok is False
        assert detail == "disabled"
    finally:
        await service.aclose()
