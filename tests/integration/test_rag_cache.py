"""Integration tests for RAG + semantic cache behavior."""

from __future__ import annotations

import pytest
from tests.fakes import FakeEmbeddings, FakeLLMService, FakeVectorCacheStore, make_result

from app.cache.service import SemanticCacheService
from app.core.config import Settings
from app.llm.types import ConversationTurn, ModelRole
from app.rag.service import RAGService
from app.rag.store import ChromaChunkStore


def _settings(tmp_path, **overrides) -> Settings:
    values = {
        "_env_file": None,
        "rag_enabled": True,
        "chroma_path": str(tmp_path / "chroma"),
        "chroma_collection": "rag_cache_tests",
        "embedding_model": "test/hash-64",
        "rag_chunk_size": 220,
        "rag_chunk_overlap": 40,
        "rag_top_k": 3,
        "openrouter_model": "test/primary",
        "openrouter_answer_model": "test/answer",
        "semantic_cache_enabled": True,
        "semantic_cache_prompt_version": "test-v1",
        "semantic_cache_similarity_threshold": 0.9,
    }
    values.update(overrides)
    return Settings(**values)


def _service(tmp_path, **overrides):
    settings = _settings(tmp_path, **overrides)
    embeddings = FakeEmbeddings()
    store = ChromaChunkStore(settings, embeddings)
    llm = FakeLLMService(
        result=make_result(
            text="Refunds are available within 30 days [1].",
            role=ModelRole.ANSWER,
        )
    )
    vector_store = FakeVectorCacheStore()
    cache = SemanticCacheService(settings, embeddings, store=vector_store)
    return RAGService(settings, store, embeddings, llm, cache), llm, vector_store


async def test_second_identical_answer_is_served_from_cache(tmp_path) -> None:
    service, llm, cache_store = _service(tmp_path)
    try:
        await service.ingest(
            title="Refunds",
            content="Refund policy: return items within 30 days.",
            source="refunds.md",
        )

        first = await service.answer("What is the refund policy?")
        second = await service.answer("What is the refund policy?")

        assert first.cache is not None
        assert first.cache.hit is False
        assert first.cache.reason == "miss"
        assert first.llm is not None
        assert llm.chat_calls == 1
        assert cache_store.stores == 1

        assert second.cache is not None
        assert second.cache.hit is True
        assert second.cache.reason == "hit"
        assert second.cache.similarity == pytest.approx(1.0)
        assert second.cache.age_seconds is not None
        assert second.llm is None
        assert llm.chat_calls == 1
        assert second.answer == first.answer
        assert second.grounded is True
        assert len(second.citations) == 1
        assert second.citations[0].chunk.source == "refunds.md"
        assert second.citations[0].marker == 1
        assert cache_store.hits == 1
    finally:
        await service.aclose()


async def test_generation_parameters_are_part_of_the_cache_key(tmp_path) -> None:
    service, llm, cache_store = _service(tmp_path)
    try:
        await service.ingest(
            title="Refunds",
            content="Refund policy: return items within 30 days.",
            source="refunds.md",
        )

        first = await service.answer("What is the refund policy?", max_tokens=128)
        second = await service.answer("What is the refund policy?", max_tokens=256)

        assert first.cache is not None and first.cache.reason == "miss"
        assert second.cache is not None and second.cache.reason == "miss"
        assert llm.chat_calls == 2
        assert cache_store.stores == 2
        searches = [
            record["params_hash"] for record in cache_store.records.values()
        ]
        assert len(set(searches)) == 2
    finally:
        await service.aclose()


async def test_history_bypasses_the_cache(tmp_path) -> None:
    service, llm, cache_store = _service(tmp_path)
    try:
        await service.ingest(
            title="Refunds",
            content="Refund policy: return items within 30 days.",
            source="refunds.md",
        )
        history = [
            ConversationTurn(role="user", content="Tell me about returns."),
            ConversationTurn(role="assistant", content="Sure."),
        ]

        answer = await service.answer("What is the refund policy?", history=history)

        assert answer.cache is not None
        assert answer.cache.hit is False
        assert answer.cache.reason == "bypassed_history"
        assert answer.llm is not None
        assert llm.chat_calls == 1
        assert cache_store.stores == 0
    finally:
        await service.aclose()


async def test_cache_disabled_leaves_answers_uncached(tmp_path) -> None:
    service, llm, cache_store = _service(tmp_path, semantic_cache_enabled=False)
    try:
        await service.ingest(
            title="Refunds",
            content="Refund policy: return items within 30 days.",
            source="refunds.md",
        )

        first = await service.answer("What is the refund policy?")
        second = await service.answer("What is the refund policy?")

        assert first.cache is not None
        assert first.cache.reason == "disabled"
        assert second.cache is not None
        assert second.cache.reason == "disabled"
        assert llm.chat_calls == 2
        assert cache_store.search_calls == 0
        assert cache_store.stores == 0
    finally:
        await service.aclose()


async def test_invalid_cached_payload_is_ignored(tmp_path) -> None:
    service, llm, cache_store = _service(tmp_path)
    try:
        await service.ingest(
            title="Refunds",
            content="Refund policy: return items within 30 days.",
            source="refunds.md",
        )
        first = await service.answer("What is the refund policy?")
        assert first.cache is not None and first.cache.reason == "miss"

        key = next(iter(cache_store.records))
        cache_store.records[key]["payload"] = {
            "answer": "stale",
            "citations": "not-a-list",
        }

        second = await service.answer("What is the refund policy?")

        assert second.cache is not None
        assert second.cache.reason == "invalid_payload"
        assert second.llm is not None
        assert llm.chat_calls == 2
        assert second.answer != "stale"
    finally:
        await service.aclose()


async def test_no_evidence_answers_are_not_cached(tmp_path) -> None:
    service, llm, cache_store = _service(tmp_path)
    try:
        answer = await service.answer("What is the refund policy?")

        assert answer.cache is None
        assert answer.llm is None
        assert llm.chat_calls == 0
        assert cache_store.stores == 0
    finally:
        await service.aclose()
