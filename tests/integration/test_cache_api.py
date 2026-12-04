"""Integration tests for the Phase 5 cache API and RAG cache metadata."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient
from tests.fakes import (
    FakeEmbeddings,
    FakeLLMService,
    FakeVectorCacheStore,
    make_result,
)

from app.api.deps import get_cache_service
from app.cache.service import SemanticCacheService
from app.core.config import Settings
from app.llm.types import ModelRole
from app.main import create_app
from app.rag.service import RAGService
from app.rag.store import ChromaChunkStore


def _settings(tmp_path=None, **overrides) -> Settings:
    values = {
        "_env_file": None,
        "environment": "test",
        "openrouter_api_key": "test-key",
        "openrouter_model": "test/primary",
        "openrouter_validate_models": False,
        "rag_enabled": False,
        "mcp_enabled": False,
        "semantic_cache_enabled": True,
        "semantic_cache_prompt_version": "test-v1",
        "semantic_cache_similarity_threshold": 0.9,
    }
    if tmp_path is not None:
        values["chroma_path"] = str(tmp_path / "chroma")
        values["chroma_collection"] = "cache_api_tests"
    values.update(overrides)
    return Settings(**values)


def _client(
    settings: Settings,
    *,
    cache_store: FakeVectorCacheStore | None = None,
    rag_service: RAGService | None = None,
) -> tuple[TestClient, SemanticCacheService, FakeVectorCacheStore]:
    app = create_app(settings)
    store = cache_store or FakeVectorCacheStore()
    service = SemanticCacheService(settings, FakeEmbeddings(), store=store)
    app.dependency_overrides[get_cache_service] = lambda: service
    if rag_service is not None:
        app.state.rag_service = rag_service
    return TestClient(app), service, store


def test_cache_stats_and_clear_endpoints() -> None:
    client, service, _ = _client(_settings())
    with client:
        initial = client.get("/api/v1/cache/stats")
        assert initial.status_code == 200
        body = initial.json()
        assert body["enabled"] is True
        assert body["available"] is True
        assert body["backend"] == "redis-stack"
        assert body["prompt_version"] == "test-v1"
        assert body["hits"] == 0
        assert body["entries"] == 0

        asyncio.run(
            service.store(
                "rag",
                "What is the refund window?",
                context_hash="ctx",
                params_hash="params",
                payload={"answer": "30 days"},
            )
        )
        populated = client.get("/api/v1/cache/stats").json()
        assert populated["entries"] == 1
        assert populated["stores"] == 1

        cleared = client.post("/api/v1/cache/clear")
        assert cleared.status_code == 200
        assert cleared.json() == {"deleted": 1}
        after = client.get("/api/v1/cache/stats").json()
        assert after["entries"] == 0


def test_cache_stats_when_disabled() -> None:
    client, _, _ = _client(_settings(semantic_cache_enabled=False))
    with client:
        response = client.get("/api/v1/cache/stats")

    assert response.status_code == 200
    body = response.json()
    assert body["enabled"] is False
    assert body["available"] is False


def test_cache_clear_when_disabled_returns_503() -> None:
    client, _, _ = _client(_settings(semantic_cache_enabled=False))
    with client:
        response = client.post("/api/v1/cache/clear")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "cache_disabled"


def test_info_reports_cache_configuration_and_feature_flag() -> None:
    client, _, _ = _client(_settings())
    with client:
        response = client.get("/api/v1/info")

    assert response.status_code == 200
    body = response.json()
    assert body["cache"]["enabled"] is True
    assert body["cache"]["index"] == "agentops_semantic_cache"
    assert body["cache"]["prompt_version"] == "test-v1"
    assert body["features"]["semantic_cache"] is True


def test_readiness_includes_semantic_cache_when_enabled() -> None:
    client, _, store = _client(_settings())
    with client:
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        names = [check["name"] for check in ready.json()["checks"]]
        assert "semantic_cache" in names

        store.fail = True
        degraded = client.get("/health/ready")
        assert degraded.status_code == 503
        cache_check = next(
            check
            for check in degraded.json()["checks"]
            if check["name"] == "semantic_cache"
        )
        assert cache_check["ok"] is False


def test_rag_response_includes_cache_metadata(tmp_path) -> None:
    settings = _settings(tmp_path, rag_enabled=True)
    embeddings = FakeEmbeddings()
    chroma = ChromaChunkStore(settings, embeddings)
    llm = FakeLLMService(
        result=make_result(
            text="Refunds are available within 30 days [1].",
            role=ModelRole.ANSWER,
        )
    )
    cache_store = FakeVectorCacheStore()
    cache = SemanticCacheService(settings, embeddings, store=cache_store)
    rag = RAGService(settings, chroma, embeddings, llm, cache)
    client, _, _ = _client(settings, cache_store=cache_store, rag_service=rag)
    try:
        with client:
            ingest = client.post(
                "/api/v1/knowledge/documents",
                json={
                    "title": "Refunds",
                    "source": "refunds.md",
                    "content": "Refund policy: return items within 30 days.",
                },
            )
            assert ingest.status_code == 201

            first = client.post(
                "/api/v1/rag/query",
                json={"question": "What is the refund policy?"},
            )
            second = client.post(
                "/api/v1/rag/query",
                json={"question": "What is the refund policy?"},
            )

        assert first.status_code == 200
        first_body = first.json()
        assert first_body["cache"]["hit"] is False
        assert first_body["cache"]["reason"] == "miss"
        assert first_body["metadata"]["role"] == "answer"

        assert second.status_code == 200
        second_body = second.json()
        assert second_body["cache"]["hit"] is True
        assert second_body["cache"]["reason"] == "hit"
        assert second_body["metadata"] is None
        assert second_body["usage"] is None
        assert second_body["answer"] == first_body["answer"]
        assert second_body["citations"][0]["source"] == "refunds.md"
        assert llm.chat_calls == 1
    finally:
        asyncio.run(rag.aclose())
