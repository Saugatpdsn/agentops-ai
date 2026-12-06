"""Unit tests for Phase 5 semantic-cache policy."""

from __future__ import annotations

import pytest
from tests.fakes import FakeEmbeddings, FakeVectorCacheStore

from app.cache.service import SemanticCacheService
from app.core.config import Settings
from app.core.errors import CacheDisabledError, CacheUnavailableError


def _settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "environment": "test",
        "openrouter_model": "test/primary",
        "openrouter_answer_model": "test/answer",
        "semantic_cache_enabled": True,
        "semantic_cache_similarity_threshold": 0.9,
        "semantic_cache_prompt_version": "test-v1",
        "semantic_cache_ttl_seconds": 120,
    }
    values.update(overrides)
    return Settings(**values)


def _service(
    *,
    store: FakeVectorCacheStore | None = None,
    embeddings: FakeEmbeddings | None = None,
    **overrides,
) -> tuple[SemanticCacheService, FakeEmbeddings, FakeVectorCacheStore]:
    embeddings = embeddings or FakeEmbeddings()
    store = store or FakeVectorCacheStore()
    service = SemanticCacheService(_settings(**overrides), embeddings, store=store)
    return service, embeddings, store


async def test_disabled_cache_does_not_embed_or_touch_the_store() -> None:
    service, embeddings, store = _service(semantic_cache_enabled=False)

    lookup = await service.lookup(
        "rag",
        "What is the refund window?",
        context_hash="ctx",
        params_hash="params",
    )

    assert lookup.hit is False
    assert lookup.reason == "disabled"
    assert lookup.available is False
    assert embeddings.query_calls == 0
    assert store.search_calls == 0
    assert await service.store(
        "rag",
        "What is the refund window?",
        context_hash="ctx",
        params_hash="params",
        payload={"answer": "30 days"},
    ) is False
    stats = await service.stats()
    assert stats.enabled is False
    assert stats.available is False
    with pytest.raises(CacheDisabledError):
        await service.clear()


async def test_miss_records_analytics_and_reuses_the_embedded_vector() -> None:
    service, embeddings, store = _service(semantic_cache_tenant_isolation=False)

    lookup = await service.lookup(
        "rag",
        "What is the refund window?",
        context_hash="ctx",
        params_hash="params",
    )

    assert lookup.hit is False
    assert lookup.reason == "miss"
    assert lookup.vector is not None
    assert embeddings.query_calls == 1
    assert store.misses == 1
    assert store.last_search == {
        "namespace": "rag",
        "model": "test/answer",
        "prompt_version": "test-v1",
        "context_hash": "ctx",
        "params_hash": "params",
    }

    stored = await service.store(
        "rag",
        "What is the refund window?",
        context_hash="ctx",
        params_hash="params",
        payload={"answer": "30 days"},
        vector=lookup.vector,
    )

    assert stored is True
    assert embeddings.query_calls == 1
    assert store.stores == 1


async def test_hit_returns_payload_and_records_hit() -> None:
    service, _, store = _service()
    await service.store(
        "rag",
        "What is the refund window?",
        context_hash="ctx",
        params_hash="params",
        payload={"answer": "30 days", "citations": []},
    )

    lookup = await service.lookup(
        "rag",
        "What is the refund window?",
        context_hash="ctx",
        params_hash="params",
    )

    assert lookup.hit is True
    assert lookup.reason == "hit"
    assert lookup.record is not None
    assert lookup.record.payload["answer"] == "30 days"
    assert lookup.similarity == pytest.approx(1.0)
    assert store.hits == 1
    assert store.records[lookup.record.key]["hit_count"] == 1


async def test_similarity_below_threshold_is_a_miss() -> None:
    store = FakeVectorCacheStore(similarity_override=0.5)
    service, _, _ = _service(store=store)
    await service.store(
        "rag",
        "What is the refund window?",
        context_hash="ctx",
        params_hash="params",
        payload={"answer": "30 days"},
    )

    lookup = await service.lookup(
        "rag",
        "What is the refund window?",
        context_hash="ctx",
        params_hash="params",
    )

    assert lookup.hit is False
    assert lookup.reason == "below_threshold"
    assert lookup.similarity == pytest.approx(0.5)
    assert store.misses == 1


async def test_version_and_filter_changes_miss() -> None:
    service, _, _ = _service()
    await service.store(
        "rag",
        "What is the refund window?",
        context_hash="ctx-1",
        params_hash="params-1",
        payload={"answer": "30 days"},
    )

    wrong_context = await service.lookup(
        "rag",
        "What is the refund window?",
        context_hash="ctx-2",
        params_hash="params-1",
    )
    wrong_params = await service.lookup(
        "rag",
        "What is the refund window?",
        context_hash="ctx-1",
        params_hash="params-2",
    )

    assert wrong_context.hit is False
    assert wrong_params.hit is False


async def test_redis_failure_fails_open() -> None:
    store = FakeVectorCacheStore(fail=True)
    service, _, _ = _service(store=store)

    lookup = await service.lookup(
        "rag",
        "What is the refund window?",
        context_hash="ctx",
        params_hash="params",
    )
    stored = await service.store(
        "rag",
        "What is the refund window?",
        context_hash="ctx",
        params_hash="params",
        payload={"answer": "30 days"},
    )
    stats = await service.stats()

    assert lookup.hit is False
    assert lookup.reason == "unavailable"
    assert lookup.available is False
    assert stored is False
    assert stats.available is False
    assert store.errors == 2


async def test_stats_and_clear() -> None:
    service, _, store = _service()
    await service.lookup(
        "rag",
        "What is the refund window?",
        context_hash="ctx",
        params_hash="params",
    )
    await service.store(
        "rag",
        "What is the refund window?",
        context_hash="ctx",
        params_hash="params",
        payload={"answer": "30 days"},
    )
    await service.lookup(
        "rag",
        "What is the refund window?",
        context_hash="ctx",
        params_hash="params",
    )

    stats = await service.stats()
    assert stats.enabled is True
    assert stats.available is True
    assert stats.hits == 1
    assert stats.misses == 1
    assert stats.stores == 1
    assert stats.entries == 1
    assert stats.hit_rate == pytest.approx(0.5)
    assert stats.backend == "redis-stack"

    assert await service.clear() == 1
    assert store.records == {}
    cleared = await service.stats()
    assert cleared.hits == 0
    assert cleared.entries == 0


async def test_clear_raises_when_redis_is_unavailable() -> None:
    store = FakeVectorCacheStore(fail=True)
    service, _, _ = _service(store=store)

    with pytest.raises(CacheUnavailableError):
        await service.clear()


async def test_prompt_version_is_derived_when_not_configured() -> None:
    service, _, _ = _service(semantic_cache_prompt_version=None)

    assert service.prompt_version.startswith("rag-1-")
    assert len(service.prompt_version) > len("rag-1-")


async def test_tenant_isolation_scopes_cache_keys() -> None:
    from app.core.context import reset_tenant_id, set_tenant_id

    service, _, store = _service()
    token_a = set_tenant_id("tenant-a")
    try:
        await service.lookup(
            "rag",
            "What is the refund window?",
            context_hash="ctx",
            params_hash="params",
        )
    finally:
        reset_tenant_id(token_a)
    assert store.last_search is not None
    assert store.last_search["namespace"] == "rag:tenant:tenant-a"

    token_b = set_tenant_id("tenant-b")
    try:
        lookup = await service.lookup(
            "rag",
            "What is the refund window?",
            context_hash="ctx",
            params_hash="params",
        )
    finally:
        reset_tenant_id(token_b)
    assert lookup.hit is False
    assert store.last_search is not None
    assert store.last_search["namespace"] == "rag:tenant:tenant-b"
