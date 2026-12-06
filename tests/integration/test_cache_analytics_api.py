"""Integration tests for cache analytics and entry administration."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi.testclient import TestClient
from tests.fakes import FakeEmbeddings, FakeVectorCacheStore

from app.api.deps import get_cache_service
from app.cache.service import SemanticCacheService
from app.core.config import Settings
from app.main import create_app


def _settings(**overrides: Any) -> Settings:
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
        "observability_enabled": False,
    }
    values.update(overrides)
    return Settings(**values)


def _client(
    *, store: FakeVectorCacheStore | None = None, **overrides: Any
) -> tuple[TestClient, SemanticCacheService, FakeVectorCacheStore]:
    settings = _settings(**overrides)
    app = create_app(settings)
    store = store or FakeVectorCacheStore()
    service = SemanticCacheService(
        settings,
        FakeEmbeddings(),
        store=store,
        observability=app.state.observability,
    )
    app.dependency_overrides[get_cache_service] = lambda: service
    return TestClient(app), service, store


def test_entries_and_delete_endpoints() -> None:
    client, service, _ = _client()
    with client:
        empty = client.get("/api/v1/cache/entries")
        assert empty.status_code == 200
        assert empty.json() == {"entries": [], "count": 0}

        asyncio.run(
            service.store(
                "rag",
                "What is the refund window?",
                context_hash="ctx",
                params_hash="params",
                payload={"answer": "30 days"},
            )
        )
        populated = client.get("/api/v1/cache/entries").json()
        assert populated["count"] == 1
        entry = populated["entries"][0]
        assert entry["namespace"].startswith("rag")
        assert entry["answer_chars"] == len("30 days")
        assert entry["ttl_seconds"] == service.ttl_seconds

        deleted = client.delete(f"/api/v1/cache/entries/{entry['key']}")
        assert deleted.status_code == 200
        assert deleted.json() == {"key": entry["key"], "deleted": True}

        missing = client.delete(f"/api/v1/cache/entries/{entry['key']}")
        assert missing.json()["deleted"] is False


def test_analytics_includes_recent_lookups() -> None:
    client, service, _ = _client()
    with client:
        asyncio.run(
            service.lookup(
                "rag",
                "What is the refund window?",
                context_hash="ctx",
                params_hash="params",
            )
        )
        response = client.get("/api/v1/cache/analytics")

    assert response.status_code == 200
    body = response.json()
    assert body["stats"]["enabled"] is True
    assert body["stats"]["misses"] == 1
    assert body["entries"] == []
    samples = body["recent_lookups"]
    assert len(samples) == 1
    assert samples[0]["hit"] is False
    assert samples[0]["reason"] == "miss"
    assert samples[0]["latency_ms"] >= 0.0


def test_analytics_returns_503_when_redis_is_unavailable() -> None:
    client, _, _ = _client(store=FakeVectorCacheStore(fail=True))
    with client:
        response = client.get("/api/v1/cache/analytics")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "cache_unavailable"
