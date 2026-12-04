"""Opt-in live test for the Redis Stack semantic-cache backend."""

from __future__ import annotations

import os
from contextlib import suppress
from uuid import uuid4

import pytest

from app.cache.redis_store import RedisVectorCacheStore
from app.core.config import Settings

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Set RUN_LIVE_TESTS=1 and start Redis Stack to run this test.",
)


async def test_redis_vector_cache_round_trip() -> None:
    suffix = uuid4().hex[:10]
    settings = Settings(
        _env_file=None,
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        semantic_cache_index=f"agentops_test_{suffix}",
        semantic_cache_key_prefix=f"agentops:test:{suffix}",
        semantic_cache_timeout_seconds=5,
    )
    store = RedisVectorCacheStore(settings)
    try:
        healthy, detail = await store.health()
        if not healthy:
            pytest.skip(f"Redis Stack is not reachable: {detail}")

        vector = [1.0, 0.0, 0.0, 0.0]
        key = await store.store(
            vector=vector,
            namespace="rag",
            model="test/model",
            prompt_version="test-v1",
            context_hash="ctx",
            params_hash="params",
            payload={"answer": "30 days"},
            ttl_seconds=60,
        )
        record = await store.search(
            vector,
            namespace="rag",
            model="test/model",
            prompt_version="test-v1",
            context_hash="ctx",
            params_hash="params",
        )
        assert record is not None
        assert record.key == key
        assert record.payload == {"answer": "30 days"}
        assert record.similarity == pytest.approx(1.0, abs=1e-3)

        await store.record_hit(key)
        stats = await store.stats()
        assert stats.available is True
        assert stats.hits == 1
        assert stats.stores == 1
        assert stats.entries == 1

        assert await store.clear() == 1
        after = await store.stats()
        assert after.entries == 0
    finally:
        with suppress(Exception):
            await store._client.execute_command(
                "FT.DROPINDEX", settings.semantic_cache_index, "DD"
            )
        await store.aclose()
