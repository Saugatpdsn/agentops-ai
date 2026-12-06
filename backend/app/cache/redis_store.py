"""Redis Stack vector store for the semantic cache.

Redis Stack (RediSearch) provides the vector index. Plain Redis is not enough.
The store keeps one hash per cached answer plus a stats hash. Index creation is
lazy so the API can start and serve uncached requests even when Redis is down.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from array import array
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from redis.asyncio import Redis
from redis.exceptions import ResponseError

from app.cache.types import CacheEntry, CacheRecord, CacheStoreStats
from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_TAG_SPECIAL = re.compile(r"([^A-Za-z0-9_])")


def _escape_tag(value: str) -> str:
    """Escape a value for a RediSearch TAG filter."""

    return _TAG_SPECIAL.sub(r"\\\1", value)


def _float32_bytes(vector: Sequence[float]) -> bytes:
    values = array("f", (float(value) for value in vector))
    if values.itemsize != 4:  # pragma: no cover - platform guard
        raise RuntimeError("float32 is not available on this platform")
    return values.tobytes()


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _parse_search_response(raw: Any) -> CacheRecord | None:
    """Parse a raw ``FT.SEARCH`` reply for one KNN result."""

    if not raw or int(raw[0]) == 0 or len(raw) < 3:
        return None

    key = _decode(raw[1])
    fields = raw[2]
    if not isinstance(fields, list):
        return None

    data: dict[str, Any] = {}
    for index in range(0, len(fields) - 1, 2):
        data[_decode(fields[index])] = fields[index + 1]

    payload_raw = data.get("payload")
    if payload_raw is None:
        return None
    try:
        payload = json.loads(_decode(payload_raw))
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None

    try:
        distance = float(_decode(data.get("vector_score", 1.0)))
    except (TypeError, ValueError):
        distance = 1.0
    similarity = max(-1.0, min(1.0, 1.0 - distance))

    try:
        created_at = float(_decode(data.get("created_at", 0.0)))
    except (TypeError, ValueError):
        created_at = 0.0
    try:
        hit_count = int(float(_decode(data.get("hit_count", 0))))
    except (TypeError, ValueError):
        hit_count = 0

    return CacheRecord(
        key=key,
        payload=payload,
        similarity=similarity,
        created_at=created_at,
        hit_count=hit_count,
    )


def _search_query(
    *,
    namespace: str,
    model: str,
    prompt_version: str,
    context_hash: str,
    params_hash: str,
) -> str:
    return (
        f"(@namespace:{{{_escape_tag(namespace)}}} "
        f"@model:{{{_escape_tag(model)}}} "
        f"@prompt_version:{{{_escape_tag(prompt_version)}}} "
        f"@context_hash:{{{_escape_tag(context_hash)}}} "
        f"@params_hash:{{{_escape_tag(params_hash)}}})=>"
        "[KNN 1 @embedding $vector AS vector_score]"
    )


class RedisVectorCacheStore:
    """RediSearch-backed vector cache store."""

    def __init__(self, settings: Settings, *, client: Redis | None = None) -> None:
        self._settings = settings
        self._client = client or Redis.from_url(
            settings.redis_url,
            decode_responses=False,
            socket_timeout=settings.semantic_cache_timeout_seconds,
            socket_connect_timeout=settings.semantic_cache_timeout_seconds,
            health_check_interval=30,
        )
        self._index_name = settings.semantic_cache_index
        self._entry_prefix = f"{settings.semantic_cache_key_prefix}:entry:"
        self._stats_key = f"{settings.semantic_cache_key_prefix}:stats"
        self._index_ready = False
        self._index_lock = asyncio.Lock()

    @property
    def index_name(self) -> str:
        return self._index_name

    async def ensure_index(self, dimension: int) -> None:
        if self._index_ready:
            return
        async with self._index_lock:
            if self._index_ready:
                return
            try:
                await self._client.execute_command("FT.INFO", self._index_name)
            except ResponseError as exc:
                message = str(exc).lower()
                if "unknown index" not in message and "no such index" not in message:
                    raise
                await self._create_index(dimension)
            self._index_ready = True

    async def _create_index(self, dimension: int) -> None:
        try:
            await self._client.execute_command(
                "FT.CREATE",
                self._index_name,
                "ON",
                "HASH",
                "PREFIX",
                1,
                self._entry_prefix,
                "SCHEMA",
                "namespace",
                "TAG",
                "model",
                "TAG",
                "prompt_version",
                "TAG",
                "context_hash",
                "TAG",
                "params_hash",
                "TAG",
                "answer",
                "TEXT",
                "payload",
                "TEXT",
                "created_at",
                "NUMERIC",
                "SORTABLE",
                "hit_count",
                "NUMERIC",
                "last_hit_at",
                "NUMERIC",
                "embedding",
                "VECTOR",
                "FLAT",
                6,
                "TYPE",
                "FLOAT32",
                "DIM",
                dimension,
                "DISTANCE_METRIC",
                "COSINE",
            )
        except ResponseError as exc:
            if "already exists" not in str(exc).lower():
                raise
        logger.info(
            "semantic_cache_index_ready",
            extra={"index": self._index_name, "dimension": dimension},
        )

    async def search(
        self,
        vector: Sequence[float],
        *,
        namespace: str,
        model: str,
        prompt_version: str,
        context_hash: str,
        params_hash: str,
    ) -> CacheRecord | None:
        await self.ensure_index(len(vector))
        query = _search_query(
            namespace=namespace,
            model=model,
            prompt_version=prompt_version,
            context_hash=context_hash,
            params_hash=params_hash,
        )
        raw = await self._client.execute_command(
            "FT.SEARCH",
            self._index_name,
            query,
            "PARAMS",
            2,
            "vector",
            _float32_bytes(vector),
            "SORTBY",
            "vector_score",
            "RETURN",
            4,
            "payload",
            "vector_score",
            "created_at",
            "hit_count",
            "LIMIT",
            0,
            1,
            "DIALECT",
            2,
        )
        return _parse_search_response(raw)

    async def store(
        self,
        *,
        vector: Sequence[float],
        namespace: str,
        model: str,
        prompt_version: str,
        context_hash: str,
        params_hash: str,
        payload: dict[str, Any],
        ttl_seconds: int,
    ) -> str:
        await self.ensure_index(len(vector))
        key = f"{self._entry_prefix}{uuid4().hex}"
        created_at = time.time()
        mapping: dict[str, Any] = {
            "namespace": namespace,
            "model": model,
            "prompt_version": prompt_version,
            "context_hash": context_hash,
            "params_hash": params_hash,
            "answer": str(payload.get("answer", "")),
            "payload": json.dumps(payload, ensure_ascii=False, default=str),
            "created_at": created_at,
            "hit_count": 0,
            "last_hit_at": 0.0,
            "embedding": _float32_bytes(vector),
        }
        pipe = self._client.pipeline(transaction=True)
        pipe.hset(key, mapping=mapping)
        pipe.expire(key, ttl_seconds)
        pipe.hincrby(self._stats_key, "stores", 1)
        await pipe.execute()
        return key

    async def record_hit(self, key: str) -> None:
        pttl = await self._client.pttl(key)
        if pttl is None or int(pttl) < 1:
            return
        now = time.time()
        pipe = self._client.pipeline(transaction=True)
        pipe.hincrby(key, "hit_count", 1)
        pipe.hset(key, "last_hit_at", now)
        pipe.pexpire(key, int(pttl))
        pipe.hincrby(self._stats_key, "hits", 1)
        await pipe.execute()

    async def record_miss(self) -> None:
        await self._client.hincrby(self._stats_key, "misses", 1)

    async def record_error(self) -> None:
        await self._client.hincrby(self._stats_key, "errors", 1)

    async def stats(self) -> CacheStoreStats:
        raw = await self._client.hgetall(self._stats_key)
        counters = {
            _decode(key): _decode(value) for key, value in (raw or {}).items()
        }

        def _int(name: str) -> int:
            try:
                return int(counters.get(name, 0))
            except (TypeError, ValueError):
                return 0

        entries: int | None = None
        try:
            result = await self._client.execute_command(
                "FT.SEARCH", self._index_name, "*", "LIMIT", 0, 0
            )
            entries = int(result[0]) if result else 0
        except ResponseError:
            entries = 0

        return CacheStoreStats(
            available=True,
            hits=_int("hits"),
            misses=_int("misses"),
            stores=_int("stores"),
            errors=_int("errors"),
            entries=entries,
        )

    async def list_entries(self, *, limit: int = 50) -> list[CacheEntry]:
        entries: list[CacheEntry] = []
        scanned = 0
        async for key in self._client.scan_iter(
            match=f"{self._entry_prefix}*", count=200
        ):
            scanned += 1
            if scanned > max(limit * 10, 200):
                break
            raw = await self._client.hgetall(key)
            if not raw:
                continue
            fields = {_decode(name): value for name, value in raw.items()}
            try:
                created_at = float(_decode(fields.get("created_at", 0.0)))
            except (TypeError, ValueError):
                created_at = 0.0
            try:
                hit_count = int(float(_decode(fields.get("hit_count", 0))))
            except (TypeError, ValueError):
                hit_count = 0
            try:
                pttl = int(await self._client.pttl(key))
            except Exception:  # pragma: no cover - Redis already failing
                pttl = -1
            entries.append(
                CacheEntry(
                    key=_decode(key),
                    namespace=_decode(fields.get("namespace", "")),
                    model=_decode(fields.get("model", "")),
                    prompt_version=_decode(fields.get("prompt_version", "")),
                    created_at=created_at,
                    hit_count=hit_count,
                    answer_chars=len(_decode(fields.get("answer", ""))),
                    ttl_seconds=round(pttl / 1000, 2) if pttl > 0 else None,
                )
            )
        entries.sort(key=lambda item: item.created_at, reverse=True)
        return entries[: max(1, min(limit, 500))]

    async def delete_entry(self, key: str) -> bool:
        if not key.startswith(self._entry_prefix):
            return False
        return bool(await self._client.delete(key))

    async def clear(self) -> int:
        deleted = 0
        async for key in self._client.scan_iter(
            match=f"{self._entry_prefix}*", count=500
        ):
            deleted += int(await self._client.delete(key))
        await self._client.delete(self._stats_key)
        return deleted

    async def health(self) -> tuple[bool, str]:
        try:
            pong = await self._client.ping()
        except Exception as exc:  # pragma: no cover - depends on Redis availability
            logger.warning(
                "semantic_cache_health_failed",
                extra={"error": type(exc).__name__},
            )
            return False, f"{type(exc).__name__}: {exc}"
        return bool(pong), "connected" if pong else "no response"

    async def aclose(self) -> None:
        await self._client.aclose()
