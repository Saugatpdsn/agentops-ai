"""Unit tests for Redis cache command building and reply parsing."""

from __future__ import annotations

from array import array

import pytest

from app.cache.redis_store import (
    _escape_tag,
    _float32_bytes,
    _parse_search_response,
    _search_query,
)


def test_tag_escaping_handles_search_special_characters() -> None:
    assert _escape_tag("test/answer") == "test\\/answer"
    assert _escape_tag("a b:c-d") == "a\\ b\\:c\\-d"
    assert _escape_tag("plain_value") == "plain_value"


def test_float32_bytes_round_trip() -> None:
    raw = _float32_bytes([0.0, 0.5, -1.0])

    assert len(raw) == 12
    values = array("f")
    values.frombytes(raw)
    assert list(values) == pytest.approx([0.0, 0.5, -1.0])


def test_search_query_filters_versions_and_uses_knn() -> None:
    query = _search_query(
        namespace="rag",
        model="test/answer",
        prompt_version="rag-1-abc",
        context_hash="ctx-1",
        params_hash="params-1",
    )

    assert "@namespace:{rag}" in query
    assert "@model:{test\\/answer}" in query
    assert "@prompt_version:{rag\\-1\\-abc}" in query
    assert "@context_hash:{ctx\\-1}" in query
    assert "@params_hash:{params\\-1}" in query
    assert "=>[KNN 1 @embedding $vector AS vector_score]" in query


def test_parse_search_response_returns_record() -> None:
    raw = [
        1,
        b"agentops:cache:entry:abc",
        [
            b"payload",
            b'{"answer": "30 days"}',
            b"vector_score",
            b"0.05",
            b"created_at",
            b"1700000000",
            b"hit_count",
            b"2",
        ],
    ]

    record = _parse_search_response(raw)

    assert record is not None
    assert record.key == "agentops:cache:entry:abc"
    assert record.payload == {"answer": "30 days"}
    assert record.similarity == pytest.approx(0.95)
    assert record.created_at == pytest.approx(1_700_000_000.0)
    assert record.hit_count == 2


def test_parse_search_response_handles_empty_and_bad_payloads() -> None:
    assert _parse_search_response([0]) is None
    assert _parse_search_response(None) is None
    assert (
        _parse_search_response(
            [1, b"key", [b"payload", b"not-json", b"vector_score", b"0.1"]]
        )
        is None
    )
    assert _parse_search_response([1, b"key", [b"vector_score", b"0.1"]]) is None
