from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from tests.fakes import FakeEmbeddings, FakeLLMService, make_result

from app.core.config import Settings
from app.llm.types import ModelRole
from app.main import create_app
from app.rag.service import RAGService
from app.rag.store import ChromaChunkStore


def _settings(tmp_path, **overrides) -> Settings:
    values = {
        "_env_file": None,
        "environment": "test",
        "openrouter_api_key": "test-key",
        "openrouter_model": "test/primary",
        "openrouter_fallback_model": None,
        "openrouter_validate_models": False,
        "rag_enabled": True,
        "chroma_path": str(tmp_path / "chroma"),
        "chroma_collection": "api_rag_tests",
        "embedding_model": "test/hash-64",
        "rag_chunk_size": 240,
        "rag_chunk_overlap": 40,
        "rag_top_k": 3,
    }
    values.update(overrides)
    return Settings(**values)


@pytest.fixture
def rag_client(tmp_path) -> Iterator[tuple[TestClient, RAGService, FakeLLMService]]:
    settings = _settings(tmp_path)
    app = create_app(settings)
    embeddings = FakeEmbeddings()
    store = ChromaChunkStore(settings, embeddings)
    llm = FakeLLMService(
        result=make_result(
            text="Refunds are available within 30 days [1].",
            role=ModelRole.ANSWER,
        )
    )
    service = RAGService(settings, store, embeddings, llm)
    app.state.rag_service = service
    app.state.rag_store = store

    with TestClient(app) as client:
        yield client, service, llm

    asyncio.run(service.aclose())


def _ingest(client: TestClient, *, source: str = "refunds.md", content: str | None = None):
    return client.post(
        "/api/v1/knowledge/documents",
        json={
            "title": "Refund policy",
            "content": content
            or "Refund policy: customers may return items within 30 days of purchase.",
            "source": source,
            "metadata": {"team": "support"},
        },
    )


def test_ingest_list_detail_and_delete(rag_client) -> None:
    client, _, _ = rag_client
    response = _ingest(client)
    assert response.status_code == 201
    body = response.json()
    document_id = body["document_id"]
    assert body["created"] is True
    assert body["replaced"] is False
    assert body["chunk_count"] >= 1
    assert body["metadata"] == {"team": "support"}

    duplicate = _ingest(client)
    assert duplicate.status_code == 200
    assert duplicate.json()["created"] is False
    assert duplicate.json()["document_id"] == document_id

    listing = client.get("/api/v1/knowledge/documents")
    assert listing.status_code == 200
    assert listing.json()["count"] == 1
    assert listing.json()["documents"][0]["document_id"] == document_id

    detail = client.get(f"/api/v1/knowledge/documents/{document_id}")
    assert detail.status_code == 200
    assert detail.json()["chunks"][0]["chunk_index"] == 0
    assert "Refund policy" in detail.json()["chunks"][0]["text"]

    stats = client.get("/api/v1/knowledge/stats")
    assert stats.status_code == 200
    assert stats.json()["document_count"] == 1
    assert stats.json()["chunk_size"] == 240
    assert stats.json()["embedding_model"] == "test/hash-64"

    deleted = client.delete(f"/api/v1/knowledge/documents/{document_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted_chunks"] >= 1

    missing = client.get(f"/api/v1/knowledge/documents/{document_id}")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "document_not_found"


def test_text_upload_and_unsupported_type(rag_client) -> None:
    client, _, _ = rag_client
    response = client.post(
        "/api/v1/knowledge/documents/upload",
        files={
            "file": (
                "guide.md",
                b"# Guide\n\nSemantic search uses citations.",
                "text/markdown",
            )
        },
        data={"metadata": '{"team": "docs"}'},
    )
    assert response.status_code == 201
    assert response.json()["title"] == "guide"
    assert response.json()["metadata"] == {"team": "docs"}
    assert response.json()["chunk_count"] >= 1

    unsupported = client.post(
        "/api/v1/knowledge/documents/upload",
        files={"file": ("data.csv", b"a,b", "text/csv")},
    )
    assert unsupported.status_code == 415
    assert unsupported.json()["error"]["code"] == "unsupported_document_type"


def test_upload_rejects_invalid_metadata_json(rag_client) -> None:
    client, _, _ = rag_client
    response = client.post(
        "/api/v1/knowledge/documents/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        data={"metadata": "[1, 2]"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_search_endpoint_filters_and_limits(rag_client) -> None:
    client, _, _ = rag_client
    _ingest(client, source="refunds.md", content="Refund policy: returns within 30 days.")
    _ingest(client, source="shipping.md", content="Shipping policy: delivery within five days.")

    response = client.post(
        "/api/v1/knowledge/search",
        json={"query": "refund policy", "top_k": 2},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] >= 1
    assert body["top_k"] == 2
    assert body["results"][0]["source"] == "refunds.md"
    assert "chunk_id" in body["results"][0]

    filtered = client.post(
        "/api/v1/knowledge/search",
        json={"query": "policy", "document_ids": [body["results"][0]["document_id"]]},
    )
    assert filtered.status_code == 200
    assert all(
        result["document_id"] == body["results"][0]["document_id"]
        for result in filtered.json()["results"]
    )


def test_rag_query_returns_grounded_answer_and_usage(rag_client) -> None:
    client, _, llm = rag_client
    _ingest(client)

    response = client.post(
        "/api/v1/rag/query",
        json={"question": "What is the refund policy?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Refunds are available within 30 days [1]."
    assert body["grounded"] is True
    assert body["retrieved_count"] >= 1
    assert body["citations"][0]["source"] == "refunds.md"
    assert body["citations"][0]["marker"] == 1
    assert body["metadata"]["role"] == "answer"
    assert body["usage"]["total_tokens"] > 0
    assert llm.chat_kwargs is not None
    assert "[1] Refund policy (source: refunds.md)" in llm.chat_kwargs["message"]


def test_rag_query_without_evidence_does_not_call_llm(rag_client) -> None:
    client, _, llm = rag_client
    response = client.post(
        "/api/v1/rag/query",
        json={"question": "What is the refund policy?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is False
    assert body["citations"] == []
    assert body["metadata"] is None
    assert body["usage"] is None
    assert llm.chat_kwargs is None


def test_readiness_includes_knowledge_base(rag_client) -> None:
    client, _, _ = rag_client
    response = client.get("/health/ready")
    assert response.status_code == 200
    names = {check["name"] for check in response.json()["checks"]}
    assert "knowledge_base" in names


def test_rag_disabled_returns_503(tmp_path) -> None:
    settings = _settings(tmp_path, rag_enabled=False)
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/knowledge/search",
            json={"query": "anything"},
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "rag_disabled"
