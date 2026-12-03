"""Credential-free live test of the real local embedding model.

Run only when explicitly enabled because the first run downloads an ONNX model:

    $env:RUN_LIVE_TESTS = "1"
    pytest -m live
"""

from __future__ import annotations

import os

import pytest

from app.core.config import Settings
from app.rag.embeddings import build_embedding_provider

pytestmark = pytest.mark.live


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Set RUN_LIVE_TESTS=1 to download and run the real embedding model.",
)
async def test_real_embedding_model_returns_normalized_vectors() -> None:
    settings = Settings()
    provider = build_embedding_provider(settings)
    try:
        vectors = await provider.embed_documents(
            [
                "Refunds are available within 30 days of purchase.",
                "Shipping usually takes five business days.",
            ]
        )
        query = await provider.embed_query("What is the refund policy?")
    finally:
        await provider.aclose()

    assert len(vectors) == 2
    assert len(query) == len(vectors[0])
    assert provider.dimension == len(vectors[0])
    assert all(abs(value) <= 1.0 for value in query)
