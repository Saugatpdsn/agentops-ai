"""Credential-gated smoke test against the real OpenRouter API.

Run only when explicitly enabled:

    $env:RUN_LIVE_TESTS = "1"
    $env:OPENROUTER_API_KEY = "..."
    $env:OPENROUTER_MODEL = "<provider>/<model>"
    pytest -m live
"""

from __future__ import annotations

import os

import pytest

from app.core.config import Settings
from app.llm.catalog import ModelCatalog
from app.llm.registry import ModelRegistry
from app.llm.service import OpenRouterLLMService
from app.llm.types import ModelRole

pytestmark = pytest.mark.live


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Set RUN_LIVE_TESTS=1 to make a real, billable OpenRouter call.",
)
async def test_real_openrouter_chat() -> None:
    settings = Settings()
    if not settings.has_openrouter_api_key or not settings.agent_model:
        pytest.skip("OPENROUTER_API_KEY and OPENROUTER_MODEL are required.")

    catalog = ModelCatalog(settings)
    registry = ModelRegistry(settings, catalog)
    service = OpenRouterLLMService(settings, registry, catalog)
    try:
        result = await service.chat(
            ModelRole.AGENT,
            "Reply with exactly the word: pong",
            temperature=0,
            max_tokens=16,
        )
    finally:
        await service.aclose()

    assert result.text.strip()
    assert result.model
    assert result.usage.total_tokens > 0
