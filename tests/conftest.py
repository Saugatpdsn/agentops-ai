from __future__ import annotations

import pytest

from app.core.config import Settings, reset_settings_cache


@pytest.fixture(autouse=True)
def _isolate_settings_cache():
    reset_settings_cache()
    yield
    reset_settings_cache()


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        openrouter_api_key="test-key",
        openrouter_model="test/primary",
        openrouter_answer_model=None,
        openrouter_evaluation_model=None,
        openrouter_fallback_model="test/fallback",
        openrouter_validate_models=False,
        openrouter_max_retries=0,
        openrouter_default_temperature=0.0,
        rag_enabled=False,
    )
