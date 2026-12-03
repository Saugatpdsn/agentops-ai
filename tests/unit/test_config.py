from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_defaults_do_not_invent_models_or_keys() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_api_key=None,
        openrouter_model=None,
        openrouter_answer_model=None,
        openrouter_evaluation_model=None,
    )

    assert settings.agent_model is None
    assert settings.answer_model is None
    assert settings.evaluation_model is None
    assert settings.has_openrouter_api_key is False


def test_role_models_fall_back_to_primary() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_model="provider/primary",
        openrouter_answer_model=None,
        openrouter_evaluation_model=None,
    )

    assert settings.answer_model == "provider/primary"
    assert settings.evaluation_model == "provider/primary"


def test_role_specific_models_override_primary() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_model="provider/primary",
        openrouter_answer_model="provider/answer",
        openrouter_evaluation_model="provider/eval",
    )

    assert settings.answer_model == "provider/answer"
    assert settings.evaluation_model == "provider/eval"


def test_secret_is_not_serialized() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_api_key="super-secret-key",
        openrouter_model="provider/model",
    )

    dumped = settings.model_dump_json()
    assert "super-secret-key" not in dumped
    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == "super-secret-key"


def test_empty_values_become_none() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_api_key="  ",
        openrouter_model="  ",
        openrouter_fallback_model="",
    )

    assert settings.openrouter_api_key is None
    assert settings.agent_model is None
    assert settings.fallback_model is None
    assert settings.has_openrouter_api_key is False


def test_cors_origins_are_split() -> None:
    settings = Settings(
        _env_file=None,
        cors_origins="http://localhost:8501, http://127.0.0.1:8501",
    )

    assert settings.cors_origin_list == [
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ]


def test_api_prefix_is_normalized() -> None:
    assert Settings(_env_file=None, api_prefix="/api/v1/").api_prefix == "/api/v1"


def test_invalid_log_level_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="verbose")


def test_invalid_base_url_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, openrouter_base_url="not-a-url")


def test_invalid_timeout_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, openrouter_timeout_seconds=0)
