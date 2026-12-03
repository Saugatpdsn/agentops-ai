from __future__ import annotations

import pytest
from tests.fakes import FakeCatalog

from app.core.config import Settings
from app.core.errors import OpenRouterNotConfiguredError
from app.llm.registry import ModelRegistry
from app.llm.types import ModelCapabilities, ModelRole


def _settings(**overrides) -> Settings:
    values = {
        "_env_file": None,
        "openrouter_api_key": "test-key",
        "openrouter_model": "test/primary",
        "openrouter_fallback_model": "test/fallback",
        "openrouter_validate_models": False,
    }
    values.update(overrides)
    return Settings(**values)


def test_resolve_chain_includes_fallback() -> None:
    registry = ModelRegistry(_settings(), FakeCatalog())
    chain = registry.resolve_chain(ModelRole.AGENT)

    assert [item.model_id for item in chain] == ["test/primary", "test/fallback"]
    assert [item.env_var for item in chain] == [
        "OPENROUTER_MODEL",
        "OPENROUTER_FALLBACK_MODEL",
    ]


def test_fallback_is_deduplicated() -> None:
    registry = ModelRegistry(
        _settings(openrouter_fallback_model="test/primary"), FakeCatalog()
    )
    chain = registry.resolve_chain(ModelRole.AGENT)
    assert len(chain) == 1


def test_fallback_can_be_disabled() -> None:
    registry = ModelRegistry(
        _settings(openrouter_allow_fallback=False), FakeCatalog()
    )
    chain = registry.resolve_chain(ModelRole.AGENT)
    assert len(chain) == 1


def test_missing_primary_model_raises() -> None:
    registry = ModelRegistry(
        _settings(openrouter_model=None, openrouter_fallback_model=None), FakeCatalog()
    )
    with pytest.raises(OpenRouterNotConfiguredError):
        registry.resolve(ModelRole.AGENT)


def test_answer_and_evaluation_roles_reuse_primary() -> None:
    registry = ModelRegistry(_settings(), FakeCatalog())

    assert registry.resolve(ModelRole.ANSWER).model_id == "test/primary"
    assert registry.resolve(ModelRole.ANSWER).env_var == "OPENROUTER_MODEL"
    assert registry.resolve(ModelRole.EVALUATION).model_id == "test/primary"
    assert registry.resolve(ModelRole.EVALUATION).env_var == "OPENROUTER_MODEL"


async def test_describe_models_without_validation_marks_capabilities_unverified() -> None:
    registry = ModelRegistry(_settings(), FakeCatalog())

    description = await registry.describe_models()

    assert description.configured is True
    assert description.catalog.enabled is False
    assert description.catalog.reachable is None
    assert all(item.capabilities.source == "unverified" for item in description.models)
    assert [item.role for item in description.models] == [
        "agent",
        "answer",
        "evaluation",
        "fallback",
    ]


async def test_describe_models_with_validation_uses_catalog() -> None:
    catalog = FakeCatalog(
        capabilities=ModelCapabilities(
            tool_calling=True,
            structured_output=True,
            json_mode=True,
            source="catalog",
        )
    )
    registry = ModelRegistry(_settings(openrouter_validate_models=True), catalog)

    description = await registry.describe_models()

    assert description.catalog.enabled is True
    agent = next(item for item in description.models if item.role == "agent")
    assert agent.capabilities.source == "catalog"
    assert agent.catalog_name == "Test Model"
    assert agent.context_length == 128000
    assert agent.error is None


async def test_describe_models_surfaces_missing_catalog_model() -> None:
    class EmptyCatalog(FakeCatalog):
        async def get_model(self, model_id: str, *, refresh: bool = False):
            return None

    registry = ModelRegistry(_settings(openrouter_validate_models=True), EmptyCatalog())

    description = await registry.describe_models()
    agent = next(item for item in description.models if item.role == "agent")

    assert agent.capabilities.source == "not_in_catalog"
    assert agent.error is not None
