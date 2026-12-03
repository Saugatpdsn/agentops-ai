from __future__ import annotations

import httpx
import pytest
import respx

from app.core.config import Settings
from app.core.errors import CatalogUnavailableError
from app.llm.catalog import ModelCatalog

PAYLOAD = {
    "data": [
        {
            "id": "test/model",
            "name": "Test Model",
            "context_length": 128000,
            "supported_parameters": ["tools", "structured_outputs", "response_format"],
            "pricing": {
                "prompt": "0.000001",
                "completion": "0.000002",
                "overrides": [{"min_prompt_tokens": 27000, "prompt": "0.0000005"}],
            },
            "architecture": {"modality": "text->text"},
        }
    ]
}


@pytest.fixture
def catalog_settings() -> Settings:
    return Settings(
        _env_file=None,
        openrouter_catalog_url="https://catalog.test/api/v1/models",
        openrouter_catalog_cache_seconds=600,
        openrouter_timeout_seconds=5,
    )


@respx.mock
async def test_catalog_parses_models_and_capabilities(catalog_settings: Settings) -> None:
    route = respx.get(catalog_settings.openrouter_catalog_url).mock(
        return_value=httpx.Response(200, json=PAYLOAD)
    )
    catalog = ModelCatalog(catalog_settings)

    model = await catalog.get_model("test/model")
    capabilities = await catalog.capabilities("test/model")

    assert route.call_count == 1
    assert model is not None
    assert model.name == "Test Model"
    assert model.context_length == 128000
    assert capabilities.tool_calling is True
    assert capabilities.structured_output is True
    assert capabilities.json_mode is True
    assert capabilities.source == "catalog"

    await catalog.aclose()


@respx.mock
async def test_catalog_results_are_cached(catalog_settings: Settings) -> None:
    route = respx.get(catalog_settings.openrouter_catalog_url).mock(
        return_value=httpx.Response(200, json=PAYLOAD)
    )
    catalog = ModelCatalog(catalog_settings)

    await catalog.get_model("test/model")
    await catalog.get_model("test/model")
    await catalog.capabilities("test/model")

    assert route.call_count == 1
    await catalog.aclose()


@respx.mock
async def test_catalog_refresh_bypasses_cache(catalog_settings: Settings) -> None:
    route = respx.get(catalog_settings.openrouter_catalog_url).mock(
        return_value=httpx.Response(200, json=PAYLOAD)
    )
    catalog = ModelCatalog(catalog_settings)

    await catalog.get_model("test/model")
    await catalog.get_model("test/model", refresh=True)

    assert route.call_count == 2
    await catalog.aclose()


@respx.mock
async def test_catalog_unknown_model_is_reported(catalog_settings: Settings) -> None:
    respx.get(catalog_settings.openrouter_catalog_url).mock(
        return_value=httpx.Response(200, json=PAYLOAD)
    )
    catalog = ModelCatalog(catalog_settings)

    model = await catalog.get_model("unknown/model")
    capabilities = await catalog.capabilities("unknown/model")

    assert model is None
    assert capabilities.source == "not_in_catalog"
    assert capabilities.tool_calling is None
    await catalog.aclose()


@respx.mock
async def test_catalog_failure_without_cache_raises(catalog_settings: Settings) -> None:
    respx.get(catalog_settings.openrouter_catalog_url).mock(
        return_value=httpx.Response(503, text="unavailable")
    )
    catalog = ModelCatalog(catalog_settings)

    with pytest.raises(CatalogUnavailableError):
        await catalog.ping()

    await catalog.aclose()


@respx.mock
async def test_catalog_failure_uses_stale_cache(catalog_settings: Settings) -> None:
    route = respx.get(catalog_settings.openrouter_catalog_url)
    route.side_effect = [
        httpx.Response(200, json=PAYLOAD),
        httpx.Response(503, text="unavailable"),
    ]
    catalog = ModelCatalog(catalog_settings)

    await catalog.ping()
    catalog._fetched_at = 0  # force expiry

    model = await catalog.get_model("test/model")
    assert model is not None
    assert catalog.last_error is not None
    await catalog.aclose()
