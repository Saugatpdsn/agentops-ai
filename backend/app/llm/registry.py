"""Model role resolution and catalog-backed capability description."""

from __future__ import annotations

import contextlib

from app.core.config import Settings
from app.core.errors import ModelNotInCatalogError, OpenRouterNotConfiguredError
from app.llm.catalog import ModelCatalog
from app.llm.types import (
    CatalogStatus,
    ModelCapabilities,
    ModelConfig,
    ModelDescriptor,
    ModelListDescription,
    ModelRole,
)

_ROLE_ENV_VARS: dict[ModelRole, str] = {
    ModelRole.AGENT: "OPENROUTER_MODEL",
    ModelRole.ANSWER: "OPENROUTER_ANSWER_MODEL",
    ModelRole.EVALUATION: "OPENROUTER_EVALUATION_MODEL",
}


class ModelRegistry:
    """Resolve logical roles to concrete OpenRouter model identifiers."""

    def __init__(self, settings: Settings, catalog: ModelCatalog) -> None:
        self._settings = settings
        self._catalog = catalog

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def catalog(self) -> ModelCatalog:
        return self._catalog

    def _model_for_role(self, role: ModelRole) -> tuple[str | None, str]:
        if role is ModelRole.AGENT:
            return self._settings.agent_model, _ROLE_ENV_VARS[role]
        if role is ModelRole.ANSWER:
            env_var = (
                _ROLE_ENV_VARS[role]
                if self._settings.openrouter_answer_model
                else _ROLE_ENV_VARS[ModelRole.AGENT]
            )
            return self._settings.answer_model, env_var
        env_var = (
            _ROLE_ENV_VARS[role]
            if self._settings.openrouter_evaluation_model
            else _ROLE_ENV_VARS[ModelRole.AGENT]
        )
        return self._settings.evaluation_model, env_var

    def resolve(self, role: ModelRole) -> ModelConfig:
        model_id, env_var = self._model_for_role(role)
        if not model_id:
            raise OpenRouterNotConfiguredError(
                f"No model is configured for the '{role.value}' role. "
                f"Set {env_var} in the environment.",
                details={"role": role.value, "env_var": env_var},
            )
        return ModelConfig(role=role, model_id=model_id, env_var=env_var)

    def resolve_chain(self, role: ModelRole) -> list[ModelConfig]:
        """Return the primary model followed by an optional explicit fallback."""

        primary = self.resolve(role)
        chain = [primary]
        fallback = self._settings.fallback_model
        if (
            self._settings.openrouter_allow_fallback
            and fallback
            and fallback != primary.model_id
        ):
            chain.append(
                ModelConfig(
                    role=role,
                    model_id=fallback,
                    env_var="OPENROUTER_FALLBACK_MODEL",
                )
            )
        return chain

    async def capabilities(self, model_id: str, *, refresh: bool = False) -> ModelCapabilities:
        if not self._settings.openrouter_validate_models:
            return ModelCapabilities(source="unverified")
        return await self._catalog.capabilities(model_id, refresh=refresh)

    async def require_catalog_model(self, model_id: str) -> None:
        """Raise when validation is on and the model is absent from the catalog."""

        if not self._settings.openrouter_validate_models:
            return
        model = await self._catalog.get_model(model_id)
        if model is None:
            raise ModelNotInCatalogError(
                f"Model '{model_id}' was not found in the OpenRouter catalog. "
                "Check OPENROUTER_MODEL or disable validation.",
                details={"model_id": model_id},
            )

    async def describe_models(self, *, refresh: bool = False) -> ModelListDescription:
        validation_enabled = self._settings.openrouter_validate_models
        if validation_enabled:
            # Catalog failures are reported in the response instead of
            # preventing the application from booting.
            with contextlib.suppress(Exception):
                await self._catalog.ping(refresh=refresh)

        descriptors: list[ModelDescriptor] = []
        for role in ModelRole:
            model_id, env_var = self._model_for_role(role)
            descriptors.append(
                await self._describe_role(role.value, env_var, model_id, refresh=refresh)
            )

        fallback = self._settings.fallback_model
        if fallback:
            descriptors.append(
                await self._describe_role(
                    "fallback",
                    "OPENROUTER_FALLBACK_MODEL",
                    fallback,
                    refresh=refresh,
                )
            )

        catalog = CatalogStatus(
            enabled=validation_enabled,
            reachable=(self._catalog.last_error is None) if validation_enabled else None,
            stale=bool(validation_enabled and self._catalog.last_error and self._catalog.has_cache),
            url=self._settings.openrouter_catalog_url,
            error=self._catalog.last_error if validation_enabled else None,
        )
        return ModelListDescription(
            configured=bool(self._settings.agent_model),
            models=descriptors,
            catalog=catalog,
        )

    async def _describe_role(
        self,
        role: str,
        env_var: str,
        model_id: str | None,
        *,
        refresh: bool,
    ) -> ModelDescriptor:
        if not model_id:
            return ModelDescriptor(
                role=role,
                env_var=env_var,
                model_id=None,
                configured=False,
                capabilities=ModelCapabilities(source="unverified"),
                error=f"{env_var} is not set",
            )

        capabilities = ModelCapabilities(source="unverified")
        catalog_model = None
        error: str | None = None

        if self._settings.openrouter_validate_models:
            try:
                catalog_model = await self._catalog.get_model(model_id, refresh=refresh)
                if catalog_model is None:
                    capabilities = ModelCapabilities(source="not_in_catalog")
                    error = f"Model '{model_id}' is not present in the OpenRouter catalog"
                else:
                    capabilities = self._catalog.capabilities_for_model(catalog_model)
            except Exception as exc:
                error = str(exc)

        return ModelDescriptor(
            role=role,
            env_var=env_var,
            model_id=model_id,
            configured=True,
            capabilities=capabilities,
            catalog_name=catalog_model.name if catalog_model else None,
            context_length=catalog_model.context_length if catalog_model else None,
            error=error,
        )
