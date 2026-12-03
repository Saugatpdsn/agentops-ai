"""Schema conversion helpers."""

from __future__ import annotations

from app.llm.types import (
    LLMResult,
    ModelCapabilities,
    ModelDescriptor,
    ModelListDescription,
)
from app.schemas import (
    CatalogStatusResponse,
    ChatResponse,
    LLMMetadataResponse,
    ModelCapabilitiesResponse,
    ModelDescriptorResponse,
    ModelListResponse,
    TokenUsageResponse,
)


def chat_response_from_result(result: LLMResult) -> ChatResponse:
    return ChatResponse(
        answer=result.text,
        metadata=LLMMetadataResponse(
            requested_model=result.requested_model,
            model=result.model,
            provider=result.provider,
            role=result.role.value,
            latency_ms=result.latency_ms,
            finish_reason=result.finish_reason,
            fallback_used=result.fallback_used,
            fallback_reason=result.fallback_reason,
            generation_id=result.generation_id,
            request_id=result.request_id,
        ),
        usage=TokenUsageResponse(
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            total_tokens=result.usage.total_tokens,
            cached_tokens=result.usage.cached_tokens,
            cost_credits=result.usage.cost_credits,
            cost_source=result.usage.cost_source,
        ),
    )


def capabilities_response(capabilities: ModelCapabilities) -> ModelCapabilitiesResponse:
    return ModelCapabilitiesResponse(
        tool_calling=capabilities.tool_calling,
        structured_output=capabilities.structured_output,
        json_mode=capabilities.json_mode,
        source=capabilities.source,
        verified_at=capabilities.verified_at,
        supported_parameters=list(capabilities.supported_parameters),
    )


def descriptor_response(descriptor: ModelDescriptor) -> ModelDescriptorResponse:
    return ModelDescriptorResponse(
        role=descriptor.role,
        env_var=descriptor.env_var,
        model_id=descriptor.model_id,
        configured=descriptor.configured,
        capabilities=capabilities_response(descriptor.capabilities),
        catalog_name=descriptor.catalog_name,
        context_length=descriptor.context_length,
        error=descriptor.error,
    )


def model_list_response(description: ModelListDescription) -> ModelListResponse:
    return ModelListResponse(
        configured=description.configured,
        models=[descriptor_response(item) for item in description.models],
        catalog=CatalogStatusResponse(
            enabled=description.catalog.enabled,
            reachable=description.catalog.reachable,
            stale=description.catalog.stale,
            url=description.catalog.url,
            error=description.catalog.error,
        ),
    )
