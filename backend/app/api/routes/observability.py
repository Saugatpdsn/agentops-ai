"""Local trace and runtime-metrics endpoints for the dashboard.

These endpoints read the privacy-safe in-process buffer. They do not query
Langfuse or an OTLP backend, so they work in local development without any
external observability account.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.api.deps import ObservabilityDep
from app.schemas import (
    ClearTracesResponse,
    RuntimeMetricsResponse,
    TraceDetailResponse,
    TraceListResponse,
)
from app.schemas.mappers import (
    runtime_metrics_response,
    trace_detail_response,
    trace_summary_response,
)

router = APIRouter(tags=["observability"], prefix="/observability")


@router.get("/traces", response_model=TraceListResponse)
async def list_traces(
    observability: ObservabilityDep,
    limit: int = Query(default=50, ge=1, le=500),
    name: str | None = Query(default=None, max_length=200),
    request_id: str | None = Query(default=None, max_length=128),
) -> TraceListResponse:
    enabled = observability.local_traces_enabled
    traces = observability.trace_list(limit=limit, name=name, request_id=request_id)
    return TraceListResponse(
        enabled=enabled,
        traces=[trace_summary_response(item) for item in traces],
        count=len(traces),
        limit=limit,
        reason=None if enabled else "observability_disabled_or_local_traces_off",
    )


@router.get("/traces/{trace_id}", response_model=TraceDetailResponse)
async def get_trace(
    trace_id: str,
    observability: ObservabilityDep,
) -> TraceDetailResponse:
    detail = observability.trace_detail(trace_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Trace not found.")
    return trace_detail_response(detail)


@router.delete("/traces", response_model=ClearTracesResponse)
async def clear_traces(observability: ObservabilityDep) -> ClearTracesResponse:
    return ClearTracesResponse(cleared=observability.clear_local_traces())


@router.get("/metrics", response_model=RuntimeMetricsResponse)
async def runtime_metrics(observability: ObservabilityDep) -> RuntimeMetricsResponse:
    return runtime_metrics_response(observability.runtime_snapshot())
