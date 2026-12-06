"""Evaluation endpoints: datasets, single runs, batch runs, history, metrics."""

from __future__ import annotations

from fastapi import APIRouter, Query, status

from app.api.deps import EvaluationsServiceDep
from app.schemas import (
    BatchEvaluationRequest,
    DatasetCreateRequest,
    DatasetDetailResponse,
    DatasetListResponse,
    DeleteDatasetResponse,
    EvaluationRunResponse,
    MetricsSummaryResponse,
    RunListResponse,
    SingleEvaluationRequest,
)
from app.schemas.mappers import (
    dataset_detail_response,
    dataset_summary_response,
    eval_case_from_input,
    evaluation_run_response,
    metrics_summary_response,
    run_list_response,
)

router = APIRouter(tags=["evaluations"], prefix="/evaluations")


@router.get("/datasets", response_model=DatasetListResponse)
async def list_datasets(service: EvaluationsServiceDep) -> DatasetListResponse:
    datasets = await service.datasets.list()
    return DatasetListResponse(
        datasets=[dataset_summary_response(dataset) for dataset in datasets],
        count=len(datasets),
    )


@router.post(
    "/datasets",
    response_model=DatasetDetailResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_dataset(
    payload: DatasetCreateRequest,
    service: EvaluationsServiceDep,
) -> DatasetDetailResponse:
    dataset = await service.datasets.create(
        name=payload.name,
        description=payload.description,
        cases=[eval_case_from_input(case) for case in payload.cases],
    )
    return dataset_detail_response(dataset)


@router.get("/datasets/{dataset_id}", response_model=DatasetDetailResponse)
async def get_dataset(
    dataset_id: str,
    service: EvaluationsServiceDep,
) -> DatasetDetailResponse:
    return dataset_detail_response(await service.datasets.get(dataset_id))


@router.delete("/datasets/{dataset_id}", response_model=DeleteDatasetResponse)
async def delete_dataset(
    dataset_id: str,
    service: EvaluationsServiceDep,
) -> DeleteDatasetResponse:
    await service.datasets.delete(dataset_id)
    return DeleteDatasetResponse(dataset_id=dataset_id, deleted=True)


@router.post("/run", response_model=EvaluationRunResponse)
async def run_single(
    payload: SingleEvaluationRequest,
    service: EvaluationsServiceDep,
) -> EvaluationRunResponse:
    run = await service.run_single(
        eval_case_from_input(payload.case),
        dataset_id=payload.dataset_id,
        use_llm_judge=payload.use_llm_judge,
    )
    return evaluation_run_response(run)


@router.post("/run-batch", response_model=EvaluationRunResponse)
async def run_batch(
    payload: BatchEvaluationRequest,
    service: EvaluationsServiceDep,
) -> EvaluationRunResponse:
    cases = (
        [eval_case_from_input(case) for case in payload.cases]
        if payload.cases is not None
        else None
    )
    run = await service.run_batch(
        dataset_id=payload.dataset_id,
        cases=cases,
        use_llm_judge=payload.use_llm_judge,
        model=payload.model,
        prompt_version=payload.prompt_version,
    )
    return evaluation_run_response(run)


@router.get("/results", response_model=RunListResponse)
async def list_results(
    service: EvaluationsServiceDep,
    limit: int = Query(default=50, ge=1, le=500),
    dataset_id: str | None = Query(default=None, max_length=64),
    model: str | None = Query(default=None, max_length=200),
    prompt_version: str | None = Query(default=None, max_length=64),
    kind: str | None = Query(default=None, pattern="^(single|batch)$"),
) -> RunListResponse:
    runs = await service.list_runs(
        limit=limit,
        dataset_id=dataset_id,
        model=model,
        prompt_version=prompt_version,
        kind=kind,
    )
    return run_list_response(runs, limit=limit)


@router.get("/results/{run_id}", response_model=EvaluationRunResponse)
async def get_result(run_id: str, service: EvaluationsServiceDep) -> EvaluationRunResponse:
    run = await service.get_run(run_id)
    if run is None:
        from app.core.errors import EvaluationNotFoundError

        raise EvaluationNotFoundError(
            "Evaluation run not found.", details={"run_id": run_id}
        )
    return evaluation_run_response(run)


@router.get("/metrics", response_model=MetricsSummaryResponse)
async def metrics(
    service: EvaluationsServiceDep,
    window: int = Query(default=200, ge=1, le=1_000),
) -> MetricsSummaryResponse:
    return metrics_summary_response(await service.metrics_summary(window=window))


@router.get("/comparison", response_model=RunListResponse)
async def comparison(
    service: EvaluationsServiceDep,
    dataset_id: str = Query(min_length=1, max_length=64),
    limit: int = Query(default=20, ge=1, le=100),
) -> RunListResponse:
    runs = await service.comparison(dataset_id=dataset_id, limit=limit)
    return run_list_response(runs, limit=limit)
