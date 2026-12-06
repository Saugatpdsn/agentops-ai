"""Evaluation run repositories: in-memory and SQLAlchemy-backed."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict
from typing import Any, Protocol

from sqlalchemy import select

from app.core.logging import get_logger
from app.evaluations.types import (
    CaseResult,
    EvaluationRun,
    MetricValue,
    Regression,
    RunSummary,
)
from app.persistence.database import Database
from app.persistence.models import EvaluationCaseModel, EvaluationRunModel

logger = get_logger(__name__)


def run_to_dict(run: EvaluationRun) -> dict[str, Any]:
    return asdict(run)


def run_from_dict(payload: dict[str, Any]) -> EvaluationRun:
    """Rebuild a run from stored JSON, tolerating older payloads."""

    metrics = [MetricValue(**item) for item in payload.get("metrics", [])]
    cases = []
    for item in payload.get("cases", []):
        case_metrics = [MetricValue(**metric) for metric in item.get("metrics", [])]
        cases.append(
            CaseResult(
                case_id=str(item.get("case_id", "")),
                question=str(item.get("question", "")),
                metrics=case_metrics,
                composite_score=item.get("composite_score"),
                passed=item.get("passed"),
                failed=bool(item.get("failed", False)),
                error=item.get("error"),
                warnings=list(item.get("warnings") or []),
                dataset_id=item.get("dataset_id"),
                request_id=item.get("request_id"),
                model=item.get("model"),
                prompt_version=item.get("prompt_version"),
                latency_ms=item.get("latency_ms"),
                created_at=str(item.get("created_at", "")),
            )
        )
    regressions = [
        Regression(
            metric=str(item.get("metric", "")),
            baseline=item.get("baseline"),
            current=item.get("current"),
            delta=item.get("delta"),
            threshold=float(item.get("threshold", 0.0)),
            direction=item.get("direction", "insufficient_data"),
            explanation=str(item.get("explanation", "")),
        )
        for item in payload.get("regressions", [])
    ]
    return EvaluationRun(
        run_id=str(payload["run_id"]),
        kind=payload.get("kind", "single"),
        created_at=str(payload.get("created_at", "")),
        dataset_id=payload.get("dataset_id"),
        dataset_name=payload.get("dataset_name"),
        model=payload.get("model"),
        prompt_version=payload.get("prompt_version"),
        judge_model=payload.get("judge_model"),
        case_count=int(payload.get("case_count", len(cases))),
        failed_count=int(payload.get("failed_count", 0)),
        composite_score=payload.get("composite_score"),
        pass_rate=payload.get("pass_rate"),
        latency_ms=float(payload.get("latency_ms", 0.0)),
        metrics=metrics,
        cases=cases,
        regressions=regressions,
        baseline_run_id=payload.get("baseline_run_id"),
        warnings=list(payload.get("warnings") or []),
        request_id=payload.get("request_id"),
    )


def _summary(run: EvaluationRun) -> RunSummary:
    return RunSummary(
        run_id=run.run_id,
        kind=run.kind,
        created_at=run.created_at,
        dataset_id=run.dataset_id,
        dataset_name=run.dataset_name,
        model=run.model,
        prompt_version=run.prompt_version,
        judge_model=run.judge_model,
        case_count=run.case_count,
        failed_count=run.failed_count,
        composite_score=run.composite_score,
        pass_rate=run.pass_rate,
        latency_ms=run.latency_ms,
        request_id=run.request_id,
    )


class EvaluationRepository(Protocol):
    """Storage interface used by the evaluation service."""

    async def save(self, run: EvaluationRun) -> None: ...

    async def list_runs(
        self,
        *,
        limit: int = 50,
        dataset_id: str | None = None,
        model: str | None = None,
        prompt_version: str | None = None,
        kind: str | None = None,
    ) -> list[RunSummary]: ...

    async def get(self, run_id: str) -> EvaluationRun | None: ...

    async def recent(self, *, limit: int = 50) -> list[EvaluationRun]: ...

    async def baseline(
        self,
        *,
        dataset_id: str | None,
        model: str | None,
        prompt_version: str | None,
    ) -> EvaluationRun | None: ...


class MemoryEvaluationRepository:
    """Bounded in-process history used when no database is configured."""

    def __init__(self, max_history: int = 1_000) -> None:
        self._runs: deque[EvaluationRun] = deque(maxlen=max_history)
        self._by_id: dict[str, EvaluationRun] = {}

    async def save(self, run: EvaluationRun) -> None:
        if len(self._runs) == self._runs.maxlen:
            oldest = self._runs[0]
            self._by_id.pop(oldest.run_id, None)
        self._runs.append(run)
        self._by_id[run.run_id] = run

    async def list_runs(
        self,
        *,
        limit: int = 50,
        dataset_id: str | None = None,
        model: str | None = None,
        prompt_version: str | None = None,
        kind: str | None = None,
    ) -> list[RunSummary]:
        runs = list(reversed(self._runs))
        return [
            _summary(run)
            for run in runs
            if (dataset_id is None or run.dataset_id == dataset_id)
            and (model is None or run.model == model)
            and (prompt_version is None or run.prompt_version == prompt_version)
            and (kind is None or run.kind == kind)
        ][:limit]

    async def get(self, run_id: str) -> EvaluationRun | None:
        return self._by_id.get(run_id)

    async def recent(self, *, limit: int = 50) -> list[EvaluationRun]:
        return list(reversed(self._runs))[:limit]

    async def baseline(
        self,
        *,
        dataset_id: str | None,
        model: str | None,
        prompt_version: str | None,
    ) -> EvaluationRun | None:
        for run in reversed(self._runs):
            if run.dataset_id != dataset_id:
                continue
            if model is not None and run.model != model:
                continue
            if prompt_version is not None and run.prompt_version != prompt_version:
                continue
            return run
        return None


class SqlEvaluationRepository:
    """Durable repository backed by the configured async database."""

    def __init__(self, database: Database, max_history: int = 1_000) -> None:
        self._database = database
        self._max_history = max_history

    async def save(self, run: EvaluationRun) -> None:
        async with self._database.session() as session:
            session.add(
                EvaluationRunModel(
                    id=run.run_id,
                    kind=run.kind,
                    created_at=run.created_at,
                    dataset_id=run.dataset_id,
                    dataset_name=run.dataset_name,
                    model=run.model,
                    prompt_version=run.prompt_version,
                    judge_model=run.judge_model,
                    case_count=run.case_count,
                    failed_count=run.failed_count,
                    composite_score=run.composite_score,
                    pass_rate=run.pass_rate,
                    latency_ms=run.latency_ms,
                    request_id=run.request_id,
                    baseline_run_id=run.baseline_run_id,
                    warnings=list(run.warnings),
                    regressions=[asdict(item) for item in run.regressions],
                    metrics=[asdict(item) for item in run.metrics],
                    payload=run_to_dict(run),
                    cases=[
                        EvaluationCaseModel(
                            dataset_id=run.dataset_id,
                            case_id=case.case_id,
                            question=case.question,
                            model=case.model,
                            prompt_version=case.prompt_version,
                            request_id=case.request_id,
                            composite_score=case.composite_score,
                            passed=case.passed,
                            failed=case.failed,
                            error=case.error,
                            latency_ms=case.latency_ms,
                            created_at=case.created_at,
                            metrics=[asdict(item) for item in case.metrics],
                            warnings=list(case.warnings),
                        )
                        for case in run.cases
                    ],
                )
            )

    async def list_runs(
        self,
        *,
        limit: int = 50,
        dataset_id: str | None = None,
        model: str | None = None,
        prompt_version: str | None = None,
        kind: str | None = None,
    ) -> list[RunSummary]:
        statement = select(EvaluationRunModel).order_by(EvaluationRunModel.created_at.desc())
        if dataset_id is not None:
            statement = statement.where(EvaluationRunModel.dataset_id == dataset_id)
        if model is not None:
            statement = statement.where(EvaluationRunModel.model == model)
        if prompt_version is not None:
            statement = statement.where(
                EvaluationRunModel.prompt_version == prompt_version
            )
        if kind is not None:
            statement = statement.where(EvaluationRunModel.kind == kind)
        statement = statement.limit(limit)
        async with self._database.session() as session:
            rows = (await session.execute(statement)).scalars().all()
        return [
            RunSummary(
                run_id=row.id,
                kind=row.kind,  # type: ignore[arg-type]
                created_at=row.created_at,
                dataset_id=row.dataset_id,
                dataset_name=row.dataset_name,
                model=row.model,
                prompt_version=row.prompt_version,
                judge_model=row.judge_model,
                case_count=row.case_count,
                failed_count=row.failed_count,
                composite_score=row.composite_score,
                pass_rate=row.pass_rate,
                latency_ms=row.latency_ms,
                request_id=row.request_id,
            )
            for row in rows
        ]

    async def get(self, run_id: str) -> EvaluationRun | None:
        async with self._database.session() as session:
            row = await session.get(EvaluationRunModel, run_id)
        if row is None:
            return None
        return run_from_dict(row.payload)

    async def recent(self, *, limit: int = 50) -> list[EvaluationRun]:
        statement = (
            select(EvaluationRunModel)
            .order_by(EvaluationRunModel.created_at.desc())
            .limit(limit)
        )
        async with self._database.session() as session:
            rows = (await session.execute(statement)).scalars().all()
        return [run_from_dict(row.payload) for row in rows]

    async def baseline(
        self,
        *,
        dataset_id: str | None,
        model: str | None,
        prompt_version: str | None,
    ) -> EvaluationRun | None:
        statement = select(EvaluationRunModel).order_by(EvaluationRunModel.created_at.desc())
        if dataset_id is None:
            statement = statement.where(EvaluationRunModel.dataset_id.is_(None))
        else:
            statement = statement.where(EvaluationRunModel.dataset_id == dataset_id)
        if model is not None:
            statement = statement.where(EvaluationRunModel.model == model)
        if prompt_version is not None:
            statement = statement.where(
                EvaluationRunModel.prompt_version == prompt_version
            )
        statement = statement.limit(1)
        async with self._database.session() as session:
            row = (await session.execute(statement)).scalars().first()
        return run_from_dict(row.payload) if row is not None else None
