"""Evaluation orchestration and aggregation."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime

from app.core.config import Settings
from app.core.context import get_request_id
from app.core.errors import EvaluationDisabledError, InvalidRequestError
from app.core.logging import get_logger
from app.evaluations.datasets import DatasetStore, validate_case
from app.evaluations.judge import judge_case
from app.evaluations.metrics import QUALITY_METRICS, composite_score, deterministic_metrics
from app.evaluations.ragas_adapter import ragas_status
from app.evaluations.ragas_adapter import score_case as ragas_score_case
from app.evaluations.repository import EvaluationRepository
from app.evaluations.types import (
    CaseResult,
    EvalCase,
    EvalDataset,
    EvaluationRun,
    MetricAggregate,
    MetricsSummary,
    MetricValue,
    Regression,
    RunSummary,
)
from app.llm.service import OpenRouterLLMService

logger = get_logger(__name__)

_JUDGE_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


def _now() -> str:
    return datetime.now(tz=UTC).isoformat()


def _request_id() -> str | None:
    value = get_request_id()
    return value if value and value != "-" else None


def _aggregate_metrics(cases: Iterable[CaseResult], *, window: int = 0) -> list[MetricValue]:
    grouped: dict[str, list[MetricValue]] = {}
    for case in cases:
        for metric in case.metrics:
            grouped.setdefault(metric.name, []).append(metric)

    aggregates: list[MetricValue] = []
    for name, values in grouped.items():
        available = [item for item in values if item.available and item.value is not None]
        methods = sorted({item.method for item in values})
        method = methods[0] if len(methods) == 1 else "deterministic"
        if not available:
            aggregates.append(
                MetricValue(
                    name=name,
                    value=None,
                    available=False,
                    method=methods[0] if methods else "deterministic",  # type: ignore[arg-type]
                    explanation=(
                        "No case in this run could compute this metric. "
                        f"{len(values)} case(s) reported an explanation."
                    ),
                    sample_count=0,
                )
            )
            continue
        numeric = [float(item.value) for item in available if item.value is not None]
        aggregates.append(
            MetricValue(
                name=name,
                value=round(sum(numeric) / len(numeric), 4),
                available=True,
                method=method,  # type: ignore[arg-type]
                explanation=(
                    f"Mean over {len(numeric)} case(s). "
                    f"{len(values) - len(numeric)} case(s) could not compute it."
                    if len(numeric) < len(values)
                    else f"Mean over {len(numeric)} case(s)."
                ),
                evaluator_model=next(
                    (item.evaluator_model for item in available if item.evaluator_model),
                    None,
                ),
                latency_ms=(
                    round(
                        sum(item.latency_ms or 0.0 for item in available)
                        / len(available),
                        2,
                    )
                    if any(item.latency_ms is not None for item in available)
                    else None
                ),
                sample_count=len(numeric),
            )
        )
    order = {name: index for index, name in enumerate((*QUALITY_METRICS, "response_latency"))}
    aggregates.sort(key=lambda item: order.get(item.name, 99))
    return aggregates


def _run_regressions(
    current: list[MetricValue],
    baseline: EvaluationRun | None,
    threshold: float,
) -> tuple[list[Regression], str | None]:
    if baseline is None:
        return (
            [],
            "No baseline run was found for the same dataset, model, and prompt "
            "version, so regression comparison was skipped.",
        )
    baseline_metrics = {metric.name: metric for metric in baseline.metrics}
    regressions: list[Regression] = []
    for metric in current:
        if metric.name not in QUALITY_METRICS or not metric.available or metric.value is None:
            continue
        previous = baseline_metrics.get(metric.name)
        if previous is None or not previous.available or previous.value is None:
            regressions.append(
                Regression(
                    metric=metric.name,
                    baseline=None,
                    current=metric.value,
                    delta=None,
                    threshold=threshold,
                    direction="insufficient_data",
                    explanation="The baseline run has no usable value for this metric.",
                )
            )
            continue
        delta = round(metric.value - previous.value, 4)
        if delta <= -threshold:
            direction = "regressed"
        elif delta >= threshold:
            direction = "improved"
        else:
            direction = "stable"
        regressions.append(
            Regression(
                metric=metric.name,
                baseline=previous.value,
                current=metric.value,
                delta=delta,
                threshold=threshold,
                direction=direction,  # type: ignore[arg-type]
                explanation=(
                    "Change is larger than the regression threshold."
                    if direction in {"regressed", "improved"}
                    else "Change is within the regression threshold."
                ),
            )
        )
    return regressions, None


class EvaluationService:
    """Runs evaluations, exposes history, and aggregates dashboard metrics."""

    def __init__(
        self,
        settings: Settings,
        *,
        datasets: DatasetStore,
        repository: EvaluationRepository,
        llm: OpenRouterLLMService | None = None,
        persistence_backend: str = "memory",
    ) -> None:
        self._settings = settings
        self._datasets = datasets
        self._repository = repository
        self._llm = llm
        self._persistence_backend = persistence_backend

    @property
    def enabled(self) -> bool:
        return self._settings.evaluations_enabled

    @property
    def datasets(self) -> DatasetStore:
        return self._datasets

    @property
    def persistence_backend(self) -> str:
        return self._persistence_backend

    @property
    def llm_judge_available(self) -> bool:
        return self._llm is not None and self._settings.evaluations_judge_available

    @property
    def ragas_installed(self) -> bool:
        return ragas_status().installed

    def ensure_enabled(self) -> None:
        if not self.enabled:
            raise EvaluationDisabledError(
                "Evaluations are disabled. Set EVALUATIONS_ENABLED=true."
            )

    async def _evaluate_case(
        self,
        case: EvalCase,
        *,
        use_llm_judge: bool,
        dataset_id: str | None,
        request_id: str | None,
    ) -> CaseResult:
        warnings: list[str] = []
        error: str | None = None
        metrics: list[MetricValue] = []
        try:
            metrics = deterministic_metrics(case)
            if use_llm_judge:
                if not self.llm_judge_available:
                    warnings.append(
                        "LLM judge was requested but is unavailable "
                        "(OPENROUTER_API_KEY or OPENROUTER_EVALUATION_MODEL is missing). "
                        "Deterministic metrics were used."
                    )
                else:
                    outcome = await judge_case(
                        self._llm,
                        case,
                        evaluator_model=self._settings.evaluation_model,
                    )
                    if outcome.error:
                        warnings.append(outcome.error)
                    if outcome.available:
                        replacements = {
                            name: MetricValue(
                                name=name,
                                value=value,
                                available=True,
                                method="llm_judged",
                                explanation=outcome.rationales.get(name),
                                evaluator_model=outcome.model,
                                latency_ms=outcome.latency_ms,
                            )
                            for name, value in outcome.scores.items()
                            if name in _JUDGE_METRICS
                        }
                        metrics = [
                            replacements.get(metric.name, metric) for metric in metrics
                        ]

            if self._settings.evaluations_ragas_enabled:
                status = ragas_status()
                if not status.installed:
                    warnings.append(
                        (status.reason or "Ragas is unavailable.")
                        + " Deterministic metrics were used instead."
                    )
                else:
                    ragas_outcome = await ragas_score_case(case, settings=self._settings)
                    if ragas_outcome.error:
                        warnings.append(ragas_outcome.error)
                    if ragas_outcome.available:
                        replacements = {
                            name: MetricValue(
                                name=name,
                                value=value,
                                available=True,
                                method="ragas",
                                evaluator_model=ragas_outcome.model,
                                latency_ms=ragas_outcome.latency_ms,
                            )
                            for name, value in ragas_outcome.scores.items()
                        }
                        metrics = [
                            replacements.get(metric.name, metric) for metric in metrics
                        ]
        except Exception as exc:  # pragma: no cover - per-case isolation
            logger.warning(
                "evaluation_case_failed",
                extra={"case_id": case.case_id, "error": type(exc).__name__},
            )
            error = f"{type(exc).__name__}: {exc}"[:500]

        score = composite_score(metrics)
        passed = (
            None
            if score is None
            else score >= self._settings.evaluations_pass_threshold
        )
        failed = error is not None or passed is False
        return CaseResult(
            case_id=case.case_id,
            question=case.question,
            metrics=metrics,
            composite_score=score,
            passed=passed,
            failed=failed,
            error=error,
            warnings=warnings,
            dataset_id=dataset_id,
            request_id=case.request_id or request_id,
            model=case.model,
            prompt_version=case.prompt_version,
            latency_ms=case.latency_ms,
            created_at=_now(),
        )

    async def _run(
        self,
        cases: list[EvalCase],
        *,
        kind: str,
        dataset_id: str | None,
        dataset_name: str | None,
        use_llm_judge: bool,
        model: str | None,
        prompt_version: str | None,
        request_id: str | None,
    ) -> EvaluationRun:
        self.ensure_enabled()
        if not cases:
            raise InvalidRequestError("At least one evaluation case is required.")
        if len(cases) > self._settings.evaluations_max_batch_size:
            raise InvalidRequestError(
                "Batch size exceeds EVALUATIONS_MAX_BATCH_SIZE "
                f"({self._settings.evaluations_max_batch_size}).",
                details={"max_batch_size": self._settings.evaluations_max_batch_size},
            )

        started = time.perf_counter()
        for case in cases:
            validate_case(case)

        baseline = await self._repository.baseline(
            dataset_id=dataset_id,
            model=model,
            prompt_version=prompt_version,
        )

        results: list[CaseResult] = []
        for case in cases:
            results.append(
                await self._evaluate_case(
                    case,
                    use_llm_judge=use_llm_judge,
                    dataset_id=dataset_id,
                    request_id=request_id,
                )
            )

        aggregate = _aggregate_metrics(results)
        score = composite_score(aggregate)
        scored = [case for case in results if case.passed is not None]
        passed_count = sum(1 for case in scored if case.passed)
        pass_rate = round(passed_count / len(scored), 4) if scored else None
        regressions, regression_note = _run_regressions(
            aggregate, baseline, self._settings.evaluations_regression_threshold
        )
        warnings = [case.error for case in results if case.error]
        if regression_note:
            warnings.append(regression_note)
        judge_models = {
            metric.evaluator_model
            for case in results
            for metric in case.metrics
            if metric.method == "llm_judged" and metric.evaluator_model
        }
        run = EvaluationRun(
            run_id=f"evr_{uuid.uuid4().hex[:16]}",
            kind=kind,  # type: ignore[arg-type]
            created_at=_now(),
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            model=model,
            prompt_version=prompt_version,
            judge_model=next(iter(judge_models), None),
            case_count=len(results),
            failed_count=sum(1 for case in results if case.failed),
            composite_score=score,
            pass_rate=pass_rate,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            metrics=aggregate,
            cases=results,
            regressions=regressions,
            baseline_run_id=baseline.run_id if baseline else None,
            warnings=warnings,
            request_id=request_id,
        )
        await self._repository.save(run)
        logger.info(
            "evaluation_run_completed",
            extra={
                "run_id": run.run_id,
                "kind": kind,
                "case_count": run.case_count,
                "failed_count": run.failed_count,
                "judge_model": run.judge_model,
                "persistence": self._persistence_backend,
            },
        )
        return run

    async def run_single(
        self,
        case: EvalCase,
        *,
        dataset_id: str | None = None,
        dataset_name: str | None = None,
        use_llm_judge: bool | None = None,
        request_id: str | None = None,
    ) -> EvaluationRun:
        return await self._run(
            [case],
            kind="single",
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            use_llm_judge=(
                self._settings.evaluations_llm_judge_default
                if use_llm_judge is None
                else use_llm_judge
            ),
            model=case.model,
            prompt_version=case.prompt_version,
            request_id=case.request_id or request_id or _request_id(),
        )

    async def run_batch(
        self,
        *,
        dataset_id: str | None = None,
        cases: list[EvalCase] | None = None,
        use_llm_judge: bool | None = None,
        model: str | None = None,
        prompt_version: str | None = None,
        request_id: str | None = None,
    ) -> EvaluationRun:
        dataset: EvalDataset | None = None
        if dataset_id is not None:
            dataset = await self._datasets.get(dataset_id)
            cases = list(dataset.cases)
        if not cases:
            raise InvalidRequestError("Provide dataset_id or at least one case.")
        resolved_model = model or next(
            (case.model for case in cases if case.model), None
        )
        resolved_prompt = prompt_version or next(
            (case.prompt_version for case in cases if case.prompt_version), None
        )
        return await self._run(
            cases,
            kind="batch",
            dataset_id=dataset.dataset_id if dataset else dataset_id,
            dataset_name=dataset.name if dataset else None,
            use_llm_judge=(
                self._settings.evaluations_llm_judge_default
                if use_llm_judge is None
                else use_llm_judge
            ),
            model=resolved_model,
            prompt_version=resolved_prompt,
            request_id=request_id or _request_id(),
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
        self.ensure_enabled()
        return await self._repository.list_runs(
            limit=limit,
            dataset_id=dataset_id,
            model=model,
            prompt_version=prompt_version,
            kind=kind,
        )

    async def get_run(self, run_id: str) -> EvaluationRun | None:
        self.ensure_enabled()
        return await self._repository.get(run_id)

    async def metrics_summary(self, *, window: int = 200) -> MetricsSummary:
        self.ensure_enabled()
        runs = await self._repository.recent(limit=window)
        cases = [case for run in runs for case in run.cases]
        aggregates = _aggregate_metrics(cases, window=window)
        notes: list[str] = []
        if not runs:
            notes.append(
                "No evaluation runs have been recorded yet. Metrics will appear "
                "after a single or batch run."
            )
        unavailable = [metric.name for metric in aggregates if not metric.available]
        if unavailable:
            notes.append(
                "Unavailable metrics are reported as null, never zero: "
                + ", ".join(unavailable)
            )
        scored = [case for case in cases if case.passed is not None]
        passed = sum(1 for case in scored if case.passed)
        composite_values = [
            run.composite_score for run in runs if run.composite_score is not None
        ]
        summary_metrics = []
        for metric in aggregates:
            if metric.name == "response_latency":
                values = [
                    float(case.latency_ms)
                    for run in runs
                    for case in run.cases
                    if case.latency_ms is not None
                ]
            else:
                values = [
                    float(item.value)
                    for run in runs
                    for case in run.cases
                    for item in case.metrics
                    if item.name == metric.name and item.available and item.value is not None
                ]
            if not values:
                summary_metrics.append(
                    MetricAggregate(
                        name=metric.name,
                        average=None,
                        minimum=None,
                        maximum=None,
                        sample_count=0,
                        unavailable_count=sum(run.case_count for run in runs),
                        methods=sorted(
                            {
                                item.method
                                for run in runs
                                for case in run.cases
                                for item in case.metrics
                                if item.name == metric.name
                            }
                        ),
                        explanation=metric.explanation
                        or "No case could compute this metric.",
                    )
                )
                continue
            summary_metrics.append(
                MetricAggregate(
                    name=metric.name,
                    average=round(sum(values) / len(values), 4),
                    minimum=round(min(values), 4),
                    maximum=round(max(values), 4),
                    sample_count=len(values),
                    unavailable_count=max(0, len(cases) - len(values)),
                    methods=sorted(
                        {
                            item.method
                            for run in runs
                            for case in run.cases
                            for item in case.metrics
                            if item.name == metric.name
                        }
                    ),
                    explanation=(
                        "Mean over all recorded case-level values in the window. "
                        "LLM-judged and deterministic values are labelled by method."
                    ),
                )
            )
        return MetricsSummary(
            run_count=len(runs),
            case_count=len(cases),
            failed_case_count=sum(1 for case in cases if case.failed),
            pass_rate=round(passed / len(scored), 4) if scored else None,
            composite_average=(
                round(sum(composite_values) / len(composite_values), 4)
                if composite_values
                else None
            ),
            metrics=summary_metrics,
            window=window,
            notes=notes,
        )

    async def comparison(
        self, *, dataset_id: str, limit: int = 20
    ) -> list[RunSummary]:
        """Latest runs for a dataset, suitable for model/prompt comparison."""

        self.ensure_enabled()
        return await self._repository.list_runs(
            limit=limit, dataset_id=dataset_id, kind="batch"
        )

    async def delete_run(self, run_id: str) -> bool:
        # Repositories intentionally expose no delete for auditability.
        raise NotImplementedError("Evaluation history is append-only.")


def replace_case(case: EvalCase, **changes: object) -> EvalCase:
    """Typed helper used by tests and adapters."""

    return replace(case, **changes)
