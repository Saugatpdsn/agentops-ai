"""Evaluation domain types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

MetricMethod = Literal["deterministic", "llm_judged", "ragas"]


@dataclass(frozen=True)
class EvalCase:
    """One evaluation example.

    ``expected_tools``/``actual_tools`` and the citation fields use ``None`` to
    mean "not provided". An empty list is meaningful: it asserts that no tool
    was expected or that no citation was produced.
    """

    case_id: str
    question: str
    ground_truth: str | None = None
    retrieved_contexts: list[str] = field(default_factory=list)
    generated_answer: str = ""
    expected_tools: list[str] | None = None
    actual_tools: list[str] | None = None
    expected_citations: list[int] | None = None
    actual_citations: list[int] | None = None
    request_id: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    latency_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalDataset:
    """A named collection of evaluation cases."""

    dataset_id: str
    name: str
    description: str
    cases: list[EvalCase]
    created_at: str
    updated_at: str
    version: str = "1"


@dataclass(frozen=True)
class MetricValue:
    """One metric result.

    ``value`` stays ``None`` when the metric cannot be computed. The
    ``explanation`` then says why instead of silently reporting zero.
    """

    name: str
    value: float | None
    available: bool
    method: MetricMethod
    explanation: str | None = None
    evaluator_model: str | None = None
    latency_ms: float | None = None
    sample_count: int = 1


@dataclass(frozen=True)
class CaseResult:
    """Evaluation outcome for a single case."""

    case_id: str
    question: str
    metrics: list[MetricValue]
    composite_score: float | None
    passed: bool | None
    failed: bool
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    dataset_id: str | None = None
    request_id: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    latency_ms: float | None = None
    created_at: str = ""


@dataclass(frozen=True)
class Regression:
    """A metric that moved beyond the configured threshold."""

    metric: str
    baseline: float | None
    current: float | None
    delta: float | None
    threshold: float
    direction: Literal["regressed", "improved", "stable", "insufficient_data"]
    explanation: str


@dataclass(frozen=True)
class EvaluationRun:
    """A single-case or batch evaluation run."""

    run_id: str
    kind: Literal["single", "batch"]
    created_at: str
    dataset_id: str | None
    dataset_name: str | None
    model: str | None
    prompt_version: str | None
    judge_model: str | None
    case_count: int
    failed_count: int
    composite_score: float | None
    pass_rate: float | None
    latency_ms: float
    metrics: list[MetricValue]
    cases: list[CaseResult]
    regressions: list[Regression] = field(default_factory=list)
    baseline_run_id: str | None = None
    warnings: list[str] = field(default_factory=list)
    request_id: str | None = None


@dataclass(frozen=True)
class RunSummary:
    """Lightweight history row for run lists."""

    run_id: str
    kind: Literal["single", "batch"]
    created_at: str
    dataset_id: str | None
    dataset_name: str | None
    model: str | None
    prompt_version: str | None
    judge_model: str | None
    case_count: int
    failed_count: int
    composite_score: float | None
    pass_rate: float | None
    latency_ms: float
    request_id: str | None = None


@dataclass(frozen=True)
class MetricAggregate:
    """Aggregate for one metric across recent runs."""

    name: str
    average: float | None
    minimum: float | None
    maximum: float | None
    sample_count: int
    unavailable_count: int
    methods: list[str] = field(default_factory=list)
    explanation: str | None = None


@dataclass(frozen=True)
class MetricsSummary:
    """Aggregated metrics plus run counts for the dashboard."""

    run_count: int
    case_count: int
    failed_case_count: int
    pass_rate: float | None
    composite_average: float | None
    metrics: list[MetricAggregate]
    window: int
    notes: list[str] = field(default_factory=list)
