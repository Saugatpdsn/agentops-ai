"""Deterministic evaluation metric tests.

Every unavailable metric must stay ``None`` with an explanation; the composite
score only averages quality metrics that were actually computed.
"""

from __future__ import annotations

from app.evaluations.metrics import (
    QUALITY_METRICS,
    composite_score,
    deterministic_metrics,
    normalise_score,
    set_f1,
    tokenize,
)
from app.evaluations.types import EvalCase


def _metrics(case: EvalCase) -> dict[str, object]:
    return {metric.name: metric for metric in deterministic_metrics(case)}


def test_tokenize_drops_stopwords_and_punctuation() -> None:
    assert tokenize("What is the refund window?") == ["refund", "window"]


def test_full_case_scores_every_metric() -> None:
    case = EvalCase(
        case_id="c1",
        question="refund window",
        ground_truth="refund window is 30 days",
        retrieved_contexts=["refund window is 30 days"],
        generated_answer="refund window is 30 days",
        expected_tools=["search_documents"],
        actual_tools=["search_documents"],
        expected_citations=[1],
        actual_citations=[1],
        latency_ms=42.0,
    )

    metrics = _metrics(case)

    for name in QUALITY_METRICS:
        assert metrics[name].available is True, name
        assert metrics[name].value == 1.0, name
        assert metrics[name].method == "deterministic"
    latency = metrics["response_latency"]
    assert latency.available is True
    assert latency.value == 42.0
    assert composite_score(metrics.values()) == 1.0


def test_missing_inputs_are_unavailable_not_zero() -> None:
    case = EvalCase(
        case_id="c2",
        question="What is the refund window?",
        generated_answer="",
    )

    metrics = _metrics(case)

    for name in (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "citation_accuracy",
        "tool_selection_accuracy",
        "retrieval_quality",
        "response_latency",
    ):
        metric = metrics[name]
        assert metric.available is False, name
        assert metric.value is None, name
        assert metric.explanation, name
    assert composite_score(metrics.values()) is None


def test_partial_context_precision_and_citation_f1() -> None:
    case = EvalCase(
        case_id="c3",
        question="refund window",
        ground_truth="refund window is 30 days",
        retrieved_contexts=[
            "refund window is 30 days",
            "shipping is unrelated to this question",
            "another unrelated note",
        ],
        generated_answer="refund window is 30 days",
        expected_citations=[1, 2],
        actual_citations=[1],
    )

    metrics = _metrics(case)

    assert metrics["context_precision"].value == 0.3333
    assert metrics["citation_accuracy"].value == 0.6667
    assert metrics["context_recall"].value == 1.0


def test_tool_selection_uses_f1() -> None:
    case = EvalCase(
        case_id="c4",
        question="find documents",
        expected_tools=["a", "b"],
        actual_tools=["b", "c"],
    )

    metric = _metrics(case)["tool_selection_accuracy"]

    assert metric.available is True
    assert metric.value == 0.5
    assert set_f1({"a", "b"}, {"b", "c"}) == 0.5


def test_citations_without_expectation_score_valid_markers() -> None:
    case = EvalCase(
        case_id="c5",
        question="refund window",
        retrieved_contexts=["one", "two"],
        generated_answer="refund window",
        actual_citations=[1, 3],
    )

    metric = _metrics(case)["citation_accuracy"]

    assert metric.available is True
    # Marker 3 does not reference a retrieved source, so only 1 of 2 is valid.
    assert metric.value == 0.5


def test_retrieval_quality_without_ground_truth_uses_question_overlap() -> None:
    case = EvalCase(
        case_id="c6",
        question="refund window",
        retrieved_contexts=["refund window details", "shipping policy"],
        generated_answer="refund window",
    )

    metric = _metrics(case)["retrieval_quality"]

    assert metric.available is True
    assert metric.value == 0.5


def test_empty_expected_tool_list_is_meaningful() -> None:
    case = EvalCase(
        case_id="c7",
        question="just answer",
        expected_tools=[],
        actual_tools=[],
    )

    metric = _metrics(case)["tool_selection_accuracy"]

    assert metric.available is True
    assert metric.value == 1.0


def test_normalise_score_rejects_invalid_values() -> None:
    assert normalise_score(0.5) == 0.5
    assert normalise_score(2) == 1.0
    assert normalise_score(-1) == 0.0
    assert normalise_score(True) is None
    assert normalise_score(float("nan")) is None
    assert normalise_score(float("inf")) is None
    assert normalise_score("0.4") is None
