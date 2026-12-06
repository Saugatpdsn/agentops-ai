"""Deterministic evaluation metrics.

These metrics are lexical approximations intended for offline regression
testing. They are labelled ``deterministic`` and never claim to be Ragas or an
LLM judge. Real judge-based metrics can replace them when enabled.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

from app.evaluations.types import EvalCase, MetricMethod, MetricValue

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


def tokenize(text: str | None) -> list[str]:
    """Lowercase tokenization with a small stopword list."""

    if not text:
        return []
    return [
        token
        for token in _TOKEN_PATTERN.findall(text.lower())
        if token not in _STOPWORDS
    ]


def _token_set(text: str | None) -> set[str]:
    return set(tokenize(text))


def _safe_divide(numerator: float, denominator: float) -> float | None:
    if denominator <= 0:
        return None
    return round(max(0.0, min(1.0, numerator / denominator)), 4)


def _unavailable(
    name: str,
    explanation: str,
    *,
    method: MetricMethod = "deterministic",
) -> MetricValue:
    return MetricValue(
        name=name,
        value=None,
        available=False,
        method=method,
        explanation=explanation,
    )


def _metric(
    name: str,
    value: float | None,
    explanation: str | None = None,
    *,
    method: MetricMethod = "deterministic",
    evaluator_model: str | None = None,
    latency_ms: float | None = None,
) -> MetricValue:
    if value is None:
        return _unavailable(name, explanation or "Metric could not be computed.")
    return MetricValue(
        name=name,
        value=round(value, 4),
        available=True,
        method=method,
        explanation=explanation,
        evaluator_model=evaluator_model,
        latency_ms=latency_ms,
    )


def coverage(reference: Iterable[str], candidate: Iterable[str]) -> float | None:
    """Fraction of reference tokens present in the candidate token set."""

    reference_set = set(reference)
    candidate_set = set(candidate)
    if not reference_set:
        return None
    return _safe_divide(len(reference_set & candidate_set), len(reference_set))


def set_f1(expected: Iterable[object], actual: Iterable[object]) -> float:
    """F1 over two finite sets."""

    expected_set = set(expected)
    actual_set = set(actual)
    if not expected_set and not actual_set:
        return 1.0
    if not expected_set or not actual_set:
        return 0.0
    true_positives = len(expected_set & actual_set)
    if true_positives == 0:
        return 0.0
    precision = true_positives / len(actual_set)
    recall = true_positives / len(expected_set)
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


def _context_text(case: EvalCase) -> str:
    return "\n".join(case.retrieved_contexts)


def deterministic_metrics(case: EvalCase) -> list[MetricValue]:
    """Compute every deterministic metric that the case can support."""

    metrics: list[MetricValue] = []
    answer_tokens = tokenize(case.generated_answer)
    context_tokens = tokenize(_context_text(case))
    question_tokens = tokenize(case.question)
    ground_truth_tokens = tokenize(case.ground_truth)

    # Faithfulness as answer-token support in the retrieved context.
    if not case.generated_answer.strip():
        metrics.append(
            _unavailable("faithfulness", "No generated answer was supplied.")
        )
    elif not case.retrieved_contexts:
        metrics.append(
            _unavailable(
                "faithfulness",
                "No retrieved contexts were supplied; groundedness cannot be checked.",
            )
        )
    else:
        support = coverage(answer_tokens, context_tokens)
        metrics.append(
            _metric(
                "faithfulness",
                support,
                "Lexical proxy: fraction of answer tokens found in the retrieved "
                "contexts. Enable the LLM judge or Ragas for semantic scoring.",
            )
        )

    # Answer relevancy as question-term coverage in the answer.
    if not case.generated_answer.strip():
        metrics.append(
            _unavailable("answer_relevancy", "No generated answer was supplied.")
        )
    elif not question_tokens:
        metrics.append(
            _unavailable("answer_relevancy", "The question has no usable terms.")
        )
    else:
        relevancy = coverage(question_tokens, answer_tokens)
        metrics.append(
            _metric(
                "answer_relevancy",
                relevancy,
                "Lexical proxy: fraction of question terms present in the answer.",
            )
        )

    # Context precision: share of retrieved contexts that overlap the question
    # or the ground truth.
    if not case.retrieved_contexts:
        metrics.append(
            _unavailable("context_precision", "No retrieved contexts were supplied.")
        )
    else:
        anchor = ground_truth_tokens or question_tokens
        if not anchor:
            metrics.append(
                _unavailable(
                    "context_precision",
                    "Neither ground truth nor question terms are available.",
                )
            )
        else:
            anchor_set = set(anchor)
            relevant = 0
            for context in case.retrieved_contexts:
                if anchor_set & _token_set(context):
                    relevant += 1
            precision = _safe_divide(relevant, len(case.retrieved_contexts))
            metrics.append(
                _metric(
                    "context_precision",
                    precision,
                    "Fraction of retrieved contexts sharing terms with the ground "
                    "truth or the question.",
                )
            )

    # Context recall requires ground truth.
    if not ground_truth_tokens:
        metrics.append(
            _unavailable(
                "context_recall",
                "No ground-truth answer was supplied; recall is undefined.",
            )
        )
    elif not case.retrieved_contexts:
        metrics.append(
            _unavailable("context_recall", "No retrieved contexts were supplied.")
        )
    else:
        recall = coverage(ground_truth_tokens, context_tokens)
        metrics.append(
            _metric(
                "context_recall",
                recall,
                "Fraction of ground-truth terms present in the retrieved contexts.",
            )
        )

    # Citation accuracy. Expected citations are a set of source markers.
    if case.expected_citations is None:
        if case.actual_citations:
            valid = [
                marker
                for marker in case.actual_citations
                if 1 <= marker <= len(case.retrieved_contexts)
            ]
            metrics.append(
                _metric(
                    "citation_accuracy",
                    _safe_divide(len(valid), len(case.actual_citations)),
                    "No expected citations supplied; scored as the fraction of "
                    "citation markers that reference a retrieved source.",
                )
            )
        else:
            metrics.append(
                _unavailable(
                    "citation_accuracy",
                    "No expected citations and no generated citations were supplied.",
                )
            )
    else:
        metrics.append(
            _metric(
                "citation_accuracy",
                set_f1(case.expected_citations, case.actual_citations or []),
                "F1 between expected and generated citation markers.",
            )
        )

    # Tool selection accuracy. None means the expectation was not supplied.
    if case.expected_tools is None:
        metrics.append(
            _unavailable(
                "tool_selection_accuracy",
                "No expected tools were supplied; tool selection was not scored.",
            )
        )
    else:
        metrics.append(
            _metric(
                "tool_selection_accuracy",
                set_f1(case.expected_tools, case.actual_tools or []),
                "F1 between expected and actual MCP tool names.",
            )
        )

    # Retrieval quality: if ground truth exists, reuse recall; otherwise score
    # how many retrieved contexts overlap the question.
    if not case.retrieved_contexts:
        metrics.append(
            _unavailable("retrieval_quality", "No retrieved contexts were supplied.")
        )
    elif ground_truth_tokens:
        quality = coverage(ground_truth_tokens, context_tokens)
        metrics.append(
            _metric(
                "retrieval_quality",
                quality,
                "Ground-truth term coverage of the retrieved contexts.",
            )
        )
    elif question_tokens:
        question_set = set(question_tokens)
        relevant = sum(
            1 for context in case.retrieved_contexts if question_set & _token_set(context)
        )
        metrics.append(
            _metric(
                "retrieval_quality",
                _safe_divide(relevant, len(case.retrieved_contexts)),
                "Share of retrieved contexts overlapping the question terms.",
            )
        )
    else:
        metrics.append(
            _unavailable("retrieval_quality", "No question terms are available.")
        )

    # Latency is reported as a value, not a 0-1 quality score.
    if case.latency_ms is None:
        metrics.append(
            _unavailable("response_latency", "No latency measurement was supplied.")
        )
    else:
        metrics.append(
            MetricValue(
                name="response_latency",
                value=round(max(0.0, case.latency_ms), 2),
                available=True,
                method="deterministic",
                explanation="Observed end-to-end latency in milliseconds.",
            )
        )

    return metrics


QUALITY_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "citation_accuracy",
    "tool_selection_accuracy",
    "retrieval_quality",
)


def composite_score(metrics: Iterable[MetricValue]) -> float | None:
    values = [
        metric.value
        for metric in metrics
        if metric.name in QUALITY_METRICS
        and metric.available
        and metric.value is not None
    ]
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def normalise_score(value: object) -> float | None:
    """Clamp judge output to 0..1, rejecting NaN and booleans."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    return round(max(0.0, min(1.0, numeric)), 4)
