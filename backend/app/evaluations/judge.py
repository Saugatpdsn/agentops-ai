"""Optional LLM-as-judge scoring through the centralized OpenRouter gateway.

The judge returns four 0-1 scores. It is opt-in, uses the configured evaluation
model, and records the model name plus latency with every result. It never
returns or logs hidden reasoning: only short rationales are requested.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from app.core.errors import AppError
from app.core.logging import get_logger
from app.evaluations.metrics import normalise_score
from app.evaluations.types import EvalCase
from app.llm.service import OpenRouterLLMService
from app.llm.types import ModelRole

logger = get_logger(__name__)

_MAX_CONTEXTS = 6
_MAX_CONTEXT_CHARS = 1_200
_MAX_ANSWER_CHARS = 4_000
_MAX_QUESTION_CHARS = 2_000

_SYSTEM_PROMPT = """You are an evaluation judge for a retrieval-augmented assistant.

Score each metric from 0.0 to 1.0 using the supplied question, answer, retrieved
contexts, and optional ground truth.
- faithfulness: every claim in the answer is supported by the contexts.
- answer_relevancy: the answer actually addresses the question.
- context_precision: the retrieved contexts are relevant and not noisy.
- context_recall: the contexts contain the information needed for the ground
  truth. Return null when no ground truth is supplied.
- citation notes: mention only clear citation problems in the rationale.
Return short rationales (at most one sentence each). Do not include step-by-step
reasoning, hidden chain-of-thought, or speculation beyond the supplied material.
"""


class JudgeScores(BaseModel):
    """Schema requested from the evaluation model."""

    faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    answer_relevancy: float | None = Field(default=None, ge=0.0, le=1.0)
    context_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    context_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    faithfulness_rationale: str | None = Field(default=None, max_length=300)
    answer_relevancy_rationale: str | None = Field(default=None, max_length=300)
    context_precision_rationale: str | None = Field(default=None, max_length=300)
    context_recall_rationale: str | None = Field(default=None, max_length=300)


@dataclass
class JudgeOutcome:
    """Parsed scores plus provenance."""

    scores: dict[str, float] = field(default_factory=dict)
    rationales: dict[str, str] = field(default_factory=dict)
    model: str | None = None
    latency_ms: float | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return bool(self.scores)


def _clip(text: str, limit: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def build_judge_prompt(case: EvalCase) -> str:
    contexts = case.retrieved_contexts[:_MAX_CONTEXTS]
    context_block = "\n\n".join(
        f"[{index}] {_clip(context, _MAX_CONTEXT_CHARS)}"
        for index, context in enumerate(contexts, start=1)
    )
    if not context_block:
        context_block = "(no contexts supplied)"
    ground_truth = _clip(case.ground_truth, _MAX_ANSWER_CHARS) if case.ground_truth else "(none)"
    return (
        f"QUESTION:\n{_clip(case.question, _MAX_QUESTION_CHARS)}\n\n"
        f"GROUND TRUTH:\n{ground_truth}\n\n"
        f"ANSWER:\n{_clip(case.generated_answer, _MAX_ANSWER_CHARS) or '(empty)'}\n\n"
        f"RETRIEVED CONTEXTS:\n{context_block}"
    )


async def judge_case(
    llm: OpenRouterLLMService | None,
    case: EvalCase,
    *,
    evaluator_model: str | None = None,
) -> JudgeOutcome:
    """Score a case with the evaluation model, returning a structured failure."""

    if llm is None:
        return JudgeOutcome(
            error=(
                "LLM judge is unavailable because no LLM service is configured. "
                "Deterministic metrics were used instead."
            )
        )

    started = time.perf_counter()
    try:
        result = await llm.structured(
            ModelRole.EVALUATION,
            JudgeScores,
            build_judge_prompt(case),
            system=_SYSTEM_PROMPT,
            temperature=0.0,
        )
    except AppError as exc:
        logger.warning(
            "evaluation_judge_failed",
            extra={"error": exc.code, "request_id": case.request_id},
        )
        return JudgeOutcome(
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            error=f"LLM judge failed ({exc.code}): {exc.message}",
        )
    except Exception as exc:  # pragma: no cover - defensive provider guard
        logger.warning(
            "evaluation_judge_unexpected_failure",
            extra={"error": type(exc).__name__},
        )
        return JudgeOutcome(
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            error=f"LLM judge failed: {type(exc).__name__}",
        )

    parsed: JudgeScores | None = result.value if isinstance(result.value, JudgeScores) else None
    if parsed is None:
        return JudgeOutcome(
            model=getattr(getattr(result, "llm", None), "model", evaluator_model),
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            error="LLM judge returned no parseable scores.",
        )

    scores: dict[str, float] = {}
    rationales: dict[str, str] = {}
    for name in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        score = normalise_score(getattr(parsed, name))
        if score is not None:
            scores[name] = score
        rationale = getattr(parsed, f"{name}_rationale")
        if isinstance(rationale, str) and rationale.strip():
            rationales[name] = _clip(rationale, 300)

    if not scores:
        return JudgeOutcome(
            model=getattr(getattr(result, "llm", None), "model", evaluator_model),
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            error="LLM judge returned no usable scores.",
        )

    return JudgeOutcome(
        scores=scores,
        rationales=rationales,
        model=getattr(getattr(result, "llm", None), "model", evaluator_model),
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
    )
