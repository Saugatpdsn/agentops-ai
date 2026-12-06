"""Optional Ragas scoring.

Ragas is not a required dependency. When ``ragas`` is installed and
``EVALUATIONS_RAGAS_ENABLED=true``, this adapter runs the LLM-based Ragas
metrics through the same OpenRouter credentials as the rest of the application.
Any missing dependency, unsupported version, or provider failure is returned as
an explicit error so the caller can keep deterministic results and warn the
user instead of reporting zeros.
"""

from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass, field

from app.core.config import Settings
from app.core.logging import get_logger
from app.evaluations.metrics import normalise_score
from app.evaluations.types import EvalCase

logger = get_logger(__name__)

RAGAS_METRICS = ("faithfulness", "context_precision", "context_recall")


@dataclass
class RagasStatus:
    installed: bool
    reason: str | None = None


@dataclass
class RagasOutcome:
    scores: dict[str, float] = field(default_factory=dict)
    model: str | None = None
    latency_ms: float | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return bool(self.scores)


def ragas_status() -> RagasStatus:
    try:
        installed = importlib.util.find_spec("ragas") is not None
    except Exception:  # pragma: no cover - import guard
        installed = False
    if installed:
        return RagasStatus(installed=True)
    return RagasStatus(
        installed=False,
        reason="Ragas is not installed. Install the optional 'eval' extra.",
    )


def _sample_payload(case: EvalCase) -> dict[str, object]:
    payload: dict[str, object] = {
        "user_input": case.question,
        "response": case.generated_answer,
        "retrieved_contexts": list(case.retrieved_contexts),
    }
    if case.ground_truth:
        payload["reference"] = case.ground_truth
    return payload


def _build_llm(settings: Settings):
    from langchain_openrouter import ChatOpenRouter

    if not settings.has_openrouter_api_key or not settings.evaluation_model:
        raise RuntimeError(
            "Ragas needs OPENROUTER_API_KEY and OPENROUTER_EVALUATION_MODEL."
        )
    return ChatOpenRouter(
        model=settings.evaluation_model,
        api_key=settings.openrouter_api_key.get_secret_value(),  # type: ignore[union-attr]
        base_url=settings.openrouter_base_url,
        app_url=settings.openrouter_site_url,
        app_title=settings.openrouter_app_name,
        temperature=0.0,
        max_retries=0,
        timeout=int(settings.openrouter_timeout_seconds * 1000),
    )


async def score_case(case: EvalCase, *, settings: Settings) -> RagasOutcome:
    status = ragas_status()
    if not status.installed:
        return RagasOutcome(error=status.reason or "Ragas is unavailable.")
    if not case.generated_answer.strip() or not case.retrieved_contexts:
        return RagasOutcome(
            error=(
                "Ragas needs a generated answer and retrieved contexts for this case."
            )
        )

    started = time.perf_counter()
    try:
        from ragas import EvaluationDataset, SingleTurnSample, evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import context_precision, context_recall, faithfulness

        llm = LangchainLLMWrapper(_build_llm(settings))
        sample = SingleTurnSample(**_sample_payload(case))
        dataset = EvaluationDataset(samples=[sample])
        result = evaluate(
            dataset,
            metrics=[faithfulness, context_precision, context_recall],
            llm=llm,
            raise_exceptions=False,
        )
        scores: dict[str, float] = {}
        frame = result.to_pandas()
        if len(frame):
            row = frame.iloc[0]
            for name in RAGAS_METRICS:
                if name in row:
                    score = normalise_score(row[name])
                    if score is not None:
                        scores[name] = score
        latency = round((time.perf_counter() - started) * 1000, 2)
        if not scores:
            return RagasOutcome(
                model=settings.evaluation_model,
                latency_ms=latency,
                error="Ragas returned no usable scores.",
            )
        return RagasOutcome(
            scores=scores,
            model=settings.evaluation_model,
            latency_ms=latency,
        )
    except Exception as exc:
        logger.warning(
            "evaluation_ragas_failed",
            extra={"error": type(exc).__name__, "case_id": case.case_id},
        )
        return RagasOutcome(
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            error=f"Ragas scoring failed: {type(exc).__name__}",
        )
