"""Dataset management for evaluations.

Datasets are stored as JSON so they work without a database. The SQL layer
stores evaluation history; dataset definitions are small, versioned files.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.errors import DatasetNotFoundError, InvalidRequestError
from app.core.logging import get_logger
from app.evaluations.types import EvalCase, EvalDataset

logger = get_logger(__name__)

_MAX_CASES = 1_000
_MAX_QUESTION_CHARS = 8_000
_MAX_TEXT_CHARS = 50_000


def _now() -> str:
    return datetime.now(tz=UTC).isoformat()


def _case_to_dict(case: EvalCase) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "question": case.question,
        "ground_truth": case.ground_truth,
        "retrieved_contexts": list(case.retrieved_contexts),
        "generated_answer": case.generated_answer,
        "expected_tools": case.expected_tools,
        "actual_tools": case.actual_tools,
        "expected_citations": case.expected_citations,
        "actual_citations": case.actual_citations,
        "request_id": case.request_id,
        "model": case.model,
        "prompt_version": case.prompt_version,
        "latency_ms": case.latency_ms,
        "metadata": dict(case.metadata),
    }


def case_from_dict(payload: dict[str, Any]) -> EvalCase:
    """Build a case from untrusted JSON with defensive defaults."""

    return EvalCase(
        case_id=str(payload.get("case_id") or uuid.uuid4().hex[:12]),
        question=str(payload.get("question") or ""),
        ground_truth=(
            str(payload["ground_truth"]) if payload.get("ground_truth") is not None else None
        ),
        retrieved_contexts=[str(item) for item in payload.get("retrieved_contexts") or []],
        generated_answer=str(payload.get("generated_answer") or ""),
        expected_tools=(
            [str(item) for item in payload["expected_tools"]]
            if payload.get("expected_tools") is not None
            else None
        ),
        actual_tools=(
            [str(item) for item in payload["actual_tools"]]
            if payload.get("actual_tools") is not None
            else None
        ),
        expected_citations=(
            [int(item) for item in payload["expected_citations"]]
            if payload.get("expected_citations") is not None
            else None
        ),
        actual_citations=(
            [int(item) for item in payload["actual_citations"]]
            if payload.get("actual_citations") is not None
            else None
        ),
        request_id=(
            str(payload["request_id"]) if payload.get("request_id") is not None else None
        ),
        model=str(payload["model"]) if payload.get("model") is not None else None,
        prompt_version=(
            str(payload["prompt_version"]) if payload.get("prompt_version") is not None else None
        ),
        latency_ms=(
            float(payload["latency_ms"]) if payload.get("latency_ms") is not None else None
        ),
        metadata=dict(payload.get("metadata") or {}),
    )


def _dataset_to_dict(dataset: EvalDataset) -> dict[str, Any]:
    return {
        "dataset_id": dataset.dataset_id,
        "name": dataset.name,
        "description": dataset.description,
        "version": dataset.version,
        "created_at": dataset.created_at,
        "updated_at": dataset.updated_at,
        "cases": [_case_to_dict(case) for case in dataset.cases],
    }


def validate_case(case: EvalCase) -> EvalCase:
    if not case.question.strip():
        raise InvalidRequestError("Each evaluation case needs a non-empty question.")
    if len(case.question) > _MAX_QUESTION_CHARS:
        raise InvalidRequestError("Evaluation question is too long.")
    for field_name in ("generated_answer", "ground_truth"):
        value = getattr(case, field_name)
        if value is not None and len(value) > _MAX_TEXT_CHARS:
            raise InvalidRequestError(f"Evaluation {field_name} is too long.")
    if len(case.retrieved_contexts) > 100:
        raise InvalidRequestError("Too many retrieved contexts for one case.")
    if any(len(context) > _MAX_TEXT_CHARS for context in case.retrieved_contexts):
        raise InvalidRequestError("A retrieved context is too long.")
    return case


class DatasetStore:
    """JSON-file dataset store with an in-memory cache."""

    def __init__(self, data_dir: str | Path) -> None:
        self._directory = Path(data_dir).expanduser().resolve()
        self._file = self._directory / "datasets.json"
        self._lock = asyncio.Lock()
        self._cache: dict[str, EvalDataset] | None = None

    @property
    def location(self) -> str:
        return str(self._file)

    def _load_sync(self) -> dict[str, EvalDataset]:
        if not self._file.exists():
            return {}
        try:
            payload = json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("evaluation_dataset_load_failed", extra={"error": type(exc).__name__})
            return {}
        datasets: dict[str, EvalDataset] = {}
        for item in payload.get("datasets", []):
            try:
                datasets[str(item["dataset_id"])] = EvalDataset(
                    dataset_id=str(item["dataset_id"]),
                    name=str(item["name"]),
                    description=str(item.get("description", "")),
                    version=str(item.get("version", "1")),
                    created_at=str(item.get("created_at", _now())),
                    updated_at=str(item.get("updated_at", _now())),
                    cases=[
                        validate_case(case_from_dict(case))
                        for case in item.get("cases", [])
                    ],
                )
            except Exception as exc:  # pragma: no cover - corrupt file guard
                logger.warning(
                    "evaluation_dataset_entry_skipped",
                    extra={"error": type(exc).__name__},
                )
        return datasets

    def _save_sync(self, datasets: dict[str, EvalDataset]) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "datasets": [
                _dataset_to_dict(dataset)
                for dataset in sorted(datasets.values(), key=lambda item: item.created_at)
            ]
        }
        temporary = self._file.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(self._file)

    async def _get_cache(self) -> dict[str, EvalDataset]:
        if self._cache is None:
            self._cache = await asyncio.to_thread(self._load_sync)
        return self._cache

    async def list(self) -> list[EvalDataset]:
        async with self._lock:
            datasets = await self._get_cache()
            return sorted(datasets.values(), key=lambda item: item.created_at, reverse=True)

    async def get(self, dataset_id: str) -> EvalDataset:
        async with self._lock:
            datasets = await self._get_cache()
            dataset = datasets.get(dataset_id)
            if dataset is None:
                raise DatasetNotFoundError(
                    "Evaluation dataset not found.",
                    details={"dataset_id": dataset_id},
                )
            return dataset

    async def create(
        self,
        *,
        name: str,
        description: str = "",
        cases: list[EvalCase],
        dataset_id: str | None = None,
    ) -> EvalDataset:
        clean_name = name.strip()
        if not clean_name:
            raise InvalidRequestError("Dataset name must not be empty.")
        if len(clean_name) > 200:
            raise InvalidRequestError("Dataset name is too long.")
        if not cases:
            raise InvalidRequestError("A dataset needs at least one case.")
        if len(cases) > _MAX_CASES:
            raise InvalidRequestError(f"A dataset may contain at most {_MAX_CASES} cases.")
        seen: set[str] = set()
        validated: list[EvalCase] = []
        for case in cases:
            checked = validate_case(case)
            if checked.case_id in seen:
                raise InvalidRequestError(
                    "Dataset case IDs must be unique.",
                    details={"case_id": checked.case_id},
                )
            seen.add(checked.case_id)
            validated.append(checked)

        now = _now()
        dataset = EvalDataset(
            dataset_id=dataset_id or f"ds_{uuid.uuid4().hex[:12]}",
            name=clean_name,
            description=description.strip()[:2_000],
            cases=validated,
            created_at=now,
            updated_at=now,
        )
        async with self._lock:
            datasets = await self._get_cache()
            datasets[dataset.dataset_id] = dataset
            await asyncio.to_thread(self._save_sync, datasets)
        logger.info(
            "evaluation_dataset_created",
            extra={"dataset_id": dataset.dataset_id, "case_count": len(validated)},
        )
        return dataset

    async def delete(self, dataset_id: str) -> bool:
        async with self._lock:
            datasets = await self._get_cache()
            removed = datasets.pop(dataset_id, None) is not None
            if removed:
                await asyncio.to_thread(self._save_sync, datasets)
        if not removed:
            raise DatasetNotFoundError(
                "Evaluation dataset not found.",
                details={"dataset_id": dataset_id},
            )
        logger.info("evaluation_dataset_deleted", extra={"dataset_id": dataset_id})
        return True
