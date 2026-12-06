"""Evaluation service orchestration tests (offline, no paid calls)."""

from __future__ import annotations

import pytest
from tests.fakes import FakeLLMService

from app.core.config import Settings
from app.core.errors import EvaluationDisabledError
from app.evaluations.datasets import DatasetStore
from app.evaluations.repository import MemoryEvaluationRepository
from app.evaluations.service import EvaluationService
from app.evaluations.types import EvalCase
from app.persistence.database import Database


def _settings(tmp_path, **overrides) -> Settings:
    values = {
        "_env_file": None,
        "environment": "test",
        "openrouter_api_key": None,
        "openrouter_model": None,
        "openrouter_validate_models": False,
        "rag_enabled": False,
        "mcp_enabled": False,
        "evaluations_enabled": True,
        "evaluations_data_dir": str(tmp_path / "evaluations"),
        "evaluations_llm_judge_default": False,
        "evaluations_pass_threshold": 0.5,
        "evaluations_regression_threshold": 0.05,
        "evaluations_max_batch_size": 10,
    }
    values.update(overrides)
    return Settings(**values)


def _service(
    tmp_path,
    *,
    llm=None,
    repository=None,
    **overrides,
) -> tuple[EvaluationService, DatasetStore, MemoryEvaluationRepository]:
    settings = _settings(tmp_path, **overrides)
    datasets = DatasetStore(settings.evaluations_data_dir)
    repository = repository or MemoryEvaluationRepository(max_history=50)
    service = EvaluationService(
        settings,
        datasets=datasets,
        repository=repository,
        llm=llm,
        persistence_backend="memory",
    )
    return service, datasets, repository


def _case(
    *,
    answer: str = "refund window is 30 days",
    case_id: str = "c1",
    dataset_id: str | None = None,
) -> EvalCase:
    del dataset_id
    return EvalCase(
        case_id=case_id,
        question="refund window",
        ground_truth="refund window is 30 days",
        retrieved_contexts=["refund window is 30 days"],
        generated_answer=answer,
        expected_tools=["search_documents"],
        actual_tools=["search_documents"],
        expected_citations=[1],
        actual_citations=[1],
        latency_ms=42.0,
        model="test/model",
        prompt_version="v1",
    )


async def test_single_run_records_composite_and_history(tmp_path) -> None:
    service, _, repository = _service(tmp_path)

    run = await service.run_single(_case())

    assert run.kind == "single"
    assert run.case_count == 1
    assert run.failed_count == 0
    assert run.composite_score == 1.0
    assert run.pass_rate == 1.0
    assert run.metrics
    assert run.cases[0].passed is True
    assert run.cases[0].failed is False
    assert run.request_id is None
    stored = await repository.get(run.run_id)
    assert stored is not None
    assert stored.composite_score == 1.0

    summary = await service.metrics_summary(window=10)
    assert summary.run_count == 1
    assert summary.case_count == 1
    assert summary.failed_case_count == 0
    assert summary.composite_average == 1.0
    assert summary.pass_rate == 1.0


async def test_batch_run_uses_dataset_cases(tmp_path) -> None:
    service, datasets, _ = _service(tmp_path, evaluations_pass_threshold=0.9)
    dataset = await datasets.create(
        name="Batch",
        cases=[_case(case_id="a"), _case(case_id="b", answer="unrelated")],
    )

    run = await service.run_batch(dataset_id=dataset.dataset_id)

    assert run.kind == "batch"
    assert run.dataset_id == dataset.dataset_id
    assert run.dataset_name == "Batch"
    assert run.case_count == 2
    assert run.failed_count == 1
    assert run.composite_score is not None
    assert 0.0 <= run.composite_score < 1.0


async def test_regression_comparison_flags_a_drop(tmp_path) -> None:
    service, _, _ = _service(tmp_path)
    dataset_id = "ds_regression"

    first = await service.run_single(_case(), dataset_id=dataset_id)
    second = await service.run_single(
        _case(answer="unrelated text"), dataset_id=dataset_id
    )

    assert second.baseline_run_id == first.run_id
    directions = {item.metric: item.direction for item in second.regressions}
    assert directions.get("faithfulness") == "regressed"
    assert directions.get("answer_relevancy") == "regressed"
    assert any("baseline" in warning.lower() for warning in first.warnings)


async def test_llm_judge_falls_back_to_deterministic_metrics(tmp_path) -> None:
    llm = FakeLLMService()
    service, _, _ = _service(tmp_path, llm=llm)

    run = await service.run_single(_case(), use_llm_judge=True)

    assert llm.chat_calls == 0
    assert run.cases[0].metrics
    assert all(metric.method == "deterministic" for metric in run.cases[0].metrics)
    assert any("LLM judge was requested" in item for item in run.cases[0].warnings)


async def test_ragas_enabled_but_missing_warns_and_falls_back(tmp_path) -> None:
    service, _, _ = _service(tmp_path, evaluations_ragas_enabled=True)

    run = await service.run_single(_case())

    assert run.cases[0].metrics
    assert all(metric.method == "deterministic" for metric in run.cases[0].metrics)
    assert any("Ragas" in item for item in run.cases[0].warnings)
    assert service.ragas_installed is False


async def test_failed_case_is_preserved(tmp_path, monkeypatch) -> None:
    import app.evaluations.service as service_module

    def _boom(case):
        raise RuntimeError("metric engine exploded")

    monkeypatch.setattr(service_module, "deterministic_metrics", _boom)
    service, _, _ = _service(tmp_path)

    run = await service.run_single(_case())

    assert run.failed_count == 1
    assert run.composite_score is None
    assert run.cases[0].failed is True
    assert run.cases[0].error is not None
    assert "metric engine exploded" in run.cases[0].error
    assert run.warnings


async def test_disabled_evaluations_raise(tmp_path) -> None:
    service, _, _ = _service(tmp_path, evaluations_enabled=False)

    with pytest.raises(EvaluationDisabledError):
        await service.run_single(_case())
    with pytest.raises(EvaluationDisabledError):
        await service.metrics_summary()


async def test_missing_ground_truth_is_reported_as_unavailable(tmp_path) -> None:
    service, _, _ = _service(tmp_path)
    case = EvalCase(
        case_id="no-truth",
        question="refund window",
        retrieved_contexts=["refund window is 30 days"],
        generated_answer="refund window is 30 days",
    )

    run = await service.run_single(case)
    metrics = {metric.name: metric for metric in run.metrics}

    assert metrics["context_recall"].available is False
    assert metrics["context_recall"].value is None
    summary = await service.metrics_summary()
    assert any("never zero" in note for note in summary.notes)


async def test_sql_repository_persists_across_reopen(tmp_path) -> None:
    url = f"sqlite+aiosqlite:///{(tmp_path / 'eval.db').as_posix()}"
    settings = _settings(tmp_path, database_url=url, database_auto_create=False)

    first_db = Database(settings)
    await first_db.init(create_all=True)
    try:
        from app.evaluations.repository import SqlEvaluationRepository

        first_repo = SqlEvaluationRepository(first_db)
        service = EvaluationService(
            settings,
            datasets=DatasetStore(settings.evaluations_data_dir),
            repository=first_repo,
            llm=None,
            persistence_backend="sqlite",
        )
        run = await service.run_single(_case(), dataset_id="ds_sql")
    finally:
        await first_db.aclose()

    second_db = Database(settings)
    await second_db.init(create_all=False)
    try:
        from app.evaluations.repository import SqlEvaluationRepository

        repo = SqlEvaluationRepository(second_db)
        restored = await repo.get(run.run_id)
        assert restored is not None
        assert restored.run_id == run.run_id
        assert restored.composite_score == run.composite_score
        assert restored.cases[0].case_id == "c1"
        assert [item.run_id for item in await repo.list_runs()] == [run.run_id]
        assert await repo.baseline(
            dataset_id="ds_sql", model="test/model", prompt_version="v1"
        ) is not None
    finally:
        await second_db.aclose()
