"""Dataset validation and JSON persistence tests."""

from __future__ import annotations

import pytest

from app.core.errors import DatasetNotFoundError, InvalidRequestError
from app.evaluations.datasets import DatasetStore, case_from_dict
from app.evaluations.types import EvalCase


def _case(case_id: str = "c1", question: str = "What is the refund window?") -> EvalCase:
    return EvalCase(case_id=case_id, question=question, generated_answer="30 days")


def test_case_from_dict_tolerates_missing_fields() -> None:
    case = case_from_dict({"question": "hello"})

    assert case.case_id
    assert case.question == "hello"
    assert case.generated_answer == ""
    assert case.retrieved_contexts == []
    assert case.expected_tools is None
    assert case.expected_citations is None


async def test_create_list_get_and_delete(tmp_path) -> None:
    store = DatasetStore(tmp_path)

    created = await store.create(
        name="Refunds",
        description="Refund questions",
        cases=[_case("a"), _case("b", "How long do refunds take?")],
    )

    assert created.dataset_id.startswith("ds_")
    assert created.version == "1"
    listed = await store.list()
    assert [item.dataset_id for item in listed] == [created.dataset_id]
    fetched = await store.get(created.dataset_id)
    assert fetched.name == "Refunds"
    assert len(fetched.cases) == 2

    assert await store.delete(created.dataset_id) is True
    assert await store.list() == []
    with pytest.raises(DatasetNotFoundError):
        await store.get(created.dataset_id)


async def test_dataset_survives_reopen(tmp_path) -> None:
    first = DatasetStore(tmp_path)
    created = await first.create(name="Persisted", cases=[_case()])

    reopened = DatasetStore(tmp_path)
    fetched = await reopened.get(created.dataset_id)

    assert fetched.name == "Persisted"
    assert fetched.cases[0].question == "What is the refund window?"


async def test_invalid_datasets_are_rejected(tmp_path) -> None:
    store = DatasetStore(tmp_path)

    with pytest.raises(InvalidRequestError):
        await store.create(name="", cases=[_case()])
    with pytest.raises(InvalidRequestError):
        await store.create(name="Empty", cases=[])
    with pytest.raises(InvalidRequestError):
        await store.create(name="Blank question", cases=[_case(question="   ")])
    with pytest.raises(InvalidRequestError):
        await store.create(name="Duplicates", cases=[_case("same"), _case("same")])


async def test_delete_missing_dataset_raises(tmp_path) -> None:
    store = DatasetStore(tmp_path)

    with pytest.raises(DatasetNotFoundError):
        await store.delete("missing")
