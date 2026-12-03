from __future__ import annotations

import itertools

import pytest

from app.rag.chunking import chunk_text, content_hash, normalize_text


def _chunks(text: str, *, size: int = 180, overlap: int = 40):
    normalized = normalize_text(text)
    return normalized, chunk_text(
        normalized,
        document_id="doc_test",
        title="Test",
        source="test.md",
        content_hash_value=content_hash(normalized),
        chunk_size=size,
        overlap=overlap,
        metadata={"category": "test"},
    )


def test_normalize_collapses_excess_blank_lines_and_trailing_spaces() -> None:
    assert normalize_text("  hello  \r\n\r\n\r\nworld \t\r\n") == "hello\n\nworld"


def test_short_text_produces_one_chunk() -> None:
    normalized, chunks = _chunks("A short document about refunds.")

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.text == normalized
    assert chunk.char_start == 0
    assert chunk.char_end == len(normalized)
    assert chunk.chunk_id == "doc_test-0000"
    assert chunk.metadata == {"category": "test"}


def test_long_text_is_split_with_bounded_chunks_and_overlap() -> None:
    paragraph = (
        "AgentOps AI retrieves evidence from local documents. "
        "Citations point back to the exact chunk that supported the answer. "
    )
    normalized, chunks = _chunks(paragraph * 30, size=200, overlap=50)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 200 for chunk in chunks)
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.text == normalized[chunk.char_start : chunk.char_end]
        assert chunk.char_start >= 0
        assert chunk.char_end <= len(normalized)
    for previous, current in itertools.pairwise(chunks):
        assert current.char_start <= previous.char_end
        assert current.char_start > previous.char_start


def test_sentence_boundary_is_preferred() -> None:
    text = (
        "First sentence has useful context. Second sentence explains the policy. "
        "Third sentence adds more detail. Fourth sentence closes the document."
    )
    _, chunks = _chunks(text, size=90, overlap=10)

    assert chunks[0].text.endswith(".")


def test_whitespace_only_text_produces_no_chunks() -> None:
    _, chunks = _chunks("   \n\n\t   ")
    assert chunks == []


def test_invalid_chunk_parameters_raise() -> None:
    with pytest.raises(ValueError):
        _chunks("text", size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_text(
            "text",
            document_id="doc",
            title="t",
            source="s",
            content_hash_value="h",
            chunk_size=0,
            overlap=0,
        )


def test_content_hash_is_stable_and_sensitive() -> None:
    assert content_hash("alpha") == content_hash("alpha")
    assert content_hash("alpha") != content_hash("beta")
    assert len(content_hash("alpha")) == 64
