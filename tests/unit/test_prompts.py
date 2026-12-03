from __future__ import annotations

from app.rag.prompts import (
    build_citations,
    build_grounded_prompt,
    extract_cited_markers,
)
from app.rag.types import Chunk, SearchHit


def _hit(text: str, marker_source: str = "doc.md", score: float = 0.8) -> SearchHit:
    return SearchHit(
        chunk=Chunk(
            chunk_id=f"chunk-{marker_source}",
            document_id="doc",
            title="Doc",
            source=marker_source,
            text=text,
            index=0,
            char_start=0,
            char_end=len(text),
            content_hash="hash",
        ),
        score=score,
    )


def test_prompt_numbers_sources_and_respects_budget() -> None:
    hits = [_hit("A" * 30, "a.md"), _hit("B" * 30, "b.md")]
    prompt, used = build_grounded_prompt(
        "What?",
        hits,
        max_context_chars=80,
    )

    assert "Question:\nWhat?" in prompt
    assert "[1] Doc (source: a.md)" in prompt
    assert "[2] Doc (source: b.md)" not in prompt
    assert [marker for marker, _ in used] == [1]


def test_prompt_truncates_single_long_source() -> None:
    prompt, used = build_grounded_prompt(
        "Question",
        [_hit("x" * 500)],
        max_context_chars=100,
    )
    assert len(used) == 1
    assert len(prompt) < 500


def test_extract_cited_markers_removes_invalid_and_duplicates() -> None:
    assert extract_cited_markers("[2] then [1] then [2] then [9]", available=2) == [2, 1]
    assert extract_cited_markers("no citations", available=3) == []


def test_build_citations_maps_only_used_markers() -> None:
    hits = [_hit("First source", "a.md", 0.9), _hit("Second source", "b.md", 0.7)]
    citations = build_citations(
        "Answer [2].",
        [(1, hits[0]), (2, hits[1])],
        excerpt_chars=50,
    )

    assert len(citations) == 1
    assert citations[0].marker == 2
    assert citations[0].chunk.source == "b.md"
    assert citations[0].excerpt == "Second source"
    assert citations[0].score == 0.7


def test_citation_excerpt_is_compact_and_truncated() -> None:
    hit = _hit("one   two three four five six seven", "a.md")
    citations = build_citations(
        "[1]",
        [(1, hit)],
        excerpt_chars=14,
    )
    assert citations[0].excerpt == "one two three…"
