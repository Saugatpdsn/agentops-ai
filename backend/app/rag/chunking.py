"""Deterministic, offset-preserving text chunking."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from app.rag.types import Chunk

_SENTENCE_END = re.compile(r"[.!?][\"')\]]*(?=\s)")


def normalize_text(text: str) -> str:
    """Normalize line endings and redundant whitespace without changing words."""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+\n", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def content_hash(text: str) -> str:
    """Stable SHA-256 used for content-addressed document and chunk IDs."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _find_break(window: str, minimum: int) -> int | None:
    """Find a readable break point at or after ``minimum`` in ``window``."""

    double_newline = window.rfind("\n\n", minimum)
    if double_newline >= minimum:
        return double_newline + 2

    sentence_end = None
    for match in _SENTENCE_END.finditer(window, minimum):
        sentence_end = match.end()
    if sentence_end is not None and sentence_end < len(window):
        return sentence_end

    newline = window.rfind("\n", minimum)
    if newline >= minimum:
        return newline + 1

    whitespace = max(
        window.rfind(" ", minimum),
        window.rfind("\t", minimum),
    )
    if whitespace >= minimum:
        return whitespace
    return None


def chunk_text(
    text: str,
    *,
    document_id: str,
    title: str,
    source: str,
    content_hash_value: str,
    chunk_size: int,
    overlap: int,
    metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    """Split normalized text into overlapping chunks.

    Offsets refer to the normalized text. Chunks never skip source characters;
    overlap is applied at a word boundary where possible.
    """

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    if not text:
        return []

    chunks: list[Chunk] = []
    length = len(text)
    cursor = 0
    index = 0
    chunk_metadata = dict(metadata or {})

    while cursor < length:
        hard_end = min(length, cursor + chunk_size)
        end = hard_end
        if hard_end < length:
            window = text[cursor:hard_end]
            minimum = max(1, int(len(window) * 0.55))
            break_at = _find_break(window, minimum)
            if break_at is not None and break_at > 0:
                end = cursor + break_at
        if end <= cursor:
            end = hard_end

        raw = text[cursor:end]
        left_trim = len(raw) - len(raw.lstrip())
        right_trimmed = raw.rstrip()
        start = cursor + left_trim
        stop = cursor + len(right_trimmed)

        if stop > start:
            chunks.append(
                Chunk(
                    chunk_id=f"{document_id}-{index:04d}",
                    document_id=document_id,
                    title=title,
                    source=source,
                    text=text[start:stop],
                    index=index,
                    char_start=start,
                    char_end=stop,
                    content_hash=content_hash_value,
                    metadata=chunk_metadata,
                )
            )
            index += 1

        if end >= length:
            break

        candidate = max(end - overlap, cursor + 1)
        # Move to a word boundary without ever skipping past the previous chunk.
        while (
            candidate < length
            and candidate > 0
            and not text[candidate].isspace()
            and not text[candidate - 1].isspace()
        ):
            candidate += 1
        candidate = min(candidate, end)
        while candidate < length and text[candidate].isspace():
            candidate += 1
        cursor = candidate

    return chunks
