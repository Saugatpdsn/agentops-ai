"""Text extraction for JSON, text, Markdown, and PDF uploads."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from app.core.errors import (
    DocumentParseError,
    DocumentTooLargeError,
    EmptyDocumentError,
    UnsupportedDocumentError,
)

_TEXT_SUFFIXES = {".txt", ".text", ".md", ".markdown"}
_SUPPORTED_SUFFIXES = sorted(_TEXT_SUFFIXES | {".pdf"})


@dataclass(frozen=True)
class ParsedDocument:
    """Text extracted from an uploaded file."""

    title: str
    source: str
    text: str
    mime_type: str


def default_title(filename: str) -> str:
    """Create a readable title from a filename stem."""

    stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    return stem[:300] or "Untitled document"


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentParseError(
        "The text file is not valid UTF-8 or Windows-1252.",
        details={"encodings_tried": ["utf-8-sig", "cp1252"]},
    )


def _extract_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # pragma: no cover - depends on PDF internals
                raise DocumentParseError(
                    "The PDF is encrypted and could not be opened.",
                    details={},
                ) from exc
        pages: list[str] = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text)
        return "\n\n".join(pages)
    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError(
            "The PDF could not be parsed.",
            details={"reason": type(exc).__name__},
        ) from exc


def extract_document(
    *,
    filename: str,
    data: bytes,
    max_bytes: int,
    title: str | None = None,
    source: str | None = None,
) -> ParsedDocument:
    """Validate an upload and return normalized-ready text and metadata."""

    if not filename or not filename.strip():
        raise UnsupportedDocumentError(
            "A filename is required to determine the document type.",
            details={"supported_extensions": _SUPPORTED_SUFFIXES},
        )
    if len(data) > max_bytes:
        raise DocumentTooLargeError(
            f"Upload exceeds the {max_bytes} byte limit.",
            details={"max_bytes": max_bytes, "actual_bytes": len(data)},
        )
    if not data:
        raise EmptyDocumentError("The uploaded file is empty.")

    suffix = Path(filename).suffix.lower()
    if suffix not in _TEXT_SUFFIXES and suffix != ".pdf":
        raise UnsupportedDocumentError(
            f"Unsupported document extension: {suffix or '(none)'}.",
            details={"supported_extensions": _SUPPORTED_SUFFIXES},
        )

    if suffix == ".pdf":
        text = _extract_pdf(data)
        mime_type = "application/pdf"
    else:
        text = _decode_text(data)
        mime_type = "text/markdown" if suffix in {".md", ".markdown"} else "text/plain"

    if not text.strip():
        raise EmptyDocumentError(
            "No extractable text was found in the document.",
            details={"filename": filename},
        )

    return ParsedDocument(
        title=(title or default_title(filename)).strip()[:300],
        source=(source or filename).strip()[:500],
        text=text,
        mime_type=mime_type,
    )
