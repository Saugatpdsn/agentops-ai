from __future__ import annotations

import io

import pytest
from pypdf import PdfWriter

from app.core.errors import (
    DocumentParseError,
    DocumentTooLargeError,
    EmptyDocumentError,
    UnsupportedDocumentError,
)
from app.rag.loaders import default_title, extract_document


def test_text_upload_is_decoded_with_title_and_source_defaults() -> None:
    parsed = extract_document(
        filename="refund-policy.md",
        data=b"# Refunds\n\nWithin 30 days.",
        max_bytes=1000,
    )

    assert parsed.title == "refund policy"
    assert parsed.source == "refund-policy.md"
    assert parsed.mime_type == "text/markdown"
    assert "Within 30 days." in parsed.text


def test_utf8_bom_is_removed() -> None:
    parsed = extract_document(
        filename="notes.txt",
        data="\ufeffhello".encode("utf-8"),
        max_bytes=1000,
    )
    assert parsed.text == "hello"


def test_windows_1252_fallback() -> None:
    parsed = extract_document(
        filename="notes.txt",
        data="caf\u00e9".encode("cp1252"),
        max_bytes=1000,
    )
    assert parsed.text == "caf\u00e9"


def test_title_and_source_overrides_are_used() -> None:
    parsed = extract_document(
        filename="notes.txt",
        data=b"hello",
        max_bytes=1000,
        title="Custom title",
        source="https://example.test/notes",
    )
    assert parsed.title == "Custom title"
    assert parsed.source == "https://example.test/notes"


def test_unsupported_extension_is_rejected() -> None:
    with pytest.raises(UnsupportedDocumentError):
        extract_document(filename="data.csv", data=b"a,b", max_bytes=1000)


def test_oversized_upload_is_rejected() -> None:
    with pytest.raises(DocumentTooLargeError):
        extract_document(filename="notes.txt", data=b"x" * 20, max_bytes=10)


def test_empty_upload_is_rejected() -> None:
    with pytest.raises(EmptyDocumentError):
        extract_document(filename="notes.txt", data=b"", max_bytes=1000)


def test_pdf_without_text_is_rejected() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    buffer = io.BytesIO()
    writer.write(buffer)

    with pytest.raises(EmptyDocumentError):
        extract_document(filename="blank.pdf", data=buffer.getvalue(), max_bytes=100_000)


def test_invalid_pdf_is_reported_as_parse_error() -> None:
    with pytest.raises(DocumentParseError):
        extract_document(filename="broken.pdf", data=b"not a pdf", max_bytes=1000)


def test_default_title_normalizes_separators() -> None:
    assert default_title("my_report-final.md") == "my report final"
