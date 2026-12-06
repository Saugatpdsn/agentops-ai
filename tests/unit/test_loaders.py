from __future__ import annotations

import io
import zipfile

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


_DOCX_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Refund policy</w:t></w:r></w:p>
    <w:p><w:r><w:t>Within </w:t></w:r><w:r><w:t>30 days.</w:t></w:r></w:p>
  </w:body>
</w:document>
"""


def _docx_bytes(*, document_xml: str = _DOCX_XML) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", document_xml)
    return buffer.getvalue()


def test_docx_paragraphs_are_extracted() -> None:
    parsed = extract_document(
        filename="policy.docx",
        data=_docx_bytes(),
        max_bytes=10_000,
    )

    assert parsed.text == "Refund policy\n\nWithin 30 days."
    assert parsed.mime_type.endswith("wordprocessingml.document")


def test_docx_without_document_xml_is_rejected() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/other.xml", "<xml/>")

    with pytest.raises(DocumentParseError):
        extract_document(filename="broken.docx", data=buffer.getvalue(), max_bytes=1000)


def test_invalid_docx_archive_is_rejected() -> None:
    with pytest.raises(DocumentParseError):
        extract_document(filename="broken.docx", data=b"not a zip", max_bytes=1000)


def test_docx_with_malformed_xml_is_rejected() -> None:
    with pytest.raises(DocumentParseError):
        extract_document(
            filename="broken.docx",
            data=_docx_bytes(document_xml="<w:document>"),
            max_bytes=1000,
        )
