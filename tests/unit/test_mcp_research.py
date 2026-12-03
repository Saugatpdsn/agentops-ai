"""Unit tests for the research MCP server's pure helpers.

These tests do not start the MCP server or touch the network.
"""

from __future__ import annotations

import pytest

from app.mcp.servers import research_server as research


def test_collapse_normalizes_blank_lines() -> None:
    text = "  First   line \r\n\r\n\r\n Second\tline  \n"

    assert research._collapse(text) == "First line\n\nSecond line"


def test_truncate_keeps_short_text() -> None:
    text, truncated = research._truncate("short text", 100)

    assert text == "short text"
    assert truncated is False


def test_truncate_cuts_on_word_boundary() -> None:
    text, truncated = research._truncate("alpha beta gamma delta", 16)

    assert text == "alpha beta…"
    assert truncated is True


def test_private_ip_detection() -> None:
    assert research._is_private_ip("127.0.0.1") is True
    assert research._is_private_ip("10.0.0.1") is True
    assert research._is_private_ip("::1") is True
    assert research._is_private_ip("8.8.8.8") is False


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file",
        "http://localhost:8000/",
        "http://127.0.0.1/",
        "http://[::1]/",
        "http://user:pass@8.8.8.8/",
        "not-a-url",
    ],
)
async def test_validate_url_rejects_unsafe_targets(url: str) -> None:
    with pytest.raises(ValueError):
        await research._validate_url(url)


async def test_validate_url_allows_public_literal_ip() -> None:
    # A literal public IP avoids DNS resolution, keeping the test offline.
    await research._validate_url("http://8.8.8.8/")


def test_html_extractor_drops_scripts_and_keeps_structure() -> None:
    html = """
    <html>
      <head>
        <title> Example   Page </title>
        <style>body { color: red; }</style>
        <script>alert("nope")</script>
      </head>
      <body>
        <h1>Hello</h1>
        <p>World &amp; friends.</p>
        <noscript>fallback</noscript>
      </body>
    </html>
    """

    title, text = research._extract_text(html.encode("utf-8"), "text/html", "utf-8")

    assert title == "Example Page"
    assert "Hello" in text
    assert "World & friends." in text
    assert "alert" not in text
    assert "color: red" not in text
    assert "fallback" not in text


def test_extract_text_returns_plain_text_for_non_html() -> None:
    title, text = research._extract_text(b'{"ok": true}\n', "application/json", "utf-8")

    assert title == ""
    assert text == '{"ok": true}'


def test_extract_text_respects_declared_encoding() -> None:
    title, text = research._extract_text("café".encode("latin-1"), "text/plain", "latin-1")

    assert title == ""
    assert text == "café"
