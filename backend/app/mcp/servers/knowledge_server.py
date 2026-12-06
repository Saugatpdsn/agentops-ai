"""Knowledge-base MCP server.

This server is launched by the backend as a stdio subprocess. It calls the
FastAPI knowledge endpoints instead of opening ChromaDB directly, so only one
process owns the local index.
"""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

BASE_URL = os.getenv("AGENTOPS_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_PREFIX = os.getenv("AGENTOPS_API_PREFIX", "/api/v1").rstrip("/")
HTTP_TIMEOUT = float(os.getenv("MCP_HTTP_TIMEOUT_SECONDS", "15"))
API_KEY = os.getenv("AGENTOPS_API_KEY", "").strip()
API_KEY_HEADER = os.getenv("AGENTOPS_API_KEY_HEADER", "X-API-Key").strip() or "X-API-Key"

server = MCPServer(
    "agentops-knowledge",
    instructions=(
        "Search the local AgentOps AI knowledge base and fetch document details. "
        "Results include the document source and character offsets for citation."
    ),
)


async def _request(
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = f"{BASE_URL}{API_PREFIX}{path}"
    headers = {API_KEY_HEADER: API_KEY} if API_KEY else None
    try:
        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
            response = await client.request(
                method, url, json=json_body, headers=headers
            )
    except httpx.HTTPError as exc:
        raise ToolError(
            f"Knowledge API request failed: {type(exc).__name__}"
        ) from exc

    if response.status_code >= 400:
        message = response.text[:300]
        try:
            payload = response.json()
            message = payload.get("error", {}).get("message", message)
        except ValueError:
            pass
        raise ToolError(
            f"Knowledge API returned HTTP {response.status_code}: {message}"
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise ToolError("Knowledge API returned a non-JSON response.") from exc
    if not isinstance(payload, dict):
        raise ToolError("Knowledge API returned an unexpected response shape.")
    return payload


@server.tool()
async def search_documents(
    query: str,
    top_k: int = 4,
    source: str | None = None,
    document_ids: list[str] | None = None,
) -> str:
    """Semantically search ingested documents.

    Args:
        query: Natural-language search query.
        top_k: Number of chunks to return.
        source: Optional exact source filter.
        document_ids: Optional document IDs to restrict the search.
    """

    body: dict[str, Any] = {"query": query, "top_k": top_k}
    if source:
        body["source"] = source
    if document_ids:
        body["document_ids"] = document_ids
    payload = await _request("POST", "/knowledge/search", json_body=body)
    return json.dumps(payload, ensure_ascii=False)


@server.tool()
async def get_document(document_id: str) -> str:
    """Return one document's metadata and ordered chunks."""

    payload = await _request("GET", f"/knowledge/documents/{document_id}")
    return json.dumps(payload, ensure_ascii=False)


@server.tool()
async def list_documents() -> str:
    """List all ingested documents with source and chunk counts."""

    payload = await _request("GET", "/knowledge/documents")
    return json.dumps(payload, ensure_ascii=False)


@server.tool()
async def knowledge_stats() -> str:
    """Return knowledge-base counts, collection settings, and embedding model."""

    payload = await _request("GET", "/knowledge/stats")
    return json.dumps(payload, ensure_ascii=False)


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
