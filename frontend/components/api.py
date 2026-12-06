"""Minimal HTTP client for the AgentOps AI backend.

The dashboard never fabricates data. Every value comes from a live API call; if
a call fails the page shows the error and the request ID instead of a number.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import requests

DEFAULT_API_URL = "http://localhost:8000"
DEFAULT_API_KEY_HEADER = "X-API-Key"
DEFAULT_TIMEOUT = (5, 180)


class ApiError(RuntimeError):
    """A backend error with safe, user-facing details."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.request_id = request_id

    def __str__(self) -> str:
        parts = [self.message]
        if self.status:
            parts.append(f"HTTP {self.status}")
        if self.code:
            parts.append(f"code={self.code}")
        if self.request_id:
            parts.append(f"request_id={self.request_id}")
        return " | ".join(parts)


def _secret(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


class ApiClient:
    """Thin typed wrapper over the FastAPI endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        api_key_header: str | None = None,
        timeout: tuple[int, int] = DEFAULT_TIMEOUT,
    ) -> None:
        self.base_url = (base_url or _secret("AGENTOPS_API_URL", DEFAULT_API_URL) or DEFAULT_API_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else _secret("AGENTOPS_API_KEY")
        self.api_key_header = (
            api_key_header
            or _secret("AGENTOPS_API_KEY_HEADER", DEFAULT_API_KEY_HEADER)
            or DEFAULT_API_KEY_HEADER
        )
        self.timeout = timeout
        self._session = requests.Session()

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers[self.api_key_header] = self.api_key
        return headers

    def _url(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return f"{self.base_url}{path}"

    def _parse_error(self, response: requests.Response) -> ApiError:
        request_id = response.headers.get("x-request-id")
        message = f"Request failed ({response.status_code})."
        code = None
        try:
            payload = response.json()
            error = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error, dict):
                message = str(error.get("message") or message)
                code = error.get("code")
                request_id = error.get("request_id") or request_id
            elif isinstance(payload, dict) and payload.get("detail"):
                message = str(payload["detail"])
        except ValueError:
            text = response.text.strip()
            if text:
                message = text[:300]
        if response.status_code == 401:
            message = (
                message
                + " Configure AGENTOPS_API_KEY with the same value as the backend API_KEY."
            )
        return ApiError(
            message,
            status=response.status_code,
            code=code,
            request_id=request_id,
        )

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any | None = None,
        params: dict[str, Any] | None = None,
        files: Any | None = None,
        data: dict[str, Any] | None = None,
        timeout: tuple[int, int] | None = None,
    ) -> Any:
        try:
            response = self._session.request(
                method,
                self._url(path),
                headers=self._headers(),
                json=json_body,
                params=params,
                files=files,
                data=data,
                timeout=timeout or self.timeout,
            )
        except requests.Timeout as exc:
            raise ApiError(
                f"Request to {path} timed out. Is the backend running and reachable?",
            ) from exc
        except requests.RequestException as exc:
            raise ApiError(
                f"Cannot reach the backend at {self.base_url}: {type(exc).__name__}",
            ) from exc
        if not response.ok:
            raise self._parse_error(response)
        if response.status_code == 204 or not response.content:
            return None
        try:
            return response.json()
        except ValueError as exc:
            raise ApiError(f"Backend returned non-JSON content for {path}.") from exc

    def get(self, path: str, **kwargs: Any) -> Any:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs: Any) -> Any:
        return self.request("POST", path, **kwargs)

    def delete(self, path: str, **kwargs: Any) -> Any:
        return self.request("DELETE", path, **kwargs)

    # -- system -------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        return self.get("/health")

    def info(self) -> dict[str, Any]:
        return self.get("/api/v1/info")

    # -- chat ---------------------------------------------------------------
    def chat_stream(
        self,
        message: str,
        *,
        history: list[dict[str, str]] | None = None,
        system: str | None = None,
        role: str = "agent",
    ) -> Iterator[dict[str, Any]]:
        payload = {
            "message": message,
            "history": history or [],
            "role": role,
        }
        if system:
            payload["system"] = system
        try:
            response = self._session.post(
                self._url("/api/v1/chat/stream"),
                headers={**self._headers(), "Accept": "text/event-stream"},
                json=payload,
                stream=True,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise ApiError(f"Streaming request failed: {type(exc).__name__}") from exc
        if not response.ok:
            raise self._parse_error(response)
        event = "message"
        for raw_line in response.iter_lines(decode_unicode=True):
            if raw_line is None:
                continue
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
                continue
            if not line.startswith("data:"):
                continue
            data = line.split(":", 1)[1].strip()
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                continue
            yield {"event": event, "data": payload}
            event = "message"

    def rag_query(self, question: str, **options: Any) -> dict[str, Any]:
        return self.post(
            "/api/v1/rag/query",
            json_body={"question": question, **options},
        )

    def agent_run(self, question: str, **options: Any) -> dict[str, Any]:
        return self.post(
            "/api/v1/agent/run",
            json_body={"question": question, **options},
        )

    # -- knowledge ----------------------------------------------------------
    def list_documents(self) -> dict[str, Any]:
        return self.get("/api/v1/knowledge/documents")

    def get_document(self, document_id: str) -> dict[str, Any]:
        return self.get(f"/api/v1/knowledge/documents/{document_id}")

    def delete_document(self, document_id: str) -> dict[str, Any]:
        return self.delete(f"/api/v1/knowledge/documents/{document_id}")

    def ingest_text(
        self,
        *,
        title: str,
        content: str,
        source: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.post(
            "/api/v1/knowledge/documents",
            json_body={
                "title": title,
                "content": content,
                "source": source,
                "metadata": metadata or {},
            },
        )

    def upload_document(
        self,
        *,
        filename: str,
        content: bytes,
        title: str | None = None,
        source: str | None = None,
        metadata: str | None = None,
    ) -> dict[str, Any]:
        form: dict[str, Any] = {}
        if title:
            form["title"] = title
        if source:
            form["source"] = source
        if metadata:
            form["metadata"] = metadata
        return self.post(
            "/api/v1/knowledge/documents/upload",
            files={"file": (filename, content)},
            data=form,
        )

    def search(self, query: str, **options: Any) -> dict[str, Any]:
        return self.post(
            "/api/v1/knowledge/search",
            json_body={"query": query, **options},
        )

    def knowledge_stats(self) -> dict[str, Any]:
        return self.get("/api/v1/knowledge/stats")

    # -- MCP ----------------------------------------------------------------
    def mcp_servers(self, refresh: bool = False) -> dict[str, Any]:
        return self.get("/api/v1/mcp/servers", params={"refresh": refresh})

    def mcp_tools(self, refresh: bool = False) -> dict[str, Any]:
        return self.get("/api/v1/mcp/tools", params={"refresh": refresh})

    def mcp_call(self, tool: str, arguments: dict[str, Any], server: str | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"tool": tool, "arguments": arguments}
        if server:
            body["server"] = server
        return self.post("/api/v1/mcp/tools/call", json_body=body)

    # -- cache --------------------------------------------------------------
    def cache_stats(self) -> dict[str, Any]:
        return self.get("/api/v1/cache/stats")

    def cache_analytics(self, limit: int = 50) -> dict[str, Any]:
        return self.get("/api/v1/cache/analytics", params={"limit": limit})

    def cache_delete_entry(self, key: str) -> dict[str, Any]:
        return self.delete(f"/api/v1/cache/entries/{key}")

    def cache_clear(self) -> dict[str, Any]:
        return self.post("/api/v1/cache/clear")

    # -- observability ------------------------------------------------------
    def runtime_metrics(self) -> dict[str, Any]:
        return self.get("/api/v1/observability/metrics")

    def traces(
        self,
        *,
        limit: int = 50,
        name: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if name:
            params["name"] = name
        if request_id:
            params["request_id"] = request_id
        return self.get("/api/v1/observability/traces", params=params)

    def trace_detail(self, trace_id: str) -> dict[str, Any]:
        return self.get(f"/api/v1/observability/traces/{trace_id}")

    def clear_traces(self) -> dict[str, Any]:
        return self.delete("/api/v1/observability/traces")

    # -- evaluations --------------------------------------------------------
    def datasets(self) -> dict[str, Any]:
        return self.get("/api/v1/evaluations/datasets")

    def dataset(self, dataset_id: str) -> dict[str, Any]:
        return self.get(f"/api/v1/evaluations/datasets/{dataset_id}")

    def create_dataset(
        self,
        *,
        name: str,
        description: str,
        cases: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return self.post(
            "/api/v1/evaluations/datasets",
            json_body={"name": name, "description": description, "cases": cases},
        )

    def delete_dataset(self, dataset_id: str) -> dict[str, Any]:
        return self.delete(f"/api/v1/evaluations/datasets/{dataset_id}")

    def run_single(self, case: dict[str, Any], **options: Any) -> dict[str, Any]:
        return self.post(
            "/api/v1/evaluations/run",
            json_body={"case": case, **options},
        )

    def run_batch(self, **options: Any) -> dict[str, Any]:
        return self.post("/api/v1/evaluations/run-batch", json_body=options)

    def results(self, **params: Any) -> dict[str, Any]:
        return self.get("/api/v1/evaluations/results", params=params)

    def result(self, run_id: str) -> dict[str, Any]:
        return self.get(f"/api/v1/evaluations/results/{run_id}")

    def evaluation_metrics(self, window: int = 200) -> dict[str, Any]:
        return self.get(
            "/api/v1/evaluations/metrics", params={"window": window}
        )

    def comparison(self, dataset_id: str, limit: int = 20) -> dict[str, Any]:
        return self.get(
            "/api/v1/evaluations/comparison",
            params={"dataset_id": dataset_id, "limit": limit},
        )


def get_client() -> ApiClient:
    return ApiClient()
