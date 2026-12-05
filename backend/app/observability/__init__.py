"""Phase 6 observability package."""

from __future__ import annotations

from typing import Any

__all__ = ["ObservabilityService", "SpanHandle"]


def __getattr__(name: str) -> Any:
    """Import observability classes lazily to keep disabled startups light."""

    if name == "ObservabilityService":
        from app.observability.service import ObservabilityService

        return ObservabilityService
    if name == "SpanHandle":
        from app.observability.service import SpanHandle

        return SpanHandle
    raise AttributeError(name)
