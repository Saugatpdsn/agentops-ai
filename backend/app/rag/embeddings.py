"""Embedding provider abstraction and the local FastEmbed implementation."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Protocol

from app.core.config import Settings
from app.core.errors import EmbeddingModelError
from app.core.logging import get_logger

logger = get_logger(__name__)


class EmbeddingProvider(Protocol):
    """Async embedding interface used by the knowledge base."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int | None: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...

    async def aclose(self) -> None: ...


class FastEmbedEmbeddings:
    """Local ONNX embeddings via FastEmbed.

    The model is loaded lazily so the API can start, report health, and serve
    Phase 1 endpoints even before the embedding model has been downloaded.
    """

    def __init__(
        self,
        model_name: str,
        *,
        cache_dir: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._batch_size = batch_size
        self._model = None
        self._dimension: int | None = None
        self._load_lock = asyncio.Lock()
        self._run_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def _load_sync(self) -> object:
        from fastembed import TextEmbedding

        kwargs: dict[str, object] = {"model_name": self._model_name}
        if self._cache_dir:
            cache_path = Path(self._cache_dir).expanduser().resolve()
            cache_path.mkdir(parents=True, exist_ok=True)
            kwargs["cache_dir"] = str(cache_path)
        try:
            return TextEmbedding(**kwargs)
        except Exception as exc:
            logger.error(
                "embedding_model_load_failed",
                extra={"embedding_model": self._model_name, "error": type(exc).__name__},
            )
            raise EmbeddingModelError(
                "The local embedding model could not be loaded. Check the model "
                "name, network access for the first download, and the cache directory.",
                details={"embedding_model": self._model_name},
            ) from exc

    async def _ensure_model(self) -> object:
        if self._model is not None:
            return self._model
        async with self._load_lock:
            if self._model is None:
                logger.info(
                    "embedding_model_loading",
                    extra={"embedding_model": self._model_name},
                )
                self._model = await asyncio.to_thread(self._load_sync)
                logger.info(
                    "embedding_model_loaded",
                    extra={"embedding_model": self._model_name},
                )
        return self._model

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:  # pragma: no cover - guarded by _ensure_model
            raise EmbeddingModelError("The embedding model is not loaded.")
        with self._run_lock:
            vectors = self._model.embed(texts, batch_size=self._batch_size)
            return [[float(value) for value in vector] for vector in vectors]

    def _embed_query_sync(self, text: str) -> list[float]:
        if self._model is None:  # pragma: no cover - guarded by _ensure_model
            raise EmbeddingModelError("The embedding model is not loaded.")
        with self._run_lock:
            vectors = self._model.query_embed([text])
            first = next(iter(vectors), None)
            if first is None:  # pragma: no cover - defensive
                raise EmbeddingModelError("The embedding model returned no vector.")
            return [float(value) for value in first]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        await self._ensure_model()
        try:
            vectors = await asyncio.to_thread(self._embed_sync, list(texts))
        except EmbeddingModelError:
            raise
        except Exception as exc:
            logger.error(
                "embedding_failed",
                extra={"embedding_model": self._model_name, "error": type(exc).__name__},
            )
            raise EmbeddingModelError(
                "The local embedding model failed to embed the document.",
                details={"embedding_model": self._model_name},
            ) from exc
        if vectors:
            self._dimension = len(vectors[0])
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        await self._ensure_model()
        try:
            vector = await asyncio.to_thread(self._embed_query_sync, text)
        except EmbeddingModelError:
            raise
        except Exception as exc:
            logger.error(
                "query_embedding_failed",
                extra={"embedding_model": self._model_name, "error": type(exc).__name__},
            )
            raise EmbeddingModelError(
                "The local embedding model failed to embed the query.",
                details={"embedding_model": self._model_name},
            ) from exc
        self._dimension = len(vector)
        return vector

    async def aclose(self) -> None:
        self._model = None


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Create the configured embedding provider."""

    if settings.embedding_provider == "fastembed":
        return FastEmbedEmbeddings(
            settings.embedding_model,
            cache_dir=settings.embedding_cache_dir,
            batch_size=settings.embedding_batch_size,
        )
    raise EmbeddingModelError(
        f"Unsupported embedding provider: {settings.embedding_provider}.",
        details={"supported_providers": ["fastembed"]},
    )
