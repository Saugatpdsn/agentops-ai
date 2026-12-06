"""ChromaDB-backed chunk storage."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.errors import EmbeddingModelError, KnowledgeBaseUnavailableError
from app.core.logging import get_logger
from app.rag.embeddings import EmbeddingProvider
from app.rag.types import Chunk, DocumentRecord, SearchHit, StoreStats

logger = get_logger(__name__)

_DEFAULT_BATCH = 1000


class ChromaChunkStore:
    """Persistent local Chroma collection with cosine similarity search."""

    def __init__(self, settings: Settings, embeddings: EmbeddingProvider) -> None:
        self._settings = settings
        self._embeddings = embeddings
        self._client = None
        self._collection = None
        self._resolved_path = str(Path(settings.chroma_path).expanduser().resolve())
        self._init_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()

    @property
    def collection_name(self) -> str:
        return self._settings.chroma_collection

    async def _run(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return await asyncio.to_thread(func, *args, **kwargs)
        except KnowledgeBaseUnavailableError:
            raise
        except Exception as exc:
            logger.error(
                "chroma_operation_failed",
                extra={
                    "operation": getattr(func, "__name__", "unknown"),
                    "collection": self.collection_name,
                    "error": type(exc).__name__,
                },
            )
            raise KnowledgeBaseUnavailableError(
                "The local knowledge base is unavailable.",
                details={"collection": self.collection_name},
            ) from exc

    def _build_sync(self) -> tuple[Any, Any]:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        chroma_settings = ChromaSettings(
            anonymized_telemetry=False,
            allow_reset=False,
        )
        if self._settings.chroma_host:
            client = chromadb.HttpClient(
                host=self._settings.chroma_host,
                port=self._settings.chroma_port,
                ssl=self._settings.chroma_ssl,
                settings=chroma_settings,
            )
        else:
            path = Path(self._settings.chroma_path).expanduser().resolve()
            path.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(
                path=str(path),
                settings=chroma_settings,
            )
        try:
            collection = client.get_collection(
                name=self.collection_name,
                embedding_function=None,
            )
        except Exception:
            collection = client.create_collection(
                name=self.collection_name,
                configuration={"hnsw": {"space": "cosine"}},
                embedding_function=None,
                metadata={
                    "embedding_model": self._settings.embedding_model,
                    "schema_version": "1",
                },
            )

        metadata = dict(collection.metadata or {})
        existing_model = metadata.get("embedding_model")
        if existing_model and existing_model != self._settings.embedding_model:
            raise KnowledgeBaseUnavailableError(
                "The Chroma collection was built with a different embedding model. "
                "Use a new CHROMA_COLLECTION or re-ingest the knowledge base.",
                details={
                    "collection": self.collection_name,
                    "collection_embedding_model": existing_model,
                    "configured_embedding_model": self._settings.embedding_model,
                },
            )
        return client, collection

    async def _ensure_collection(self) -> Any:
        if self._collection is not None:
            return self._collection
        async with self._init_lock:
            if self._collection is None:
                self._client, self._collection = await self._run(self._build_sync)
        return self._collection

    async def add_chunks(
        self,
        chunks: list[Chunk],
        *,
        created_at: str,
        mime_type: str | None = None,
    ) -> None:
        if not chunks:
            return
        vectors = await self._embeddings.embed_documents([chunk.text for chunk in chunks])
        if len(vectors) != len(chunks):
            raise EmbeddingModelError(
                "The embedding model returned the wrong number of vectors.",
                details={"expected": len(chunks), "actual": len(vectors)},
            )

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        for chunk in chunks:
            metadata = {
                "document_id": chunk.document_id,
                "title": chunk.title,
                "source": chunk.source,
                "chunk_index": chunk.index,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "content_hash": chunk.content_hash,
                "created_at": created_at,
                "metadata_json": json.dumps(
                    chunk.metadata, ensure_ascii=False, default=str, sort_keys=True
                ),
            }
            if mime_type or chunk.mime_type:
                metadata["mime_type"] = mime_type or chunk.mime_type
            ids.append(chunk.chunk_id)
            documents.append(chunk.text)
            metadatas.append(metadata)

        collection = await self._ensure_collection()
        async with self._write_lock:
            for start in range(0, len(ids), _DEFAULT_BATCH):
                stop = start + _DEFAULT_BATCH
                await self._run(
                    collection.upsert,
                    ids=ids[start:stop],
                    documents=documents[start:stop],
                    metadatas=metadatas[start:stop],
                    embeddings=vectors[start:stop],
                )
        logger.info(
            "chunks_indexed",
            extra={
                "document_id": chunks[0].document_id,
                "chunks": len(chunks),
                "collection": self.collection_name,
            },
        )

    async def _get_all(
        self,
        *,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> tuple[list[str], list[str | None], list[dict[str, Any]]]:
        collection = await self._ensure_collection()
        ids: list[str] = []
        documents: list[str | None] = []
        metadatas: list[dict[str, Any]] = []
        offset = 0
        while True:
            result = await self._run(
                collection.get,
                where=where,
                include=include or [],
                limit=_DEFAULT_BATCH,
                offset=offset,
            )
            batch_ids = list(result.get("ids") or [])
            batch_documents = list(result.get("documents") or [])
            batch_metadatas = list(result.get("metadatas") or [])
            ids.extend(batch_ids)
            documents.extend(batch_documents or [None] * len(batch_ids))
            metadatas.extend(batch_metadatas)
            if len(batch_ids) < _DEFAULT_BATCH:
                break
            offset += _DEFAULT_BATCH
        return ids, documents, metadatas

    async def get_chunks(self, document_id: str) -> list[Chunk]:
        ids, documents, metadatas = await self._get_all(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )
        chunks = [
            _chunk_from_row(chunk_id, document, metadata)
            for chunk_id, document, metadata in zip(ids, documents, metadatas, strict=False)
            if metadata is not None
        ]
        return sorted(chunks, key=lambda chunk: chunk.index)

    async def get_document(self, document_id: str) -> DocumentRecord | None:
        chunks = await self.get_chunks(document_id)
        if not chunks:
            return None
        return _document_from_chunks(chunks)

    async def find_by_source(self, source: str) -> list[DocumentRecord]:
        _, _, metadatas = await self._get_all(
            where={"source": source},
            include=["metadatas"],
        )
        return _documents_from_metadata(metadatas)

    async def list_documents(self) -> list[DocumentRecord]:
        _, _, metadatas = await self._get_all(include=["metadatas"])
        return _documents_from_metadata(metadatas)

    async def delete_by_source(self, source: str) -> tuple[list[str], int]:
        collection = await self._ensure_collection()
        ids, _, metadatas = await self._get_all(
            where={"source": source},
            include=["metadatas"],
        )
        if not ids:
            return [], 0
        document_ids = sorted(
            {
                str(metadata.get("document_id"))
                for metadata in metadatas
                if metadata.get("document_id")
            }
        )
        async with self._write_lock:
            for start in range(0, len(ids), _DEFAULT_BATCH):
                await self._run(collection.delete, ids=ids[start : start + _DEFAULT_BATCH])
        return document_ids, len(ids)

    async def delete_document(self, document_id: str) -> int:
        collection = await self._ensure_collection()
        ids, _, _ = await self._get_all(
            where={"document_id": document_id},
            include=["metadatas"],
        )
        if not ids:
            return 0
        async with self._write_lock:
            for start in range(0, len(ids), _DEFAULT_BATCH):
                await self._run(collection.delete, ids=ids[start : start + _DEFAULT_BATCH])
        return len(ids)

    async def search(
        self,
        query: str,
        *,
        top_k: int,
        source: str | None = None,
        document_ids: list[str] | None = None,
        min_similarity: float = -1.0,
    ) -> list[SearchHit]:
        collection = await self._ensure_collection()
        count = await self._run(collection.count)
        if count == 0:
            return []
        where = _build_where(source, document_ids)
        query_vector = await self._embeddings.embed_query(query)
        result = await self._run(
            collection.query,
            query_embeddings=[query_vector],
            n_results=min(top_k, count),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[SearchHit] = []
        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances, strict=False
        ):
            if metadata is None:
                continue
            score = max(-1.0, min(1.0, 1.0 - float(distance)))
            if score < min_similarity:
                continue
            hits.append(
                SearchHit(
                    chunk=_chunk_from_row(chunk_id, document, metadata),
                    score=round(score, 6),
                )
            )
        return hits

    async def stats(self) -> StoreStats:
        collection = await self._ensure_collection()
        chunk_count = int(await self._run(collection.count))
        documents = await self.list_documents()
        return StoreStats(
            document_count=len(documents),
            chunk_count=chunk_count,
            collection=self.collection_name,
            chroma_path=self._resolved_path,
            embedding_model=self._embeddings.model_name,
            embedding_dimension=self._embeddings.dimension,
        )

    async def health(self) -> tuple[bool, str]:
        try:
            collection = await self._ensure_collection()
            count = int(await self._run(collection.count))
            return True, f"{count} chunks in {self.collection_name}"
        except Exception as exc:
            return False, type(exc).__name__

    async def aclose(self) -> None:
        client = self._client
        self._collection = None
        self._client = None
        if client is not None:
            try:
                await asyncio.to_thread(client.close)
            except Exception as exc:  # pragma: no cover - shutdown best effort
                logger.debug("chroma_close_failed", extra={"error": type(exc).__name__})


def _build_where(source: str | None, document_ids: list[str] | None) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = []
    if source:
        clauses.append({"source": source})
    if document_ids:
        clauses.append({"document_id": {"$in": document_ids}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _chunk_from_row(chunk_id: str, document: str | None, metadata: dict[str, Any]) -> Chunk:
    raw_metadata = metadata.get("metadata_json") or "{}"
    try:
        extra_metadata = json.loads(raw_metadata)
    except (TypeError, ValueError):
        extra_metadata = {}
    return Chunk(
        chunk_id=chunk_id,
        document_id=str(metadata.get("document_id", "")),
        title=str(metadata.get("title", "")),
        source=str(metadata.get("source", "")),
        text=document or "",
        index=int(metadata.get("chunk_index", 0)),
        char_start=int(metadata.get("char_start", 0)),
        char_end=int(metadata.get("char_end", 0)),
        content_hash=str(metadata.get("content_hash", "")),
        created_at=str(metadata.get("created_at", "")),
        mime_type=metadata.get("mime_type"),
        metadata=extra_metadata if isinstance(extra_metadata, dict) else {},
    )


def _document_from_chunks(chunks: list[Chunk]) -> DocumentRecord:
    first = chunks[0]
    return DocumentRecord(
        document_id=first.document_id,
        title=first.title,
        source=first.source,
        content_hash=first.content_hash,
        chunk_count=len(chunks),
        created_at=first.created_at,
        mime_type=first.mime_type,
        metadata=first.metadata,
    )


def _documents_from_metadata(metadatas: list[dict[str, Any]]) -> list[DocumentRecord]:
    grouped: dict[str, dict[str, Any]] = {}
    for metadata in metadatas:
        document_id = str(metadata.get("document_id", ""))
        if not document_id:
            continue
        entry = grouped.setdefault(
            document_id,
            {
                "title": str(metadata.get("title", "")),
                "source": str(metadata.get("source", "")),
                "content_hash": str(metadata.get("content_hash", "")),
                "created_at": str(metadata.get("created_at", "")),
                "mime_type": metadata.get("mime_type"),
                "chunks": 0,
                "metadata_json": metadata.get("metadata_json") or "{}",
            },
        )
        entry["chunks"] += 1
    records: list[DocumentRecord] = []
    for document_id, entry in grouped.items():
        try:
            extra_metadata = json.loads(entry["metadata_json"])
        except (TypeError, ValueError):
            extra_metadata = {}
        records.append(
            DocumentRecord(
                document_id=document_id,
                title=entry["title"],
                source=entry["source"],
                content_hash=entry["content_hash"],
                chunk_count=int(entry["chunks"]),
                created_at=entry["created_at"],
                mime_type=entry["mime_type"],
                metadata=extra_metadata if isinstance(extra_metadata, dict) else {},
            )
        )
    return sorted(records, key=lambda record: (record.created_at, record.document_id))
