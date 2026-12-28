"""Persistent ChromaDB vector store for bilingual document chunks and metadata."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import chromadb
from chromadb.config import Settings as ChromaSettings
from pydantic import BaseModel, Field

from rag_assistant.config import Settings
from rag_assistant.schemas.documents import DocumentRecord, LanguageCode, TextChunk
from rag_assistant.schemas.query import RetrievedChunk

logger = logging.getLogger(__name__)

_DEFAULT_UPSERT_BATCH_SIZE = 500


class StoredChunk(BaseModel):
    """A persisted chunk retrieved from ChromaDB with both search and display text."""

    chunk_id: str
    doc_id: str
    doc_hash: str
    filename: str
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    search_text: str
    display_text: str
    language: LanguageCode = "unknown"
    char_count: int = Field(..., ge=0)


class ChromaVectorStore:
    """Persistent ChromaDB wrapper storing search-normalized text and rich chunk metadata.

    Embeddings and ChromaDB `documents` use `chunk.search_text`, while raw human-readable
    `chunk.display_text` (preserving Arabic diacritics, numerals, and RTL orthography) is
    stored intact in metadata for accurate citations and display.
    """

    def __init__(
        self,
        persist_dir: Path | str,
        collection_name: str = "enterprise_docs",
        upsert_batch_size: int = _DEFAULT_UPSERT_BATCH_SIZE,
    ) -> None:
        if not collection_name or not collection_name.strip():
            raise ValueError("collection_name must be a non-empty string.")
        if upsert_batch_size <= 0:
            raise ValueError("upsert_batch_size must be positive.")

        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name.strip()
        self.upsert_batch_size = upsert_batch_size
        self._client: Any | None = None
        self._collection: Any | None = None
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> ChromaVectorStore:
        """Create a persistent vector store configured from application `Settings`."""
        return cls(
            persist_dir=settings.chroma_persist_dir,
            collection_name=settings.chroma_collection_name,
        )

    def _get_collection(self) -> Any:
        """Lazily initialize the persistent ChromaDB client and cosine collection."""
        if self._collection is not None:
            return self._collection

        with self._lock:
            if self._collection is None:
                self.persist_dir.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=str(self.persist_dir),
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
                logger.info(
                    "Initialized ChromaDB collection '%s' at '%s'.",
                    self.collection_name,
                    self.persist_dir,
                )
        return self._collection

    def close(self) -> None:
        """Release cached client references on application shutdown."""
        with self._lock:
            self._collection = None
            self._client = None

    @staticmethod
    def _metadata_to_document_record(meta: dict[str, Any]) -> DocumentRecord:
        """Reconstruct a `DocumentRecord` from stored chunk metadata."""
        raw_languages = str(meta.get("languages", "")).strip()
        languages: list[LanguageCode] = (
            [cast(LanguageCode, lang) for lang in raw_languages.split(",") if lang]
            if raw_languages
            else ["unknown"]
        )

        raw_warnings = meta.get("warnings", "[]")
        try:
            parsed_warnings = json.loads(str(raw_warnings))
            warnings = (
                [str(item) for item in parsed_warnings] if isinstance(parsed_warnings, list) else []
            )
        except (ValueError, TypeError):
            warnings = []

        uploaded_raw = str(meta.get("uploaded_at", ""))
        uploaded_at = datetime.fromisoformat(uploaded_raw)

        return DocumentRecord(
            doc_id=str(meta["doc_id"]),
            filename=str(meta["filename"]),
            sha256=str(meta["doc_hash"]),
            page_count=int(meta["page_count"]),
            chunk_count=int(meta["chunk_count"]),
            languages=languages,
            warnings=warnings,
            uploaded_at=uploaded_at,
        )

    def upsert_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
        document: DocumentRecord,
    ) -> int:
        """Upsert document chunks, embeddings, search-normalized text, and full metadata."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        collection = self._get_collection()
        languages_csv = ",".join(document.languages)
        warnings_json = json.dumps(document.warnings, ensure_ascii=False)
        uploaded_iso = document.uploaded_at.isoformat()

        total_upserted = 0
        for start in range(0, len(chunks), self.upsert_batch_size):
            chunk_slice = chunks[start : start + self.upsert_batch_size]
            embedding_slice = embeddings[start : start + self.upsert_batch_size]

            ids = [chunk.chunk_id for chunk in chunk_slice]
            documents = [chunk.search_text for chunk in chunk_slice]
            vectors = [[float(v) for v in emb] for emb in embedding_slice]
            metadatas = [
                {
                    "doc_id": chunk.doc_id,
                    "doc_hash": document.sha256,
                    "filename": chunk.filename,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "display_text": chunk.display_text,
                    "language": chunk.language,
                    "char_count": chunk.char_count,
                    "page_count": document.page_count,
                    "chunk_count": document.chunk_count,
                    "languages": languages_csv,
                    "warnings": warnings_json,
                    "uploaded_at": uploaded_iso,
                }
                for chunk in chunk_slice
            ]

            collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=documents,
                metadatas=metadatas,
            )
            total_upserted += len(ids)

        return total_upserted

    def has_document_hash(self, doc_hash: str) -> bool:
        """Return True if a document with the given SHA-256 hash is already indexed."""
        return self.get_document_by_hash(doc_hash) is not None

    def get_document_by_hash(self, doc_hash: str) -> DocumentRecord | None:
        """Look up an existing indexed document by its SHA-256 content hash."""
        if not doc_hash:
            return None

        collection = self._get_collection()
        result = collection.get(
            where={"doc_hash": doc_hash},
            limit=1,
            include=["metadatas"],
        )
        metadatas = result.get("metadatas") or []
        if not metadatas:
            return None

        return self._metadata_to_document_record(metadatas[0])

    def get_chunks_by_doc_id(self, doc_id: str) -> list[StoredChunk]:
        """Retrieve all stored chunks for a document ordered by `chunk_index`."""
        if not doc_id:
            return []

        collection = self._get_collection()
        result = collection.get(
            where={"doc_id": doc_id},
            include=["documents", "metadatas"],
        )
        ids = result.get("ids") or []
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []

        stored: list[StoredChunk] = []
        for chunk_id, search_text, meta in zip(ids, documents, metadatas, strict=False):
            if meta is None:
                continue
            stored.append(
                StoredChunk(
                    chunk_id=str(chunk_id),
                    doc_id=str(meta["doc_id"]),
                    doc_hash=str(meta["doc_hash"]),
                    filename=str(meta["filename"]),
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    search_text=str(search_text or ""),
                    display_text=str(meta["display_text"]),
                    language=cast(LanguageCode, meta.get("language", "unknown")),
                    char_count=int(meta.get("char_count", len(str(meta["display_text"])))),
                )
            )

        stored.sort(key=lambda item: item.chunk_index)
        return stored

    def list_documents(self) -> list[DocumentRecord]:
        """List all unique indexed documents ordered by upload timestamp (newest first)."""
        collection = self._get_collection()
        result = collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []

        records_by_id: dict[str, DocumentRecord] = {}
        for meta in metadatas:
            if not meta:
                continue
            doc_id = str(meta["doc_id"])
            if doc_id not in records_by_id:
                records_by_id[doc_id] = self._metadata_to_document_record(meta)

        return sorted(records_by_id.values(), key=lambda rec: rec.uploaded_at, reverse=True)

    def delete_document(self, doc_id: str) -> int:
        """Delete all chunks belonging to `doc_id` and return the number deleted."""
        if not doc_id:
            return 0

        collection = self._get_collection()
        existing = collection.get(where={"doc_id": doc_id}, include=[])
        ids = existing.get("ids") or []
        if not ids:
            return 0

        collection.delete(where={"doc_id": doc_id})
        return len(ids)

    def query_similar(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = 5,
        doc_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Query top-k nearest chunks by cosine similarity, preserving raw display text."""
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not query_embedding:
            raise ValueError("query_embedding must not be empty.")

        collection = self._get_collection()
        total_chunks = int(collection.count())
        if total_chunks == 0:
            return []

        where_filter = {"doc_id": doc_id} if doc_id else None
        n_results = min(top_k, total_chunks)

        result = collection.query(
            query_embeddings=[[float(val) for val in query_embedding]],
            n_results=n_results,
            where=where_filter,
            include=["metadatas", "distances"],
        )

        ids_lists = result.get("ids") or []
        metadatas_lists = result.get("metadatas") or []
        distances_lists = result.get("distances") or []

        if not ids_lists or not ids_lists[0]:
            return []

        ids = ids_lists[0]
        metadatas = metadatas_lists[0] if metadatas_lists else []
        distances = distances_lists[0] if distances_lists else []

        retrieved: list[RetrievedChunk] = []
        for chunk_id, meta, dist in zip(ids, metadatas, distances, strict=False):
            if meta is None:
                continue
            distance = max(0.0, float(dist))
            # ChromaDB cosine space returns distance = 1 - cosine_similarity.
            similarity = max(0.0, min(1.0, 1.0 - distance))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    doc_id=str(meta["doc_id"]),
                    source_filename=str(meta["filename"]),
                    page=int(meta["page_number"]),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    display_text=str(meta["display_text"]),
                    language=cast(LanguageCode, meta.get("language", "unknown")),
                    score=round(similarity, 6),
                    distance=round(distance, 6),
                )
            )

        retrieved.sort(key=lambda item: item.score, reverse=True)
        return retrieved

    def count(self) -> int:
        """Return total number of stored chunks in the collection."""
        return int(self._get_collection().count())
