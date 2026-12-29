"""Bilingual (Arabic/English) semantic retrieval service backed by ChromaDB."""

from __future__ import annotations

import logging
import re

from rag_assistant.config import Settings
from rag_assistant.ingestion.normalizer import detect_language, normalize_search_text
from rag_assistant.schemas.documents import LanguageCode
from rag_assistant.schemas.query import RetrievalResult
from rag_assistant.services.embeddings import BaseEmbeddingService, MultilingualEmbeddingService
from rag_assistant.services.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

_DOC_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class QueryValidationError(ValueError):
    """Raised when an incoming user query or retrieval parameter is invalid."""


def normalize_doc_id(doc_id: str | None) -> str | None:
    """Validate an optional document filter ID, returning None when unset/blank."""
    if doc_id is None:
        return None
    stripped = doc_id.strip()
    if not stripped:
        return None
    if not _DOC_ID_PATTERN.match(stripped):
        raise QueryValidationError(
            "doc_id must be 1-64 characters containing only letters, digits, '_' or '-'."
        )
    return stripped


class RetrievalService:
    """Normalize queries for search, embed them, and fetch raw display chunks from ChromaDB.

    The original user query is preserved untouched in `RetrievalResult.raw_query` for
    LLM prompting, while `normalize_search_text` is applied strictly for embedding and
    cache lookup so Arabic diacritics, Alef forms, and Arabic-Indic digits align with
    indexed `search_text` embeddings. Returned chunks always carry raw `display_text`.
    """

    def __init__(
        self,
        *,
        embedding_service: BaseEmbeddingService,
        vector_store: ChromaVectorStore,
        default_top_k: int = 5,
        max_top_k: int = 20,
        min_relevance_score: float = 0.72,
        max_query_length: int = 2000,
    ) -> None:
        if default_top_k < 1 or max_top_k < default_top_k:
            raise ValueError("default_top_k must be >= 1 and <= max_top_k.")
        if not (0.0 <= min_relevance_score <= 1.0):
            raise ValueError("min_relevance_score must be between 0.0 and 1.0.")
        if max_query_length < 1:
            raise ValueError("max_query_length must be positive.")

        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.max_top_k = max_top_k
        self.min_relevance_score = min_relevance_score
        self.max_query_length = max_query_length

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        embedding_service: BaseEmbeddingService | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> RetrievalService:
        """Build a `RetrievalService` wired from typed application `Settings`."""
        return cls(
            embedding_service=embedding_service
            or MultilingualEmbeddingService.from_settings(settings),
            vector_store=vector_store or ChromaVectorStore.from_settings(settings),
            default_top_k=settings.default_top_k,
            max_top_k=settings.max_top_k,
            min_relevance_score=settings.min_relevance_score,
            max_query_length=settings.max_query_length,
        )

    def normalize_and_validate_query(
        self,
        query: str,
        *,
        top_k: int | None = None,
    ) -> tuple[str, str, LanguageCode, int]:
        """Validate user query inputs and return `(raw, normalized, language, effective_top_k)`."""
        raw_query = query.strip()
        if not raw_query:
            raise QueryValidationError("Query must not be empty.")
        if len(raw_query) > self.max_query_length:
            raise QueryValidationError(
                f"Query exceeds maximum allowed length of {self.max_query_length} characters."
            )

        effective_top_k = self.default_top_k if top_k is None else top_k
        if effective_top_k < 1 or effective_top_k > self.max_top_k:
            raise QueryValidationError(f"top_k must be between 1 and {self.max_top_k}.")

        normalized_query = normalize_search_text(raw_query)
        if not normalized_query:
            raise QueryValidationError("Query must contain searchable text.")

        query_language = detect_language(raw_query)
        return raw_query, normalized_query, query_language, effective_top_k

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        min_score: float | None = None,
        doc_id: str | None = None,
    ) -> RetrievalResult:
        """Embed the search-normalized query and retrieve relevant chunks from ChromaDB."""
        raw_query, normalized_query, query_language, effective_top_k = (
            self.normalize_and_validate_query(query, top_k=top_k)
        )
        effective_doc_id = normalize_doc_id(doc_id)
        threshold = self.min_relevance_score if min_score is None else min_score

        query_embedding = self.embedding_service.embed_query(normalized_query)
        candidates = self.vector_store.query_similar(
            query_embedding,
            top_k=effective_top_k,
            doc_id=effective_doc_id,
        )
        relevant_chunks = [chunk for chunk in candidates if chunk.score >= threshold]

        logger.info(
            "Retrieved %d/%d chunks above threshold %.2f (language=%s, top_k=%d, scoped=%s).",
            len(relevant_chunks),
            len(candidates),
            threshold,
            query_language,
            effective_top_k,
            bool(effective_doc_id),
        )

        return RetrievalResult(
            raw_query=raw_query,
            normalized_query=normalized_query,
            query_language=query_language,
            top_k=effective_top_k,
            chunks=relevant_chunks,
        )
