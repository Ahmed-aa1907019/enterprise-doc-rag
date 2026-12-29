"""Unit tests for Milestone 4 bilingual retrieval and ChromaDB similarity search."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from rag_assistant.ingestion.normalizer import normalize_display_text, normalize_search_text
from rag_assistant.schemas.documents import DocumentRecord, TextChunk
from rag_assistant.services.retrieval import QueryValidationError, RetrievalService
from rag_assistant.services.vector_store import ChromaVectorStore


class KeywordVectorEmbedder:
    """Deterministic unit-vector embedder separating HR/leave, security, and unrelated topics."""

    def __init__(self) -> None:
        self.embedded_queries: list[str] = []

    @staticmethod
    def _vector_for(text: str) -> list[float]:
        lowered = text.lower()
        if any(token in lowered for token in ("15", "اجازة", "الاجازة", "leave", "annual")):
            return [1.0, 0.0, 0.0, 0.0]
        if any(token in lowered for token in ("mfa", "security", "password", "امن")):
            return [0.0, 1.0, 0.0, 0.0]
        return [0.0, 0.0, 1.0, 0.0]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector_for(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.embedded_queries.append(text)
        return self._vector_for(text)


def _seed_bilingual_store(
    tmp_path: Path,
    embedder: KeywordVectorEmbedder,
) -> ChromaVectorStore:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="retrieval_test")

    ar_raw = "المَادَّةُ ١٥: الإِجَازَةُ السَّنَوِيَّةُ لمدة ٣٠ يوماً مدفوعة الأجر."
    ar_display = normalize_display_text(ar_raw)
    ar_search = normalize_search_text(ar_display)

    en_display = "Security Policy: Multi-factor authentication (MFA) is mandatory for all staff."
    en_search = normalize_search_text(en_display)

    doc_hash = "c" * 64
    doc_id = f"doc_{doc_hash[:16]}"
    document = DocumentRecord(
        doc_id=doc_id,
        filename="enterprise_handbook.pdf",
        sha256=doc_hash,
        page_count=2,
        chunk_count=2,
        languages=["ar", "en"],
        warnings=[],
        uploaded_at=datetime(2026, 12, 28, 12, 0, tzinfo=UTC),
    )
    chunks = [
        TextChunk(
            chunk_id=f"{doc_id}_p1_c0",
            doc_id=doc_id,
            filename="enterprise_handbook.pdf",
            page_number=1,
            chunk_index=0,
            display_text=en_display,
            search_text=en_search,
            language="en",
            char_count=len(en_display),
        ),
        TextChunk(
            chunk_id=f"{doc_id}_p2_c1",
            doc_id=doc_id,
            filename="enterprise_handbook.pdf",
            page_number=2,
            chunk_index=1,
            display_text=ar_display,
            search_text=ar_search,
            language="ar",
            char_count=len(ar_display),
        ),
    ]
    embeddings = embedder.embed_passages([chunk.search_text for chunk in chunks])
    store.upsert_chunks(chunks=chunks, embeddings=embeddings, document=document)
    return store


def test_arabic_query_is_search_normalized_while_returning_raw_display_text(
    tmp_path: Path,
) -> None:
    """Arabic queries normalize diacritics/numerals for embedding yet return raw display text."""
    embedder = KeywordVectorEmbedder()
    store = _seed_bilingual_store(tmp_path, embedder)
    service = RetrievalService(
        embedding_service=embedder,
        vector_store=store,
        default_top_k=5,
        min_relevance_score=0.72,
    )

    try:
        raw_arabic_query = "مَا هِيَ المَادَّةُ ١٥ حَوْلَ الإِجَازَةِ؟"
        result = service.retrieve(raw_arabic_query)

        # Raw query stays intact for LLM prompting.
        assert result.raw_query == raw_arabic_query
        assert result.query_language == "ar"

        # Embedded query was search-normalized (diacritics removed, ١٥ -> 15).
        assert len(embedder.embedded_queries) == 1
        assert "15" in embedder.embedded_queries[0]
        assert "١٥" not in embedder.embedded_queries[0]
        assert "الإِجَازَةِ" not in embedder.embedded_queries[0]
        assert result.normalized_query == embedder.embedded_queries[0]

        # Retrieved chunk preserves raw Arabic display text and citation metadata.
        assert len(result.chunks) == 1
        top_chunk = result.chunks[0]
        assert top_chunk.source_filename == "enterprise_handbook.pdf"
        assert top_chunk.page == 2
        assert top_chunk.chunk_id.endswith("_p2_c1")
        assert top_chunk.score >= 0.99
        assert top_chunk.distance <= 0.01
        assert "١٥" in top_chunk.display_text
        assert "الإِجَازَةُ" in top_chunk.display_text
        assert "٣٠" in top_chunk.display_text
    finally:
        store.close()


def test_english_query_retrieves_matching_chunk_and_filters_low_relevance(
    tmp_path: Path,
) -> None:
    """English queries should match relevant chunks and exclude orthogonal low-score chunks."""
    embedder = KeywordVectorEmbedder()
    store = _seed_bilingual_store(tmp_path, embedder)
    service = RetrievalService(
        embedding_service=embedder,
        vector_store=store,
        default_top_k=5,
        min_relevance_score=0.72,
    )

    try:
        result = service.retrieve("Is MFA required by the security policy?")

        assert result.query_language == "en"
        assert len(result.chunks) == 1
        assert result.chunks[0].page == 1
        assert "Multi-factor authentication" in result.chunks[0].display_text

        # Unrelated query yields orthogonal vectors (score ~ 0.0 < 0.72) -> empty chunks.
        unrelated = service.retrieve("What is the cafeteria lunch menu?")
        assert unrelated.chunks == []
    finally:
        store.close()


def test_retrieval_handles_empty_vector_store_gracefully(tmp_path: Path) -> None:
    """Querying an empty persistent ChromaDB collection must return an empty chunk list."""
    embedder = KeywordVectorEmbedder()
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="empty_test")
    service = RetrievalService(
        embedding_service=embedder,
        vector_store=store,
        default_top_k=3,
    )

    try:
        result = service.retrieve("What is the travel reimbursement policy?")
        assert result.chunks == []
        assert result.top_k == 3
    finally:
        store.close()


def test_retrieval_validation_rejects_invalid_queries_and_top_k(tmp_path: Path) -> None:
    """RetrievalService should reject blank, oversized, non-searchable, and out-of-range inputs."""
    embedder = KeywordVectorEmbedder()
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="val_test")
    service = RetrievalService(
        embedding_service=embedder,
        vector_store=store,
        default_top_k=3,
        max_top_k=5,
        max_query_length=50,
    )

    try:
        with pytest.raises(QueryValidationError, match="empty"):
            service.retrieve("   ")

        with pytest.raises(QueryValidationError, match="maximum allowed length"):
            service.retrieve("a" * 51)

        # Diacritics-only query normalizes to empty search text.
        with pytest.raises(QueryValidationError, match="searchable text"):
            service.retrieve("\u064e\u064f\u0650")

        with pytest.raises(QueryValidationError, match="top_k"):
            service.retrieve("Valid question", top_k=0)

        with pytest.raises(QueryValidationError, match="top_k"):
            service.retrieve("Valid question", top_k=6)

        with pytest.raises(QueryValidationError, match="doc_id"):
            service.retrieve("Valid question", doc_id="../invalid")
    finally:
        store.close()


def test_retrieval_scopes_results_via_chroma_where_filter(tmp_path: Path) -> None:
    """Passing doc_id must filter in ChromaDB so only chunks from that document are returned."""
    embedder = KeywordVectorEmbedder()
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="scope_test")

    def _upsert(doc_id: str, filename: str, text: str, hchar: str) -> None:
        doc = DocumentRecord(
            doc_id=doc_id,
            filename=filename,
            sha256=hchar * 64,
            page_count=1,
            chunk_count=1,
            languages=["en"],
            warnings=[],
            uploaded_at=datetime(2026, 12, 28, 12, 0, tzinfo=UTC),
        )
        chunk = TextChunk(
            chunk_id=f"{doc_id}_p1_c0",
            doc_id=doc_id,
            filename=filename,
            page_number=1,
            chunk_index=0,
            display_text=text,
            search_text=normalize_search_text(text),
            language="en",
            char_count=len(text),
        )
        store.upsert_chunks([chunk], embedder.embed_passages([chunk.search_text]), doc)

    try:
        _upsert("doc_alpha", "alpha_security.pdf", "Alpha MFA security policy.", "a")
        _upsert("doc_beta", "beta_security.pdf", "Beta MFA security policy.", "b")

        service = RetrievalService(
            embedding_service=embedder,
            vector_store=store,
            default_top_k=5,
            min_relevance_score=0.72,
        )

        all_res = service.retrieve("What is the MFA security policy?")
        assert {c.doc_id for c in all_res.chunks} == {"doc_alpha", "doc_beta"}

        alpha_res = service.retrieve("What is the MFA security policy?", doc_id="doc_alpha")
        assert [c.doc_id for c in alpha_res.chunks] == ["doc_alpha"]

        beta_res = service.retrieve("What is the MFA security policy?", doc_id="doc_beta")
        assert [c.doc_id for c in beta_res.chunks] == ["doc_beta"]

        missing_res = service.retrieve("What is the MFA security policy?", doc_id="doc_unknown")
        assert missing_res.chunks == []
    finally:
        store.close()
