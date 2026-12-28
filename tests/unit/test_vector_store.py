"""Unit and persistence tests for the ChromaDB vector store."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from rag_assistant.ingestion.normalizer import normalize_display_text, normalize_search_text
from rag_assistant.schemas.documents import DocumentRecord, TextChunk
from rag_assistant.services.vector_store import ChromaVectorStore


def _make_bilingual_document() -> tuple[DocumentRecord, list[TextChunk], list[list[float]]]:
    arabic_raw = "المَادَّةُ ١٥: الإِجَازَةُ السَّنَوِيَّةُ لمدة ٣٠ يوماً للموظفين."
    arabic_display = normalize_display_text(arabic_raw)
    arabic_search = normalize_search_text(arabic_display)

    english_display = "Article 15: Employees are entitled to 30 days of paid annual leave."
    english_search = normalize_search_text(english_display)

    doc_hash = "a" * 64
    doc_id = f"doc_{doc_hash[:16]}"
    document = DocumentRecord(
        doc_id=doc_id,
        filename="hr_policy.pdf",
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
            filename="hr_policy.pdf",
            page_number=1,
            chunk_index=0,
            display_text=english_display,
            search_text=english_search,
            language="en",
            char_count=len(english_display),
        ),
        TextChunk(
            chunk_id=f"{doc_id}_p2_c1",
            doc_id=doc_id,
            filename="hr_policy.pdf",
            page_number=2,
            chunk_index=1,
            display_text=arabic_display,
            search_text=arabic_search,
            language="ar",
            char_count=len(arabic_display),
        ),
    ]
    embeddings = [
        [0.1, 0.2, 0.3, 0.4],
        [0.4, 0.3, 0.2, 0.1],
    ]
    return document, chunks, embeddings


def test_persistent_upsert_preserves_arabic_display_text_and_metadata(tmp_path: Path) -> None:
    """Persisted chunks should keep raw Arabic display_text separate from search_text."""
    persist_dir = tmp_path / "chroma"
    document, chunks, embeddings = _make_bilingual_document()

    store = ChromaVectorStore(persist_dir=persist_dir, collection_name="test_docs")
    upserted = store.upsert_chunks(chunks=chunks, embeddings=embeddings, document=document)
    assert upserted == 2
    assert store.count() == 2
    store.close()

    # Re-open from disk with a fresh instance to verify persistence.
    reopened = ChromaVectorStore(persist_dir=persist_dir, collection_name="test_docs")
    try:
        assert reopened.count() == 2
        stored_chunks = reopened.get_chunks_by_doc_id(document.doc_id)
        assert len(stored_chunks) == 2

        en_chunk, ar_chunk = stored_chunks
        assert en_chunk.page_number == 1
        assert en_chunk.language == "en"
        assert en_chunk.filename == "hr_policy.pdf"
        assert en_chunk.doc_hash == document.sha256

        assert ar_chunk.page_number == 2
        assert ar_chunk.language == "ar"
        assert ar_chunk.filename == "hr_policy.pdf"
        assert ar_chunk.doc_hash == document.sha256

        # Raw Arabic display text preserves tashkeel and Arabic-Indic numerals.
        assert "١٥" in ar_chunk.display_text
        assert "الإِجَازَةُ" in ar_chunk.display_text

        # Search-normalized document strips tashkeel and converts numerals to Western digits.
        assert "15" in ar_chunk.search_text
        assert "30" in ar_chunk.search_text
        assert "١٥" not in ar_chunk.search_text
        assert "الإِجَازَةُ" not in ar_chunk.search_text
        assert ar_chunk.display_text != ar_chunk.search_text
    finally:
        reopened.close()


def test_duplicate_document_hash_lookup(tmp_path: Path) -> None:
    """Hash lookup should detect previously indexed documents and return their record."""
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="dup_docs")
    document, chunks, embeddings = _make_bilingual_document()

    try:
        assert store.has_document_hash(document.sha256) is False
        assert store.get_document_by_hash(document.sha256) is None

        store.upsert_chunks(chunks=chunks, embeddings=embeddings, document=document)

        assert store.has_document_hash(document.sha256) is True
        found = store.get_document_by_hash(document.sha256)
        assert found is not None
        assert found.doc_id == document.doc_id
        assert found.filename == document.filename
        assert found.sha256 == document.sha256
        assert found.page_count == 2
        assert found.chunk_count == 2
        assert found.languages == ["ar", "en"]
    finally:
        store.close()


def test_list_and_delete_documents(tmp_path: Path) -> None:
    """`list_documents` and `delete_document` should manage indexed documents cleanly."""
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="manage_docs")
    doc1, chunks1, emb1 = _make_bilingual_document()

    doc2_hash = "b" * 64
    doc2_id = f"doc_{doc2_hash[:16]}"
    doc2 = DocumentRecord(
        doc_id=doc2_id,
        filename="security_guide.pdf",
        sha256=doc2_hash,
        page_count=1,
        chunk_count=1,
        languages=["en"],
        warnings=[],
        uploaded_at=doc1.uploaded_at + timedelta(minutes=5),
    )
    chunks2 = [
        TextChunk(
            chunk_id=f"{doc2_id}_p1_c0",
            doc_id=doc2_id,
            filename="security_guide.pdf",
            page_number=1,
            chunk_index=0,
            display_text="All API tokens must be rotated quarterly.",
            search_text="All API tokens must be rotated quarterly.",
            language="en",
            char_count=41,
        )
    ]

    try:
        store.upsert_chunks(chunks=chunks1, embeddings=emb1, document=doc1)
        store.upsert_chunks(chunks=chunks2, embeddings=[[0.5, 0.5, 0.5, 0.5]], document=doc2)

        listed = store.list_documents()
        assert [rec.doc_id for rec in listed] == [doc2.doc_id, doc1.doc_id]
        assert store.count() == 3

        deleted_count = store.delete_document(doc1.doc_id)
        assert deleted_count == 2
        assert store.count() == 1
        assert store.has_document_hash(doc1.sha256) is False
        assert [rec.doc_id for rec in store.list_documents()] == [doc2.doc_id]
        assert store.delete_document("nonexistent_doc") == 0
    finally:
        store.close()


def test_upsert_rejects_mismatched_lengths(tmp_path: Path) -> None:
    """Mismatched chunk and embedding counts should raise ValueError."""
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma", collection_name="err_docs")
    document, chunks, _ = _make_bilingual_document()

    try:
        with pytest.raises(ValueError, match="does not match"):
            store.upsert_chunks(chunks=chunks, embeddings=[[0.1, 0.2]], document=document)
    finally:
        store.close()
