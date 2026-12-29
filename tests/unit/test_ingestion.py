"""Unit and FastAPI integration tests for Milestone 3 ingestion and `/api/v1/ingest`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_assistant.config import Settings
from rag_assistant.main import create_app
from rag_assistant.services.ingestion import sanitize_filename
from rag_assistant.services.vector_store import ChromaVectorStore


class FakeEmbeddingService:
    """Fast deterministic embedding double for offline ingestion integration tests."""

    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.fail_with = fail_with
        self.call_count = 0
        self.received_batches: list[list[str]] = []

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fail_with is not None:
            raise self.fail_with
        batch = list(texts)
        self.call_count += 1
        self.received_batches.append(batch)
        return [[float(len(t)), float(idx + 1), 0.25, 0.75] for idx, t in enumerate(batch)]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0, 0.25, 0.75]


def _build_test_settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        upload_dir=tmp_path / "uploads",
        chroma_persist_dir=tmp_path / "chroma",
        chroma_collection_name="test_enterprise_docs",
        **overrides,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("../../etc/passwd.pdf", "passwd.pdf"),
        (r"..\..\Windows\System32\policy.pdf", "policy.pdf"),
        ("/var/data/uploads/سياسة_الموارد_البشرية.pdf", "سياسة_الموارد_البشرية.pdf"),
        (r"C:\Users\admin\docs\تقرير_٢٠٢٦.pdf", "تقرير_٢٠٢٦.pdf"),
        ("file\x00name.pdf", "filename.pdf"),
        ("../..", "document.pdf"),
        ("...", "document.pdf"),
        ("", "document.pdf"),
        (None, "document.pdf"),
    ],
)
def test_sanitize_filename_strips_traversal_and_preserves_arabic(
    raw_name: str | None,
    expected: str,
) -> None:
    """Filename sanitization must prevent path traversal while preserving Arabic names."""
    sanitized = sanitize_filename(raw_name)
    assert sanitized == expected
    assert ".." not in sanitized
    assert "/" not in sanitized
    assert "\\" not in sanitized


def test_ingest_endpoint_indexes_bilingual_pdf_and_preserves_display_text(
    tmp_path: Path,
    pdf_factory: Callable[[list[str]], bytes],
) -> None:
    """POST /api/v1/ingest should parse, embed search_text, and persist raw Arabic display_text."""
    pdf_bytes = pdf_factory(
        [
            "Enterprise Security Policy: Multi-factor authentication is mandatory for all staff.",
            "المَادَّةُ ١٥: سياسة العمل عن بعد تسمح بالعمل من المنزل يومين أسبوعياً بموافقة المدير.",
        ]
    )
    settings = _build_test_settings(tmp_path)
    embedder = FakeEmbeddingService()
    vector_store = ChromaVectorStore.from_settings(settings)
    app = create_app(
        settings=settings,
        embedding_service=embedder,
        vector_store=vector_store,
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ingest",
            files={"file": ("bilingual_policy.pdf", pdf_bytes, "application/pdf")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["is_duplicate"] is False

    doc = payload["document"]
    assert doc["filename"] == "bilingual_policy.pdf"
    assert doc["page_count"] == 2
    assert doc["chunk_count"] >= 2
    assert set(doc["languages"]) == {"ar", "en"}
    assert len(doc["sha256"]) == 64

    # Batched once for all chunks, embedding search-normalized text (digits normalized to 15).
    assert embedder.call_count == 1
    assert any("15" in text for text in embedder.received_batches[0])
    assert all("١٥" not in text for text in embedder.received_batches[0])

    # Confirm persisted ChromaDB store keeps raw Arabic display_text separate from search_text.
    reopened = ChromaVectorStore.from_settings(settings)
    try:
        stored_chunks = reopened.get_chunks_by_doc_id(doc["doc_id"])
        assert len(stored_chunks) == doc["chunk_count"]
        arabic_chunks = [c for c in stored_chunks if c.language == "ar"]
        assert len(arabic_chunks) >= 1
        assert any("أسبوعياً" in c.display_text for c in arabic_chunks)
        assert any(
            "15" in c.search_text and "اسبوعيا" in c.search_text and c.display_text != c.search_text
            for c in arabic_chunks
        )
        assert all(c.doc_hash == doc["sha256"] for c in stored_chunks)
        assert all(c.filename == "bilingual_policy.pdf" for c in stored_chunks)
    finally:
        reopened.close()


def test_ingest_endpoint_skips_duplicate_document_hash(
    tmp_path: Path,
    pdf_factory: Callable[[list[str]], bytes],
) -> None:
    """Uploading the same PDF twice should skip re-embedding and return `is_duplicate=True`."""
    pdf_bytes = pdf_factory(
        [
            "سياسة الإجازات السنوية: يستحق الموظف إجازة سنوية مدفوعة الأجر لمدة ٣٠ يوماً.",
        ]
    )
    settings = _build_test_settings(tmp_path)
    embedder = FakeEmbeddingService()
    app = create_app(settings=settings, embedding_service=embedder)

    with TestClient(app) as client:
        first = client.post(
            "/api/v1/ingest",
            files={"file": ("leave_policy.pdf", pdf_bytes, "application/pdf")},
        )
        second = client.post(
            "/api/v1/ingest",
            files={"file": ("leave_policy_copy.pdf", pdf_bytes, "application/pdf")},
        )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["is_duplicate"] is False
    assert second.json()["is_duplicate"] is True
    assert second.json()["document"]["doc_id"] == first.json()["document"]["doc_id"]
    assert second.json()["document"]["sha256"] == first.json()["document"]["sha256"]
    assert embedder.call_count == 1


def test_ingest_endpoint_rejects_oversized_file(tmp_path: Path) -> None:
    """Files exceeding `max_upload_mb` must be rejected with HTTP 413 before parsing."""
    settings = _build_test_settings(tmp_path, max_upload_mb=1)
    embedder = FakeEmbeddingService()
    app = create_app(settings=settings, embedding_service=embedder)

    oversized_payload = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 64))
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ingest",
            files={"file": ("huge.pdf", oversized_payload, "application/pdf")},
        )

    assert response.status_code == 413
    assert "maximum allowed size" in response.json()["detail"].lower()
    assert embedder.call_count == 0


@pytest.mark.parametrize("mime_type", ["text/plain", "application/octet-stream", "image/png"])
def test_ingest_endpoint_rejects_non_pdf_mime_type(
    tmp_path: Path,
    pdf_factory: Callable[[list[str]], bytes],
    mime_type: str,
) -> None:
    """Non-PDF MIME types must be rejected with HTTP 415 before PyMuPDF parsing."""
    pdf_bytes = pdf_factory(["Valid PDF bytes disguised with wrong MIME type."])
    settings = _build_test_settings(tmp_path)
    embedder = FakeEmbeddingService()
    app = create_app(settings=settings, embedding_service=embedder)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ingest",
            files={"file": ("policy.pdf", pdf_bytes, mime_type)},
        )

    assert response.status_code == 415
    assert "application/pdf" in response.json()["detail"]
    assert embedder.call_count == 0


def test_ingest_endpoint_rejects_invalid_pdf_magic_header(tmp_path: Path) -> None:
    """Payloads declaring `application/pdf` without `%PDF-` header must be rejected with 400."""
    settings = _build_test_settings(tmp_path)
    embedder = FakeEmbeddingService()
    app = create_app(settings=settings, embedding_service=embedder)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ingest",
            files={"file": ("spoofed.pdf", b"not actually a pdf file", "application/pdf")},
        )

    assert response.status_code == 400
    assert "valid pdf header" in response.json()["detail"].lower()
    assert embedder.call_count == 0


def test_ingest_endpoint_sanitizes_path_traversal_filenames(
    tmp_path: Path,
    pdf_factory: Callable[[list[str]], bytes],
) -> None:
    """Uploaded filenames containing directory traversal must be stripped to safe basenames."""
    pdf_one = pdf_factory(["Security compliance handbook version one for testing."])
    pdf_two = pdf_factory(["دليل سياسة أمن المعلومات والامتثال المؤسسي للموظفين."])
    settings = _build_test_settings(tmp_path)
    embedder = FakeEmbeddingService()
    app = create_app(settings=settings, embedding_service=embedder)

    with TestClient(app) as client:
        res_posix = client.post(
            "/api/v1/ingest",
            files={"file": ("../../etc/passwd.pdf", pdf_one, "application/pdf")},
        )
        res_win_ar = client.post(
            "/api/v1/ingest",
            files={"file": (r"..\..\secret\سياسة_العمل.pdf", pdf_two, "application/pdf")},
        )

    assert res_posix.status_code == 200
    assert res_posix.json()["document"]["filename"] == "passwd.pdf"

    assert res_win_ar.status_code == 200
    assert res_win_ar.json()["document"]["filename"] == "سياسة_العمل.pdf"

    reopened = ChromaVectorStore.from_settings(settings)
    try:
        stored_names = {rec.filename for rec in reopened.list_documents()}
        assert stored_names == {"passwd.pdf", "سياسة_العمل.pdf"}
    finally:
        reopened.close()


def test_ingest_endpoint_hides_secrets_and_stack_traces_on_internal_error(
    tmp_path: Path,
    pdf_factory: Callable[[list[str]], bytes],
) -> None:
    """Unexpected server errors must return a generic 500 without secrets or stack traces."""
    pdf_bytes = pdf_factory(["Policy text triggering a simulated backend embedding error."])
    secret_key = "super-secret-gemini-key-xyz"
    settings = _build_test_settings(tmp_path, gemini_api_key=secret_key)
    failing_embedder = FakeEmbeddingService(
        fail_with=RuntimeError(f"Internal failure touching {secret_key} at /private/path")
    )
    app = create_app(settings=settings, embedding_service=failing_embedder)

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/api/v1/ingest",
            files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
        )

    assert response.status_code == 500
    assert response.json() == {"detail": "An internal error occurred while ingesting the document."}
    assert secret_key not in response.text
    assert "Traceback" not in response.text
    assert "/private/path" not in response.text


def test_ingest_endpoint_rejects_pdf_exceeding_max_pages_with_422(
    tmp_path: Path,
    pdf_factory: Callable[[list[str]], bytes],
) -> None:
    """PDFs exceeding `max_pdf_pages` must return HTTP 422 without invoking embeddings."""
    pdf_bytes = pdf_factory(["Page 1 text", "Page 2 text", "Page 3 text"])
    settings = _build_test_settings(tmp_path, max_pdf_pages=2)
    embedder = FakeEmbeddingService()
    app = create_app(settings=settings, embedding_service=embedder)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ingest",
            files={"file": ("too_many_pages.pdf", pdf_bytes, "application/pdf")},
        )

    assert response.status_code == 422
    assert "maximum allowed page count" in response.json()["detail"].lower()
    assert embedder.call_count == 0


def test_rate_limiter_enforces_429_on_ingest_and_query_without_blocking_health(
    tmp_path: Path,
) -> None:
    """Rate limiter should return 429 with Retry-After on exceeded API quota, not on /health."""
    settings = _build_test_settings(tmp_path, rate_limit_per_minute=2)
    app = create_app(settings=settings, embedding_service=FakeEmbeddingService())

    with TestClient(app) as client:
        r1 = client.post("/api/v1/query", json={"query": "First query"})
        r2 = client.post("/api/v1/query", json={"query": "Second query"})
        r3 = client.post("/api/v1/query", json={"query": "Third query"})
        health = client.get("/api/v1/health")

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers
    assert health.status_code == 200
