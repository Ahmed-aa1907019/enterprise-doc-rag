"""End-to-end PDF ingestion service coordinating validation, parsing, chunking, and indexing."""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import UTC, datetime
from pathlib import PurePosixPath

from fastapi import status

from rag_assistant.config import Settings
from rag_assistant.ingestion.base import BaseDocumentParser
from rag_assistant.ingestion.chunker import BilingualTextChunker
from rag_assistant.ingestion.pdf_parser import PyMuPDFParser
from rag_assistant.schemas.documents import DocumentRecord, UploadResponse
from rag_assistant.services.embeddings import BaseEmbeddingService, MultilingualEmbeddingService
from rag_assistant.services.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

ALLOWED_PDF_MIME_TYPES: frozenset[str] = frozenset({"application/pdf"})
_PDF_MAGIC_HEADER = b"%PDF-"
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_MULTI_DOT_RE = re.compile(r"\.{2,}")
_DEFAULT_FILENAME = "document.pdf"
_MAX_FILENAME_LENGTH = 255


class IngestionValidationError(ValueError):
    """Raised when an uploaded file fails security or format validation."""

    def __init__(self, message: str, *, status_code: int = status.HTTP_400_BAD_REQUEST) -> None:
        super().__init__(message)
        self.status_code = status_code


def sanitize_filename(filename: str | None) -> str:
    """Strip directory paths and unsafe characters to prevent path traversal.

    Preserves Unicode/Arabic characters so bilingual filenames remain readable
    in metadata and citations while removing POSIX/Windows path components,
    control characters, and `..` traversal sequences.
    """
    if not filename:
        return _DEFAULT_FILENAME

    # Normalize both Windows and POSIX separators before extracting basename.
    normalized = filename.replace("\\", "/")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    basename = PurePosixPath(normalized).name.strip()
    basename = _MULTI_DOT_RE.sub(".", basename).lstrip(".")

    if not basename or basename in {".", ".."}:
        return _DEFAULT_FILENAME

    return basename[:_MAX_FILENAME_LENGTH]


def validate_pdf_mime_type(content_type: str | None) -> None:
    """Validate that an uploaded file declares a PDF MIME type."""
    normalized_type = (content_type or "").split(";", maxsplit=1)[0].strip().lower()
    if normalized_type not in ALLOWED_PDF_MIME_TYPES:
        raise IngestionValidationError(
            "Unsupported media type. Only 'application/pdf' uploads are accepted.",
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        )


def validate_pdf_payload(
    file_bytes: bytes,
    *,
    max_upload_bytes: int,
    max_upload_mb: int,
) -> None:
    """Validate file size limits, non-emptiness, and PDF magic header before parsing."""
    if not file_bytes:
        raise IngestionValidationError(
            "Uploaded PDF file is empty.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    if len(file_bytes) > max_upload_bytes:
        raise IngestionValidationError(
            f"Uploaded file exceeds the maximum allowed size of {max_upload_mb} MB.",
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
        )
    if not file_bytes[:1024].lstrip().startswith(_PDF_MAGIC_HEADER):
        raise IngestionValidationError(
            "Uploaded file does not have a valid PDF header.",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class IngestionService:
    """Orchestrate secure, duplicate-aware PDF ingestion into persistent ChromaDB."""

    def __init__(
        self,
        *,
        parser: BaseDocumentParser,
        chunker: BilingualTextChunker,
        embedding_service: BaseEmbeddingService,
        vector_store: ChromaVectorStore,
        max_upload_bytes: int,
        max_upload_mb: int,
    ) -> None:
        self.parser = parser
        self.chunker = chunker
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.max_upload_bytes = max_upload_bytes
        self.max_upload_mb = max_upload_mb

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        parser: BaseDocumentParser | None = None,
        chunker: BilingualTextChunker | None = None,
        embedding_service: BaseEmbeddingService | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> IngestionService:
        """Build an `IngestionService` wired from typed `Settings`."""
        return cls(
            parser=parser
            or PyMuPDFParser(
                min_chars_per_page=settings.min_chars_per_page,
                max_pages=settings.max_pdf_pages,
                max_extracted_chars=settings.max_extracted_chars,
            ),
            chunker=chunker
            or BilingualTextChunker(
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            ),
            embedding_service=embedding_service
            or MultilingualEmbeddingService.from_settings(settings),
            vector_store=vector_store or ChromaVectorStore.from_settings(settings),
            max_upload_bytes=settings.max_upload_bytes,
            max_upload_mb=settings.max_upload_mb,
        )

    def ingest_pdf(
        self,
        file_bytes: bytes,
        filename: str | None,
        *,
        content_type: str | None = "application/pdf",
    ) -> UploadResponse:
        """Validate, deduplicate, parse, chunk, embed, and persist an uploaded PDF."""
        validate_pdf_mime_type(content_type)
        safe_filename = sanitize_filename(filename)
        validate_pdf_payload(
            file_bytes,
            max_upload_bytes=self.max_upload_bytes,
            max_upload_mb=self.max_upload_mb,
        )

        doc_hash = hashlib.sha256(file_bytes).hexdigest()
        existing = self.vector_store.get_document_by_hash(doc_hash)
        if existing is not None:
            logger.info(
                "Duplicate PDF detected for '%s' (doc_id=%s); skipping re-embedding.",
                safe_filename,
                existing.doc_id,
            )
            return UploadResponse(document=existing, is_duplicate=True)

        parsed = self.parser.parse(file_bytes=file_bytes, filename=safe_filename)
        doc_id = f"doc_{doc_hash[:16]}"
        chunks = self.chunker.chunk_pages(
            pages=parsed.pages,
            doc_id=doc_id,
            filename=safe_filename,
        )

        document = DocumentRecord(
            doc_id=doc_id,
            filename=safe_filename,
            sha256=doc_hash,
            page_count=parsed.page_count,
            chunk_count=len(chunks),
            languages=parsed.languages,
            warnings=parsed.warnings,
            uploaded_at=datetime.now(UTC),
        )

        if chunks:
            # Embed search-normalized text while keeping display_text intact in metadata.
            search_texts = [chunk.search_text for chunk in chunks]
            embeddings = self.embedding_service.embed_passages(search_texts)
            self.vector_store.upsert_chunks(
                chunks=chunks,
                embeddings=embeddings,
                document=document,
            )
            logger.info(
                "Indexed '%s' (doc_id=%s, pages=%d, chunks=%d, languages=%s).",
                safe_filename,
                doc_id,
                document.page_count,
                document.chunk_count,
                ",".join(document.languages),
            )
        else:
            logger.warning(
                "PDF '%s' (doc_id=%s) yielded 0 indexable text chunks; skipping vector upsert.",
                safe_filename,
                doc_id,
            )

        return UploadResponse(document=document, is_duplicate=False)
