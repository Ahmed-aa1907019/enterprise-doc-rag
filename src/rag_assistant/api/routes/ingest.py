"""PDF ingestion endpoint accepting multipart uploads with security and performance guards."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status

from rag_assistant.config import Settings
from rag_assistant.ingestion.base import DocumentParseError
from rag_assistant.schemas.documents import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentSummary,
    UploadResponse,
)
from rag_assistant.services.ingestion import (
    IngestionService,
    IngestionValidationError,
    sanitize_filename,
    validate_pdf_mime_type,
    validate_pdf_payload,
)
from rag_assistant.services.retrieval import QueryValidationError, normalize_doc_id
from rag_assistant.services.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ingestion"])

_UPLOAD_READ_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks


async def _read_bounded_upload(
    file: UploadFile, max_upload_bytes: int, max_upload_mb: int
) -> bytes:
    """Stream-read an uploaded file while strictly enforcing `max_upload_bytes`."""
    chunks: list[bytes] = []
    total_bytes = 0

    while chunk := await file.read(_UPLOAD_READ_CHUNK_BYTES):
        total_bytes += len(chunk)
        if total_bytes > max_upload_bytes:
            raise IngestionValidationError(
                f"Uploaded file exceeds the maximum allowed size of {max_upload_mb} MB.",
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            )
        chunks.append(chunk)

    return b"".join(chunks)


@router.post(
    "/ingest",
    response_model=UploadResponse,
    summary="Ingest and index a bilingual PDF document",
)
async def ingest_document(
    request: Request,
    file: Annotated[UploadFile, File(...)],
) -> UploadResponse:
    """Validate, parse, chunk, embed, and persist an uploaded PDF into ChromaDB."""
    settings: Settings = request.app.state.settings
    ingestion_service: IngestionService = request.app.state.ingestion_service
    safe_filename = sanitize_filename(file.filename)

    try:
        validate_pdf_mime_type(file.content_type)
        file_bytes = await _read_bounded_upload(
            file,
            max_upload_bytes=settings.max_upload_bytes,
            max_upload_mb=settings.max_upload_mb,
        )
        validate_pdf_payload(
            file_bytes,
            max_upload_bytes=settings.max_upload_bytes,
            max_upload_mb=settings.max_upload_mb,
        )

        # Offload CPU-bound PyMuPDF parsing, chunking, embedding, and DB I/O off the event loop.
        response = await asyncio.to_thread(
            ingestion_service.ingest_pdf,
            file_bytes,
            safe_filename,
            content_type=file.content_type,
        )
        if not response.is_duplicate:
            rag_service = getattr(request.app.state, "rag_service", None)
            if rag_service is not None:
                rag_service.clear_cache()
        return response
    except IngestionValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from None
    except DocumentParseError as exc:
        err_lower = str(exc).lower()
        if "password-protected" in err_lower:
            detail = "Uploaded PDF is password-protected and cannot be indexed."
        elif "maximum allowed page count" in err_lower:
            detail = (
                f"Uploaded PDF exceeds the maximum allowed page count of "
                f"{settings.max_pdf_pages} pages."
            )
        elif "maximum extracted text limit" in err_lower:
            detail = "Uploaded PDF exceeds the maximum extracted text limit."
        else:
            detail = "Uploaded PDF could not be parsed."
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=detail,
        ) from None
    except Exception as exc:
        # Log only the exception type—never secrets, `.env` values, or raw stack traces.
        logger.error(
            "Unexpected error while ingesting uploaded PDF '%s' (%s).",
            safe_filename,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while ingesting the document.",
        ) from None
    finally:
        await file.close()


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List indexed PDF documents",
)
async def list_documents(request: Request) -> DocumentListResponse:
    """Return lightweight metadata for all currently indexed PDF documents."""
    vector_store: ChromaVectorStore = request.app.state.vector_store

    try:
        records = await asyncio.to_thread(vector_store.list_documents)
        return DocumentListResponse(
            documents=[
                DocumentSummary(
                    doc_id=rec.doc_id,
                    filename=rec.filename,
                    page_count=rec.page_count,
                    chunk_count=rec.chunk_count,
                    uploaded_at=rec.uploaded_at,
                )
                for rec in records
            ]
        )
    except Exception as exc:
        logger.error("Unexpected error while listing documents (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while listing documents.",
        ) from None


@router.delete(
    "/documents/{doc_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete an indexed PDF document",
)
async def delete_document(request: Request, doc_id: str) -> DocumentDeleteResponse:
    """Remove all indexed chunks for `doc_id` from ChromaDB and invalidate the query cache."""
    vector_store: ChromaVectorStore = request.app.state.vector_store

    try:
        validated_doc_id = normalize_doc_id(doc_id)
    except QueryValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from None

    if validated_doc_id is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="doc_id must not be empty.",
        )

    try:
        deleted_chunks = await asyncio.to_thread(vector_store.delete_document, validated_doc_id)
    except Exception as exc:
        logger.error("Unexpected error while deleting document (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while deleting the document.",
        ) from None

    if deleted_chunks == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Indexed document not found.",
        )

    rag_service = getattr(request.app.state, "rag_service", None)
    if rag_service is not None:
        rag_service.clear_cache()

    logger.info("Deleted indexed document '%s' (%d chunks).", validated_doc_id, deleted_chunks)
    return DocumentDeleteResponse(doc_id=validated_doc_id, deleted_chunks=deleted_chunks)
