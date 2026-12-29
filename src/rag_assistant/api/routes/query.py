"""Grounded bilingual RAG query endpoint (`POST /api/v1/query`)."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException, Request, status

from rag_assistant.schemas.query import QueryRequest, QueryResponse
from rag_assistant.services.rag import (
    LLMConfigurationError,
    LLMGenerationError,
    RAGService,
)
from rag_assistant.services.retrieval import QueryValidationError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["query"])


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Query indexed bilingual documents with grounded citations",
)
async def query_documents(
    request: Request,
    payload: QueryRequest,
) -> QueryResponse:
    """Retrieve relevant chunks and generate a grounded Arabic/English answer with citations."""
    rag_service: RAGService = request.app.state.rag_service

    try:
        # Offload synchronous embedding, vector search, and LLM calls off the FastAPI event loop.
        return await asyncio.to_thread(
            rag_service.answer_query,
            payload.query,
            top_k=payload.top_k,
            doc_id=payload.doc_id,
        )
    except QueryValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from None
    except LLMConfigurationError:
        logger.warning("Query rejected because the LLM provider is not configured.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The language model provider is not configured.",
        ) from None
    except LLMGenerationError:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The language model service could not complete the request.",
        ) from None
    except Exception as exc:
        # Log only the exception type—never secrets, `.env` values, or raw stack traces.
        logger.error("Unexpected error while processing query (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing the query.",
        ) from None
