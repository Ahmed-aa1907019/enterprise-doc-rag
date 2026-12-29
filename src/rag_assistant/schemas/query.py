"""Pydantic V2 schemas for bilingual retrieval, citations, and `/api/v1/query`."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

from rag_assistant.schemas.documents import LanguageCode

_DOC_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class RetrievedChunk(BaseModel):
    """A ranked chunk returned from persistent vector search with raw display text."""

    chunk_id: str
    doc_id: str
    source_filename: str
    page: int = Field(..., ge=1, description="1-based source PDF page number.")
    chunk_index: int = Field(default=0, ge=0)
    display_text: str = Field(
        ...,
        description="Raw human-readable chunk text preserving Arabic RTL orthography.",
    )
    language: LanguageCode = Field(default="unknown")
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized cosine similarity score in [0.0, 1.0].",
    )
    distance: float = Field(
        ...,
        ge=0.0,
        description="Cosine distance returned by ChromaDB.",
    )


class RetrievalResult(BaseModel):
    """Structured output from the bilingual retrieval service."""

    raw_query: str = Field(..., description="Original user question preserved for LLM prompting.")
    normalized_query: str = Field(
        ...,
        description="Search-normalized query used for embedding and cache keying.",
    )
    query_language: LanguageCode = Field(default="unknown")
    top_k: int = Field(..., ge=1)
    chunks: list[RetrievedChunk] = Field(default_factory=list)


class Citation(BaseModel):
    """Source citation attached to a grounded RAG response."""

    chunk_id: str
    source_filename: str
    page: int = Field(..., ge=1, description="1-based page number in the cited PDF.")
    snippet: str = Field(
        ...,
        description="Excerpt of raw display text (never over-normalized search text).",
    )
    full_text: str | None = Field(
        default=None,
        description="Full raw display text of the cited chunk for expandable UI inspection.",
    )
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Relevance score of the cited chunk.",
    )


class QueryRequest(BaseModel):
    """Request payload for `POST /api/v1/query`."""

    query: str = Field(
        ...,
        min_length=1,
        description="User question in Arabic or English.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        description="Optional override for the number of chunks to retrieve.",
    )
    doc_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional indexed document ID to restrict search to a single PDF.",
    )

    @field_validator("query")
    @classmethod
    def validate_non_blank_query(cls, value: str) -> str:
        """Reject whitespace-only queries while preserving original user text."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query must not be empty or whitespace only.")
        return stripped

    @field_validator("doc_id")
    @classmethod
    def validate_doc_id_format(cls, value: str | None) -> str | None:
        """Normalize blank document filters to None and enforce safe identifier format."""
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if not _DOC_ID_PATTERN.match(stripped):
            raise ValueError(
                "doc_id must be 1-64 characters containing only letters, digits, '_' or '-'."
            )
        return stripped


class QueryResponse(BaseModel):
    """Grounded response payload returned by `POST /api/v1/query`."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    language: LanguageCode = Field(default="unknown")
    grounded: bool = Field(
        default=True,
        description="False when no indexed chunks met the relevance threshold.",
    )
    cached: bool = Field(
        default=False,
        description="True when served from the bounded in-memory query cache.",
    )
