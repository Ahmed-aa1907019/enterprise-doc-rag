"""Core application services for embeddings, storage, ingestion, retrieval, and RAG."""

from rag_assistant.services.answer_verifier import (
    AnswerVerificationResult,
    ConditionalFigure,
    ConditionalMatchResult,
    ConditionMismatch,
    LLMVerificationVerdict,
    build_unverified_figures_fallback,
    extract_deterministic_tuples,
    extract_numeric_tokens,
    match_conditional_figures,
    parse_and_validate_tuples,
    verify_answer_figures,
)
from rag_assistant.services.embeddings import BaseEmbeddingService, MultilingualEmbeddingService
from rag_assistant.services.ingestion import (
    ALLOWED_PDF_MIME_TYPES,
    IngestionService,
    IngestionValidationError,
    sanitize_filename,
    validate_pdf_mime_type,
    validate_pdf_payload,
)
from rag_assistant.services.rag import (
    BaseLLMClient,
    BoundedQueryCache,
    GeminiLLMClient,
    LLMConfigurationError,
    LLMGenerationError,
    RAGService,
    build_citations,
    build_grounded_prompt,
    build_insufficient_context_answer,
)
from rag_assistant.services.retrieval import QueryValidationError, RetrievalService
from rag_assistant.services.vector_store import ChromaVectorStore, StoredChunk

__all__ = [
    "ALLOWED_PDF_MIME_TYPES",
    "AnswerVerificationResult",
    "BaseEmbeddingService",
    "BaseLLMClient",
    "BoundedQueryCache",
    "ChromaVectorStore",
    "ConditionalFigure",
    "ConditionalMatchResult",
    "ConditionMismatch",
    "GeminiLLMClient",
    "IngestionService",
    "IngestionValidationError",
    "LLMConfigurationError",
    "LLMGenerationError",
    "LLMVerificationVerdict",
    "MultilingualEmbeddingService",
    "QueryValidationError",
    "RAGService",
    "RetrievalService",
    "StoredChunk",
    "build_citations",
    "build_grounded_prompt",
    "build_insufficient_context_answer",
    "build_unverified_figures_fallback",
    "extract_deterministic_tuples",
    "extract_numeric_tokens",
    "match_conditional_figures",
    "parse_and_validate_tuples",
    "sanitize_filename",
    "validate_pdf_mime_type",
    "validate_pdf_payload",
    "verify_answer_figures",
]
