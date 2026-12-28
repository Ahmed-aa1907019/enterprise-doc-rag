"""Pydantic V2 schemas for Milestone 5 bilingual RAG evaluation and benchmarking."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from rag_assistant.schemas.documents import LanguageCode

EvalSlice = Literal["arabic", "english", "cross_lingual", "unanswerable"]
EVAL_SLICES: tuple[EvalSlice, ...] = (
    "arabic",
    "english",
    "cross_lingual",
    "unanswerable",
)
EvalMode = Literal["offline", "live"]
TargetLanguageCode = Literal["ar", "en", "mixed", "none"]


class ExpectedSource(BaseModel):
    """Ground-truth source document and 1-based page number(s) for an eval query."""

    filename: str = Field(..., min_length=1)
    pages: list[int] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_pages(self) -> ExpectedSource:
        """Ensure every expected page number is a positive 1-based integer."""
        if any(page < 1 for page in self.pages):
            raise ValueError("All expected page numbers must be >= 1.")
        return self


class EvalCorpusDocument(BaseModel):
    """Metadata describing a synthetic evaluation document in `eval/corpus/`."""

    filename: str = Field(..., min_length=1)
    language: LanguageCode = Field(default="unknown")
    page_count: int = Field(..., ge=1)
    description: str = Field(default="")


class EvalQuery(BaseModel):
    """Single labeled query in the versioned bilingual evaluation dataset."""

    id: str = Field(..., min_length=1)
    slice: EvalSlice
    query: str = Field(..., min_length=1)
    query_language: LanguageCode
    target_language: TargetLanguageCode = Field(default="none")
    expected_sources: list[ExpectedSource] = Field(default_factory=list)
    expect_abstention: bool = Field(default=False)
    notes: str = Field(default="")

    @model_validator(mode="after")
    def validate_query_consistency(self) -> EvalQuery:
        """Ensure slice, expected sources, and abstention flags are consistent."""
        if not self.query.strip():
            raise ValueError(f"Query '{self.id}' must not be blank.")
        if self.slice == "unanswerable":
            if not self.expect_abstention:
                raise ValueError(f"Unanswerable query '{self.id}' must set expect_abstention=True.")
            if self.expected_sources:
                raise ValueError(
                    f"Unanswerable query '{self.id}' must not declare expected_sources."
                )
        elif not self.expect_abstention and not self.expected_sources:
            raise ValueError(
                f"Answerable query '{self.id}' must declare at least one expected source."
            )
        return self


class EvalDataset(BaseModel):
    """Versioned bilingual evaluation dataset definition."""

    version: str = Field(..., min_length=1)
    description: str = Field(default="")
    corpus_dir: str = Field(default="corpus", min_length=1)
    documents: list[EvalCorpusDocument] = Field(..., min_length=1)
    queries: list[EvalQuery] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_unique_ids(self) -> EvalDataset:
        """Ensure query IDs are unique across the dataset."""
        seen: set[str] = set()
        for item in self.queries:
            if item.id in seen:
                raise ValueError(f"Duplicate evaluation query id '{item.id}'.")
            seen.add(item.id)
        return self


class RetrievedSourceRef(BaseModel):
    """Compact provenance record of a chunk retrieved during evaluation."""

    chunk_id: str
    source_filename: str
    page: int = Field(..., ge=1)
    score: float = Field(..., ge=0.0, le=1.0)


class CitationGroundingResult(BaseModel):
    """Verification result confirming citations match retrieved chunks and raw display text."""

    total_citations: int = Field(..., ge=0)
    valid_source_page_matches: int = Field(..., ge=0)
    raw_display_preserved: bool = Field(default=True)
    invalid_citations: list[str] = Field(default_factory=list)
    is_grounded: bool = Field(default=True)


class AbstentionResult(BaseModel):
    """Verification result for safe insufficient-information abstention behavior."""

    expected_abstention: bool
    actual_abstention: bool
    correct: bool


class QueryEvalResult(BaseModel):
    """Per-query evaluation result combining retrieval, grounding, and abstention metrics."""

    query_id: str
    slice: EvalSlice
    query: str
    query_language: LanguageCode
    expected_sources: list[ExpectedSource] = Field(default_factory=list)
    expect_abstention: bool
    retrieved_sources: list[RetrievedSourceRef] = Field(default_factory=list)
    top_score: float | None = Field(default=None, ge=0.0, le=1.0)
    hit_rate_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    recall_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    mrr: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_grounding: CitationGroundingResult
    abstention: AbstentionResult
    response_grounded: bool
    response_language: LanguageCode
    citation_count: int = Field(..., ge=0)
    latency_ms: float = Field(..., ge=0.0)


class SliceMetrics(BaseModel):
    """Aggregated metrics for an evaluation slice or the overall benchmark."""

    slice: str
    total_queries: int = Field(..., ge=0)
    answerable_queries: int = Field(..., ge=0)
    unanswerable_queries: int = Field(..., ge=0)
    hit_rate_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    recall_at_k: float | None = Field(default=None, ge=0.0, le=1.0)
    mrr: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_grounding_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    raw_display_preservation_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    abstention_accuracy: float = Field(..., ge=0.0, le=1.0)
    avg_latency_ms: float = Field(..., ge=0.0)


class RunConfigMetadata(BaseModel):
    """Reproducibility metadata recorded alongside every evaluation report (never secrets)."""

    mode: EvalMode
    dataset_version: str
    dataset_path: str
    embedding_model: str
    llm_model: str
    top_k: int = Field(..., ge=1)
    min_relevance_score: float = Field(..., ge=0.0, le=1.0)
    chunk_size: int = Field(..., ge=1)
    chunk_overlap: int = Field(..., ge=0)
    embedding_batch_size: int = Field(..., ge=1)
    corpus_document_count: int = Field(..., ge=0)
    corpus_page_count: int = Field(..., ge=0)
    corpus_chunk_count: int = Field(..., ge=0)
    timestamp_utc: str


class EvalReport(BaseModel):
    """Complete structured evaluation report with configuration, slices, and per-query details."""

    config: RunConfigMetadata
    overall: SliceMetrics
    slices: dict[EvalSlice, SliceMetrics]
    results: list[QueryEvalResult]
