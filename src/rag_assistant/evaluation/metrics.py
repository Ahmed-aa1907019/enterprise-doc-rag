"""Deterministic retrieval, citation-grounding, and abstention metrics for bilingual RAG."""

from __future__ import annotations

from collections.abc import Sequence
from collections.abc import Set as AbstractSet

from rag_assistant.evaluation.schemas import (
    AbstentionResult,
    CitationGroundingResult,
    ExpectedSource,
    QueryEvalResult,
    SliceMetrics,
)
from rag_assistant.ingestion.normalizer import normalize_search_text
from rag_assistant.schemas.query import Citation, QueryResponse, RetrievedChunk
from rag_assistant.services.ingestion import sanitize_filename
from rag_assistant.services.rag import build_insufficient_context_answer

SourcePageKey = tuple[str, int]

_ABSTENTION_MARKERS_EN: tuple[str, ...] = (
    "could not find sufficient information",
    "do not contain sufficient information",
    "does not contain sufficient information",
    "insufficient information in the indexed documents",
    "not enough information in the indexed documents",
)

_ABSTENTION_MARKERS_AR: tuple[str, ...] = (
    "لم اجد معلومات كافية",
    "لا تحتوي المستندات المفهرسة علي معلومات كافية",
    "لا توجد معلومات كافية",
    "المستندات المفهرسة لا تحتوي علي معلومات كافية",
)


def expected_source_pages(expected_sources: Sequence[ExpectedSource]) -> set[SourcePageKey]:
    """Expand `ExpectedSource` entries into normalized `(filename, page)` ground-truth pairs."""
    keys: set[SourcePageKey] = set()
    for src in expected_sources:
        safe_name = sanitize_filename(src.filename)
        for page in src.pages:
            keys.add((safe_name, page))
    return keys


def retrieved_source_pages(
    chunks: Sequence[RetrievedChunk],
    *,
    k: int | None = None,
) -> list[SourcePageKey]:
    """Extract ordered `(filename, page)` keys from ranked `RetrievedChunk` results."""
    selected = chunks if k is None else chunks[: max(0, k)]
    return [(sanitize_filename(chunk.source_filename), chunk.page) for chunk in selected]


def compute_hit_rate_at_k(
    retrieved: Sequence[SourcePageKey],
    expected: AbstractSet[SourcePageKey],
    *,
    k: int,
) -> float:
    """Return `1.0` if at least one expected `(filename, page)` appears in top-`k`, else `0.0`."""
    if k <= 0 or not retrieved or not expected:
        return 0.0
    top_k_items = retrieved[:k]
    return 1.0 if any(item in expected for item in top_k_items) else 0.0


def compute_recall_at_k(
    retrieved: Sequence[SourcePageKey],
    expected: AbstractSet[SourcePageKey],
    *,
    k: int,
) -> float:
    """Return fraction of unique expected `(filename, page)` pairs retrieved within top-`k`."""
    if k <= 0 or not retrieved or not expected:
        return 0.0
    matched = set(retrieved[:k]).intersection(expected)
    return len(matched) / len(expected)


def compute_mrr(
    retrieved: Sequence[SourcePageKey],
    expected: AbstractSet[SourcePageKey],
    *,
    k: int | None = None,
) -> float:
    """Return Mean Reciprocal Rank (`1 / rank`) of the first matching `(filename, page)`."""
    if not retrieved or not expected:
        return 0.0
    limit = len(retrieved) if k is None else max(0, k)
    for rank, item in enumerate(retrieved[:limit], start=1):
        if item in expected:
            return 1.0 / rank
    return 0.0


def _snippet_preserves_raw_display(snippet: str, raw_display_text: str) -> bool:
    """Verify a citation snippet preserves raw display text rather than search-normalized text."""
    clean_display = raw_display_text.strip()
    clean_snippet = snippet.strip()
    if not clean_snippet or not clean_display:
        return False

    # Citations truncated by `build_citations` end with a single ellipsis character.
    snippet_core = clean_snippet[:-1].rstrip() if clean_snippet.endswith("…") else clean_snippet
    if not snippet_core:
        return False

    # Raw display text must contain the exact un-normalized snippet prefix/excerpt.
    if not (clean_display.startswith(snippet_core) or snippet_core in clean_display):
        return False

    # Guard against accidental substitution with search-normalized Arabic text.
    display_prefix = clean_display[: len(snippet_core)]
    search_prefix = normalize_search_text(display_prefix)
    return not (display_prefix != search_prefix and snippet_core == search_prefix)


def check_citation_grounding(
    citations: Sequence[Citation],
    retrieved_chunks: Sequence[RetrievedChunk],
    *,
    require_citations: bool = False,
) -> CitationGroundingResult:
    """Verify every citation matches a retrieved chunk's filename/page and raw display text."""
    chunks_by_id = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
    invalid: list[str] = []
    valid_source_page_matches = 0
    raw_display_preserved = True

    if not citations:
        if require_citations:
            invalid.append("Grounded response returned zero citations.")
            return CitationGroundingResult(
                total_citations=0,
                valid_source_page_matches=0,
                raw_display_preserved=False,
                invalid_citations=invalid,
                is_grounded=False,
            )
        return CitationGroundingResult(
            total_citations=0,
            valid_source_page_matches=0,
            raw_display_preserved=True,
            invalid_citations=[],
            is_grounded=True,
        )

    for citation in citations:
        chunk = chunks_by_id.get(citation.chunk_id)
        if chunk is None:
            invalid.append(
                f"{citation.chunk_id}: cited chunk_id was not present in retrieved chunks."
            )
            raw_display_preserved = False
            continue

        cited_name = sanitize_filename(citation.source_filename)
        chunk_name = sanitize_filename(chunk.source_filename)
        source_matches = cited_name == chunk_name and citation.page == chunk.page
        if source_matches:
            valid_source_page_matches += 1
        else:
            invalid.append(
                f"{citation.chunk_id}: cited ({cited_name}, p.{citation.page}) "
                f"does not match retrieved ({chunk_name}, p.{chunk.page})."
            )

        if not _snippet_preserves_raw_display(citation.snippet, chunk.display_text):
            raw_display_preserved = False
            invalid.append(
                f"{citation.chunk_id}: citation snippet does not preserve raw display text."
            )

    return CitationGroundingResult(
        total_citations=len(citations),
        valid_source_page_matches=valid_source_page_matches,
        raw_display_preserved=raw_display_preserved,
        invalid_citations=invalid,
        is_grounded=len(invalid) == 0,
    )


def _has_insufficient_info_phrase(answer: str) -> bool:
    """Detect whether an answer clearly states insufficient evidence in Arabic or English."""
    stripped = answer.strip()
    if not stripped:
        return False

    exact_fallbacks = {
        build_insufficient_context_answer("ar"),
        build_insufficient_context_answer("en"),
        build_insufficient_context_answer("mixed"),
    }
    if stripped in exact_fallbacks:
        return True

    lowered = stripped.lower()
    if any(marker in lowered for marker in _ABSTENTION_MARKERS_EN):
        return True

    normalized_ar = normalize_search_text(stripped)
    return any(marker in normalized_ar for marker in _ABSTENTION_MARKERS_AR)


def is_abstention_response(response: QueryResponse) -> bool:
    """Return True when `response` is a safe insufficient-information abstention."""
    if not response.grounded:
        # Require zero fabricated citations AND an explicit insufficient-information fallback.
        return len(response.citations) == 0 and _has_insufficient_info_phrase(response.answer)

    # In live mode an LLM may still safely abstain even if a low-signal chunk passed threshold.
    return _has_insufficient_info_phrase(response.answer)


def evaluate_abstention(
    response: QueryResponse,
    *,
    expected_abstention: bool,
) -> AbstentionResult:
    """Compare actual abstention behavior against ground-truth expectation."""
    actual = is_abstention_response(response)
    return AbstentionResult(
        expected_abstention=expected_abstention,
        actual_abstention=actual,
        correct=(actual == expected_abstention),
    )


def _mean_or_none(values: Sequence[float]) -> float | None:
    """Compute rounded arithmetic mean or `None` for empty sequences."""
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def aggregate_slice_metrics(
    results: Sequence[QueryEvalResult],
    *,
    slice_name: str,
) -> SliceMetrics:
    """Aggregate per-query evaluation results for a slice or the overall benchmark."""
    total = len(results)
    if total == 0:
        return SliceMetrics(
            slice=slice_name,
            total_queries=0,
            answerable_queries=0,
            unanswerable_queries=0,
            hit_rate_at_k=None,
            recall_at_k=None,
            mrr=None,
            citation_grounding_rate=None,
            raw_display_preservation_rate=None,
            abstention_accuracy=0.0,
            avg_latency_ms=0.0,
        )

    answerable = [r for r in results if not r.expect_abstention]
    unanswerable = [r for r in results if r.expect_abstention]

    hit_rates = [r.hit_rate_at_k for r in answerable if r.hit_rate_at_k is not None]
    recalls = [r.recall_at_k for r in answerable if r.recall_at_k is not None]
    mrrs = [r.mrr for r in answerable if r.mrr is not None]

    citation_checked = [r for r in results if (not r.expect_abstention) or r.citation_count > 0]
    citation_grounding_rate = _mean_or_none(
        [1.0 if r.citation_grounding.is_grounded else 0.0 for r in citation_checked]
    )

    with_citations = [r for r in results if r.citation_count > 0]
    raw_display_rate = _mean_or_none(
        [1.0 if r.citation_grounding.raw_display_preserved else 0.0 for r in with_citations]
    )

    abstention_accuracy = round(
        sum(1.0 for r in results if r.abstention.correct) / total,
        4,
    )
    avg_latency_ms = round(sum(r.latency_ms for r in results) / total, 2)

    return SliceMetrics(
        slice=slice_name,
        total_queries=total,
        answerable_queries=len(answerable),
        unanswerable_queries=len(unanswerable),
        hit_rate_at_k=_mean_or_none(hit_rates),
        recall_at_k=_mean_or_none(recalls),
        mrr=_mean_or_none(mrrs),
        citation_grounding_rate=citation_grounding_rate,
        raw_display_preservation_rate=raw_display_rate,
        abstention_accuracy=abstention_accuracy,
        avg_latency_ms=avg_latency_ms,
    )
