"""Deterministic offline unit and end-to-end tests for Milestone 5 RAG evaluation suite."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from rag_assistant.config import Settings
from rag_assistant.evaluation import (
    EVAL_SLICES,
    AbstentionResult,
    CitationGroundingResult,
    EvalDatasetError,
    ExpectedSource,
    OfflineBilingualEmbeddingService,
    OfflineGroundedLLMClient,
    QueryEvalResult,
    aggregate_slice_metrics,
    check_citation_grounding,
    compute_hit_rate_at_k,
    compute_mrr,
    compute_recall_at_k,
    evaluate_abstention,
    expected_source_pages,
    format_markdown_report,
    is_abstention_response,
    load_eval_corpus,
    load_eval_dataset,
    retrieved_source_pages,
    run_evaluation,
    write_json_report,
)
from rag_assistant.evaluation.runner import run_evaluation_async
from rag_assistant.ingestion.normalizer import normalize_search_text
from rag_assistant.schemas.query import Citation, QueryResponse, RetrievedChunk
from rag_assistant.services.rag import LLMConfigurationError, build_insufficient_context_answer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = REPO_ROOT / "eval" / "dataset.json"
CLI_SCRIPT_PATH = REPO_ROOT / "scripts" / "run_eval.py"


def _load_cli_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_eval_cli", CLI_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_chunk(
    *,
    chunk_id: str,
    filename: str,
    page: int,
    display_text: str,
    score: float = 0.95,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="doc_eval_001",
        source_filename=filename,
        page=page,
        chunk_index=0,
        display_text=display_text,
        language="ar",
        score=score,
        distance=round(1.0 - score, 6),
    )


def _make_query_result(
    *,
    query_id: str,
    slice_name: str,
    expect_abstention: bool,
    hit: float | None,
    recall: float | None,
    mrr: float | None,
    grounded_ok: bool,
    raw_preserved: bool,
    abstention_ok: bool,
    citation_count: int,
) -> QueryEvalResult:
    return QueryEvalResult(
        query_id=query_id,
        slice=slice_name,  # type: ignore[arg-type]
        query=f"query {query_id}",
        query_language="ar" if slice_name == "arabic" else "en",
        expected_sources=[]
        if expect_abstention
        else [ExpectedSource(filename="doc.pdf", pages=[1])],
        expect_abstention=expect_abstention,
        retrieved_sources=[],
        top_score=None if expect_abstention else 0.9,
        hit_rate_at_k=hit,
        recall_at_k=recall,
        mrr=mrr,
        citation_grounding=CitationGroundingResult(
            total_citations=citation_count,
            valid_source_page_matches=citation_count if grounded_ok else 0,
            raw_display_preserved=raw_preserved,
            invalid_citations=[] if grounded_ok else ["mismatch"],
            is_grounded=grounded_ok,
        ),
        abstention=AbstentionResult(
            expected_abstention=expect_abstention,
            actual_abstention=expect_abstention if abstention_ok else (not expect_abstention),
            correct=abstention_ok,
        ),
        response_grounded=not expect_abstention,
        response_language="ar" if slice_name == "arabic" else "en",
        citation_count=citation_count,
        latency_ms=5.0,
    )


def test_retrieval_metrics_exact_math_and_edge_cases() -> None:
    """Hit Rate@k, Recall@k, and MRR must compute exact scores across all edge cases."""
    expected = expected_source_pages([ExpectedSource(filename="policy.pdf", pages=[1, 3])])
    assert expected == {("policy.pdf", 1), ("policy.pdf", 3)}

    # Empty retrieved results or k=0 -> all 0.0.
    assert compute_hit_rate_at_k([], expected, k=5) == 0.0
    assert compute_recall_at_k([], expected, k=5) == 0.0
    assert compute_mrr([], expected, k=5) == 0.0
    assert compute_hit_rate_at_k([("policy.pdf", 1)], expected, k=0) == 0.0
    assert compute_recall_at_k([("policy.pdf", 1)], expected, k=0) == 0.0
    assert compute_mrr([("policy.pdf", 1)], expected, k=0) == 0.0
    assert compute_hit_rate_at_k([("policy.pdf", 1)], set(), k=5) == 0.0

    # Rank-1 hit with both expected pages retrieved (plus duplicate chunk on page 1).
    ranked_hit1 = [
        ("policy.pdf", 1),
        ("policy.pdf", 1),
        ("policy.pdf", 3),
    ]
    assert compute_hit_rate_at_k(ranked_hit1, expected, k=1) == 1.0
    assert compute_recall_at_k(ranked_hit1, expected, k=2) == pytest.approx(0.5)
    assert compute_recall_at_k(ranked_hit1, expected, k=3) == pytest.approx(1.0)
    assert compute_mrr(ranked_hit1, expected, k=3) == pytest.approx(1.0)

    # Lower-rank hit (first match at rank 3 -> MRR = 1/3; outside top-2 -> 0.0).
    ranked_lower = [
        ("other.pdf", 2),
        ("policy.pdf", 2),
        ("policy.pdf", 3),
        ("policy.pdf", 1),
    ]
    assert compute_hit_rate_at_k(ranked_lower, expected, k=2) == 0.0
    assert compute_recall_at_k(ranked_lower, expected, k=2) == 0.0
    assert compute_mrr(ranked_lower, expected, k=2) == 0.0

    assert compute_hit_rate_at_k(ranked_lower, expected, k=3) == 1.0
    assert compute_recall_at_k(ranked_lower, expected, k=3) == pytest.approx(0.5)
    assert compute_mrr(ranked_lower, expected, k=3) == pytest.approx(1.0 / 3.0)

    assert compute_recall_at_k(ranked_lower, expected, k=4) == pytest.approx(1.0)
    assert compute_mrr(ranked_lower, expected, k=4) == pytest.approx(1.0 / 3.0)

    # Complete miss -> all 0.0.
    miss = [("other.pdf", 1), ("policy.pdf", 2)]
    assert compute_hit_rate_at_k(miss, expected, k=5) == 0.0
    assert compute_recall_at_k(miss, expected, k=5) == 0.0
    assert compute_mrr(miss, expected, k=5) == 0.0

    # Helper respects top-k slicing and filename sanitization.
    chunks = [
        _make_chunk(chunk_id="c1", filename="../policy.pdf", page=1, display_text="A"),
        _make_chunk(chunk_id="c2", filename="policy.pdf", page=3, display_text="B"),
    ]
    assert retrieved_source_pages(chunks, k=1) == [("policy.pdf", 1)]


def test_per_slice_aggregation_surfaces_weak_language_performance_separately() -> None:
    """Weak accuracy in Arabic must be visible in the `arabic` slice, not masked by `overall`."""
    results = [
        # Arabic slice: 1 hit at rank 2, 1 complete miss -> Hit@k=0.5, MRR=0.25.
        _make_query_result(
            query_id="ar_1",
            slice_name="arabic",
            expect_abstention=False,
            hit=1.0,
            recall=1.0,
            mrr=0.5,
            grounded_ok=True,
            raw_preserved=True,
            abstention_ok=True,
            citation_count=1,
        ),
        _make_query_result(
            query_id="ar_2",
            slice_name="arabic",
            expect_abstention=False,
            hit=0.0,
            recall=0.0,
            mrr=0.0,
            grounded_ok=False,
            raw_preserved=False,
            abstention_ok=False,
            citation_count=1,
        ),
        # English slice: 100% perfect.
        _make_query_result(
            query_id="en_1",
            slice_name="english",
            expect_abstention=False,
            hit=1.0,
            recall=1.0,
            mrr=1.0,
            grounded_ok=True,
            raw_preserved=True,
            abstention_ok=True,
            citation_count=1,
        ),
        _make_query_result(
            query_id="en_2",
            slice_name="english",
            expect_abstention=False,
            hit=1.0,
            recall=1.0,
            mrr=1.0,
            grounded_ok=True,
            raw_preserved=True,
            abstention_ok=True,
            citation_count=1,
        ),
        # Cross-lingual slice: 100% hit at rank 2.
        _make_query_result(
            query_id="xl_1",
            slice_name="cross_lingual",
            expect_abstention=False,
            hit=1.0,
            recall=1.0,
            mrr=0.5,
            grounded_ok=True,
            raw_preserved=True,
            abstention_ok=True,
            citation_count=1,
        ),
        # Unanswerable slice: 1 correct abstention, 1 failed abstention -> 0.5.
        _make_query_result(
            query_id="un_1",
            slice_name="unanswerable",
            expect_abstention=True,
            hit=None,
            recall=None,
            mrr=None,
            grounded_ok=True,
            raw_preserved=True,
            abstention_ok=True,
            citation_count=0,
        ),
        _make_query_result(
            query_id="un_2",
            slice_name="unanswerable",
            expect_abstention=True,
            hit=None,
            recall=None,
            mrr=None,
            grounded_ok=True,
            raw_preserved=True,
            abstention_ok=False,
            citation_count=0,
        ),
    ]

    ar_metrics = aggregate_slice_metrics(
        [r for r in results if r.slice == "arabic"],
        slice_name="arabic",
    )
    en_metrics = aggregate_slice_metrics(
        [r for r in results if r.slice == "english"],
        slice_name="english",
    )
    xl_metrics = aggregate_slice_metrics(
        [r for r in results if r.slice == "cross_lingual"],
        slice_name="cross_lingual",
    )
    un_metrics = aggregate_slice_metrics(
        [r for r in results if r.slice == "unanswerable"],
        slice_name="unanswerable",
    )
    overall = aggregate_slice_metrics(results, slice_name="overall")

    # Arabic weakness is surfaced directly.
    assert ar_metrics.hit_rate_at_k == pytest.approx(0.5)
    assert ar_metrics.mrr == pytest.approx(0.25)
    assert ar_metrics.raw_display_preservation_rate == pytest.approx(0.5)

    # English stays cleanly isolated at 1.0.
    assert en_metrics.hit_rate_at_k == pytest.approx(1.0)
    assert en_metrics.mrr == pytest.approx(1.0)

    # Cross-lingual tracks separately.
    assert xl_metrics.hit_rate_at_k == pytest.approx(1.0)
    assert xl_metrics.mrr == pytest.approx(0.5)

    # Unanswerable reports None for retrieval metrics and exact abstention accuracy.
    assert un_metrics.hit_rate_at_k is None
    assert un_metrics.recall_at_k is None
    assert un_metrics.mrr is None
    assert un_metrics.abstention_accuracy == pytest.approx(0.5)

    # Overall retrieval averages over the 5 answerable queries only (4/5 = 0.8).
    assert overall.answerable_queries == 5
    assert overall.unanswerable_queries == 2
    assert overall.hit_rate_at_k == pytest.approx(0.8)
    assert overall.mrr == pytest.approx(0.6)


def test_citation_grounding_verifies_raw_arabic_display_text_and_source_page() -> None:
    """Citations must match retrieved chunk filename/page and preserve raw Arabic orthography."""
    raw_ar_display = "المَادَّةُ ١٥: يُسمح بالعمل من المنزل لمدة ٢ يومين أسبوعياً بعد موافقة المدير."
    chunk = _make_chunk(
        chunk_id="doc_hr_p1_c0",
        filename="hr_remote_work_ar.pdf",
        page=1,
        display_text=raw_ar_display,
    )

    # 1. Valid citation preserving raw Arabic display text passes.
    valid_citation = Citation(
        chunk_id="doc_hr_p1_c0",
        source_filename="hr_remote_work_ar.pdf",
        page=1,
        snippet=raw_ar_display,
        score=0.95,
    )
    ok = check_citation_grounding([valid_citation], [chunk], require_citations=True)
    assert ok.is_grounded is True
    assert ok.raw_display_preserved is True
    assert ok.valid_source_page_matches == 1
    assert ok.invalid_citations == []

    # 2. Truncated raw Arabic display snippet with trailing ellipsis also passes.
    truncated = Citation(
        chunk_id="doc_hr_p1_c0",
        source_filename="hr_remote_work_ar.pdf",
        page=1,
        snippet="المَادَّةُ ١٥: يُسمح بالعمل من المنزل…",
        score=0.95,
    )
    ok_trunc = check_citation_grounding([truncated], [chunk], require_citations=True)
    assert ok_trunc.is_grounded is True
    assert ok_trunc.raw_display_preserved is True

    # 3. Search-normalized Arabic snippet (diacritics/Alef/numerals stripped) MUST fail!
    normalized_ar = normalize_search_text(raw_ar_display)
    assert normalized_ar != raw_ar_display
    bad_normalized = Citation(
        chunk_id="doc_hr_p1_c0",
        source_filename="hr_remote_work_ar.pdf",
        page=1,
        snippet=normalized_ar,
        score=0.95,
    )
    failed_display = check_citation_grounding([bad_normalized], [chunk], require_citations=True)
    assert failed_display.is_grounded is False
    assert failed_display.raw_display_preserved is False
    assert any("raw display text" in msg for msg in failed_display.invalid_citations)

    # 4. Wrong page number or fabricated chunk_id MUST fail.
    wrong_page = Citation(
        chunk_id="doc_hr_p1_c0",
        source_filename="hr_remote_work_ar.pdf",
        page=2,
        snippet=raw_ar_display,
        score=0.95,
    )
    failed_page = check_citation_grounding([wrong_page], [chunk], require_citations=True)
    assert failed_page.is_grounded is False
    assert failed_page.valid_source_page_matches == 0

    fabricated = Citation(
        chunk_id="hallucinated_chunk_99",
        source_filename="hr_remote_work_ar.pdf",
        page=1,
        snippet=raw_ar_display,
        score=0.95,
    )
    failed_fab = check_citation_grounding([fabricated], [chunk], require_citations=True)
    assert failed_fab.is_grounded is False

    # 5. Missing citations when required MUST fail.
    missing = check_citation_grounding([], [chunk], require_citations=True)
    assert missing.is_grounded is False


def test_abstention_accuracy_for_arabic_and_english_unanswerable_queries() -> None:
    """Abstention scoring must credit safe fallbacks and reject hallucinations."""
    safe_ar = QueryResponse(
        answer=build_insufficient_context_answer("ar"),
        citations=[],
        language="ar",
        grounded=False,
    )
    safe_en = QueryResponse(
        answer=build_insufficient_context_answer("en"),
        citations=[],
        language="en",
        grounded=False,
    )
    hallucinated_en = QueryResponse(
        answer="The company shuttle departs every 15 minutes from downtown.",
        citations=[],
        language="en",
        grounded=True,
    )
    sneaky_ungrounded_hallucination = QueryResponse(
        answer="سعر السهم اليوم هو 120 دولاراً.",
        citations=[],
        language="ar",
        grounded=False,
    )

    assert is_abstention_response(safe_ar) is True
    assert is_abstention_response(safe_en) is True
    assert is_abstention_response(hallucinated_en) is False
    assert is_abstention_response(sneaky_ungrounded_hallucination) is False

    assert evaluate_abstention(safe_ar, expected_abstention=True).correct is True
    assert evaluate_abstention(safe_en, expected_abstention=True).correct is True
    assert evaluate_abstention(hallucinated_en, expected_abstention=True).correct is False
    assert (
        evaluate_abstention(sneaky_ungrounded_hallucination, expected_abstention=True).correct
        is False
    )
    # False abstention on an answerable query must be scored incorrect.
    assert evaluate_abstention(safe_ar, expected_abstention=False).correct is False


def test_dataset_loader_enforces_security_guards_against_path_traversal(tmp_path: Path) -> None:
    """Dataset and corpus loaders must reject path traversal, oversized files, and bad PDFs."""
    # 1. Path traversal in corpus_dir.
    bad_corpus_dir = tmp_path / "bad_corpus_dir.json"
    bad_corpus_dir.write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "corpus_dir": "../../outside",
                "documents": [{"filename": "doc.pdf", "language": "en", "page_count": 1}],
                "queries": [
                    {
                        "id": "q1",
                        "slice": "unanswerable",
                        "query": "Test?",
                        "query_language": "en",
                        "target_language": "none",
                        "expected_sources": [],
                        "expect_abstention": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ds = load_eval_dataset(bad_corpus_dir)
    with pytest.raises(EvalDatasetError, match="escape"):
        load_eval_corpus(
            bad_corpus_dir,
            ds,
            max_upload_bytes=1024 * 1024,
            max_upload_mb=1,
        )

    # 2. Path traversal in document filename.
    bad_filename = tmp_path / "bad_filename.json"
    bad_filename.write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "corpus_dir": "corpus",
                "documents": [{"filename": "../secret.pdf", "language": "en", "page_count": 1}],
                "queries": [
                    {
                        "id": "q1",
                        "slice": "unanswerable",
                        "query": "Test?",
                        "query_language": "en",
                        "target_language": "none",
                        "expected_sources": [],
                        "expect_abstention": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(EvalDatasetError, match="Unsafe document filename"):
        load_eval_dataset(bad_filename)

    # 3. Non-PDF file rejected before PyMuPDF parsing.
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "fake.pdf").write_bytes(b"NOT A PDF PAYLOAD")
    bad_pdf_manifest = tmp_path / "bad_pdf.json"
    bad_pdf_manifest.write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "corpus_dir": "corpus",
                "documents": [{"filename": "fake.pdf", "language": "en", "page_count": 1}],
                "queries": [
                    {
                        "id": "q1",
                        "slice": "unanswerable",
                        "query": "Test?",
                        "query_language": "en",
                        "target_language": "none",
                        "expected_sources": [],
                        "expect_abstention": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ds_bad_pdf = load_eval_dataset(bad_pdf_manifest)
    with pytest.raises(EvalDatasetError, match="Invalid corpus PDF"):
        load_eval_corpus(
            bad_pdf_manifest,
            ds_bad_pdf,
            max_upload_bytes=1024 * 1024,
            max_upload_mb=1,
        )


def test_end_to_end_offline_evaluation_runner_report_batching_and_security(
    tmp_path: Path,
) -> None:
    """Offline evaluation runs end-to-end with batched embeddings, fencing, and clean reports."""
    secret_key = "AIza-never-leak-this-secret-key"
    settings = Settings(
        _env_file=None,
        app_env="test",
        gemini_api_key=secret_key,
        embedding_batch_size=32,
        default_top_k=5,
        min_relevance_score=0.72,
    )
    embedder = OfflineBilingualEmbeddingService(batch_size=settings.embedding_batch_size)
    llm = OfflineGroundedLLMClient()
    work_dir = tmp_path / "eval_store"

    report = run_evaluation(
        dataset_path=DEFAULT_DATASET_PATH,
        mode="offline",
        settings=settings,
        embedding_service=embedder,
        llm_client=llm,
        work_dir=work_dir,
    )

    # All 4 required slices present and populated.
    assert set(report.slices.keys()) == set(EVAL_SLICES)
    for slice_name in EVAL_SLICES:
        assert report.slices[slice_name].total_queries == 4

    # High-quality deterministic retrieval, grounding, raw display preservation, and abstention.
    assert report.overall.total_queries == 16
    assert report.overall.hit_rate_at_k == pytest.approx(1.0)
    assert report.overall.recall_at_k == pytest.approx(1.0)
    assert report.overall.mrr == pytest.approx(1.0)
    assert report.overall.citation_grounding_rate == pytest.approx(1.0)
    assert report.overall.raw_display_preservation_rate == pytest.approx(1.0)
    assert report.overall.abstention_accuracy == pytest.approx(1.0)
    assert report.slices["unanswerable"].abstention_accuracy == pytest.approx(1.0)
    assert report.slices["unanswerable"].hit_rate_at_k is None

    # Performance (rag-perf-optimizer): all 6 corpus chunks embedded in a single batch call.
    assert report.config.corpus_document_count == 3
    assert report.config.corpus_page_count == 6
    assert report.config.corpus_chunk_count == 6
    assert embedder.passage_batch_calls == 1
    assert embedder.embedded_passage_count == 6

    # Prompt-injection fencing was enforced for every LLM generation call.
    assert llm.call_count == 12  # 12 answerable queries; 4 unanswerable never called LLM!
    assert llm.last_prompt_had_fencing is True

    # Re-running against the same work_dir skips re-embedding via SHA-256 deduplication.
    embedder_second = OfflineBilingualEmbeddingService(batch_size=settings.embedding_batch_size)
    run_evaluation(
        dataset_path=DEFAULT_DATASET_PATH,
        mode="offline",
        settings=settings,
        embedding_service=embedder_second,
        llm_client=OfflineGroundedLLMClient(),
        work_dir=work_dir,
    )
    assert embedder_second.passage_batch_calls == 0

    # Reproducibility metadata + secret non-leakage in JSON and Markdown reports.
    assert report.config.mode == "offline"
    assert report.config.dataset_version == "1.0.0"
    assert report.config.top_k == 5
    assert report.config.chunk_size == settings.chunk_size
    assert report.config.chunk_overlap == settings.chunk_overlap
    assert report.config.timestamp_utc

    json_path = write_json_report(report, tmp_path / "report.json")
    raw_json = json_path.read_text(encoding="utf-8")
    parsed_json = json.loads(raw_json)
    markdown = format_markdown_report(report)

    assert parsed_json["config"]["mode"] == "offline"
    assert parsed_json["overall"]["total_queries"] == 16
    assert "### Run Configuration" in markdown
    assert "| arabic |" in markdown
    assert "| english |" in markdown
    assert "| cross_lingual |" in markdown
    assert "| unanswerable |" in markdown
    assert "| **overall** |" in markdown
    assert secret_key not in raw_json
    assert secret_key not in markdown


def test_live_mode_requires_configured_api_key_without_leaking_env() -> None:
    """Live mode without GEMINI_API_KEY must raise a clean configuration error."""
    settings = Settings(_env_file=None, app_env="test", gemini_api_key=None)
    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY"):
        run_evaluation(
            dataset_path=DEFAULT_DATASET_PATH,
            mode="live",
            settings=settings,
        )


def test_async_evaluation_wrapper_and_cli_script_offline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both `run_evaluation_async` and `scripts/run_eval.py --mode offline` succeed cleanly."""
    async_report = asyncio.run(
        run_evaluation_async(
            dataset_path=DEFAULT_DATASET_PATH,
            mode="offline",
            work_dir=tmp_path / "async_store",
        )
    )
    assert async_report.overall.total_queries == 16
    assert async_report.overall.abstention_accuracy == pytest.approx(1.0)

    cli = _load_cli_module()
    output_file = tmp_path / "cli_report.json"
    exit_code = cli.main(
        [
            "--mode",
            "offline",
            "--dataset",
            str(DEFAULT_DATASET_PATH),
            "--output",
            str(output_file),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert output_file.is_file()
    saved = json.loads(output_file.read_text(encoding="utf-8"))
    assert saved["config"]["mode"] == "offline"
    assert saved["overall"]["total_queries"] == 16
    assert "## Bilingual RAG Evaluation Summary" in captured.out
    assert "| cross_lingual |" in captured.out
    assert captured.err == ""
