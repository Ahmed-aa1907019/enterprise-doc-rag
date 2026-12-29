"""End-to-end bilingual RAG evaluation runner and Markdown/JSON report formatter."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import logging
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from rag_assistant.config import Settings
from rag_assistant.evaluation.dataset import load_eval_corpus, load_eval_dataset
from rag_assistant.evaluation.metrics import (
    aggregate_slice_metrics,
    check_citation_grounding,
    compute_hit_rate_at_k,
    compute_mrr,
    compute_recall_at_k,
    evaluate_abstention,
    expected_source_pages,
    retrieved_source_pages,
)
from rag_assistant.evaluation.offline_models import (
    OfflineBilingualEmbeddingService,
    OfflineGroundedLLMClient,
)
from rag_assistant.evaluation.schemas import (
    EVAL_SLICES,
    EvalMode,
    EvalReport,
    EvalSlice,
    QueryEvalResult,
    RetrievedSourceRef,
    RunConfigMetadata,
    SliceMetrics,
)
from rag_assistant.ingestion.chunker import BilingualTextChunker
from rag_assistant.ingestion.pdf_parser import PyMuPDFParser
from rag_assistant.schemas.documents import DocumentRecord, LanguageCode, TextChunk
from rag_assistant.schemas.query import RetrievalResult
from rag_assistant.services.embeddings import BaseEmbeddingService, MultilingualEmbeddingService
from rag_assistant.services.ingestion import (
    sanitize_filename,
    validate_pdf_mime_type,
    validate_pdf_payload,
)
from rag_assistant.services.rag import (
    BaseLLMClient,
    GeminiLLMClient,
    LLMConfigurationError,
    RAGService,
)
from rag_assistant.services.retrieval import RetrievalService
from rag_assistant.services.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


class _RecordingRetrievalService:
    """Thin wrapper around `RetrievalService` recording results without duplicate vector queries."""

    def __init__(self, inner: RetrievalService) -> None:
        self._inner = inner
        self._recorded: dict[tuple[str, int], RetrievalResult] = {}

    def normalize_and_validate_query(
        self,
        query: str,
        *,
        top_k: int | None = None,
    ) -> tuple[str, str, LanguageCode, int]:
        return self._inner.normalize_and_validate_query(query, top_k=top_k)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        min_score: float | None = None,
        doc_id: str | None = None,
    ) -> RetrievalResult:
        result = self._inner.retrieve(query, top_k=top_k, min_score=min_score, doc_id=doc_id)
        self._recorded[(result.normalized_query, result.top_k)] = result
        return result

    def get_recorded(self, normalized_query: str, top_k: int) -> RetrievalResult | None:
        return self._recorded.get((normalized_query, top_k))


def _index_corpus_batched(
    *,
    corpus_files: Sequence[tuple[str, bytes]],
    parser: PyMuPDFParser,
    chunker: BilingualTextChunker,
    embedding_service: BaseEmbeddingService,
    vector_store: ChromaVectorStore,
    max_upload_bytes: int,
    max_upload_mb: int,
) -> tuple[int, int, int]:
    """Parse, deduplicate, and index corpus PDFs using batched embeddings across all new chunks."""
    pending_docs: list[tuple[DocumentRecord, list[TextChunk]]] = []
    all_new_chunks: list[TextChunk] = []

    total_docs = 0
    total_pages = 0
    total_chunks = 0

    for filename, file_bytes in corpus_files:
        validate_pdf_mime_type("application/pdf")
        safe_name = sanitize_filename(filename)
        validate_pdf_payload(
            file_bytes,
            max_upload_bytes=max_upload_bytes,
            max_upload_mb=max_upload_mb,
        )

        doc_hash = hashlib.sha256(file_bytes).hexdigest()
        existing = vector_store.get_document_by_hash(doc_hash)
        if existing is not None:
            total_docs += 1
            total_pages += existing.page_count
            total_chunks += existing.chunk_count
            continue

        parsed = parser.parse(file_bytes=file_bytes, filename=safe_name)
        doc_id = f"doc_{doc_hash[:16]}"
        chunks = chunker.chunk_pages(
            pages=parsed.pages,
            doc_id=doc_id,
            filename=safe_name,
        )
        document = DocumentRecord(
            doc_id=doc_id,
            filename=safe_name,
            sha256=doc_hash,
            page_count=parsed.page_count,
            chunk_count=len(chunks),
            languages=parsed.languages,
            warnings=parsed.warnings,
            uploaded_at=datetime.now(UTC),
        )
        total_docs += 1
        total_pages += document.page_count
        total_chunks += document.chunk_count

        if chunks:
            pending_docs.append((document, chunks))
            all_new_chunks.extend(chunks)

    if all_new_chunks:
        # Batch all corpus chunk embeddings together instead of embedding one chunk/doc at a time.
        search_texts = [chunk.search_text for chunk in all_new_chunks]
        all_embeddings = embedding_service.embed_passages(search_texts)

        offset = 0
        for document, chunks in pending_docs:
            count = len(chunks)
            doc_embeddings = all_embeddings[offset : offset + count]
            offset += count
            vector_store.upsert_chunks(
                chunks=chunks,
                embeddings=doc_embeddings,
                document=document,
            )

    return total_docs, total_pages, total_chunks


def _resolve_models(
    *,
    mode: EvalMode,
    settings: Settings,
    embedding_service: BaseEmbeddingService | None,
    llm_client: BaseLLMClient | None,
) -> tuple[BaseEmbeddingService, BaseLLMClient, str, str]:
    """Instantiate or reuse offline/live embedding and LLM services safely without secret leaks."""
    if mode == "offline":
        active_embedder: BaseEmbeddingService = (
            embedding_service
            if embedding_service is not None
            else OfflineBilingualEmbeddingService(batch_size=settings.embedding_batch_size)
        )
        active_llm: BaseLLMClient = (
            llm_client if llm_client is not None else OfflineGroundedLLMClient()
        )
        embed_label = str(getattr(active_embedder, "model_name", type(active_embedder).__name__))
        llm_label = str(getattr(active_llm, "model_name", type(active_llm).__name__))
        return active_embedder, active_llm, embed_label, llm_label

    if llm_client is None and not settings.has_gemini_api_key:
        raise LLMConfigurationError(
            "Live evaluation mode requires GEMINI_API_KEY to be configured."
        )

    active_embedder = (
        embedding_service
        if embedding_service is not None
        else MultilingualEmbeddingService.from_settings(settings)
    )
    active_llm = llm_client if llm_client is not None else GeminiLLMClient.from_settings(settings)
    embed_label = str(getattr(active_embedder, "model_name", settings.embedding_model))
    llm_label = str(getattr(active_llm, "model_name", settings.gemini_model))
    return active_embedder, active_llm, embed_label, llm_label


def run_evaluation(
    *,
    dataset_path: Path | str = Path("eval/dataset.json"),
    mode: EvalMode = "offline",
    settings: Settings | None = None,
    top_k: int | None = None,
    min_relevance_score: float | None = None,
    embedding_service: BaseEmbeddingService | None = None,
    llm_client: BaseLLMClient | None = None,
    work_dir: Path | None = None,
) -> EvalReport:
    """Execute the Milestone 5 bilingual evaluation pipeline and return a structured report."""
    active_settings = (
        settings
        if settings is not None
        else (Settings(_env_file=None) if mode == "offline" else Settings())
    )
    effective_top_k = active_settings.default_top_k if top_k is None else top_k
    if effective_top_k < 1 or effective_top_k > active_settings.max_top_k:
        raise ValueError(f"top_k must be between 1 and {active_settings.max_top_k}.")

    effective_min_score = (
        active_settings.min_relevance_score if min_relevance_score is None else min_relevance_score
    )
    if not (0.0 <= effective_min_score <= 1.0):
        raise ValueError("min_relevance_score must be between 0.0 and 1.0.")

    dataset_file = Path(dataset_path)
    dataset = load_eval_dataset(dataset_file)
    corpus_files = load_eval_corpus(
        dataset_file,
        dataset,
        max_upload_bytes=active_settings.max_upload_bytes,
        max_upload_mb=active_settings.max_upload_mb,
    )

    active_embedder, active_llm, embed_label, llm_label = _resolve_models(
        mode=mode,
        settings=active_settings,
        embedding_service=embedding_service,
        llm_client=llm_client,
    )

    temp_dir_ctx = (
        tempfile.TemporaryDirectory(prefix="rag_eval_", ignore_cleanup_errors=True)
        if work_dir is None
        else None
    )
    try:
        persist_root = Path(temp_dir_ctx.name) if temp_dir_ctx is not None else Path(work_dir)  # type: ignore[arg-type]
        vector_store = ChromaVectorStore(
            persist_dir=persist_root / "chroma",
            collection_name="eval_bilingual_docs",
        )
        try:
            parser = PyMuPDFParser(min_chars_per_page=active_settings.min_chars_per_page)
            chunker = BilingualTextChunker(
                chunk_size=active_settings.chunk_size,
                chunk_overlap=active_settings.chunk_overlap,
            )

            corpus_docs, corpus_pages, corpus_chunks = _index_corpus_batched(
                corpus_files=corpus_files,
                parser=parser,
                chunker=chunker,
                embedding_service=active_embedder,
                vector_store=vector_store,
                max_upload_bytes=active_settings.max_upload_bytes,
                max_upload_mb=active_settings.max_upload_mb,
            )

            base_retrieval = RetrievalService(
                embedding_service=active_embedder,
                vector_store=vector_store,
                default_top_k=effective_top_k,
                max_top_k=active_settings.max_top_k,
                min_relevance_score=effective_min_score,
                max_query_length=active_settings.max_query_length,
            )
            recording_retrieval = _RecordingRetrievalService(base_retrieval)
            rag_service = RAGService(
                retrieval_service=recording_retrieval,  # type: ignore[arg-type]
                llm_client=active_llm,
                cache_size=active_settings.query_cache_size,
                enable_llm_verification=(mode == "live"),
            )

            query_results: list[QueryEvalResult] = []
            for item in dataset.queries:
                _, normalized_query, _, query_k = recording_retrieval.normalize_and_validate_query(
                    item.query,
                    top_k=effective_top_k,
                )

                started = time.perf_counter()
                response = rag_service.answer_query(item.query, top_k=effective_top_k)
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

                retrieval = recording_retrieval.get_recorded(normalized_query, query_k)
                retrieved_chunks = retrieval.chunks if retrieval is not None else []

                retrieved_refs = [
                    RetrievedSourceRef(
                        chunk_id=chunk.chunk_id,
                        source_filename=chunk.source_filename,
                        page=chunk.page,
                        score=chunk.score,
                    )
                    for chunk in retrieved_chunks
                ]
                top_score = retrieved_chunks[0].score if retrieved_chunks else None

                if item.expect_abstention:
                    hit_rate: float | None = None
                    recall: float | None = None
                    mrr: float | None = None
                else:
                    expected_keys = expected_source_pages(item.expected_sources)
                    retrieved_keys = retrieved_source_pages(retrieved_chunks, k=effective_top_k)
                    hit_rate = round(
                        compute_hit_rate_at_k(retrieved_keys, expected_keys, k=effective_top_k),
                        4,
                    )
                    recall = round(
                        compute_recall_at_k(retrieved_keys, expected_keys, k=effective_top_k),
                        4,
                    )
                    mrr = round(
                        compute_mrr(retrieved_keys, expected_keys, k=effective_top_k),
                        4,
                    )

                grounding = check_citation_grounding(
                    response.citations,
                    retrieved_chunks,
                    require_citations=(not item.expect_abstention and response.grounded),
                )
                abstention = evaluate_abstention(
                    response,
                    expected_abstention=item.expect_abstention,
                )

                query_results.append(
                    QueryEvalResult(
                        query_id=item.id,
                        slice=item.slice,
                        query=item.query,
                        query_language=item.query_language,
                        expected_sources=item.expected_sources,
                        expect_abstention=item.expect_abstention,
                        retrieved_sources=retrieved_refs,
                        top_score=top_score,
                        hit_rate_at_k=hit_rate,
                        recall_at_k=recall,
                        mrr=mrr,
                        citation_grounding=grounding,
                        abstention=abstention,
                        response_grounded=response.grounded,
                        response_language=response.language,
                        citation_count=len(response.citations),
                        latency_ms=elapsed_ms,
                    )
                )

            slices: dict[EvalSlice, SliceMetrics] = {}
            for slice_name in EVAL_SLICES:
                slice_items = [r for r in query_results if r.slice == slice_name]
                slices[slice_name] = aggregate_slice_metrics(
                    slice_items,
                    slice_name=slice_name,
                )

            overall = aggregate_slice_metrics(query_results, slice_name="overall")
            config_meta = RunConfigMetadata(
                mode=mode,
                dataset_version=dataset.version,
                dataset_path=dataset_file.name,
                embedding_model=embed_label,
                llm_model=llm_label,
                top_k=effective_top_k,
                min_relevance_score=effective_min_score,
                chunk_size=active_settings.chunk_size,
                chunk_overlap=active_settings.chunk_overlap,
                embedding_batch_size=active_settings.embedding_batch_size,
                corpus_document_count=corpus_docs,
                corpus_page_count=corpus_pages,
                corpus_chunk_count=corpus_chunks,
                timestamp_utc=datetime.now(UTC).isoformat(),
            )

            logger.info(
                "Completed %s evaluation (%d queries, corpus=%d docs/%d chunks).",
                mode,
                len(query_results),
                corpus_docs,
                corpus_chunks,
            )

            return EvalReport(
                config=config_meta,
                overall=overall,
                slices=slices,
                results=query_results,
            )
        finally:
            vector_store.close()
            gc.collect()
    finally:
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()


async def run_evaluation_async(
    *,
    dataset_path: Path | str = Path("eval/dataset.json"),
    mode: EvalMode = "offline",
    settings: Settings | None = None,
    top_k: int | None = None,
    min_relevance_score: float | None = None,
    embedding_service: BaseEmbeddingService | None = None,
    llm_client: BaseLLMClient | None = None,
    work_dir: Path | None = None,
) -> EvalReport:
    """Async-friendly wrapper running the CPU/IO-bound evaluation off the event loop."""
    return await asyncio.to_thread(
        run_evaluation,
        dataset_path=dataset_path,
        mode=mode,
        settings=settings,
        top_k=top_k,
        min_relevance_score=min_relevance_score,
        embedding_service=embedding_service,
        llm_client=llm_client,
        work_dir=work_dir,
    )


def _fmt_score(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def _fmt_pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100.0:.1f}%"


def format_markdown_report(report: EvalReport) -> str:
    """Render an `EvalReport` as a README-ready Markdown summary with run configuration."""
    cfg = report.config
    k = cfg.top_k
    lines = [
        "## Bilingual RAG Evaluation Summary",
        "",
        "### Run Configuration",
        "",
        "| Parameter | Value |",
        "| --- | --- |",
        f"| Mode | `{cfg.mode}` |",
        f"| Dataset Version | `{cfg.dataset_version}` (`{cfg.dataset_path}`) |",
        f"| Embedding Model | `{cfg.embedding_model}` |",
        f"| LLM Model | `{cfg.llm_model}` |",
        (
            f"| Top-k / Min Score | `top_k={cfg.top_k}`, "
            f"`min_relevance_score={cfg.min_relevance_score:.2f}` |"
        ),
        f"| Chunking | `chunk_size={cfg.chunk_size}`, `chunk_overlap={cfg.chunk_overlap}` |",
        f"| Embedding Batch Size | `{cfg.embedding_batch_size}` |",
        (
            f"| Corpus Size | `{cfg.corpus_document_count}` docs, "
            f"`{cfg.corpus_page_count}` pages, `{cfg.corpus_chunk_count}` chunks |"
        ),
        f"| Timestamp (UTC) | `{cfg.timestamp_utc}` |",
        "",
        "### Benchmark Metrics by Slice",
        "",
        (
            f"| Slice | Queries | Hit Rate@{k} | Recall@{k} | MRR | "
            "Citation Grounding | Raw Display | Abstention Acc | Avg Latency (ms) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    ordered_rows: list[tuple[str, SliceMetrics]] = [
        (slice_name, report.slices[slice_name]) for slice_name in EVAL_SLICES
    ]
    ordered_rows.append(("**overall**", report.overall))

    for label, metrics in ordered_rows:
        lines.append(
            f"| {label} | {metrics.total_queries} | "
            f"{_fmt_score(metrics.hit_rate_at_k)} | "
            f"{_fmt_score(metrics.recall_at_k)} | "
            f"{_fmt_score(metrics.mrr)} | "
            f"{_fmt_pct(metrics.citation_grounding_rate)} | "
            f"{_fmt_pct(metrics.raw_display_preservation_rate)} | "
            f"{_fmt_pct(metrics.abstention_accuracy)} | "
            f"{metrics.avg_latency_ms:.2f} |"
        )

    return "\n".join(lines)


def write_json_report(report: EvalReport, output_path: Path | str) -> Path:
    """Persist a structured UTF-8 JSON evaluation report using a file context manager."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
    with target.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.write("\n")
    return target
