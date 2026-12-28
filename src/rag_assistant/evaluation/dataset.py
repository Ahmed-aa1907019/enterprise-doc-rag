"""Secure loading and validation of versioned bilingual evaluation datasets and PDF corpora."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from rag_assistant.evaluation.schemas import EvalDataset
from rag_assistant.services.ingestion import (
    IngestionValidationError,
    sanitize_filename,
    validate_pdf_payload,
)

_MAX_DATASET_JSON_BYTES = 5 * 1024 * 1024  # 5 MB safety limit for dataset manifests.


class EvalDatasetError(ValueError):
    """Raised when an evaluation dataset manifest or corpus document fails validation."""


def _resolve_corpus_root(dataset_path: Path, dataset: EvalDataset) -> Path:
    """Resolve `dataset.corpus_dir` strictly inside the dataset manifest's directory."""
    manifest_dir = dataset_path.resolve().parent
    raw_corpus_dir = Path(dataset.corpus_dir)
    if raw_corpus_dir.is_absolute():
        raise EvalDatasetError("Dataset 'corpus_dir' must be a relative path.")

    corpus_root = (manifest_dir / raw_corpus_dir).resolve()
    if not corpus_root.is_relative_to(manifest_dir):
        raise EvalDatasetError("Dataset 'corpus_dir' must not escape the dataset directory.")
    if not corpus_root.is_dir():
        raise EvalDatasetError(f"Evaluation corpus directory does not exist: '{corpus_root.name}'.")
    return corpus_root


def load_eval_dataset(dataset_path: Path | str) -> EvalDataset:
    """Load and validate an evaluation dataset JSON manifest with path-safety guards."""
    path = Path(dataset_path)
    if not path.is_file():
        raise EvalDatasetError(f"Evaluation dataset file not found: '{path.name}'.")

    file_size = path.stat().st_size
    if file_size <= 0:
        raise EvalDatasetError("Evaluation dataset file is empty.")
    if file_size > _MAX_DATASET_JSON_BYTES:
        raise EvalDatasetError("Evaluation dataset file exceeds the 5 MB safety limit.")

    try:
        with path.open("r", encoding="utf-8") as handle:
            raw_data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise EvalDatasetError(f"Failed to read evaluation dataset JSON: {exc}") from None

    try:
        dataset = EvalDataset.model_validate(raw_data)
    except ValidationError as exc:
        raise EvalDatasetError(f"Invalid evaluation dataset schema: {exc}") from None

    # Validate every declared document filename against path traversal.
    for doc in dataset.documents:
        if sanitize_filename(doc.filename) != doc.filename:
            raise EvalDatasetError(
                f"Unsafe document filename in dataset manifest: '{doc.filename}'."
            )

    # Validate every expected_source filename against path traversal as well.
    for query in dataset.queries:
        for expected in query.expected_sources:
            if sanitize_filename(expected.filename) != expected.filename:
                raise EvalDatasetError(
                    f"Unsafe expected_sources filename in query '{query.id}': "
                    f"'{expected.filename}'."
                )

    return dataset


def load_eval_corpus(
    dataset_path: Path | str,
    dataset: EvalDataset,
    *,
    max_upload_bytes: int,
    max_upload_mb: int,
) -> list[tuple[str, bytes]]:
    """Securely load PDF corpus documents referenced by `dataset` using context managers."""
    path = Path(dataset_path)
    corpus_root = _resolve_corpus_root(path, dataset)

    documents: list[tuple[str, bytes]] = []
    seen_filenames: set[str] = set()

    for doc in dataset.documents:
        safe_name = sanitize_filename(doc.filename)
        if safe_name != doc.filename:
            raise EvalDatasetError(f"Unsafe corpus filename rejected: '{doc.filename}'.")
        if safe_name in seen_filenames:
            continue
        seen_filenames.add(safe_name)

        candidate_path = (corpus_root / safe_name).resolve()
        if not candidate_path.is_relative_to(corpus_root):
            raise EvalDatasetError(f"Corpus path traversal rejected for '{safe_name}'.")
        if not candidate_path.is_file():
            raise EvalDatasetError(f"Corpus document not found: '{safe_name}'.")

        size_bytes = candidate_path.stat().st_size
        if size_bytes > max_upload_bytes:
            raise EvalDatasetError(
                f"Corpus document '{safe_name}' exceeds max upload limit of {max_upload_mb} MB."
            )

        with candidate_path.open("rb") as handle:
            file_bytes = handle.read()

        try:
            validate_pdf_payload(
                file_bytes,
                max_upload_bytes=max_upload_bytes,
                max_upload_mb=max_upload_mb,
            )
        except IngestionValidationError as exc:
            raise EvalDatasetError(f"Invalid corpus PDF '{safe_name}': {exc}") from None

        documents.append((safe_name, file_bytes))

    return documents
