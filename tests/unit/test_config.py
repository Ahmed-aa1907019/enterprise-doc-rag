"""Unit tests for typed configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_assistant.config import Settings


def test_default_settings_values() -> None:
    """Settings should initialize cleanly with safe defaults even without `.env`."""
    settings = Settings(_env_file=None)

    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.embedding_model == "intfloat/multilingual-e5-small"
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 150
    assert settings.max_upload_bytes == 25 * 1024 * 1024
    assert settings.max_pdf_pages == 1000
    assert settings.max_extracted_chars == 5_000_000
    assert settings.default_top_k == 5
    assert settings.max_top_k == 20
    assert settings.max_query_length == 2000
    assert settings.query_cache_size == 128
    assert settings.has_gemini_api_key is False


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    """Overlap equal to or larger than chunk_size should raise a validation error."""
    with pytest.raises(ValidationError, match="chunk_overlap"):
        Settings(_env_file=None, chunk_size=500, chunk_overlap=500)


def test_default_top_k_cannot_exceed_max_top_k() -> None:
    """default_top_k greater than max_top_k should raise a validation error."""
    with pytest.raises(ValidationError, match="default_top_k"):
        Settings(_env_file=None, default_top_k=10, max_top_k=5)


def test_has_gemini_api_key_strips_whitespace() -> None:
    """Whitespace-only API keys should count as unconfigured and never appear in repr()."""
    assert Settings(_env_file=None, gemini_api_key="   ").has_gemini_api_key is False
    configured = Settings(_env_file=None, gemini_api_key="test-secret-key-xyz")
    assert configured.has_gemini_api_key is True
    assert "test-secret-key-xyz" not in repr(configured)


def test_ensure_directories_creates_storage_paths(tmp_path: Path) -> None:
    """ensure_directories should create both upload and chroma directories."""
    upload_dir = tmp_path / "uploads"
    chroma_dir = tmp_path / "chroma"
    settings = Settings(
        _env_file=None,
        upload_dir=upload_dir,
        chroma_persist_dir=chroma_dir,
    )

    assert not upload_dir.exists()
    assert not chroma_dir.exists()

    settings.ensure_directories()

    assert upload_dir.is_dir()
    assert chroma_dir.is_dir()
