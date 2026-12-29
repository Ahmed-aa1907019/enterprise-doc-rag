"""Typed application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application settings with validation."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="Bilingual RAG Document Assistant")
    app_env: Literal["development", "staging", "production", "test"] = Field(default="development")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(default="INFO")

    # LLM Provider
    gemini_api_key: str | None = Field(default=None, repr=False)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    # Embeddings
    embedding_model: str = Field(default="intfloat/multilingual-e5-small")
    embedding_batch_size: int = Field(default=32, ge=1, le=256)

    # Storage
    upload_dir: Path = Field(default=Path("data/uploads"))
    chroma_persist_dir: Path = Field(default=Path("data/chroma"))
    chroma_collection_name: str = Field(default="enterprise_docs", min_length=1)

    # PDF Ingestion & Chunking
    max_upload_mb: int = Field(default=25, ge=1, le=200)
    max_pdf_pages: int = Field(default=1000, ge=1, le=5000)
    max_extracted_chars: int = Field(default=5_000_000, ge=10_000, le=50_000_000)
    min_chars_per_page: int = Field(default=20, ge=0, le=500)
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)

    # Retrieval & Grounding
    default_top_k: int = Field(default=5, ge=1, le=50)
    max_top_k: int = Field(default=20, ge=1, le=50)
    min_relevance_score: float = Field(default=0.72, ge=0.0, le=1.0)
    max_query_length: int = Field(default=2000, ge=50, le=10000)
    query_cache_size: int = Field(default=128, ge=0, le=4096)
    rate_limit_per_minute: int = Field(default=60, ge=0, le=10_000)

    @model_validator(mode="after")
    def validate_chunking_bounds(self) -> Settings:
        """Ensure chunk overlap and top-k bounds are internally consistent."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})."
            )
        if self.default_top_k > self.max_top_k:
            raise ValueError(
                f"default_top_k ({self.default_top_k}) must not exceed "
                f"max_top_k ({self.max_top_k})."
            )
        return self

    @property
    def max_upload_bytes(self) -> int:
        """Maximum accepted PDF upload size in bytes."""
        return self.max_upload_mb * 1024 * 1024

    @property
    def has_gemini_api_key(self) -> bool:
        """Whether a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    def ensure_directories(self) -> None:
        """Create local runtime directories if they do not yet exist."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance for production runtime."""
    return Settings()
