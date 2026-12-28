"""Multilingual (Arabic/English) embedding service with batching and lazy model loading."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from rag_assistant.config import Settings

logger = logging.getLogger(__name__)


@runtime_checkable
class BaseEmbeddingService(Protocol):
    """Contract implemented by embedding backends (e.g., local SentenceTransformer)."""

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate vector embeddings for a sequence of document passages."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Generate a vector embedding for a single search query."""
        ...


class MultilingualEmbeddingService:
    """Batched multilingual embedding service backed by `sentence-transformers`.

    The underlying model is imported and loaded lazily on first use so application
    startup, health checks, and offline unit tests stay fast. When configured with
    an E5 model (e.g., `intfloat/multilingual-e5-small`), asymmetric `"passage: "`
    and `"query: "` prefixes are applied automatically for optimal Arabic/English
    retrieval quality.
    """

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        model: Any | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self.model_name = model_name.strip()
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._model = model
        self._lock = threading.Lock()
        self._uses_e5_prefix = "e5" in self.model_name.lower()

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        model: Any | None = None,
    ) -> MultilingualEmbeddingService:
        """Create an embedding service configured from application `Settings`."""
        return cls(
            model_name=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            model=model,
        )

    def _get_model(self) -> Any:
        """Lazily load the SentenceTransformer model in a thread-safe manner."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is None:
                logger.info("Loading multilingual embedding model '%s'...", self.model_name)
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
                logger.info("Loaded multilingual embedding model '%s'.", self.model_name)
        return self._model

    def _format_text(self, text: str, prefix: str) -> str:
        """Apply E5 asymmetric prefix when appropriate without double-prefixing."""
        cleaned = text.strip()
        if not self._uses_e5_prefix:
            return cleaned
        if cleaned.lower().startswith(("passage:", "query:")):
            return cleaned
        return f"{prefix}: {cleaned}"

    @staticmethod
    def _to_float_vectors(encoded: Any) -> list[list[float]]:
        """Normalize numpy arrays or Python sequences into `list[list[float]]`."""
        raw = encoded.tolist() if hasattr(encoded, "tolist") else encoded
        return [[float(val) for val in vec] for vec in raw]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document passages in batches of `self.batch_size`."""
        if not texts:
            return []

        prepared = [self._format_text(text, prefix="passage") for text in texts]
        model = self._get_model()

        all_vectors: list[list[float]] = []
        for start in range(0, len(prepared), self.batch_size):
            batch = prepared[start : start + self.batch_size]
            encoded = model.encode(
                batch,
                batch_size=len(batch),
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=False,
            )
            all_vectors.extend(self._to_float_vectors(encoded))

        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        if not text or not text.strip():
            raise ValueError("Query text must not be empty.")

        prepared = [self._format_text(text, prefix="query")]
        model = self._get_model()
        encoded = model.encode(
            prepared,
            batch_size=1,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )
        vectors = self._to_float_vectors(encoded)
        return vectors[0]
