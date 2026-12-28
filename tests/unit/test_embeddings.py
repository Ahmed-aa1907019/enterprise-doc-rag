"""Unit tests for the batched multilingual embedding service."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from rag_assistant.config import Settings
from rag_assistant.services.embeddings import MultilingualEmbeddingService


class FakeSentenceTransformer:
    """Offline test double recording batch sizes and inputs passed to `encode`."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []
        self.kwargs_history: list[dict[str, object]] = []

    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        batch = list(sentences)
        self.calls.append(batch)
        self.kwargs_history.append(
            {
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
                "show_progress_bar": show_progress_bar,
            }
        )
        return [
            [float(len(text)), float(idx + 1), 0.5, 1.0][: self.dim]
            for idx, text in enumerate(batch)
        ]


def test_embed_passages_batches_requests_and_applies_e5_prefix() -> None:
    """Passages should be embedded in batches of `batch_size` with E5 prefixes."""
    fake_model = FakeSentenceTransformer(dim=4)
    service = MultilingualEmbeddingService(
        model_name="intfloat/multilingual-e5-small",
        batch_size=3,
        model=fake_model,
    )

    texts = [
        "سياسة العمل عن بعد للموظفين",
        "Remote work policy for employees",
        "المادة 15: الاجازة السنوية",
        "Annual leave entitlement is 30 days",
        "شروط امن المعلومات",
        "Information security standards",
        "passage: already prefixed text",
    ]
    vectors = service.embed_passages(texts)

    assert len(vectors) == 7
    assert all(len(vec) == 4 for vec in vectors)
    assert all(isinstance(val, float) for vec in vectors for val in vec)

    # 7 chunks with batch_size=3 -> exactly 3 batched calls (3, 3, 1), never 7 single calls.
    assert [len(batch) for batch in fake_model.calls] == [3, 3, 1]
    assert fake_model.calls[0][0] == "passage: سياسة العمل عن بعد للموظفين"
    assert fake_model.calls[0][1] == "passage: Remote work policy for employees"
    assert fake_model.calls[2][0] == "passage: already prefixed text"
    assert all(kw["show_progress_bar"] is False for kw in fake_model.kwargs_history)
    assert all(kw["normalize_embeddings"] is True for kw in fake_model.kwargs_history)


def test_embed_query_applies_e5_query_prefix_and_rejects_empty() -> None:
    """E5 queries should receive the `query: ` prefix and reject blank inputs."""
    fake_model = FakeSentenceTransformer(dim=4)
    service = MultilingualEmbeddingService(
        model_name="intfloat/multilingual-e5-small",
        batch_size=8,
        model=fake_model,
    )

    vector = service.embed_query("ما هي شروط الاجازة السنوية؟")
    assert len(vector) == 4
    assert fake_model.calls == [["query: ما هي شروط الاجازة السنوية؟"]]

    with pytest.raises(ValueError, match="must not be empty"):
        service.embed_query("   ")


def test_non_e5_model_does_not_add_prefixes() -> None:
    """Non-E5 models should receive clean text without E5 prefixes."""
    fake_model = FakeSentenceTransformer(dim=3)
    service = MultilingualEmbeddingService(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        batch_size=2,
        model=fake_model,
    )

    service.embed_passages(["  مرحبا بكم  ", "Hello world"])
    service.embed_query("بحث عن السياسة")

    assert fake_model.calls == [["مرحبا بكم", "Hello world"], ["بحث عن السياسة"]]


def test_embed_passages_empty_input_skips_model_call() -> None:
    """Empty passage list should return immediately without calling the encoder."""
    fake_model = FakeSentenceTransformer()
    service = MultilingualEmbeddingService(model=fake_model)

    assert service.embed_passages([]) == []
    assert fake_model.calls == []


def test_from_settings_reads_model_name_and_batch_size() -> None:
    """`from_settings` should wire `embedding_model` and `embedding_batch_size` from Settings."""
    settings = Settings(
        _env_file=None,
        embedding_model="intfloat/multilingual-e5-base",
        embedding_batch_size=16,
    )
    fake_model = FakeSentenceTransformer()
    service = MultilingualEmbeddingService.from_settings(settings, model=fake_model)

    assert service.model_name == "intfloat/multilingual-e5-base"
    assert service.batch_size == 16
