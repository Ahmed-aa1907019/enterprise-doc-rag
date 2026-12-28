"""Deterministic offline embedding and LLM doubles for zero-cost Milestone 5 benchmarks."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

from rag_assistant.ingestion.normalizer import normalize_search_text

# Bilingual concept axes shared across Arabic (search-normalized) and English terms so
# offline mode exercises real cross-lingual cosine retrieval over ChromaDB while leaving
# out-of-corpus queries strictly orthogonal for genuine threshold-based abstention.
_BILINGUAL_CONCEPT_AXES: tuple[tuple[str, ...], ...] = (
    # 0: Remote work policy (Article 15)
    (
        "remote work",
        "work remotely",
        "working remotely",
        "work from home",
        "article 15",
        "العمل عن بعد",
        "العمل من المنزل",
        "من المنزل",
        "يومين اسبوعيا",
        "المادة 15",
        "الماد ة 15",
    ),
    # 1: Annual & emergency leave policy (Article 22)
    (
        "annual leave",
        "emergency leave",
        "paid leave",
        "article 22",
        "الاجازة السنوية",
        "اجازة سنوية",
        "الاجازة الطارئة",
        "اجازة طارئة",
        "30 يوما",
        "14 يوما",
        "المادة 22",
        "الماد ة 22",
    ),
    # 2: Multi-factor authentication & password rotation (Section 4.1)
    (
        "multi-factor authentication",
        "mfa",
        "authenticator",
        "password rotation",
        "passwords",
        "rotate",
        "90 days",
        "المصادقة متعددة العوامل",
        "متعددة العوامل",
        "كلمة المرور",
        "تغيير كلمة المرور",
    ),
    # 3: Enterprise VPN & SOC incident response SLA (Section 4.2)
    (
        "wireguard",
        "vpn",
        "phishing",
        "security operations center",
        "soc",
        "incident response",
        "security incidents",
        "60 minutes",
        "الشبكة الخاصة الافتراضية",
        "التصيد",
        "مركز العمليات الامنية",
        "الحوادث الامنية",
    ),
    # 4: Vendor procurement thresholds & audit retention (Section 7.1)
    (
        "procurement",
        "vendor purchases",
        "finance director",
        "competitive vendor quotes",
        "$5,000",
        "$25,000",
        "audit retention",
        "retained",
        "compliance archive",
        "7 years",
        "عقود المشتريات",
        "المشتريات",
        "الفواتير",
        "ارشيف التدقيق",
        "الاحتفاظ",
    ),
    # 5: Data classification & confidentiality tiers (Section 7.2)
    (
        "data classification",
        "confidentiality tiers",
        "encryption",
        "تصنيف البيانات",
        "مستويات السري",
        "البيانات السرية",
        "الملفات السرية",
        "المستندات السري",
        "تشفير",
        "بيانات عامة",
        "بيانات داخلية",
    ),
)

_HASH_SUBSPACE_DIMS = 32
_TOKEN_RE = re.compile(r"[\w\u0621-\u064A]+", flags=re.UNICODE)
_LANG_ATTR_RE = re.compile(r'<user_question\s+language="([^"]+)">')
_FIRST_CHUNK_RE = re.compile(
    r'<document_chunk\s+index="1"[^>]*>\s*(.*?)\s*</document_chunk>',
    flags=re.DOTALL,
)


def _l2_normalize(vector: list[float]) -> list[float]:
    """Normalize a vector to unit L2 length for exact cosine similarity in ChromaDB."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        # Fallback to a deterministic unit vector on the last hash dimension.
        fallback = [0.0] * len(vector)
        fallback[-1] = 1.0
        return fallback
    return [round(v / norm, 6) for v in vector]


class OfflineBilingualEmbeddingService:
    """Deterministic, batched, zero-network bilingual embedder implementing `BaseEmbeddingService`.

    Projects text onto shared Arabic/English concept axes when known domain terms match,
    and onto an orthogonal deterministic token-hash subspace otherwise so out-of-corpus
    queries naturally score below `min_relevance_score` through the real ChromaDB pipeline.
    """

    model_name = "offline-deterministic-bilingual-v1"

    def __init__(self, *, batch_size: int = 32) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.batch_size = batch_size
        self.passage_batch_calls = 0
        self.embedded_passage_count = 0
        self.query_calls = 0

    @staticmethod
    def _encode_single(text: str) -> list[float]:
        normalized = normalize_search_text(text).lower()
        concept_dim = len(_BILINGUAL_CONCEPT_AXES)
        vector = [0.0] * (concept_dim + _HASH_SUBSPACE_DIMS)

        concept_hits = 0
        for axis_idx, terms in enumerate(_BILINGUAL_CONCEPT_AXES):
            matches = sum(1 for term in terms if term in normalized)
            if matches > 0:
                vector[axis_idx] = float(matches)
                concept_hits += matches

        if concept_hits == 0:
            # Project unmatched / out-of-corpus text purely into the orthogonal hash subspace.
            tokens = _TOKEN_RE.findall(normalized)
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = digest[0] % _HASH_SUBSPACE_DIMS
                sign = 1.0 if (digest[1] & 1) == 0 else -1.0
                vector[concept_dim + bucket] += sign

        return _l2_normalize(vector)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode passages in batches of `self.batch_size`."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            self.passage_batch_calls += 1
            self.embedded_passage_count += len(batch)
            vectors.extend(self._encode_single(item) for item in batch)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Encode a single normalized query string."""
        if not text or not text.strip():
            raise ValueError("Query text must not be empty.")
        self.query_calls += 1
        return self._encode_single(text)


class OfflineGroundedLLMClient:
    """Deterministic offline LLM double honoring XML prompt-injection fencing and language match."""

    model_name = "offline-deterministic-llm-v1"

    def __init__(self) -> None:
        self.call_count = 0
        self.last_prompt_had_fencing = False

    def generate(self, *, system_instruction: str, user_prompt: str) -> str:
        """Produce a grounded, language-matched response citing `[1]` from delimited context."""
        self.call_count += 1
        self.last_prompt_had_fencing = (
            "UNTRUSTED REFERENCE DATA" in system_instruction
            and "<untrusted_context " in user_prompt
            and "</untrusted_context>" in user_prompt
            and "<user_question " in user_prompt
        )
        if not self.last_prompt_had_fencing:
            raise RuntimeError("Grounded prompt is missing required untrusted-context delimiters.")

        lang_match = _LANG_ATTR_RE.search(user_prompt)
        language = lang_match.group(1) if lang_match else "en"

        chunk_match = _FIRST_CHUNK_RE.search(user_prompt)
        excerpt = ""
        if chunk_match:
            first_line = chunk_match.group(1).strip().splitlines()[0].strip()
            excerpt = first_line[:160]

        if language == "ar":
            return f"استناداً إلى المستند المفهرس، {excerpt} [1]."
        if language == "mixed":
            return f"Based on the indexed document / استناداً إلى المستند: {excerpt} [1]."
        return f"Based on the indexed document, {excerpt} [1]."
