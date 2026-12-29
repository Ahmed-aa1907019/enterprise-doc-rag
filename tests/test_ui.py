"""Fast offline tests for the Milestone 6 bilingual Arabic/English demo web UI."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_assistant.config import Settings
from rag_assistant.main import STATIC_DIR, create_app


class _FakeEmbedder:
    """Minimal deterministic offline embedder for API compatibility checks."""

    @staticmethod
    def _encode(text: str) -> list[float]:
        lowered = text.lower()
        if any(tok in lowered for tok in ("15", "العمل", "من المنزل", "remote")):
            return [1.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class _FakeLLMClient:
    """Minimal deterministic offline LLM client for grounded answer checks."""

    def generate(self, *, system_instruction: str, user_prompt: str) -> str:
        if 'language="ar"' in user_prompt:
            return "تسمح السياسة بالعمل عن بعد يومين أسبوعياً [1]."
        return "Remote work is permitted two days per week [1]."


def _build_test_app(tmp_path: Path, *, gemini_api_key: str | None = "secret-ui-test-key"):
    settings = Settings(
        _env_file=None,
        app_env="test",
        gemini_api_key=gemini_api_key,
        upload_dir=tmp_path / "uploads",
        chroma_persist_dir=tmp_path / "chroma",
        chroma_collection_name="test_ui_docs",
    )
    return create_app(
        settings=settings,
        embedding_service=_FakeEmbedder(),
        llm_client=_FakeLLMClient(),
    )


def test_root_serves_bilingual_ui_html(tmp_path: Path) -> None:
    """GET / returns 200 text/html with RTL/LTR controls, dir='auto', and bounded inputs."""
    app = _build_test_app(tmp_path)

    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "default-src 'self'" in response.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]

    html = response.text
    assert 'lang="en"' in html
    assert 'dir="ltr"' in html
    assert "English (LTR)" in html
    assert "العربية (RTL)" in html
    assert 'dir="auto"' in html
    assert 'accept=".pdf,application/pdf"' in html
    assert 'id="top-k-select"' in html
    assert "/static/styles.css" in html
    assert "/static/app.js" in html
    assert "secret-ui-test-key" not in html


def test_static_css_and_js_assets_are_served(tmp_path: Path) -> None:
    """Static CSS and JS files are served with 200 OK and expected media types."""
    app = _build_test_app(tmp_path)

    with TestClient(app) as client:
        css_res = client.get("/static/styles.css")
        js_res = client.get("/static/app.js")

    assert css_res.status_code == 200
    assert "text/css" in css_res.headers["content-type"]
    assert "charset=utf-8" in css_res.headers["content-type"].lower()
    assert "margin-inline" in css_res.text
    assert "border-inline-start" in css_res.text
    assert "--font-sans: system-ui, -apple-system" in css_res.text
    assert '"Noto Sans Arabic"' in css_res.text
    assert "letter-spacing: normal;" in css_res.text

    assert js_res.status_code == 200
    assert "javascript" in js_res.headers["content-type"]
    assert "charset=utf-8" in js_res.headers["content-type"].lower()
    assert "/api/v1/ingest" in js_res.text
    assert "/api/v1/query" in js_res.text
    assert "document.documentElement.dir" in js_res.text
    assert "document.documentElement.lang" in js_res.text


@pytest.mark.parametrize(
    "forbidden_sink",
    [
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function",
    ],
)
def test_app_js_forbids_unsafe_dom_xss_sinks(forbidden_sink: str) -> None:
    """Static security audit: app.js must never use unsafe DOM injection sinks."""
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert forbidden_sink not in app_js


def test_app_js_uses_safe_dom_apis_and_inflight_locks() -> None:
    """app.js uses safe textContent/createElement rendering and disables duplicate submits."""
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    assert ".textContent =" in app_js
    assert "document.createElement(" in app_js
    assert 'setAttribute("dir", "auto")' in app_js
    assert "isIngesting" in app_js
    assert "isQuerying" in app_js
    assert ".disabled =" in app_js


def test_existing_health_docs_and_api_routes_remain_unaffected(
    tmp_path: Path,
    pdf_factory: Callable[[list[str]], bytes],
) -> None:
    """Mounting /static and GET / must not disrupt /api/v1/health, /docs, /openapi.json, or APIs."""
    app = _build_test_app(tmp_path)
    pdf_bytes = pdf_factory(
        [
            "المَادَّةُ ١٥: سياسة العمل عن بعد تسمح بالعمل من المنزل يومين أسبوعياً.",
        ]
    )

    with TestClient(app) as client:
        health_res = client.get("/api/v1/health")
        docs_res = client.get("/docs")
        openapi_res = client.get("/openapi.json")

        ingest_res = client.post(
            "/api/v1/ingest",
            files={"file": ("policy_ar.pdf", pdf_bytes, "application/pdf")},
        )
        query_res = client.post(
            "/api/v1/query",
            json={"query": "مَا هِيَ المَادَّةُ ١٥ للعمل من المنزل؟", "top_k": 3},
        )
        abstain_res = client.post(
            "/api/v1/query",
            json={"query": "What is the office parking policy?", "top_k": 3},
        )

    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"
    assert "secret-ui-test-key" not in health_res.text

    assert docs_res.status_code == 200
    assert "text/html" in docs_res.headers["content-type"]

    assert openapi_res.status_code == 200
    paths = openapi_res.json()["paths"]
    assert "/api/v1/health" in paths
    assert "/api/v1/ingest" in paths
    assert "/api/v1/query" in paths

    assert ingest_res.status_code == 200
    assert ingest_res.json()["is_duplicate"] is False
    assert ingest_res.json()["document"]["chunk_count"] >= 1

    assert query_res.status_code == 200
    query_data = query_res.json()
    assert query_data["grounded"] is True
    assert len(query_data["citations"]) == 1
    assert "أسبوعياً" in query_data["citations"][0]["snippet"]

    assert abstain_res.status_code == 200
    abstain_data = abstain_res.json()
    assert abstain_data["grounded"] is False
    assert abstain_data["citations"] == []
