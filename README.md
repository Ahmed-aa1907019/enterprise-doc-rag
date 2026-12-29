# Enterprise Bilingual (Arabic/English) RAG Document Assistant

[![CI](https://github.com/Ahmed-aa1907019/enterprise-doc-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahmed-aa1907019/enterprise-doc-rag/actions/workflows/ci.yml)

**Ask questions about Arabic and English PDFs in either language and get grounded answers with exact page citations — or an honest "not found" instead of a guess.**

Upload Arabic, English, or mixed-language PDFs through the built-in web UI or REST API, then ask questions in Arabic or English (including cross-lingual queries: ask in English about an Arabic PDF, or in Arabic about an English PDF). Every grounded answer includes the source filename, page number, similarity score, and verbatim excerpt from the document. When no indexed passage meets the relevance threshold, the assistant refuses to fabricate an answer and clearly states in your language that the documents do not contain enough information.

**Who this is for:** Teams in HR, legal, compliance, operations, or internal IT that maintain policies and handbooks across Arabic and English and need verifiable, citation-backed Q&A rather than ungrounded chat responses.

**Example use case:** Upload an Arabic HR policy (`hr_remote_work_ar.pdf`) alongside an English IT security handbook (`security_access_en.pdf`). An employee can ask *"How many days per week can permanent employees work remotely under Article 15?"* or *"ما هي سياسة العمل عن بعد؟"* and immediately verify the answer against page 1 of `hr_remote_work_ar.pdf` with the exact Arabic quote intact.

---

## How It Works

1. **Upload a PDF (`POST /api/v1/ingest`):** The API validates the PDF MIME type, size limit, and `%PDF-` header, skips duplicate uploads via SHA-256 hashing, and extracts page-by-page text with PyMuPDF.
2. **Dual-track Arabic/English indexing:** Each chunk keeps two representations:
   - **Display text** preserves natural Arabic right-to-left orthography, diacritics (*tashkeel*), and Eastern Arabic-Indic numerals (`٠–٩`) for LLM context and verbatim citations.
   - **Search text** normalizes diacritics, *tatweel*, Alef/Yaa/Kaf variants, and numerals (`١٥` → `15`) before embedding with local `intfloat/multilingual-e5-small` into persistent ChromaDB.
3. **Retrieve & gate (`POST /api/v1/query`):** Your question is normalized for vector search and matched by cosine similarity. If no chunks pass `MIN_RELEVANCE_SCORE` (`0.72` by default), the service abstains immediately without calling the LLM.
4. **Grounded answer, verification & citations:** Qualifying raw display chunks are wrapped in XML prompt-injection boundaries (`<untrusted_context>`) and sent to Google Gemini (`gemini-3.5-flash-lite`). For multi-figure or conditional queries, a general post-generation answer verifier extracts `(condition, value, citation)` tuples, matches conditions deterministically, constrains generation, and triggers at most one corrective regeneration (or a safe fallback preserving source excerpts) if any number or condition mismatches.

---

## Demo

> **TODO:** Record a short walkthrough and capture English (LTR) and Arabic (RTL) UI screenshots, then save them to `docs/` and uncomment the embeds below.

- `TODO:` Add walkthrough recording at `docs/demo.gif`
- `TODO:` Add English (LTR) UI screenshot at `docs/screenshot-en.png`
- `TODO:` Add Arabic (RTL) UI screenshot at `docs/screenshot-ar.png`

<!--
TODO: Uncomment once assets exist in docs/

### Walkthrough
![Bilingual RAG Assistant Demo](docs/demo.gif)

### Bilingual Web UI (English LTR & Arabic RTL)
| English (LTR) | العربية (RTL) |
| --- | --- |
| ![English LTR Interface](docs/screenshot-en.png) | ![Arabic RTL Interface](docs/screenshot-ar.png) |
-->

---

## Quickstart

### Prerequisites

- **Local run:** Python `3.11+` and [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- **Container run:** Docker with Docker Compose
- **Live Q&A:** A Google Gemini API key (`GEMINI_API_KEY`). *(Health checks, PDF ingestion, offline tests, and offline evaluation work without an API key.)*

### 1. Clone the Repository

```bash
git clone https://github.com/Ahmed-aa1907019/enterprise-doc-rag.git
cd enterprise-doc-rag
```

### 2. Configure `.env`

Copy `.env.example` to `.env` and set your `GEMINI_API_KEY`:

```bash
# macOS / Linux
cp .env.example .env
```

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

Open `.env` and add your key:

```env
GEMINI_API_KEY=your-google-gemini-api-key
```

### 3. Run the Service

**Option A — Run locally with `uv` (recommended):**

```bash
uv sync
uv run uvicorn rag_assistant.main:app --host 127.0.0.1 --port 8000 --reload
```

**Option B — Run locally with `pip`:**

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e . --group dev
uvicorn rag_assistant.main:app --host 127.0.0.1 --port 8000 --reload
```

**Option C — Run with Docker Compose:**

```bash
docker compose up --build
```

Docker Compose reads `.env` via `env_file` (never baking secrets into the image), runs as non-root `appuser`, exposes port `8000`, checks `GET /api/v1/health`, and mounts persistent named volumes (`chroma_data`, `upload_data`, `hf_cache`).

> **First-run note:** The first PDF upload or query downloads `intfloat/multilingual-e5-small` from Hugging Face into your local cache (`hf_cache` volume in Docker). Startup and `/api/v1/health` remain fast because the model loads lazily on first use.

### 4. Open the App

- **Bilingual Web UI (EN / العربية):** http://localhost:8000/
- **OpenAPI / Swagger Docs:** http://localhost:8000/docs
- **Health Endpoint:** http://localhost:8000/api/v1/health

### 5. Try It with the Included Sample PDFs

Three synthetic bilingual enterprise PDFs are already included in `eval/corpus/`:

- `eval/corpus/hr_remote_work_ar.pdf` — Arabic HR policy (Article 15 remote work, Article 22 annual & emergency leave)
- `eval/corpus/security_access_en.pdf` — English IT security handbook (MFA, 90-day password rotation, WireGuard VPN, 60-minute SOC SLA)
- `eval/corpus/procurement_compliance_bilingual.pdf` — Mixed English/Arabic compliance handbook (procurement approval thresholds & Arabic data classification tiers)

Upload one or more of them in the web UI at http://localhost:8000/ and try asking:

- **Arabic:** `ما هي المادة ١٥ حول العمل من المنزل؟`
- **English:** `What approval is required for vendor purchases between $5,000 and $25,000?`
- **Cross-lingual (English → Arabic doc):** `How many days per week can permanent employees work remotely under Article 15?`
- **Cross-lingual (Arabic → English doc):** `هل المصادقة متعددة العوامل إلزامية وكم مرة يجب تغيير كلمة المرور للمسؤولين؟`
- **Unanswerable (tests safe abstention):** `What is the company shuttle bus timetable from the downtown station?`

---

## Key Features

- **Dual-Track Bilingual Normalization & RTL Geometry Repair (Arabic RTL + English LTR):**
  - **Display track (`pdf_parser.py` + `normalize_display_text`):** Uses PyMuPDF `rawdict` glyph geometry (`sort=False`) to reconstruct missing inter-word spaces, fix visual-order Arabic ligatures and reversed digit runs, reorder visual-LTR runs on Arabic RTL lines (including Presentation Forms `U+FB50–U+FEFC`), repair bottom-to-top inverted RTL paragraphs from visual-order PDFs (e.g. ReportLab/`python-bidi`), expand ligatures via NFKC without splitting shadda words (`المَادﱠةُ` → `المَادَّةُ`), and strip invisible bidi/control characters (`U+061C`, zero-width marks) and unmapped glyphs (`U+FFFD`/PUA).
  - **Search track (`normalize_search_text`):** Removes Arabic diacritics (*tashkeel*) and *tatweel*, unifies Alef/Yaa/Kaf variants (including Farsi `ک`/`ی`), and converts Arabic-Indic digits (`٠–٩`, `۰–۹`) to Western digits (`0–9`) strictly for embeddings and cache keying.
- **Document-Independent Answer Verifier (`answer_verifier.py`):** Prevents invented numbers and nearby-figure condition mixing across Arabic and English documents via structured `(condition, value, citation)` extraction with verbatim and bipartite proximity-polarity validation, deterministic multi-part condition matching (inside/outside, first-period/after, under/over, short/long), constrained generation, post-generation numeric/citation/condition checks, bounded 1-shot regeneration on mismatch, and a safe fallback that keeps source citations attached.
- **Document Scope & Index Management:** Filter queries to a single indexed PDF (`doc_id`) or search all documents (`GET /api/v1/documents`), and remove individual indexed PDFs cleanly (`DELETE /api/v1/documents/{doc_id}`) with automatic query-cache invalidation.
- **Broken Font / Scanned Page Detection & OCR Hook:** Flags low-text pages (`< MIN_CHARS_PER_PAGE`) and pages with high unmapped-glyph ratios (broken or missing `ToUnicode` font maps) in document warnings, and automatically delegates those pages to an optional `BaseOCRAdapter` when configured.
- **Verifiable Page-Level Citations:** Every grounded response attaches `chunk_id`, `source_filename`, 1-based `page`, cosine similarity `score`, and a verbatim raw-display `snippet`.
- **Safe Abstention on Low Relevance:** Queries with zero chunks passing `MIN_RELEVANCE_SCORE` return `grounded: false`, empty `citations`, and an explicit insufficient-information response in the user's language (`ar`, `en`, or `mixed`) without calling the LLM.
- **Zero-Build Bilingual Web UI (`GET /`):** Vanilla HTML/CSS/JS interface with instant **English (LTR) / العربية (RTL)** toggling, CSS logical properties, system-first cross-OS Arabic/Latin font stack, RTL cursive-safe heading typography, `dir="auto"` per-snippet rendering, and XSS-safe DOM updates.
- **Performance Guardrails:** Context-managed PyMuPDF parsing, batched E5 embeddings (`EMBEDDING_BATCH_SIZE=32`), lazy embedding/LLM client initialization, `asyncio.to_thread` offloading on FastAPI routes, SHA-256 duplicate-document skipping, and a thread-safe bounded LRU query cache (`QUERY_CACHE_SIZE=128`) auto-invalidated on new document ingestion.

---

## Architecture & Request Flow

```text
                       ┌───────────────────────────────────────┐
                       │   Bilingual RTL/LTR Web UI (GET /)    │
                       │   Swagger Docs (GET /docs)            │
                       └──────────┬─────────────────┬──────────┘
                                  │                 │
            POST /api/v1/ingest   │                 │   POST /api/v1/query
                                  ▼                 ▼
                    ┌──────────────────┐   ┌───────────────────────┐
                    │ Ingestion Route  │   │ Query Route           │
                    │ MIME/Size/Magic  │   │ Input Validation      │
                    │ Path Sanitizer   │   │ Bounded LRU Cache     │
                    └────────┬─────────┘   └──────────┬────────────┘
                             │ asyncio.to_thread      │ asyncio.to_thread
                             ▼                        ▼
                    ┌──────────────────┐   ┌───────────────────────┐
                    │ SHA-256 Dedup    │   │ Query Normalization   │
                    │ PyMuPDF (with)   │   │ Multilingual E5 Embed │
                    │ Display/Search   │   │ ChromaDB Cosine Top-K │
                    │ Bilingual Chunks │   │ Threshold Gate        │
                    │ Batched E5 Embed │   │ XML-Fenced Prompt     │
                    └────────┬─────────┘   │ Gemini Generation     │
                             │             └──────────┬────────────┘
                             ▼                        ▼
                    ┌──────────────────────────────────────────────┐
                    │     Persistent ChromaDB Vector Store         │
                    └──────────────────────────────────────────────┘
```

| Endpoint | Behavior |
| --- | --- |
| `GET /` | Serves the zero-build bilingual RTL/LTR web UI (`index.html`, `/static/styles.css`, `/static/app.js`, UTF-8). |
| `GET /api/v1/health` | Returns `status: "ok"`, version, active model names, `llm_configured` boolean, and Chroma persistence path without exposing secrets. |
| `POST /api/v1/ingest` | Enforces `application/pdf` MIME (`415`), bounded streaming upload size (`413`), and `%PDF-` magic header (`400`); sanitizes filename; deduplicates by SHA-256; parses (with RTL geometry repair), chunks, embeds, and persists chunks via `asyncio.to_thread`; clears the query cache on new inserts. |
| `GET /api/v1/documents` | Lists currently indexed documents (`doc_id`, `filename`, `page_count`, `chunk_count`, `uploaded_at`) for UI scoping and index inspection. |
| `DELETE /api/v1/documents/{doc_id}` | Validates `doc_id` format (`422`), deletes all ChromaDB chunks for that document (`404` if not found), clears the query cache, and returns `deleted_chunks`. |
| `POST /api/v1/query` | Validates non-empty query length, `top_k` bounds, and optional `doc_id` filter (`422`), checks the bounded LRU cache, runs search-normalized E5 retrieval via `asyncio.to_thread`, abstains safely below `MIN_RELEVANCE_SCORE`, otherwise builds an XML-fenced prompt from raw `display_text`, runs Gemini (`gemini-3.5-flash-lite`) with post-generation numeric/condition verification, and returns grounded citations. |

---

## Security

- **Strict PDF Upload Validation & Parser DoS Caps:** Rejects non-`application/pdf` MIME types (`415`), enforces `MAX_UPLOAD_MB` via 1 MiB streaming reads before buffering full files (`413`), verifies the `%PDF-` magic header (`400`), and enforces `MAX_PDF_PAGES` (`1000`) and `MAX_EXTRACTED_CHARS` (`5,000,000`) inside PyMuPDF (`422`) to mitigate page-count and decompression-bomb PDFs.
- **Path-Traversal Filename Sanitization:** Strips POSIX/Windows path segments, control characters, and `..` sequences while preserving Arabic Unicode display filenames; PDF bytes are parsed directly in memory.
- **Prompt-Injection Fencing:** Wraps retrieved chunks inside `<untrusted_context>` / `<document_chunk>` and separates `<user_question>`, escapes forged boundary tags in both chunks and queries, escapes XML attributes, and instructs the model to treat all retrieved passages strictly as untrusted reference data.
- **XSS-Safe Web UI & HTTP Security Headers:** Renders all server responses, filenames, warnings, and citation snippets exclusively via `textContent` and `document.createElement` (verified by automated tests forbidding `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, `eval(`, and `new Function`), and serves `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and strict `Content-Security-Policy` headers.
- **Per-Client Rate Limiting:** Applies a bounded-memory sliding-window rate limiter (`RATE_LIMIT_PER_MINUTE=60` per client/endpoint, `0` disables) on `POST /api/v1/ingest`, `POST /api/v1/query`, and `DELETE /api/v1/documents/{doc_id}`, returning HTTP `429` with `Retry-After`.
- **Secret & Error Hygiene:** Never logs or returns `GEMINI_API_KEY`, `.env` values, or raw stack traces in API responses or error logs (`gemini_api_key` is excluded from `repr(settings)`, and unexpected 500 handlers log only exception class names).
- **Container & CI Hardening:** `Dockerfile` runs as dedicated non-root `appuser` with explicit UTF-8 locale (`PYTHONUTF8=1`, `LANG=C.UTF-8`); `docker-compose.yml` binds port `8000` to `127.0.0.1` by default; `.dockerignore` excludes `.env`, `.git`, `.venv`, and local `data/`; GitHub Actions restricts permissions to `contents: read`.
- **Authentication & Deployment Scope:** This service has **no built-in authentication, multi-tenant isolation, or database encryption at rest**. It is designed for local loopback (`127.0.0.1`) or trusted-network deployment. If exposed to shared or production networks, place it behind an authenticated reverse proxy / API gateway (with TLS and distributed rate limiting).

---

## Evaluation & Benchmarks

The versioned evaluation suite in `eval/dataset.json` and `eval/corpus/` measures four independent slices—**`arabic`**, **`english`**, **`cross_lingual`**, and **`unanswerable`**—so weak performance in one language cannot be masked by overall averages.

### Run Configuration (Verified Offline Run)

| Parameter | Value |
| --- | --- |
| Mode | `offline` (deterministic mock models) |
| Dataset Version | `1.0.0` (`eval/dataset.json`) |
| Embedding Model | `offline-deterministic-bilingual-v1` |
| LLM Model | `offline-deterministic-llm-v1` |
| Retrieval Settings | `top_k=5`, `min_relevance_score=0.72` |
| Chunking Settings | `chunk_size=800`, `chunk_overlap=150` |
| Embedding Batch Size | `32` |
| Corpus Size | `3` PDFs (`6` pages, `6` chunks) |

### Offline Pipeline Verification Results

Generated by `python scripts/run_eval.py --mode offline`:

| Slice | Queries | Hit Rate@5 | Recall@5 | MRR | Citation Grounding | Raw Display | Abstention Acc | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arabic` | 4 | 1.000 | 1.000 | 1.000 | 100.0% | 100.0% | 100.0% | 2.08 |
| `english` | 4 | 1.000 | 1.000 | 1.000 | 100.0% | 100.0% | 100.0% | 1.72 |
| `cross_lingual` | 4 | 1.000 | 1.000 | 1.000 | 100.0% | 100.0% | 100.0% | 1.86 |
| `unanswerable` | 4 | N/A | N/A | N/A | N/A | N/A | 100.0% | 1.72 |
| **overall** | **16** | **1.000** | **1.000** | **1.000** | **100.0%** | **100.0%** | **100.0%** | **1.85** |

> **Offline vs. Live Caveat:** `--mode offline` uses deterministic mock embedding and LLM models (`offline-deterministic-bilingual-v1` and `offline-deterministic-llm-v1`) so CI and local checks stay fast, repeatable, and zero-cost. These numbers verify **end-to-end pipeline integrity** (PDF parsing, Arabic normalization, ChromaDB retrieval, raw-display citation grounding, and abstention gating)—they are **not** measurements of real-world live model quality.

### Running Evaluations

```bash
# Deterministic offline pipeline check (zero API cost, no model download)
python scripts/run_eval.py --mode offline

# Live model benchmark (requires GEMINI_API_KEY in .env and downloads intfloat/multilingual-e5-small)
python scripts/run_eval.py --mode live
```

Structured JSON reports are written to `eval/reports/eval_report_<mode>.json` (gitignored by default).

---

## API Reference

### Health Check (`GET /api/v1/health`)

```bash
curl -s http://localhost:8000/api/v1/health
```

### Ingest a PDF (`POST /api/v1/ingest`)

```bash
curl -s -X POST http://localhost:8000/api/v1/ingest \
  -F "file=@eval/corpus/procurement_compliance_bilingual.pdf;type=application/pdf"
```

### Ask a Grounded Question (`POST /api/v1/query`)

English query:

```bash
curl -s -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What approval is required for vendor purchases between $5,000 and $25,000?", "top_k": 5}'
```

Arabic query:

```bash
curl -s -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "ما هي المادة ١٥ حول العمل من المنزل؟", "top_k": 5}'
```

Sample response (`QueryResponse`):

```json
{
  "answer": "تسمح سياسة العمل عن بعد بالعمل من المنزل يومين أسبوعياً بموافقة المدير المباشر [1].",
  "citations": [
    {
      "chunk_id": "doc_a1b2c3d4e5f67890_p1_c0",
      "source_filename": "hr_remote_work_ar.pdf",
      "page": 1,
      "snippet": "المَادَّةُ ۱٥ : سِيَاسَةُ العَمَلِ عَنْ بُعْدٍ...",
      "score": 0.914
    }
  ],
  "language": "ar",
  "grounded": true,
  "cached": false
}
```

---

## Configuration Reference

All settings are typed and validated via Pydantic `BaseSettings` in `src/rag_assistant/config.py` and match `.env.example`:

| Variable | Default | Description |
| --- | --- | --- |
| `APP_NAME` | `"Bilingual RAG Document Assistant"` | Application display name in OpenAPI and health metadata. |
| `APP_ENV` | `development` | Runtime environment (`development`, `staging`, `production`, `test`). |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`). |
| `GEMINI_API_KEY` | *(empty)* | Google Gemini API key for live generation (keep in `.env`, never commit). |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model ID used for grounded answer generation. |
| `LLM_TEMPERATURE` | `0.1` | Sampling temperature (`0.0`–`2.0`); low by default for factual grounding. |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Local Sentence-Transformers model for Arabic/English embeddings. |
| `EMBEDDING_BATCH_SIZE` | `32` | Number of passages embedded per batch (`1`–`256`). |
| `UPLOAD_DIR` | `data/uploads` | Local workspace directory initialized on startup. |
| `CHROMA_PERSIST_DIR` | `data/chroma` | Persistent directory for ChromaDB vector storage. |
| `CHROMA_COLLECTION_NAME` | `enterprise_docs` | ChromaDB collection name. |
| `MAX_UPLOAD_MB` | `25` | Maximum accepted PDF file size in MiB (`1`–`200`). |
| `MAX_PDF_PAGES` | `1000` | Maximum permitted PDF page count (`1`–`5000`; guards against page-count DoS). |
| `MAX_EXTRACTED_CHARS` | `5000000` | Maximum cumulative extracted text characters per PDF (`10000`–`50000000`; guards against decompression bombs). |
| `MIN_CHARS_PER_PAGE` | `20` | Minimum extracted characters before flagging a page as low-text/scanned (`0`–`500`). |
| `CHUNK_SIZE` | `800` | Maximum characters per chunk (`100`–`4000`). |
| `CHUNK_OVERLAP` | `150` | Character overlap between adjacent chunks (`0`–`1000`, must be `< CHUNK_SIZE`). |
| `DEFAULT_TOP_K` | `5` | Default number of chunks retrieved per query (`1`–`50`, `<= MAX_TOP_K`). |
| `MAX_TOP_K` | `20` | Upper bound for user-requested `top_k` (`1`–`50`). |
| `MIN_RELEVANCE_SCORE` | `0.72` | Minimum cosine similarity required to answer instead of abstaining (`0.0`–`1.0`). |
| `MAX_QUERY_LENGTH` | `2000` | Maximum permitted query length in characters (`50`–`10000`). |
| `QUERY_CACHE_SIZE` | `128` | Max entries in the bounded LRU query cache (`0`–`4096`; `0` disables caching). |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-client requests per minute allowed on `POST /api/v1/ingest`, `POST /api/v1/query`, and `DELETE /api/v1/documents/{doc_id}` (`0`–`10000`; `0` disables). |

---

## Project Structure

```text
enterprise-doc-rag/
├── .github/workflows/ci.yml   # GitHub Actions CI (ruff check, pytest, offline eval, docker build)
├── Dockerfile                 # Multi-layer cached, non-root Python 3.11-slim image (UTF-8)
├── .dockerignore              # Excludes secrets, .git, caches, and local data/
├── docker-compose.yml         # Local deployment with env_file and persistent volumes
├── .env.example               # Documented environment variable template
├── pyproject.toml             # PEP 621 project metadata, dependencies, and tool configs
├── eval/                      # Versioned bilingual PDF evaluation corpus & dataset.json
├── scripts/run_eval.py        # CLI runner for offline & live RAG evaluation
├── src/rag_assistant/
│   ├── api/routes/            # /api/v1/health, /api/v1/ingest, /api/v1/documents, /api/v1/query
│   ├── evaluation/            # Metrics (Hit@k, Recall@k, MRR), dataset & offline models
│   ├── ingestion/             # PyMuPDF parser (RTL geometry repair), normalizer, chunker
│   ├── schemas/               # Pydantic V2 request/response and document models
│   ├── services/              # Embeddings, ChromaDB store, retrieval, RAG, answer verifier
│   ├── static/                # Zero-build bilingual RTL/LTR web UI
│   ├── config.py              # Typed Pydantic settings
│   ├── logging_config.py      # Structured console logging configuration
│   └── main.py                # FastAPI application factory & lifespan hooks
└── tests/                     # 117 offline unit, answer-verifier, UI security, font, and deployment tests
```

---

## Testing & CI

Run all checks locally (no API key or external model download required):

```bash
ruff check .
ruff format --check .
pytest
python scripts/run_eval.py --mode offline
```

GitHub Actions (`.github/workflows/ci.yml`) runs automatically on pushes and pull requests to `main` on `ubuntu-latest` (Python 3.11), executing `ruff check .`, `pytest`, `python scripts/run_eval.py --mode offline`, and `docker build -t enterprise-doc-rag:ci .`.

---

## License

MIT — see [LICENSE](LICENSE).
