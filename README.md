# Enterprise Bilingual (Arabic/English) RAG Document Assistant

[![CI](https://github.com/Ahmed-aa1907019/enterprise-doc-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahmed-aa1907019/enterprise-doc-rag/actions/workflows/ci.yml)

A production-style Retrieval-Augmented Generation (RAG) service for **Arabic, English, and cross-lingual enterprise PDFs**, built with FastAPI, PyMuPDF, local multilingual E5 embeddings, persistent ChromaDB, and Google Gemini.

Designed around three core engineering pillars: **bilingual RTL fidelity**, **defense-in-depth security**, and **reproducible evaluation**.

---

## Key Features

- **Dual-Track Bilingual Normalization (Arabic RTL + English LTR):**
  - **Display track (`normalize_display_text`):** Extracts PDFs with PyMuPDF (`sort=False`) to preserve Arabic right-to-left word order, diacritics, hamza/taa marbuta orthography, and punctuation for LLM context and verbatim citations.
  - **Search track (`normalize_search_text`):** Strips Arabic diacritics (*tashkeel*) and *tatweel*, unifies Alef/Yaa variants, and converts Eastern Arabic-Indic numerals (`٠-٩`) to Western digits (`0-9`) strictly for embedding and query matching.
- **Verifiable Page-Level Citations:** Every grounded response attaches exact `source_filename`, 1-based `page`, cosine similarity `score`, and a verbatim raw-display `snippet` (never over-normalized search text).
- **Safe Abstention on Low Relevance:** Queries whose retrieved chunks fall below `MIN_RELEVANCE_SCORE` return `grounded: false` with empty `citations` and an explicit insufficient-information response in the user's language (`ar` or `en`) instead of hallucinating.
- **Prompt-Injection Fencing:** Retrieved PDF text is treated strictly as untrusted data, wrapped inside XML boundary tags (`<untrusted_context>`, `<document_chunk>`, `<user_question>`) with embedded boundary-tag neutralization.
- **Zero-Build Bilingual Web UI (`GET /`):** Clean vanilla HTML/CSS/JS interface with instant **English (LTR) / العربية (RTL)** switching, logical CSS layout, `dir="auto"` per-snippet rendering, and XSS-safe DOM updates.
- **Deterministic Offline Evaluation & CI:** Versioned bilingual PDF evaluation corpus and CLI runner (`scripts/run_eval.py`) supporting both zero-cost offline regression checks and optional live-model benchmarking.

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

### Endpoint Flows

| Endpoint | Purpose & Flow |
| --- | --- |
| `GET /` | Serves the zero-build bilingual RTL/LTR demo web UI (`index.html`, `/static/styles.css`, `/static/app.js`). |
| `GET /api/v1/health` | Health router (`/health` under `/api/v1`) returning service readiness (`status: "ok"`), active model names, `llm_configured` boolean, and storage paths without exposing secrets. |
| `POST /api/v1/ingest` | Validates `application/pdf` MIME type, streams upload bytes up to `MAX_UPLOAD_MB` (`413` on overflow), verifies the `%PDF-` header, sanitizes filenames, checks SHA-256 hash to skip duplicates, offloads PyMuPDF parsing (`sort=False`), dual normalization, recursive chunking, and batched E5 `passage:` embedding via `asyncio.to_thread`, persists chunks in ChromaDB, and invalidates the query cache on new inserts. |
| `POST /api/v1/query` | Validates query length and language, checks the thread-safe bounded LRU query cache, offloads search-normalized E5 `query:` embedding and ChromaDB cosine retrieval via `asyncio.to_thread`, abstains safely when no chunks pass `MIN_RELEVANCE_SCORE`, otherwise builds an XML-fenced prompt using raw `display_text` chunks and calls Gemini (`gemini-2.5-flash`) to produce a grounded answer with verbatim citations. |

---

## Security & Performance Engineering

### Security Guardrails
- **Strict Upload Validation:** Enforces `application/pdf` MIME type (`415`), bounded streaming byte reads capped at `MAX_UPLOAD_MB` (`413`), and `%PDF-` magic header checks (`400`) before invoking PyMuPDF.
- **Path-Traversal Sanitization:** Strips POSIX/Windows path segments, control characters, and `..` sequences from uploaded filenames while preserving Arabic and Unicode display names.
- **Prompt-Injection Defense:** Isolates retrieved PDF chunks inside `<untrusted_context>` / `<document_chunk>` XML delimiters, neutralizes forged boundary tags in chunk text, and instructs the LLM to treat retrieved passages strictly as untrusted reference data.
- **XSS-Safe Web UI:** Renders all server responses, filenames, and citation snippets exclusively through `textContent` and `document.createElement` (verified by automated static tests forbidding `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, and `eval`).
- **Secret Hygiene & Container Hardening:** Never logs or returns `GEMINI_API_KEY`, `.env` values, or raw stack traces; runs Docker containers as a dedicated non-root `appuser` with `.env`, `.git`, and local `data/` excluded via `.dockerignore`.

### Performance Optimizations
- **Memory-Safe PDF Parsing:** Always opens PDFs with context managers (`with pymupdf.open(...)` / `fitz.open`) so native MuPDF document handles are freed deterministically.
- **Batched Embeddings & Lazy Initialization:** Encodes document passages in configurable batches (`EMBEDDING_BATCH_SIZE=32`) and lazily initializes `SentenceTransformer` and `google-genai` clients on first use so startup and health checks remain instantaneous.
- **Non-Blocking FastAPI Routes:** Offloads CPU-bound parsing/chunking/embedding and blocking I/O to worker threads via `asyncio.to_thread`.
- **SHA-256 Deduplication & Bounded Query Cache:** Computes document SHA-256 hashes before parsing to skip redundant re-embedding (`is_duplicate: true`), and serves repeat normalized queries from a thread-safe bounded LRU cache (`QUERY_CACHE_SIZE=128`) invalidated automatically when new documents are indexed.
- **Container & CI Caching:** Orders `Dockerfile` layers to install Python dependencies before copying `src/`, mounts persistent named volumes for ChromaDB and HuggingFace model cache in `docker-compose.yml`, and enables `pip` dependency caching in GitHub Actions CI.

---

## Evaluation & Reproducible Benchmarks

The versioned evaluation suite in `eval/dataset.json` and `eval/corpus/` tracks four independent slices—**Arabic**, **English**, **Cross-Lingual** (Arabic queries over English/bilingual docs and vice versa), and **Unanswerable**—so weak performance in one language cannot be masked by overall averages.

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
| `arabic` | 4 | 1.000 | 1.000 | 1.000 | 100.0% | 100.0% | 100.0% | 1.99 |
| `english` | 4 | 1.000 | 1.000 | 1.000 | 100.0% | 100.0% | 100.0% | 1.74 |
| `cross_lingual` | 4 | 1.000 | 1.000 | 1.000 | 100.0% | 100.0% | 100.0% | 1.96 |
| `unanswerable` | 4 | N/A | N/A | N/A | N/A | N/A | 100.0% | 1.93 |
| **overall** | **16** | **1.000** | **1.000** | **1.000** | **100.0%** | **100.0%** | **100.0%** | **1.90** |

> **Important Note (Offline vs. Live Benchmarking):** `--mode offline` uses deterministic mock embedding and LLM models (`offline-deterministic-bilingual-v1` / `offline-deterministic-llm-v1`) so CI and local runs remain fast, repeatable, and zero-cost. These scores validate **end-to-end pipeline integrity** (ingestion, Arabic normalization, retrieval ranking, raw-display citation grounding, and abstention gating)—**not** real-world live model quality.

### Reproducing Offline & Live Benchmarks

```bash
# 1. Deterministic offline pipeline validation (zero API cost, no model download)
python scripts/run_eval.py --mode offline

# 2. Live model benchmark (requires GEMINI_API_KEY in .env and downloads intfloat/multilingual-e5-small)
python scripts/run_eval.py --mode live
```

Structured JSON reports are written to `eval/reports/eval_report_<mode>.json` (gitignored by default).

---

## Quickstart

### 1. Configure Environment

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your-google-gemini-api-key>
```

### 2. Run Locally (Python 3.11+)

Using `uv` (recommended):

```bash
uv sync
uv run uvicorn rag_assistant.main:app --host 0.0.0.0 --port 8000 --reload
```

Or using standard `pip`:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e . --group dev
uvicorn rag_assistant.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Run with Docker Compose

```bash
docker compose up --build
```

Docker Compose loads `.env` via `env_file` (never baking secrets into the image), exposes port `8000`, runs as non-root `appuser`, monitors health via `GET /api/v1/health`, and mounts persistent named volumes (`chroma_data`, `upload_data`, `hf_cache`).

Once running, open:
- **Bilingual Web UI:** http://localhost:8000/
- **OpenAPI / Swagger Docs:** http://localhost:8000/docs
- **Health Endpoint:** http://localhost:8000/api/v1/health

### 4. Local Verification Commands

```bash
ruff check .
pytest
python scripts/run_eval.py --mode offline
```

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
  -d '{"query": "What is the approval threshold for vendor contracts?", "top_k": 5}'
```

Arabic query:

```bash
curl -s -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "ما هي سياسة العمل عن بعد؟", "top_k": 5}'
```

Sample response (`QueryResponse`):

```json
{
  "answer": "تسمح سياسة العمل عن بعد بالعمل من المنزل يومين أسبوعياً بموافقة المدير المباشر [1].",
  "citations": [
    {
      "chunk_id": "doc_a1b2c3d4:p1:c0",
      "source_filename": "hr_remote_work_ar.pdf",
      "page": 1,
      "snippet": "المادة ١٥: تسمح سياسة العمل عن بعد بالعمل من المنزل يومين أسبوعياً...",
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

All settings are typed and validated via Pydantic `BaseSettings` (`src/rag_assistant/config.py`) and mirror `.env.example`:

| Variable | Default | Description |
| --- | --- | --- |
| `APP_NAME` | `"Bilingual RAG Document Assistant"` | Application display name shown in OpenAPI and health metadata. |
| `APP_ENV` | `development` | Runtime environment (`development`, `staging`, `production`, `test`). |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`). |
| `GEMINI_API_KEY` | *(empty)* | Google Gemini API key for live LLM generation (never commit to Git). |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model ID used for grounded answer generation. |
| `LLM_TEMPERATURE` | `0.1` | Sampling temperature (`0.0`–`2.0`); low by default for factual grounding. |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Local Sentence-Transformers model for Arabic/English embeddings. |
| `EMBEDDING_BATCH_SIZE` | `32` | Number of passages embedded per batch (`1`–`256`). |
| `UPLOAD_DIR` | `data/uploads` | Local directory for upload workspace initialization. |
| `CHROMA_PERSIST_DIR` | `data/chroma` | Persistent directory for ChromaDB vector storage. |
| `CHROMA_COLLECTION_NAME` | `enterprise_docs` | ChromaDB collection name. |
| `MAX_UPLOAD_MB` | `25` | Maximum accepted PDF file size in MiB (`1`–`200`). |
| `MIN_CHARS_PER_PAGE` | `20` | Minimum extracted characters before flagging a page as low-text/scanned. |
| `CHUNK_SIZE` | `800` | Maximum characters per chunk (`100`–`4000`). |
| `CHUNK_OVERLAP` | `150` | Character overlap between adjacent chunks (must be `< CHUNK_SIZE`). |
| `DEFAULT_TOP_K` | `5` | Default number of chunks retrieved per query (`<= MAX_TOP_K`). |
| `MAX_TOP_K` | `20` | Upper bound for user-requested `top_k`. |
| `MIN_RELEVANCE_SCORE` | `0.72` | Minimum cosine similarity required to answer instead of abstaining. |
| `MAX_QUERY_LENGTH` | `2000` | Maximum permitted query length in characters (`50`–`10000`). |
| `QUERY_CACHE_SIZE` | `128` | Max entries in the bounded LRU query cache (`0` disables caching). |

---

## Project Structure

```text
enterprise-doc-rag/
├── .github/workflows/ci.yml   # GitHub Actions CI (ruff check, pytest, offline eval, docker build)
├── Dockerfile                 # Multi-layer cached, non-root Python 3.11-slim image
├── .dockerignore              # Excludes secrets, .git, caches, and local data/
├── docker-compose.yml         # Local deployment with env_file and persistent volumes
├── .env.example               # Documented environment variable template
├── pyproject.toml             # PEP 621 project metadata, dependencies, and tool configs
├── eval/                      # Versioned bilingual PDF evaluation corpus & manifest
├── scripts/run_eval.py        # CLI runner for offline & live RAG evaluation
├── src/rag_assistant/
│   ├── api/routes/            # /api/v1/health, /api/v1/ingest, /api/v1/query
│   ├── evaluation/            # Metrics (Hit@k, Recall@k, MRR), dataset & offline models
│   ├── ingestion/             # PyMuPDF parser, Arabic/English normalizer, chunker
│   ├── schemas/               # Pydantic V2 request/response and document models
│   ├── services/              # Embeddings, ChromaDB vector store, retrieval, RAG
│   ├── static/                # Zero-build bilingual RTL/LTR web UI
│   ├── config.py              # Typed Pydantic settings
│   └── main.py                # FastAPI application factory & lifespan hooks
└── tests/                     # Fast offline unit, UI security, and deployment config tests
```

## License

MIT — see [LICENSE](LICENSE).
