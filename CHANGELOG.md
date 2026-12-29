# Changelog

All notable changes to this project are documented here.

## [0.1.0] - 2026-12-29

First public release of the bilingual (Arabic/English) enterprise document RAG assistant.

### Added

- PDF ingestion with page-by-page extraction, SHA-256 duplicate detection, and broken-font / low-text page warnings with an optional OCR hook.
- Dual-track Arabic/English indexing: display text preserves natural RTL orthography for verbatim citations, while search text normalizes diacritics, tatweel, letter variants, and Arabic-Indic numerals for embedding.
- Hybrid grounded Q&A in Arabic or English, including cross-lingual questions, with page-level citations (filename, page, similarity score, verbatim excerpt).
- Safe abstention when no indexed passage passes the relevance threshold, instead of guessing.
- Document-independent answer verifier that checks condition/value/citation tuples to avoid mixing figures from different conditions.
- Document scope selector and per-document delete, with automatic query-cache invalidation.
- Zero-build bilingual web UI with instant English (LTR) / Arabic (RTL) switching.
- REST API (`/api/v1/health`, `/api/v1/ingest`, `/api/v1/query`, `/api/v1/documents`) with OpenAPI docs.
- Docker Compose setup (non-root, healthcheck, persistent volumes) and GitHub Actions CI running ruff, pytest, and offline evaluation.
- Synthetic bilingual sample PDFs and an offline evaluation harness in `eval/`.
