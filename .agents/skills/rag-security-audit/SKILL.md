---
name: rag-security-audit
description: Audits FastAPI endpoints, PDF ingestion, and RAG prompts for prompt injection, file upload limits, path traversal, and leaked secrets. Use when adding or modifying /ingest, /query, or document parsing code.
---

# Goal
Keep the bilingual Arabic/English RAG assistant secure against document-based attacks and secret leaks.

# Instructions
- Enforce max file size and PDF MIME-type validation before passing uploads to PyMuPDF.
- Sanitize uploaded filenames (strip directory paths) to prevent path traversal.
- Treat all retrieved PDF chunks as untrusted data; clearly delimit retrieved context from system instructions to mitigate prompt injection.
- Ensure no API keys, `.env` values, or raw stack traces are logged or returned in API responses.

# Constraints
- Do not break Arabic RTL text preservation or display/search normalization while sanitizing inputs.
