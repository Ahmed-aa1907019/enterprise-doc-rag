# Contributing

Thanks for your interest in enterprise-doc-rag. This project focuses on grounded, citation-backed question answering over Arabic, English, and mixed-language enterprise PDFs.

## Ways to help

- Report bugs, especially Arabic extraction, RTL rendering, or citation problems. A small sample PDF (or a description of its structure) makes issues much easier to reproduce.
- Suggest improvements for retrieval quality, answer verification, or the bilingual UI.
- Improve documentation, examples, and translations.
- Add tests for edge cases you find in real documents.

## Development setup

```bash
git clone https://github.com/Ahmed-aa1907019/enterprise-doc-rag.git
cd enterprise-doc-rag
cp .env.example .env   # add your GEMINI_API_KEY for live Q&A
uv sync
uv run uvicorn rag_assistant.main:app --host 127.0.0.1 --port 8000 --reload
```

Health checks, ingestion, offline tests, and offline evaluation work without an API key.

## Before opening a pull request

```bash
uv run pytest
uv run ruff check .
```

- Keep changes focused and explain the problem they solve.
- Add or update tests for behavior changes, especially around Arabic normalization, chunking, retrieval gating, and answer verification.
- Never commit API keys, `.env` files, or private documents. Use the synthetic samples in `eval/corpus/` for tests and screenshots.
- Fixes should be general: they must work for any document, not hard-code values from one test file.

## Reporting security issues

Please see [SECURITY.md](SECURITY.md) instead of opening a public issue.
