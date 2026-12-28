---
name: rag-perf-optimizer
description: Optimizes FastAPI async routes, PyMuPDF memory usage, embedding batching, and vector retrieval latency. Use when implementing or refactoring ingestion, embeddings, vector search, or query endpoints.
---

# Goal
Keep document ingestion fast, memory-safe, and cost-efficient for bilingual RAG workloads.

# Instructions
- Always open PDFs with context managers (`with fitz.open(...)`) to prevent memory leaks.
- Batch embedding requests instead of calling the embedding model one chunk at a time.
- Keep FastAPI routes non-blocking; offload CPU-heavy PDF parsing or chunking cleanly.
- Avoid redundant embedding or vector calls by checking for duplicate document hashes or caching frequent queries.

# Constraints
- Keep code readable and maintainable; do not over-engineer premature distributed systems.
