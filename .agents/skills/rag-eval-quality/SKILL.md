---
name: rag-eval-quality
description: Guides bilingual Arabic/English RAG evaluation, retrieval metrics (Hit Rate@k, Recall@k, MRR), citation grounding, abstention accuracy, and reproducible benchmarking. Use when creating or modifying evaluation datasets, scoring scripts, retrieval benchmarks, or README metric tables.
---

# Goal
Measure retrieval precision, citation grounding, language parity, and safe abstention across Arabic, English, and cross-lingual queries without introducing flaky tests or silent regressions.

# Instructions
- Separate deterministic offline evaluation tests (mocked embeddings/LLM or tiny local fixture indexes) from optional live-model benchmark scripts so the default `pytest` suite stays fast, free, and repeatable.
- Track Arabic, English, and cross-lingual query slices separately (e.g., Arabic query over English docs and vice versa) so weak accuracy in one language is not masked by overall averages.
- Score standard retrieval metrics (Hit Rate@k, Recall@k, MRR) against explicit chunk or source-page ground truth.
- Verify citation grounding against raw display text (never search-normalized Arabic text) and confirm cited filenames and page numbers match retrieved chunks.
- Include unanswerable or low-relevance queries to verify the assistant returns a safe abstention response rather than hallucinating.
- Keep evaluation datasets small, versioned in the repo, and free of sensitive/private documents; treat evaluation inputs as untrusted data consistent with `rag-security-audit`.
- Whenever documenting benchmark results (e.g., in README or reports), record the run configuration alongside the numbers (embedding model, `top_k`, chunking settings, corpus size, and mock vs. live mode) so results stay reproducible.

# Constraints
- Do NOT alter Milestone 1–4 production Arabic RTL display/search normalization, chunking, ingestion, or query behavior solely to improve benchmark scores.
- Do NOT require paid API calls or large model downloads for default `pytest` runs.
- Keep scoring code lightweight and readable; avoid heavy third-party evaluation frameworks unless explicitly requested.
