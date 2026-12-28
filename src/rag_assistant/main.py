"""FastAPI application factory and lifecycle management."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rag_assistant import __version__
from rag_assistant.api.routes.health import router as health_router
from rag_assistant.api.routes.ingest import router as ingest_router
from rag_assistant.api.routes.query import router as query_router
from rag_assistant.config import Settings, get_settings
from rag_assistant.logging_config import configure_logging
from rag_assistant.services.embeddings import BaseEmbeddingService, MultilingualEmbeddingService
from rag_assistant.services.ingestion import IngestionService
from rag_assistant.services.rag import BaseLLMClient, GeminiLLMClient, RAGService
from rag_assistant.services.retrieval import RetrievalService
from rag_assistant.services.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    settings: Settings | None = None,
    *,
    embedding_service: BaseEmbeddingService | None = None,
    vector_store: ChromaVectorStore | None = None,
    ingestion_service: IngestionService | None = None,
    retrieval_service: RetrievalService | None = None,
    llm_client: BaseLLMClient | None = None,
    rag_service: RAGService | None = None,
) -> FastAPI:
    """Construct and configure a FastAPI application instance.

    Accepting optional `settings` and service dependencies makes the app trivial
    to configure with isolated temporary directories and test doubles during pytest runs.
    """
    active_settings = settings or get_settings()
    active_embedding_service = embedding_service or MultilingualEmbeddingService.from_settings(
        active_settings
    )
    active_vector_store = vector_store or ChromaVectorStore.from_settings(active_settings)
    active_ingestion_service = ingestion_service or IngestionService.from_settings(
        active_settings,
        embedding_service=active_embedding_service,
        vector_store=active_vector_store,
    )
    active_retrieval_service = retrieval_service or RetrievalService.from_settings(
        active_settings,
        embedding_service=active_embedding_service,
        vector_store=active_vector_store,
    )
    active_llm_client = llm_client or GeminiLLMClient.from_settings(active_settings)
    active_rag_service = rag_service or RAGService.from_settings(
        active_settings,
        retrieval_service=active_retrieval_service,
        llm_client=active_llm_client,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(active_settings.log_level)
        active_settings.ensure_directories()
        logger.info(
            "Starting %s v%s (env=%s, embedding_model=%s, llm_model=%s, llm_configured=%s)",
            active_settings.app_name,
            __version__,
            active_settings.app_env,
            active_settings.embedding_model,
            active_settings.gemini_model,
            active_settings.has_gemini_api_key,
        )
        yield
        active_vector_store.close()
        logger.info("Shutting down %s", active_settings.app_name)

    app = FastAPI(
        title=active_settings.app_name,
        version=__version__,
        description="Bilingual (Arabic/English) RAG Document Assistant API",
        lifespan=lifespan,
    )
    app.state.settings = active_settings
    app.state.embedding_service = active_embedding_service
    app.state.vector_store = active_vector_store
    app.state.ingestion_service = active_ingestion_service
    app.state.retrieval_service = active_retrieval_service
    app.state.llm_client = active_llm_client
    app.state.rag_service = active_rag_service
    app.include_router(health_router, prefix="/api/v1")
    app.include_router(ingest_router, prefix="/api/v1")
    app.include_router(query_router, prefix="/api/v1")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_demo_ui() -> FileResponse:
        """Serve the minimal bilingual Arabic (RTL) / English (LTR) demo UI."""
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")

    return app


app = create_app()
