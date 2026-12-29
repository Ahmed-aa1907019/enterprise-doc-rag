"""FastAPI application factory and lifecycle management."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse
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

_RATE_LIMITED_PREFIXES = ("/api/v1/ingest", "/api/v1/query")
_DOCS_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"})
_UI_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


class _SlidingWindowRateLimiter:
    """Thread-safe, bounded-memory per-client sliding-window rate limiter."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float = 60.0,
        max_tracked_clients: int = 4096,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_tracked_clients = max_tracked_clients
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, client_key: str) -> tuple[bool, int]:
        """Return `(allowed, retry_after_seconds)` for `client_key`."""
        if self.max_requests <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            timestamps = self._hits.get(client_key)
            if timestamps is None:
                timestamps = deque()
                self._hits[client_key] = timestamps
            else:
                self._hits.move_to_end(client_key)

            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= self.max_requests:
                retry_after = max(1, math.ceil(self.window_seconds - (now - timestamps[0])))
                return False, retry_after

            timestamps.append(now)
            while len(self._hits) > self.max_tracked_clients:
                self._hits.popitem(last=False)
            return True, 0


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

    rate_limiter = _SlidingWindowRateLimiter(max_requests=active_settings.rate_limit_per_minute)

    @app.middleware("http")
    async def security_and_rate_limit_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Enforce per-client rate limits on expensive endpoints and set security headers."""
        path = request.url.path
        is_rate_limited_write = path.startswith(_RATE_LIMITED_PREFIXES) or (
            request.method == "DELETE" and path.startswith("/api/v1/documents/")
        )
        if active_settings.rate_limit_per_minute > 0 and is_rate_limited_write:
            client_ip = request.client.host if request.client else "unknown"
            bucket_path = (
                "DELETE:/api/v1/documents"
                if request.method == "DELETE" and path.startswith("/api/v1/documents/")
                else path
            )
            allowed, retry_after = rate_limiter.check(f"{client_ip}:{bucket_path}")
            if not allowed:
                response: Response = JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Rate limit exceeded. Please retry later."},
                    headers={"Retry-After": str(retry_after)},
                )
            else:
                response = await call_next(request)
        else:
            response = await call_next(request)

        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if path not in _DOCS_PATHS:
            response.headers.setdefault("Content-Security-Policy", _UI_CSP)
        return response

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
