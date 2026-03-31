"""FastAPI application entry point for the Compliance Intelligence Platform."""

import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pythonjsonlogger import jsonlogger

from api.models import ErrorResponse, HealthResponse
from api.routes import ingest as ingest_router_module
from api.routes import query as query_router_module
from evaluation.logger import MLflowLogger
from generation.generator import Generator
from ingestion.embedder import AsyncEmbedder
from retrieval.bm25_search import BM25Search
from retrieval.reranker import Reranker
from retrieval.vector_search import VectorSearch


# ── Structured JSON logging ──────────────────────────────────────────────────

def _setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    formatter = jsonlogger.JsonFormatter(
        fmt="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers = [handler]


_setup_logging()
logger = logging.getLogger(__name__)


# ── Settings ─────────────────────────────────────────────────────────────────

class Settings:
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", "6333"))
    ES_HOST: str = os.getenv("ES_HOST", "localhost")
    ES_PORT: int = int(os.getenv("ES_PORT", "9200"))
    MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "10"))
    RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "5"))
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "64"))


# ── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    app.state.settings = settings

    logger.info("Initialising compliance platform services...")

    # Embedder (uses OpenAI async client)
    app.state.embedder = AsyncEmbedder(api_key=settings.OPENAI_API_KEY)

    # Vector search (Qdrant)
    app.state.vector_search = VectorSearch(
        host=settings.QDRANT_HOST, port=settings.QDRANT_PORT
    )

    # BM25 search (ElasticSearch)
    app.state.bm25_search = BM25Search(
        host=settings.ES_HOST, port=settings.ES_PORT
    )

    # Cross-encoder reranker (model loaded lazily on first request)
    app.state.reranker = Reranker()

    # Answer generator (OpenAI GPT-4o-mini)
    app.state.generator = Generator(api_key=settings.OPENAI_API_KEY)

    # MLflow evaluation logger
    app.state.mlflow_logger = MLflowLogger(tracking_uri=settings.MLFLOW_TRACKING_URI)

    logger.info("All services initialised — ready to serve requests")

    yield

    # Cleanup
    logger.info("Shutting down — closing connections")
    await app.state.vector_search.close()
    await app.state.bm25_search.close()


# ── Application ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Compliance Intelligence Platform",
    description=(
        "RAG-based system for answering regulatory/policy questions with "
        "citation-backed, time-aware responses over a corpus of financial policy documents."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Global exception handler ─────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"error": type(exc).__name__, "detail": str(exc)},
    )


# ── Routes ────────────────────────────────────────────────────────────────────

app.include_router(query_router_module.router, tags=["Query"])
app.include_router(ingest_router_module.router, tags=["Ingestion"])


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health() -> HealthResponse:
    """Liveness probe."""
    return HealthResponse(status="ok")
