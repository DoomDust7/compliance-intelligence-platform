"""Pydantic v2 request/response schemas for the Compliance Intelligence API."""

from pydantic import BaseModel, Field


class FilterParams(BaseModel):
    """Optional metadata filters for query-time scoping."""

    policy_version: str | None = Field(
        default=None,
        description="Exact policy version string, e.g. 'v2.1'",
    )
    effective_before: str | None = Field(
        default=None,
        description="Only include policies effective on or before this ISO 8601 date.",
    )
    effective_after: str | None = Field(
        default=None,
        description="Only include policies effective after this ISO 8601 date.",
    )


class QueryRequest(BaseModel):
    """Request body for POST /query."""

    query: str = Field(
        ...,
        min_length=1,
        description="Natural-language compliance question.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of final chunks to use for generation after reranking.",
    )
    filters: FilterParams | None = Field(
        default=None,
        description="Optional metadata filters.",
    )


class Citation(BaseModel):
    """A single cited chunk with its source metadata."""

    chunk_index: int
    source_filename: str
    policy_version: str
    effective_date: str | None
    chunk_text: str


class QueryResponse(BaseModel):
    """Response body for POST /query."""

    answer: str
    citations: list[Citation]
    retrieval_latency_ms: float
    generation_latency_ms: float
    faithfulness_score: float


class IngestResponse(BaseModel):
    """Response body for POST /ingest."""

    status: str
    chunks_ingested: int


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str


class ErrorResponse(BaseModel):
    """Structured error response."""

    error: str
    detail: str
