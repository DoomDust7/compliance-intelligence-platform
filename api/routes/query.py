"""POST /query endpoint — hybrid retrieval + reranking + generation."""

import asyncio
import logging
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from api.models import Citation, QueryRequest, QueryResponse
from evaluation.metrics import faithfulness_score
from retrieval.hybrid import rrf_fusion

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/query", response_model=QueryResponse)
async def query_endpoint(body: QueryRequest, request: Request) -> QueryResponse:
    """Answer a compliance question with cited, time-aware responses.

    Pipeline:
        1. Embed query
        2. Parallel vector + BM25 retrieval (with metadata filters)
        3. RRF fusion
        4. Cross-encoder reranking
        5. GPT-4o-mini generation
        6. MLflow logging
    """
    state = request.app.state
    filters: dict[str, Any] | None = None
    if body.filters:
        filters = body.filters.model_dump(exclude_none=True)

    # ── 1. Embed query ──────────────────────────────────────────────────────
    total_start = time.perf_counter()
    retrieval_start = time.perf_counter()

    query_vector = await state.embedder.embed_one(body.query)

    # ── 2. Parallel vector + BM25 retrieval ─────────────────────────────────
    top_k_retrieval: int = state.settings.TOP_K_RETRIEVAL

    vector_results, bm25_results = await asyncio.gather(
        state.vector_search.search(
            query_vector=query_vector,
            top_k=top_k_retrieval,
            filters=filters,
        ),
        state.bm25_search.search(
            query_text=body.query,
            top_k=top_k_retrieval,
            filters=filters,
        ),
    )

    # ── 3. RRF fusion ────────────────────────────────────────────────────────
    fused = rrf_fusion([vector_results, bm25_results])

    # ── 4. Cross-encoder reranking ───────────────────────────────────────────
    reranked = await state.reranker.rerank(
        query=body.query,
        chunks=fused,
        top_k=body.top_k,
    )

    retrieval_latency_ms = (time.perf_counter() - retrieval_start) * 1000.0

    # ── 5. Generation ────────────────────────────────────────────────────────
    generation_start = time.perf_counter()
    gen_result = await state.generator.generate(query=body.query, chunks=reranked)
    generation_latency_ms = (time.perf_counter() - generation_start) * 1000.0

    total_latency_ms = (time.perf_counter() - total_start) * 1000.0

    answer: str = gen_result["answer"]
    raw_citations: list[dict[str, Any]] = gen_result["citations"]
    model_used: str = gen_result["model_used"]

    # ── 6. Faithfulness + MLflow logging ────────────────────────────────────
    f_score = faithfulness_score(answer, reranked)

    policy_version_filter = filters.get("policy_version") if filters else None

    try:
        state.mlflow_logger.log_query_run(
            query=body.query,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
            total_latency_ms=total_latency_ms,
            num_chunks_retrieved=len(reranked),
            faithfulness_score=f_score,
            model_used=model_used,
            policy_version_filter=policy_version_filter,
        )
    except Exception as exc:
        logger.warning("MLflow logging failed (non-fatal): %s", exc)

    # ── Build response ────────────────────────────────────────────────────────
    citations = [
        Citation(
            chunk_index=c.get("chunk_index", 0),
            source_filename=c.get("source_filename", "unknown"),
            policy_version=c.get("policy_version", "unknown"),
            effective_date=c.get("effective_date"),
            chunk_text=c.get("chunk_text", ""),
        )
        for c in raw_citations
    ]

    logger.info(
        "query=%r citations=%d retrieval=%.1fms generation=%.1fms total=%.1fms",
        body.query[:80],
        len(citations),
        retrieval_latency_ms,
        generation_latency_ms,
        total_latency_ms,
    )

    return QueryResponse(
        answer=answer,
        citations=citations,
        retrieval_latency_ms=round(retrieval_latency_ms, 2),
        generation_latency_ms=round(generation_latency_ms, 2),
        faithfulness_score=f_score,
    )
