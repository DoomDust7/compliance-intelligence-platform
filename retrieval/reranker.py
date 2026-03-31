"""Cross-encoder reranker using ms-marco-MiniLM-L-6-v2."""

import asyncio
import logging
from typing import Any

logger = logging.getLogger(__name__)

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self) -> None:
        # Lazy-loaded to avoid import cost at module level; loaded once on first use
        self._model = None

    def _load_model(self) -> None:
        if self._model is None:
            from sentence_transformers import CrossEncoder
            logger.info("Loading cross-encoder model '%s'", MODEL_NAME)
            self._model = CrossEncoder(MODEL_NAME)
            logger.info("Cross-encoder model loaded")

    def _rerank_sync(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Synchronous reranking — runs inside a thread."""
        self._load_model()

        if not chunks:
            return []

        pairs = [(query, chunk["text"]) for chunk in chunks]
        scores = self._model.predict(pairs)

        # Attach rerank scores and sort descending
        scored = [(score, chunk) for score, chunk in zip(scores, chunks)]
        scored.sort(key=lambda x: x[0], reverse=True)

        reranked = []
        for score, chunk in scored[:top_k]:
            entry = dict(chunk)
            entry["rerank_score"] = float(score)
            reranked.append(entry)

        return reranked

    async def rerank(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Async reranking: offloads CPU-bound inference to a thread pool.

        Args:
            query: User query string.
            chunks: Candidate chunks (from hybrid fusion).
            top_k: Number of top chunks to return after reranking.

        Returns:
            Top-K chunks sorted by cross-encoder score (descending).
        """
        result = await asyncio.to_thread(self._rerank_sync, query, chunks, top_k)
        logger.debug("Reranked %d chunks → top %d", len(chunks), len(result))
        return result
