"""Qdrant dense vector search with metadata filtering."""

import logging
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.http.models import (
    FieldCondition,
    Filter,
    MatchValue,
    Range,
)

logger = logging.getLogger(__name__)

COLLECTION_NAME = "compliance_chunks"


class VectorSearch:
    def __init__(self, host: str = "localhost", port: int = 6333) -> None:
        self._client = AsyncQdrantClient(host=host, port=port)

    async def close(self) -> None:
        await self._client.close()

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search Qdrant for nearest neighbors, applying optional metadata filters.

        Args:
            query_vector: 1536-dim embedding vector.
            top_k: Number of results to return.
            filters: Dict with optional keys:
                - policy_version: str (exact match)
                - effective_before: str (ISO date, inclusive upper bound)
                - effective_after: str (ISO date, exclusive lower bound)

        Returns:
            List of dicts with keys: chunk_id, score, text, metadata.
        """
        qdrant_filter = _build_qdrant_filter(filters)

        results = await self._client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            limit=top_k,
            query_filter=qdrant_filter,
            with_payload=True,
        )

        output = []
        for hit in results:
            payload = hit.payload or {}
            output.append({
                "chunk_id": payload.get("chunk_id", str(hit.id)),
                "score": hit.score,
                "text": payload.get("chunk_text", ""),
                "metadata": {
                    "doc_id": payload.get("doc_id"),
                    "source_filename": payload.get("source_filename"),
                    "policy_version": payload.get("policy_version"),
                    "effective_date": payload.get("effective_date"),
                    "chunk_index": payload.get("chunk_index"),
                    "ingested_at": payload.get("ingested_at"),
                },
            })

        logger.debug("Vector search returned %d results", len(output))
        return output


def _build_qdrant_filter(filters: dict[str, Any] | None) -> Filter | None:
    if not filters:
        return None

    must_conditions = []

    policy_version = filters.get("policy_version")
    if policy_version:
        must_conditions.append(
            FieldCondition(key="policy_version", match=MatchValue(value=policy_version))
        )

    effective_before = filters.get("effective_before")
    effective_after = filters.get("effective_after")
    if effective_before or effective_after:
        range_kwargs: dict[str, str] = {}
        if effective_before:
            range_kwargs["lte"] = effective_before
        if effective_after:
            range_kwargs["gt"] = effective_after
        must_conditions.append(
            FieldCondition(key="effective_date", range=Range(**range_kwargs))
        )

    if not must_conditions:
        return None

    return Filter(must=must_conditions)
