"""ElasticSearch BM25 keyword search with metadata filtering."""

import logging
from typing import Any

from elasticsearch import AsyncElasticsearch

logger = logging.getLogger(__name__)

ES_INDEX = "compliance_chunks"


class BM25Search:
    def __init__(self, host: str = "localhost", port: int = 9200) -> None:
        self._client = AsyncElasticsearch([f"http://{host}:{port}"])

    async def close(self) -> None:
        await self._client.close()

    async def search(
        self,
        query_text: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """BM25 search over ElasticSearch with optional metadata filters.

        Args:
            query_text: Natural language query string.
            top_k: Number of results to return.
            filters: Dict with optional keys:
                - policy_version: str (exact match)
                - effective_before: str (ISO date, inclusive upper bound)
                - effective_after: str (ISO date, exclusive lower bound)

        Returns:
            List of dicts with keys: chunk_id, score, text, metadata.
        """
        es_query = _build_es_query(query_text, filters)

        response = await self._client.search(
            index=ES_INDEX,
            query=es_query,
            size=top_k,
        )

        output = []
        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            output.append({
                "chunk_id": source.get("chunk_id", hit["_id"]),
                "score": hit["_score"],
                "text": source.get("chunk_text", ""),
                "metadata": {
                    "doc_id": source.get("doc_id"),
                    "source_filename": source.get("source_filename"),
                    "policy_version": source.get("policy_version"),
                    "effective_date": source.get("effective_date"),
                    "chunk_index": source.get("chunk_index"),
                    "ingested_at": source.get("ingested_at"),
                },
            })

        logger.debug("BM25 search returned %d results", len(output))
        return output


def _build_es_query(query_text: str, filters: dict[str, Any] | None) -> dict[str, Any]:
    must_clauses: list[dict[str, Any]] = [
        {"match": {"chunk_text": {"query": query_text, "operator": "or"}}}
    ]
    filter_clauses: list[dict[str, Any]] = []

    if filters:
        policy_version = filters.get("policy_version")
        if policy_version:
            filter_clauses.append({"term": {"policy_version": policy_version}})

        effective_before = filters.get("effective_before")
        effective_after = filters.get("effective_after")
        if effective_before or effective_after:
            date_range: dict[str, str] = {}
            if effective_before:
                date_range["lte"] = effective_before
            if effective_after:
                date_range["gt"] = effective_after
            filter_clauses.append({"range": {"effective_date": date_range}})

    query: dict[str, Any] = {
        "bool": {
            "must": must_clauses,
        }
    }
    if filter_clauses:
        query["bool"]["filter"] = filter_clauses

    return query
