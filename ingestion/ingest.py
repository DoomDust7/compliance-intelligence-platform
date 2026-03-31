"""CLI ingestion pipeline: PDF/text → chunks → Qdrant + ElasticSearch.

Usage:
    python ingestion/ingest.py --file path/to/doc.pdf --policy-version v2.1 --effective-date 2024-01-01
"""

import argparse
import asyncio
import logging
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import PyPDF2
from elasticsearch import AsyncElasticsearch
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.models import (
    Distance,
    PointStruct,
    VectorParams,
)

from ingestion.chunker import chunk_text
from ingestion.embedder import AsyncEmbedder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

COLLECTION_NAME = "compliance_chunks"
ES_INDEX = "compliance_chunks"
VECTOR_SIZE = 1536


def _extract_version_from_filename(filename: str) -> str | None:
    """Extract policy version from filename pattern like 'policyname_vX.Y.txt'."""
    match = re.search(r"_v(\d+\.\d+)", filename)
    if match:
        return f"v{match.group(1)}"
    return None


def _read_pdf(path: Path) -> str:
    """Extract text from a PDF file."""
    text_parts = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def _read_text(path: Path) -> str:
    """Read a plain text file."""
    return path.read_text(encoding="utf-8")


def _read_document(path: Path) -> str:
    """Read document content based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    return _read_text(path)


async def _ensure_qdrant_collection(client: AsyncQdrantClient) -> None:
    """Create Qdrant collection if it doesn't exist."""
    collections = await client.get_collections()
    existing = {c.name for c in collections.collections}
    if COLLECTION_NAME not in existing:
        await client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        logger.info("Created Qdrant collection '%s'", COLLECTION_NAME)
    else:
        logger.debug("Qdrant collection '%s' already exists", COLLECTION_NAME)


async def _ensure_es_index(es: AsyncElasticsearch) -> None:
    """Create ElasticSearch index with appropriate mappings if it doesn't exist."""
    exists = await es.indices.exists(index=ES_INDEX)
    if not exists:
        await es.indices.create(
            index=ES_INDEX,
            mappings={
                "properties": {
                    "chunk_text": {"type": "text", "analyzer": "english"},
                    "doc_id": {"type": "keyword"},
                    "source_filename": {"type": "keyword"},
                    "policy_version": {"type": "keyword"},
                    "effective_date": {"type": "date", "format": "yyyy-MM-dd||strict_date_optional_time||epoch_millis", "ignore_malformed": True},
                    "chunk_index": {"type": "integer"},
                    "ingested_at": {"type": "date"},
                    "chunk_id": {"type": "keyword"},
                }
            },
        )
        logger.info("Created ElasticSearch index '%s'", ES_INDEX)
    else:
        logger.debug("ElasticSearch index '%s' already exists", ES_INDEX)


async def ingest_document(
    file_path: str,
    policy_version: str | None = None,
    effective_date: str | None = None,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    qdrant_host: str = "localhost",
    qdrant_port: int = 6333,
    es_host: str = "localhost",
    es_port: int = 9200,
    openai_api_key: str | None = None,
) -> int:
    """Ingest a document into Qdrant and ElasticSearch.

    Returns the number of chunks ingested.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Resolve policy version
    source_filename = path.name
    if not policy_version:
        policy_version = _extract_version_from_filename(source_filename) or "unknown"

    logger.info("Ingesting '%s' (version=%s, effective_date=%s)", source_filename, policy_version, effective_date)

    # Read document
    text = await asyncio.to_thread(_read_document, path)
    if not text.strip():
        raise ValueError(f"Document '{file_path}' is empty or could not be parsed.")

    # Chunk
    chunks = await chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
    logger.info("Split into %d chunks", len(chunks))

    # Embed
    embedder = AsyncEmbedder(api_key=openai_api_key)
    texts = [c["text"] for c in chunks]
    embeddings = await embedder.embed(texts)

    # Prepare metadata
    doc_id = str(uuid.uuid4())
    ingested_at = datetime.now(timezone.utc).isoformat()

    # Initialize clients
    qdrant = AsyncQdrantClient(host=qdrant_host, port=qdrant_port)
    es = AsyncElasticsearch([f"http://{es_host}:{es_port}"])

    try:
        await _ensure_qdrant_collection(qdrant)
        await _ensure_es_index(es)

        qdrant_points: list[PointStruct] = []
        es_docs: list[dict[str, Any]] = []

        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_id = f"{doc_id}_chunk_{chunk['chunk_index']}"
            metadata: dict[str, Any] = {
                "doc_id": doc_id,
                "source_filename": source_filename,
                "policy_version": policy_version,
                "effective_date": effective_date,
                "chunk_index": chunk["chunk_index"],
                "ingested_at": ingested_at,
                "chunk_text": chunk["text"],
                "chunk_id": chunk_id,
            }

            # Qdrant point — use UUID derived from chunk_id for stable ID
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))
            qdrant_points.append(
                PointStruct(id=point_id, vector=embedding, payload=metadata)
            )

            # ES document
            es_docs.append({"chunk_id": chunk_id, **metadata})

        # Batch upsert to Qdrant
        await qdrant.upsert(collection_name=COLLECTION_NAME, points=qdrant_points)
        logger.info("Upserted %d points to Qdrant", len(qdrant_points))

        # Bulk index to ElasticSearch
        bulk_body: list[Any] = []
        for doc in es_docs:
            bulk_body.append({"index": {"_index": ES_INDEX, "_id": doc["chunk_id"]}})
            bulk_body.append(doc)

        if bulk_body:
            response = await es.bulk(operations=bulk_body)
            if response.get("errors"):
                logger.warning("Some ES bulk operations had errors")

        await es.indices.refresh(index=ES_INDEX)
        logger.info("Indexed %d documents to ElasticSearch", len(es_docs))

    finally:
        await qdrant.close()
        await es.close()

    print(f"Ingested {len(chunks)} chunks from '{source_filename}'")
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest a policy document into the compliance platform."
    )
    parser.add_argument("--file", required=True, help="Path to PDF or text file")
    parser.add_argument("--policy-version", default=None, help="Policy version (e.g. v2.1)")
    parser.add_argument("--effective-date", default=None, help="Effective date (ISO 8601, e.g. 2024-01-01)")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    parser.add_argument("--qdrant-host", default=os.getenv("QDRANT_HOST", "localhost"))
    parser.add_argument("--qdrant-port", type=int, default=int(os.getenv("QDRANT_PORT", "6333")))
    parser.add_argument("--es-host", default=os.getenv("ES_HOST", "localhost"))
    parser.add_argument("--es-port", type=int, default=int(os.getenv("ES_PORT", "9200")))
    args = parser.parse_args()

    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        print("ERROR: OPENAI_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    asyncio.run(
        ingest_document(
            file_path=args.file,
            policy_version=args.policy_version,
            effective_date=args.effective_date,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            qdrant_host=args.qdrant_host,
            qdrant_port=args.qdrant_port,
            es_host=args.es_host,
            es_port=args.es_port,
            openai_api_key=openai_api_key,
        )
    )


if __name__ == "__main__":
    main()
