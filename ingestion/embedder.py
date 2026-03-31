"""OpenAI embedding wrapper using text-embedding-3-small (1536 dims)."""

import logging
from typing import Any

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
BATCH_SIZE = 100


class AsyncEmbedder:
    def __init__(self, api_key: str | None = None) -> None:
        self._client = AsyncOpenAI(api_key=api_key)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts in batches. Returns a list of 1536-dim vectors."""
        if not texts:
            return []

        all_embeddings: list[list[float]] = []

        for batch_start in range(0, len(texts), BATCH_SIZE):
            batch = texts[batch_start : batch_start + BATCH_SIZE]
            # Replace newlines to improve embedding quality (OpenAI recommendation)
            cleaned = [t.replace("\n", " ") for t in batch]

            response = await self._client.embeddings.create(
                input=cleaned,
                model=EMBEDDING_MODEL,
            )

            # Results are returned in order
            batch_embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
            all_embeddings.extend(batch_embeddings)
            logger.debug("Embedded batch of %d texts", len(batch))

        return all_embeddings

    async def embed_one(self, text: str) -> list[float]:
        """Embed a single text string."""
        results = await self.embed([text])
        return results[0]
