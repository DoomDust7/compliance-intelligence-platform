"""Token-aware text chunking using tiktoken (cl100k_base encoding)."""

import asyncio
import logging
from typing import Any

import tiktoken

logger = logging.getLogger(__name__)

_ENCODING = None


def _get_encoding() -> tiktoken.Encoding:
    global _ENCODING
    if _ENCODING is None:
        _ENCODING = tiktoken.get_encoding("cl100k_base")
    return _ENCODING


def _chunk_text_sync(text: str, chunk_size: int = 512, overlap: int = 64) -> list[dict[str, Any]]:
    """Split text into overlapping token windows.

    Returns a list of dicts with keys: chunk_index, text, token_count.
    """
    enc = _get_encoding()
    tokens = enc.encode(text)
    total_tokens = len(tokens)

    if total_tokens == 0:
        return []

    stride = chunk_size - overlap
    if stride <= 0:
        raise ValueError(f"overlap ({overlap}) must be less than chunk_size ({chunk_size})")

    chunks = []
    start = 0
    chunk_index = 0

    while start < total_tokens:
        end = min(start + chunk_size, total_tokens)
        window_tokens = tokens[start:end]
        chunk_text = enc.decode(window_tokens)
        chunks.append({
            "chunk_index": chunk_index,
            "text": chunk_text,
            "token_count": len(window_tokens),
        })
        chunk_index += 1

        if end == total_tokens:
            break
        start += stride

    logger.debug("Chunked text into %d chunks (chunk_size=%d, overlap=%d)", len(chunks), chunk_size, overlap)
    return chunks


async def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[dict[str, Any]]:
    """Async wrapper: runs chunking in a thread to avoid blocking the event loop."""
    return await asyncio.to_thread(_chunk_text_sync, text, chunk_size, overlap)
