"""OpenAI GPT-4o-mini answer generation with citation-backed prompting."""

import logging
import re
from typing import Any

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

MODEL = "gpt-4o-mini"
NO_CONTEXT_ANSWER = "No relevant policy found for this query."

SYSTEM_PROMPT = """You are a compliance intelligence assistant specializing in regulatory and policy analysis.

Your task is to answer questions using ONLY the provided policy context. Follow these rules:

1. Base your answer exclusively on the numbered context passages provided.
2. Cite sources inline using their number in square brackets, e.g. [1], [2], or [1][3].
3. If multiple passages support a claim, cite all of them.
4. If the context does not contain enough information to answer, say so clearly.
5. Do NOT hallucinate, invent, or extrapolate beyond what the context explicitly states.
6. Write in a professional, precise tone suitable for compliance officers.
"""


class Generator:
    def __init__(self, api_key: str | None = None) -> None:
        self._client = AsyncOpenAI(api_key=api_key)

    async def generate(
        self, query: str, chunks: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Generate a citation-backed answer from retrieved chunks.

        Args:
            query: The user's compliance question.
            chunks: List of retrieved chunk dicts with keys:
                    text, metadata (source_filename, policy_version, effective_date, chunk_index).

        Returns:
            Dict with keys: answer (str), citations (list), model_used (str).
        """
        if not chunks:
            return {
                "answer": NO_CONTEXT_ANSWER,
                "citations": [],
                "model_used": MODEL,
            }

        # Build numbered context block
        context_lines = []
        for i, chunk in enumerate(chunks, start=1):
            meta = chunk.get("metadata", {})
            source = meta.get("source_filename", "unknown")
            version = meta.get("policy_version", "unknown")
            eff_date = meta.get("effective_date") or "N/A"
            text = chunk.get("text", "")
            context_lines.append(
                f"[{i}] {text} (Source: {source}, {version}, effective {eff_date})"
            )

        context_block = "\n\n".join(context_lines)
        user_prompt = f"Context:\n{context_block}\n\nQuestion: {query}"

        logger.debug("Sending query to %s with %d context chunks", MODEL, len(chunks))

        response = await self._client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )

        answer = response.choices[0].message.content or NO_CONTEXT_ANSWER

        # Extract cited indices from answer text (e.g. [1], [2][3])
        cited_indices = _extract_cited_indices(answer, len(chunks))

        # Build citation objects for each cited chunk
        citations = []
        for idx in cited_indices:
            chunk = chunks[idx - 1]  # 1-indexed
            meta = chunk.get("metadata", {})
            citations.append({
                "chunk_index": meta.get("chunk_index", idx - 1),
                "source_filename": meta.get("source_filename", "unknown"),
                "policy_version": meta.get("policy_version", "unknown"),
                "effective_date": meta.get("effective_date"),
                "chunk_text": chunk.get("text", ""),
            })

        logger.info(
            "Generated answer (%d chars) with %d citations", len(answer), len(citations)
        )

        return {
            "answer": answer,
            "citations": citations,
            "model_used": MODEL,
        }


def _extract_cited_indices(answer: str, max_index: int) -> list[int]:
    """Parse all [N] references from the answer text.

    Returns a deduplicated, ordered list of 1-indexed citation numbers
    that are within valid range [1, max_index].
    """
    raw = re.findall(r"\[(\d+)\]", answer)
    seen = set()
    ordered = []
    for s in raw:
        n = int(s)
        if 1 <= n <= max_index and n not in seen:
            seen.add(n)
            ordered.append(n)
    return ordered
