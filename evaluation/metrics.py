"""Evaluation metrics for the compliance RAG pipeline."""

import re
import time
from typing import Any, Callable, TypeVar

T = TypeVar("T")


def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> float:
    """Compute Precision@K: fraction of top-K retrieved docs that are relevant.

    Args:
        retrieved_ids: Ordered list of retrieved chunk IDs.
        relevant_ids: Ground-truth relevant chunk IDs.
        k: Cutoff rank.

    Returns:
        Float in [0.0, 1.0].
    """
    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    hits = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return hits / k


def mean_reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> float:
    """Compute Mean Reciprocal Rank (MRR) for a single query.

    Returns 1/rank of the first relevant document, or 0.0 if none found.

    Args:
        retrieved_ids: Ordered list of retrieved chunk IDs.
        relevant_ids: Ground-truth relevant chunk IDs.

    Returns:
        Float in [0.0, 1.0].
    """
    relevant_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def measure_latency(func: Callable[..., T], *args: Any, **kwargs: Any) -> tuple[T, float]:
    """Measure wall-clock execution time of a synchronous callable.

    Args:
        func: Callable to invoke.
        *args, **kwargs: Arguments passed to func.

    Returns:
        Tuple of (result, latency_ms).
    """
    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return result, elapsed_ms


def faithfulness_score(answer: str, context_chunks: list[dict[str, Any]]) -> float:
    """Estimate faithfulness: are all inline citations backed by the provided context?

    Stub implementation: returns 1.0 if every [N] reference in the answer
    corresponds to a valid (1-indexed) context chunk; otherwise 0.0.

    Args:
        answer: Generated answer text (may contain [1], [2], etc.).
        context_chunks: The list of chunks passed to the generator.

    Returns:
        1.0 if all citations are valid, 0.0 otherwise.
    """
    cited = re.findall(r"\[(\d+)\]", answer)
    if not cited:
        return 1.0  # No citations — conservatively faithful

    n = len(context_chunks)
    for s in cited:
        idx = int(s)
        if idx < 1 or idx > n:
            return 0.0

    return 1.0
