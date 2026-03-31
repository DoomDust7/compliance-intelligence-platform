"""Reciprocal Rank Fusion (RRF) for combining multiple ranked result lists."""

import logging
from typing import Any

logger = logging.getLogger(__name__)


def rrf_fusion(
    results_list: list[list[dict[str, Any]]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Combine multiple ranked result lists using Reciprocal Rank Fusion.

    RRF score formula: score(d) = sum_i( 1 / (k + rank_i(d)) )
    where rank is 1-indexed and k=60 (default from the original RRF paper).

    Args:
        results_list: List of ranked result lists. Each list contains dicts with
                      at minimum 'chunk_id', 'text', 'metadata' keys.
        k: RRF smoothing constant (default 60).

    Returns:
        Deduplicated, RRF-fused result list sorted by descending fused score.
        Each result has an added 'rrf_score' key.
    """
    # chunk_id → accumulated RRF score
    scores: dict[str, float] = {}
    # chunk_id → first-seen metadata/text (from whichever list ranked it highest)
    best_result: dict[str, dict[str, Any]] = {}

    for result_list in results_list:
        for rank, result in enumerate(result_list, start=1):
            chunk_id = result["chunk_id"]
            rrf_score = 1.0 / (k + rank)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + rrf_score

            # Keep the result dict from the source that ranked it first (highest)
            if chunk_id not in best_result:
                best_result[chunk_id] = result

    # Build fused output sorted by descending RRF score
    fused = []
    for chunk_id, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        entry = dict(best_result[chunk_id])
        entry["rrf_score"] = score
        fused.append(entry)

    logger.debug(
        "RRF fusion: %d input lists → %d unique chunks",
        len(results_list),
        len(fused),
    )
    return fused
