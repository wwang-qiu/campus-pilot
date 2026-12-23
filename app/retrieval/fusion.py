"""Reciprocal Rank Fusion.

RRF(d) = sum_i 1 / (k + rank_i(d))

k=60 is the original Cormack, Clarke, Buettcher default. We use rank rather
than raw scores because BM25 and cosine are not on the same scale.
Duplicate chunk_ids are merged; first-seen metadata wins, scores are fused.
"""

from __future__ import annotations

import math

from app.core.constants import DEFAULT_RRF_K
from app.schemas.retrieval import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    *,
    k: int = DEFAULT_RRF_K,
    weights: list[float] | None = None,
) -> list[RetrievedChunk]:
    if k <= 0:
        raise ValueError("RRF k must be positive")
    resolved = weights if weights is not None else [1.0] * len(ranked_lists)
    if len(resolved) != len(ranked_lists) or any(not math.isfinite(w) or w < 0 for w in resolved):
        raise ValueError("RRF weights must be finite, nonnegative and match the lists")
    if resolved and not any(resolved):
        raise ValueError("At least one RRF weight must be positive")
    scores: dict[str, float] = {}
    canonical: dict[str, RetrievedChunk] = {}
    for ranked, weight in zip(ranked_lists, resolved, strict=True):
        if weight == 0:
            continue
        for rank_position, chunk in enumerate(ranked, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + weight / (k + rank_position)
            if chunk.chunk_id not in canonical:
                canonical[chunk.chunk_id] = chunk.model_copy(deep=True)
    fused = []
    for chunk_id, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
        chunk = canonical[chunk_id]
        chunk.score = score
        chunk.source = "rrf"
        fused.append(chunk)
    for index, chunk in enumerate(fused, start=1):
        chunk.rank = index
    return fused
