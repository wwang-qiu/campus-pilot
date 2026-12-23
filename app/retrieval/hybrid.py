"""Hybrid retriever fusing BM25 and dense vectors with RRF."""

from __future__ import annotations

import logging
import math
import time

from app.core.exceptions import RetrievalError
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.cache import RetrievalCache
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.vector import VectorRetriever
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)


class HybridRetriever:
    """BM25 + dense search, fused with RRF.

    Each retriever is allowed to fail independently. If both fail, raise.
    """

    def __init__(
        self,
        bm25: BM25Retriever,
        vector: VectorRetriever,
        *,
        rrf_k: int,
        cache: RetrievalCache | None = None,
        lexical_weight: float = 1.0,
        dense_weight: float = 1.0,
        candidate_k: int = 0,
    ) -> None:
        self._bm25 = bm25
        self._vector = vector
        self._rrf_k = rrf_k
        self._cache = cache
        if (
            any(not math.isfinite(w) or w < 0 for w in (lexical_weight, dense_weight))
            or lexical_weight + dense_weight <= 0
        ):
            raise ValueError("Retrieval weights must be nonnegative with a positive total")
        self._weights = [lexical_weight, dense_weight]
        self._candidate_k = candidate_k

    @property
    def backend(self) -> str:
        if self._weights[1] == 0:
            return "bm25"
        if self._weights[0] == 0:
            return "dense"
        return "hybrid"

    async def retrieve(self, query: str, *, top_k: int) -> list[RetrievedChunk]:
        if self._cache is not None:
            cached = await self._cache.get(query, top_k)
            if cached is not None:
                return cached
        started = time.perf_counter()
        lexical: list[RetrievedChunk] = []
        dense: list[RetrievedChunk] = []
        lexical_error: Exception | None = None
        dense_error: Exception | None = None
        candidates = max(top_k, self._candidate_k)
        try:
            lexical = self._bm25.search(query, top_k=candidates)
        except Exception as exc:  # BM25 is in-process; unexpected errors still isolated
            lexical_error = exc
            logger.exception("bm25_failed")
        try:
            dense = await self._vector.search(query, top_k=candidates)
        except Exception as exc:
            dense_error = exc
            logger.exception("vector_search_failed")
        if not lexical and not dense:
            raise RetrievalError("both lexical and dense retrievers failed") from (
                dense_error or lexical_error
            )
        weights = self._weights
        if not dense:
            weights = [1.0, 0.0]
        elif not lexical:
            weights = [0.0, 1.0]
        fused = reciprocal_rank_fusion([lexical, dense], k=self._rrf_k, weights=weights)
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "hybrid_retrieval_completed",
            extra={
                "top_k": top_k,
                "lexical": len(lexical),
                "dense": len(dense),
                "fused": len(fused),
                "latency_ms": round(elapsed_ms, 2),
            },
        )
        trimmed = fused[:top_k]
        if self._cache is not None:
            await self._cache.set(query, top_k, trimmed)
        return trimmed
