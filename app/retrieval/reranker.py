"""Document reranking over fused retrieval results."""

from __future__ import annotations

from app.providers.base import RerankProvider
from app.retrieval.fusion import reciprocal_rank_fusion
from app.schemas.retrieval import RetrievedChunk


class DocumentReranker:
    def __init__(
        self,
        provider: RerankProvider,
        *,
        prior_weight: float = 0.0,
        distinct_documents: bool = False,
    ) -> None:
        if not 0 <= prior_weight <= 1:
            raise ValueError("prior_weight must be between zero and one")
        self._provider = provider
        self._prior_weight = prior_weight
        self._distinct_documents = distinct_documents

    @property
    def backend(self) -> str:
        if self._prior_weight == 1:
            return "retrieval-prior"
        return getattr(self._provider, "backend", "unknown")

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        if top_n <= 0:
            return []
        if self._prior_weight == 1:
            return select_context(chunks, top_n, distinct_documents=self._distinct_documents)
        documents = [chunk.content for chunk in chunks]
        count = (
            len(chunks)
            if self._prior_weight or self._distinct_documents
            else min(top_n, len(chunks))
        )
        ranked = await self._provider.rerank(query, documents, top_n=count)
        results: list[RetrievedChunk] = []
        for new_rank, (original_index, score) in enumerate(ranked, start=1):
            chunk = chunks[original_index].model_copy(deep=True)
            chunk.score = score
            chunk.rank = new_rank
            chunk.source = "rerank"
            chunk.metadata["cross_encoder_score"] = str(score)
            results.append(chunk)
        if self._prior_weight:
            results = reciprocal_rank_fusion(
                [chunks, results],
                k=60,
                weights=[self._prior_weight, 1 - self._prior_weight],
            )
        return select_context(results, top_n, distinct_documents=self._distinct_documents)


def select_context(
    chunks: list[RetrievedChunk], top_n: int, *, distinct_documents: bool
) -> list[RetrievedChunk]:
    """Promote one best chunk per document before spending slots on duplicates."""
    ordered = list(chunks)
    if distinct_documents:
        first, rest, seen = [], [], set()
        for chunk in ordered:
            if chunk.document_id in seen:
                rest.append(chunk)
            else:
                first.append(chunk)
                seen.add(chunk.document_id)
        ordered = first + rest
    result = [c.model_copy(deep=True) for c in ordered[: max(top_n, 0)]]
    for rank, chunk in enumerate(result, 1):
        chunk.rank = rank
    return result
