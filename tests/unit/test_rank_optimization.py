import pytest

from app.retrieval.cache import cache_key
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import DocumentReranker, select_context
from app.schemas.retrieval import RetrievedChunk


def chunk(identifier, doc=None):
    return RetrievedChunk(
        chunk_id=identifier,
        document_id=doc or identifier,
        title=identifier,
        content=identifier,
        score=10.0,
    )


def test_zero_weight_does_not_pollute_dense_ranking():
    lexical = [chunk("noise"), chunk("answer")]
    dense = [chunk("answer"), chunk("other")]
    ranked = reciprocal_rank_fusion([lexical, dense], weights=[0, 1])
    assert [c.chunk_id for c in ranked] == ["answer", "other"]
    assert dense[0].score == 10.0


@pytest.mark.parametrize("weights", [[1], [-1, 1], [0, 0], [float("nan"), 1]])
def test_invalid_fusion_weights_fail_explicitly(weights):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[chunk("a")], [chunk("b")]], weights=weights)


def test_diversity_keeps_best_chunk_before_duplicate_evidence():
    original = [chunk("a1", "a"), chunk("a2", "a"), chunk("b1", "b")]
    result = select_context(original, 3, distinct_documents=True)
    assert [c.chunk_id for c in result] == ["a1", "b1", "a2"]
    assert [c.rank for c in result] == [1, 2, 3]
    assert original[0].rank is None


class ReverseReranker:
    async def rerank(self, query, documents, *, top_n):
        return [(i, float(i)) for i in range(len(documents) - 1, -1, -1)][:top_n]


@pytest.mark.asyncio
async def test_prior_can_protect_retrieval_order_from_bad_ce():
    original = [chunk("answer"), chunk("noise")]
    plain = await DocumentReranker(ReverseReranker()).rerank("q", original, top_n=2)
    protected = await DocumentReranker(ReverseReranker(), prior_weight=0.9).rerank(
        "q", original, top_n=2
    )
    assert plain[0].chunk_id == "noise"
    assert protected[0].chunk_id == "answer"


@pytest.mark.asyncio
async def test_disabled_ce_does_not_invoke_provider():
    class MustNotRun:
        async def rerank(self, *args, **kwargs):
            raise AssertionError("CE must not run when prior_weight=1")

    result = await DocumentReranker(MustNotRun(), prior_weight=1).rerank("q", [chunk("a")], top_n=1)
    assert result[0].chunk_id == "a"


@pytest.mark.asyncio
async def test_zero_lexical_weight_still_falls_back_when_dense_fails():
    class Lexical:
        def search(self, query, *, top_k):
            assert top_k == 8
            return [chunk("a"), chunk("b"), chunk("c")]

    class BrokenDense:
        async def search(self, query, *, top_k):
            raise RuntimeError("unavailable")

    retriever = HybridRetriever(
        Lexical(), BrokenDense(), rrf_k=60, lexical_weight=0, dense_weight=1, candidate_k=8
    )
    result = await retriever.retrieve("q", top_k=2)
    assert [c.chunk_id for c in result] == ["a", "b"]


def test_cache_namespace_changes_with_retrieval_configuration():
    assert cache_key("q", 3, namespace="old") != cache_key("q", 3, namespace="new")
