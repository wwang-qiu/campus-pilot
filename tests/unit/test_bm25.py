from app.core.enums import DocumentCategory
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.chunking import chunk_markdown, stable_chunk_id


def test_chunk_ids_are_stable() -> None:
    text = "## A\n\nhello world\n\n## B\n\nsecond section about course selection"
    once = chunk_markdown(
        text,
        document_id="course_drop_policy",
        title="t",
        category=DocumentCategory.ACADEMIC,
        source="x",
    )
    twice = chunk_markdown(
        text,
        document_id="course_drop_policy",
        title="t",
        category=DocumentCategory.ACADEMIC,
        source="x",
    )
    assert [c.chunk_id for c in once] == [c.chunk_id for c in twice]
    assert once[0].chunk_id == stable_chunk_id("course_drop_policy", 0)


def test_bm25_ranks_lexical_match() -> None:
    chunks = chunk_markdown(
        "## 退课\n\n退课超过两周不再受理。质量问题仍可退课。\n\n## 补考\n\n满59补考。",
        document_id="doc",
        title="policy",
        category=DocumentCategory.ACADEMIC,
        source="x",
    )
    retriever = BM25Retriever(chunks)
    hits = retriever.search("退课 记W", top_k=2)
    assert hits
    assert "退课" in hits[0].content or "退课申请" in hits[0].content
