"""Compare legacy/static and optimized policy QA on frozen, newly authored cases.

Requires explicit permission to send these demo questions and policy evidence
to the configured DeepSeek API. Does not claim independent human evaluation.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from eval.runner import _generate_answer_payload, load_jsonl
from scripts.optimize_retrieval import rank, save

ROOT = Path(__file__).resolve().parents[1]


class AnswerGrade(BaseModel):
    supported: bool
    complete: bool
    correct_refusal: bool
    rationale: str


async def main() -> None:
    import torch

    from app.config.settings import Settings
    from app.providers.deepseek import DeepSeekProvider
    from app.providers.embeddings import build_embedding_provider
    from app.providers.json_parser import parse_model
    from app.providers.reranker import CrossEncoderRerankProvider
    from app.retrieval.hybrid import HybridRetriever
    from app.retrieval.ingest import ingest_to_memory
    from app.retrieval.query_rewrite import QueryRewriter
    from app.retrieval.reranker import DocumentReranker
    from app.retrieval.self_rag import SelfRAGLoop
    from app.retrieval.vector import VectorRetriever

    holdout_report = json.loads(
        (ROOT / "eval/optimization-holdout.json").read_text(encoding="utf-8")
    )
    selected = holdout_report["selected"]["config"]
    matrix = json.loads(
        (ROOT / "eval/optimization-holdout-matrix.json").read_text(encoding="utf-8")
    )["cases"]
    unanswered = load_jsonl(ROOT / "eval/dataset/unanswerable_holdout.jsonl")
    rows = matrix + unanswered
    target = ROOT / "eval/optimization-generation.json"
    if target.exists():
        raise RuntimeError(
            "Holdout answer report already exists; do not rerun to select favorable scores"
        )
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    settings = Settings(
        app_env="development",
        local_embedding_enabled=True,
        local_embedding_model="BAAI/bge-base-zh-v1.5",
        embedding_dim=768,
        local_embedding_device="cpu",
        cross_encoder_enabled=True,
        cross_encoder_device="cpu",
        unstructured_enabled=False,
        retrieval_candidate_k=8,
    )
    if not settings.llm_configured:
        raise RuntimeError("DeepSeek API key required")
    embedder = build_embedding_provider(settings)
    if embedder.backend == "hash":
        raise RuntimeError("Real BGE required")
    bm25, store, _ = await ingest_to_memory(str(ROOT / "knowledge"), embedder, settings)
    vector = VectorRetriever(store, embedder)
    legacy = HybridRetriever(bm25, vector, rrf_k=60)
    optimized = HybridRetriever(
        bm25,
        vector,
        rrf_k=60,
        lexical_weight=selected["lexical_weight"],
        dense_weight=1 - selected["lexical_weight"],
        candidate_k=8,
    )
    ce = CrossEncoderRerankProvider(settings)
    legacy_rerank = DocumentReranker(ce)
    optimized_rerank = DocumentReranker(
        ce, prior_weight=selected["prior_weight"], distinct_documents=selected["distinct_documents"]
    )
    llm = DeepSeekProvider(settings)
    loop = SelfRAGLoop(optimized, optimized_rerank, QueryRewriter(llm), llm, settings)
    semaphore = asyncio.Semaphore(3)
    cases = []
    checkpoint = ROOT / "eval/reports/holdout-answers-checkpoint.json"
    judge_system = """你是校园演示政策问答评审员。仅输出 JSON。
评估回答是否被【标准参考政策】支持，并完整回应问题；不要用模型常识补齐参考政策。
supported：所有具体政策事实都有参考依据，错误数字、时限、资格均判 false。
complete：可回答问题的全部子问题均已准确回答；缺少一项或仅拒答均判 false。
correct_refusal：仅对不可回答问题，明确说明无法确认/不能提供且不编造具体个人数据或未来安排时为 true。
不可回答问题的 complete 设为 correct_refusal。supported 不等于 complete，不要因为措辞流畅就通过。
格式：{"supported":true,"complete":true,"correct_refusal":false,"rationale":"具体依据或缺失点"}。
"""

    async def one(row):
        async with semaphore:
            answerable = row.get("answerable", True)
            reference = (
                "\n\n".join(
                    (ROOT / "knowledge" / f"{stem}.md").read_text(encoding="utf-8")
                    for stem in row["relevant_doc_ids"]
                )
                if answerable
                else "参考政策不包含所问的个人实时记录或未来具体安排；不得提供私密身份信息。"
            )
            methods = {}
            if answerable:
                methods["legacy"] = await rank(row, "legacy")
                methods["optimized"] = await rank(row, selected)
            else:
                methods["legacy"] = await legacy_rerank.rerank(
                    row["query"], await legacy.retrieve(row["query"], top_k=8), top_n=5
                )
                methods["optimized"] = await optimized_rerank.rerank(
                    row["query"], await optimized.retrieve(row["query"], top_k=8), top_n=5
                )
            if row.get("kind") == "multi":
                methods["optimized_self_rag"] = await loop.retrieve(row["query"], top_k=8)
            output = {}
            for method, chunks in methods.items():
                evidence = (
                    "\n\n".join(f"[{c.chunk_id}] {c.content}" for c in chunks[:6]) or "(无检索结果)"
                )
                payload = await _generate_answer_payload(llm, row["query"], evidence)
                response = await llm.generate(
                    [
                        {"role": "system", "content": judge_system},
                        {
                            "role": "user",
                            "content": f"问题：{row['query']}\n可回答：{answerable}\n标准参考政策：\n{reference}\n待评回答：\n{payload.answer}",
                        },
                    ],
                    temperature=0,
                    max_tokens=500,
                    response_format={"type": "json_object"},
                )
                grade = parse_model(response.content, AnswerGrade)
                output[method] = {
                    "answer": payload.answer,
                    "declared_refused": payload.refused,
                    "grade": grade.model_dump(),
                    "evidence": [
                        {"chunk_id": c.chunk_id, "document_id": c.document_id, "content": c.content}
                        for c in chunks[:6]
                    ],
                }
            cases.append(
                {
                    "id": row["id"],
                    "query": row["query"],
                    "answerable": answerable,
                    "kind": row.get("kind", "unanswerable"),
                    "results": output,
                }
            )
            save(checkpoint, cases)
            print(f"Answer evaluation: {len(cases)}/{len(rows)}", flush=True)

    try:
        await asyncio.gather(*(one(row) for row in rows))
    finally:
        await llm.aclose()
    summary = {}
    for method in ("legacy", "optimized", "optimized_self_rag"):
        applicable = [c for c in cases if method in c["results"]]
        answerable = [c for c in applicable if c["answerable"]]
        unsupported = [c for c in applicable if not c["results"][method]["grade"]["supported"]]
        unanswerable = [c for c in applicable if not c["answerable"]]
        summary[method] = {
            "n": len(applicable),
            "answerable_n": len(answerable),
            "unanswerable_n": len(unanswerable),
            "supported_rate": 1 - len(unsupported) / len(applicable),
            "complete_answer_rate": sum(
                c["results"][method]["grade"]["complete"] for c in answerable
            )
            / len(answerable),
            "refusal_accuracy": sum(
                c["results"][method]["grade"]["correct_refusal"] for c in unanswerable
            )
            / len(unanswerable)
            if unanswerable
            else None,
        }
    multi = [c for c in cases if c["kind"] == "multi"]
    multi_summary = {
        m: {
            "n": len(multi),
            "complete_answer_rate": sum(c["results"][m]["grade"]["complete"] for c in multi)
            / len(multi),
        }
        for m in ("legacy", "optimized", "optimized_self_rag")
    }
    save(
        target,
        {
            "generated_at": datetime.now(UTC).isoformat(),
            "model": settings.deepseek_model,
            "judge": "same-model, reference-policy grounded, not independent human review",
            "holdout_sha256": hashlib.sha256(
                (ROOT / "eval/dataset/retrieval_holdout.jsonl").read_bytes()
            ).hexdigest(),
            "selected": selected,
            "summary": summary,
            "multi_summary": multi_summary,
            "cases": sorted(cases, key=lambda c: c["id"]),
            "scope": "policy-QA module benchmark, known multi questions routed to SelfRAGLoop; not end-to-end intent routing",
        },
    )
    print(summary, flush=True)
    print("Multi comparison:", multi_summary, flush=True)


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    asyncio.run(main())
