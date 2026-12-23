"""Select ranking parameters on development data; evaluate a frozen holdout once."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import DocumentReranker
from app.schemas.retrieval import RetrievedChunk
from eval.metrics import hit_at_k, mrr, precision_at_k, recall_at_k
from eval.runner import _unique_stems, load_jsonl

ROOT = Path(__file__).resolve().parents[1]
GRID = [
    {"lexical_weight": w, "prior_weight": p, "distinct_documents": d, "candidate_k": 8}
    for w in (0.0, 0.05, 0.15, 0.3, 0.5)
    for p in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
    for d in (False, True)
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class RecordedScores:
    def __init__(self, scores):
        self.scores = scores

    async def rerank(self, query, documents, *, top_n):
        values = [(i, self.scores[document]) for i, document in enumerate(documents)]
        return sorted(values, key=lambda item: item[1], reverse=True)[:top_n]


async def rank(row, config):
    lex = [RetrievedChunk.model_validate(c) for c in row["lexical"]]
    dense = [RetrievedChunk.model_validate(c) for c in row["dense"]]
    if config == "bm25":
        return lex[:5]
    if config == "dense":
        return dense[:5]
    if config == "legacy":
        candidates = reciprocal_rank_fusion([lex, dense], k=60)[:8]
        reranker = DocumentReranker(RecordedScores(row["ce_scores"]))
    else:
        candidates = reciprocal_rank_fusion(
            [lex, dense], k=60, weights=[config["lexical_weight"], 1 - config["lexical_weight"]]
        )[:8]
        reranker = DocumentReranker(
            RecordedScores(row["ce_scores"]),
            prior_weight=config["prior_weight"],
            distinct_documents=config["distinct_documents"],
        )
    return await reranker.rerank(row["query"], candidates, top_n=5)


async def evaluate(matrix, config):
    cases = []
    for row in matrix:
        chunks = await rank(row, config)
        predicted, gold = _unique_stems(chunks), set(row["relevant_doc_ids"])
        cases.append(
            {
                "id": row["id"],
                "query": row["query"],
                "relevant_doc_ids": sorted(gold),
                "retrieved_doc_ids": predicted,
                "chunk_ids": [c.chunk_id for c in chunks],
                "precision_at_1": precision_at_k(gold, predicted, 1),
                "recall_at_3": recall_at_k(gold, predicted, 3),
                "hit_at_3": hit_at_k(gold, predicted, 3),
                "mrr": mrr(gold, predicted),
            }
        )
    scores = {
        m: sum(c[m] for c in cases) / len(cases)
        for m in ("precision_at_1", "recall_at_3", "hit_at_3", "mrr")
    }
    return {"n": len(cases), **scores, "cases": cases}


async def build_matrix(rows, *, stage, configs):
    import torch

    from app.config.settings import Settings
    from app.providers.embeddings import build_embedding_provider
    from app.providers.reranker import CrossEncoderRerankProvider
    from app.retrieval.ingest import ingest_to_memory

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    settings = Settings(
        _env_file=None,
        app_env="development",
        local_embedding_enabled=True,
        local_embedding_device="cpu",
        embedding_dim=768,
        local_embedding_model="BAAI/bge-base-zh-v1.5",
        cross_encoder_enabled=True,
        cross_encoder_device="cpu",
        unstructured_enabled=False,
    )
    embedder = build_embedding_provider(settings)
    if embedder.backend == "hash":
        raise RuntimeError("Real BGE required")
    print(f"{stage}: indexing corpus with {embedder.backend}", flush=True)
    bm25, store, chunks = await ingest_to_memory(str(ROOT / "knowledge"), embedder, settings)
    vectors = await embedder.embed([row["query"] for row in rows])
    ce = CrossEncoderRerankProvider(settings)
    if not ce.available:
        raise RuntimeError(ce.load_error)
    matrix = []
    checkpoint = ROOT / "eval/reports" / f"{stage}-matrix-checkpoint.json"
    checkpoint.parent.mkdir(exist_ok=True, parents=True)
    for row, vector in zip(rows, vectors, strict=True):
        lex = bm25.search(row["query"], top_k=8)
        dense = store.search(vector, top_k=8)
        candidates = {c.chunk_id: c for c in reciprocal_rank_fusion([lex, dense], k=60)[:8]}
        for config in configs:
            fused = reciprocal_rank_fusion(
                [lex, dense], k=60, weights=[config["lexical_weight"], 1 - config["lexical_weight"]]
            )[:8]
            candidates.update({c.chunk_id: c for c in fused})
        pool = list(candidates.values())
        scored = await ce.rerank(row["query"], [c.content for c in pool], top_n=len(pool))
        scores = {pool[i].content: float(score) for i, score in scored}
        matrix.append(
            {
                **row,
                "lexical": [c.model_dump() for c in lex],
                "dense": [c.model_dump() for c in dense],
                "ce_scores": scores,
            }
        )
        save(checkpoint, matrix)
        print(
            f"{stage}: scored {len(matrix)}/{len(rows)} queries ({len(pool)} CE pairs)", flush=True
        )
    return matrix, {
        "chunk_count": len(chunks),
        "document_count": len({c.document_id for c in chunks}),
        "corpus_sha256": hashlib.sha256(
            json.dumps([(c.chunk_id, c.content) for c in chunks], ensure_ascii=False).encode()
        ).hexdigest(),
        "embedding": settings.local_embedding_model,
        "reranker": settings.cross_encoder_model,
        "torch": torch.__version__,
        "device": "cpu",
        "max_length": settings.cross_encoder_max_length,
    }


async def run(stage):
    dev_path, test_path = (
        ROOT / "eval/dataset/retrieval_dev.jsonl",
        ROOT / "eval/dataset/retrieval_holdout.jsonl",
    )
    plan_path, chosen_path = (
        ROOT / "eval/optimization-plan.json",
        ROOT / "eval/retrieval-selected.json",
    )
    plan = {
        "dev_sha256": digest(dev_path),
        "holdout_sha256": digest(test_path),
        "selection_objective": "0.4*P@1 + 0.4*R@3 + 0.2*MRR; ties prefer smaller CE contribution, then lower lexical weight",
        "grid": GRID,
        "candidate_k": 8,
        "context_k": 5,
        "holdout_provenance": "48 author-constructed questions, no real traffic or independent annotator; frozen before tuning",
        "gold_review": "Each holdout label includes a literal evidence anchor; no model results used to alter labels",
    }
    if plan_path.exists():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        assert all(
            existing[key] == value for key, value in plan.items()
        ), "Frozen experiment plan changed"
    else:
        save(plan_path, {**plan, "frozen_at": datetime.now(UTC).isoformat()})
    if stage == "dev":
        if (ROOT / "eval/optimization-holdout.json").exists():
            raise RuntimeError("Holdout already evaluated; no retuning on this test set")
        matrix, environment = await build_matrix(load_jsonl(dev_path), stage=stage, configs=GRID)
        save(
            ROOT / "eval/optimization-dev-matrix.json",
            {"environment": environment, "cases": matrix},
        )
        trials = []
        for config in GRID:
            result = await evaluate(matrix, config)
            objective = (
                0.4 * result["precision_at_1"] + 0.4 * result["recall_at_3"] + 0.2 * result["mrr"]
            )
            trials.append(
                {
                    "config": config,
                    "objective": objective,
                    **{k: v for k, v in result.items() if k != "cases"},
                }
            )
        best = max(
            trials,
            key=lambda r: (
                r["objective"],
                r["config"]["prior_weight"],
                -r["config"]["lexical_weight"],
            ),
        )
        save(
            chosen_path,
            {
                **best,
                "dev_sha256": digest(dev_path),
                "holdout_sha256": digest(test_path),
                "selected_at": datetime.now(UTC).isoformat(),
                "holdout_used_for_selection": False,
            },
        )
        baselines = {name: await evaluate(matrix, name) for name in ("bm25", "dense", "legacy")}
        save(
            ROOT / "eval/optimization-dev.json",
            {
                "environment": environment,
                "trials": trials,
                "selected": best,
                "baselines": baselines,
                "optimized": await evaluate(matrix, best["config"]),
            },
        )
        print("Selected on dev only:", best, flush=True)
    else:
        chosen = json.loads(chosen_path.read_text(encoding="utf-8"))
        assert chosen["holdout_sha256"] == digest(test_path)
        target = ROOT / "eval/optimization-holdout.json"
        if target.exists():
            print("Frozen holdout report already exists; not re-running or retuning", flush=True)
            return
        matrix, environment = await build_matrix(
            load_jsonl(test_path), stage=stage, configs=[chosen["config"]]
        )
        save(
            ROOT / "eval/optimization-holdout-matrix.json",
            {"environment": environment, "cases": matrix},
        )
        results = {name: await evaluate(matrix, name) for name in ("bm25", "dense", "legacy")}
        results["optimized"] = await evaluate(matrix, chosen["config"])
        save(
            target,
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "environment": environment,
                "holdout_sha256": digest(test_path),
                "dev_sha256": digest(dev_path),
                "selected": chosen,
                "results": results,
            },
        )
        print(
            {name: {k: v for k, v in r.items() if k != "cases"} for name, r in results.items()},
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["dev", "holdout"], required=True)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    asyncio.run(run(args.stage))


if __name__ == "__main__":
    main()
