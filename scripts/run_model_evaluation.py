"""Run auditable real-model evaluations; never silently measure hash fallbacks.

python -m scripts.run_model_evaluation --task retrieval
python -m scripts.run_model_evaluation --task generation
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


async def run(task: str) -> None:
    import torch

    from app.config.settings import clear_settings_cache, get_settings
    from app.providers.deepseek import DeepSeekProvider
    from eval.runner import eval_generation, eval_retrieval

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    clear_settings_cache()
    settings = get_settings()
    if task == "generation":
        if not settings.llm_configured:
            raise RuntimeError("DeepSeek key missing; generation evaluation cannot proceed")
        # Cheap one-request preflight, before scheduling the full paid evaluation.
        provider = DeepSeekProvider(settings)
        try:
            response = await provider.generate(
                [{"role": "user", "content": 'Return JSON only: {"ok":true}'}],
                max_tokens=64,
                response_format={"type": "json_object"},
            )
            if json.loads(response.content).get("ok") is not True:
                raise RuntimeError("Model preflight did not return valid JSON")
            print("DeepSeek API preflight passed", flush=True)
        finally:
            await provider.aclose()
    started = datetime.now(UTC)
    result = await (eval_retrieval() if task == "retrieval" else eval_generation())
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "started_at": started.isoformat(),
        "task": task,
        "python": sys.version.split()[0],
        "platform": platform.system(),
        "model_ids": {
            "embedding": settings.local_embedding_model,
            "reranker": settings.cross_encoder_model,
            "llm": settings.deepseek_model,
        },
        "cached_model_revisions": {
            name: (
                Path.home()
                / ".cache/huggingface/hub"
                / ("models--" + name.replace("/", "--"))
                / "refs/main"
            )
            .read_text()
            .strip()
            for name in (settings.local_embedding_model, settings.cross_encoder_model)
        },
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "sentence-transformers", "numpy", "jieba")
        },
        "dataset_sha256": hashlib.sha256(
            (ROOT / "eval/dataset/rag_eval.jsonl").read_bytes()
        ).hexdigest(),
        "parameters": {
            "rrf_k": 60,
            "rerank_top_n": settings.rerank_top_n,
            "embedding_dim": settings.embedding_dim,
            "generation_path": "hybrid top-5, no Cross-Encoder or SelfRAGLoop; answer self-correction",
        },
        task: result,
    }
    output = ROOT / "eval" / f"verified-{task}-models.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output}", flush=True)
    if task == "retrieval":
        for system in result["systems"]:
            print(
                system["backend"],
                {
                    key: system[key]["mean"]
                    for key in ("precision_at_1", "recall_at_3", "hit_at_3", "mrr")
                },
                flush=True,
            )
    else:
        print({k: v for k, v in result.items() if k != "cases"}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("retrieval", "generation"), required=True)
    args = parser.parse_args()
    os.environ.update(
        APP_ENV="development",
        LOCAL_EMBEDDING_ENABLED="true",
        LOCAL_EMBEDDING_FORCE="true",
        LOCAL_EMBEDDING_DEVICE="cpu",
        LOCAL_EMBEDDING_MODEL="BAAI/bge-base-zh-v1.5",
        EMBEDDING_DIM="768",
        EMBEDDING_API_KEY="",
        EMBEDDING_BASE_URL="",
        CROSS_ENCODER_ENABLED="true",
        CROSS_ENCODER_FORCE="true",
        CROSS_ENCODER_DEVICE="cpu",
        CROSS_ENCODER_MODEL="BAAI/bge-reranker-base",
        UNSTRUCTURED_ENABLED="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        REQUIRE_REAL_MODELS="1",
        KNOWLEDGE_DIR=str(ROOT / "knowledge"),
    )
    asyncio.run(run(args.task))


if __name__ == "__main__":
    main()
