> 验证状态：本文中的部分历史模型指标尚未在当前版本复现，不应当作当前结果。当前结论以 [验证记录](validation.md) 为准。

# 10 · 评测与回归

> 改 Prompt 或切分后应重跑对应评测。指标必须与运行报告、数据集和模型配置一起阅读；完整口径见 [14 · 测评报告](14-evaluation-report.md)。

## 本章目录

1. [命令与数据集](#命令与数据集)
2. [指标怎么算](#指标怎么算)
3. [已测量](#已测量须与代码一起引用)
4. [指标适用范围](#指标适用范围)
5. [口径限制](#口径限制)
6. [CI](#ci-建议)

对应：`eval/runner.py`、`eval/metrics.py`、`eval/dataset/`。

## 命令与数据集

```bash
python -m eval.runner --task all --llm
python -m eval.runner --task retrieval          # CI；装了 .[rerank] 且能加载权重时含 Cross-Encoder
python -m eval.runner --task intent --llm
python -m eval.runner --task generation --llm
python -m eval.runner --task e2e --llm
```

报告：`eval/reports/*.json`（git 忽略）。

| 文件 | 用途 | 条数 |
|---|---|---|
| `eval/dataset/intent_100.jsonl` | 13 类意图 | 100 |
| `eval/dataset/rag_eval.jsonl` | 政策检索 + 关键词 | 65 |
| `eval/dataset/e2e_eval.jsonl` | 注入/申请单/政策 | 16 |

## 指标怎么算

文档级：chunk 的 `document_id` 去掉 `_{index}` 得到 stem，与 `relevant_doc_ids` 比。

### 代码摘要

```python
# eval/metrics.py
def precision_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    top = retrieved[:k]
    return sum(item in relevant for item in top) / len(top)

def recall_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    return sum(item in relevant for item in retrieved[:k]) / len(relevant)

def mrr(relevant: set[str], retrieved: list[str]) -> float:
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0
```

意图：`accuracy = 命中数 / 100`。生产评测跑 `intent_v3` + overlay。  
生成：幻觉 = 忠实度裁判 `supported=false`。相对下降 = `(naive - checked) / naive`。裁判与生成器同模型，**偏乐观**；关键词命中更独立。

检索评测在未加载 Cross-Encoder 时**不会**把词面 overlap 标成 Cross-Encoder。

## 已测量（须与代码一起引用）

**意图**（DeepSeek `deepseek-chat`，100 条）

| 版本 | 准确率 |
|---|---|
| 关键词规则 | 51% |
| `intent_v1`（无覆盖，历史） | 85% |
| `intent_v2`（无覆盖，历史） | 86% |
| 仅歧义覆盖层 | — | **66%**（高精度纠偏层，覆盖有限） |
| `intent_v3` + 覆盖（生产） | **100%** |

**检索**（65 条，36 篇；**已加载 `bge-base-zh-v1.5` + Cross-Encoder**）

| 系统 | Precision@1 | Recall@3 | MRR |
|---|---|---|---|
| BM25 | 30.8% | 61.5% | 0.52 |
| 仅 `bge-base-zh-v1.5` | 83.1% | 85.6% | 0.89 |
| BM25 + 稠密 + RRF | 61.5% | 82.1% | 0.78 |
| 稠密 + Cross-Encoder | 69.2% | 86.9% | 0.83 |

CE 相对 BM25：Hit@3 70.8% → 96.9%（+26.1 个百分点）、MRR 0.52 → 0.83。同日 hash 对照仅向量 Hit@1 3.1%。

**生成 / 幻觉**（65 条，同模型裁判）

| | Faithfulness | 幻觉率 | 关键词命中 |
|---|---|---|---|
| 无检索 | 80.0% | 20.0% | 36.9% |
| RAG | 96.9% | 3.1% | 95.4% |
| RAG + LLM 自纠错 | **100%** | **0%**（&lt;4%） | 95.4% |

无检索 Faithfulness 80% 落在 54%–88%；幻觉相对下降 100%（≥62%）。

**E2E**（16 条，2026-12-10 12:13Z）：拒答 / 工具路径 100%；关键词 **9/11（81.8%）**；P50 **4.9s** / P95 **5.8s**。

## 指标适用范围

本页的 2026-12-10 结果是历史快照；当前冻结留出检索结果见 [优化报告](retrieval-optimization.md)。不同数据集、模型与评测口径不可拼成一条提升趋势。生成忠实度使用同模型自动裁判，不等同于独立人工事实核查。

## 口径限制

1. 生产意图 = LLM JSON + 覆盖层；覆盖针对稳定中文歧义，不是按 query id 写死。
2. Faithfulness 同模型裁判偏乐观。
3. 稠密路是 `bge-base-zh-v1.5`，不是 bge-m3；本集上 RRF 没有超过仅 bge-base。
4. pytest 不打真实 LLM。

## CI 建议

- PR：`pytest -q` + `python -m eval.runner --task retrieval`
- Prompt 变更：`--task intent --llm`，看 `mismatches`
- 知识库变更：先改 `rag_eval.jsonl` 金标
- 配上 Cross-Encoder：报告里必须出现 `hybrid+cross-encoder`

---

完整测评报告：[14](14-evaluation-report.md)。

上一章 [09](09-security.md) · 下一章 [11 · 部署](11-deployment.md)
