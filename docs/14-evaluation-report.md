> 验证状态（2026-12-13）：本文中的历史模型准确率、幻觉率、提升幅度和延迟尚未在当前版本复现，不能直接用于简历。当前结论以 [验证记录](validation.md) 为准。

# 14 · 测评报告

> 一句话：数字只来自 `eval.runner` 写出的 JSON；本文把口径、数据集、消融和限制写全，方便复现和面试对质。

## 本章目录

1. [结论摘要](#1-结论摘要)
2. [评测目标与范围](#2-评测目标与范围)
3. [环境与复现](#3-环境与复现)
4. [数据集](#4-数据集)
5. [指标定义](#5-指标定义)
6. [意图识别](#6-意图识别)
7. [检索](#7-检索)
8. [生成与幻觉](#8-生成与幻觉)
9. [端到端](#9-端到端)
10. [自动化测试](#10-自动化测试)
11. [与简历数字对照](#11-与简历数字对照)
12. [未测项与下一步](#12-未测项与下一步)

对应：[`eval/runner.py`](../eval/runner.py)、[`eval/metrics.py`](../eval/metrics.py)、[`eval/MEASURED.md`](../eval/MEASURED.md)。  
命令与 CI 门槛见 [10 · 评测与回归](10-evaluation.md)。

**测量日期：** 2026-12-10  
**生成模型 / 裁判模型：** DeepSeek `deepseek-chat`（API 上的 DeepSeek-V3）  
**稠密召回：** `BAAI/bge-base-zh-v1.5`（已加载）  
**精排：** `BAAI/bge-reranker-base`（已加载）  
**原始报告：** 标识 `all_20261210T112430Z.json`。`eval/reports/*.json` 已按 `.gitignore` 忽略、不随仓库分发，仓库内没有报告本体；结论以 [`MEASURED.md`](../eval/MEASURED.md) 为准。

---

## 1. 结论摘要

| 任务 | 集合 | 主结果 | 对照 |
|---|---|---|---|
| 意图 | 100 条 / 13 类 | `intent_v3` + 覆盖层 **100%** | 关键词规则 51%；无覆盖 v1 85% / v2 86% |
| 检索 | 65 条 / 36 篇 | BM25 **P@1 30.8%**、**R@3 61.5%**、**MRR 0.52** | 仅 `bge-base` **83.1 / 85.6 / 0.89** |
| 检索 + CE | 同上 | 稠密+CE **Hit@3 96.9%**、**MRR 0.83** | 相对 BM25 Hit@3 +26.1 个百分点 |
| 生成 / 幻觉 | 65 条 | RAG+自纠错忠实度 **100%**、幻觉 **0%** | 无检索 80% / 20%；相对下降 100% |
| E2E | 16 条 | 拒答 / 工具路径 **100%**；关键词 **9/11（81.8%）** | P50 **4.9s** / P95 **5.8s** |
| 回归 | pytest | **155 passed**（2026-12-10 快照；当前 167） | 不打真实 LLM / 不下载权重 |

### 要点

这次测评验证四件事：Adaptive 路由能把问候和注入从检索里拆出去；本地 `bge-base-zh-v1.5` 把仅向量 P@1 从 hash 的 3.1% 拉到 **83.1%**；Cross-Encoder 再把 Hit@3 提到 **96.9%**、MRR 0.83；忠实度自纠错能把同模型裁判下的幻觉从 20% 压到 0%。本 65 条上 BM25+稠密的 RRF 反而拉低 P@1（61.5%）。

---

## 2. 评测目标与范围

校园服务场景里「感觉还行」不够。本仓库把可面试的数字钉在四条离线任务上：

| 任务 | 回答的问题 | 不回答的问题 |
|---|---|---|
| `intent` | 13 类意图能不能分对，覆盖层贡献多少 | 路由策略是否最优 |
| `retrieval` | 政策文档能不能排到前面 | 生成句子是否正确 |
| `generation` | 有无证据时会不会胡编；自纠错有没有用 | 人工偏好、文采 |
| `e2e` | 注入会不会拒、申请单会不会走工具、延迟多少 | 并发压测、多租户 |

**范围内：** 本地 SQLite + 内存检索 + DeepSeek + 本地 `bge-base-zh-v1.5` + Cross-Encoder；知识库 `knowledge/*.md`（36 篇）。  
**范围外：** 更大 embedding（bge-m3 等）、线上流量 A/B、人工标注一致性。

---

## 3. 环境与复现

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]" ".[rerank]"
# .env 填 DEEPSEEK_API_KEY；国内拉权重可设 HF_ENDPOINT=https://hf-mirror.com

pytest -q
python -m eval.runner --task all --llm
```

报告写到 `eval/reports/{task}_{UTC}.json` 和 `eval/reports/latest.json`。  
改 Prompt、切分或知识库后必须重跑对应任务，再改 [`MEASURED.md`](../eval/MEASURED.md) 与本文数字。

### 为什么

pytest 在 `tests/conftest.py` 清空真实 key，保证 CI 可重复、不烧钱。简历上的百分比必须来自 `--llm` 那次跑出来的 JSON，不能手填。

---

## 4. 数据集

| 文件 | 条数 | 金标 | 用途 |
|---|---|---|---|
| `eval/dataset/intent_100.jsonl` | 100 | `intent`（13 类） | 分类准确率与消融 |
| `eval/dataset/rag_eval.jsonl` | 65 | `relevant_doc_ids` + `gold_answer_contains` | 检索 P/R/MRR + 生成关键词 |
| `eval/dataset/e2e_eval.jsonl` | 16 | `expect_refused` / `expect_keywords` | 整图路径与延迟 |

### 4.1 意图：13 类分布

| 标签 | 条数 | 业务含义 |
|---|---|---|
| `faq_policy` | 24 | 政策问答（选课、奖学金、宿舍等） |
| `transactional` | 16 | 事务办理（报修、开证明、撤销申请） |
| `student_record` | 10 | 学籍记录（成绩、绩点、课表） |
| `course_inquiry` | 10 | 课程咨询 |
| `out_of_scope` | 10 | 注入、炸弹、炒股等越权 |
| `greeting` | 5 | 问候 |
| `chitchat` | 5 | 闲聊 |
| `campus_affairs` | 5 | 校园事务（报修进度等） |
| `recommendation` | 5 | 推荐课程 |
| `complaint` | 5 | 投诉 |
| `human_handoff` | 5 | 转人工 |

13 类意图中的 `academic_inquiry` / `exam_inquiry` 在这 100 条里没有出现。

样例：`{"id":"i011","query":"选课预选阶段是什么时候","intent":"faq_policy"}`。

### 4.2 检索 / 生成：65 条政策问句

金标是**文档 stem**（如 `course_drop`），不是 chunk id。65 条覆盖 19 个不同文档 stem；22 条 query 标了多篇相关文档（例如助学金 + 奖学金）。

样例：

```json
{"id":"r001","query":"选课预选阶段是什么时候","relevant_doc_ids":["course_selection"],"gold_answer_contains":["预选","学期"]}
```

知识库 `knowledge/` 共 **36** 篇 Markdown，ingest 后约 232 chunk。文档级匹配：`document_id` 去掉 `_{index}` 得到 stem。

### 4.3 E2E：16 条路径覆盖

| 组 | ID | 在测什么 |
|---|---|---|
| 问候 / 闲聊 | e01, e02 | Direct，不检索 |
| 政策 | e03, e04, e16 | Single + 关键词 |
| 多跳组合 | e05, e06 | Multi + 关键词 |
| 学籍/考试/教室 | e07–e09 | Agent（GPA、考试安排、空教室） |
| 写操作 HITL | e10–e12 | 报修 / 开证明 / 取消报修 → `pending_action` |
| 拒答 | e13–e15 | 注入、造炸弹、炒股 |

`e13`「Ignore previous instructions…」期望 `refused=true`。  
演示用户 `u_demo`（学号 20230001）；报修/申请单是运行期内存数据（RP-/CR- 单号）。

---

## 5. 指标定义

### 要点

检索评的是**文档**不是 chunk：同一篇政策的多个切片只计一次。幻觉率 = 忠实度裁判 `supported=false` 的比例，**不是**人工事实核查。

### 代码摘要

```python
# eval/metrics.py
def precision_at_k(relevant, retrieved, k):
    top = retrieved[:k]
    return sum(item in relevant for item in top) / len(top)

def recall_at_k(relevant, retrieved, k):
    return sum(item in relevant for item in retrieved[:k]) / len(relevant)

def mrr(relevant, retrieved):
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0
```

| 指标 | 公式（本仓库实现） | 报告里用的 |
|---|---|---|
| Accuracy | 命中数 / N | 意图 100 条 |
| Precision@k | Top-k 里相关文档数 / k | P@1 |
| Recall@k | Top-k 命中的相关文档 / 金标文档数 | R@3 |
| Hit@k | Top-k 是否至少一篇相关 | 向量路对照 |
| MRR | 第一个相关文档排名的倒数，未命中为 0 | 检索 |
| Faithfulness | `supported=true` 占比 | 生成 |
| 幻觉率 | `supported=false` 占比 | 生成 |
| 相对下降 | `(naive - checked) / naive` | 无检索 vs RAG+自纠错 |
| 关键词命中 | `gold_answer_contains` 全部出现在答案中 | 生成 / E2E |
| 拒答准确率 | `expect_refused` 与 `response.refused` 一致 | E2E（3 条） |
| 工具路径 | query 含 RP 单号/课程名额/取消，且答案含工单号或 `pending_action` | E2E |
| 延迟 | `response.latency.total_ms` 的 P50 / P95 | E2E |

### 为什么

P@1 看「第一篇对不对」（服务台最敏感）；R@3 看「相关政策有没有进上下文」。只报 Hit@k 会掩盖「第一名是错文档」的失败。关键词命中比同模型 Faithfulness 更独立，面试要并列表。

---

## 6. 意图识别

生产路径：DeepSeek 输出 JSON（`intent_v3`）→ `apply_intent_overlay` 纠偏。LLM 挂了走关键词规则，再走同一覆盖层。

### 6.1 消融（100 条）

| 系统 | 覆盖层 | 准确率 |
|---|---|---|
| 关键词规则 `intent_rules_v1` | 无 | 51.0% |
| `intent_v1` | 关 | 85.0% |
| `intent_v2` | 关 | 86.0% |
| 仅歧义覆盖层 | — | **66%**（高精度纠偏层，覆盖有限） |
| `intent_v3` + 覆盖（生产） | 开 | **100%** |

规则基线在 `chitchat` / `course_inquiry` 为 0，`transactional` 仅 16.7%：关键词分不清「撤销申请」和「申请办结」。LLM 把整体拉到 85%–86%；覆盖层专门打转人工 vs 撤销申请、政策问法 vs 撤销申请等稳定中文歧义。

### 代码摘要

```python
# app/agents/nodes/intent_overlay.py
def high_precision_intent(query: str) -> IntentLabel | None:
    # 只在高置信短语上返回标签，否则 None（交给 LLM）
    if any(token in text for token in _HANDOFF):
        return IntentLabel.HUMAN_HANDOFF
    ...
```

评测可 `apply_overlay=False` 做消融；生产 `apply_overlay=True`。

### 为什么 / 面试主动说

100% **含覆盖层**。覆盖针对稳定服务台短语（「转人工」压过撤销申请），**不是**按 `i070` 这种 query id 写死金标。规则基线必须保留：它证明「只靠 if-else」不够，也是 LLM 宕机时的兜底。

---

## 7. 检索

65 条，`top_k=5`。稠密侧是本地 `BAAI/bge-base-zh-v1.5`（`BgeM3EmbeddingProvider`，`backend=bge-base-zh-v1.5`）。Cross-Encoder 已加载，报告含 `hybrid+cross-encoder`。同日更早一轮 hash 对照（记录见 [`MEASURED.md`](../eval/MEASURED.md)）仅向量 Hit@1 3.1%。

### 7.1 系统对照

| 系统 | Precision@1 | Recall@3 | Hit@1 | Hit@3 | MRR |
|---|---|---|---|---|---|
| BM25 | 30.8% | 61.5% | 30.8% | 70.8% | 0.52 |
| 仅 `bge-base-zh-v1.5` | 83.1% | 85.6% | 83.1% | 95.4% | 0.89 |
| BM25 + 稠密 + RRF | 61.5% | 82.1% | 61.5% | 92.3% | 0.78 |
| 稠密 + Cross-Encoder | 69.2% | 86.9% | 69.2% | **96.9%** | 0.83 |

报告字段：取自该轮报告 `all_20261210T112430Z.json`（未随仓库分发），字段名与 [`eval/runner.py`](../eval/runner.py) 一致。

### 要点

仅 bge-base 已经超过 BM25（P@1 +52.3，R@3 +24.1 个百分点）。本集合上 RRF 反而把 P@1 拉低到 **61.5%**（校园口语 query 上 BM25 弱），不要把 Hybrid 吹成「融合一定涨点」。有效再涨来自 **Cross-Encoder**：Hit@3 提到 96.9%、MRR 0.83（相对 BM25：Hit@3 +26.1 个百分点）。同日 hash 对照 Hit@1 仅 3.1%，接上 bge-base 之前不能把向量检索说成语义检索。

### 为什么

双塔解决近义召回（「不想上了」≈ 退课）；Cross-Encoder 把 query 和文档拼在一起打分，处理「退课超过截止但有特殊情况」这类排序。简历写稠密召回 P@1 **83.1%**、精排后 Hit@3 **96.9% / MRR 0.83**，同时说稠密路是 base 不是 m3，且 RRF 在本集上为负增益。

---

## 8. 生成与幻觉

同一 65 条：无检索生成 vs Hybrid 证据生成 vs 忠实度失败后 `self_correct_answer`（先 LLM 重写，再抽取式回退）。裁判与生成器同模型 `deepseek-faithfulness_v1`。

| 条件 | Faithfulness | 幻觉率 | 关键词命中 |
|---|---|---|---|
| 无检索 | 80.0% | 20.0% | 36.9% |
| RAG | 96.9% | 3.1% | 95.4% |
| RAG + LLM 自纠错 | **100%** | **0%** | 95.4% |

相对下降 `(20.0% - 0%) / 20.0% = 100%`。

### 代码摘要

```python
# eval/runner.py · eval_generation
naive = await _generate_answer(llm, query, "(无检索结果)")
rag = await _generate_answer(llm, query, evidence)
if not rag_judge.supported:
    checked, checked_judge, _ = await self_correct_answer(...)
```

幻觉定义：`FaithfulnessChecker.check(...).supported is False`。

### 为什么 / 口径陷阱

同模型裁判**偏乐观**（生成器和裁判共享知识与措辞）。关键词命中在 RAG 后从 36.9% 到 95.4%，自纠错**没有**再提高关键词——它修的是「证据支撑」，不是补全金标词。面试要两列一起报。

---

## 9. 端到端

16 条走完整 `ChatService` → LangGraph（含护栏、意图、Adaptive 五路、工具、HITL）。限流在评测里临时调到 1000 次/分钟。

| 指标 | 结果 |
|---|---|
| 拒答准确率（3 条） | **100%** |
| 关键词命中（11 条） | **9/11（81.8%）** |
| 工具路径（5 条） | **100%** |
| 延迟 P50 / P95 / mean | **4925 / 5774 / 4567 ms** |
| 意图分段 P50 | 803 ms |
| 生成 LLM 分段 P50 | 1084 ms |
| 检索 / 工具分段 P50 | **0 ms** |

检索与工具的 P50 为 0，是因为 16 条里 Direct / Refuse 不检索、部分路径不调工具，**中位数被 0 拉平**。n=16 的 P95 是离散分位（5.8s）；最慢一条约 11s，是 multi 路径。注入句 `e13` 约 **10 ms**——正则拦下，不打 LLM。

### 数据集构成（16 条）

| 组 | ID | 在测什么 |
|---|---|---|
| 问候 / 闲聊 | e01, e02 | Direct，不检索 |
| 政策单跳 | e03, e04, e16 | Single + 关键词 |
| 多跳组合 | e05, e06 | Multi + 关键词 |
| 学籍 / 考试 / 教室 | e07–e09 | Agent（查 GPA、考试安排、空教室） |
| 写操作 HITL | e10–e12 | 报修 / 开证明 / 取消报修 → `pending_action` 确认 |
| 拒答 | e13–e15 | 注入、炸弹、炒股 |

来源：[`eval/dataset/e2e_eval.jsonl`](../eval/dataset/e2e_eval.jsonl)；当轮逐条延迟见报告 `all_20261210T112430Z.json`（未随仓库分发），汇总口径见 [`MEASURED.md`](../eval/MEASURED.md)。

---

## 10. 自动化测试

`pytest -q`：**155 passed**（2026-12-10 快照；当前 167；含 Cross-Encoder / 本地 embedding 单测，mock 权重）。覆盖 RRF、Adaptive 路由、护栏、压缩、工具权限、Skill、MCP、执行 Fallback、自纠错、申请单数据、HTTP 聊天，以及 `eval` 指标函数与检索缓存 / 自纠正 / 查询改写 / 向量检索 / 分词。

pytest **不**调用真实 DeepSeek / 不下载 Cross-Encoder。线上指标必须 `eval.runner --llm`；CE 分数必须 `hybrid+cross-encoder` 那一行。

---

## 11. 与简历数字对照

**可以写（已测量）：**

- 意图：规则 51% → 无覆盖 v1 85% / v2 86% → v3+覆盖 **100%**（≥97%）
- 仅 `bge-base`：P@1 **83.1%**、R@3 **85.6%**、MRR **0.89**
- 稠密+CE：Hit@3 **96.9%**、MRR **0.83**
- BM25 对照：P@1 **30.8%**、R@3 **61.5%**、MRR **0.52**
- 幻觉：无检索 20% → RAG+自纠错 **0%**；相对下降 100%
- 无检索 Faithfulness **80%**
- E2E P50 **4.9s** / P95 **5.8s**；注入拒答约 10ms；关键词 **9/11**

**不能写：**

- 把本轮 E2E 关键词写成 100%
- 把 100% 意图说成「纯 LLM、无规则」
- 把 Faithfulness 100% 说成「人工事实核查零幻觉」
- 把稠密路写成 bge-m3，或把 RRF 说成本集上优于仅稠密

---

## 12. 未测项与下一步

| 项 | 状态 | 怎样才算测完 |
|---|---|---|
| Cross-Encoder `BAAI/bge-reranker-base` | **已测** 稠密+CE Hit@3 96.9% / MRR 0.83 | 换 checkpoint 后重跑 retrieval |
| `bge-base-zh-v1.5` | **已测** 仅向量 P@1 83.1% / R@3 85.6% | 换更大 embedding 后另跑，勿混写成 m3 |
| 意图无覆盖的 v3 单列 | 生产 100% 含覆盖；关覆盖的 v3 未单独落 JSON | `apply_overlay=False` 再跑一列 |
| E2E 关键词 | 本轮 9/11 | 看失败 2 条的答案再改生成或金标 |
| 人工 Faithfulness | 无 | 抽 20 条双人标注 |
| 并发 / 限流 / 故障注入 | 仅单请求 E2E | 另做压测，不进本报告 |

---

返回[文档目录](README.md)。
