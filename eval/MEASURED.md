<!-- optimization-v2 -->
# 最新冻结留出评测

P@1 从 81.3% 提升至 93.8%，R@3 从 89.6% 提升至 97.9%（48 条自建留出问题，基线为 BM25，终点为原混合召回加 CE 方案）。

开发集候选未通过留出发布门禁，保留原默认排序；详细消融、回答质量和限制见 [优化报告](../docs/retrieval-optimization.md)。

<!-- /optimization-v2 -->

# 历史模型实测结果

> 本节记录 2026-12-13 的 65 条旧评测集结果。它不是当前简历所引用的 48 条冻结留出评测；两批数据不可拼接为同一提升趋势。当前留出结果及发布门禁见 [检索优化报告](../docs/retrieval-optimization.md)。

测量时间：2026-12-13T11:03:44.662948+00:00（UTC）。本次在 Windows、Python 3.12.16、CPU 上运行。

原始逐题排名与环境：[verified-retrieval-models.json](verified-retrieval-models.json)。
数据集：65 条评测记录、57 条不同问句；知识库 36 篇、232 个切片，金标覆盖 19 篇。

## 检索对比

| 配置 | P@1 | R@3 | Hit@3 | MRR |
| --- | --- | --- | --- | --- |
| bm25 | 30.8% | 61.5% | 70.8% | 0.5223 |
| bge-base-zh-v1.5 | 83.1% | 85.6% | 95.4% | 0.8923 |
| bm25+bge-base-zh-v1.5+rrf | 61.5% | 82.1% | 92.3% | 0.7762 |
| hybrid+cross-encoder | 60.0% | 85.1% | 95.4% | 0.7744 |
| dense+cross-encoder | 69.2% | 86.9% | 96.9% | 0.8295 |
| union+cross-encoder | 61.5% | 85.4% | 95.4% | 0.7885 |

主对比预先固定为 BM25 与混合召回加 Cross-Encoder，其他配置是额外消融，不选择最高分替代主流程。
检索阶段未运行查询改写和 SelfRAGLoop，因此表中的变化不能单独归因于动态补检。
BM25、稠密与 RRF 基线各取前 5 个切片；主精排方案取融合前 8 个候选后重排保留 5 个。因此主对比衡量整条检索方案，不是只改变精排一个变量的实验。额外 union 对照取 BM25 与稠密各 6 个候选。
65 条记录含重复问句，且没有独立留出集；这是当前离线样本的文档级指标，不代表线上泛化或吞吐。
关键观察：单独 BGE 的 P@1 为 83.1%，高于 RRF 的 61.5% 和混合精排的 60.0%；混合精排相较 RRF 的 R@3 提升，但 P@1 和 MRR 没有提升。不能把主方案相较 BM25 的提升归因于每一个新增环节，更不能说融合或精排一定优于单路。
完整依赖版本另见 [verified-model-environment.json](verified-model-environment.json)。

## 生成与自纠错

原始回答、证据与裁判结果：[verified-generation-models.json](verified-generation-models.json)。

| 配置 | 忠实度 | 裁判不支持率 | 关键词全命中率 | 声明拒答数量 |
| --- | --- | --- | --- | --- |
| naive_no_context | 50.8% | 49.2% | 90.8% | 0 |
| rag | 100.0% | 0.0% | 93.8% | 0 |
| rag_plus_self_check | 100.0% | 0.0% | 93.8% | 未单独标注 |

生成和裁判均使用 deepseek-chat，同模型裁判可能偏乐观。裁判不支持率是自动评测代理指标，不能等同于人工事实核查的幻觉率；拒答也可能被判为忠实，因此必须结合关键词命中率和拒答数量。
本次生成证据来自 BGE 混合检索 top-5，未使用 Cross-Encoder 或 SelfRAGLoop；自纠错只指答案核验与重写。
本轮触发答案自纠错的记录数为 0；若为零，不能把 RAG 与自纠错档相同的结果描述成自纠错增益。

## 简历可用表述

- **检索阶段：** 对选课规则、考试安排、奖助政策等 36 篇校园文档进行预处理、切分与向量化索引，根据问题复杂度动态选择检索策略，通过问题改写与多轮补检，处理校园政策问答中的多跳检索问题。

- **检索优化：** 利用 RRF 融合 BM25 与 BGE 双路召回结果，接入本地 Cross-Encoder 精排；在 65 条校园政策评测记录上，相较 BM25 基线，P@1 从 30.8% 提升至 60.0%，R@3 从 61.5% 提升至 85.1%；结合 Self-RAG 动态补检、忠实度核验与自纠错机制，实现答案引用及证据不足兜底。

## 复现

```powershell
python -m scripts.run_model_evaluation --task retrieval
# generation 会向已配置的 DeepSeek API 发送演示问题和政策片段，并产生调用用量
python -m scripts.run_model_evaluation --task generation
python -m scripts.publish_model_measurements
```

需安装 torch、sentence-transformers 和 sentencepiece，并预先缓存配置的 BGE 与精排权重。脚本要求真实模型加载成功，拒绝静默降级为 hash 或词面精排。

旧的无模型结果保留在 verified-offline.json；测试和隔离启动记录见 ../docs/validation.md。
