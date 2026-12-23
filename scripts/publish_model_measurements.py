"""Validate raw ranking cases and publish measured resume numbers."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def main() -> None:
    path = ROOT / "eval/verified-retrieval-models.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    result = raw["retrieval"]
    assert result["dense_backend"] == "bge-base-zh-v1.5"
    assert result["cross_encoder_available"] is True
    systems = {s["backend"]: s for s in result["systems"]}
    for system in systems.values():
        cases = system["cases"]
        assert len(cases) == result["n"] == 65
        assert len({case["id"] for case in cases}) == 65
        for case in cases:
            ranked, relevant = case["retrieved_doc_ids"], set(case["relevant_doc_ids"])
            assert len(ranked) == len(set(ranked))
            expected_p = float(bool(ranked and ranked[0] in relevant))
            expected_r = len(set(ranked[:3]) & relevant) / len(relevant)
            assert case["precision_at_1"] == expected_p
            assert case["recall_at_3"] == expected_r
        for metric in ("precision_at_1", "recall_at_3", "hit_at_3", "mrr"):
            assert system[metric]["mean"] == round(sum(c[metric] for c in cases) / 65, 4)
    bm25 = systems["bm25"]
    primary = systems["hybrid+cross-encoder"]
    p0, p1 = bm25["precision_at_1"]["mean"], primary["precision_at_1"]["mean"]
    r0, r1 = bm25["recall_at_3"]["mean"], primary["recall_at_3"]["mean"]
    if p1 > p0 and r1 > r0:
        comparison = f"P@1 从 {pct(p0)} 提升至 {pct(p1)}，R@3 从 {pct(r0)} 提升至 {pct(r1)}"
    else:
        comparison = f"P@1 为 {pct(p1)}、R@3 为 {pct(r1)}（BM25 基线分别为 {pct(p0)}、{pct(r0)}）"
    retrieval_bullet = (
        "**检索阶段：** 对选课规则、考试安排、奖助政策等 36 篇校园文档进行预处理、切分与向量化索引，"
        "根据问题复杂度动态选择检索策略，通过问题改写与多轮补检，处理校园政策问答中的多跳检索问题。"
    )
    optimization_bullet = (
        "**检索优化：** 利用 RRF 融合 BM25 与 BGE 双路召回结果，接入本地 Cross-Encoder 精排；"
        f"在 65 条校园政策评测记录上，相较 BM25 基线，{comparison}；"
        "结合 Self-RAG 动态补检、忠实度核验与自纠错机制，实现答案引用及证据不足兜底。"
    )
    text = [
        "# 当前模型实测结果",
        "",
        f"测量时间：{raw['generated_at']}（UTC）。本次在 Windows、Python {raw['python']}、CPU 上运行。",
        "",
        "原始逐题排名与环境：[verified-retrieval-models.json](verified-retrieval-models.json)。",
        f"数据集：{result['n']} 条评测记录、{result['unique_query_count']} 条不同问句；"
        f"知识库 {result['document_count']} 篇、{result['chunk_count']} 个切片，金标覆盖 {result['gold_document_count']} 篇。",
        "",
        "## 检索对比",
        "",
        "| 配置 | P@1 | R@3 | Hit@3 | MRR |",
        "| --- | --- | --- | --- | --- |",
    ]
    for system in systems.values():
        means = {
            metric: sum(c[metric] for c in system["cases"]) / len(system["cases"])
            for metric in ("precision_at_1", "recall_at_3", "hit_at_3")
        }
        text.append(
            f"| {system['backend']} | {pct(means['precision_at_1'])} | "
            f"{pct(means['recall_at_3'])} | {pct(means['hit_at_3'])} | "
            f"{system['mrr']['mean']:.4f} |"
        )
    text += [
        "",
        "主对比预先固定为 BM25 与混合召回加 Cross-Encoder，其他配置是额外消融，不选择最高分替代主流程。",
        "检索阶段未运行查询改写和 SelfRAGLoop，因此表中的变化不能单独归因于动态补检。",
        "BM25、稠密与 RRF 基线各取前 5 个切片；主精排方案取融合前 8 个候选后重排保留 5 个。"
        "因此主对比衡量整条检索方案，不是只改变精排一个变量的实验。额外 union 对照取 BM25 与稠密各 6 个候选。",
        "65 条记录含重复问句，且没有独立留出集；这是当前离线样本的文档级指标，不代表线上泛化或吞吐。",
        "关键观察：单独 BGE 的 P@1 为 83.1%，高于 RRF 的 61.5% 和混合精排的 60.0%；"
        "混合精排相较 RRF 的 R@3 提升，但 P@1 和 MRR 没有提升。不能把主方案相较 BM25 的提升"
        "归因于每一个新增环节，更不能说融合或精排一定优于单路。",
        "完整依赖版本另见 [verified-model-environment.json](verified-model-environment.json)。",
        "",
    ]
    generation_path = ROOT / "eval/verified-generation-models.json"
    if generation_path.exists():
        graw = json.loads(generation_path.read_text(encoding="utf-8"))
        generation = graw["generation"]
        assert generation["n"] == len(generation["cases"]) == 65
        assert graw["dataset_sha256"] == raw["dataset_sha256"]
        for label, name in [
            ("naive", "naive_no_context"),
            ("rag", "rag"),
            ("self_checked", "rag_plus_self_check"),
        ]:
            supported = sum(c[label]["judge"]["supported"] for c in generation["cases"])
            assert generation[name]["faithfulness"] == round(supported / 65, 4)
            assert not any(
                c[label]["judge"]["rationale"] == "checker_unavailable" for c in generation["cases"]
            )
        text += [
            "## 生成与自纠错",
            "",
            "原始回答、证据与裁判结果：[verified-generation-models.json](verified-generation-models.json)。",
            "",
            "| 配置 | 忠实度 | 裁判不支持率 | 关键词全命中率 | 声明拒答数量 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name in ("naive_no_context", "rag", "rag_plus_self_check"):
            values = generation[name]
            text.append(
                f"| {name} | {pct(values['faithfulness'])} | {pct(values['hallucination_rate'])} | "
                f"{pct(values['keyword_hit'])} | {values.get('declared_refusal_count', '未单独标注')} |"
            )
        text += [
            "",
            "生成和裁判均使用 deepseek-chat，同模型裁判可能偏乐观。裁判不支持率是自动评测代理指标，"
            "不能等同于人工事实核查的幻觉率；拒答也可能被判为忠实，因此必须结合关键词命中率和拒答数量。",
            "本次生成证据来自 BGE 混合检索 top-5，未使用 Cross-Encoder 或 SelfRAGLoop；自纠错只指答案核验与重写。",
            f"本轮触发答案自纠错的记录数为 {sum(not c['rag']['judge']['supported'] for c in generation['cases'])}；"
            "若为零，不能把 RAG 与自纠错档相同的结果描述成自纠错增益。",
            "",
        ]
    else:
        text += [
            "## 生成评测",
            "",
            "本次生成测量尚未形成完整报告，不能引用忠实度或幻觉率数字。",
            "",
        ]
    text += [
        "## 简历可用表述",
        "",
        "- " + retrieval_bullet,
        "",
        "- " + optimization_bullet,
        "",
        "## 复现",
        "",
        "```powershell",
        "python -m scripts.run_model_evaluation --task retrieval",
        "# generation 会向已配置的 DeepSeek API 发送演示问题和政策片段，并产生调用用量",
        "python -m scripts.run_model_evaluation --task generation",
        "python -m scripts.publish_model_measurements",
        "```",
        "",
        "需安装 torch、sentence-transformers 和 sentencepiece，并预先缓存配置的 BGE 与精排权重。"
        "脚本要求真实模型加载成功，拒绝静默降级为 hash 或词面精排。",
        "",
        "旧的无模型结果保留在 verified-offline.json；测试和隔离启动记录见 ../docs/validation.md。",
        "",
    ]
    (ROOT / "eval/MEASURED.md").write_text("\n".join(text), encoding="utf-8")
    (ROOT / "docs/resume-project.md").write_text(
        "# Campus-Pilot 校园智能问答与事务服务系统\n\n"
        "**项目概述：** 面向校园政策咨询与学生事务，结合意图路由、混合检索与工具调用，"
        "提供选课咨询、奖助政策问答和校园事务模拟服务。\n\n"
        "- **架构设计：** 基于 LangGraph 编排状态机、规划器与执行器，结合 DeepSeek 意图识别、"
        "规则覆盖和复杂度判断，实现五路策略分流。\n\n- "
        + retrieval_bullet
        + "\n\n- "
        + optimization_bullet
        + "\n\n"
        "- **上下文压缩与记忆管理：** 实现 128k Token 预算与三级压缩模块，在预算利用率达到 "
        "50%、70%、85% 时，依次触发工具结果截断、历史窗口裁剪与动态摘要。\n\n"
        "- **工具与安全：** 通过 Skill 收缩校园模拟工具范围，统一 Function Calling Schema 与 MCP 风格代理；"
        "结合读工具降级、写操作权限校验、人工确认和幂等控制，约束误调用与重复执行风险。\n\n"
        "指标来自当前 65 条离线记录，含重复问句、无独立留出集；不能外推到真实校园流量。详见 "
        "[评测记录](../eval/MEASURED.md)。\n",
        encoding="utf-8",
    )
    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    if "<!-- verified-model-metrics -->" not in readme:
        position = readme.index('<a id="quickstart"></a>')
        readme = (
            readme[:position]
            + (
                "<!-- verified-model-metrics -->\n"
                "**本次模型实测可用表述：**\n\n- " + optimization_bullet + "\n\n"
                "完整配置、对比和限制见 [实测记录](eval/MEASURED.md)，完整简历段落见 "
                "[简历表述](docs/resume-project.md)。\n<!-- /verified-model-metrics -->\n\n"
            )
            + readme[position:]
        )
    else:
        import re

        readme = re.sub(
            r"<!-- verified-model-metrics -->.*?<!-- /verified-model-metrics -->",
            "<!-- verified-model-metrics -->\n**本次模型实测可用表述：**\n\n- "
            + optimization_bullet
            + "\n\n完整配置、对比和限制见 [实测记录](eval/MEASURED.md)。\n<!-- /verified-model-metrics -->",
            readme,
            flags=re.S,
        )
    readme = readme.replace(
        "旧材料中的模型评测数字缺少本仓库可核查的原始报告，已从首页与简历段落撤下。",
        "本次真实 BGE 与 Cross-Encoder 的逐题报告已保存；缺少当前报告支撑的历史数字仍不采用。",
    )
    readme_path.write_text(readme, encoding="utf-8")
    validation_path = ROOT / "docs/validation.md"
    validation = validation_path.read_text(encoding="utf-8")
    banner = (
        "> 后续模型实测更新：已完成真实 BGE 与 Cross-Encoder 检索对比，以及 DeepSeek 生成评测。"
        "最新结果见 [实测记录](../eval/MEASURED.md)。下文无模型结果保留为首次验证快照。\n\n"
    )
    if not validation.startswith("> 后续模型实测更新："):
        validation_path.write_text(banner + validation, encoding="utf-8")
    print(optimization_bullet)
    print("Validated raw cases and updated eval/MEASURED.md, docs/resume-project.md, README.md")


if __name__ == "__main__":
    main()
