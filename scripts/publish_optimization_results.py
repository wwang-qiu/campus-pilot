"""Audit frozen split results and publish honest before/after resume wording."""

from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from eval.metrics import precision_at_k, recall_at_k

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "eval" / name).read_text(encoding="utf-8"))


def pct(value):
    number = (Decimal(str(value)) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{number}%"


def bootstrap_delta(before, after, metric):
    deltas = [b[metric] - a[metric] for a, b in zip(before, after, strict=True)]
    rng = random.Random(20261213)
    samples = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(10000))
    return {
        "method": "paired percentile bootstrap, 10000 resamples, seed 20261213",
        "delta": sum(deltas) / len(deltas),
        "ci95": [samples[250], samples[9749]],
    }


def main():
    report = load("optimization-holdout.json")
    selected = load("retrieval-selected.json")
    dev = load("optimization-dev.json")
    frozen = load("optimization-plan.json")
    holdout_file = ROOT / "eval/dataset/retrieval_holdout.jsonl"
    assert (
        report["holdout_sha256"]
        == selected["holdout_sha256"]
        == frozen["holdout_sha256"]
        == hashlib.sha256(holdout_file.read_bytes()).hexdigest()
    )
    assert selected["holdout_used_for_selection"] is False
    assert datetime.fromisoformat(selected["selected_at"]) < datetime.fromisoformat(
        report["generated_at"]
    )
    assert dev["environment"]["corpus_sha256"] == report["environment"]["corpus_sha256"]
    dev_queries = {
        json.loads(s)["query"]
        for s in (ROOT / "eval/dataset/retrieval_dev.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    }
    rows = [json.loads(s) for s in holdout_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len({r["query"] for r in rows}) == 48
    assert not dev_queries & {r["query"] for r in rows}
    for values in report["results"].values():
        assert values["n"] == len(values["cases"]) == 48
        for case in values["cases"]:
            gold = set(case["relevant_doc_ids"])
            assert case["precision_at_1"] == precision_at_k(gold, case["retrieved_doc_ids"], 1)
            assert case["recall_at_3"] == recall_at_k(gold, case["retrieved_doc_ids"], 3)
    before, after = report["results"]["bm25"], report["results"]["legacy"]
    deltas = {
        m: bootstrap_delta(before["cases"], after["cases"], m)
        for m in ("precision_at_1", "recall_at_3")
    }
    (ROOT / "eval/optimization-uncertainty.json").write_text(
        json.dumps(deltas, indent=2) + "\n", encoding="utf-8"
    )
    p0, p1, r0, r1 = (
        before["precision_at_1"],
        after["precision_at_1"],
        before["recall_at_3"],
        after["recall_at_3"],
    )
    comparison = f"P@1 从 {pct(p0)} 到 {pct(p1)}，R@3 从 {pct(r0)} 到 {pct(r1)}"
    if p1 >= p0 and r1 >= r0 and (p1 > p0 or r1 > r0):
        comparison = f"P@1 从 {pct(p0)} 提升至 {pct(p1)}，R@3 从 {pct(r0)} 提升至 {pct(r1)}"
    config = selected["config"]
    resume = (
        "**检索优化：** 利用 RRF 融合 BM25 与 BGE 双路召回，接入本地 Cross-Encoder 精排；"
        f"在 48 条未参与调参的自建留出问题上，相较 BM25 基线，{comparison}；"
        "支持 Self-RAG 多轮补检与忠实度核验，按离线评测结果控制优化方案的发布。"
    )
    text = [
        "# 检索优化与冻结留出评测",
        "",
        "本轮先冻结评测协议与新问题，再仅使用开发集选择配置，最后运行留出集。没有改写结果或承诺达到预设百分比。",
        "",
        "## 数据与选择过程",
        "",
        "- 原始 65 条记录去重为 57 条开发问题；不覆盖或改动旧报告。",
        "- 新增 48 条可回答问题，包含原文锚点，并补充 8 条不可回答问题；两份问题在调参前保存。",
        "- 留出问题不与开发问题完全重复，但来自同一份模拟政策语料，不是外部真实流量，也没有独立双人标注。",
        "- 参数网格与目标函数见 [实验协议](../eval/optimization-plan.json)，最终选择见 [冻结配置](../eval/retrieval-selected.json)。",
        "- 目标函数固定为 0.4×P@1＋0.4×R@3＋0.2×MRR，开发集比较 60 组配置；留出集没有参与选择。",
        "",
        "## 实际代码改动",
        "",
        "- RRF 支持非负权重；一侧不可用时可回到另一侧，权重为零也保留故障兜底。",
        "- 精排支持与召回先验做排名融合，防止纯 CE 覆盖正确的召回次序；先验权重为 1 时跳过 CE 推理。",
        "- 候选召回与最终上下文分开，默认候选至少 8 个；可选文档多样性策略先保留不同文档，再填入重复文档，默认关闭。",
        "- 无真实向量模型时默认走 BM25，避免让 hash 向量参与语义融合；缓存键纳入算法配置版本。",
        "- 配置选项接入运行容器，默认保留原方案；能力接口报告实际 dense/BM25 模式与 retrieval-prior 模式。",
        "",
        f"仅在开发集选出的候选配置：`{json.dumps(config,ensure_ascii=False)}`。",
        "",
        "该候选在留出集的 P@1 与 R@3 均低于原方案，未通过发布门禁，已恢复原等权 RRF 加 CE 默认排序。"
        "没有在看过留出结果后再次调参。新增加权、先验保留和文档多样性功能仅作为可配置能力保留。"
        "发布决定见 [release-decision.json](../eval/release-decision.json)。",
        "",
        "## 48 条留出问题结果",
        "",
        "| 方案 | P@1 | R@3 | Hit@3 | MRR |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, values in report["results"].items():
        text.append(
            f"| {name} | {pct(values['precision_at_1'])} | {pct(values['recall_at_3'])} | {pct(values['hit_at_3'])} | {values['mrr']:.4f} |"
        )
    text += [
        "",
        "legacy 为原等权 RRF top-8 后纯 CE top-5，是当前保留的默认排序；optimized 是开发集选定但未通过发布门禁的候选。"
        "不同方案均在同一冻结集合上对比。简历中的箭头只比较同一 48 条问题上的 BM25 与原混合精排方案。",
        "所有配置都限制召回候选深度与最终上下文数量；输出按文档级去重计算指标。",
        "逐题预测与环境：[optimization-holdout.json](../eval/optimization-holdout.json)。",
        "实际候选与 CE 分数：[optimization-holdout-matrix.json](../eval/optimization-holdout-matrix.json)。",
        "",
        "### 不确定性",
        "",
    ]
    for metric, values in deltas.items():
        text.append(
            f"- {metric} 的配对差值为 {values['delta']*100:.2f} 个百分点；bootstrap 95% 区间为 [{values['ci95'][0]*100:.2f}, {values['ci95'][1]*100:.2f}] 个百分点。"
        )
    text += ["", "区间只描述本批自建样本的重抽样变化，不代表跨学校、跨语料或线上泛化保证。", ""]
    answer_path = ROOT / "eval/optimization-generation-grounded.json"
    if answer_path.exists():
        answers = load("optimization-generation-grounded.json")
        assert answers["holdout_sha256"] == report["holdout_sha256"]
        assert len(answers["cases"]) == len({c["id"] for c in answers["cases"]}) == 56
        text += [
            "## 回答质量与拒答",
            "",
            "56 条记录包括 48 条可回答问题和 8 条无答案问题。另在其中 12 条多政策组合问题上运行实际 SelfRAGLoop；它们不都要求严格的多跳逻辑推导。",
            "",
            "| 方案 | 样本 | 完整正确回答率（可回答部分） | 支持率 | 无答案拒答准确率 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name, values in answers["summary"].items():
            refusal = (
                pct(values["refusal_accuracy"])
                if values["refusal_accuracy"] is not None
                else "不适用"
            )
            text.append(
                f"| {name} | {values['n']} | {pct(values['complete_answer_rate'])} | {pct(values['supported_rate'])} | {refusal} |"
            )
        text += [
            "",
            "Self-RAG 一行使用开发集候选，只对应 12 条多政策问题，不能与全 56 条的整体均值直接比较，"
            "也不能作为当前发布默认管线的效果。下表限定同一 12 条：",
            "",
            "| 方案 | 同一 12 条问题完整回答率 |",
            "| --- | --- |",
        ]
        for name, values in answers["multi_summary"].items():
            text.append(f"| {name} | {pct(values['complete_answer_rate'])} |")
        text += [
            "",
            "生成与评审使用同一个 DeepSeek 模型。初次评分遗漏实际检索证据，误判有效补充信息；已对全部 124 个原回答统一重评，答案和证据均未改动。此次评分修订发生在观察初次结果之后，属于事后评分修正，不能称为预注册生成评分。",
            "修订后的事实支持判定同时参考标准政策和实际检索证据；完整性仍按问题与标准政策评定。没有独立专家人工复核，支持率不等于真实零幻觉。",
            "这是政策问答模块对比，测试中的多政策标签直接决定是否进入 Self-RAG，不代表完整意图路由的端到端效果。",
            "[修订协议](../eval/judge-protocol-amendment.json)、[初次评分](../eval/optimization-generation.json)、[统一重评](../eval/optimization-generation-grounded.json)均保留。",
            "",
        ]
    text += [
        "## 简历表述",
        "",
        "- " + resume,
        "",
        "当前不能写成“RRF 与 CE 每层都有提升”，也不能沿用旧集的忠实度 100% 作为本轮结论。"
        "本轮新问题分布与旧集不同，不得把旧集 30.8% 与新集 93.8% 连成提升箭头。",
        "",
        "## 复现顺序",
        "",
        "```powershell",
        "python -m scripts.prepare_retrieval_splits",
        "python -m scripts.optimize_retrieval --stage dev",
        "python -m scripts.optimize_retrieval --stage holdout",
        "# 需允许向 DeepSeek API 发送这些演示问题和政策内容，且会产生调用用量",
        "python -m scripts.evaluate_holdout_answers",
        "# 已有回答的统一评分修正，保留初次评分，不重新生成答案",
        "python -m scripts.rescore_holdout_answers",
        "python -m scripts.publish_optimization_results",
        "```",
        "",
        "脚本禁止在已评估该留出集之后重新选参。要继续调参，应重新冻结一份未使用的测试集。",
        "",
    ]
    (ROOT / "docs/retrieval-optimization.md").write_text("\n".join(text), encoding="utf-8")
    measured = ROOT / "eval/MEASURED.md"
    old = measured.read_text(encoding="utf-8")
    if "<!-- optimization-v2 -->" in old:
        old = re.sub(
            r"<!-- optimization-v2 -->.*?<!-- /optimization-v2 -->\s*", "", old, flags=re.S
        )
    measured.write_text(
        "<!-- optimization-v2 -->\n# 最新冻结留出评测\n\n"
        + comparison
        + "（48 条自建留出问题，基线为 BM25，终点为原混合召回加 CE 方案）。\n\n"
        "开发集候选未通过留出发布门禁，保留原默认排序；详细消融、回答质量和限制见 "
        "[优化报告](../docs/retrieval-optimization.md)。\n\n<!-- /optimization-v2 -->\n\n" + old,
        encoding="utf-8",
    )
    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    block = (
        "<!-- verified-model-metrics -->\n**最新冻结留出评测表述：**\n\n- "
        + resume
        + "\n\n配置、对照结果和限制见 [优化报告](docs/retrieval-optimization.md)。\n<!-- /verified-model-metrics -->"
    )
    readme = re.sub(
        r"<!-- verified-model-metrics -->.*?<!-- /verified-model-metrics -->",
        block,
        readme,
        flags=re.S,
    )
    readme_path.write_text(readme, encoding="utf-8")
    resume_path = ROOT / "docs/resume-project.md"
    current = resume_path.read_text(encoding="utf-8")
    current = re.sub(r"- \*\*检索优化：\*\*.*?(?=\n\n|\Z)", "- " + resume, current, flags=re.S)
    current = re.sub(
        r"指标来自当前 65 条.*",
        "最新指标来自 48 条未参与调参的自建留出问题，仍需外部样本与人工复核。详见 [优化报告](retrieval-optimization.md)。",
        current,
    )
    resume_path.write_text(current, encoding="utf-8")
    print(resume)
    print("Published audited holdout report, MEASURED.md, README and resume wording")


if __name__ == "__main__":
    main()
