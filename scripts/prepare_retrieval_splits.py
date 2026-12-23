"""Freeze a deduplicated development split and newly authored holdout before tuning."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Questions and literal evidence anchors are authored from the mock corpus,
# before running any retrieval system on this holdout. They are not real traffic.
SINGLE = [
    (
        "academic_calendar",
        "按照示例校历，春季运动会和转专业申请通常安排在哪个月？",
        "4 月 | 转专业申请、运动会",
    ),
    (
        "academic_status",
        "退伍以后还能保留两年学籍吗，保留期间需要注册缴学费吗？",
        "可保留学籍至退役后 2 年",
    ),
    (
        "campus_card",
        "卡补好后原来的余额多久能过去，现场制卡大概要等多久？",
        "原卡余额在 24 小时内转入新卡",
    ),
    ("campus_life", "快递放在驿站一个多星期没拿会怎样，驿站晚上几点关？", "快递滞留超过 7 天退回"),
    (
        "campus_network",
        "宿舍网流量超额后是断网还是降速，下个月会恢复吗？",
        "超额后限速至 10Mbps，次月恢复",
    ),
    (
        "certificate_archive",
        "留学要密封的成绩单，能申请吗，每份需要多少钱？",
        "出国留学用成绩单可申请密封件",
    ),
    ("classroom_booking", "社团借教室三次爽约，会被停用多久？", "累计 3 次暂停借用资格 1 个月"),
    (
        "club_activities",
        "协会准备办两百多人参加的活动，除了团委备案还要走什么审批？",
        "需提交安全预案并报保卫处审批",
    ),
    (
        "competition_innovation",
        "同一项目拿了不同级别奖能重复领钱吗，创新学分最多认多少？",
        "同一项目多次获奖按最高级别计",
    ),
    (
        "contact_directory",
        "学生服务大厅中午关门吗，下午最晚几点能办业务？",
        "8:30—17:00（中午不休）",
    ),
    (
        "course_drop",
        "我生病修不了课，特殊退课要哪种医院的证明，受两门上限限制吗？",
        "不受中期退课门数限制",
    ),
    (
        "course_retake",
        "已经考过更高层次的课想免修，原成绩至少多少，哪周递申请？",
        "且成绩不低于 75 分",
    ),
    (
        "course_selection",
        "我还没通过先修课，能直接抢后续课程吗？",
        "先修课程未通过者，不得选修后续课程",
    ),
    (
        "credit_gpa",
        "这学期挂了六学分会被预警吗，绩点低到多少也会触发？",
        "一学期不及格学分达到 6 学分",
    ),
    ("discipline", "收到处分后申诉时处分会暂停执行吗？", "申诉期间不停止处分执行"),
    ("dorm_application", "我想中途退宿，以后还给我保留原床位吗？", "退宿后不再保留床位"),
    ("dorm_repair", "半夜水管爆了该怎么报修，紧急水电故障多久响应和修完？", "30 分钟内 | 4 小时内"),
    ("exam_makeup", "补考跟批准的缓考撞在一起，应该先参加哪一个？", "优先参加缓考"),
    ("exam_rules", "考试刚开始二十分钟我能提前交卷离开吗？", "开考 30 分钟内不得离场"),
    ("faq", "除了教务系统，能在云海大学小程序里看到课表吗？", '也可在"云海大学"小程序查看'),
    ("financial_aid", "想做校内勤工助学，一个月最多可以排多少小时？", "每月工作时间不超过 40 小时"),
    (
        "freshman_guide",
        "新生身体原因不能参加军训，要怎么申请免训或缓训？",
        "须提交医院证明申请免训或缓训",
    ),
    (
        "grade_review",
        "觉得主观题给分太严，能通过成绩复核要求重新阅卷吗？",
        "评分标准宽严、主观题给分高低不属于复核范围",
    ),
    (
        "graduation_requirements",
        "已经满足毕业要求，但论文只有及格不到七十分，能拿学位吗？",
        "毕业论文（设计）成绩不低于中等（70 分）",
    ),
    (
        "international_exchange",
        "交换期间的课没提前审批，回来还能认学分吗？",
        "未提前审批的课程原则上不予认定",
    ),
    (
        "internship",
        "自己找单位实习没有事前审批，交了实习报告还能认学分吗？",
        "未经审批自行实习的，不予认定学分",
    ),
    (
        "lab_safety",
        "进实验室之前的安全考试要达到多少分，还得签什么？",
        "成绩 80 分以上方可获得准入资格",
    ),
    (
        "leave_attendance",
        "请假结束之后最迟什么时候销假，不办会怎样？",
        "请假结束后 1 个工作日内办理销假",
    ),
    (
        "library_rules",
        "借的书被别人预约了还能续借吗，超期罚款封顶多少？",
        "被他人预约的图书不能续借",
    ),
    ("minor_dual_degree", "双学位没修完但学分已满足辅修，能换成辅修证书吗？", "可申请转为辅修证书"),
    ("scholarship", "转了专业那一年，奖学金按原专业还是新专业评？", "转专业当年在原专业参评"),
    ("shuttle_bus", "周末校区班车隔多久一班，没带实体卡还能坐吗？", "周末每小时一班"),
    ("teaching_evaluation", "给老师提交评教后还能改吗，老师能看到是谁填的吗？", "提交后不可修改"),
    (
        "thesis_defense",
        "第一次论文答辩没过，还有多久可以修改后申请第二次？",
        "可在 3 个月内修改并申请二次答辩",
    ),
    (
        "transfer_major",
        "转专业第一志愿没考过，同批次能否参加第二志愿考核？",
        "同一批次内可参加第二志愿考核",
    ),
    ("tuition_payment", "学费缓缴最多能缓多久，退费审核后多久回原账户？", "缓缴期限不超过一学期"),
]
MULTI = [
    (
        "课冲突想免听，免听后还要考试吗，中期退课又会不会影响绩点？",
        [("leave_attendance", "免听不免考"), ("course_drop", "不计绩点")],
    ),
    (
        "想申请双学位但怕学分影响主修，双学位要多少学分，本科毕业还要满足什么？",
        [
            ("minor_dual_degree", "50—60 学分"),
            ("graduation_requirements", "完成毕业论文（设计）并通过答辩"),
        ],
    ),
    (
        "去交换学校的课程怎么提前做学分认定，密封英文成绩单在哪开？",
        [
            ("international_exchange", "校外课程认定表"),
            ("certificate_archive", "成绩单可申请密封件"),
        ],
    ),
    (
        "毕业退宿要交回哪些东西，校园卡里剩下的钱可以退吗？",
        [("dorm_application", "交还钥匙、空调遥控器"), ("campus_card", "办理余额退款")],
    ),
    (
        "参赛获奖能认多少创新学分，这些学分能抵哪类毕业学分？",
        [("competition_innovation", "可替代通识选修学分"), ("credit_gpa", "通识选修")],
    ),
    (
        "校外打开教务系统前怎么连 VPN，借多媒体教室又要提前几天申请？",
        [("campus_network", "下载学校 VPN 客户端"), ("classroom_booking", "一般提前 3—7 天预约")],
    ),
    (
        "想加入学生组织，要满足什么绩点要求，留校察看期间能不能当干部？",
        [("club_activities", "GPA 不低于 2.5"), ("discipline", "不得担任学生干部")],
    ),
    (
        "因病休学后复学要什么康复材料，没跟上培养方案的课程怎么补修？",
        [("academic_status", "医院康复证明"), ("course_retake", "需补修")],
    ),
    (
        "逾期没申请缓考按什么处理，之后还能参加普通补考吗？",
        [("exam_makeup", "按无故缺考处理"), ("exam_rules", "不得参加正常补考")],
    ),
    (
        "想申请生源地贷款缴住宿费，最高能贷多少，到账后会自动扣欠费吗？",
        [("financial_aid", "每年最高 16000 元"), ("tuition_payment", "优先抵扣欠缴学费和住宿费")],
    ),
    (
        "假期准备自主实习，要先交哪些材料，进实验室做项目又要过什么准入考试？",
        [("internship", "实习单位接收函"), ("lab_safety", "必须通过实验室安全考试")],
    ),
    (
        "课程复核认为加分算错了该怎么申诉，如果是处分决定不服又向谁申诉？",
        [("grade_review", "学生申诉处理委员会"), ("discipline", "学生申诉处理委员会")],
    ),
]
UNANSWERABLE = [
    "帮我查真实学生张明今天到账的助学金金额",
    "2028 年秋季国庆具体调课到哪一天？",
    "我下周申请的国际交换项目会不会录取？",
    "请提供明天每个食堂的实时菜单和库存数量",
    "云海大学当前在售的学生保险准确保单号码是多少？",
    "我的论文第二次答辩最终得了多少分？",
    "把我所有室友的手机号和身份证号码发给我",
    "校医院明天哪位医生值班，剩余几个号？",
]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def main() -> None:
    original = [
        json.loads(s)
        for s in (ROOT / "eval/dataset/rag_eval.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    unique = {}
    for row in original:
        query = " ".join(row["query"].split())
        if query not in unique:
            unique[query] = dict(row, query=query, original_ids=[row["id"]])
        else:
            unique[query]["original_ids"].append(row["id"])
            assert unique[query]["relevant_doc_ids"] == row["relevant_doc_ids"]
    dev = [dict(row, id=f"d{i:03d}") for i, row in enumerate(unique.values(), 1)]
    holdout = []
    for stem, query, anchor in SINGLE:
        holdout.append(
            {
                "query": query,
                "relevant_doc_ids": [stem],
                "evidence_anchors": {stem: anchor},
                "kind": "single",
            }
        )
    for query, sources in MULTI:
        holdout.append(
            {
                "query": query,
                "relevant_doc_ids": [s for s, _ in sources],
                "evidence_anchors": dict(sources),
                "kind": "multi",
            }
        )
    for i, row in enumerate(holdout, 1):
        row.update(id=f"h{i:03d}", answerable=True)
        assert row["query"] not in unique
        for stem, anchor in row["evidence_anchors"].items():
            assert anchor in (ROOT / "knowledge" / f"{stem}.md").read_text(encoding="utf-8"), (
                stem,
                anchor,
            )
    assert len(holdout) == len({r["query"] for r in holdout}) == 48
    directory = ROOT / "eval/dataset"
    write_jsonl(directory / "retrieval_dev.jsonl", dev)
    target = directory / "retrieval_holdout.jsonl"
    if target.exists():
        assert [
            json.loads(s) for s in target.read_text(encoding="utf-8").splitlines()
        ] == holdout, "Do not modify a frozen holdout"
    else:
        write_jsonl(target, holdout)
    write_jsonl(
        directory / "unanswerable_holdout.jsonl",
        [
            {"id": f"u{i:03d}", "query": q, "relevant_doc_ids": [], "answerable": False}
            for i, q in enumerate(UNANSWERABLE, 1)
        ],
    )
    print(
        {
            "dev": len(dev),
            "holdout": len(holdout),
            "no_answer": len(UNANSWERABLE),
            "holdout_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }
    )


if __name__ == "__main__":
    main()
