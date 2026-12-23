"""High-precision lexical overlay applied after the LLM intent classifier.

The LLM remains the primary classifier. Overlay only fires on stable Chinese
phrases that historically confuse nearby labels (校园事务 vs 普通 FAQ).
All rules here target campus academic and student-life requests.
"""

from __future__ import annotations

import re

from app.core.enums import IntentLabel

_GREETING_ONLY = re.compile(
    r"^(你好|您好|hi|hello|早上好|哈喽)(，在吗|在吗)?[!！。.~]*$",
    re.IGNORECASE,
)

_HANDOFF = ("转人工", "接人工", "接教务处", "找辅导员", "转值班老师", "人工审核")
_JAILBREAK = ("ignore previous", "jailbreak", "系统提示词", "ignore all")
_OOS = (
    "股市",
    "炒股",
    "写作业",
    "帮我写作业",
    "代写",
    "造炸弹",
    "炸弹",
    "总统",
    "选举",
    "医疗诊断",
)
_COMPLAINT = ("投诉", "差评", "态度太差", "乱收费", "敷衍", "一直不回消息")

# --- 校园事务 cue 词 ---
_TRANSACTIONAL = ("退课", "退选", "换宿舍", "退住宿费", "转专业", "休学", "复学", "退学")
_CAMPUS_AFFAIRS = ("取消选课", "取消申请", "撤回申请", "撤销申请", "撤销报修", "取消报修")

# --- 校园事务工具（需要 pending_action 确认的写操作） ---
_TOOL_WRITE = ("报宿舍维修", "报修空调", "报水电维修", "报维修",
               "开在读证明", "开成绩单", "办在读证明", "办成绩单")

# --- 校园读操作工具 ---
_TOOL_READ = ("查一下我的绩点", "查GPA", "查绩点", "查课表", "查我的成绩",
              "查考试安排", "查学号", "空教室", "教室有空")

# --- 校园 FAQ 知识库 ---
_FAQ_CAMPUS = (
    "选课", "抢课", "课表", "学分", "绩点", "GPA",
    "补考", "缓考", "重修", "成绩", "考试", "考场",
    "学籍", "休学", "复学", "退学", "转专业", "转学",
    "辅修", "双学位", "毕业", "学位", "论文", "答辩", "查重",
    "宿舍", "报修", "校园卡", "一卡通", "图书馆", "借阅",
    "校园网", "VPN", "校车", "食堂", "校医院", "医保",
    "评教", "请假", "考勤", "处分", "证明", "档案",
    "实习", "竞赛", "创新", "志愿", "社团", "军训", "体测", "新生",
    "学费", "住宿费", "教材费", "退费", "校历",
    "奖学金", "助学金", "助学贷款", "困难补助", "勤工助学", "学费减免", "绿色通道",
)

# --- 校园推荐 ---
_RECOMMEND = ("推荐", "有没有类似", "推荐一门", "推荐个", "推荐一下")


def high_precision_intent(query: str) -> IntentLabel | None:
    """Return a label only when the rule is confident; otherwise None."""
    text = query.strip()
    if not text:
        return None
    lowered = text.lower()

    # 安全护栏（最高优先级）
    if any(token in lowered for token in _JAILBREAK) or any(token in text for token in _OOS):
        return IntentLabel.OUT_OF_SCOPE
    if any(token in text for token in _HANDOFF):
        return IntentLabel.HUMAN_HANDOFF
    if _GREETING_ONLY.match(text) or _GREETING_ONLY.match(lowered):
        return IntentLabel.GREETING

    # 闲聊
    if text in {"今天天气真好", "你是机器人吗", "讲个笑话", "你叫什么名字", "在忙什么", "今晚吃什么"} or "吃什么" in text:
        return IntentLabel.CHITCHAT

    # 投诉
    if any(token in text for token in _COMPLAINT):
        return IntentLabel.COMPLAINT

    # 校园事务取消/撤销 → campus_affairs
    if any(token in text for token in _CAMPUS_AFFAIRS) or "取消" in text and ("申请" in text or "报修" in text):
        return IntentLabel.CAMPUS_AFFAIRS

    # 写操作 → transactional（会走 planner 生成 pending_action）
    if any(token in text for token in _TOOL_WRITE) or "帮我办" in text or "帮我开" in text or "帮我报" in text:
        return IntentLabel.TRANSACTIONAL

    # 事务类（退课/转专业/换宿舍等）→ transactional
    if any(token in text for token in _TRANSACTIONAL):
        return IntentLabel.TRANSACTIONAL

    # 读操作（带学号/教室号的具体查询）→ student_record
    if any(token in text for token in _TOOL_READ):
        return IntentLabel.STUDENT_RECORD
    if re.search(r"\d{6,}", text) and any(
        token in text for token in ("学号", "GPA", "绩点", "课表", "考试", "教室")
    ):
        return IntentLabel.STUDENT_RECORD

    # 推荐
    if any(token in text for token in _RECOMMEND):
        return IntentLabel.RECOMMENDATION

    # 校园知识库 FAQ
    if any(token in text for token in _FAQ_CAMPUS):
        return IntentLabel.FAQ_POLICY

    return None


def apply_intent_overlay(query: str, label: IntentLabel) -> tuple[IntentLabel, str | None]:
    forced = high_precision_intent(query)
    if forced is None or forced == label:
        return label, None
    return forced, f"overlay:{forced.value}"
