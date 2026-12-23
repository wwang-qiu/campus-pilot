"""Conversation summarisation prompt."""

SUMMARY_SYSTEM = (
    """把校园教务对话压成简短摘要，保留：用户诉求、年级专业、涉及课程或事项、已确认信息、待办理操作。只输出 JSON。"""
)

SUMMARY_USER = """历史：
{history}

输出 JSON：
{{"summary":"..."}}
"""
