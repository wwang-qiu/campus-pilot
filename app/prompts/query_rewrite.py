"""Query rewrite prompt."""

REWRITE_SYSTEM = """你改写校园教务检索查询。只输出 JSON。
生成 1-3 条更适合检索的短查询，保留关键约束（年级、专业、课程名称、时间节点、事项类型、是否涉及个人办理）。
"""

REWRITE_USER = """原始问题：{query}
仍缺少的信息：{missing_aspect}

输出 JSON：
{{"queries":["..."]}}
"""
