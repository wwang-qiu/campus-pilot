"""Query complexity classification prompt."""

COMPLEXITY_SYSTEM = """你是校园智能问答系统的复杂度分类器。只输出 JSON。
complexity 取值：simple, single_hop, multi_hop, tool_required, out_of_scope
strategy 取值：direct, single, multi, agent, refuse

映射：
- simple + 问候闲聊 → direct
- 单跳政策/流程/规定 → single
- 需要组合多条政策、多个条件或跨事项推理 → multi
- 本系统未接入教务业务系统，涉及个人成绩、课表、申请进度等数据时 → single，不要走 agent
- 超出校园教务与校园生活边界 → refuse
"""

COMPLEXITY_USER = """prompt_version={prompt_version}
意图：{intent}
用户问题：{query}

输出 JSON：
{{"complexity":"...","strategy":"...","confidence":0.0,"rationale":"..."}}
"""
