"""Knowledge tools: policy search and escalation."""

from pydantic import BaseModel, Field

from app.core.enums import ToolRisk
from app.retrieval.hybrid import HybridRetriever
from app.schemas.agent import ToolResult
from app.tools.base import Tool, ToolContext


class KnowledgeSearchInput(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=200,
        description="校园政策检索问句，如「选课预选阶段是什么时候」；不要填学号或工号。",
    )


class SearchKnowledgeTool(Tool):
    name = "search_knowledge"
    description = (
        "检索校园政策/流程/FAQ 文档片段，用于规则类问题，不查个人数据。"
        "何时用：选课规则、考试纪律、奖学金评定、宿舍规定、校园卡挂失等政策类问题。"
        "何时不用：查询个人成绩/课表/绩点用 get_grades/get_schedule；宿舍报修/开证明等事务用 create_repair_ticket/create_certificate_request。"
        "参数 query：1–200 字检索问句，如「补考怎么申请」，不要填学号。"
        "返回 chunks[{chunk_id, title, content}]，content 已截断，只作政策依据。"
    )
    risk = ToolRisk.READ
    input_model = KnowledgeSearchInput

    def __init__(self, retriever: HybridRetriever) -> None:
        self._retriever = retriever

    async def execute(self, parsed: KnowledgeSearchInput, context: ToolContext) -> ToolResult:
        chunks = await self._retriever.retrieve(parsed.query, top_k=4)
        return ToolResult(
            name=self.name,
            success=True,
            output={
                "chunks": [
                    {"chunk_id": c.chunk_id, "title": c.title, "content": c.content[:400]}
                    for c in chunks
                ]
            },
        )


class EscalateInput(BaseModel):
    reason: str = Field(
        min_length=1,
        max_length=200,
        description="转人工原因摘要，如「用户要求辅导员介入」；简要说明需要人工的原因。",
    )


class EscalateToHumanTool(Tool):
    name = "escalate_to_human"
    description = (
        "创建转人工工单并进入人工队列；不查询数据、不解答政策。"
        "何时用：用户明确要找辅导员/教务处人工/人工审核；投诉升级或敏感纠纷。"
        "何时不用：先能用 search_knowledge 或其他校园工具解决时不要转。"
        "参数 reason：1–200 字概括为何转人工。"
        "返回 {ticket_id, queue:human, reason} 表示已排队，不是已经接通人工。"
    )
    risk = ToolRisk.EXTERNAL
    input_model = EscalateInput

    async def execute(self, parsed: EscalateInput, context: ToolContext) -> ToolResult:
        return ToolResult(
            name=self.name,
            success=True,
            output={
                "ticket_id": f"t_{context.session_id[:10]}",
                "queue": "human",
                "reason": parsed.reason,
            },
        )
