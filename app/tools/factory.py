"""Tool registry construction."""

from app.retrieval.hybrid import HybridRetriever
from app.tools.base import Tool
from app.tools.campus_tools import (
    CancelRequestTool,
    CheckClassroomTool,
    CreateCertificateRequestTool,
    CreateRepairTicketTool,
    GetCertificateRequestTool,
    GetExamScheduleTool,
    GetGradesTool,
    GetRepairTicketTool,
    GetScheduleTool,
    GetStudentProfileTool,
    RecommendCoursesTool,
    SearchCoursesTool,
)
from app.tools.knowledge_tools import EscalateToHumanTool, SearchKnowledgeTool
from app.tools.registry import ToolRegistry


def build_tool_registry(retriever: HybridRetriever) -> ToolRegistry:
    """Process-scoped registry. Campus demo tools use in-process mock data."""
    registry = ToolRegistry()
    tools: list[Tool] = [
        GetStudentProfileTool(),
        GetGradesTool(),
        GetScheduleTool(),
        GetExamScheduleTool(),
        CheckClassroomTool(),
        CreateRepairTicketTool(),
        GetRepairTicketTool(),
        CreateCertificateRequestTool(),
        GetCertificateRequestTool(),
        CancelRequestTool(),
        SearchCoursesTool(),
        RecommendCoursesTool(),
        SearchKnowledgeTool(retriever),
        EscalateToHumanTool(),
    ]
    for tool in tools:
        registry.register(tool)
    return registry
