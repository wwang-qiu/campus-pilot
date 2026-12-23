"""Campus-affairs tools: academic records, classrooms, repair and certificates.

Data is in-process demo data so the project runs without a student-information
system. Tools never invent a result for an unknown student: they return
``found=false`` and ask callers to defer to the real academic system.
"""

from __future__ import annotations

from itertools import count
from typing import Any

from pydantic import BaseModel, Field

from app.core.enums import ToolRisk
from app.schemas.agent import ToolResult
from app.tools.base import Tool, ToolContext

_DEMO_ALIASES = {"u_demo": "20230001", "demo": "20230001", "student_demo": "20230001"}

_STUDENTS: dict[str, dict[str, Any]] = {
    "20230001": {
        "student_id": "20230001",
        "name": "林晓",
        "major": "计算机科学与技术",
        "grade": "2023级",
        "class_name": "计科2301班",
        "gpa": 3.62,
        "credits_earned": 78,
        "status": "在籍",
    },
    "20230002": {
        "student_id": "20230002",
        "name": "陈雨",
        "major": "软件工程",
        "grade": "2023级",
        "class_name": "软工2302班",
        "gpa": 3.35,
        "credits_earned": 74,
        "status": "在籍",
    },
    "20220007": {
        "student_id": "20220007",
        "name": "周航",
        "major": "电子信息工程",
        "grade": "2022级",
        "class_name": "电信2201班",
        "gpa": 2.98,
        "credits_earned": 112,
        "status": "在籍",
    },
}

_GRADES: dict[str, list[dict[str, Any]]] = {
    "20230001": [
        {"term": "2025-2026-1", "course_code": "CS201", "course_name": "数据结构", "credits": 4, "score": 88, "gpa": 3.7},
        {"term": "2025-2026-1", "course_code": "CS202", "course_name": "计算机组成原理", "credits": 4, "score": 82, "gpa": 3.3},
        {"term": "2025-2026-1", "course_code": "MA203", "course_name": "概率论与数理统计", "credits": 3, "score": 91, "gpa": 4.0},
        {"term": "2025-2026-1", "course_code": "EN201", "course_name": "大学英语（三）", "credits": 2, "score": 79, "gpa": 3.0},
        {"term": "2025-2026-1", "course_code": "PE201", "course_name": "体育（三）", "credits": 1, "score": 86, "gpa": 3.7},
    ],
    "20230002": [
        {"term": "2025-2026-1", "course_code": "SE201", "course_name": "软件工程导论", "credits": 3, "score": 85, "gpa": 3.7},
        {"term": "2025-2026-1", "course_code": "CS201", "course_name": "数据结构", "credits": 4, "score": 76, "gpa": 2.7},
        {"term": "2025-2026-1", "course_code": "MA203", "course_name": "概率论与数理统计", "credits": 3, "score": 69, "gpa": 2.0},
    ],
}

_SCHEDULE: dict[str, list[dict[str, Any]]] = {
    "20230001": [
        {"course_name": "数据结构", "teacher": "张老师", "weekday": "周一", "period": "1-2节", "weeks": "1-16周", "location": "东校区 A301"},
        {"course_name": "计算机组成原理", "teacher": "李老师", "weekday": "周一", "period": "3-4节", "weeks": "1-16周", "location": "东校区 A305"},
        {"course_name": "概率论与数理统计", "teacher": "王老师", "weekday": "周二", "period": "1-2节", "weeks": "1-16周", "location": "西校区 B201"},
        {"course_name": "大学英语（三）", "teacher": "刘老师", "weekday": "周三", "period": "5-6节", "weeks": "1-16周", "location": "东校区 C102"},
        {"course_name": "体育（三）", "teacher": "赵老师", "weekday": "周五", "period": "3-4节", "weeks": "1-16周", "location": "东校区体育馆"},
    ],
    "20230002": [
        {"course_name": "软件工程导论", "teacher": "孙老师", "weekday": "周二", "period": "3-4节", "weeks": "1-16周", "location": "西校区 B303"},
        {"course_name": "数据结构", "teacher": "张老师", "weekday": "周一", "period": "1-2节", "weeks": "1-16周", "location": "东校区 A301"},
    ],
}

_EXAMS: dict[str, list[dict[str, Any]]] = {
    "20230001": [
        {"course_name": "数据结构", "date": "2026-01-08", "time": "09:00-11:00", "location": "东校区 A301", "seat": "12"},
        {"course_name": "计算机组成原理", "date": "2026-01-10", "time": "09:00-11:00", "location": "东校区 A305", "seat": "08"},
        {"course_name": "概率论与数理统计", "date": "2026-01-12", "time": "14:00-16:00", "location": "西校区 B201", "seat": "21"},
        {"course_name": "大学英语（三）", "date": "2026-01-14", "time": "09:00-11:00", "location": "东校区 C102", "seat": "05"},
    ],
    "20230002": [
        {"course_name": "软件工程导论", "date": "2026-01-09", "time": "14:00-16:00", "location": "西校区 B303", "seat": "17"},
        {"course_name": "数据结构", "date": "2026-01-08", "time": "09:00-11:00", "location": "东校区 A301", "seat": "30"},
    ],
}

_CLASSROOMS: list[dict[str, Any]] = [
    {"building": "东校区教学楼A", "room": "A201", "capacity": 60},
    {"building": "东校区教学楼A", "room": "A203", "capacity": 60},
    {"building": "东校区教学楼A", "room": "A301", "capacity": 90},
    {"building": "东校区教学楼B", "room": "B102", "capacity": 45},
    {"building": "西校区教学楼B", "room": "B201", "capacity": 120},
    {"building": "西校区教学楼B", "room": "B303", "capacity": 60},
]

_OCCUPIED: dict[str, set[str]] = {
    "2026-01-08:09:00-11:00": {"A301", "B201"},
    "2026-01-10:09:00-11:00": {"A305", "B303"},
}

_COURSES: list[dict[str, Any]] = [
    {"course_code": "CS201", "name": "数据结构", "credits": 4, "category": "专业核心", "teacher": "张老师", "prerequisite": "程序设计基础", "rating": 4.7, "term": "秋季", "description": "线性表、树、图与常用算法，含课程设计。"},
    {"course_code": "CS305", "name": "机器学习导论", "credits": 3, "category": "专业选修", "teacher": "李老师", "prerequisite": "概率论与数理统计", "rating": 4.8, "term": "春季", "description": "监督学习、模型评估与简单实践，适合对 AI 感兴趣的同学。"},
    {"course_code": "GE110", "name": "中国传统文化概览", "credits": 2, "category": "通识选修", "teacher": "周老师", "prerequisite": "无", "rating": 4.5, "term": "秋季/春季", "description": "以专题方式介绍思想、文学与民俗，考核以论文为主。"},
    {"course_code": "GE205", "name": "数据可视化入门", "credits": 2, "category": "通识选修", "teacher": "陈老师", "prerequisite": "无", "rating": 4.6, "term": "春季", "description": "用图表讲清数据故事，适合零基础，含上机练习。"},
    {"course_code": "MA203", "name": "概率论与数理统计", "credits": 3, "category": "学科基础", "teacher": "王老师", "prerequisite": "高等数学", "rating": 4.2, "term": "秋季", "description": "概率模型、随机变量、参数估计与假设检验。"},
    {"course_code": "PE201", "name": "羽毛球基础", "credits": 1, "category": "体育", "teacher": "赵老师", "prerequisite": "无", "rating": 4.4, "term": "秋季/春季", "description": "基本技术、规则与体能训练，需自备球拍。"},
]

_REPAIR_TICKETS: dict[str, dict[str, Any]] = {}
_CERTIFICATE_REQUESTS: dict[str, dict[str, Any]] = {}
_REPAIR_SEQ = count(1001)
_CERT_SEQ = count(2001)


def _resolve_student(student_id: str | None, context: ToolContext) -> str:
    sid = (student_id or "").strip()
    if not sid:
        sid = _DEMO_ALIASES.get(context.user_id, context.user_id)
    return sid


def _student_or_none(student_id: str) -> dict[str, Any] | None:
    return _STUDENTS.get(student_id)


class StudentIdInput(BaseModel):
    student_id: str | None = Field(
        default=None,
        max_length=32,
        description="学号，如 20230001；省略则使用当前登录用户",
    )


class TermInput(StudentIdInput):
    term: str | None = Field(
        default=None,
        max_length=20,
        description="学期，如 2025-2026-1；省略则返回全部学期",
    )


class ScheduleInput(StudentIdInput):
    week: int | None = Field(default=None, ge=1, le=30, description="教学周，如 10；省略则返回整学期")


class ClassroomQueryInput(BaseModel):
    date: str | None = Field(default=None, max_length=20, description="日期，如 2026-01-08；省略则按今天")
    time_slot: str | None = Field(default=None, max_length=20, description="时段，如 09:00-11:00；省略则返回全天")
    building: str | None = Field(default=None, max_length=40, description="楼栋，如 东校区教学楼A；省略则查全部")


class RepairCreateInput(BaseModel):
    location: str = Field(min_length=1, max_length=100, description="报修地点，如 东校区 3 号楼 402")
    description: str = Field(min_length=1, max_length=300, description="故障描述，如 空调不制冷")


class TicketIdInput(BaseModel):
    ticket_id: str = Field(min_length=3, max_length=32, description="报修单号，如 RP-1001")


class CertificateCreateInput(BaseModel):
    certificate_type: str = Field(min_length=1, max_length=40, description="证明类型，如 在读证明、中英文成绩单")
    copies: int = Field(default=1, ge=1, le=10, description="份数，1-10")
    purpose: str = Field(default="个人用途", max_length=100, description="用途，如 出国申请、实习")


class RequestIdInput(BaseModel):
    request_id: str = Field(min_length=3, max_length=32, description="申请单号，如 CR-2001 或 RP-1001")


class CourseSearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=100, description="课程名、教师或关键词，如 机器学习")


class CourseRecommendInput(BaseModel):
    interest: str = Field(min_length=1, max_length=100, description="兴趣方向，如 AI、数据、写作")
    limit: int = Field(default=3, ge=1, le=5, description="返回数量，1-5")


class GetStudentProfileTool(Tool):
    name = "get_student_profile"
    description = (
        "查询学籍档案：姓名、专业、年级、班级、GPA、已修学分、学籍状态。只读。"
        "何时用：问我的专业/绩点/学分/学籍状态。"
        "何时不用：查具体课程成绩用 get_grades；查课表用 get_schedule。"
        "参数 student_id 可省略，默认当前登录用户。"
        "返回 found=false 时表示演示库未收录，应提示以教务系统为准。"
    )
    risk = ToolRisk.READ
    input_model = StudentIdInput

    async def execute(self, parsed: StudentIdInput, context: ToolContext) -> ToolResult:
        sid = _resolve_student(parsed.student_id, context)
        student = _student_or_none(sid)
        if student is None:
            return ToolResult(
                name=self.name,
                success=True,
                output={"student_id": sid, "found": False, "note": "演示库未收录该学号，请以教务系统为准"},
            )
        return ToolResult(name=self.name, success=True, output={"found": True, **student})


class GetGradesTool(Tool):
    name = "get_grades"
    description = (
        "按学期查询课程成绩：课程名、学分、分数、绩点。只读。"
        "何时用：问某学期成绩、某门课分数、成绩单。"
        "何时不用：问 GPA 或总学分用 get_student_profile；问成绩复核流程用 search_knowledge。"
        "参数 student_id 可省略；term 可省略，省略时返回全部学期。"
    )
    risk = ToolRisk.READ
    input_model = TermInput

    async def execute(self, parsed: TermInput, context: ToolContext) -> ToolResult:
        sid = _resolve_student(parsed.student_id, context)
        if _student_or_none(sid) is None:
            return ToolResult(name=self.name, success=True, output={"student_id": sid, "found": False, "grades": [], "note": "演示库未收录该学号"})
        rows = _GRADES.get(sid, [])
        if parsed.term:
            rows = [row for row in rows if row["term"] == parsed.term]
        return ToolResult(name=self.name, success=True, output={"student_id": sid, "found": True, "grades": rows})


class GetScheduleTool(Tool):
    name = "get_schedule"
    description = (
        "查询本学期课表：课程、教师、星期、节次、周次、地点。只读。"
        "何时用：问我的课表、明天有什么课、在哪上课。"
        "何时不用：问考试安排用 get_exam_schedule；问空教室用 check_classroom。"
        "参数 student_id 可省略；week 可省略。"
    )
    risk = ToolRisk.READ
    input_model = ScheduleInput

    async def execute(self, parsed: ScheduleInput, context: ToolContext) -> ToolResult:
        sid = _resolve_student(parsed.student_id, context)
        if _student_or_none(sid) is None:
            return ToolResult(name=self.name, success=True, output={"student_id": sid, "found": False, "courses": [], "note": "演示库未收录该学号"})
        return ToolResult(
            name=self.name,
            success=True,
            output={"student_id": sid, "found": True, "week": parsed.week, "courses": _SCHEDULE.get(sid, [])},
        )


class GetExamScheduleTool(Tool):
    name = "get_exam_schedule"
    description = (
        "查询期末考试安排：课程、日期、时间、考场、座位号。只读。"
        "何时用：问考试时间、考场、座位。"
        "何时不用：问补考/缓考政策用 search_knowledge。"
        "参数 student_id 可省略。"
    )
    risk = ToolRisk.READ
    input_model = StudentIdInput

    async def execute(self, parsed: StudentIdInput, context: ToolContext) -> ToolResult:
        sid = _resolve_student(parsed.student_id, context)
        if _student_or_none(sid) is None:
            return ToolResult(name=self.name, success=True, output={"student_id": sid, "found": False, "exams": [], "note": "演示库未收录该学号"})
        return ToolResult(name=self.name, success=True, output={"student_id": sid, "found": True, "exams": _EXAMS.get(sid, [])})


class CheckClassroomTool(Tool):
    name = "check_classroom"
    description = (
        "查询指定日期与时段的空教室（楼栋、教室、容量）。只读。"
        "何时用：找自习教室、空教室、活动场地。"
        "何时不用：借用教室的审批流程用 search_knowledge。"
        "参数 date/time_slot/building 均可省略；省略时返回当天全部教室的可用情况。"
    )
    risk = ToolRisk.READ
    input_model = ClassroomQueryInput

    async def execute(self, parsed: ClassroomQueryInput, context: ToolContext) -> ToolResult:
        occupied = _OCCUPIED.get(f"{parsed.date or 'today'}:{parsed.time_slot or 'all'}", set())
        rooms = [
            {**room, "occupied": room["room"] in occupied}
            for room in _CLASSROOMS
            if not parsed.building or parsed.building in room["building"]
        ]
        return ToolResult(
            name=self.name,
            success=True,
            output={"date": parsed.date or "today", "time_slot": parsed.time_slot or "all", "rooms": rooms},
        )


class CreateRepairTicketTool(Tool):
    name = "create_repair_ticket"
    description = (
        "提交宿舍/教学区报修工单（write，须用户确认后执行）。"
        "何时用：用户明确要求报修，且能提供地点与故障描述。"
        "何时不用：只问报修流程或时限时用 search_knowledge，不要创建工单。"
        "参数 location 为地点，description 为故障描述。"
        "返回 ticket_id 与 status=submitted；不代表已经维修完成。"
    )
    risk = ToolRisk.WRITE
    input_model = RepairCreateInput

    async def execute(self, parsed: RepairCreateInput, context: ToolContext) -> ToolResult:
        ticket_id = f"RP-{next(_REPAIR_SEQ)}"
        record = {
            "ticket_id": ticket_id,
            "user_id": context.user_id,
            "location": parsed.location,
            "description": parsed.description,
            "status": "submitted",
            "assignee": "后勤维修中心",
        }
        _REPAIR_TICKETS[ticket_id] = record
        return ToolResult(name=self.name, success=True, output=record)


class GetRepairTicketTool(Tool):
    name = "get_repair_ticket"
    description = (
        "按报修单号查询工单状态、地点、受理部门。只读。"
        "何时用：问报修进度、维修到哪一步。"
        "何时不用：还没报修就引导先创建工单。"
    )
    risk = ToolRisk.READ
    input_model = TicketIdInput

    async def execute(self, parsed: TicketIdInput, context: ToolContext) -> ToolResult:
        record = _REPAIR_TICKETS.get(parsed.ticket_id)
        if record is None or record["user_id"] != context.user_id:
            return ToolResult(name=self.name, success=True, output={"ticket_id": parsed.ticket_id, "found": False})
        return ToolResult(name=self.name, success=True, output={"found": True, **record})


class CreateCertificateRequestTool(Tool):
    name = "create_certificate_request"
    description = (
        "提交证明开具申请，如在读证明、中英文成绩单（write，须用户确认后执行）。"
        "何时用：用户明确要开证明，且已说明证明类型。"
        "何时不用：只问在哪开、需要什么材料时用 search_knowledge。"
        "参数 certificate_type 必填；copies 默认 1；purpose 默认个人用途。"
        "返回 request_id 与 status=submitted；不代表已盖章可取。"
    )
    risk = ToolRisk.WRITE
    input_model = CertificateCreateInput

    async def execute(self, parsed: CertificateCreateInput, context: ToolContext) -> ToolResult:
        request_id = f"CR-{next(_CERT_SEQ)}"
        record = {
            "request_id": request_id,
            "user_id": context.user_id,
            "certificate_type": parsed.certificate_type,
            "copies": parsed.copies,
            "purpose": parsed.purpose,
            "status": "submitted",
            "pickup": "教务处学籍科（行政楼 A206）",
        }
        _CERTIFICATE_REQUESTS[request_id] = record
        return ToolResult(name=self.name, success=True, output=record)


class GetCertificateRequestTool(Tool):
    name = "get_certificate_request"
    description = (
        "按申请单号查询证明办理进度。只读。"
        "何时用：问证明办好了没、什么时候能取。"
        "何时不用：还没提交申请时先引导创建申请。"
    )
    risk = ToolRisk.READ
    input_model = RequestIdInput

    async def execute(self, parsed: RequestIdInput, context: ToolContext) -> ToolResult:
        record = _CERTIFICATE_REQUESTS.get(parsed.request_id)
        if record is None or record["user_id"] != context.user_id:
            return ToolResult(name=self.name, success=True, output={"request_id": parsed.request_id, "found": False})
        return ToolResult(name=self.name, success=True, output={"found": True, **record})


class CancelRequestTool(Tool):
    name = "cancel_request"
    description = (
        "撤销已提交的报修或证明申请（destructive，须用户确认）。"
        "何时用：用户明确要取消/撤回某个申请单。"
        "何时不用：只问怎么取消时用 search_knowledge。"
        "参数 request_id 为 RP-… 或 CR-… 单号。"
    )
    risk = ToolRisk.DESTRUCTIVE
    input_model = RequestIdInput

    async def execute(self, parsed: RequestIdInput, context: ToolContext) -> ToolResult:
        for store in (_REPAIR_TICKETS, _CERTIFICATE_REQUESTS):
            record = store.get(parsed.request_id)
            if record is not None and record["user_id"] == context.user_id:
                record["status"] = "cancelled"
                return ToolResult(name=self.name, success=True, output={"request_id": parsed.request_id, "status": "cancelled"})
        return ToolResult(name=self.name, success=True, output={"request_id": parsed.request_id, "found": False})


class SearchCoursesTool(Tool):
    name = "search_courses"
    description = (
        "按关键词检索课程库：课程名、学分、类别、教师、先修要求、简介。只读。"
        "何时用：查某门课是否开设、学分多少、先修要求。"
        "何时不用：让系统推荐课程用 recommend_courses；培养方案政策用 search_knowledge。"
    )
    risk = ToolRisk.READ
    input_model = CourseSearchInput

    async def execute(self, parsed: CourseSearchInput, context: ToolContext) -> ToolResult:
        needle = parsed.query.lower()
        rows = [
            course
            for course in _COURSES
            if needle in course["name"].lower()
            or needle in course["course_code"].lower()
            or needle in course["teacher"].lower()
            or needle in course["category"].lower()
            or needle in course["description"].lower()
        ]
        return ToolResult(name=self.name, success=True, output={"courses": rows})


class RecommendCoursesTool(Tool):
    name = "recommend_courses"
    description = (
        "按兴趣方向推荐选修课，返回课程亮点、学分与先修要求。只读。"
        "何时用：推荐几门通识课、想学 AI 选什么课。"
        "何时不用：已知课程名要查详情用 search_courses。"
    )
    risk = ToolRisk.READ
    input_model = CourseRecommendInput

    async def execute(self, parsed: CourseRecommendInput, context: ToolContext) -> ToolResult:
        interest = parsed.interest.lower()
        rows = [
            course
            for course in _COURSES
            if interest in course["description"].lower()
            or interest in course["name"].lower()
            or interest in course["category"].lower()
        ]
        if not rows:
            rows = sorted(_COURSES, key=lambda item: item["rating"], reverse=True)
        rows = sorted(rows, key=lambda item: item["rating"], reverse=True)[: parsed.limit]
        return ToolResult(
            name=self.name,
            success=True,
            output={"interest": parsed.interest, "courses": rows, "note": "推荐结果仅供参考，请以教务系统课程容量为准"},
        )
