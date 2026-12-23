"""Domain enums for intent, complexity, strategy and risk."""

from enum import Enum


class AppEnv(str, Enum):
    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"


class IntentLabel(str, Enum):
    GREETING = "greeting"
    CHITCHAT = "chitchat"
    FAQ_POLICY = "faq_policy"
    ACADEMIC_INQUIRY = "academic_inquiry"
    COURSE_INQUIRY = "course_inquiry"
    EXAM_INQUIRY = "exam_inquiry"
    TRANSACTIONAL = "transactional"
    STUDENT_RECORD = "student_record"
    CAMPUS_AFFAIRS = "campus_affairs"
    HUMAN_HANDOFF = "human_handoff"
    OUT_OF_SCOPE = "out_of_scope"
    RECOMMENDATION = "recommendation"
    COMPLAINT = "complaint"


class RetrievalStrategy(str, Enum):
    """Five-way intent routing targets.

    DIRECT: parametric / greeting answers, no retrieval.
    SINGLE: one-shot hybrid retrieval.
    MULTI: Self-RAG iterative retrieval for multi-hop questions.
    AGENT: planner + tools, optionally with retrieval.
    REFUSE: query boundary / policy refusal.
    """

    DIRECT = "direct"
    SINGLE = "single"
    MULTI = "multi"
    AGENT = "agent"
    REFUSE = "refuse"


class QueryComplexity(str, Enum):
    SIMPLE = "simple"
    SINGLE_HOP = "single_hop"
    MULTI_HOP = "multi_hop"
    TOOL_REQUIRED = "tool_required"
    OUT_OF_SCOPE = "out_of_scope"


class ToolRisk(str, Enum):
    READ = "read"
    WRITE = "write"
    DESTRUCTIVE = "destructive"
    EXTERNAL = "external"


class CompressionLevel(str, Enum):
    NONE = "none"
    SOFT_TRUNCATE = "soft_truncate"
    HARD_COMPRESS = "hard_compress"
    AUTO_COMPACT = "auto_compact"


class DocumentCategory(str, Enum):
    FAQ = "faq"
    ACADEMIC = "academic"
    EXAM = "exam"
    COURSE = "course"
    DORM = "dorm"
    SCHOLARSHIP = "scholarship"
    CERTIFICATE = "certificate"
    NETWORK = "network"
    GENERAL = "general"
