from app.agents.nodes.intent import rule_based_intent
from app.core.enums import IntentLabel, RetrievalStrategy
from app.retrieval.adaptive import rule_based_complexity
from app.schemas.agent import IntentResult


def test_greeting_goes_direct() -> None:
    intent = rule_based_intent("你好")
    assert intent.label == IntentLabel.GREETING
    routed = rule_based_complexity("你好", intent)
    assert routed.strategy == RetrievalStrategy.DIRECT


def test_repair_ticket_query_goes_agent() -> None:
    intent = IntentResult(label=IntentLabel.STUDENT_RECORD, confidence=0.9, prompt_version="t")
    routed = rule_based_complexity("查一下报修工单 RP-1001", intent)
    assert routed.strategy == RetrievalStrategy.AGENT


def test_policy_multi_hop() -> None:
    intent = IntentResult(label=IntentLabel.FAQ_POLICY, confidence=0.8, prompt_version="t")
    query = "退课超过两周但有特殊情况能申请吗"
    routed = rule_based_complexity(query, intent)
    assert routed.strategy in {RetrievalStrategy.MULTI, RetrievalStrategy.SINGLE}


def test_general_course_drop_policy_uses_retrieval() -> None:
    intent = IntentResult(label=IntentLabel.TRANSACTIONAL, confidence=0.8, prompt_version="t")
    routed = rule_based_complexity("退课规则是什么？", intent)
    assert routed.strategy == RetrievalStrategy.SINGLE


def test_transactional_intent_routes_to_agent() -> None:
    intent = IntentResult(label=IntentLabel.TRANSACTIONAL, confidence=0.8, prompt_version="t")
    routed = rule_based_complexity("退课记 W 吗？", intent)
    assert routed.strategy == RetrievalStrategy.AGENT
