from app.skills.loader import match_skill


def test_match_skill_by_trigger() -> None:
    skill = match_skill("退课之后还能选吗", "faq_policy")
    assert skill is not None
    assert skill["name"] == "request_cancellation"
    assert "create_certificate_request" in skill["tools"]


def test_match_skill_by_intent_when_no_trigger() -> None:
    skill = match_skill("查一下 20230001", "student_record")
    assert skill is not None
    assert skill["name"] == "student_record_query"


def test_no_skill_for_chitchat() -> None:
    assert match_skill("今天天气真好", "chitchat") is None
