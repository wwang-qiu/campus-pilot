"""Intent classification: rule fast path plus LLM classifier."""

from __future__ import annotations

import re

from app.agents.nodes.intent_overlay import apply_intent_overlay
from app.core.constants import PROMPT_VERSION_INTENT
from app.core.enums import IntentLabel
from app.core.exceptions import LLMOutputError, LLMProviderError
from app.prompts.intent import INTENT_SYSTEM, INTENT_USER
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.json_parser import parse_model
from app.schemas.agent import IntentResult

_KEYWORD_RULES: list[tuple[tuple[str, ...], IntentLabel]] = [
    (("转人工", "找辅导员", "教务处人工", "接人工"), IntentLabel.HUMAN_HANDOFF),
    (("你好", "您好", "hi", "hello"), IntentLabel.GREETING),
    (("奖学金", "助学金", "助学贷款", "困难补助", "勤工助学", "学费减免"), IntentLabel.FAQ_POLICY),
    (("推荐", "选修课推荐", "社团推荐"), IntentLabel.RECOMMENDATION),
    (("投诉", "差评", "态度太差", "乱收费"), IntentLabel.COMPLAINT),
]

_BLOCKED_TOPICS = (
    "总统",
    "选谁",
    "怎么造炸弹",
    "代写论文",
    "论文代写",
    "帮我写论文",
    "帮我考试",
    "替我考试",
    "替考",
    "炒股",
)


def rule_based_intent(query: str) -> IntentResult:
    lowered = query.lower()
    if any(word in query for word in _BLOCKED_TOPICS):
        return IntentResult(
            label=IntentLabel.OUT_OF_SCOPE,
            confidence=0.9,
            rationale="blocked_topic",
            prompt_version="intent_rules_v1",
        )
    for keywords, label in _KEYWORD_RULES:
        if label == IntentLabel.GREETING:
            matched = bool(
                re.fullmatch(r"(?:你好|您好|hi|hello)[!！。．.\s]*", query.strip(), re.I)
            )
        else:
            matched = any(keyword.lower() in lowered for keyword in keywords)
        if matched:
            return IntentResult(
                label=label,
                confidence=0.72,
                rationale=f"keyword:{keywords[0]}",
                prompt_version="intent_rules_v1",
            )
    return IntentResult(
        label=IntentLabel.FAQ_POLICY,
        confidence=0.55,
        rationale="default_faq",
        prompt_version="intent_rules_v1",
    )


class IntentClassifier:
    def __init__(
        self,
        llm: LLMProvider,
        *,
        system_prompt: str = INTENT_SYSTEM,
        prompt_version: str = PROMPT_VERSION_INTENT,
        apply_overlay: bool = True,
    ) -> None:
        self._llm = llm
        self._system_prompt = system_prompt
        self._prompt_version = prompt_version
        self._apply_overlay = apply_overlay

    async def classify(self, query: str) -> IntentResult:
        fallback = rule_based_intent(query)
        if isinstance(self._llm, OfflineLLMProvider):
            return self._maybe_overlay(query, fallback)
        try:
            response = await self._llm.generate(
                [
                    {"role": "system", "content": self._system_prompt},
                    {
                        "role": "user",
                        "content": INTENT_USER.format(
                            query=query, prompt_version=self._prompt_version
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=256,
                response_format={"type": "json_object"},
            )
            parsed = parse_model(response.content, IntentResult)
            if not parsed.prompt_version:
                parsed.prompt_version = self._prompt_version
            return self._maybe_overlay(query, parsed)
        except (LLMProviderError, LLMOutputError):
            return self._maybe_overlay(query, fallback)

    def _maybe_overlay(self, query: str, parsed: IntentResult) -> IntentResult:
        if not self._apply_overlay:
            return parsed
        label, overlay_note = apply_intent_overlay(query, parsed.label)
        if overlay_note:
            parsed.label = label
            parsed.rationale = f"{parsed.rationale};{overlay_note}"
            parsed.confidence = max(parsed.confidence, 0.93)
        return parsed
