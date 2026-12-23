from types import SimpleNamespace

import pytest

from app.config.settings import Settings
from app.providers.fake import FakeLLMProvider
from eval.runner import _generate_answer_payload, eval_retrieval


@pytest.mark.asyncio
async def test_real_model_eval_rejects_hash_fallback(monkeypatch) -> None:
    monkeypatch.setenv("REQUIRE_REAL_MODELS", "1")
    monkeypatch.setattr(
        "app.config.settings.get_settings", lambda: Settings(_env_file=None, app_env="testing")
    )
    monkeypatch.setattr(
        "app.providers.embeddings.build_embedding_provider",
        lambda settings: SimpleNamespace(backend="hash"),
    )
    with pytest.raises(RuntimeError, match="refusing to evaluate hash fallback"):
        await eval_retrieval()


@pytest.mark.asyncio
async def test_generation_eval_preserves_refusal_flag() -> None:
    llm = FakeLLMProvider(
        {"退课条件": '{"answer":"证据不足，无法确认。","citation_chunk_ids":[],"refused":true}'}
    )
    result = await _generate_answer_payload(llm, "退课条件是什么", "(无检索结果)")
    assert result.refused is True
    assert result.answer == "证据不足，无法确认。"
