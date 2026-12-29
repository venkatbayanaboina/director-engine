"""DE_LLM_EXTRA_BODY is merged into openai_compatible requests without overriding core fields."""

from __future__ import annotations

from pydantic import SecretStr

from app.llm.providers.openai import OpenAICompatibleProvider
from app.llm.settings import LLMSettings


def test_extra_body_merged_without_overriding() -> None:
    p = OpenAICompatibleProvider(
        api_key=SecretStr("x"),
        model="m",
        base_url="http://localhost:8001/v1",
        extra_body={"chat_template_kwargs": {"enable_thinking": False}, "model": "evil"},
    )
    body = p.build_request(
        system="s",
        user="u",
        json_schema={"type": "object"},
        schema_name="Scene",
        max_tokens=10,
        temperature=0.0,
    )
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["model"] == "m"


def test_extra_body_from_env(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("DE_LLM_EXTRA_BODY", '{"chat_template_kwargs": {"enable_thinking": false}}')
    s = LLMSettings(_env_file=None)  # type: ignore[call-arg]
    assert s.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
