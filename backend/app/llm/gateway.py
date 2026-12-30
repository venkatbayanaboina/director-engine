"""LLM gateway (C4): one interface, pluggable providers selected by configuration (FR-SCN-05).

All providers return JSON constrained by a JSON Schema (vendor structured-output / JSON mode).
LLM output is untrusted data: callers parse and validate it, never execute it (NFR-SEC-02).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from app.llm.errors import LLMUnavailable
from app.llm.settings import PROVIDER_NAMES, LLMSettings, load_settings


class LLMResult(BaseModel):
    text: str
    parsed: dict[str, Any] | None
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


@runtime_checkable
class LLMProvider(Protocol):
    name: str

    def generate_json(
        self,
        system: str,
        user: str,
        json_schema: dict[str, Any],
        *,
        schema_name: str,
        max_tokens: int,
        temperature: float,
    ) -> LLMResult: ...


def get_provider(name: str | None = None, *, settings: LLMSettings | None = None) -> LLMProvider:
    """Provider from `name` or env `DE_LLM_PROVIDER` (default "mock")."""
    s = settings or load_settings()
    pname = (name or s.provider or "mock").strip().lower()
    model = s.resolved_model(pname)
    if pname == "mock":
        from app.llm.providers.mock import MockProvider

        return MockProvider()
    if pname == "anthropic":
        from app.llm.providers.anthropic import AnthropicProvider

        return AnthropicProvider(
            api_key=s.anthropic_api_key, model=model, timeout_s=s.timeout_s, effort=s.effort
        )
    if pname == "openai":
        from app.llm.providers.openai import OpenAIProvider

        return OpenAIProvider(api_key=s.openai_api_key, model=model, timeout_s=s.timeout_s)
    if pname == "gemini":
        from app.llm.providers.gemini import GeminiProvider

        return GeminiProvider(
            api_key=s.gemini_api_key,
            model=model,
            timeout_s=s.timeout_s,
            schema_mode=s.gemini_schema,
            thinking=s.effort,
        )
    if pname == "openai_compatible":
        from app.llm.providers.openai import OpenAICompatibleProvider

        return OpenAICompatibleProvider(
            api_key=s.openai_api_key,
            model=model,
            timeout_s=s.timeout_s,
            base_url=s.base_url,
            mode=s.compat_mode,
            extra_body=s.extra_body,
        )
    raise LLMUnavailable(
        f"Unknown LLM provider '{pname}'. Set DE_LLM_PROVIDER to one of: {', '.join(PROVIDER_NAMES)}."
    )
