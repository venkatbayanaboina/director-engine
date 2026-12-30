"""LLM settings from environment variables (and the repo-root `.env`, if present).

Secrets are `SecretStr`: they never appear in `repr()`, logs or error messages (NFR-SEC-01).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]

ProviderName = Literal["mock", "anthropic", "openai", "gemini", "openai_compatible"]
PROVIDER_NAMES: tuple[str, ...] = ("mock", "anthropic", "openai", "gemini", "openai_compatible")

DEFAULT_MODELS: dict[str, str] = {
    "mock": "mock-director-1",
    "anthropic": "claude-sonnet-5-6",
    "openai": "gpt-5-mini",
    "gemini": "gemini-3.5-flash-lite",  # 2.5-flash is closed to new keys (404, 2026-12-29)
    "openai_compatible": "",
}


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    provider: str = Field(default="mock", validation_alias=AliasChoices("DE_LLM_PROVIDER"))
    model: str = Field(default="", validation_alias=AliasChoices("DE_LLM_MODEL"))
    base_url: str = Field(default="", validation_alias=AliasChoices("DE_LLM_BASE_URL"))
    timeout_s: float = Field(default=90.0, gt=0, le=600, validation_alias=AliasChoices("DE_LLM_TIMEOUT_S"))
    # Anthropic: output_config.effort. Gemini 3+: thinkingConfig.thinkingLevel. "" = model default.
    effort: str = Field(default="low", validation_alias=AliasChoices("DE_LLM_EFFORT"))
    # openai_compatible only: "response_format" (OpenAI json_schema) or "guided_json" (older vLLM).
    # Gemini: "prompt" (schema in the system instruction, default) or "strict" (responseJsonSchema).
    gemini_schema: str = Field(default="prompt", validation_alias=AliasChoices("DE_LLM_GEMINI_SCHEMA"))
    compat_mode: str = Field(default="response_format", validation_alias=AliasChoices("DE_LLM_COMPAT_MODE"))
    # System-prompt profile: "full" (default) or "compact" (must match how a fine-tuned adapter was trained).
    prompt_profile: str = Field(default="full", validation_alias=AliasChoices("DE_LLM_PROMPT_PROFILE"))
    # openai_compatible only: JSON object merged into every request body, e.g.
    # {"chat_template_kwargs": {"enable_thinking": false}} for Qwen3 on vLLM. Never put secrets here.
    extra_body: dict[str, Any] = Field(
        default_factory=dict, validation_alias=AliasChoices("DE_LLM_EXTRA_BODY")
    )

    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("ANTHROPIC_API_KEY")
    )
    openai_api_key: SecretStr | None = Field(default=None, validation_alias=AliasChoices("OPENAI_API_KEY"))
    gemini_api_key: SecretStr | None = Field(default=None, validation_alias=AliasChoices("GEMINI_API_KEY"))

    def resolved_model(self, provider: str) -> str:
        return self.model or DEFAULT_MODELS.get(provider, "")


def load_settings() -> LLMSettings:
    return LLMSettings()
