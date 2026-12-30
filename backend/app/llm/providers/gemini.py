"""Google Gemini provider (generateContent REST API via httpx).

Output is JSON (`responseMimeType = application/json`). Two schema modes (`DE_LLM_GEMINI_SCHEMA`):
- `prompt` (default): the JSON Schema is appended to the system instruction and the planner/editor
  validate and repair the result. Needed because Gemini's constrained decoding rejects the full
  SceneGraph schema ("too many states for serving") on current models (measured 2026-12-29 on
  gemini-3.1-flash-lite, 3.5-flash, 3.6-flash).
- `strict`: `responseJsonSchema` (JSON Schema subset; unsupported keywords are stripped and `const`
  becomes a one-value `enum`). Use for small schemas or models that accept them.
Thinking: Gemini 3+ models get `thinkingConfig.thinkingLevel` from `DE_LLM_EFFORT` (default `low`;
the model default is slower and timed out at 30 s on scene generation). 503 "high demand" responses
are retried twice with backoff.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx
from pydantic import SecretStr

from app.llm.errors import LLMOutputInvalid, LLMUnavailable
from app.llm.gateway import LLMResult
from app.llm.providers._http import Sleep, as_int, parse_json_text, post_json
from app.llm.schema_utils import GEMINI_DROP_KEYS, strip_keys

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
SCHEMA_MODES = ("prompt", "strict")
THINKING_LEVELS = ("minimal", "low", "medium", "high")
HTTP_ATTEMPTS = 3
SCHEMA_INSTRUCTION = "\n\nReturn ONLY a JSON object that validates against this JSON Schema:\n"


def thinking_level_for(model: str, effort: str) -> str | None:
    """`thinkingLevel` for Gemini 3+ models; None for older models (2.x use thinkingBudget) or Gemma."""
    level = effort.strip().lower()
    if level not in THINKING_LEVELS:
        return None
    m = model.lower().removeprefix("models/")
    if not m.startswith("gemini-") or m.startswith(("gemini-1", "gemini-2")):
        return None
    return level


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        model: str,
        timeout_s: float = 30.0,
        schema_mode: str = "prompt",
        thinking: str = "low",
        api_base: str = API_BASE,
        transport: httpx.BaseTransport | None = None,
        sleep: Sleep = time.sleep,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.schema_mode = schema_mode if schema_mode in SCHEMA_MODES else "prompt"
        self.thinking = thinking
        self.api_base = api_base.rstrip("/")
        self._transport = transport
        self._sleep = sleep

    def __repr__(self) -> str:
        return f"GeminiProvider(model={self.model!r}, key_set={self._api_key is not None})"

    @property
    def url(self) -> str:
        # The key goes in a header, never in the URL (URLs end up in logs).
        return f"{self.api_base}/models/{self.model}:generateContent"

    def build_request(
        self, system: str, user: str, json_schema: dict[str, Any], *, max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        schema = strip_keys(json_schema, GEMINI_DROP_KEYS, const_to_enum=True)
        gen: dict[str, Any] = {
            "responseMimeType": "application/json",
            "maxOutputTokens": max_tokens,
            "temperature": temperature,
        }
        if self.schema_mode == "strict":
            gen["responseJsonSchema"] = schema
        else:
            system = system + SCHEMA_INSTRUCTION + json.dumps(schema, separators=(",", ":"))
        level = thinking_level_for(self.model, self.thinking)
        if level:
            gen["thinkingConfig"] = {"thinkingLevel": level}
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen,
        }

    def parse_response(self, data: dict[str, Any], *, latency_ms: float) -> LLMResult:
        cands = data.get("candidates") or []
        if not cands or not isinstance(cands[0], dict):
            reason = (data.get("promptFeedback") or {}).get("blockReason")
            raise LLMOutputInvalid(
                f"gemini returned no candidates{f' (blocked: {reason})' if reason else ''}."
            )
        cand = cands[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict) and not p.get("thought"))
        finish = cand.get("finishReason")
        if finish == "MAX_TOKENS":
            raise LLMOutputInvalid("gemini output was cut off (MAX_TOKENS).", raw_output=text)
        if finish not in (None, "STOP"):
            raise LLMOutputInvalid(f"gemini stopped with finishReason={finish}.", raw_output=text)
        parsed = parse_json_text(text, self.name)
        usage = data.get("usageMetadata") or {}
        return LLMResult(
            text=text,
            parsed=parsed,
            model=str(data.get("modelVersion") or self.model),
            provider=self.name,
            input_tokens=as_int(usage.get("promptTokenCount")),
            output_tokens=as_int(usage.get("candidatesTokenCount")) + as_int(usage.get("thoughtsTokenCount")),
            latency_ms=latency_ms,
        )

    def generate_json(
        self,
        system: str,
        user: str,
        json_schema: dict[str, Any],
        *,
        schema_name: str,
        max_tokens: int,
        temperature: float,
    ) -> LLMResult:
        del schema_name
        if self._api_key is None or not self._api_key.get_secret_value():
            raise LLMUnavailable(
                "GEMINI_API_KEY is not set. Set GEMINI_API_KEY in .env or use DE_LLM_PROVIDER=mock."
            )
        body = self.build_request(system, user, json_schema, max_tokens=max_tokens, temperature=temperature)
        headers = {"x-goog-api-key": self._api_key.get_secret_value(), "content-type": "application/json"}
        t0 = time.perf_counter()
        data = post_json(
            provider=self.name,
            url=self.url,
            headers=headers,
            body=body,
            timeout_s=self.timeout_s,
            key_hint="GEMINI_API_KEY",
            transport=self._transport,
            sleep=self._sleep,
            attempts=HTTP_ATTEMPTS,
        )
        return self.parse_response(data, latency_ms=(time.perf_counter() - t0) * 1000.0)
