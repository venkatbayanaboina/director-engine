"""Google Gemini provider (generateContent REST API via httpx).

Structured output: `generationConfig.responseMimeType = application/json` + `responseJsonSchema`
(JSON Schema subset; unsupported keywords are stripped and `const` becomes a one-value `enum`).
"""

from __future__ import annotations

import time
from typing import Any

import httpx
from pydantic import SecretStr

from app.llm.errors import LLMOutputInvalid, LLMUnavailable
from app.llm.gateway import LLMResult
from app.llm.providers._http import Sleep, as_int, parse_json_text, post_json
from app.llm.schema_utils import GEMINI_DROP_KEYS, strip_keys

API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        model: str,
        timeout_s: float = 30.0,
        api_base: str = API_BASE,
        transport: httpx.BaseTransport | None = None,
        sleep: Sleep = time.sleep,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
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
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": strip_keys(json_schema, GEMINI_DROP_KEYS, const_to_enum=True),
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            },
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
        )
        return self.parse_response(data, latency_ms=(time.perf_counter() - t0) * 1000.0)
