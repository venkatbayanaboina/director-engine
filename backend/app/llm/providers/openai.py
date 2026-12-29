"""OpenAI Chat Completions provider and OpenAI-compatible (vLLM, P7) provider. Raw HTTP via httpx.

Structured output: `response_format: {type: json_schema, json_schema: {name, schema, strict: false}}`
(strict mode would need every object closed and every field required, which the scene schema is not).
The compatible provider can instead send vLLM's `guided_json` (DE_LLM_COMPAT_MODE=guided_json).
"""

from __future__ import annotations

import time
from typing import Any

import httpx
from pydantic import SecretStr

from app.llm.errors import LLMOutputInvalid, LLMUnavailable
from app.llm.gateway import LLMResult
from app.llm.providers._http import Sleep, as_int, parse_json_text, post_json
from app.llm.schema_utils import strip_keys

OPENAI_URL = "https://api.openai.com/v1/chat/completions"
_REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def _schema_slug(schema_name: str) -> str:
    return "".join(c if c.isalnum() or c in "_-" else "_" for c in schema_name)[:64] or "output"


class _ChatCompletionsBase:
    name = "openai"
    key_hint = "OPENAI_API_KEY"

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        model: str,
        timeout_s: float,
        url: str,
        transport: httpx.BaseTransport | None,
        sleep: Sleep,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.url = url
        self._transport = transport
        self._sleep = sleep

    def __repr__(self) -> str:
        key_set = self._api_key is not None
        return f"{type(self).__name__}(model={self.model!r}, url={self.url!r}, key_set={key_set})"

    # -- subclass hooks
    def _token_fields(self, max_tokens: int, temperature: float) -> dict[str, Any]:
        raise NotImplementedError

    def _format_fields(self, json_schema: dict[str, Any], schema_name: str) -> dict[str, Any]:
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": _schema_slug(schema_name),
                    "schema": strip_keys(json_schema),
                    "strict": False,
                },
            }
        }

    def _check_ready(self) -> None:
        return None

    def build_request(
        self,
        system: str,
        user: str,
        json_schema: dict[str, Any],
        *,
        schema_name: str,
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        body.update(self._token_fields(max_tokens, temperature))
        body.update(self._format_fields(json_schema, schema_name))
        return body

    def parse_response(self, data: dict[str, Any], *, latency_ms: float) -> LLMResult:
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise LLMOutputInvalid(f"{self.name} returned no choices.")
        choice = choices[0]
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        if msg.get("refusal"):
            raise LLMOutputInvalid(f"{self.name} declined the request: {str(msg['refusal'])[:200]}")
        if choice.get("finish_reason") == "length":
            raise LLMOutputInvalid(f"{self.name} output was cut off (length).", raw_output=str(text))
        if not isinstance(text, str) or not text.strip():
            raise LLMOutputInvalid(f"{self.name} returned empty content.")
        parsed = parse_json_text(text, self.name)
        usage = data.get("usage") or {}
        return LLMResult(
            text=text,
            parsed=parsed,
            model=str(data.get("model") or self.model),
            provider=self.name,
            input_tokens=as_int(usage.get("prompt_tokens")),
            output_tokens=as_int(usage.get("completion_tokens")),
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
        self._check_ready()
        body = self.build_request(
            system, user, json_schema, schema_name=schema_name, max_tokens=max_tokens, temperature=temperature
        )
        headers = {"content-type": "application/json"}
        if self._api_key is not None and self._api_key.get_secret_value():
            headers["authorization"] = f"Bearer {self._api_key.get_secret_value()}"
        t0 = time.perf_counter()
        data = post_json(
            provider=self.name,
            url=self.url,
            headers=headers,
            body=body,
            timeout_s=self.timeout_s,
            key_hint=self.key_hint,
            transport=self._transport,
            sleep=self._sleep,
        )
        return self.parse_response(data, latency_ms=(time.perf_counter() - t0) * 1000.0)


class OpenAIProvider(_ChatCompletionsBase):
    name = "openai"

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        model: str,
        timeout_s: float = 30.0,
        url: str = OPENAI_URL,
        transport: httpx.BaseTransport | None = None,
        sleep: Sleep = time.sleep,
    ) -> None:
        super().__init__(
            api_key=api_key, model=model, timeout_s=timeout_s, url=url, transport=transport, sleep=sleep
        )

    def _check_ready(self) -> None:
        if self._api_key is None or not self._api_key.get_secret_value():
            raise LLMUnavailable(
                "OPENAI_API_KEY is not set. Set OPENAI_API_KEY in .env or use DE_LLM_PROVIDER=mock."
            )

    def _token_fields(self, max_tokens: int, temperature: float) -> dict[str, Any]:
        fields: dict[str, Any] = {"max_completion_tokens": max_tokens}
        if not self.model.startswith(_REASONING_PREFIXES):  # reasoning models reject temperature
            fields["temperature"] = temperature
        return fields


class OpenAICompatibleProvider(_ChatCompletionsBase):
    """Self-hosted OpenAI-compatible server (vLLM). Base URL from DE_LLM_BASE_URL, e.g. http://host:8001/v1."""

    name = "openai_compatible"
    key_hint = "OPENAI_API_KEY (optional for vLLM)"

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        model: str,
        base_url: str,
        timeout_s: float = 30.0,
        mode: str = "response_format",
        extra_body: dict[str, Any] | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Sleep = time.sleep,
    ) -> None:
        url = base_url.rstrip("/") + "/chat/completions" if base_url else ""
        super().__init__(
            api_key=api_key, model=model, timeout_s=timeout_s, url=url, transport=transport, sleep=sleep
        )
        self.mode = mode
        self.extra_body: dict[str, Any] = dict(extra_body or {})

    def build_request(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        body = super().build_request(*args, **kwargs)
        # DE_LLM_EXTRA_BODY (e.g. chat_template_kwargs) must not override the core request fields.
        for key, value in self.extra_body.items():
            body.setdefault(key, value)
        return body

    def _check_ready(self) -> None:
        if not self.url:
            raise LLMUnavailable(
                "DE_LLM_BASE_URL is not set. Set it to your server, e.g. http://localhost:8001/v1, "
                "or use DE_LLM_PROVIDER=mock."
            )
        if not self.model:
            raise LLMUnavailable(
                "DE_LLM_MODEL is not set. Set it to the served model name, or use DE_LLM_PROVIDER=mock."
            )

    def _token_fields(self, max_tokens: int, temperature: float) -> dict[str, Any]:
        return {"max_tokens": max_tokens, "temperature": temperature}

    def _format_fields(self, json_schema: dict[str, Any], schema_name: str) -> dict[str, Any]:
        if self.mode == "guided_json":
            return {"guided_json": strip_keys(json_schema)}
        return super()._format_fields(json_schema, schema_name)
