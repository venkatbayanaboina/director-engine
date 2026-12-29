"""Anthropic Messages API provider (raw HTTP via httpx; no vendor SDK).

Structured output: a single tool whose `input_schema` is the JSON schema. Current Claude models
(Sonnet/Opus 5.5+) reject forced `tool_choice` ({"type": "tool"}) and sampling parameters, so the
request uses `tool_choice: auto` plus a system instruction to call the tool, and sends no temperature.
If the model answers in text instead, the JSON is parsed from the last text block.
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
from app.llm.schema_utils import strip_keys

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"
TOOL_INSTRUCTION = (
    "\n\nRespond ONLY by calling the tool `{tool}` exactly once with the complete JSON as its input."
)


def tool_name_for(schema_name: str) -> str:
    return "emit_" + "".join(c if c.isalnum() else "_" for c in schema_name).lower()


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        model: str,
        timeout_s: float = 30.0,
        effort: str = "low",
        url: str = API_URL,
        transport: httpx.BaseTransport | None = None,
        sleep: Sleep = time.sleep,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.effort = effort
        self.url = url
        self._transport = transport
        self._sleep = sleep

    def __repr__(self) -> str:
        return f"AnthropicProvider(model={self.model!r}, key_set={self._api_key is not None})"

    def build_request(
        self, system: str, user: str, json_schema: dict[str, Any], *, schema_name: str, max_tokens: int
    ) -> dict[str, Any]:
        tool = tool_name_for(schema_name)
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": [
                {
                    "type": "text",
                    "text": system + TOOL_INSTRUCTION.format(tool=tool),
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [{"role": "user", "content": user}],
            "tools": [
                {
                    "name": tool,
                    "description": f"Return the {schema_name} JSON object.",
                    "input_schema": strip_keys(json_schema),
                }
            ],
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        }
        if self.effort:
            body["output_config"] = {"effort": self.effort}
        return body

    def parse_response(self, data: dict[str, Any], *, schema_name: str, latency_ms: float) -> LLMResult:
        stop = data.get("stop_reason")
        content = data.get("content") or []
        raw = json.dumps(content)[:20000]
        if stop == "refusal":
            raise LLMOutputInvalid("anthropic declined the request (stop_reason=refusal).", raw_output=raw)
        if stop == "max_tokens":
            raise LLMOutputInvalid("anthropic output was cut off (max_tokens reached).", raw_output=raw)
        if stop == "schema_enforcement_failed":
            raise LLMOutputInvalid("anthropic output did not match the schema.", raw_output=raw)
        tool = tool_name_for(schema_name)
        parsed: dict[str, Any] | None = None
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("name") == tool:
                inp = block.get("input")
                if isinstance(inp, dict):
                    parsed = inp
                    break
        if parsed is None:
            texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            if not texts:
                raise LLMOutputInvalid("anthropic returned neither a tool call nor text.", raw_output=raw)
            parsed = parse_json_text(str(texts[-1]), "anthropic")
        usage = data.get("usage") or {}
        input_tokens = (
            as_int(usage.get("input_tokens"))
            + as_int(usage.get("cache_read_input_tokens"))
            + as_int(usage.get("cache_creation_input_tokens"))
        )
        return LLMResult(
            text=json.dumps(parsed),
            parsed=parsed,
            model=str(data.get("model") or self.model),
            provider=self.name,
            input_tokens=input_tokens,
            output_tokens=as_int(usage.get("output_tokens")),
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
        del temperature  # rejected by current Claude models; determinism comes from the schema + prompt
        if self._api_key is None or not self._api_key.get_secret_value():
            raise LLMUnavailable(
                "ANTHROPIC_API_KEY is not set. Set ANTHROPIC_API_KEY in .env or use DE_LLM_PROVIDER=mock."
            )
        body = self.build_request(system, user, json_schema, schema_name=schema_name, max_tokens=max_tokens)
        headers = {
            "x-api-key": self._api_key.get_secret_value(),
            "anthropic-version": API_VERSION,
            "content-type": "application/json",
        }
        t0 = time.perf_counter()
        data = post_json(
            provider=self.name,
            url=self.url,
            headers=headers,
            body=body,
            timeout_s=self.timeout_s,
            key_hint="ANTHROPIC_API_KEY",
            transport=self._transport,
            sleep=self._sleep,
        )
        latency = (time.perf_counter() - t0) * 1000.0
        return self.parse_response(data, schema_name=schema_name, latency_ms=latency)
