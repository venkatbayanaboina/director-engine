"""Gateway + hosted providers: request building, response parsing, retries, secrets (no real network)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from app.llm.errors import LLMOutputInvalid, LLMUnavailable
from app.llm.gateway import LLMProvider, get_provider
from app.llm.providers.anthropic import AnthropicProvider, tool_name_for
from app.llm.providers.gemini import GeminiProvider
from app.llm.providers.mock import MockProvider
from app.llm.providers.openai import OpenAICompatibleProvider, OpenAIProvider
from app.llm.schema_utils import editor_json_schema, planner_json_schema
from app.llm.settings import LLMSettings

SECRET = "sk-test-SECRET-123456789"
SCHEMA: dict[str, Any] = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


def _no_sleep(_: float) -> None:
    return None


class Recorder:
    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = responses
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def body(self, i: int = 0) -> dict[str, Any]:
        data: dict[str, Any] = json.loads(self.requests[i].content)
        return data


def _settings(**kw: Any) -> LLMSettings:
    return LLMSettings(_env_file=None, **kw)


# ---------------------------------------------------------------- gateway / settings
def test_default_provider_is_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DE_LLM_PROVIDER", raising=False)
    p = get_provider(settings=_settings())
    assert isinstance(p, MockProvider)
    assert isinstance(p, LLMProvider)


def test_get_provider_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DE_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("DE_LLM_MODEL", "claude-opus-5-6")
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    s = _settings()
    p = get_provider(settings=s)
    assert isinstance(p, AnthropicProvider)
    assert p.model == "claude-opus-5-6"
    assert SECRET not in repr(s) and SECRET not in str(s) and SECRET not in repr(p)
    assert SECRET not in s.model_dump_json()


def test_get_provider_defaults_and_unknown() -> None:
    s = _settings()
    assert isinstance(get_provider("openai", settings=s), OpenAIProvider)
    assert isinstance(get_provider("gemini", settings=s), GeminiProvider)
    assert isinstance(get_provider("openai_compatible", settings=s), OpenAICompatibleProvider)
    a = get_provider("anthropic", settings=s)
    assert isinstance(a, AnthropicProvider) and a.model == "claude-sonnet-5-6"
    with pytest.raises(LLMUnavailable) as ei:
        get_provider("nope", settings=s)
    assert ei.value.code == "llm_unavailable"


@pytest.mark.parametrize(
    ("name", "hint"),
    [
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
        ("gemini", "GEMINI_API_KEY"),
        ("openai_compatible", "DE_LLM_BASE_URL"),
    ],
)
def test_missing_key_is_actionable(name: str, hint: str) -> None:
    p = get_provider(name, settings=_settings())
    with pytest.raises(LLMUnavailable) as ei:
        p.generate_json("s", "u", SCHEMA, schema_name="X", max_tokens=10, temperature=0.0)
    assert hint in ei.value.message and "DE_LLM_PROVIDER=mock" in ei.value.message


# ---------------------------------------------------------------- schemas
def test_llm_schemas_are_cleaned() -> None:
    ps = planner_json_schema()
    text = json.dumps(ps)
    assert "discriminator" not in text
    assert "keyframes" not in ps["$defs"]["Shot"]["required"]
    assert "scene_id" not in ps.get("required", [])
    assert "kind" in ps["$defs"]["PrimitiveAsset"]["required"]
    es = editor_json_schema()
    for name in ("AddOp", "UpdateOp", "RemoveOp", "SetEnvironmentOp", "ApplyPresetOp"):
        assert "op" in es["$defs"][name]["required"]


# ---------------------------------------------------------------- anthropic
def _anthropic_ok(inp: dict[str, Any], schema_name: str = "SceneGraph") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "claude-sonnet-5-6",
            "stop_reason": "tool_use",
            "content": [
                {"type": "thinking", "thinking": ""},
                {"type": "tool_use", "id": "toolu_1", "name": tool_name_for(schema_name), "input": inp},
            ],
            "usage": {"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 20},
        },
    )


def test_anthropic_request_and_parse() -> None:
    rec = Recorder([_anthropic_ok({"a": 1})])
    p = AnthropicProvider(
        api_key=SecretStr(SECRET), model="claude-sonnet-5-6", transport=rec.transport(), sleep=_no_sleep
    )
    schema = {**SCHEMA, "properties": {"a": {"type": "integer", "discriminator": {"propertyName": "x"}}}}
    r = p.generate_json("SYS", "USER", schema, schema_name="SceneGraph", max_tokens=1000, temperature=0.3)
    req = rec.requests[0]
    assert req.url == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == SECRET
    assert req.headers["anthropic-version"]
    body = rec.body()
    assert body["model"] == "claude-sonnet-5-6" and body["max_tokens"] == 1000
    assert "temperature" not in body
    assert body["tools"][0]["name"] == "emit_scenegraph"
    assert "discriminator" not in json.dumps(body["tools"][0]["input_schema"])
    assert body["tool_choice"]["type"] == "auto"
    assert body["system"][0]["text"].startswith("SYS")
    assert body["messages"] == [{"role": "user", "content": "USER"}]
    assert r.parsed == {"a": 1} and r.provider == "anthropic"
    assert (r.input_tokens, r.output_tokens) == (120, 50)


def test_anthropic_text_fallback_and_stop_reasons() -> None:
    p = AnthropicProvider(api_key=SecretStr(SECRET), model="m", sleep=_no_sleep)
    r = p.parse_response(
        {
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": '```json\n{"a": 2}\n```'}],
            "usage": {"input_tokens": 1, "output_tokens": 2},
        },
        schema_name="X",
        latency_ms=1.0,
    )
    assert r.parsed == {"a": 2}
    for stop in ("refusal", "max_tokens", "schema_enforcement_failed"):
        with pytest.raises(LLMOutputInvalid):
            p.parse_response({"stop_reason": stop, "content": []}, schema_name="X", latency_ms=1.0)
    with pytest.raises(LLMOutputInvalid):
        p.parse_response(
            {"stop_reason": "end_turn", "content": [{"type": "text", "text": "no json"}]},
            schema_name="X",
            latency_ms=1.0,
        )


def test_retry_once_on_429_then_success() -> None:
    rec = Recorder(
        [
            httpx.Response(429, headers={"retry-after": "2"}, json={"error": {"message": "slow"}}),
            _anthropic_ok({"a": 3}),
        ]
    )
    slept: list[float] = []
    p = AnthropicProvider(api_key=SecretStr(SECRET), model="m", transport=rec.transport(), sleep=slept.append)
    r = p.generate_json("s", "u", SCHEMA, schema_name="SceneGraph", max_tokens=10, temperature=0)
    assert r.parsed == {"a": 3} and len(rec.requests) == 2 and slept == [2.0]


def test_two_5xx_raise_unavailable_without_leaking_key() -> None:
    rec = Recorder(
        [
            httpx.Response(503, json={"error": {"message": "overloaded"}}),
            httpx.Response(529, json={"error": {"message": "overloaded"}}),
        ]
    )
    p = AnthropicProvider(api_key=SecretStr(SECRET), model="m", transport=rec.transport(), sleep=_no_sleep)
    with pytest.raises(LLMUnavailable) as ei:
        p.generate_json("s", "u", SCHEMA, schema_name="X", max_tokens=10, temperature=0)
    assert len(rec.requests) == 2
    assert SECRET not in str(ei.value) and SECRET not in repr(ei.value)


def test_auth_error_and_400_and_timeout() -> None:
    rec = Recorder([httpx.Response(401, json={"error": {"message": "bad key"}})])
    p = AnthropicProvider(api_key=SecretStr(SECRET), model="m", transport=rec.transport(), sleep=_no_sleep)
    with pytest.raises(LLMUnavailable, match="ANTHROPIC_API_KEY"):
        p.generate_json("s", "u", SCHEMA, schema_name="X", max_tokens=10, temperature=0)
    rec = Recorder([httpx.Response(400, json={"error": {"message": "bad schema"}})])
    p = AnthropicProvider(api_key=SecretStr(SECRET), model="m", transport=rec.transport(), sleep=_no_sleep)
    with pytest.raises(LLMUnavailable, match="bad schema"):
        p.generate_json("s", "u", SCHEMA, schema_name="X", max_tokens=10, temperature=0)

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    p = AnthropicProvider(
        api_key=SecretStr(SECRET), model="m", transport=httpx.MockTransport(boom), sleep=_no_sleep
    )
    with pytest.raises(LLMUnavailable, match="timed out"):
        p.generate_json("s", "u", SCHEMA, schema_name="X", max_tokens=10, temperature=0)


def test_connect_error_retried_then_unavailable() -> None:
    calls: list[int] = []

    def fail(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        raise httpx.ConnectError("refused", request=request)

    p = OpenAIProvider(
        api_key=SecretStr(SECRET), model="gpt-5-mini", transport=httpx.MockTransport(fail), sleep=_no_sleep
    )
    with pytest.raises(LLMUnavailable, match="unreachable"):
        p.generate_json("s", "u", SCHEMA, schema_name="X", max_tokens=10, temperature=0)
    assert len(calls) == 2


# ---------------------------------------------------------------- openai / compatible
def _openai_ok(content: str, finish: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "gpt-5-mini",
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        },
    )


def test_openai_request_and_parse() -> None:
    rec = Recorder([_openai_ok('{"a": 4}')])
    p = OpenAIProvider(
        api_key=SecretStr(SECRET), model="gpt-5-mini", transport=rec.transport(), sleep=_no_sleep
    )
    r = p.generate_json("SYS", "USER", SCHEMA, schema_name="ChatEditResult", max_tokens=500, temperature=0.2)
    req = rec.requests[0]
    assert req.url == "https://api.openai.com/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {SECRET}"
    body = rec.body()
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["name"] == "ChatEditResult"
    assert body["response_format"]["json_schema"]["strict"] is False
    assert body["max_completion_tokens"] == 500 and "temperature" not in body  # reasoning model
    assert body["messages"][0] == {"role": "system", "content": "SYS"}
    assert r.parsed == {"a": 4} and (r.input_tokens, r.output_tokens) == (11, 7)


def test_openai_truncated_and_refusal() -> None:
    p = OpenAIProvider(api_key=SecretStr(SECRET), model="gpt-4.1", sleep=_no_sleep)
    with pytest.raises(LLMOutputInvalid, match="cut off"):
        p.parse_response(json.loads(_openai_ok('{"a"', "length").content), latency_ms=0)
    refusal = {"choices": [{"message": {"content": None, "refusal": "no"}, "finish_reason": "stop"}]}
    with pytest.raises(LLMOutputInvalid, match="declined"):
        p.parse_response(refusal, latency_ms=0)
    body = p.build_request("s", "u", SCHEMA, schema_name="X", max_tokens=5, temperature=0.4)
    assert body["temperature"] == 0.4


def test_openai_compatible_modes() -> None:
    rec = Recorder([_openai_ok('{"a": 5}'), _openai_ok('{"a": 6}')])
    p = OpenAICompatibleProvider(
        api_key=None,
        model="qwen",
        base_url="http://localhost:8001/v1/",
        transport=rec.transport(),
        sleep=_no_sleep,
    )
    assert p.generate_json("s", "u", SCHEMA, schema_name="X", max_tokens=9, temperature=0.1).parsed == {
        "a": 5
    }
    assert str(rec.requests[0].url) == "http://localhost:8001/v1/chat/completions"
    assert "authorization" not in rec.requests[0].headers
    assert rec.body(0)["max_tokens"] == 9 and "response_format" in rec.body(0)
    g = OpenAICompatibleProvider(
        api_key=None,
        model="qwen",
        base_url="http://localhost:8001/v1",
        mode="guided_json",
        transport=rec.transport(),
        sleep=_no_sleep,
    )
    g.generate_json("s", "u", SCHEMA, schema_name="X", max_tokens=9, temperature=0.1)
    assert rec.body(1)["guided_json"] == SCHEMA and "response_format" not in rec.body(1)


# ---------------------------------------------------------------- gemini
def test_gemini_request_and_parse() -> None:
    resp = httpx.Response(
        200,
        json={
            "candidates": [{"content": {"parts": [{"text": '{"a": 7}'}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 8, "thoughtsTokenCount": 2},
            "modelVersion": "gemini-3.5-flash-lite",
        },
    )
    schema = {"type": "object", "properties": {"op": {"const": "add", "default": "add", "pattern": "x"}}}

    # default: schema mode "prompt" -> schema in the system instruction, thinking level "low"
    rec = Recorder([resp])
    p = GeminiProvider(
        api_key=SecretStr(SECRET), model="gemini-3.5-flash-lite", transport=rec.transport(), sleep=_no_sleep
    )
    r = p.generate_json("SYS", "USER", schema, schema_name="X", max_tokens=100, temperature=0.2)
    req = rec.requests[0]
    assert req.url.path.endswith("/models/gemini-3.5-flash-lite:generateContent")
    assert SECRET not in str(req.url) and req.headers["x-goog-api-key"] == SECRET
    gc = rec.body()["generationConfig"]
    assert gc["responseMimeType"] == "application/json" and "responseJsonSchema" not in gc
    assert gc["thinkingConfig"] == {"thinkingLevel": "low"}
    sys_text = rec.body()["systemInstruction"]["parts"][0]["text"]
    assert sys_text.startswith("SYS\n\nReturn ONLY a JSON object") and '"op":{"enum":["add"]}' in sys_text
    assert r.parsed == {"a": 7} and (r.input_tokens, r.output_tokens) == (30, 10)

    # strict: responseJsonSchema, system untouched; older models get no thinkingLevel
    rec = Recorder([resp])
    p = GeminiProvider(
        api_key=SecretStr(SECRET),
        model="gemini-2.5-pro",
        schema_mode="strict",
        transport=rec.transport(),
        sleep=_no_sleep,
    )
    p.generate_json("SYS", "USER", schema, schema_name="X", max_tokens=100, temperature=0.2)
    gc = rec.body()["generationConfig"]
    assert gc["responseJsonSchema"]["properties"]["op"] == {"enum": ["add"]} and "thinkingConfig" not in gc
    assert rec.body()["systemInstruction"]["parts"][0]["text"] == "SYS"


def test_gemini_thinking_level_rules() -> None:
    from app.llm.providers.gemini import thinking_level_for

    assert thinking_level_for("gemini-3.8-flash", "low") == "low"
    assert thinking_level_for("models/gemini-4-neon", "HIGH") == "high"
    assert thinking_level_for("gemini-helium", "medium") == "medium"
    for model, effort in [("gemini-2.5-flash", "low"), ("gemma-4-31b-it", "low"), ("gemini-3.8-flash", "")]:
        assert thinking_level_for(model, effort) is None


def test_gemini_retries_high_demand_twice() -> None:
    busy = httpx.Response(
        503, json={"error": {"message": "This model is currently experiencing high demand."}}
    )
    ok = httpx.Response(
        200, json={"candidates": [{"content": {"parts": [{"text": '{"a": 1}'}]}, "finishReason": "STOP"}]}
    )
    rec = Recorder([busy, busy, ok])
    slept: list[float] = []
    p = GeminiProvider(
        api_key=SecretStr(SECRET), model="gemini-3.8-flash", transport=rec.transport(), sleep=slept.append
    )
    assert p.generate_json("s", "u", SCHEMA, schema_name="X", max_tokens=10, temperature=0).parsed == {"a": 1}
    assert len(rec.requests) == 3 and slept == [1.0, 2.0]
    rec = Recorder([busy, busy, busy])
    p = GeminiProvider(
        api_key=SecretStr(SECRET), model="gemini-3.8-flash", transport=rec.transport(), sleep=_no_sleep
    )
    with pytest.raises(LLMUnavailable, match="high demand"):
        p.generate_json("s", "u", SCHEMA, schema_name="X", max_tokens=10, temperature=0)
    assert len(rec.requests) == 3


def test_gemini_bad_finish() -> None:
    p = GeminiProvider(api_key=SecretStr(SECRET), model="g", sleep=_no_sleep)
    with pytest.raises(LLMOutputInvalid):
        p.parse_response(
            {"candidates": [{"content": {"parts": [{"text": "{"}]}, "finishReason": "MAX_TOKENS"}]},
            latency_ms=0,
        )
    with pytest.raises(LLMOutputInvalid, match="blocked"):
        p.parse_response({"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}}, latency_ms=0)


# ---------------------------------------------------------------- mock provider basics
def test_mock_provider_reports_word_counts_and_zero_latency() -> None:
    p = MockProvider()
    r = p.generate_json(
        "one two", "<prompt>a red car</prompt>", {}, schema_name="SceneGraph", max_tokens=10, temperature=0
    )
    assert r.latency_ms == 0.0 and r.input_tokens == 5 and r.output_tokens > 0
    assert r.parsed is not None and json.loads(r.text) == r.parsed
    with pytest.raises(LLMOutputInvalid):
        p.generate_json("", "", {}, schema_name="Other", max_tokens=1, temperature=0)
