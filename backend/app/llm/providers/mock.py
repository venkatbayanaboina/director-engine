"""Mock provider ("mock"): deterministic, offline, rule-based scene director (FR-SCN-05).

- schema "SceneGraph": parses `<prompt>…</prompt>` (+ optional `<style>`, `<camera_preset>`) from the user
  message and lays out a complete scene graph.
- schema "ChatEditResult": parses `<scene>{summary json}</scene>` and `<instruction>…</instruction>` and
  returns patch ops. An instruction it cannot map yields `{"ops": [], ...}`; the editor turns that into a
  clear `llm_output_invalid` message.
Latency is 0; token counts are word counts. Nothing is executed or evaluated.
"""

from __future__ import annotations

import json
from typing import Any

from app.llm.errors import LLMOutputInvalid
from app.llm.gateway import LLMResult
from app.llm.providers.mock_edit import edit_scene
from app.llm.providers.mock_lexicon import extract_tag, word_count
from app.llm.providers.mock_scene import build_scene
from app.schemas.scene import Preset

MOCK_MODEL = "mock-director-1"
_PRESETS: tuple[str, ...] = Preset.__args__  # type: ignore[attr-defined]


class MockProvider:
    name = "mock"

    def __init__(self, model: str = MOCK_MODEL) -> None:
        self.model = model

    def __repr__(self) -> str:
        return f"MockProvider(model={self.model!r})"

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
        del json_schema, max_tokens, temperature
        if schema_name == "SceneGraph":
            out = self._scene(user)
        elif schema_name == "ChatEditResult":
            out = self._edit(user)
        else:
            raise LLMOutputInvalid(f"mock provider does not support schema '{schema_name}'.")
        text = json.dumps(out, separators=(",", ":"))
        return LLMResult(
            text=text,
            parsed=out,
            model=self.model,
            provider=self.name,
            input_tokens=word_count(system) + word_count(user),
            output_tokens=word_count(text.replace(",", " ")),
            latency_ms=0.0,
        )

    @staticmethod
    def _scene(user: str) -> dict[str, Any]:
        prompt = extract_tag(user, "prompt")
        if prompt is None:
            prompt = user
        style = extract_tag(user, "style") or None
        preset = extract_tag(user, "camera_preset") or None
        if preset not in _PRESETS:
            preset = None
        return build_scene(prompt, style=style, camera_preset=preset)

    @staticmethod
    def _edit(user: str) -> dict[str, Any]:
        raw_scene = extract_tag(user, "scene")
        instruction = extract_tag(user, "instruction")
        if raw_scene is None or instruction is None:
            raise LLMOutputInvalid("mock editor needs <scene> and <instruction> in the user message.")
        try:
            summary = json.loads(raw_scene)
        except json.JSONDecodeError as e:
            raise LLMOutputInvalid("mock editor could not read the scene summary.") from e
        if not isinstance(summary, dict):
            raise LLMOutputInvalid("mock editor could not read the scene summary.")
        return edit_scene(summary, instruction)
