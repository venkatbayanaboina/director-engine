"""Approved / blocked model ids for our own models (docs/09 §2, ADR-006, CMP-03).

`check_base_model` is the single gate used by the QLoRA trainer, the Wan LoRA trainer, the Modal
training app and the model registry: blocked ids are refused first, then the id must be on the
allowlist for its task. Check each size's license file before a run (docs/09 §2.1 "Conditions").
"""

from __future__ import annotations

import re

# task -> {model id (exact, or prefix ending in "*") -> license}
APPROVED_BASES: dict[str, dict[str, str]] = {
    "scene_director": {
        "Qwen/Qwen3-8B": "Apache-2.0",
        "Qwen/Qwen3.5-9B": "Apache-2.0",
        "Qwen/Qwen2.5-Coder-7B-Instruct": "Apache-2.0",
        "Qwen/Qwen2.5-Coder-7B": "Apache-2.0",
        "google/gemma-4-*": "Apache-2.0",  # TODO-verify the license file of the exact size before use
    },
    "adherence_lora": {
        "alibaba-pai/Wan2.2-VACE-Fun-A14B": "Apache-2.0",  # TODO-verify VideoX-Fun weight license
        "Wan-AI/Wan2.1-VACE-14B-diffusers": "Apache-2.0",
        "Wan-AI/Wan2.1-VACE-1.3B-diffusers": "Apache-2.0",
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers": "Apache-2.0",
    },
}
APPROVED_TEACHERS = ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "deepseek-ai/DeepSeek-V3.2")
BLOCKED_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"qwen2\.5-(coder-)?3b", "Qwen Research License (non-commercial)"),
    (r"qwen2\.5-(coder-)?72b", "Qwen license with extra terms (docs/09 §2.2)"),
    (r"llama", "Llama license (MAU caps, naming, EU restrictions)"),
    (r"mobilellm|xlam|hammer", "non-commercial research model"),
    (r"(^|/)(gpt|o1|o3|o4)|openai|claude|anthropic|gemini", "closed API model (CMP-03)"),
    (r"ltx-?2", "LTX-2.x non-compete (docs/09 §2.2)"),
    (r"hunyuan", "Hunyuan license territory/MAU restrictions"),
    (r"flux\.?1-dev|flux\.?2-dev|kontext-dev|krea-dev", "FLUX [dev] non-commercial"),
    (r"stable-diffusion-3|sd3", "Stability community license revenue cap"),
    (r"(^|[-_/])nc([-_/]|$)|non-?commercial", "non-commercial license"),
)


class ModelNotAllowed(ValueError):
    """The model id is blocked or not approved for the task."""


def blocked_reason(model_id: str) -> str | None:
    low = model_id.lower()
    for pattern, reason in BLOCKED_PATTERNS:
        if re.search(pattern, low):
            return reason
    return None


def check_base_model(model_id: str, task: str = "scene_director") -> str:
    """Return the license of an approved base; raise ModelNotAllowed otherwise."""
    reason = blocked_reason(model_id)
    if reason is not None:
        raise ModelNotAllowed(f"{model_id!r} is blocked: {reason} (docs/09 §2.2)")
    allowed = APPROVED_BASES.get(task)
    if allowed is None:
        raise ModelNotAllowed(f"unknown task {task!r}; one of {sorted(APPROVED_BASES)}")
    for mid, lic in allowed.items():
        if mid.endswith("*") and model_id.startswith(mid[:-1]):
            return lic
        if model_id == mid:
            return lic
    raise ModelNotAllowed(
        f"{model_id!r} is not an approved {task} base; approved: {', '.join(sorted(allowed))} (docs/09 §2.1)"
    )
