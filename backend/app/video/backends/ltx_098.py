"""``ltx098_depth`` — fast tier (FR-VID-04): LTX-Video 13B 0.9.8 distilled + the 0.9.7 depth
IC-LoRA, via diffusers ``LTXConditionPipeline``.

License: LTXV Open Weights License 0.X (conditional, docs/09 §2.1: free under $10M group
revenue, copy use restrictions into the ToS). **LTX-2 / LTX-2.x (incl. 2.5) is BLOCKED**
(docs/09 §2.2, ADR-007): any such model id is refused with ``blocked_model``.

Diffusers usage assumed (TODO-verify on first deploy; the depth IC-LoRA ships a
``-diffusers.safetensors`` file)::

    pipe = LTXConditionPipeline.from_pretrained("Lightricks/LTX-Video-0.9.8-13B-distilled",
                                                torch_dtype=torch.bfloat16)
    pipe.load_lora_weights("Lightricks/LTX-Video-ICLoRA-depth-13b-0.9.7",
                           weight_name="ltxv-097-ic-lora-depth-control-diffusers.safetensors",
                           adapter_name="depth")
    cond = LTXVideoCondition(video=<list[PIL] depth control>, frame_index=0, strength=1.0)
    frames = pipe(conditions=[cond], prompt=..., negative_prompt=..., width=1280, height=704,
                  num_frames=121, num_inference_steps=8, guidance_scale=1.0,
                  generator=torch.Generator().manual_seed(seed), output_type="np").frames[0]

Resolution must be divisible by 32 (720p → 1280×704) and frames of the form 8n+1.
"""

from __future__ import annotations

import re

from app.video.backends.remote import ModelSpec, RemoteBackend
from app.video.base import BackendCaps, RenderParams, VideoError
from app.video.executor import Executor

LTX_BASE = ModelSpec(
    role="base",
    repo_id="Lightricks/LTX-Video-0.9.8-13B-distilled",
    revision="main",  # TODO-verify: pin commit hash
    license="LTXV Open Weights License 0.X",
    license_status="conditional",
)
LTX_DEPTH_IC_LORA = ModelSpec(
    role="control",
    repo_id="Lightricks/LTX-Video-ICLoRA-depth-13b-0.9.7",
    revision="main",  # TODO-verify: pin commit hash
    filename="ltxv-097-ic-lora-depth-control-diffusers.safetensors",
    license="LTXV Open Weights License 0.X",
    license_status="conditional",
)

# Blocks LTX-2, LTX-2.x, LTX-2.5, "ltx2", "LTX_2" ... but not "LTX-Video" or "ltxv-2b-0.9.8".
_BLOCKED_LTX = re.compile(r"ltx[-_ ]?2(?![0-9a-z])|ltx[-_ ]?2[._]\d|ltx-?2-", re.IGNORECASE)
ALLOWED_LTX_VERSION = re.compile(r"0\.9\.[6-8]")


def check_ltx_model_id(model_id: str) -> None:
    if _BLOCKED_LTX.search(model_id) or not ALLOWED_LTX_VERSION.search(model_id):
        raise VideoError(
            "blocked_model",
            f"Model {model_id!r} is not allowed: only LTX-Video 0.9.6–0.9.8 (LTXV 0.X license) may be used. "
            "LTX-2/2.x is blocked by docs/09 §2.2 (non-compete clause).",
            details=[{"path": "model_id", "issue": "blocked_license"}],
        )


LTX_CAPS = BackendCaps(
    name="ltx098_depth",
    display_name="LTX-Video 13B 0.9.8 distilled + depth IC-LoRA",
    fps=24,
    frame_rule="8n+1",
    max_frames=257,
    min_frames=17,
    resolutions={"draft": (704, 480), "standard": (1280, 704)},
    resolution_multiple=32,
    controls=("depth",),
    tiers=("draft", "standard"),
    default_steps={"draft": 8, "standard": 8},
    default_guidance={"draft": 1.0, "standard": 1.0},
    supports_reference_image=False,
    remote=True,
    license_note=(
        "LTXV Open Weights License 0.X (conditional: < $10M revenue, ToS use restrictions). "
        "LTX-2/2.x blocked."
    ),
)


class Ltx098DepthBackend(RemoteBackend):
    name = "ltx098_depth"
    caps = LTX_CAPS
    model_key = "ltx_depth"
    default_gpu = "H100"
    timeout_s = 900

    def __init__(self, executor: Executor | None = None, model_id: str | None = None) -> None:
        super().__init__(executor)
        self.base = LTX_BASE if model_id is None else LTX_BASE.model_copy(update={"repo_id": model_id})
        check_ltx_model_id(self.base.repo_id)

    def check_models(self, params: RenderParams) -> None:
        for m in self.models(params):
            check_ltx_model_id(m.repo_id)

    def models(self, params: RenderParams) -> list[ModelSpec]:
        return [self.base, LTX_DEPTH_IC_LORA]

    def request_extra(self, params: RenderParams) -> dict[str, object]:
        return {"pipeline": "diffusers.LTXConditionPipeline", "ic_lora": "depth"}
