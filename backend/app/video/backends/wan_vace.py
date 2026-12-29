"""``wan22_vace`` — primary backend (FR-VID-03, ADR-007): Wan 2.2 VACE-Fun A14B conditioned on
the depth pass (optionally edges), step-distilled Lightning LoRA (4 steps) by default.

Runs on Modal (``backend/gpu/video_app.py``, model_key ``wan_vace``). Diffusers API assumed
(checked against the diffusers v0.43.0 docs, 2026-12-28)::

    pipe = WanVACEPipeline(tokenizer, text_encoder, vae, scheduler,
                           transformer=<high-noise expert>, transformer_2=<low-noise expert>,
                           boundary_ratio=0.875)          # Wan 2.2 A14B two-expert denoising
    out = pipe(prompt=..., negative_prompt=..., video=<list[PIL] depth control frames>,
               mask=<all-white masks = generate everything>, conditioning_scale=1.0,
               height=720, width=1280, num_frames=81, num_inference_steps=4,
               guidance_scale=1.0, guidance_scale_2=1.0, generator=torch.Generator().manual_seed(seed),
               output_type="np").frames[0]

Weights: ``alibaba-pai/Wan2.2-VACE-Fun-A14B`` is published in VideoX-Fun layout
(``high_noise_model/``, ``low_noise_model/``), not diffusers layout. The GPU image converts it
once into the weights volume (TODO-verify that diffusers' ``scripts/convert_wan_to_diffusers.py``
supports this checkpoint). Fallback with an official diffusers layout:
``Wan-AI/Wan2.1-VACE-14B-diffusers`` (single transformer, Apache-2.0) — select with
``WanVaceBackend(base="wan21")``.

Licenses (docs/09 §2.1): Wan 2.1/2.2 + VACE Apache-2.0 (approved). **TODO(license): verify the
VideoX-Fun (VACE-Fun) and Lightning LoRA weight licenses individually before production** —
the HF tags say Apache-2.0 but docs/09 requires reading each license file.
"""

from __future__ import annotations

from typing import Literal

from app.video.backends.remote import ModelSpec, RemoteBackend
from app.video.base import BackendCaps, RenderParams
from app.video.executor import Executor

# TODO-verify: replace "main" with commit hashes on the first deploy (docs/09 §4).
WAN22_VACE_FUN = ModelSpec(
    role="base",
    repo_id="alibaba-pai/Wan2.2-VACE-Fun-A14B",
    revision="main",
    license="Apache-2.0",
    license_status="TODO-verify",
)
WAN21_VACE_DIFFUSERS = ModelSpec(
    role="base",
    repo_id="Wan-AI/Wan2.1-VACE-14B-diffusers",
    revision="main",
    license="Apache-2.0",
    license_status="approved",
)
WAN22_LIGHTNING = ModelSpec(
    role="distill",
    repo_id="lightx2v/Wan2.2-Lightning",
    revision="main",
    filename="Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1",  # high_noise_model / low_noise_model.safetensors
    license="Apache-2.0 (HF tag)",
    license_status="TODO-verify",
)
# Wan 2.1 VACE fallback uses the Wan 2.1 step-distill LoRA (TODO-verify file + license).
WAN21_LIGHTX2V = ModelSpec(
    role="distill",
    repo_id="lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill",
    revision="main",
    license="Apache-2.0 (HF tag)",
    license_status="TODO-verify",
)
WAN22_BOUNDARY_RATIO = 0.875  # Wan 2.2 T2V A14B expert switch (TODO-verify for VACE-Fun)

WAN_CAPS = BackendCaps(
    name="wan22_vace",
    display_name="Wan 2.2 VACE-Fun A14B (depth)",
    fps=16,
    frame_rule="4n+1",
    max_frames=81,  # trained length; longer shots need chunking (P6) or the LTX tier
    min_frames=17,
    resolutions={"draft": (832, 480), "standard": (1280, 720), "high": (1280, 720)},
    resolution_multiple=16,
    controls=("depth", "edge"),
    tiers=("draft", "standard", "high"),
    # draft/standard: Lightning 4-step, no CFG. high: undistilled 20 steps, CFG 3.5 (~850 GPU-s, costly).
    default_steps={"draft": 4, "standard": 4, "high": 20},
    default_guidance={"draft": 1.0, "standard": 1.0, "high": 3.5},
    supports_reference_image=False,
    remote=True,
    license_note=(
        "Wan 2.1/2.2 + VACE: Apache-2.0 (approved). VACE-Fun and Lightning LoRA weight licenses: "
        "TODO verify individually (docs/09 §2.1)."
    ),
)


class WanVaceBackend(RemoteBackend):
    name = "wan22_vace"
    caps = WAN_CAPS
    model_key = "wan_vace"
    default_gpu = "H100"
    timeout_s = 1800

    def __init__(self, executor: Executor | None = None, base: Literal["wan22", "wan21"] = "wan22") -> None:
        super().__init__(executor)
        self.base = base

    def uses_lightning(self, params: RenderParams) -> bool:
        steps = params.steps or self.caps.default_steps[params.tier]
        return params.tier != "high" and steps <= 8

    def models(self, params: RenderParams) -> list[ModelSpec]:
        base = WAN22_VACE_FUN if self.base == "wan22" else WAN21_VACE_DIFFUSERS
        out = [base]
        if self.uses_lightning(params):
            out.append(WAN22_LIGHTNING if self.base == "wan22" else WAN21_LIGHTX2V)
        return out

    def request_extra(self, params: RenderParams) -> dict[str, object]:
        return {
            "pipeline": "diffusers.WanVACEPipeline",
            "base": self.base,
            "lightning": self.uses_lightning(params),
            "boundary_ratio": WAN22_BOUNDARY_RATIO if self.base == "wan22" else None,
        }
