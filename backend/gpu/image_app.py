"""Modal GPU app for first-frame anchor images (FR-VID-10). **NOT YET RUN** (Modal + budget, OI-04).

Called by ``app.video.anchor.ModalAnchorGenerator``:
    ``modal.Cls.from_name("director-engine-image", "AnchorWorker")()``
    ``.generate.spawn(request, clay_png, depth_png)``
``request`` = ``{"model", "prompt", "seed", "base", "controlnet", "license"}`` with ``model`` one of
  qwen_image_controlnet  Qwen/Qwen-Image + InstantX/Qwen-Image-ControlNet-Union (Apache-2.0)
  flux2_klein            black-forest-labs/FLUX.2-klein-4B (Apache-2.0)
  sdxl_controlnet        SDXL base 1.0 + xinsir/controlnet-union-sdxl-1.0 (OpenRAIL++-M / Apache-2.0)
FLUX [dev] checkpoints and their ControlNets are non-commercial and refused here as well.
Returns ``{"png": bytes, "gpu_type", "gpu_seconds", "model_versions"}``.

Deploy: ``modal deploy backend/gpu/image_app.py``.
"""

from __future__ import annotations

import time
from typing import Any

import modal

APP_NAME = "director-engine-image"
WEIGHTS_DIR = "/weights"
ALLOWED = {
    "qwen_image_controlnet": ("Qwen/Qwen-Image", "InstantX/Qwen-Image-ControlNet-Union"),
    "flux2_klein": ("black-forest-labs/FLUX.2-klein-4B", ""),
    "sdxl_controlnet": ("stabilityai/stable-diffusion-xl-base-1.0", "xinsir/controlnet-union-sdxl-1.0"),
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "diffusers==0.35.1",
        "transformers==4.57.1",
        "accelerate==1.10.1",
        "pillow==11.3.0",
        "huggingface_hub==0.35.3",
    )  # TODO-verify pins and pipeline class names on first build
    .env({"HF_HOME": f"{WEIGHTS_DIR}/hf"})
)
weights = modal.Volume.from_name("director-engine-weights", create_if_missing=True)
app = modal.App(APP_NAME)


@app.cls(image=image, gpu="L40S", volumes={WEIGHTS_DIR: weights}, timeout=600, scaledown_window=60)
class AnchorWorker:
    @modal.method()
    def generate(
        self, request: dict[str, Any], clay_png: bytes, depth_png: bytes, gpu_type: str = "L40S"
    ) -> dict[str, Any]:
        import io

        import torch
        from PIL import Image

        model = str(request["model"])
        if model not in ALLOWED:
            raise ValueError(f"model {model!r} is not on the allow-list")
        base, cn = ALLOWED[model]
        t0 = time.time()
        control = Image.open(io.BytesIO(depth_png)).convert("RGB")
        gen = torch.Generator("cuda").manual_seed(int(request["seed"]))
        if model == "sdxl_controlnet":
            from diffusers import ControlNetUnionModel, StableDiffusionXLControlNetUnionPipeline

            net = ControlNetUnionModel.from_pretrained(cn, torch_dtype=torch.float16)
            pipe = StableDiffusionXLControlNetUnionPipeline.from_pretrained(
                base, controlnet=net, torch_dtype=torch.float16
            ).to("cuda")
            img = pipe(
                prompt=request["prompt"], control_image=[control], control_mode=[1], generator=gen
            ).images[0]
        elif model == "qwen_image_controlnet":
            from diffusers import QwenImageControlNetModel, QwenImageControlNetPipeline

            net = QwenImageControlNetModel.from_pretrained(cn, torch_dtype=torch.bfloat16)
            pipe = QwenImageControlNetPipeline.from_pretrained(
                base, controlnet=net, torch_dtype=torch.bfloat16
            ).to("cuda")
            img = pipe(prompt=request["prompt"], control_image=control, generator=gen).images[0]
        else:
            from diffusers import DiffusionPipeline

            pipe = DiffusionPipeline.from_pretrained(base, torch_dtype=torch.bfloat16).to("cuda")
            img = pipe(
                prompt=request["prompt"], image=Image.open(io.BytesIO(clay_png)), generator=gen
            ).images[0]
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return {
            "png": buf.getvalue(),
            "gpu_type": gpu_type,
            "gpu_seconds": round(time.time() - t0, 3),
            "model_versions": {"base": base, "controlnet": cn},
        }
