"""Modal GPU app for hero-asset generation with TripoSG (MIT, VAST-AI-Research) — FR-AST-05.
**NOT YET RUN** (needs a Modal account + budget, OI-04).

Called by ``app.assets.generate.TripoSGGenerator``:
    ``modal.Cls.from_name("director-engine-assets", "AssetWorker")().generate.spawn(request, image_png)``
``request`` = ``{"object_name", "category", "dimensions", "image_sha256"}``. With an image, TripoSG runs
image-to-3D on it; without one, a reference image must be produced first (text-to-image with an
allow-listed model, e.g. FLUX.2 [klein] 4B) — that step is a TODO and the worker refuses text-only
requests for now. Background removal uses BiRefNet (MIT); RMBG-2.0 (NC) is blocked. The returned .glb
is re-fitted to the object's bounding box by the backend, so normalization here does not matter.

Deploy: ``modal deploy backend/gpu/asset_app.py`` (from ``backend/``).
Blocked (docs/09): Hunyuan3D, SF3D / SD3.5, TRELLIS with RMBG-2.0 or nvdiffrast.
"""

from __future__ import annotations

import time
from typing import Any

import modal

APP_NAME = "director-engine-assets"
WEIGHTS_DIR = "/weights"
TRIPOSG_REPO = "VAST-AI/TripoSG"  # MIT
BIREFNET_REPO = "ZhengPeng7/BiRefNet"  # MIT

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.8.0",
        "numpy==2.2.6",
        "pillow==11.3.0",
        "trimesh==4.8.3",
        "huggingface_hub==0.35.3",
        "transformers==4.57.1",
        "diffusers==0.35.1",
    )  # TODO-verify pins + TripoSG install (git+https://github.com/VAST-AI-Research/TripoSG) on first build
    .env({"HF_HOME": f"{WEIGHTS_DIR}/hf"})
)
weights = modal.Volume.from_name("director-engine-weights", create_if_missing=True)
app = modal.App(APP_NAME)


@app.cls(
    image=image,
    gpu="L40S",
    volumes={WEIGHTS_DIR: weights},
    timeout=900,
    scaledown_window=60,
    min_containers=0,
)
class AssetWorker:
    @modal.enter()
    def boot(self) -> None:
        from huggingface_hub import snapshot_download

        self.container_start = time.time()
        self.triposg_dir = snapshot_download(TRIPOSG_REPO, cache_dir=f"{WEIGHTS_DIR}/hf")
        self.calls = 0

    @modal.method()
    def generate(
        self, request: dict[str, Any], image_png: bytes | None, gpu_type: str = "L40S"
    ) -> dict[str, Any]:
        import io

        from PIL import Image

        t0 = time.time()
        self.calls += 1
        if image_png is None:
            raise ValueError(
                "text-only TripoSG requests need a reference image first (TODO: text-to-image step)"
            )
        img = Image.open(io.BytesIO(image_png)).convert("RGB")
        from triposg.pipelines.pipeline_triposg import TripoSGPipeline  # type: ignore[import-not-found]

        pipe = TripoSGPipeline.from_pretrained(self.triposg_dir).to("cuda")
        out = pipe(image=img, num_inference_steps=50, guidance_scale=7.0)
        import trimesh

        mesh = trimesh.Trimesh(out.samples[0][0], out.samples[0][1])
        glb = mesh.export(file_type="glb")
        return {
            "glb": bytes(glb),
            "gpu_type": gpu_type,
            "gpu_seconds": round(time.time() - t0, 3),
            "model_versions": {"triposg": TRIPOSG_REPO},
        }
