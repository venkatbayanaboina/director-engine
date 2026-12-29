"""Modal GPU app for video generation (ADR-009). **NOT YET RUN** — needs a Modal account, a token
and an approved budget (OI-04). Only imported on Linux/Modal; never by the local test suite.

Deploy (see README.md):
    modal deploy backend/gpu/video_app.py
    modal run backend/gpu/video_app.py::download_weights

Contract with ``app.video.executor.ModalExecutor``:
    VideoWorker.with_options(gpu="H100"|"L40S", timeout=...)()
        .render.spawn(request, controls_npz, reference_png)
    request      = ExecutorRequest.model_dump(mode="json")
    controls_npz = ControlPack.to_npz_bytes()  (manifest JSON + depth_u8 [+ edge_u8], c2w, K)
    returns        ExecutorResponse-shaped dict: frames as JPEG bytes (q=95) + GPU metadata.
Frames are returned as JPEGs and encoded to MP4 on the API side (LGPL FFmpeg in OpenCV, CMP-06);
no FFmpeg/H.264 encoder is needed in this image.

APIs assumed (TODO-verify on first deploy): modal >= 0.64 (``modal.App``, ``@app.cls``,
``@modal.enter``, ``@modal.method``, ``modal.Volume.from_name``, ``scaledown_window``);
diffusers 0.43.0 ``WanVACEPipeline`` (transformer_2 + boundary_ratio for Wan 2.2 A14B) and
``LTXConditionPipeline`` + ``LTXVideoCondition``; ``load_lora_weights(..., load_into_transformer_2=True)``
for the Wan 2.2 Lightning low-noise LoRA.
"""

from __future__ import annotations

import io
import json
import time
from typing import Any

import modal

APP_NAME = "director-engine-video"
WEIGHTS_DIR = "/weights"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "diffusers==0.43.0",
        "transformers==4.57.1",
        "accelerate==1.10.1",
        "peft==0.17.1",
        "safetensors==0.6.2",
        "sentencepiece==0.2.1",
        "ftfy==6.3.1",
        "huggingface_hub[hf_transfer]==0.35.3",
        "numpy==2.2.6",
        "opencv-python-headless==4.12.0.88",
        "pillow==11.3.0",
    )  # TODO-verify pins together on the first build
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": f"{WEIGHTS_DIR}/hf"})
)
weights = modal.Volume.from_name("director-engine-weights", create_if_missing=True)
app = modal.App(APP_NAME)


def _local_dir(repo_id: str, revision: str) -> str:
    return f"{WEIGHTS_DIR}/models/{repo_id.replace('/', '__')}@{revision}"


@app.function(image=image, volumes={WEIGHTS_DIR: weights}, timeout=4 * 3600, cpu=4, memory=16384)
def download_weights(models: list[dict[str, Any]] | None = None) -> list[str]:
    """Snapshot model repos into the volume (pinned revisions) and record license-file hashes."""
    import hashlib
    import pathlib

    from huggingface_hub import snapshot_download

    default = [
        {"repo_id": "alibaba-pai/Wan2.2-VACE-Fun-A14B", "revision": "main"},
        {
            "repo_id": "lightx2v/Wan2.2-Lightning",
            "revision": "main",
            "allow": ["Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/*"],
        },
        {"repo_id": "Wan-AI/Wan2.1-VACE-14B-diffusers", "revision": "main"},
        {"repo_id": "Lightricks/LTX-Video-0.9.8-13B-distilled", "revision": "main"},
        {
            "repo_id": "Lightricks/LTX-Video-ICLoRA-depth-13b-0.9.7",
            "revision": "main",
            "allow": ["*diffusers.safetensors", "*.txt", "README.md"],
        },
    ]
    done = []
    for m in models or default:
        if "ltx-2" in m["repo_id"].lower() or "ltx2" in m["repo_id"].lower():
            raise ValueError("LTX-2.x is blocked (docs/09 §2.2)")
        path = snapshot_download(
            m["repo_id"],
            revision=m["revision"],
            local_dir=_local_dir(m["repo_id"], m["revision"]),
            allow_patterns=m.get("allow"),
        )
        lic = {
            str(p.name): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in pathlib.Path(path).glob("*")
            if p.is_file() and ("license" in p.name.lower() or p.name == "README.md")
        }
        (pathlib.Path(path) / "_license_hashes.json").write_text(json.dumps(lic, indent=1))
        done.append(path)
    # TODO-verify: convert alibaba-pai/Wan2.2-VACE-Fun-A14B (VideoX-Fun layout) to diffusers layout
    # with diffusers' scripts/convert_wan_to_diffusers.py into f"{WEIGHTS_DIR}/converted/wan22-vace-fun".
    weights.commit()
    return done


def _unpack_controls(data: bytes) -> tuple[dict[str, Any], Any, Any]:
    import numpy as np

    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        manifest = json.loads(bytes(z["manifest"]).decode("utf-8"))
        depth = np.array(z["depth_u8"])
        edge = np.array(z["edge_u8"]) if "edge_u8" in z.files else None
    return manifest, depth, edge


def _control_images(depth: Any, edge: Any, use_edge: bool) -> list[Any]:
    import numpy as np
    from PIL import Image

    frames = []
    for j in range(depth.shape[0]):
        g = depth[j]
        if use_edge and edge is not None:
            g = np.maximum(g, edge[j])  # experimental depth+edge composite (TODO: evaluate in bake-off)
        frames.append(Image.fromarray(np.repeat(g[:, :, None], 3, axis=2)))
    return frames


def _to_jpegs(frames: Any) -> list[bytes]:
    import cv2
    import numpy as np

    out = []
    for f in frames:
        rgb = (
            np.clip(np.rint(np.asarray(f) * 255.0), 0, 255).astype(np.uint8)
            if np.asarray(f).dtype != np.uint8
            else np.asarray(f)
        )
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError("jpeg encode failed")
        out.append(buf.tobytes())
    return out


@app.cls(
    image=image,
    gpu="H100",  # overridden per call with .with_options(gpu=...)
    volumes={WEIGHTS_DIR: weights},
    timeout=1800,
    scaledown_window=60,  # scale to zero quickly: $0 idle (NFR-COST-03)
    min_containers=0,
)
class VideoWorker:
    @modal.enter()
    def boot(self) -> None:
        self.container_start = time.time()
        self.pipes: dict[str, Any] = {}
        self.calls = 0

    def _wan(self, extra: dict[str, Any]) -> Any:
        import torch
        from diffusers import AutoencoderKLWan, WanVACEPipeline

        key = f"wan:{extra.get('base')}:{extra.get('lightning')}"
        if key in self.pipes:
            return self.pipes[key]
        models = {m["role"]: m for m in extra["models"]}
        if extra.get("base") == "wan21":
            path = _local_dir(models["base"]["repo_id"], models["base"]["revision"])
        else:
            path = f"{WEIGHTS_DIR}/converted/wan22-vace-fun"  # produced by download_weights (TODO-verify)
        vae = AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32)
        pipe = WanVACEPipeline.from_pretrained(path, vae=vae, torch_dtype=torch.bfloat16)
        if extra.get("lightning") and "distill" in models:
            d = models["distill"]
            lora_dir = _local_dir(d["repo_id"], d["revision"])
            sub = d.get("filename") or ""
            if extra.get("base") == "wan21":
                pipe.load_lora_weights(lora_dir, adapter_name="lightning")
            else:
                pipe.load_lora_weights(
                    lora_dir, weight_name=f"{sub}/high_noise_model.safetensors", adapter_name="lightning"
                )
                pipe.load_lora_weights(
                    lora_dir,
                    weight_name=f"{sub}/low_noise_model.safetensors",
                    adapter_name="lightning_2",
                    load_into_transformer_2=True,
                )
        pipe.to("cuda")
        self.pipes[key] = pipe
        return pipe

    def _ltx(self, extra: dict[str, Any]) -> Any:
        import torch
        from diffusers import LTXConditionPipeline

        if "ltx" in self.pipes:
            return self.pipes["ltx"]
        models = {m["role"]: m for m in extra["models"]}
        for m in models.values():
            rid = m["repo_id"].lower()
            if "ltx-2" in rid or "ltx2" in rid:
                raise ValueError("LTX-2.x is blocked (docs/09 §2.2)")
        base = models["base"]
        pipe = LTXConditionPipeline.from_pretrained(
            _local_dir(base["repo_id"], base["revision"]), torch_dtype=torch.bfloat16
        )
        ctl = models["control"]
        pipe.load_lora_weights(
            _local_dir(ctl["repo_id"], ctl["revision"]), weight_name=ctl["filename"], adapter_name="depth"
        )
        pipe.set_adapters(["depth"], adapter_weights=[1.0])
        pipe.to("cuda")
        self.pipes["ltx"] = pipe
        return pipe

    @modal.method()
    def render(
        self, request: dict[str, Any], controls_npz: bytes, reference_png: bytes | None = None
    ) -> dict[str, Any]:
        import torch

        t0 = time.time()
        first_call = self.calls == 0
        self.calls += 1
        extra = request.get("extra", {})
        manifest, depth, edge = _unpack_controls(controls_npz)
        if depth.shape[0] != request["num_frames"]:
            raise ValueError("control frame count does not match num_frames")
        control = _control_images(depth, edge, "edge" in request.get("controls", []))
        gen = torch.Generator(device="cuda").manual_seed(int(request["seed"]))
        t_load = time.time()
        if request["model_key"] == "wan_vace":
            pipe = self._wan(extra)
            load_s = time.time() - t_load
            from PIL import Image

            masks = [Image.new("L", control[0].size, 255)] * len(control)  # white = generate everything
            kwargs: dict[str, Any] = {}
            if extra.get("boundary_ratio") is not None:
                kwargs["guidance_scale_2"] = request["guidance"]
            frames = pipe(
                prompt=request["prompt"],
                negative_prompt=request.get("negative_prompt") or None,
                video=control,
                mask=masks,
                conditioning_scale=request.get("conditioning_scale", 1.0),
                height=request["height"],
                width=request["width"],
                num_frames=request["num_frames"],
                num_inference_steps=request["steps"],
                guidance_scale=request["guidance"],
                generator=gen,
                output_type="np",
                **kwargs,
            ).frames[0]
        elif request["model_key"] == "ltx_depth":
            from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition

            pipe = self._ltx(extra)
            load_s = time.time() - t_load
            cond = LTXVideoCondition(
                video=control, frame_index=0, strength=request.get("conditioning_scale", 1.0)
            )
            frames = pipe(
                conditions=[cond],
                prompt=request["prompt"],
                negative_prompt=request.get("negative_prompt") or None,
                height=request["height"],
                width=request["width"],
                num_frames=request["num_frames"],
                num_inference_steps=request["steps"],
                guidance_scale=request["guidance"],
                decode_timestep=0.05,
                image_cond_noise_scale=0.025,  # TODO-verify for 0.9.8 distilled
                generator=gen,
                output_type="np",
            ).frames[0]
        else:
            raise ValueError(f"model_key {request['model_key']!r} is not implemented on the GPU worker")
        jpegs = _to_jpegs(frames)
        gpu_seconds = time.time() - t0
        return {
            "frames_jpeg": jpegs,
            "fps": request["fps"],
            "width": request["width"],
            "height": request["height"],
            "gpu_type": request["gpu_type"],
            "gpu_seconds": gpu_seconds,
            "cold_start_s": (t0 - self.container_start) + load_s if first_call else 0.0,
            "model_versions": {"torch": torch.__version__, "worker": "video_app-1"},
            "extra": {"model_load_s": load_s, "manifest_version": manifest.get("version")},
        }
