"""Modal GPU app for video generation (ADR-009). Deployed and run on Modal (worker ``video_app-2``,
2026-12); ``video_app-4`` (kept frames + look reference at full strength, Q5/Q6 fix) needs a redeploy
(``video_app-3`` = Modal v3, 2026-12-30). Only imported on
Linux/Modal; never by the local test suite.

Deploy (see README.md):
    modal deploy backend/gpu/video_app.py
    modal run backend/gpu/video_app.py::download_weights

Contract with ``app.video.executor.ModalExecutor``:
    VideoWorker.with_options(gpu="H100"|"L40S", timeout=...)()
        .render.spawn(request, controls_npz, reference_png)
    request      = ExecutorRequest.model_dump(mode="json")
    controls_npz = ControlPack.to_npz_bytes()  (manifest JSON + depth_u8 [+ edge_u8], c2w, K)
    reference_png  optional: Wan VACE keeps it as frame 0 (video[0] = the image, mask[0] = black).
                   It is the first-frame anchor (FR-VID-10) or, for segment i > 0 of a long shot,
                   the previous segment's last frame (Q5).
    returns        ExecutorResponse-shaped dict: frames as JPEG bytes (q=95) + GPU metadata.
Frames are returned as JPEGs and encoded to MP4 on the API side (LGPL FFmpeg in OpenCV, CMP-06);
no FFmpeg/H.264 encoder is needed in this image.

APIs assumed (TODO-verify on first deploy): modal >= 0.64 (``modal.App``, ``@app.cls``,
``@modal.enter``, ``@modal.method``, ``modal.Volume.from_name``, ``scaledown_window``);
diffusers 0.35.2 ``WanVACEPipeline`` (transformer_2 + boundary_ratio for Wan 2.2 A14B) and
``LTXConditionPipeline`` + ``LTXVideoCondition``; ``load_lora_weights(..., load_into_transformer_2=True)``
for the Wan 2.2 Lightning low-noise LoRA.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import time
from typing import Any

import modal

APP_NAME = "director-engine-video"
WEIGHTS_DIR = "/weights"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "diffusers==0.35.2",  # 0.43 needs huggingface_hub>=1.32, which transformers 4.57 rejects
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


def _unpack_controls(data: bytes) -> tuple[dict[str, Any], Any, Any, Any, Any]:
    import numpy as np

    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        manifest = json.loads(bytes(z["manifest"]).decode("utf-8"))
        depth = np.array(z["depth_u8"])
        edge = np.array(z["edge_u8"]) if "edge_u8" in z.files else None
        keep = np.array(z["keep_rgb"]) if "keep_rgb" in z.files else None  # (K, H, W, 3) kept frames
        style = np.array(z["style_rgb"]) if "style_rgb" in z.files else None  # (H, W, 3) look reference
    return manifest, depth, edge, keep, style


def keep_token_count(width: int, height: int, kept_frames: int, reference_images: int) -> int:
    """Transformer tokens that carry given content: the VACE reference-image latent frames (placed
    first) plus the latent frames of the kept pixel frames (Wan VAE: pixel frame 0 → latent 0, then
    4 pixel frames per latent). Tokens are frame-major with patch (1, 2, 2) on the /8 latent, so one
    latent frame = (height / 16) · (width / 16) tokens (diffusers 0.35.2, checked 2026-12-30)."""
    if kept_frames <= 0 and reference_images <= 0:
        return 0
    kept_latents = (kept_frames - 1) // 4 + 1 if kept_frames > 0 else 0
    return (reference_images + kept_latents) * (height // 16) * (width // 16)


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


class _ControlStepSchedule:
    """Per-step VACE control strength for diffusers 0.35.2 ``WanVACEPipeline`` (quality plan Q2).

    The pipeline turns ``conditioning_scale`` into a fixed per-VACE-layer tensor before the
    denoising loop and passes it to every ``self.transformer(...)`` call as the keyword
    ``control_hidden_states_scale`` (checked in v0.35.2 ``pipeline_wan_vace.py`` and
    ``transformer_wan_vace.py``). We wrap ``transformer.forward`` to multiply that tensor by
    ``schedule[step]`` and advance ``step`` from ``callback_on_step_end`` (called once per step,
    after the conditional and, with CFG, the unconditional transformer call). The pipeline is then
    called with ``conditioning_scale=1.0`` so the schedule values are absolute strengths.

    With ``keep_tokens`` > 0 (Q5/Q6 fix, worker 4) the scale becomes **per token**: the first
    ``keep_tokens`` tokens (kept frames and reference images, which come first in the frame-major
    token order) stay at ``keep_strength`` on every step, the rest follow the schedule. The
    transformer unbinds the scale per VACE layer and computes ``hidden + hint · scale`` with a
    (batch, tokens, dim) hint, so a (layers, 1, tokens, 1) tensor broadcasts per token.
    """

    KEYWORD = "control_hidden_states_scale"

    def __init__(
        self, transformer: Any, schedule: list[float], keep_tokens: int = 0, keep_strength: float = 1.0
    ) -> None:
        self.transformer = transformer
        self.schedule = [float(x) for x in schedule]
        self.keep_tokens = int(keep_tokens)
        self.keep_strength = float(keep_strength)
        self.tokens_seen = 0
        self.step = 0
        self.applied: list[float] = []  # factor used per transformer call (reported back)
        self._had_instance_forward = "forward" in vars(transformer)
        self._original = transformer.forward

    def __enter__(self) -> _ControlStepSchedule:
        original = self._original

        def forward(*args: Any, **kwargs: Any) -> Any:
            import torch

            scale = kwargs.get(self.KEYWORD)
            if scale is not None:
                factor = self.schedule[min(self.step, len(self.schedule) - 1)]
                hs = kwargs.get("hidden_states", args[0] if args else None)
                if self.keep_tokens > 0 and hs is not None and hs.dim() == 5:
                    tokens = hs.shape[2] * (hs.shape[3] // 2) * (hs.shape[4] // 2)
                    self.tokens_seen = tokens
                    per = torch.full((1, tokens, 1), factor, dtype=scale.dtype, device=scale.device)
                    per[:, : min(self.keep_tokens, tokens)] = self.keep_strength
                    kwargs[self.KEYWORD] = scale.reshape(-1, 1, 1, 1) * per.unsqueeze(0)
                else:
                    kwargs[self.KEYWORD] = scale * factor
                self.applied.append(factor)
            return original(*args, **kwargs)

        self.transformer.forward = forward
        return self

    def on_step_end(self, pipe: Any, i: int, t: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
        self.step = i + 1
        return {}

    def __exit__(self, *exc: object) -> None:
        if self._had_instance_forward:
            self.transformer.forward = self._original
        else:
            del self.transformer.forward  # back to the class method


def _fit(img: Any, size: tuple[int, int]) -> Any:
    from PIL import Image

    img = img.convert("RGB")
    return img if img.size == size else img.resize(size, Image.Resampling.LANCZOS)


def _keep_frames(control: list[Any], masks: list[Any], frames: list[Any], size: tuple[int, int]) -> None:
    """Make frames 0..K−1 kept frames: VACE treats the black-mask part of ``video`` as given content
    (diffusers 0.35.2 ``prepare_video_latents``: inactive = video · (1 − mask), reactive = video ·
    mask; black = keep, checked 2026-12-30), so the clip starts on these images and continues with
    the depth."""
    from PIL import Image

    for k, img in enumerate(frames[: len(control)]):
        control[k] = _fit(img, size)
        masks[k] = Image.new("L", size, 0)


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
                _load_wan21_lightning(pipe, os.path.join(lora_dir, sub))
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
        manifest, depth, edge, keep_rgb, style_rgb = _unpack_controls(controls_npz)
        if depth.shape[0] != request["num_frames"]:
            raise ValueError("control frame count does not match num_frames")
        control = _control_images(depth, edge, "edge" in request.get("controls", []))
        gen = torch.Generator(device="cuda").manual_seed(int(request["seed"]))
        t_load = time.time()
        schedule_applied: list[float] = []
        kept = 0
        refs = 0
        keep_tokens = 0
        if request["model_key"] == "wan_vace":
            pipe = self._wan(extra)
            load_s = time.time() - t_load
            from PIL import Image

            size = (request["width"], request["height"])
            masks = [Image.new("L", size, 255) for _ in control]  # white = generate everything
            if keep_rgb is not None and len(keep_rgb):
                _keep_frames(control, masks, [Image.fromarray(x) for x in keep_rgb], size)
                kept = min(len(keep_rgb), len(control))
            elif reference_png:  # workers 3 and older sent the anchor/look this way
                _keep_frames(control, masks, [Image.open(io.BytesIO(reference_png))], size)
                kept = 1
            kwargs: dict[str, Any] = {}
            if style_rgb is not None:
                kwargs["reference_images"] = [_fit(Image.fromarray(style_rgb), size)]
                refs = 1
            if extra.get("boundary_ratio") is not None:
                kwargs["guidance_scale_2"] = request["guidance"]
            schedule = [float(x) for x in request.get("control_schedule") or []]
            if schedule and len(schedule) != int(request["steps"]):
                raise ValueError("control_schedule length does not match steps")
            keep_tokens = keep_token_count(size[0], size[1], kept, refs)
            if keep_tokens and not schedule:  # a constant strength, but kept content at full strength
                schedule = [float(request.get("conditioning_scale", 1.0))] * int(request["steps"])
            step_schedule = (
                _ControlStepSchedule(
                    pipe.transformer, schedule, keep_tokens, float(extra.get("keep_strength", 1.0))
                )
                if schedule
                else None
            )
            if step_schedule is not None:
                kwargs["callback_on_step_end"] = step_schedule.on_step_end
            with step_schedule if step_schedule is not None else contextlib.nullcontext():
                frames = pipe(
                    prompt=request["prompt"],
                    negative_prompt=request.get("negative_prompt") or None,
                    video=control,
                    mask=masks,
                    # with a schedule, the per-step factors are the absolute strengths
                    conditioning_scale=1.0 if schedule else request.get("conditioning_scale", 1.0),
                    height=request["height"],
                    width=request["width"],
                    num_frames=request["num_frames"],
                    num_inference_steps=request["steps"],
                    guidance_scale=request["guidance"],
                    generator=gen,
                    output_type="np",
                    **kwargs,
                ).frames[0]
            if step_schedule is not None:
                schedule_applied = step_schedule.applied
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
            # plain str: the API side has no torch to unpickle a TorchVersion
            "model_versions": {"torch": str(torch.__version__), "worker": "video_app-4"},
            "extra": {
                "model_load_s": load_s,
                "manifest_version": manifest.get("version"),
                "control_profile": request.get("control_profile"),
                "control_schedule_applied": schedule_applied,  # factor per transformer call
                "reference_frame_kept": kept > 0,
                "kept_frames": kept,
                "reference_images": refs,
                "keep_tokens": keep_tokens,
                "segment": extra.get("segment"),
            },
        }


# --------------------------------------------------------------------- camera-only (Wan 2.2 Fun)
# Wan2.2-Fun-A14B-Control-Camera runs with the VideoX-Fun code (not in diffusers), so it gets its
# own image and class; the VACE worker above is untouched. Facts below were read from VideoX-Fun at
# this commit on 2026-12-30 (examples/wan2.2_fun/predict_v2v_control_camera.py,
# videox_fun/data/utils.py, config/wan2.2/wan_civitai_i2v.yaml). Not yet built, deployed or run.
VIDEOX_FUN_COMMIT = "dca3c6db1c70bf3fda48064534695d6a4c6d11f7"
VIDEOX_FUN_DIR = "/opt/VideoX-Fun"
# pinned 2025-12-11 (~71 GB: two 29.6 GB experts, 11.4 GB T5, VAE, tokenizer)
CAMERA_REPO = {
    "repo_id": "alibaba-pai/Wan2.2-Fun-A14B-Control-Camera",
    "revision": "da1f119dcf5626b2fa41219ce42ac175752f3892",
}

camera_image = (
    modal.Image.debian_slim(python_version="3.11")  # VideoX-Fun is verified on 3.10/3.11
    .apt_install("git", "ffmpeg")
    .pip_install(
        "torch==2.8.0",
        "diffusers==0.35.2",
        "transformers==4.57.1",
        "accelerate==1.10.1",
        "safetensors==0.6.2",
        "sentencepiece==0.2.1",
        "ftfy==6.3.1",
        "huggingface_hub[hf_transfer]==0.35.3",
        "pillow==11.3.0",
        "opencv-python-headless==4.12.0.88",
        "torchvision==0.23.0",  # matches torch 2.8.0; imported by videox_fun.data at load time
        # what videox_fun.{models,pipeline,utils,data} import at module level (traced at the
        # pinned commit); training/UI extras (gradio, decord, datasets, onnxruntime, ...) left out
        "omegaconf==2.3.0",
        "einops==0.8.1",
        "librosa==0.11.0",
        "imageio[ffmpeg]==2.37.0",
        "av==15.1.0",
        "func_timeout==4.3.5",
        "packaging",
        "scipy==1.16.2",
        "tqdm",
        "requests",
    )
    .run_commands(
        f"git clone https://github.com/aigc-apps/VideoX-Fun {VIDEOX_FUN_DIR}",
        f"cd {VIDEOX_FUN_DIR} && git checkout {VIDEOX_FUN_COMMIT}",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": f"{WEIGHTS_DIR}/hf", "PYTHONPATH": VIDEOX_FUN_DIR})
)


@app.function(image=image, volumes={WEIGHTS_DIR: weights}, timeout=4 * 3600, cpu=4, memory=16384)
def download_camera_weights() -> list[str]:
    """Only the camera model (~64 GB: two A14B experts, Wan 2.1 VAE, umt5-xxl + its tokenizer)."""
    return list(download_weights.local(models=[CAMERA_REPO]))


# Full weight deltas in the lightx2v Wan 2.1 LoRA that diffusers 0.35.2 cannot take: with
# ``head.head`` present its converter expects ``head.head.lora_down`` (KeyError, 2026-12-30), and it
# drops ``patch_embedding.diff``. They are applied to the matching diffusers modules directly.
FULL_DIFF_MODULES = {"head.head": "proj_out", "patch_embedding": "patch_embedding"}


def split_full_diffs(keys: Any) -> tuple[list[str], dict[str, list[str]]]:
    """Keys for ``load_lora_weights`` and, per diffusers module, the full-delta keys taken out."""
    lora, diffs = [], {}
    for k in keys:
        name = k.removeprefix("diffusion_model.").rsplit(".", 1)[0]
        if name in FULL_DIFF_MODULES and k.endswith((".diff", ".diff_b")):
            diffs.setdefault(FULL_DIFF_MODULES[name], []).append(k)
        else:
            lora.append(k)
    return lora, diffs


def _load_wan21_lightning(pipe: Any, path: str) -> None:
    import torch
    from safetensors.torch import load_file

    sd = load_file(path)
    lora_keys, diffs = split_full_diffs(list(sd))
    pipe.load_lora_weights({k: sd[k] for k in lora_keys}, adapter_name="lightning")
    with torch.no_grad():
        for module_name, keys in diffs.items():
            mod = getattr(pipe.transformer, module_name)
            for k in keys:
                target = mod.bias if k.endswith(".diff_b") else mod.weight
                if target is None or target.numel() != sd[k].numel():
                    print(f"[lightning] skipped {k}: shape {tuple(sd[k].shape)}")
                    continue
                target.add_(sd[k].to(target.dtype).reshape(target.shape))


@app.function(image=image, volumes={WEIGHTS_DIR: weights}, timeout=1800, cpu=2, memory=4096)
def download_wan21_lightning() -> list[str]:
    """Only the Wan 2.1 4-step distill LoRA (631 MB) for the Wan 2.1 VACE base on the volume."""
    return list(
        download_weights.local(
            models=[
                {
                    "repo_id": "lightx2v/Wan2.1-T2V-14B-StepDistill-CfgDistill-Lightx2v",
                    "revision": "f683105866bf9afe574cb2dea6069c7f3d003e54",
                    "allow": [
                        "loras/Wan21_T2V_14B_lightx2v_cfg_step_distill_lora_rank64.safetensors",
                        "README.md",
                    ],
                }
            ]
        )
    )


def camera_pose_text(rows: Any) -> str:
    """Same format as app/video/camera_pose.py ``pose_file_text``: a header line that
    ``process_pose_file`` skips, then ``index fx fy cx cy 0 0 <3×4 w2c>`` per frame."""
    lines = ["# campose director-engine"]
    for r in rows:
        lines.append(" ".join([str(int(r[0]))] + [f"{float(v):.9g}" for v in r[1:]]))
    return "\n".join(lines) + "\n"


@app.cls(
    image=camera_image,
    gpu="H100",
    volumes={WEIGHTS_DIR: weights},
    timeout=1800,
    scaledown_window=60,  # scale to zero quickly: $0 idle (NFR-COST-03)
    min_containers=0,
    memory=131072,  # two 14B experts are offloaded to CPU RAM between uses
)
class CameraWorker:
    @modal.enter()
    def boot(self) -> None:
        self.container_start = time.time()
        self.pipe: Any = None
        self.boundary = 0.9
        self.calls = 0

    def _load(self) -> Any:
        import os

        import torch
        from diffusers import FlowMatchEulerDiscreteScheduler
        from omegaconf import OmegaConf
        from videox_fun.models import (
            AutoencoderKLWan,
            AutoTokenizer,
            Wan2_2Transformer3DModel,
            WanT5EncoderModel,
        )
        from videox_fun.pipeline import Wan2_2FunControlPipeline
        from videox_fun.utils import apply_gpu_memory_mode, filter_kwargs

        if self.pipe is not None:
            return self.pipe
        path = _local_dir(CAMERA_REPO["repo_id"], CAMERA_REPO["revision"])
        cfg = OmegaConf.load(f"{VIDEOX_FUN_DIR}/config/wan2.2/wan_civitai_i2v.yaml")
        tk = cfg["transformer_additional_kwargs"]
        tk_dict = OmegaConf.to_container(tk)
        dtype = torch.bfloat16

        def expert(sub: str) -> Any:
            return Wan2_2Transformer3DModel.from_pretrained(
                os.path.join(path, sub),
                transformer_additional_kwargs=tk_dict,
                low_cpu_mem_usage=True,
                torch_dtype=dtype,
            )

        transformer = expert(tk.get("transformer_low_noise_model_subpath", "transformer"))
        transformer_2 = (
            expert(tk.get("transformer_high_noise_model_subpath", "transformer"))
            if tk.get("transformer_combination_type") == "moe"
            else None
        )
        vk = cfg["vae_kwargs"]
        vae = AutoencoderKLWan.from_pretrained(
            os.path.join(path, vk.get("vae_subpath", "vae")), additional_kwargs=OmegaConf.to_container(vk)
        ).to(dtype)
        tek = cfg["text_encoder_kwargs"]
        tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(path, tek.get("tokenizer_subpath", "tokenizer"))
        )
        text_encoder = WanT5EncoderModel.from_pretrained(
            os.path.join(path, tek.get("text_encoder_subpath", "text_encoder")),
            additional_kwargs=OmegaConf.to_container(tek),
            low_cpu_mem_usage=True,
            torch_dtype=dtype,
        ).eval()
        scheduler = FlowMatchEulerDiscreteScheduler(
            **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(cfg["scheduler_kwargs"]))
        )
        pipe = Wan2_2FunControlPipeline(
            transformer=transformer,
            transformer_2=transformer_2,
            vae=vae,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            scheduler=scheduler,
        )
        # whole models move to the GPU when used (two experts + T5 do not fit at once)
        apply_gpu_memory_mode(pipe, "model_cpu_offload", "cuda", dtype)
        self.boundary = float(tk.get("boundary", 0.9))
        self.pipe = pipe
        return pipe

    @modal.method()
    def render(
        self, request: dict[str, Any], controls_npz: bytes, reference_png: bytes | None = None
    ) -> dict[str, Any]:
        import pathlib
        import tempfile

        import numpy as np
        import torch
        from PIL import Image
        from videox_fun.data import process_pose_file
        from videox_fun.utils import get_image_to_video_latent

        t0 = time.time()
        first_call = self.calls == 0
        self.calls += 1
        if request["model_key"] != "wan_fun_camera":
            raise ValueError(f"CameraWorker cannot run model_key {request['model_key']!r}")
        with np.load(io.BytesIO(controls_npz), allow_pickle=False) as z:
            manifest = json.loads(bytes(z["manifest"]).decode("utf-8"))
            poses = np.array(z["camera_poses"]) if "camera_poses" in z.files else None
            keep = np.array(z["keep_rgb"]) if "keep_rgb" in z.files else None
        n, w, h = int(request["num_frames"]), int(request["width"]), int(request["height"])
        if poses is None or poses.shape[0] != n:
            raise ValueError("camera poses missing or not one per frame")
        if keep is not None and len(keep):
            start = Image.fromarray(keep[0])
        elif reference_png:
            start = Image.open(io.BytesIO(reference_png)).convert("RGB")
        else:
            raise ValueError("the camera model needs a start image (the picked look)")
        start = start.resize((w, h), Image.Resampling.LANCZOS) if start.size != (w, h) else start
        t_load = time.time()
        pipe = self._load()
        load_s = time.time() - t_load
        with tempfile.TemporaryDirectory() as d:
            txt = pathlib.Path(d) / "camera.txt"
            txt.write_text(camera_pose_text(poses))
            img = pathlib.Path(d) / "start.png"
            start.save(img)
            # our intrinsics are normalised at the render size: no aspect correction needed
            cam = process_pose_file(str(txt), w, h, original_pose_width=w, original_pose_height=h)
            cam = cam[:n].permute([3, 0, 1, 2]).unsqueeze(0)
            video, mask, _clip = get_image_to_video_latent(str(img), None, video_length=n, sample_size=[h, w])
        gen = torch.Generator(device="cuda").manual_seed(int(request["seed"]))
        shift = 3.0 if h <= 480 else 5.0  # the example's advice: 3 for 480p, 5 for 720p
        sample = pipe(
            request["prompt"],
            num_frames=n,
            negative_prompt=request.get("negative_prompt") or "",
            height=h,
            width=w,
            generator=gen,
            guidance_scale=request["guidance"],
            num_inference_steps=request["steps"],
            video=video,
            mask_video=mask,
            control_video=None,
            control_camera_video=cam,
            ref_image=None,
            boundary=self.boundary,
            shift=shift,
        ).videos
        # [B, C, F, H, W] float on CPU in [0, 1] (decode_latents clamps (x/2+0.5))
        frames = sample[0].permute(1, 2, 3, 0).float().clamp(0, 1).cpu().numpy()
        jpegs = _to_jpegs(frames)
        gpu_seconds = time.time() - t0
        return {
            "frames_jpeg": jpegs,
            "fps": request["fps"],
            "width": w,
            "height": h,
            "gpu_type": request["gpu_type"],
            "gpu_seconds": gpu_seconds,
            "cold_start_s": (t0 - self.container_start) + load_s if first_call else 0.0,
            "model_versions": {
                "torch": str(torch.__version__),
                "worker": "camera_app-1",
                "videox_fun": VIDEOX_FUN_COMMIT,
            },
            "extra": {
                "model_load_s": load_s,
                "manifest_version": manifest.get("version"),
                "camera_pose": manifest.get("meta", {}).get("camera_pose"),
                "shift": shift,
                "boundary": self.boundary,
                "start_image": True,
                "reference_frame_kept": True,
            },
        }
