"""Modal GPU app for video upscaling to 1080p / 1440p / 4K (ADR-018). **NOT YET RUN** — needs a Modal
account, a token and an approved budget (OI-04). Never imported by the local test suite.

Deploy:
    modal deploy backend/gpu/upscale_app.py
    modal run backend/gpu/upscale_app.py::download_weights

Contract with ``app.video.upscale._modal_frames``:
    UpscaleWorker.with_options(gpu="H100")().upscale.remote_gen(request, video_mp4_bytes)
    request = {"model", "model_versions", "width", "height", "fps", "upscale_version"}
    yields    lists of JPEG frames (q=95, in order, at exactly width×height), then ONE final dict
              {"gpu_seconds", "cold_start_s", "model_versions"}.
The source video is small (≤ 720p), so it is sent whole. Output frames are streamed back in chunks
and encoded to MP4 on the API side (LGPL FFmpeg in OpenCV, CMP-06), so neither side ever holds a
whole 4K video in memory.

Models (Apache-2.0 per their Hub model cards; full LICENSE + dependency audit pending, docs/09 rule 3):
* ``seedvr2_3b`` / ``seedvr2_7b`` — ByteDance-Seed/SeedVR2-{3B,7B}, inference code from
  github.com/ByteDance-Seed/SeedVR (Apache-2.0). The repo ships its own inference scripts (no
  diffusers pipeline); ``_seedvr2`` wraps them. TODO-verify: entry point, window/tiling flags for
  2160p output, apex/flash-attn wheels. Model-card note: may over-sharpen lightly degraded input.
* ``flashvsr`` — JunhaoZhuang/FlashVSR (Apache-2.0; built on Wan 2.1 1.3B). TODO-verify entry point.
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Iterator
from typing import Any

import modal

APP_NAME = "director-engine-upscale"
WEIGHTS_DIR = "/weights"
CHUNK = 8  # frames per streamed message (~8 × 2–3 MB JPEG at 4K)

MODELS: dict[str, dict[str, str]] = {
    "seedvr2_3b": {"repo_id": "ByteDance-Seed/SeedVR2-3B", "revision": "main"},  # TODO pin commit
    "seedvr2_7b": {"repo_id": "ByteDance-Seed/SeedVR2-7B", "revision": "main"},  # TODO pin commit
    "flashvsr": {"repo_id": "JunhaoZhuang/FlashVSR", "revision": "main"},  # TODO pin commit
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "einops==0.8.1",
        "omegaconf==2.3.0",
        "huggingface_hub[hf_transfer]==0.35.3",
        "numpy==2.2.6",
        "opencv-python-headless==4.12.0.88",
        "pillow==11.3.0",
    )  # TODO-verify pins together on the first build (+ flash-attn / apex wheels for SeedVR2)
    .run_commands(
        "git clone https://github.com/ByteDance-Seed/SeedVR /opt/seedvr",  # TODO pin commit
        "git clone https://github.com/OpenImagingLab/FlashVSR /opt/flashvsr",  # TODO-verify URL + pin
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": f"{WEIGHTS_DIR}/hf"})
)
weights = modal.Volume.from_name("director-engine-weights", create_if_missing=True)
app = modal.App(APP_NAME)


def _local_dir(repo_id: str, revision: str) -> str:
    return f"{WEIGHTS_DIR}/models/{repo_id.replace('/', '__')}@{revision}"


@app.function(image=image, volumes={WEIGHTS_DIR: weights}, timeout=2 * 3600, cpu=4, memory=16384)
def download_weights(names: list[str] | None = None) -> list[str]:
    """Download upscaler weights into the shared volume (one-off; SeedVR2-3B ≈ 14.6 GB)."""
    from huggingface_hub import snapshot_download

    done = []
    for name in names or list(MODELS):
        m = MODELS[name]
        snapshot_download(
            m["repo_id"], revision=m["revision"], local_dir=_local_dir(m["repo_id"], m["revision"])
        )
        done.append(name)
    weights.commit()
    return done


def _read_frames(mp4: bytes) -> list[Any]:
    import cv2

    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(mp4)
        f.flush()
        cap = cv2.VideoCapture(f.name)
        frames = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
    return frames


def _jpeg(rgb: Any) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return bytes(buf.tobytes())


@app.cls(
    image=image,
    gpu="H100",
    volumes={WEIGHTS_DIR: weights},
    timeout=3600,
    scaledown_window=60,  # scale to zero quickly: $0 idle (NFR-COST-03)
    min_containers=0,
)
class UpscaleWorker:
    @modal.enter()
    def boot(self) -> None:
        self.container_start = time.time()
        self.runners: dict[str, Any] = {}
        self.calls = 0

    def _seedvr2(self, name: str) -> Any:
        """Load SeedVR2 once per container. TODO-verify against /opt/seedvr's inference script
        (projects/inference_seedvr2_{3b,7b}.py): config path, DiT + VAE checkpoints, pos/neg embeddings."""
        if name in self.runners:
            return self.runners[name]
        import sys

        sys.path.insert(0, "/opt/seedvr")
        from projects.video_diffusion_sr.infer import VideoDiffusionInfer  # type: ignore  # TODO-verify

        m = MODELS[name]
        ckpt_dir = _local_dir(m["repo_id"], m["revision"])
        size = "3b" if name.endswith("3b") else "7b"
        runner = VideoDiffusionInfer.from_pretrained(ckpt_dir, config=f"/opt/seedvr/configs_{size}/main.yaml")
        self.runners[name] = runner
        return runner

    def _upscale_frames(self, name: str, frames: list[Any], width: int, height: int) -> Iterator[Any]:
        """Yield upscaled RGB frames at exactly width×height, in order (window-batched inside)."""
        import cv2

        if name.startswith("seedvr2"):
            runner = self._seedvr2(name)
            for out in runner.restore_video(frames, out_size=(width, height), one_step=True):  # TODO-verify
                yield out if out.shape[:2] == (height, width) else cv2.resize(out, (width, height))
            return
        if name == "flashvsr":
            raise NotImplementedError("FlashVSR runner: TODO-verify entry point before enabling")
        raise ValueError(f"unknown upscaler {name!r}")

    @modal.method()
    def upscale(self, request: dict[str, Any], video_mp4: bytes) -> Iterator[Any]:
        t0 = time.time()
        cold = t0 - self.container_start if self.calls == 0 else 0.0
        self.calls += 1
        name, w, h = str(request["model"]), int(request["width"]), int(request["height"])
        frames = _read_frames(video_mp4)
        chunk: list[bytes] = []
        for rgb in self._upscale_frames(name, frames, w, h):
            chunk.append(_jpeg(rgb))
            if len(chunk) == CHUNK:
                yield chunk
                chunk = []
        if chunk:
            yield chunk
        yield {
            "gpu_seconds": round(time.time() - t0, 3),
            "cold_start_s": round(cold, 3),
            "model_versions": {MODELS[name]["repo_id"]: MODELS[name]["revision"]},
        }
