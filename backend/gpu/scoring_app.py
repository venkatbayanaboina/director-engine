"""Modal GPU app for Camera Lock scoring (FR-LCK-01..03, NFR-PERF-07). **NOT YET RUN.**

Runs ``app.scoring.camera_lock.score_render`` with ``DepthAnythingV2SmallEstimator`` (Apache-2.0
Small checkpoint only; the allowlist refuses NC variants) and the OpenCV pose estimator. The
local ``app`` package is shipped into the image with ``add_local_python_source``.

Deploy: ``modal deploy backend/gpu/scoring_app.py`` (from ``backend/``, so ``app`` is importable).
Call:   ``modal.Cls.from_name("director-engine-scoring", "ScoringWorker")()``
        ``.score.remote(video_mp4, passes_zip)``
COLMAP/GLOMAP (BSD) pose estimation is a later option behind ``PoseEstimator``.
"""

from __future__ import annotations

import time
from typing import Any

import modal

APP_NAME = "director-engine-scoring"
WEIGHTS_DIR = "/weights"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "transformers==4.57.1",
        "numpy==2.2.6",
        "opencv-python-headless==4.12.0.88",
        "pillow==11.3.0",
        "pydantic==2.11.9",
        "huggingface_hub==0.35.3",
    )  # TODO-verify pins on the first build
    .env({"HF_HOME": f"{WEIGHTS_DIR}/hf"})
    .add_local_python_source("app")
)
weights = modal.Volume.from_name("director-engine-weights", create_if_missing=True)
app = modal.App(APP_NAME)


@app.cls(
    image=image,
    gpu="L40S",
    volumes={WEIGHTS_DIR: weights},
    timeout=600,
    scaledown_window=60,
    min_containers=0,
)
class ScoringWorker:
    @modal.enter()
    def boot(self) -> None:
        from app.scoring.depth_estimator import DepthAnythingV2SmallEstimator

        self.container_start = time.time()
        self.estimator = DepthAnythingV2SmallEstimator(device="cuda")
        self.calls = 0

    @modal.method()
    def score(self, video_mp4: bytes, passes_zip: bytes, gpu_type: str = "L40S") -> dict[str, Any]:
        import pathlib
        import tempfile
        import zipfile

        from app.media.encode import read_video
        from app.scoring.camera_lock import score_render
        from app.scoring.pose import OpenCVPoseEstimator

        t0 = time.time()
        first = self.calls == 0
        self.calls += 1
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "video.mp4").write_bytes(video_mp4)
            (root / "passes.zip").write_bytes(passes_zip)
            with zipfile.ZipFile(root / "passes.zip") as zf:
                for name in zf.namelist():  # reject path traversal in archive names
                    if name.startswith("/") or ".." in pathlib.PurePosixPath(name).parts:
                        raise ValueError(f"unsafe path in passes.zip: {name}")
                zf.extractall(root / "passes")
            frames = read_video(root / "video.mp4")
            result = score_render(frames, root / "passes", None, self.estimator, OpenCVPoseEstimator())
        seconds = time.time() - t0
        out = result.model_dump(mode="json")
        out.update(
            {
                "gpu_type": gpu_type,
                "gpu_seconds": seconds,
                "cold_start_s": (t0 - self.container_start) if first else 0.0,
            }
        )
        return out
