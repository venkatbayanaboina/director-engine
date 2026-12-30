"""Camera Lock Score (FR-LCK-01..03), formula ``cls-0.1`` exactly as docs/08 §3.4::

    CLS = 100 · ( 0.40·EdgeF1
                + 0.25·(1 − min(AbsRel / 0.30, 1))
                + 0.25·(1 − min(RotErr / 10°, 1))
                + 0.10·(1 − min(TransErr / 0.20, 1)) )

Reject threshold (provisional): CLS < 70.

Pose fallback (docs/08 §3.3 step 5): when pose estimation fails, ``pose_status = "failed"`` and
the depth-only terms are renormalized to sum to 1 (EdgeF1 0.40/0.65, depth 0.25/0.65); the
weights actually used and ``fallback = "depth_only"`` are recorded with the score.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, Field

from app.media.encode import read_video
from app.media.passes import CameraJson
from app.scoring.depth_estimator import DepthEstimator
from app.scoring.edges import EDGE_VERSION, depth_edges, depth_range
from app.scoring.gt import load_ground_truth
from app.scoring.metrics import (
    abs_rel,
    align_inverse_depth,
    boundary_f1,
    edge_tolerance_px,
    valid_depth_mask,
)
from app.scoring.pose import PoseEstimator, pose_errors

FORMULA_VERSION = "cls-0.1"
REJECT_THRESHOLD = 70.0
WEIGHTS: dict[str, float] = {"edge_f1": 0.40, "depth": 0.25, "rot": 0.25, "trans": 0.10}
ABSREL_CAP = 0.30
ROT_CAP_DEG = 10.0
TRANS_CAP = 0.20


class FrameScore(BaseModel):
    frame: int
    edge_f1: float
    edge_precision: float
    edge_recall: float
    depth_absrel: float | None
    align_scale: float
    align_shift: float
    valid_pixels: int


class ScoreResult(BaseModel):
    formula_version: str = FORMULA_VERSION
    edge_version: str = EDGE_VERSION
    edge_f1: float
    depth_absrel: float | None
    rot_err_deg: float | None
    trans_err: float | None
    trans_normalization: str | None = None
    pose_status: str
    pose_reason: str = ""
    camera_lock_score: float
    passed: bool
    threshold: float = REJECT_THRESHOLD
    weights_used: dict[str, float]
    components: dict[str, float]
    fallback: str | None = None
    frames: int
    resolution: tuple[int, int]
    edge_tolerance_px: float
    estimator: str
    pose_estimator: str
    gpu_type: str = "cpu"
    gpu_seconds: float = 0.0
    cost_estimate_usd: float = 0.0
    timings_ms: dict[str, float] = Field(default_factory=dict)
    per_frame: list[FrameScore] = Field(default_factory=list)
    # moving objects (Shot.object_motion) are masked out of every term via the seg pass
    masked_objects: list[str] = Field(default_factory=list)
    masked_fraction: float = 0.0

    def summary(self) -> dict[str, object]:
        """The ``camera_lock`` block of ``GET /renders/{id}`` (docs/06 §5.3)."""
        return {
            "score": round(self.camera_lock_score, 1),
            "formula_version": self.formula_version,
            "edge_f1": round(self.edge_f1, 4),
            "depth_absrel": None if self.depth_absrel is None else round(self.depth_absrel, 4),
            "rot_err_deg": None if self.rot_err_deg is None else round(self.rot_err_deg, 3),
            "trans_err": None if self.trans_err is None else round(self.trans_err, 4),
            "pose_status": self.pose_status,
            "passed": self.passed,
        }


def cls_components(
    edge_f1: float, absrel: float | None, rot_err_deg: float | None, trans_err: float | None
) -> dict[str, float]:
    comp = {
        "edge_f1": float(np.clip(edge_f1, 0.0, 1.0)),
        "depth": 0.0 if absrel is None or not np.isfinite(absrel) else 1.0 - min(absrel / ABSREL_CAP, 1.0),
    }
    if rot_err_deg is not None:
        comp["rot"] = 1.0 - min(rot_err_deg / ROT_CAP_DEG, 1.0)
    if trans_err is not None:
        comp["trans"] = 1.0 - min(trans_err / TRANS_CAP, 1.0)
    return comp


def camera_lock_score(
    edge_f1: float, absrel: float | None, rot_err_deg: float | None, trans_err: float | None
) -> tuple[float, dict[str, float], dict[str, float], str | None]:
    """Return (CLS 0–100, weights used, components, fallback)."""
    comp = cls_components(edge_f1, absrel, rot_err_deg, trans_err)
    if "rot" in comp and "trans" in comp:
        weights = dict(WEIGHTS)
        fallback = None
    else:
        total = WEIGHTS["edge_f1"] + WEIGHTS["depth"]
        weights = {"edge_f1": WEIGHTS["edge_f1"] / total, "depth": WEIGHTS["depth"] / total}
        fallback = "depth_only"
    score = 100.0 * sum(weights[k] * comp[k] for k in weights)
    return float(np.clip(score, 0.0, 100.0)), weights, comp, fallback


def _prepare_frames(frames: Sequence[npt.NDArray[np.uint8]], max_height: int) -> list[npt.NDArray[np.uint8]]:
    out = []
    for f in frames:
        if f.shape[0] > max_height:
            w = round(f.shape[1] * max_height / f.shape[0])
            f = np.asarray(cv2.resize(f, (w, max_height), interpolation=cv2.INTER_AREA), dtype=np.uint8)
        out.append(np.ascontiguousarray(f))
    return out


def score_render(
    render_frames: Sequence[npt.NDArray[np.uint8]],
    gt_pass_dir: Path,
    camera_json: CameraJson | None,
    estimator: DepthEstimator,
    pose_estimator: PoseEstimator,
    *,
    max_score_height: int = 720,
    keep_per_frame: bool = True,
) -> ScoreResult:
    """Score a render (RGB frames on the backend's native grid) against its pass set."""
    if len(render_frames) < 2:
        raise ValueError("scoring needs at least 2 frames")
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    frames = _prepare_frames(render_frames, max_score_height)
    h, w = frames[0].shape[:2]
    n = len(frames)
    gt = load_ground_truth(gt_pass_dir, n, (w, h), camera_json)
    timings["load_gt"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    est = estimator.estimate(frames)
    timings["depth_estimation"] = (time.perf_counter() - t0) * 1000.0
    if len(est) != n:
        raise ValueError(f"estimator returned {len(est)} maps for {n} frames")

    t0 = time.perf_counter()
    tol = edge_tolerance_px(h)
    per_frame: list[FrameScore] = []
    aligned_depths: list[npt.NDArray[np.float32]] = []
    f1s: list[float] = []
    rels: list[float] = []
    for j in range(n):
        gt_d = gt.depths[j]
        valid = valid_depth_mask(gt_d, gt.far)
        static = gt.static_masks[j] if gt.static_masks is not None else None
        if static is not None:
            valid &= static
        al = align_inverse_depth(est[j], gt_d, valid)
        if not al.ok:
            aligned_depths.append(np.full((h, w), np.nan, dtype=np.float32))
            continue
        rel = abs_rel(al.aligned_depth, gt_d, valid)
        lo, hi = depth_range(gt_d, valid)
        pred_e, gt_e = depth_edges(al.aligned_depth, lo, hi), depth_edges(gt_d, lo, hi)
        if static is not None:
            pred_e, gt_e = pred_e & static, gt_e & static
        p, r, f = boundary_f1(pred_e, gt_e, tol)
        f1s.append(f)
        if np.isfinite(rel):
            rels.append(rel)
        aligned_depths.append(
            np.where(al.aligned_depth < gt.far, al.aligned_depth, np.nan).astype(np.float32)
        )
        if keep_per_frame:
            per_frame.append(
                FrameScore(
                    frame=j,
                    edge_f1=f,
                    edge_precision=p,
                    edge_recall=r,
                    depth_absrel=rel if np.isfinite(rel) else None,
                    align_scale=al.scale,
                    align_shift=al.shift,
                    valid_pixels=int(valid.sum()),
                )
            )
    edge_f1 = float(np.mean(f1s)) if f1s else 0.0
    absrel = float(np.mean(rels)) if rels else None
    timings["depth_metrics"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    if gt.static_masks is not None:
        aligned_depths = [
            np.where(m, d, np.nan).astype(np.float32)
            for d, m in zip(aligned_depths, gt.static_masks, strict=True)
        ]
        pose = pose_estimator.estimate(frames, gt.intrinsics, aligned_depths, masks=gt.static_masks)
    else:
        pose = pose_estimator.estimate(frames, gt.intrinsics, aligned_depths)
    rot: float | None = None
    trans: float | None = None
    norm: str | None = None
    if pose.status == "ok" and pose.c2w is not None and len(pose.c2w) == n:
        pe = pose_errors(np.asarray(pose.c2w, dtype=np.float64), gt.c2w, gt.scene_scale)
        rot, trans, norm = pe.rot_err_deg, pe.trans_err, pe.normalization
    elif pose.status == "ok":
        pose = pose.model_copy(
            update={"status": "failed", "reason": "pose estimator returned a wrong frame count"}
        )
    timings["pose"] = (time.perf_counter() - t0) * 1000.0

    score, weights, comp, fallback = camera_lock_score(edge_f1, absrel, rot, trans)
    return ScoreResult(
        edge_f1=edge_f1,
        depth_absrel=absrel,
        rot_err_deg=rot,
        trans_err=trans,
        trans_normalization=norm,
        pose_status=pose.status,
        pose_reason=pose.reason,
        camera_lock_score=score,
        passed=score >= REJECT_THRESHOLD,
        weights_used=weights,
        components=comp,
        fallback=fallback,
        frames=n,
        resolution=(w, h),
        edge_tolerance_px=tol,
        estimator=estimator.name,
        pose_estimator=pose.method or pose_estimator.name,
        timings_ms={k: round(v, 1) for k, v in timings.items()},
        per_frame=per_frame,
        masked_objects=gt.moving_objects,
        masked_fraction=round(gt.moving_fraction, 4),
    )


def score_video(
    video_path: Path,
    gt_pass_dir: Path,
    estimator: DepthEstimator,
    pose_estimator: PoseEstimator,
    camera_json: CameraJson | None = None,
    **kwargs: int | bool,
) -> ScoreResult:
    """Convenience: decode an MP4 and score it."""
    frames = read_video(video_path)
    return score_render(frames, gt_pass_dir, camera_json, estimator, pose_estimator, **kwargs)  # type: ignore[arg-type]
