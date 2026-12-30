"""Camera pose re-estimation and pose errors (docs/08 §3.3).

Conventions: poses are 4×4 camera-to-world matrices in the canonical GL convention (camera
looks down −Z, +Y up). OpenCV's camera convention (+Z forward, +Y down) is converted with
``F = diag(1, −1, −1)`` on the camera side.

Errors (formula inputs for ``cls-0.1``):

* **RotErr** — the estimated trajectory lives in an arbitrary world frame, so first the global
  rotation ``R_a = argmin Σ‖R_a·R̂_t − R_t‖_F`` is found (orthogonal Procrustes on the
  orientations; well defined even for static or purely rotating cameras, where a Sim(3) fit on
  centers is degenerate). RotErr = mean geodesic angle ∠(R_a·R̂_t, R_t) in degrees.
* **TransErr** — Sim(3) Umeyama fit of estimated camera centers to GT centers; TransErr =
  mean ‖s·R·ĉ_t + t − c_t‖ / GT path length.
  **Static camera** (GT path length < 1e-3 × scene scale): scale is unobservable, so only a
  translation is fitted (R = R_a, s = 1) and the residual is divided by the *scene scale*
  (median GT depth) instead of the path length. Recorded as ``normalization="scene_scale"``.

Local estimator ``estimate_poses_opencv`` (license-clean: OpenCV is Apache-2.0, SIFT's patent
expired in 2020): SIFT features, ratio test, then
- with depth: back-project the keypoints of a reference frame (the current keyframe, at most
  ``KEYFRAME_SPAN`` frames back, else frame t−1) with the (aligned) depth → ``solvePnPRansac``
  gives metric motion relative to that frame (keyframes limit drift);
- without depth: essential matrix + ``recoverPose`` (unit-length steps; scale drifts).
Tiny parallax (median flow < 0.3 px) is treated as no motion. ``pose_status = "failed"`` when
more than 20 % of frame pairs cannot be solved. COLMAP/GLOMAP (BSD) is an interface stub for
GPU workers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal, Protocol

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

Mat = npt.NDArray[np.float64]
_F = np.diag([1.0, -1.0, -1.0])

POSE_VERSION = "pose-cv-1"
MAX_FAILED_PAIR_FRACTION = 0.2
STATIC_FLOW_PX = 0.3
STATIC_PATH_FRACTION = 1e-3
KEYFRAME_SPAN = 8


class PoseEstimate(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: Literal["ok", "failed"]
    c2w: list[list[list[float]]] | None = None
    reason: str = ""
    failed_pairs: int = 0
    method: str = ""


class PoseEstimator(Protocol):
    name: str

    def estimate(
        self,
        frames: Sequence[npt.NDArray[np.uint8]],
        intrinsics: Sequence[Mat],
        depths: Sequence[npt.NDArray[np.floating]] | None = None,
        masks: Sequence[npt.NDArray[np.bool_]] | None = None,
    ) -> PoseEstimate: ...


# ---------------------------------------------------------------- alignment math
def umeyama(src: Mat, dst: Mat, with_scale: bool = True) -> tuple[float, Mat, Mat]:
    """Least-squares similarity ``dst ≈ s·R·src + t`` (Umeyama 1991). src, dst: (N, 3)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - mu_s, dst - mu_d
    n = src.shape[0]
    var_s = float((xs**2).sum() / n)
    cov = xd.T @ xs / n
    u, d, vt = np.linalg.svd(cov)
    s_mat = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_mat[2, 2] = -1.0
    r = u @ s_mat @ vt
    scale = (0.0 if var_s < 1e-15 else float(np.trace(np.diag(d) @ s_mat) / var_s)) if with_scale else 1.0
    t = mu_d - scale * r @ mu_s
    return scale, r, t


def rotation_procrustes(r_est: Sequence[Mat], r_gt: Sequence[Mat]) -> Mat:
    """Global rotation R_a minimizing Σ‖R_a·R̂_t − R_t‖_F."""
    m = np.zeros((3, 3))
    for a, b in zip(r_est, r_gt, strict=True):
        m += np.asarray(b) @ np.asarray(a).T
    u, _, vt = np.linalg.svd(m)
    s_mat = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        s_mat[2, 2] = -1.0
    out: Mat = u @ s_mat @ vt
    return out


def geodesic_deg(ra: Mat, rb: Mat) -> float:
    c = (np.trace(np.asarray(ra).T @ np.asarray(rb)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(c)))))


class PoseErrors(BaseModel):
    rot_err_deg: float
    trans_err: float
    path_length: float
    normalization: Literal["path_length", "scene_scale"]
    sim3_scale: float


def pose_errors(est_c2w: Mat, gt_c2w: Mat, scene_scale: float) -> PoseErrors:
    est = np.asarray(est_c2w, dtype=np.float64)
    gt = np.asarray(gt_c2w, dtype=np.float64)
    if est.shape != gt.shape or est.ndim != 3:
        raise ValueError("pose arrays must both be (N, 4, 4)")
    r_a = rotation_procrustes(list(est[:, :3, :3]), list(gt[:, :3, :3]))
    rot = float(
        np.mean([geodesic_deg(r_a @ e, g) for e, g in zip(est[:, :3, :3], gt[:, :3, :3], strict=True)])
    )
    c_est, c_gt = est[:, :3, 3], gt[:, :3, 3]
    path = float(np.sum(np.linalg.norm(np.diff(c_gt, axis=0), axis=1))) if len(c_gt) > 1 else 0.0
    scale_ref = max(scene_scale, 1e-6)
    if path < STATIC_PATH_FRACTION * scale_ref:
        resid = (c_est - c_est.mean(axis=0)) @ r_a.T
        err = float(np.mean(np.linalg.norm(resid, axis=1))) / scale_ref
        return PoseErrors(
            rot_err_deg=rot, trans_err=err, path_length=path, normalization="scene_scale", sim3_scale=1.0
        )
    s, r, t = umeyama(c_est, c_gt, with_scale=True)
    aligned = (s * (r @ c_est.T)).T + t
    err = float(np.mean(np.linalg.norm(aligned - c_gt, axis=1))) / path
    return PoseErrors(
        rot_err_deg=rot, trans_err=err, path_length=path, normalization="path_length", sim3_scale=s
    )


# ---------------------------------------------------------------- estimators
def _gray(frame: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    if frame.ndim != 3:
        return frame
    out: npt.NDArray[np.uint8] = np.asarray(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
    return out


def _match(
    det: cv2.SIFT,
    matcher: cv2.BFMatcher,
    feats: Sequence[tuple[Sequence[cv2.KeyPoint], Any]],
    a: int,
    b: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    kpa, da = feats[a]
    kpb, db = feats[b]
    if da is None or db is None or len(kpa) < 8 or len(kpb) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    pairs = matcher.knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    # OpenCV keypoints put pixel centers at integer coordinates; our intrinsics (mathutil.project)
    # put the origin at the top-left pixel *corner*, so shift by +0.5.
    pa = np.array([kpa[m.queryIdx].pt for m in good], dtype=np.float64).reshape(-1, 2) + 0.5
    pb = np.array([kpb[m.trainIdx].pt for m in good], dtype=np.float64).reshape(-1, 2) + 0.5
    return pa, pb


def estimate_poses_opencv(
    frames: Sequence[npt.NDArray[np.uint8]],
    intrinsics: Sequence[Mat] | Mat,
    depths: Sequence[npt.NDArray[np.floating]] | None = None,
    *,
    min_matches: int = 20,
    max_features: int = 1500,
    masks: Sequence[npt.NDArray[np.bool_]] | None = None,
) -> PoseEstimate:
    """Chain frame-to-frame poses; `masks` (True = static) keep features off moving objects."""
    n = len(frames)
    if n < 2:
        return PoseEstimate(status="failed", reason="need at least 2 frames", method=POSE_VERSION)
    ks = (
        [np.asarray(intrinsics, dtype=np.float64)] * n
        if np.ndim(intrinsics) == 2
        else [np.asarray(k, dtype=np.float64) for k in intrinsics]
    )
    det = cv2.SIFT.create(nfeatures=max_features, contrastThreshold=0.02)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    feats = [
        det.detectAndCompute(_gray(f), None if masks is None else masks[i].astype(np.uint8) * 255)
        for i, f in enumerate(frames)
    ]
    c2w_cv = [np.eye(4)]
    last_step = np.eye(4)  # camera(t-1) -> camera(t) motion, for constant-velocity fill-in
    failed = 0
    key = 0
    for t in range(1, n):
        solved: tuple[int, Mat] | None = None
        refs = [key, t - 1] if depths is not None and key != t - 1 else [t - 1]
        for ref in refs:
            pa, pb = _match(det, matcher, feats, ref, t)
            if len(pa) < min_matches:
                continue
            rel: Mat | None
            if float(np.median(np.linalg.norm(pb - pa, axis=1))) < STATIC_FLOW_PX:
                rel = np.eye(4)
            elif depths is not None:
                depth_ref = np.asarray(depths[ref], dtype=np.float64)
                rel = _pnp_step(pa, pb, depth_ref, ks[ref], ks[t], min_matches)
            else:
                rel = _essential_step(pa, pb, ks[ref], min_matches)
            if rel is not None:
                solved = (ref, rel)
                break
        if solved is None:
            failed += 1
            c2w_cv.append(c2w_cv[-1] @ last_step)
            key = t
            continue
        ref, rel = solved
        c2w_cv.append(c2w_cv[ref] @ np.linalg.inv(rel))
        last_step = np.linalg.inv(c2w_cv[-2]) @ c2w_cv[-1]
        # Keyframes limit drift: keep matching against `key` while it still works and is recent.
        if ref != key or t - key >= KEYFRAME_SPAN:
            key = t
    if failed > MAX_FAILED_PAIR_FRACTION * (n - 1):
        return PoseEstimate(
            status="failed",
            reason=f"{failed}/{n - 1} frame pairs had too few features or inliers",
            failed_pairs=failed,
            method=POSE_VERSION,
        )
    flip = np.eye(4)
    flip[:3, :3] = _F
    c2w_gl = [m @ flip for m in c2w_cv]
    return PoseEstimate(
        status="ok",
        c2w=[m.tolist() for m in c2w_gl],
        failed_pairs=failed,
        method=POSE_VERSION + ("+depth-pnp" if depths is not None else "+essential"),
    )


def _pnp_step(pa: Mat, pb: Mat, depth_a: Mat, ka: Mat, kb: Mat, min_matches: int) -> Mat | None:
    h, w = depth_a.shape
    ua = np.clip(np.rint(pa[:, 0] - 0.5).astype(int), 0, w - 1)
    va = np.clip(np.rint(pa[:, 1] - 0.5).astype(int), 0, h - 1)
    d = depth_a[va, ua]
    ok = np.isfinite(d) & (d > 0)
    if int(ok.sum()) < min_matches:
        return None
    x = (pa[ok, 0] - ka[0, 2]) / ka[0, 0] * d[ok]
    y = (pa[ok, 1] - ka[1, 2]) / ka[1, 1] * d[ok]
    obj = np.stack([x, y, d[ok]], axis=1)
    found, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj,
        pb[ok],
        kb,
        None,
        iterationsCount=200,
        reprojectionError=2.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not found or inliers is None or len(inliers) < max(8, min_matches // 2):
        return None
    idx = np.asarray(inliers[:, 0], dtype=np.intp)
    _, rvec, tvec = cv2.solvePnP(obj[idx], pb[ok][idx], kb, None, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
    r, _ = cv2.Rodrigues(rvec)
    rel = np.eye(4)
    rel[:3, :3] = r
    rel[:3, 3] = tvec[:, 0]
    return rel


def _essential_step(pa: Mat, pb: Mat, k: Mat, min_matches: int) -> Mat | None:
    e, mask = cv2.findEssentialMat(pa, pb, k, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    if e is None or e.shape != (3, 3):
        return None
    n_in, r, t, _ = cv2.recoverPose(e, pa, pb, k, mask=mask)
    if n_in < max(8, min_matches // 2):
        return None
    rel = np.eye(4)
    rel[:3, :3] = r
    rel[:3, 3] = t[:, 0]
    return rel


class OpenCVPoseEstimator:
    name = POSE_VERSION

    def __init__(self, use_depth: bool = True, min_matches: int = 20) -> None:
        self.use_depth = use_depth
        self.min_matches = min_matches

    def estimate(
        self,
        frames: Sequence[npt.NDArray[np.uint8]],
        intrinsics: Sequence[Mat],
        depths: Sequence[npt.NDArray[np.floating]] | None = None,
        masks: Sequence[npt.NDArray[np.bool_]] | None = None,
    ) -> PoseEstimate:
        return estimate_poses_opencv(
            frames, intrinsics, depths if self.use_depth else None, min_matches=self.min_matches, masks=masks
        )


class GroundTruthPoseEstimator:
    """Test double: returns the GT trajectory, optionally perturbed and in a different world frame."""

    name = "gt-proxy-pose"

    def __init__(
        self,
        gt_c2w: Mat,
        rot_noise_deg: float = 0.0,
        trans_noise: float = 0.0,
        seed: int = 0,
        world_transform: Mat | None = None,
        fail: bool = False,
    ) -> None:
        self.gt = np.asarray(gt_c2w, dtype=np.float64)
        self.rot_noise_deg = rot_noise_deg
        self.trans_noise = trans_noise
        self.seed = seed
        self.world = np.eye(4) if world_transform is None else np.asarray(world_transform, dtype=np.float64)
        self.fail = fail

    def estimate(
        self,
        frames: Sequence[npt.NDArray[np.uint8]],
        intrinsics: Sequence[Mat],
        depths: Sequence[npt.NDArray[np.floating]] | None = None,
        masks: Sequence[npt.NDArray[np.bool_]] | None = None,
    ) -> PoseEstimate:
        if self.fail:
            return PoseEstimate(status="failed", reason="forced failure (test)", method=self.name)
        rng = np.random.default_rng(self.seed)
        out = []
        for m in self.gt[: len(frames)]:
            p = m.copy()
            if self.rot_noise_deg:
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                rvec = axis * math.radians(self.rot_noise_deg)
                p[:3, :3] = p[:3, :3] @ cv2.Rodrigues(rvec)[0]
            if self.trans_noise:
                p[:3, 3] += rng.normal(scale=self.trans_noise, size=3)
            out.append((self.world @ p).tolist())
        return PoseEstimate(status="ok", c2w=out, method=self.name)


class ColmapPoseEstimator:
    """Interface stub: COLMAP/GLOMAP SfM (BSD) runs only on GPU scoring workers (P5)."""

    name = "colmap-stub"

    def estimate(
        self,
        frames: Sequence[npt.NDArray[np.uint8]],
        intrinsics: Sequence[Mat],
        depths: Sequence[npt.NDArray[np.floating]] | None = None,
        masks: Sequence[npt.NDArray[np.bool_]] | None = None,
    ) -> PoseEstimate:
        return PoseEstimate(
            status="failed",
            reason="COLMAP/GLOMAP pose estimation runs on the GPU scoring worker only (not implemented here)",
            method=self.name,
        )
