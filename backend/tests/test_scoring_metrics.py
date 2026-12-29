"""docs/08 §3 metric definitions: alignment, AbsRel, EdgeF1, Sim(3), RotErr/TransErr, CLS formula."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from app.scoring.camera_lock import FORMULA_VERSION, REJECT_THRESHOLD, camera_lock_score
from app.scoring.edges import depth_edges, depth_range
from app.scoring.metrics import (
    abs_rel,
    align_inverse_depth,
    boundary_f1,
    edge_tolerance_px,
    valid_depth_mask,
)
from app.scoring.pose import geodesic_deg, pose_errors, rotation_procrustes, umeyama


def _rot(axis: list[float], deg: float) -> np.ndarray:
    v = np.asarray(axis, dtype=np.float64)
    r, _ = cv2.Rodrigues(v / np.linalg.norm(v) * math.radians(deg))
    return np.asarray(r)


def _step_depth() -> np.ndarray:
    d = np.full((90, 160), 20.0, dtype=np.float32)
    d[30:70, 40:100] = 5.0
    d[:10] = np.inf  # sky
    return d


def test_alignment_recovers_scale_shift_in_inverse_depth() -> None:
    gt = _step_depth()
    valid = valid_depth_mask(gt, far=100.0)
    est = (2.5 * np.where(np.isfinite(gt), 1.0 / gt, 0.0) + 0.7).astype(np.float32)
    al = align_inverse_depth(est, gt, valid)
    assert al.ok
    assert al.scale == pytest.approx(1 / 2.5, rel=1e-6)
    assert al.shift == pytest.approx(-0.7 / 2.5, rel=1e-6)
    assert abs_rel(al.aligned_depth, gt, valid) == pytest.approx(0.0, abs=1e-6)


def test_valid_mask_excludes_sky_and_far() -> None:
    gt = np.array([[1.0, np.inf, 99.95, 50.0]], dtype=np.float32)
    assert valid_depth_mask(gt, far=100.0).tolist() == [[True, False, False, True]]


def test_abs_rel_known_value() -> None:
    gt = np.full((4, 4), 10.0, dtype=np.float32)
    est = np.full((4, 4), 11.0, dtype=np.float32)
    assert abs_rel(est, gt, np.ones((4, 4), bool)) == pytest.approx(0.1)


def test_edge_f1_identical_maps_is_one_and_tolerance() -> None:
    gt = _step_depth()
    valid = valid_depth_mask(gt, 100.0)
    lo, hi = depth_range(gt, valid)
    e = depth_edges(gt, lo, hi)
    assert e.any()
    assert boundary_f1(e, e, 3.0) == (1.0, 1.0, 1.0)
    shifted2 = np.roll(e, 2, axis=1)
    assert boundary_f1(shifted2, e, 3.0)[2] > 0.95  # within tolerance
    shifted8 = np.roll(e, 8, axis=1)
    assert boundary_f1(shifted8, e, 3.0)[2] < 0.6  # outside tolerance
    empty = np.zeros_like(e)
    assert boundary_f1(empty, empty, 3.0) == (1.0, 1.0, 1.0)
    assert boundary_f1(empty, e, 3.0) == (0.0, 0.0, 0.0)


def test_edge_tolerance_scales_with_resolution() -> None:
    assert edge_tolerance_px(720) == 3.0
    assert edge_tolerance_px(1080) == 4.5
    assert edge_tolerance_px(360) == 1.5
    assert edge_tolerance_px(144) == 1.0


def test_umeyama_recovers_known_sim3() -> None:
    rng = np.random.default_rng(0)
    src = rng.normal(size=(40, 3))
    r = _rot([0.3, 1.0, -0.2], 37.0)
    s, t = 2.7, np.array([1.0, -4.0, 0.5])
    dst = (s * (r @ src.T)).T + t
    s_e, r_e, t_e = umeyama(src, dst)
    assert s_e == pytest.approx(s, rel=1e-9)
    assert np.allclose(r_e, r, atol=1e-9) and np.allclose(t_e, t, atol=1e-9)


def test_rot_err_identical_paths_is_zero_and_world_frame_invariant() -> None:
    n = 20
    gt = np.tile(np.eye(4), (n, 1, 1))
    for i in range(n):
        gt[i, :3, :3] = _rot([0, 1, 0], 3.0 * i)
        gt[i, :3, 3] = [0.3 * i, 0.0, 0.1 * i * i / n]
    e = pose_errors(gt, gt, scene_scale=10.0)
    assert e.rot_err_deg == pytest.approx(0.0, abs=1e-6)
    assert e.trans_err == pytest.approx(0.0, abs=1e-9)
    assert e.normalization == "path_length"
    # same trajectory in another world frame and scale → still zero
    world = np.eye(4)
    world[:3, :3] = _rot([1, 2, 3], 50.0)
    world[:3, 3] = [5, 6, 7]
    est = np.array([world @ m for m in gt])
    est[:, :3, 3] *= 0.5
    e2 = pose_errors(est, gt, scene_scale=10.0)
    assert e2.rot_err_deg == pytest.approx(0.0, abs=1e-6)
    assert e2.trans_err == pytest.approx(0.0, abs=1e-6)
    assert e2.sim3_scale == pytest.approx(2.0, rel=1e-6)


def test_rot_err_constant_offset() -> None:
    gt = np.tile(np.eye(4), (5, 1, 1))
    est = gt.copy()
    est[2, :3, :3] = _rot([0, 0, 1], 5.0)
    r_a = rotation_procrustes(list(est[:, :3, :3]), list(gt[:, :3, :3]))
    assert geodesic_deg(r_a, np.eye(3)) < 1.5
    e = pose_errors(est, gt, 1.0)
    assert 0.5 < e.rot_err_deg < 2.0


def test_static_camera_uses_scene_scale() -> None:
    gt = np.tile(np.eye(4), (10, 1, 1))
    est = gt.copy()
    est[:, 0, 3] = np.linspace(-0.5, 0.5, 10)  # spurious 1 m drift
    e = pose_errors(est, gt, scene_scale=10.0)
    assert e.normalization == "scene_scale" and e.path_length == 0.0
    assert e.trans_err == pytest.approx(np.mean(np.abs(np.linspace(-0.5, 0.5, 10))) / 10.0)
    assert pose_errors(gt, gt, 10.0).trans_err == 0.0


def test_cls_formula_exact() -> None:
    assert FORMULA_VERSION == "cls-0.1" and REJECT_THRESHOLD == 70.0
    score, weights, _, fallback = camera_lock_score(1.0, 0.0, 0.0, 0.0)
    assert score == pytest.approx(100.0) and fallback is None and sum(weights.values()) == pytest.approx(1.0)
    # docs/06 example values
    score, _, comp, _ = camera_lock_score(0.71, 0.09, 1.8, 0.04)
    expected = 100 * (
        0.40 * 0.71 + 0.25 * (1 - 0.09 / 0.30) + 0.25 * (1 - 1.8 / 10) + 0.10 * (1 - 0.04 / 0.20)
    )
    assert score == pytest.approx(expected)
    assert comp["depth"] == pytest.approx(0.7)
    # caps
    assert camera_lock_score(0.0, 1.0, 45.0, 3.0)[0] == pytest.approx(0.0)


def test_cls_pose_fallback_renormalizes() -> None:
    score, weights, _, fallback = camera_lock_score(0.8, 0.06, None, None)
    assert fallback == "depth_only"
    assert weights == pytest.approx({"edge_f1": 0.40 / 0.65, "depth": 0.25 / 0.65})
    assert score == pytest.approx(100 * (0.40 * 0.8 + 0.25 * 0.8) / 0.65)
