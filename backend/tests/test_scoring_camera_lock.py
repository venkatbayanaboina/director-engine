"""End-to-end Camera Lock scoring on synthetic data: fake backend → score, known-answer proxies,
perturbations, pose estimation, retry policy, estimator license guards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.media.encode import read_video
from app.media.passes import read_camera_json
from app.scoring.camera_lock import ScoreResult, score_render, score_video
from app.scoring.depth_estimator import (
    DepthAnythingV2SmallEstimator,
    GroundTruthProxyEstimator,
    PassThroughEstimator,
)
from app.scoring.errors import ScoringError
from app.scoring.gt import load_ground_truth
from app.scoring.pose import ColmapPoseEstimator, GroundTruthPoseEstimator, OpenCVPoseEstimator
from app.scoring.retry import cost_per_approved_shot, next_seed, render_until_pass, reroll_rate
from app.video.base import GpuUsage, RenderParams, RenderResult, ShotInputs, get_backend
from tests.test_video_helpers import write_synthetic_pass_set

W, H = 384, 216


@pytest.fixture(scope="module")
def shot(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[np.ndarray]]:
    root = tmp_path_factory.mktemp("cls")
    pass_dir, _ = write_synthetic_pass_set(root, duration_s=3.0, width=W, height=H)
    inputs = ShotInputs(
        pass_dir=pass_dir, camera_path=pass_dir / "camera.json", prompt="p", template_version="vp-1"
    )
    res = get_backend("fake_local").render(inputs, RenderParams(seed=11, resolution=(W, H)), root / "render")
    return pass_dir, read_video(res.video_path)


def _gt_pose(pass_dir: Path, n: int, **kw: float) -> GroundTruthPoseEstimator:
    gt = load_ground_truth(pass_dir, n, (W, H))
    return GroundTruthPoseEstimator(gt.c2w, **kw)  # type: ignore[arg-type]


def test_fake_render_scores_high(shot: tuple[Path, list[np.ndarray]]) -> None:
    pass_dir, frames = shot
    r = score_render(frames, pass_dir, None, PassThroughEstimator(), OpenCVPoseEstimator())
    print("fake_local CLS", r.summary())
    assert r.formula_version == "cls-0.1" and r.pose_status == "ok" and r.fallback is None
    assert r.camera_lock_score >= 75.0 and r.passed
    assert r.edge_f1 > 0.6 and r.depth_absrel is not None and r.depth_absrel < 0.05
    assert r.rot_err_deg is not None and r.rot_err_deg < 2.0
    assert r.trans_err is not None and r.trans_err < 0.05
    assert len(r.per_frame) == len(frames) == 49
    assert set(r.summary()) >= {
        "score",
        "formula_version",
        "edge_f1",
        "depth_absrel",
        "rot_err_deg",
        "passed",
    }


def test_shuffled_and_reversed_frames_score_lower(shot: tuple[Path, list[np.ndarray]]) -> None:
    pass_dir, frames = shot
    good = score_render(frames, pass_dir, None, PassThroughEstimator(), OpenCVPoseEstimator())
    rng = np.random.default_rng(0)
    order = rng.permutation(len(frames))
    shuffled = score_render(
        [frames[i] for i in order], pass_dir, None, PassThroughEstimator(), OpenCVPoseEstimator()
    )
    reversed_ = score_render(frames[::-1], pass_dir, None, PassThroughEstimator(), OpenCVPoseEstimator())
    print(
        "CLS good/shuffled/reversed",
        good.camera_lock_score,
        shuffled.camera_lock_score,
        reversed_.camera_lock_score,
    )
    assert shuffled.camera_lock_score < good.camera_lock_score - 25
    assert reversed_.camera_lock_score < good.camera_lock_score - 15
    assert not shuffled.passed


def test_known_answer_proxy_is_perfect(shot: tuple[Path, list[np.ndarray]]) -> None:
    pass_dir, frames = shot
    r = score_render(
        frames, pass_dir, None, GroundTruthProxyEstimator(pass_dir), _gt_pose(pass_dir, len(frames))
    )
    assert r.edge_f1 == pytest.approx(1.0)
    assert r.depth_absrel == pytest.approx(0.0, abs=1e-5)
    assert r.rot_err_deg == pytest.approx(0.0, abs=1e-5) and r.trans_err == pytest.approx(0.0, abs=1e-6)
    assert r.camera_lock_score == pytest.approx(100.0, abs=1e-3)


def test_perturbations_lower_the_score(shot: tuple[Path, list[np.ndarray]]) -> None:
    pass_dir, frames = shot
    n = len(frames)
    noisy = score_render(
        frames, pass_dir, None, GroundTruthProxyEstimator(pass_dir, noise_std=0.15), _gt_pose(pass_dir, n)
    )
    late = score_render(
        frames, pass_dir, None, GroundTruthProxyEstimator(pass_dir, frame_shift=6), _gt_pose(pass_dir, n)
    )
    wobbly = score_render(
        frames,
        pass_dir,
        None,
        GroundTruthProxyEstimator(pass_dir),
        _gt_pose(pass_dir, n, rot_noise_deg=4.0, trans_noise=0.3),
    )
    print("CLS noisy/late/wobbly", noisy.camera_lock_score, late.camera_lock_score, wobbly.camera_lock_score)
    assert noisy.camera_lock_score < 95 and noisy.depth_absrel is not None and noisy.depth_absrel > 0.02
    assert late.edge_f1 < 0.9 and late.camera_lock_score < 100
    assert wobbly.rot_err_deg is not None and 2.0 < wobbly.rot_err_deg < 6.0
    assert wobbly.camera_lock_score < 95


def test_pose_failure_falls_back_to_depth_only(shot: tuple[Path, list[np.ndarray]]) -> None:
    pass_dir, frames = shot
    for pose in (GroundTruthPoseEstimator(np.zeros((1, 4, 4)), fail=True), ColmapPoseEstimator()):
        r = score_render(frames, pass_dir, None, GroundTruthProxyEstimator(pass_dir), pose)
        assert r.pose_status == "failed" and r.fallback == "depth_only"
        assert r.rot_err_deg is None and r.trans_err is None
        assert r.weights_used["edge_f1"] == pytest.approx(0.40 / 0.65)
        assert r.camera_lock_score == pytest.approx(100.0, abs=1e-3)


def test_static_camera_pose(tmp_path: Path) -> None:
    pass_dir, _ = write_synthetic_pass_set(tmp_path, duration_s=2.0, width=W, height=H, moving=False)
    inputs = ShotInputs(
        pass_dir=pass_dir, camera_path=pass_dir / "camera.json", prompt="p", template_version="vp-1"
    )
    res = get_backend("fake_local").render(inputs, RenderParams(resolution=(W, H)), tmp_path / "r")
    r = score_video(res.video_path, pass_dir, PassThroughEstimator(), OpenCVPoseEstimator())
    print("static CLS", r.summary(), r.trans_normalization)
    assert r.pose_status == "ok" and r.trans_normalization == "scene_scale"
    assert r.trans_err is not None and r.trans_err < 0.02
    assert r.camera_lock_score >= 75


def test_score_downscales_and_scales_tolerance(shot: tuple[Path, list[np.ndarray]]) -> None:
    pass_dir, frames = shot
    r = score_render(
        frames,
        pass_dir,
        read_camera_json(pass_dir / "camera.json"),
        PassThroughEstimator(),
        OpenCVPoseEstimator(),
        max_score_height=144,
        keep_per_frame=False,
    )
    assert r.resolution == (256, 144) and r.edge_tolerance_px == 1.0 and r.per_frame == []


def test_depth_anything_allowlist() -> None:
    for bad in ("depth-anything/Depth-Anything-V2-Large-hf", "depth-anything/Depth-Anything-V2-Base-hf"):
        with pytest.raises(ScoringError) as e:
            DepthAnythingV2SmallEstimator(bad)
        assert e.value.code == "blocked_model"
    est = DepthAnythingV2SmallEstimator()  # allowed; but torch is not installed on the dev Mac
    with pytest.raises(ScoringError) as e2:
        est.estimate([np.zeros((8, 8, 3), np.uint8)])
    assert e2.value.code == "gpu_unavailable"


# ---------------------------------------------------------------- retry policy (FR-LCK-04)
def _fake_render(seed: int, cost: float = 0.04) -> RenderResult:
    return RenderResult(
        backend="ltx098_depth",
        video_path=Path(f"/tmp/r{seed}.mp4"),
        frames=121,
        fps=24,
        resolution=(1280, 704),
        codec="avc1",
        model_versions={},
        params={},
        seed=seed,
        prompt="p",
        template_version="vp-1",
        input_hash=None,
        gpu=GpuUsage(type="H100", seconds=30.0, cost_estimate_usd=cost),
    )


def _score(value: float) -> ScoreResult:
    return ScoreResult(
        edge_f1=0.5,
        depth_absrel=0.1,
        rot_err_deg=1.0,
        trans_err=0.05,
        pose_status="ok",
        camera_lock_score=value,
        passed=value >= 70,
        weights_used={},
        components={},
        frames=121,
        resolution=(1280, 704),
        edge_tolerance_px=2.9,
        estimator="x",
        pose_estimator="y",
        cost_estimate_usd=0.01,
    )


def test_retry_best_of_n_until_pass() -> None:
    scores = iter([55.0, 72.0, 99.0])
    logs: list[dict[str, object]] = []
    outcome, best, best_score = render_until_pass(
        _fake_render, lambda r: _score(next(scores)), seed=1234, max_retries=2, log=logs.append
    )
    assert [a.seed for a in outcome.attempts] == [1234, next_seed(1234, 1)]
    assert outcome.approved and outcome.rerolls == 1 and best_score.camera_lock_score == 72.0
    assert best.seed == next_seed(1234, 1)
    assert outcome.total_cost_usd == pytest.approx(2 * (0.04 + 0.01))
    assert [entry["event"] for entry in logs] == ["render_attempt", "render_attempt", "render_retry_summary"]


def test_retry_keeps_best_when_all_fail() -> None:
    scores = iter([60.0, 65.0, 50.0])
    outcome, best, best_score = render_until_pass(_fake_render, lambda r: _score(next(scores)), seed=5)
    assert len(outcome.attempts) == 3 and not outcome.approved
    assert best_score.camera_lock_score == 65.0 and outcome.best_index == 1 and best.seed == next_seed(5, 1)


def test_cost_per_approved_shot_and_reroll_rate() -> None:
    a, _, _ = render_until_pass(_fake_render, lambda r: _score(80.0), seed=1)
    it = iter([50.0, 75.0])
    b, _, _ = render_until_pass(_fake_render, lambda r: _score(next(it)), seed=2)
    it2 = iter([10.0, 20.0, 30.0])
    c, _, _ = render_until_pass(_fake_render, lambda r: _score(next(it2)), seed=3)
    total = a.total_cost_usd + b.total_cost_usd + c.total_cost_usd
    assert cost_per_approved_shot([a, b, c]) == pytest.approx(total / 2)
    assert reroll_rate([a, b, c]) == pytest.approx(6 / 2)
    assert cost_per_approved_shot([c]) is None
