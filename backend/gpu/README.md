# GPU workers (Modal)

> `video_app.py` has been deployed and run on Modal (Wan 2.1 VACE 14B, 2026-12; about 45 s per
> denoising step on an H100 at 720p, ~58 s cold start). Worker `video_app-3` (Modal v3, deployed
> 2026-12-30) ran the Q5/Q6 GPU check: look drafts at 480p cost ~$0.004 each warm, a 7 s shot as 2
> chained clips cost $0.26 (10 steps). Worker `video_app-4` (kept frames + look reference at full strength, seg-2) is deployed
> (2026-12-30) and ran three more checks. **`CameraWorker` (`camera_app-1`)**, the camera-only
> model Wan2.2-Fun-A14B-Control-Camera on the VideoX-Fun code, is written but not built, deployed
> or run: it needs `modal deploy` (new image), `download_camera_weights` (~64 GB) and the user's
> budget approval (docs/research/camera-only-control.md); it ran once and is now parked. **Speed-up (2026-12-30):** the Wan 2.1 4-step LoRA (lightx2v, `download_wan21_lightning`) now loads; its two full weight deltas are applied by `_load_wan21_lightning`, because diffusers 0.35.2 cannot convert them. A 5 s moon shot at 480p in 4 steps took 99 GPU-s ($0.12, of which 66 s cold start); 20 steps at 720p took 976 GPU-s ($1.16). Every GPU run
> needs an approved budget (OI-04). Without Modal the app uses `DE_VIDEO_EXECUTOR=fake` (CPU fake
> renderer, $0). These files are excluded from mypy; `tests/test_worker_keep.py` imports
> `video_app.py` for its pure helpers (no GPU, no torch).

| File | Modal app | What it runs |
|---|---|---|
| `video_app.py` | `director-engine-video` → `VideoWorker.render` | Wan 2.2 VACE-Fun A14B (+ Lightning 4-step LoRA) via diffusers `WanVACEPipeline`; LTX-Video 13B 0.9.8 distilled + 0.9.7 depth IC-LoRA via `LTXConditionPipeline`. `download_weights` snapshots pinned repos into the `director-engine-weights` volume. |
| `video_app.py` | `director-engine-video` → `CameraWorker.render` | Wan2.2-Fun-A14B-Control-Camera (camera path only + start image) via VideoX-Fun `Wan2_2FunControlPipeline` @ dca3c6d; own image. `download_camera_weights` fetches only this model. |
| `scoring_app.py` | `director-engine-scoring` → `ScoringWorker.score` | Camera Lock Score with Depth Anything V2 **Small** (Apache-2.0) + OpenCV pose. |

Both use `min_containers=0` and `scaledown_window=60` → $0 idle (NFR-COST-03). GPU type is chosen
per call (`H100` default, `L40S` selectable) via `Cls.with_options(gpu=...)`.

## Deploy (once approved)

```bash
pip install modal            # client only; in the backend venv, after approval (disk!)
modal token new              # opens the browser; stores ~/.modal.toml (never commit it)
cd backend
modal deploy gpu/video_app.py
modal deploy gpu/scoring_app.py
modal run gpu/video_app.py::download_weights      # ~150–200 GB of weights into the volume
# TODO-verify: convert Wan2.2-VACE-Fun-A14B (VideoX-Fun layout) to diffusers layout (see video_app.py)
export DE_VIDEO_EXECUTOR=modal
```

Before production: pin every `revision="main"` to a commit hash (docs/09 §4), and verify the
VideoX-Fun / Lightning LoRA licenses (docs/09 §2.1). Gated repos (Cosmos) need an HF token as a
Modal secret.

## Expected cost per 5 s shot (research estimates, docs/08 §4 + research_notes, 2026-12 — verify in P4)

| Config | GPU | GPU-s / shot | $/s | $ / render | $ / approved shot (×1.75 re-roll ×1.4 overhead) |
|---|---|---|---|---|---|
| LTX 13B distilled + depth IC-LoRA, 720p (fast tier) | H100 | ~30 | 0.001192 | ~$0.036 | ~$0.09 |
| same | L40S | ~90 | 0.000542 | ~$0.049 | ~$0.12 |
| Wan 2.2 VACE A14B, Lightning 4-step, 720p (standard) | H100 | ~105 | 0.001192 | ~$0.125 | ~$0.31 |
| Wan 2.2 VACE A14B, 20-step undistilled (high tier) | H100 | ~850 | 0.001192 | ~$1.01 | ~$2.5 |
| Camera Lock scoring (DA-V2 Small + pose) | L40S | ≤ 60 | 0.000542 | ≤ $0.033 | — |

Cold starts are expected to be 20–90 s (weight loading) and are recorded per job as
`gpu.cold_start_s` (NFR-OBS-02). Targets: NFR-PERF-06 (fast ≤ 60 GPU-s, HQ ≤ 180 GPU-s),
NFR-COST-01 (≤ $0.03 / output s fast, ≤ $0.08 HQ).
