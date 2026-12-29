# GPU workers (Modal) — **NOT YET RUN**

> Nothing in this folder has been deployed or executed. It needs a Modal account + token and an
> approved budget (OI-04). Until then the app uses `DE_VIDEO_EXECUTOR=fake` (CPU fake renderer,
> $0) and local CPU scoring. These files are excluded from mypy and never imported by the tests.

| File | Modal app | What it runs |
|---|---|---|
| `video_app.py` | `director-engine-video` → `VideoWorker.render` | Wan 2.2 VACE-Fun A14B (+ Lightning 4-step LoRA) via diffusers `WanVACEPipeline`; LTX-Video 13B 0.9.8 distilled + 0.9.7 depth IC-LoRA via `LTXConditionPipeline`. `download_weights` snapshots pinned repos into the `director-engine-weights` volume. |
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
