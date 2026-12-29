# 08 — Metrics and Evaluation

| | |
|---|---|
| **Version** | 1.0 (2026-12-28) |
| **Purpose** | Exact definitions of every metric in the SRS, the evaluation datasets, and targets per phase. A metric without a definition here is not a release criterion. |

---

## 1. Metric overview

| Metric | Measures | Unit | Target | Phase | SRS |
|---|---|---|---|---|---|
| TTFB | Prompt → interactive 3D | s (p50/p95) | < 3 / < 6 | P1 | NFR-PERF-01 |
| Edit latency | Chat instruction → updated view | s (p50/p95) | < 1.5 / < 3 | P2 | NFR-PERF-02 |
| JSON validity | Valid scene after retries | % | ≥ 99 | P1 | NFR-QUAL-01 |
| Spatial validity | Scene passes all spatial checks after validation | % | ≥ 95 | P1 | NFR-QUAL-02 |
| Object recall | Prompt-mentioned objects present | % | ≥ 80 | P1 | FR-SCN-01 |
| Edit accuracy | Chat edit does what was asked and nothing else | % | ≥ 85 | P2 | FR-EDT-03 |
| Framing pass rate | Focus target visible and well-framed in all keyframes | % | ≥ 90 | P2 | FR-VAL-05 |
| Pass time | Blender passes per 5 s shot | s | < 60† | P3 | NFR-PERF-05 |
| Alignment error | Browser vs Blender reprojection | px | ≤ 2 | P3 | FR-PAS-08 |
| GPU time per shot | Video generation per 5 s 720p shot | GPU-s | fast ≤ 60†, HQ ≤ 180† | P4 | NFR-PERF-06 |
| **Camera Lock Score** | Render adherence to depth + camera | 0–100 | > baseline + margin† | P5 | FR-LCK-03 |
| Re-roll rate | Renders per approved shot | ratio | measure; goal ≤ 1.5 | P5 | FR-LCK-04 |
| **Cost per approved shot** | GPU $ ÷ approved shots | USD | fast ≤ $0.15† | P5 | NFR-COST-01 |
| COGS per output second | Total compute ÷ delivered seconds | USD/s | fast ≤ 0.03, HQ ≤ 0.08† | P4–P5 | NFR-COST-01 |
| Gross margin | (Revenue − COGS) ÷ revenue | % | ≥ 60 | P8 | — |

† Provisional, confirmed by measurement in the stated phase.

## 2. Scene-generation metrics (P1–P2, P7)

- **JSON validity** = scenes passing schema validation (V1) after ≤ 2 retries ÷ prompts.
- **Spatial validity** = after the validator runs, the fraction of scenes where **all** hold:
  - no solid AABB penetration > 1 cm;
  - every grounded object's bottom within 1 mm of the floor (supported objects: of their support);
  - every object inside the bounds;
  - the camera is not inside any solid object at any sampled frame.
- **Pre-fix spatial validity** = the same checks on raw LLM output (before fixes). It tracks how much the LLM depends on the validator, which matters for P7.
- **Object recall** = an LLM judge (fixed model + prompt, versioned) lists the concrete objects the prompt requires; recall = required objects matched by name/category in the scene ÷ required objects. Spot-check 10% by hand.
- **Edit accuracy (EV-2)** = an edit is correct if (a) the judge confirms the instruction is satisfied **and** (b) nodes not targeted by the instruction are unchanged except for validator fixes.
- **Framing pass rate** = at every keyframe the focus target's projected bounding box is ≥ 50% inside the frame, ≥ 5% of frame area, and unoccluded at its center ray.
- **Latency** is measured end to end in the client (submit → first frame drawn) and logged per stage.

## 3. Camera Lock Score (P5)

Inputs per render: the generated frames $V_t$; the ground-truth depth $D_t$ and camera-to-world poses $P_t$ resampled to the render's frame grid; and the intrinsics $K$.

### 3.1 Depth-edge alignment (EdgeF1)
1. Estimate per-frame relative depth $\hat D_t$ from $V_t$ with a license-clean monocular/video depth model (candidates: Depth Anything V2 **Small**, Video Depth Anything **Small**; verify licenses, since larger variants are non-commercial).
2. Align $\hat D_t$ to $D_t$ with a per-frame least-squares scale and shift (in inverse-depth space).
3. Edge maps: Canny on normalized $D_t$ and on aligned $\hat D_t$ (same thresholds, versioned).
4. **EdgeF1** = boundary F-measure with a tolerance radius of 3 px at 720p (precision = predicted edge pixels within 3 px of a GT edge; recall = GT edge pixels within 3 px of a predicted edge), averaged over frames.

### 3.2 Depth error (AbsRel)
**AbsRel** = mean over valid pixels of $|\hat D^{aligned} - D| / D$, excluding sky and background beyond the far plane.

### 3.3 Camera pose error (RotErr, TransErr)
1. Re-estimate camera poses $\hat P_t$ from $V_t$ using known intrinsics $K$ (candidates: COLMAP/GLOMAP SfM, BSD-licensed; or a learned pose estimator after a license check).
2. Align the trajectory $\hat P$ to $P$ with a Sim(3) (Umeyama) fit on camera centers.
3. **RotErr** = mean over frames of the geodesic angle between $\hat R_t$ and $R_t$, in degrees.
4. **TransErr** = mean over frames of $\|\hat c_t - c_t\|$ divided by the GT path length (scale-free).
5. If pose estimation fails (too few features), mark `pose_status = failed` and fall back to EdgeF1/AbsRel only. The failure rate is itself tracked.

### 3.4 Combined score (formula `cls-0.1`, provisional)
$$
\text{CLS} = 100 \times \Big(0.40 \cdot \text{EdgeF1} + 0.25 \cdot \big(1 - \min(\tfrac{\text{AbsRel}}{0.30}, 1)\big) + 0.25 \cdot \big(1 - \min(\tfrac{\text{RotErr}}{10°}, 1)\big) + 0.10 \cdot \big(1 - \min(\tfrac{\text{TransErr}}{0.20}, 1)\big)\Big)
$$
- **Reject threshold (provisional):** CLS < 70.
- **Calibration (P5 task 5.3):** collect blind human ratings ("does the video follow the blockout layout and camera?", 1–5) on ≥ 100 renders. Fit the weights and threshold to maximize agreement (Spearman ρ), then freeze as `cls-1.0`. Every score stores its `formula_version`.
- The CLS measures **geometric adherence only**, not beauty. Visual quality is judged separately (§5).

### 3.5 Implementation notes for `cls-0.1` (2026-12-29, pending sign-off)
The implementation (`backend/app/scoring/`) refines §3.1–3.3 in three places. The formula and weights are unchanged.
1. **Edges on log depth.** Canny runs on normalized **log** depth (GT and aligned estimate), so near and far depth discontinuities get comparable edge strength. Thresholds are versioned with the formula.
2. **RotErr via Procrustes.** The estimated orientations are first aligned to GT with an orthogonal Procrustes fit on the rotations (not the Sim(3) fit on centers), which stays well defined for static and pure-rotation shots.
3. **Static cameras.** When the GT path length is < 1e-3 × scene scale, only a translation is fitted and TransErr is divided by the median GT depth (`normalization = "scene_scale"`).
Local pose estimator: OpenCV SIFT + PnP-RANSAC with depth (Apache-2.0); COLMAP/GLOMAP is a GPU-worker stub. Synthetic sanity checks are in `docs/phase-reports/P5.md`.

## 4. Cost metrics (P4+)

- **GPU seconds per job** come from the provider's billing data (or timed wall clock on the GPU function), including model load.
- **Cost estimate per job** = GPU seconds × provider rate (versioned price table).
- **Cost per approved shot** = Σ cost of all renders + scoring for a shot ÷ shots accepted (CLS ≥ threshold, plus the user's keep action once the UI exists).
- **COGS per output second** = (video + scoring + passes + LLM + assets) cost ÷ delivered output seconds, including re-rolls and idle/cold-start overhead.
- Research baseline for comparison (estimates): fast tier ≈ $0.13 per 5 s video; HQ ≈ $0.35 (Modal H100 at $0.001192/s, 1.75× re-roll, 1.4× overhead).

## 5. Human evaluation

- **Blind preference:** A/B pairs on the same shot. Raters choose a better match to the layout and camera, and separately better visual quality. ≥ 3 raters per pair; report the win rate with a 95% CI.
- **Usability test (NFR-USE-01):** 5 users, fixed tasks, time-to-complete and success rate.

## 6. Evaluation datasets

| ID | Content | Size | Built in | Used for |
|---|---|---|---|---|
| EV-1 | Prompts: indoor/outdoor, vehicles, people, props, lighting moods, camera wording | 100 (grow to 300) | P0–P1 | Generation metrics |
| EV-2 | Edit instructions, each paired with an EV-1 scene, covering move/add/remove/style/camera/timing | 100 | P0–P2 | Edit accuracy |
| EV-3 | **Bake-off set:** 20 locked scenes with passes (variety: interiors, streets, vehicles, characters, fast/slow camera) | 20 | P3–P4 | Backends, CLS, thesis test |
| EV-4 | PrevisWorld tasks (arXiv 2612.02018) where applicable | subset | P5 | External comparability |
| EV-5 | Identity set: characters across 3+ shots | 20 | P6 | Identity consistency |

Datasets are versioned in `eval/`; any change bumps the version, and reports cite the dataset version.

## 7. Reporting

Every evaluation run writes `eval/reports/{date}_{run}.md` with: git commit, dataset version, model/provider + prompt-template version, metric table, and a comparison with the previous run. Phase gates cite these reports.
