# Camera-only video control: is there a model for it? (research, 2026-12-30)

**Question.** Instead of sending the depth map (which carries both the camera move *and* our
blocky primitive shapes), can we send only the camera path, so the model follows the camera
exactly and invents the look freely?

**Answer.** Yes. One candidate is worth a test: **Wan2.2-Fun-A14B-Control-Camera**. The others are
not usable for us.

## Candidates

| Model | Licence (checked) | Camera input | Verdict |
|---|---|---|---|
| **alibaba-pai/Wan2.2-Fun-A14B-Control-Camera** | Weights Apache-2.0 (model card); code VideoX-Fun Apache-2.0 | Per-frame poses: normalised fx fy cx cy + 3×4 camera matrix per frame (CameraCtrl / RealEstate10K style), 81 frames, 16 fps, plus a **start image** and a text prompt | **Test it.** Same Wan family we already run; covered by docs/09's Wan 2.2 Fun line ("verify weight licences individually": the card says Apache-2.0) |
| alibaba-pai/Wan2.1-Fun-V1.1-14B-Control-Camera | Apache-2.0 | Same format | Older fallback |
| Uni3C (alibaba-damo-academy) | Code and weights Apache-2.0; uses Depth-Pro and other components whose licences are not checked | A parametric orbit/swing move from a single image, **not** per-frame poses | No: can't follow our exact camera; research code, heavy setup |
| CameraCtrl (SVD / AnimateDiff) | MIT code, but SVD base licence restrictions | Per-frame poses | No: old, low quality |
| LTX-2 camera LoRAs | **Blocked** (docs/09, LTX-2 licence) | Fixed moves only (dolly in/out/left/right) | No |
| ReCamMaster (Kling, Wan 2.1) | Apache-2.0 | Re-films an *existing* video with a new camera | No: wrong job |

## How it would fit our pipeline

- **Camera path:** our `camera.json` already has per-frame intrinsics and camera matrices, so
  converting to the model's pose format is mechanical.
- **Unknown, to check first:** the translation scale. The training data used relative, unitless
  scales; our scenes are in metres, so normalisation will probably be needed.
- **Start image:** the model needs one. That is our look draft: frame 0 rendered with depth control,
  so the opening layout follows our 3D scene, and after that only the camera is enforced.
- **What we gain:** no more box shapes copied from primitives; the model invents the look freely,
  like a plain prompt, while following our exact camera move.
- **What we lose:** after frame 0, object placement and object motion (for example, the car's
  track) are no longer enforced. Objects that enter later are up to the model. A per-shot choice
  between "camera only" (wide, atmospheric shots) and "depth" (placement matters) could keep both
  options.
- **Engineering (free, about half a day):**
  - a new Modal worker using VideoX-Fun's `Wan2_2FunControlPipeline` (it is not in diffusers),
    pinned to a commit
  - a converter from `camera.json` to the pose file
  - a backend entry
- **One-time setup:** about 64 GB of weights downloaded into the Modal volume.

## Cost of one test (needs the cap raised; about $0.40 left)

| Item | Estimate |
|---|---|
| Weights download into the Modal volume | small, but unmeasured |
| One 5 s clip at 480p, 20 steps | about $0.35 |
| One 5 s clip at the example's 50 steps | about $0.80 |

These clip figures are estimates from our Wan VACE timings; this model has not been measured.

**Stop rule.** Test once on one benchmark prompt, comparing against our VACE clip of the same
scene:

- If it follows the camera path and clearly looks better, add it as a backend and use it in the
  8-prompt evaluation.
- If not, drop it.

## Unverified

- the scale rule for translations
- whether a start image is strictly required
- whether VideoX-Fun's unpinned requirements resolve together (they were read while building)

## Built (2026-12-30, not deployed or run)

- `backend/app/video/camera_pose.py` (`campose-1`) converts our cameras into the pose file:
  - glTF to OpenCV axes
  - intrinsics normalised to the render size
  - translations divided by the median frame-0 depth
  - smooth (slerp) resampling to 16 fps
- `backend/app/video/backends/wan_fun_camera.py` is the `wan22_fun_camera` backend:
  - it needs a picked look, and the API refuses a render without one (422)
  - its look drafts come from Wan VACE, so frame 0 follows the scene layout
  - shots are at most 5 s (no chaining)
  - defaults: 20 / 30 / 50 steps, guidance 6.0
- `backend/gpu/video_app.py` gets `CameraWorker`:
  - its own image with VideoX-Fun pinned at `dca3c6d`
  - model CPU offload, `shift` 3 at 480p and 5 at 720p
  - `download_camera_weights()` fetches the camera model only
  - the executor routes model key `wan_fun_camera` to this class
- Checked without a GPU (`tests/test_camera_only.py`):
  - pose conversion: a forward dolly comes out as +z in OpenCV
  - the worker's pose text matches the API side's
  - the backend wiring and the API guard

**To run it (needs a cap raise and your OK):**
1. `modal deploy backend/gpu/video_app.py`, which builds the new image. The first build may need
   dependency fixes (marked TODO-verify).
2. `modal run backend/gpu/video_app.py::download_camera_weights` (~64 GB, CPU container).
3. One 5 s test clip at 480p, 20 steps (~$0.35 estimated).

**Unverified until then:**
- `apply_gpu_memory_mode`'s signature
- the pipeline's output range
- the translation scale (`TRANSLATION_SCALE` in the backend tunes it)

## First GPU check (2026-12-30, camera-check-1)

**Setup:**
- deployed `CameraWorker`; weights pinned at `da1f119` (71 GB, about 7.5 min to download)
- one 5 s clip: 832×480, 81 frames, 20 steps, guidance 6.0, seed 22
- the same look, prompt and camera path as Q5/Q6 check 4 (Wan VACE depth)
- outputs in `workspace/benchmarks/camera-check-1/` (git-ignored)

**Cost:** 268 GPU-s on an H100, $0.32. The cold start was 26 s, including loading the model.

| | check 4 (VACE depth) | camera-only |
|---|---|---|
| sharpness, frame 0 → 80 (Laplacian var.) | 268 → 205 (101 at frame 60) | 219 → 244 |
| frame-to-frame change, median / max | 7.2 / 32.3 | 2.2 / 3.7 |
| brightness, frame 0 → 80 | 89 → 78 (swinging 74–90) | 96 → 95 |
| motion, px per frame (median) | 0.65 | 0.14 |

**Findings:**
- **Picture quality is much better.** The picture is sharp to the end, colour and light hold, and nothing smears or melts.
- **The camera barely moves.** The expected motion from the layout's 2.58 m forward dolly at about 9.4 m depth is about 0.7 px per frame. The clip made about a fifth of that.
- **Cause: the units are too small.** campose-1 divides translation by the median depth, so the dolly is sent as 0.27 units. The model's own example files move 1.5 units (pans) to 3.0 units (Zoom_In) over 81 frames. Direction and sign are right (+z forward), and rotation is 3°.
- **Next step:** calibrate `TRANSLATION_SCALE` once, globally, so that our moves fall in the range of the model's own examples. ×10 sends this dolly as 2.75 units, close to Zoom_In's 2.96. Check with one clip. If the camera still doesn't follow the path, drop this model.

## Parked (2026-12-30)

**Second check: no clip.** The movement scale was raised to ×10. The H100 queue took 9 minutes and the
client's wall-clock stop cancelled a healthy job at step 7 of 20, after about $0.14 of GPU time. That
client limit counted queue time; it is now fixed in `ModalExecutor`.

**Decision:** the user chose to stay with Wan VACE depth control. That is the setup from the
moon-shot A/B: control 0.5 at the start, the written prompt, and 20 steps. The camera-only model is
parked; its code stays, and so do its weights on the volume. The next focus is speed: the Wan 2.1
4-step Lightning LoRA.
