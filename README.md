# Director Engine

**Text → editable 3D scene → camera-locked AI video.**
A research prototype that asks: *can a video diffusion model be directed like a film camera, if we give it a 3D scene to follow?*

<sub>Free for non-commercial use ([PolyForm Noncommercial 1.0.0](LICENSE)). Commercial use needs a separate licence.</sub>

![The core result: the same prompt rendered three ways](docs/assets/readme/ab-moon-shot.jpg)

<sub>**The core experiment (shot 4 of "The Last Planet", 3 frames from each 5 s clip).** Left: our first pipeline, depth control at full strength. It keeps the layout but looks grey and flat. Middle: the plain prompt with no 3D control. It's beautiful, but the camera barely moves and the layout is the model's own. Right: depth control at 0.5 and a rich prompt. It keeps the planned descent toward the Assembly and most of the beauty. Wan 2.1 VACE 14B, 720p, 20 steps, $1.16 per clip.</sub>

---

## Contents
1. [The problem](#1-the-problem)
2. [Hypothesis and approach](#2-hypothesis-and-approach)
3. [The app](#3-the-app)
4. [Control it from a coding agent (MCP)](#4-control-it-from-a-coding-agent-mcp)
5. [Research log: what we tried and what happened](#5-research-log-what-we-tried-and-what-happened)
6. [What we learned](#6-what-we-learned)
7. [Where it stands](#7-where-it-stands)
8. [Run it](#8-run-it)
9. [Repository layout](#9-repository-layout)
10. [Models and licences](#10-models-and-licences)

---

## 1. The problem

Text-to-video models make beautiful clips, but they can't be **directed**. A filmmaker needs four things a prompt alone doesn't give:

| Need | What a plain prompt gives you |
|---|---|
| **An exact camera move**: a "2.6 m dolly in over 5 s at 35 mm" | Some motion, chosen by the model; often almost none (middle column above) |
| **Objects where you put them** | The model's own composition, different every seed |
| **Continuity across shots**: the same street, the same ship, the same light | Every shot reinvented from scratch |
| **Edit and re-render**: "move the car left, keep everything else" | A new random clip |

Our goal is a tool that is **as beautiful as a plain prompt, while doing all four**. Final delivery is 4K, and it has to be fast and cheap enough to iterate on.

## 2. Hypothesis and approach

> **Hypothesis.** If the 3D scene is the source of truth, a render of its geometry (a depth map from the exact camera) can steer a video diffusion model. The scene decides *where things are and how the camera moves*; the model decides *what it looks like*.

```mermaid
flowchart TB
    subgraph design ["Design: the scene is the source of truth"]
        direction LR
        A["Text prompt"] --> B["Planner LLM<br/>(Gemini)"] --> C["Scene graph<br/>objects · lights<br/>shots · camera keys"] --> D["Editor<br/>gizmos · chat edits<br/>validator"] --> E["Lock<br/>(immutable version)"]
    end
    subgraph render ["Render: the model paints, the scene directs"]
        direction LR
        F["Blender passes<br/>depth · edge · normal<br/>clay · seg"] --> G["Control pack<br/>depth + strength schedule<br/>+ picked look"] --> H["Wan 2.1 VACE 14B<br/>on a Modal H100"] --> I["Camera Lock Score<br/>reject below 70"] --> J["Upscale<br/>1080p · 1440p · 4K"]
    end
    design --> render
```

| Stage | What it does | How |
|---|---|---|
| **Plan** | Turns a script into objects, lights, shots and camera keyframes, with a palette and a key light | Gemini, a versioned planner prompt, JSON-schema output |
| **Edit** | You move things with gizmos or say "make it dusk" in chat; every edit is a new version | React + three.js; a patch engine; a validator for collisions, bounds and lighting |
| **Lock** | Freezes a version so every render traces back to an exact scene | Content-hashed snapshot |
| **Passes** | Renders depth, edges, normals, clay and segmentation from the exact shot camera | Blender, deterministic bpy script |
| **Render** | A depth-conditioned video model paints the shot | Wan 2.1 VACE 14B (diffusers) on Modal, controlled per denoising step |
| **Check** | Scores whether the video kept the designed camera; below 70 the take is rejected | Edge F1, depth AbsRel and pose error against the passes |
| **Deliver** | Stitches shots into a sequence and upscales to 4K | SeedVR2 / FlashVSR upscalers, C2PA credentials and a watermark |

**From blockout to frame.** The same shot, as the editor shows it and as the model draws it:

| Shot camera in the editor | Depth control sent to the model | Frame from the video |
|---|---|---|
| ![blockout](docs/assets/readme/ui-shot-camera.jpg) | ![depth](docs/assets/readme/ui-depth-preview.jpg) | ![frame](docs/assets/readme/ab-moon-shot.jpg) |

<sub>The model only sees grey shapes and their distance from the camera. It invents the moon's surface, the Assembly's lights, the nebula and the ring, but keeps their place and the camera's path. The right image is the A/B sheet from the top of this page; see its right column.</sub>

## 3. The app

![Editor](docs/assets/readme/ui-editor.jpg)
<sub>**Editor.** The outliner (objects, lights, shots) is on the left, the 3D viewport with the camera path in the middle, and the Director chat on the right ("make it night with light rain"). The timeline at the bottom holds the camera keyframes for the selected shot.</sub>

| Lock & render | Render settings and gallery |
|---|---|
| ![Lock and render](docs/assets/readme/ui-lock-render.jpg) | ![Render settings](docs/assets/readme/ui-render-settings.jpg) |
| Lock a version, make the control passes per shot, then **pick a look** from 4 one-frame drafts before paying for video. | Choose a backend and tier, render, score the take, and upscale it to 4K from the render card. |

A coding agent can drive the same flow through the MCP server: see [the next section](#4-control-it-from-a-coding-agent-mcp).

## 4. Control it from a coding agent (MCP)

Director Engine includes an **MCP server**, so a coding agent (Claude Code, Cursor, Codex or any other MCP client) can direct a film the same way you do in the app. You can say "make a 3-shot night chase, lock it, render shot 2 as a draft and upscale it to 4K", and the agent does it step by step.

The agent doesn't click the web page. Every tool calls the same REST API the website uses, so the agent works on the same projects, versions, locks and renders you see in the editor, and every change it makes is a normal, revertible version.

```mermaid
flowchart LR
    A["Coding agent<br/>(Claude Code, Cursor, …)"] -- "MCP over stdio<br/>30 tools" --> B["MCP server<br/>backend/app/mcp"]
    B -- "REST + API key<br/>localhost:8000/api/v1" --> C["Director Engine API"]
    D["Web app<br/>localhost:5173"] -- "same REST API" --> C
    C --> E["Scenes · versions · locks<br/>(SQLite + workspace/)"]
    C --> F["Jobs: Blender passes,<br/>video on Modal, scoring, upscale"]
```

**Setup.** `.mcp.json` in the repo root already registers the server, so an agent opened in this folder finds it on its own:

```json
{
  "mcpServers": {
    "director-engine": {
      "command": ".venv/bin/python",
      "args": ["-m", "app.mcp"],
      "env": {
        "PYTHONPATH": "backend",
        "DE_API_URL": "${DE_API_URL:-http://localhost:8000/api/v1}",
        "DE_API_KEY": "${DE_API_KEY:-}"
      }
    }
  }
}
```

1. Start the app with `make dev`, so the API is up on port 8000.
2. Open this folder in your coding agent and allow the `director-engine` server when it asks.
3. Ask it something like "list the backends, then make a scene of a rainy neon street and render shot 1 with the free backend".

To point an agent at a deployed server instead, set `DE_API_URL` and `DE_API_KEY` in its environment. The key is sent as `Authorization: Bearer`.

**The 30 tools**

| Group | Tools |
|---|---|
| Projects and scenes | `list_projects` · `get_project` · `generate_scene` · `get_scene` · `validate_scene` · `health` |
| Editing (each edit is a new version) | `chat_edit` · `patch_scene` · `apply_camera_preset` · `list_versions` · `revert_scene` |
| Lock and control passes | `lock_scene` · `render_passes` · `export_camera` |
| Video | `list_backends` · `render_shot` · `rerender_changed` · `list_renders` · `get_render` · `score_render` |
| Sequences and delivery | `stitch_sequence` · `get_sequence` · `list_upscalers` · `upscale_render` · `get_provenance` |
| Jobs | `get_job` · `list_jobs` · `wait_job` · `cancel_job` · `retry_job` |

**A typical run**

```mermaid
sequenceDiagram
    participant Agent as Coding agent
    participant DE as Director Engine
    Agent->>DE: generate_scene("a rainy neon street, 3 shots")
    DE-->>Agent: project + scene v1
    Agent->>DE: chat_edit("make the car red, slower dolly")
    DE-->>Agent: scene v2
    Agent->>DE: lock_scene(v2) then render_passes
    Agent->>DE: render_shot(shot 1, backend, tier draft)
    DE-->>Agent: job id
    Agent->>DE: wait_job(job)
    DE-->>Agent: render
    Agent->>DE: score_render(render)
    DE-->>Agent: Camera Lock Score (below 70 = reject)
    Agent->>DE: upscale_render(render, 2160p)
```

**Cost safety.** `list_backends` and `list_upscalers` mark each entry `simulated: true` (free, runs on your machine) or not (a real GPU on Modal, which costs money). Tell your agent to check this and ask you before any GPU render. Edits never overwrite: `revert_scene` goes back to any earlier version, and locks never change.

## 5. Research log: what we tried and what happened

Every GPU run below was measured on a Modal H100. Costs come from billed GPU-seconds. All the GPU work in this log cost about **$10.4**.

### Scoreboard

| # | Experiment | Outcome | Cost |
|---|---|---|---|
| E1 | First full render, control at 1.0 | ❌ dark, flat, worse than a plain prompt | $4.24 (4 shots) |
| E2 | A/B: plain prompt vs control 0.5 + rich prompt | ✅ **thesis holds**: camera and layout kept, near plain-prompt beauty | $2.35 |
| E3 | Long shots by chaining clips (seg-1) | ❌ visible jump at the join, colour drifts darker | $0.35 |
| E4 | 10 vs 20 denoising steps | ❌ 10 steps melts the picture; ✅ 20 is sharp | $0.74 |
| E5 | Look as style reference + first-frame check | ✅ colour holds; ❌ invented objects stay | $0.47 |
| E6 | A camera-only model (no depth) | ✅ sharpest and most stable; ❌ the camera barely moved | $0.32 (+$0.14 lost) |
| E7 | 4-step distillation (speed) | ✅ ~10× cheaper and brighter; ❌ less realistic, follows the prompt less | $0.12 (+$0.05 lost) |

```mermaid
flowchart LR
    E1["E1 · control 1.0<br/>grey and flat"] --> C1["sky sent as<br/>'far, black'"] --> Q2a["Q2 · neutral sky,<br/>softer depth"]
    E1 --> C2["control strong<br/>at every step"] --> Q2b["Q2 · strong early,<br/>loose late"]
    E1 --> C3["object-list prompt,<br/>no light source"] --> Q1["Q1 · palette, key light,<br/>LLM shot prompts"]
    E2["E2 · 0.5 + rich prompt<br/>works"] --> Q1
    E3["E3 · seam at<br/>the clip join"] --> S2["seg-2 · overlap,<br/>keep 5, cross-fade 4"]
    E4["E4 · 10 steps<br/>melts"] --> SF["step floor:<br/>at least 20 steps"]
    E5["E5 · drafts invent<br/>objects"] --> FF["first-frame check<br/>+ fix the test scene"]
    E6["E6 · camera-only<br/>barely moves"] --> P["parked;<br/>keep depth control"]
    E7["E7 · 4 steps: fast,<br/>less faithful"] --> T["4-step drafts,<br/>20-step finals"]
```

### E1: the first full render (control 1.0)

![E1 first render](docs/assets/readme/e1-first-render.jpg)
<sub>"The Last Planet", 4 shots × 2 frames, depth control at 1.0, 720p, 20 steps.</sub>

The camera moves and the layout were kept exactly, but the result looked worse than typing the prompt straight into the model: cool grey, no light source, a black Assembly. We traced it to four system causes, not to the scene:

1. **The sky was sent as depth 0.** The model read it as "far, empty, black".
2. **Control ran at full strength on every pixel, at every step.** The model could only colour in the grey shapes.
3. **The prompt was an inventory list** ("planet, ring, moon, ship…") with no light, palette or mood.
4. **The planner never placed a visible light source** or glowing materials.

![control passes](docs/assets/readme/control-passes.jpg)
<sub>A clay pass and a depth pass from a test scene. In the depth map, near is white and the sky is pure black: that's cause 1.</sub>

### E2: the A/B that proved the idea

Same shot, same seed: a plain prompt, against depth control at 0.5 with a rich, picture-like prompt (the image at the top of this page).
- **The plain prompt** is gorgeous, but its camera stays almost still, and the composition is the model's own.
- **Control 0.5** keeps the planned descent and the placement of the moon, the Assembly and the ring planet, with most of the plain prompt's light and colour.

This set the direction for everything after it. The fixes became the quality plan:

| Change | Why |
|---|---|
| **Q1** Palette, key light, glowing materials in the scene format; Gemini writes one picture-like prompt per shot when the scene is locked | Cause 3 and cause 4 |
| **Q2** Control profiles (chart below), sky as neutral grey, softened depth edges | Cause 1 and cause 2 |
| **Q3** Backdrop layer (planets up to 10,000 km), scatter groups (up to 5,000 instances), higher limits | Scenes like a planet with a ring don't fit in ±1 km |
| **Q4** Moving objects with their own keyframes | "A shuttle flies past" |
| **Q5** Shots longer than the model's 81 frames | Real scenes are longer than 5 s |
| **Q6** Pick the look first: 4 one-frame drafts (~$0.10 for all four), then render from the chosen one | Don't pay for video to discover you dislike the colours |
| **Q7** A fixed test set of 8 different prompts | Stop judging the system on one clip |

![control schedule](docs/assets/readme/chart-control-schedule.svg)

<sub>Diffusion decides the layout in its early steps and the texture in the late ones. So control is strong at first and loosened later. "strict" is what E1 used.</sub>

### E3: long shots, the seam

The model makes at most 81 frames (5 s at 16 fps). Longer shots are rendered as clips that hand over to each other. Our first version (seg-1) started each clip from the last frame of the previous one. That gave a visible jump at the join: a frame-to-frame change of 13.5 at the join, against a median of 0.6. The colour also drifted darker over each clip. The fix, seg-2, overlaps the clips:

![long shots](docs/assets/readme/chart-long-shots.svg)

With seg-2 the join was smooth and the colour held across it. Kept frames and the look image are fed at full strength while the rest of the control follows the schedule.

### E4: too few steps melts the picture

![10 vs 20 steps](docs/assets/readme/e4-10-vs-20-steps.jpg)
<sub>Top: 10 steps. Bottom: 20 steps. Same scene, seed and control, at frames 0, 14, 28, 42, 56 and 70.</sub>

To save money we tested at 10 steps, and that was a mistake. The undistilled model can't converge in 10 steps, and the picture dissolves within a second. At 20 steps it's sharp. The renderer now refuses fewer than 20 steps without a distillation LoRA (the "step floor").

The bottom row shows a second failure: **frame 0 → 1 is a hard cut** (a frame change of 38.7). The first frame came from a look draft that drew a car the camera can't see yet, so the model dropped it at once.

### E5: a style reference and the first-frame check

![style reference](docs/assets/readme/e5-style-reference.jpg)
<sub>Top: style reference off. Bottom: on, with the first-frame check. 5 s at 20 steps.</sub>

Feeding the picked look as a style reference kept the colour steady: brightness 157 → 151–156, against a drift to 130 without it. The cut at frame 0 → 1 dropped from 38.7 to 6.8. But two failures remained:
- **The negative prompt didn't remove the invented car.** We list objects that are hidden at frame 0 in the negative prompt, but when the positive prompt names an object, the model draws it anyway.
- **The close car smeared.** The real cause was **our test scene**: the car started underneath the camera. That's a scene the method was never going to render well. We had been tuning against a broken test.

![look drafts](docs/assets/readme/look-drafts.jpg)
<sub>Four look drafts (one frame each, 480p, about $0.004 each when the GPU is warm). You pick one and the shot starts from it.</sub>

### E6: a camera-only model

We tried a model that takes only the camera path, with no depth: **Wan2.2-Fun-A14B-Control-Camera**. It starts from the picked look and follows a list of camera poses.

![camera only](docs/assets/readme/e6-camera-only.jpg)
<sub>Rows: our layout (clay), E5's depth-controlled clip, the camera-only clip. Frames 0, 20, 40, 60 and 80.</sub>

![camera follow](docs/assets/readme/chart-camera-follow.svg)

The picture was the best we had: sharp to the last frame (Laplacian variance 219 → 244, against 268 → 205 for depth control), no smear, steady colour. **But the camera barely moved.** We sent the move as 0.27 "units", while the model's own example paths use 1.5–3. We wrote a ×10 calibration, but its test was cancelled by a timeout bug (see the lessons). We then **parked** this model: the depth-controlled moon shot already showed what we wanted, and chasing a new model was a detour.

### E7: 4-step distillation for speed

![speed-up](docs/assets/readme/e7-speedup.jpg)
<sub>Top: 720p, 20 steps, guidance 3.5 ($1.16). Bottom: 480p, 4 steps, the lightx2v distillation LoRA, no guidance ($0.12). Same prompt, seed and control 0.5.</sub>

![cost per shot](docs/assets/readme/chart-cost-per-shot.svg)

- **Speed:** 99 GPU-seconds against 976, and 66 s of the 99 was loading the model. A warm 480p shot is roughly $0.04.
- **The same shot:** the layout and the descent are unchanged, and the colour is brighter.
- **The price:** it's less photographic, and it follows the prompt less closely. The moon became a tiled sphere and the spaceships are missing. Without guidance, the prompt has less pull and the negative prompt does nothing.

**Decision:** 4 steps for drafts and iteration, 20 steps with guidance for the final shot.

## 6. What we learned

**About the method**
1. **Depth control works, if it's gentle.** 0.5 keeps the camera and layout. 1.0 kills the look; 0 loses the camera.
2. **Control matters most early.** The first steps fix the composition and the late ones the texture, so control strength should follow the step, not stay constant.
3. **What you send as "unknown" matters.** Black sky in a depth map reads as "empty space", so unknown areas are sent as neutral grey.
4. **The prompt is half the result.** A picture-like prompt (light source, palette, lens, mood) beat an object list by more than any control setting did.
5. **Negative prompts don't remove what the positive prompt names.** Describe only what the first frame shows.
6. **Clip joins need overlap, not a single hand-off frame.** Five kept frames plus a cross-fade removed the seam.
7. **Distillation is a trade, not free speed.** It's about 10× cheaper but less faithful, so it suits drafts.
8. **Other control models bring other conventions.** Camera-only models want poses in their own units, so check against the model's own examples before spending GPU time.

**About doing research on a budget**
1. **Never judge on one clip, and check the test scene first.** A car starting under the camera produced failures we first blamed on the method. That's why there's now a fixed 8-prompt test set.
2. **Don't save money by making the test meaningless.** The 10-step runs were cheaper and told us nothing.
3. **Before every GPU run, write down the goal, the cost, what it proves and the stop rule.**
4. **Read the library source before paying for a run.** That caught a missing `torchvision` in the camera worker's image, a LoRA pointed at a repo with no weights in it, and a diffusers converter bug, all before or within a minute of GPU time.
5. **Timeouts must not count queue time.** A 9-minute wait for an H100 made our wall-clock limit cancel a healthy render. GPU time is now capped by Modal itself, with a separate allowance for queueing.

## 7. Where it stands

| Part | State |
|---|---|
| Text → scene, editor, chat edits, validator, versions | ✅ works (852 backend tests, 140 frontend tests) |
| Blender control passes | ✅ works |
| Wan 2.1 VACE depth control on Modal: drafts (4 steps) and finals (20 steps) | ✅ run on a GPU |
| Long shots (seg-2), look drafts, style reference, first-frame check | ✅ run on a GPU |
| Camera Lock Score | ⚠️ built and tested locally; its depth model is not deployed yet, so **no GPU render has been scored** |
| 4K upscale (SeedVR2 / FlashVSR) | ⚠️ built; runs as a local resize until the GPU app is deployed |
| 8-prompt benchmark on a GPU | ⏳ not run yet (about $3–4) |
| Camera-only backend | ⏸️ parked |
| Payments, accounts, legal review (docs/09 §5) | ⏳ scaffolding only |

**Next:**
- Run the 8-prompt benchmark at the balanced profile, next to plain-prompt baselines.
- Deploy the scorer, and score every take.
- Test a middle speed setting: the LoRA at partial strength with 8 steps and light guidance.
- Rewrite draft prompts to describe only frame 0.
- Warn when an object starts under or behind the camera.

## 8. Run it

**Requirements**
- macOS or Linux, Python 3.12 + [uv](https://docs.astral.sh/uv/), Node.js 22 LTS
- Blender 5.2 LTS for the control passes (`brew install --cask blender@lts` on macOS, or set `DE_BLENDER_BIN`)
- No local GPU. Video renders on Modal; without it, the free `fake_local` backend stands in.

```bash
make setup
```
```bash
cp .env.example .env
```
```bash
make dev
```
Open http://localhost:5173. The API is on http://localhost:8000 (OpenAPI at `/api/v1/docs`).

**Settings in `.env`:**
- **LLM provider:** the default is the offline, deterministic **mock**. Set `DE_LLM_PROVIDER` and its key for a real model (Gemini was used here). Keys live only in `.env`, which git ignores.
- **Real video:** set `DE_VIDEO_EXECUTOR=modal`, after `modal token new` and `modal deploy backend/gpu/video_app.py` (see [`backend/gpu/README.md`](backend/gpu/README.md)). `DE_WAN_BASE=wan21` is the default and matches the weights we use.

**Tests and checks**
```bash
make test
```
```bash
make lint
```
```bash
cd backend && ../.venv/bin/python -m pytest -q -m blender
```
```bash
cd backend && ../.venv/bin/python scripts/run_benchmark.py
```
The benchmark runs the 8 test prompts on the free local renderer by default; `--gpu` prints the cost and needs `--yes`.

## 9. Repository layout

| Path | What |
|---|---|
| `backend/app/schemas` | Scene graph, patch and report models: the single source of truth (Pydantic v2 → JSON Schema → TS types) |
| `backend/app/scene`, `validate`, `llm` | Planner, chat editor, camera presets, patch engine, backdrops, scatter, motion, validator, LLM gateway and prompts |
| `backend/app/blender` | Deterministic bpy compiler and pass renderer |
| `backend/app/video` | Control packs and schedules, segments (seg-2), first-frame check, camera poses, backends (Wan VACE, Wan Fun Camera, LTX, fake) |
| `backend/app/scoring`, `media` | Camera Lock Score; MP4, side-by-side, provenance |
| `backend/app/api`, `jobs`, `store`, `mcp` | REST + WebSocket API, job runner, SQLite + files (`workspace/`), MCP server |
| `backend/gpu` | Modal GPU apps: video, upscale, scoring, assets, training |
| `backend/eval/benchmark` | The 8-prompt test set |
| `frontend/` | React + three.js (R3F) editor |
| `assets_library/` | 117 original procedural CC0 low-poly assets |
| `docs/` | Vision, requirements, architecture, scene spec, API, phase plan, metrics, licensing, risks; [`docs/research/`](docs/research/) for experiment notes |

## 10. Models and licences

**This project's code** is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). You may use, change and share it for **non-commercial purposes only**: personal study, research, hobby projects, and use by schools, charities, public research and government bodies. **Commercial use is not allowed** without a separate licence; contact [@venkatbayanaboina](https://github.com/venkatbayanaboina) to ask for one. The models below have their own licences, and the procedural assets in `assets_library/` are CC0.

| Model | Used for | Licence | Status |
|---|---|---|---|
| Wan 2.1 VACE 14B (diffusers) | depth-controlled video | Apache-2.0 | in use |
| lightx2v Wan2.1 T2V 14B 4-step LoRA | fast drafts | Apache-2.0 | in use |
| Wan2.2-Fun-A14B-Control-Camera + VideoX-Fun | camera-only video | Apache-2.0 | parked |
| Depth Anything V2 Small | Camera Lock Score | Apache-2.0 | built, not deployed |
| Blender | control passes (external tool) | GPL (not linked) | in use |

The full register and the open legal questions are in [`docs/09-licensing-and-compliance.md`](docs/09-licensing-and-compliance.md). Generated videos carry C2PA content credentials and an invisible watermark.
