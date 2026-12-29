# Director Engine: Text → Editable 3D World → Controlled Video
> **A complete architectural blueprint, deep technical Q&A, local/cloud setup guide, and step-by-step execution plan.**

---

## 1. Executive Vision
**The Problem:** Current text-to-video models (e.g., Sora, Runway, Kling, Wan, LTX-Video) produce photorealistic pixels but lack **true 3D consistency, deterministic camera control, and editability**. Objects morph, rooms change shape mid-pan, and creators waste huge GPU compute re-rolling prompts. Meanwhile, 3D software (Blender, Unreal) offers total control but takes hours/days to block out scenes manually.

**The Solution:** A two-stage **"Pre-Vis First, Render Once"** engine:
1. **Phase 1 (Fast & Editable):** Natural language prompt → LLM generates a **JSON Scene Graph** → renders an instant **3D blockout world** in a browser (`Three.js` / WebGL) with live camera movement. Users edit objects, lighting, and camera keyframes via **drag-and-drop OR chat-to-edit**.
2. **Phase 2 (Locked & Cinematic):** Approved 3D scene exports frame-accurate **Depth, Normal, Canny/Edge, and Clay** control passes via headless **Blender (`bpy`)** → feeds them into a **depth-conditioned video diffusion model** (`LTX-Video` / `Wan 2.2`) to synthesize photorealistic lighting, rain, textures, and motion *locked* to the 3D geometry.

---

## 2. Deep Technical Q&A (Challenging Every Assumption)

### Q1: Why not just generate a video directly from text?
* **Answer:** Direct text-to-video conflates *spatial planning*, *camera choreography*, and *pixel rendering* into a single stochastic forward pass. Separating them means users iterate in **< 2 seconds** on cheap 3D drafts instead of waiting **60–180 seconds** per failed video generation. Once approved, the expensive video pass only runs **once**.

### Q2: Why use a JSON Scene Graph instead of letting the LLM write raw Blender Python (`bpy`) directly?
* **Answer:** Raw `bpy` scripts are brittle, hard to validate, and difficult for a browser frontend to edit interactively. A strict **Pydantic-validated JSON Scene Graph** acts as the single source of truth:
  * The **Three.js frontend** renders it instantaneously in the browser.
  * The **Collision/Physics validator** checks bounding boxes before rendering.
  * A deterministic **Compiler (`scene_to_bpy.py`)** converts the JSON into bug-free headless Blender Python for exporting passes.
  * **Chat-to-edit** only emits lightweight JSON diffs/patches rather than rewriting an entire Python file.

### Q3: Where does the "3D World" geometry come from in Phase 1 vs. Phase 2?
* **Answer:**
  * **Phase 1 (Instant Blockout < 3s):** Start with smart primitives (extruded boxes, planes, cylinders, modular room shells) + a local tagged library of low-poly `.glb` assets. This guarantees instant feedback.
  * **Phase 2 (Hero Assets):** For key objects mentioned in the prompt (e.g., *"vintage neon sign"*, *"cyberpunk sedan"*), asynchronously generate `.glb` meshes using **TripoSR** (~1s draft) or **TRELLIS.2** (high-res PBR, ~20s on 24GB GPU) / **Hunyuan3D**, then swap them into the same bounding box.

### Q4: How do we prevent objects from floating, clipping, or blocking the camera?
* **Answer:** Build a deterministic **Spatial Constraint & Physics Gate** in Python (`trimesh` / `numpy`) right after the LLM outputs the JSON:
  1. **Ground-snap:** Every grounded object gets `z_min = floor_z` (unless tagged `is_hanging` or `is_flying`).
  2. **AABB Collision Check:** Compute axis-aligned bounding boxes; if two solid objects overlap beyond a threshold, push them apart along the minimum penetration axis.
  3. **Camera Line-of-Sight Check:** Cast a ray from camera keyframes to the `focus_target`; if occluded by a wall/pillar, automatically elevate or offset the camera.

### Q5: How do we keep the Phase 2 AI video locked to the 3D camera path with zero morphing?
* **Answer:** By conditioning an open-source video diffusion model (**LTX-Video** or **Wan 2.2**) on **multi-channel control passes** rendered from Blender:
  * **Depth Map (16-bit grayscale):** Locks exact perspective and object distance.
  * **Canny / Lineart / Normal Map:** Locks silhouettes and hard architectural edges.
  * **Clay / Low-Sample Albedo Pass:** Gives rough lighting direction and shadow placement.
  * *(Optional V2):* Feed the first frame as an **Image-to-Video (I2V)** anchor synthesized by Flux/SDXL with ControlNet so texture style stays 100% consistent across frames.

### Q6: What custom AI models do WE actually train (so we aren't just an API wrapper)?
* **Answer:** Focus on **two high-leverage models** where automated geometric rewards give you an unfair moat:
  1. **Scene-Director LLM (Fine-Tuned 3B–7B Model):** Fine-tune `Qwen2.5-Coder` / `Qwen3` (QLoRA) on `(Prompt / Edit Command, Current JSON) → Valid Scene Graph JSON + Camera Keyframes`. Score with an automated reward: *JSON schema validity + zero collisions + camera framing score (rule of thirds / unoccluded target)*.
  2. **3D-Pass-to-Video Consistency LoRA (Later Stage):** Train a lightweight LoRA/ControlNet adapter on top of `LTX-Video` using paired `(Blender depth/normal pass, photorealistic render)` data so the model obeys depth edges far tighter than stock models.

### Q7: Can this run on consumer or low-cost GPU hardware?
* **Answer:** **Yes**, by decoupling the stack:
  * **Laptop / Dev Machine (No heavy GPU needed):** Runs FastAPI backend, Three.js frontend, Blender headless (CPU works fine for depth/normal passes on simple blockouts), and calls either a local 3B LLM or API.
  * **Single 12GB–24GB GPU (or Cloud Serverless GPU like RunPod / Modal / Kaggle T4/L4):** Runs **LTX-Video** (~12GB VRAM) + **TripoSR** (~4–6GB VRAM) or **TRELLIS.2** (24GB VRAM).

### Q8: How do we handle long videos (> 5 seconds) without losing continuity?
* **Answer:** **Shot-based timeline architecture.** Treat a video as a list of 3–5 second *shots* inside the same 3D world. Because the 3D scene is persistent, Shot 2 starts with the exact same lighting, assets, and world coordinates as Shot 1—just a new camera rig. Use the last generated frame of Shot 1 (or a consistent reference keyframe) to seed Shot 2.

### Q9: What if a user edits just ONE object in Phase 2?
* **Answer:** **Cache everything by node hash.** If only the car's position changes:
  * Do **not** regenerate the building or street `.glb` assets.
  * Re-render only the lightweight Blender control passes (takes seconds).
  * Re-run only the affected shot's video pass (or use masked inpainting in future versions).

### Q10: What is the biggest technical risk that could kill the MVP?
* **Answer:** **Scope creep into building a full Blender clone in the browser.** Keep the browser editor minimal: drag/translate/rotate/scale selected object, edit camera path presets (`orbit`, `dolly_in`, `pan`, `flythrough`), and a chat box for natural-language edits. Everything else stays automatic.

---

## 3. System Architecture

```text
[User Prompt / Chat Edit]
          │
          ▼
┌───────────────────────────────┐
│  1. Scene-Director LLM        │  (Outputs strict JSON Scene Graph or Patch)
└───────────────┬───────────────┘
                ▼
┌───────────────────────────────┐
│  2. Spatial Validator         │  (Ground-snap, AABB collision fix, LOS raycast)
└───────────────┬───────────────┘
                │
       ┌────────┴────────┐
       ▼                 ▼
┌──────────────┐  ┌─────────────────────────┐
│ Three.js     │  │ 3. Asset Pipeline       │
│ Browser      │  │ Primitives / Library    │
│ Live Editor  │  │ + TripoSR / TRELLIS.2   │
│ (Phase 1)    │  └────────────┬────────────┘
└──────┬───────┘               │
       │  [Approve & Lock]     ▼
       └──────────────► ┌──────────────────────────┐
                        │ 4. Headless Blender (bpy)│
                        │ Exports: Depth, Normal,  │
                        │ Clay & Camera Metadata   │
                        └────────────┬─────────────┘
                                     ▼
                        ┌──────────────────────────┐
                        │ 5. Video Diffusion Node  │
                        │ LTX-Video / Wan 2.2      │
                        │ (Depth/Canny Conditioned)│
                        └────────────┬─────────────┘
                                     ▼
                        [Final Photorealistic MP4 + .GLB Export]
```

---

## 4. Recommended Tech Stack (100% Open-Source Friendly)

| Layer | Recommended Tool / Model | Why |
| :--- | :--- | :--- |
| **Scene Schema & Backend** | Python 3.11+, FastAPI, Pydantic | Strict JSON validation, fast async orchestration |
| **Frontend 3D Editor** | React / Next.js + Three.js (`@react-three/fiber`) | Zero-install interactive 3D preview & gizmo editing |
| **Scene-Director LLM** | `Qwen2.5-Coder-7B-Instruct` (or `Qwen3` small) | Best structured JSON / spatial reasoning per GB of VRAM |
| **Spatial Verification** | `trimesh`, `numpy` | Lightweight collision checks & raycasting |
| **3D Asset Generation** | **TripoSR** (fast drafts), **TRELLIS.2** (hero PBR) | MIT/open-weight, outputs clean `.glb` |
| **3D Rendering & Passes** | **Blender 4.x (`bpy` headless CLI)** | Industry-standard depth/normal/clay pass exporter |
| **Video Diffusion** | **LTX-Video** (MVP, 12GB VRAM) → **Wan 2.2** (HQ) | Fast inference, strong ComfyUI / diffusers support |
| **Workflow Runner** | ComfyUI API or Hugging Face `diffusers` | Easy swapping of ControlNet/depth weights |

---

## 5. Project Directory Structure

```text
director-engine/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI server & WebSocket endpoints
│   │   ├── schemas/
│   │   │   └── scene.py         # Pydantic Scene Graph (Objects, Lights, Camera)
│   │   ├── llm/
│   │   │   ├── planner.py       # Prompt -> Scene Graph JSON
│   │   │   └── editor.py        # Chat edit -> JSON patch diff
│   │   ├── physics/
│   │   │   └── validator.py     # Ground-snap, AABB collision & LOS fixes
│   │   ├── blender/
│   │   │   ├── compile_bpy.py   # JSON -> Headless Blender script
│   │   │   └── render_passes.py # Exports depth, normal, clay PNG sequences
│   │   ├── assets/
│   │   │   └── generator.py     # Local primitive builder + TripoSR/TRELLIS hook
│   │   └── video/
│   │       └── render_video.py  # Calls LTX-Video / ComfyUI workflow API
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Viewport3D.tsx   # Three.js / R3F live editable scene
│   │   │   ├── CameraBar.tsx    # Play/pause camera path & shot presets
│   │   │   └── ChatEditor.tsx   # Prompt input + iterative edit chat
│   └── package.json
├── training/                    # Phase 3: Custom Model Fine-Tuning
│   ├── dataset_gen.py           # Synthetic (Prompt -> Valid Scene JSON) generator
│   ├── eval_spatial.py          # Automated schema/collision/framing scorer
│   └── train_qlora.py           # QLoRA fine-tuning script for Scene-Director LLM
└── workspace/                   # Cached .glb assets, depth frames, output MP4s
```

---

## 6. Environment Setup Procedure

### Step 1: System Dependencies
* **Python 3.11+**, **Node.js 20+**, **Git**, and **FFmpeg** (for stitching frames to MP4).
* **Blender 4.2+ (headless):** Install via system package manager or official archive and verify `blender --background --version`.

### Step 2: Python Virtual Environment (Backend)
```bash
mkdir -p director-engine/backend && cd director-engine
python3 -m venv .venv
source .venv/bin/activate

pip install fastapi uvicorn pydantic trimesh numpy pillow httpx python-dotenv
```

### Step 3: Scene Graph Core Schema (`backend/app/schemas/scene.py`)
Define a minimal, strict contract before writing any UI or LLM code:
* `SceneObject`: `id`, `name`, `category`, `asset_type` (`primitive` | `glb`), `position [x,y,z]`, `rotation [x,y,z]`, `scale [x,y,z]`, `grounded: bool`.
* `CameraKeyframe`: `frame: int`, `position [x,y,z]`, `look_at [x,y,z]`, `focal_length: float`.
* `LightNode`: `type` (`sun` | `point` | `area`), `color`, `intensity`, `position`.
* `SceneGraph`: `scene_id`, `prompt`, `style`, `fps`, `duration_sec`, `objects[]`, `lights[]`, `camera_keyframes[]`.

---

## 7. Step-by-Step Build Roadmap (4-Week Plan)

### Week 1 — Text → Editable 3D Blockout (No Video Yet)
* [ ] Finalize Pydantic `SceneGraph` schema.
* [ ] Build `planner.py` using structured JSON output from an LLM.
* [ ] Build `validator.py` (ground-snap + bounding-box separation).
* [ ] Build a minimal **Three.js** viewport that loads the JSON, renders colored labeled boxes/meshes, and plays the camera path smoothly.
* [ ] **Milestone:** Type *"a rainy neon alley with a car and two streetlamps"* → see an instant 3D camera flythrough in the browser.

### Week 2 — Edit Loop + Headless Blender Pass Exporter
* [ ] Add object selection + move/rotate/scale gizmos in Three.js.
* [ ] Add `editor.py` so typing *"move the car left and zoom in faster"* patches only the changed JSON nodes.
* [ ] Write `compile_bpy.py` to load the exact same JSON in headless Blender and export:
  * `depth_%04d.png`
  * `normal_%04d.png`
  * `clay_%04d.png`
* [ ] **Milestone:** Click **"Lock & Export Passes"** → receive clean, aligned PNG sequences + an MP4 preview of the depth/clay camera move.

### Week 3 — Controlled Video Generation Bridge
* [ ] Set up **LTX-Video** (local 12GB+ GPU or cloud serverless endpoint via ComfyUI/diffusers).
* [ ] Wire Blender's exported `depth` + `clay` pass + user prompt into `render_video.py`.
* [ ] Add FFmpeg stitching to return the final side-by-side demo video (**Left: 3D Blockout | Right: Photorealistic AI Video**).
* [ ] **Milestone:** End-to-end working MVP with your first viral split-screen demo.

### Week 4 — Real 3D Assets & Custom Model Training
* [ ] Plug in **TripoSR** or **TRELLIS.2** to replace key placeholder primitives with real `.glb` meshes.
* [ ] Generate **1,000+ synthetic training pairs** `(prompt, current_json, edit_command) -> valid_scene_json` filtered strictly by `validator.py`.
* [ ] Fine-tune a small **Scene-Director LLM** (`Qwen2.5-Coder-3B/7B` with QLoRA) and benchmark:
  * JSON validity rate (%)
  * Zero-collision pass rate (%)
  * Average latency vs. large cloud APIs.

---

## 8. Key Metrics to Track (Your Startup Moat)
* **Time-to-First-Blockout (TTFB):** Target `< 3 seconds` from text prompt to interactive 3D preview.
* **Spatial Validity Rate:** % of generated scenes passing ground-snap + zero-collision + unoccluded camera checks on the first try.
* **Edit Latency:** Target `< 1.5 seconds` for chat-to-edit JSON patching.
* **Camera Lock Score:** Measure optical flow / depth-edge alignment error between Blender's exported depth pass and the final generated video.