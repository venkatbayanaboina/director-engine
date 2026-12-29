# Director Engine

Text → structured 3D scene → controllable, camera-accurate AI video.

You describe a shot. Director Engine builds an editable 3D blockout with a camera move. You adjust it with gizmos or chat, then lock it. Blender renders control passes (depth, normals, edges, clay) from the exact camera. A depth-conditioned video model renders the shot, and the **Camera Lock Score** checks that the video kept the camera you designed.

The plan, requirements and design live in [`docs/`](docs/README.md). Gate reports per phase are in [`docs/phase-reports/`](docs/phase-reports/).

## Requirements
- macOS or Linux, Python 3.12 + [uv](https://docs.astral.sh/uv/), Node.js 22 LTS
- Blender 5.2 LTS for control passes (`brew install --cask blender@lts` on macOS; or set `DE_BLENDER_BIN`)
- No GPU needed locally. Video generation runs on Modal; until it is configured, the `fake_local` backend stands in.

## Run it
```bash
make setup
```
```bash
cp .env.example .env
```
```bash
make dev
```
Open http://localhost:5173. The API is on http://localhost:8000 (`/api/v1/docs` for OpenAPI).

To serve the built UI from the API alone:
```bash
cd frontend && npm run build
```
```bash
cd backend && ../.venv/bin/uvicorn app.main:app --port 8000
```
Then open http://localhost:8000.

By default the LLM provider is the offline, deterministic **mock** (ADR-015). To use a hosted model, set `DE_LLM_PROVIDER` and the matching key in `.env` (see `.env.example`). Keys live only in `.env`, which git ignores.

Video backends render at up to about 720p. To deliver 1080p, 1440p or 4K, use **Upscale** on a render card, or turn on "upscale after render" under Advanced (ADR-018). This runs after Camera Lock scoring and keeps the scored take. Until Modal is configured, the SeedVR2 and FlashVSR upscalers are simulated with a local Lanczos resize, labelled `simulated`.

## Test and check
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
make licenses
```
```bash
make eval-ev1
```
```bash
make eval-ev2
```
Eval reports are written to `eval/reports/`.

## Layout
| Path | What |
|---|---|
| `backend/app/schemas` | Scene graph, patch and report models: the single source of truth (Pydantic v2 → JSON Schema → TS types) |
| `backend/app/scene`, `validate`, `llm` | Planner, chat editor, camera presets, patch engine, hashing, validator V1–V9, LLM gateway |
| `backend/app/blender` | Deterministic bpy compiler + pass renderer (depth, normal, edge, clay) |
| `backend/app/video`, `scoring`, `media` | Video backends (Wan 2.2 VACE, LTX 0.9.8, fake), Camera Lock Score, MP4/side-by-side |
| `backend/app/api`, `jobs`, `store` | REST + WebSocket API, job runner, SQLite + filesystem store (`workspace/`) |
| `backend/gpu` | Modal GPU apps (deployed only when configured) |
| `frontend/` | React + three.js (R3F) editor: viewer, gizmos, timeline, chat, lock & render, gallery |
| `assets_library/` | 117 original procedural CC0 low-poly assets (ADR-016) |
| `eval/` | EV-1/EV-2/EV-3 sets and scorer |
| `licenses/` | License register, allow-list and scanner inputs |
| `training/` | Own-model data generator, fine-tuning scripts, model registry (P7) |
