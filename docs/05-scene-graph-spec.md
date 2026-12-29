# 05 — Scene Graph Specification (schema v1)

| | |
|---|---|
| **Version** | schema `1.0` (document 2026-12-28) |
| **Status** | Draft. Becomes normative when `backend/app/schemas/scene.py` implements it. |
| **Rule** | The Pydantic models are the implementation of this spec. JSON Schema and TypeScript types are generated from them (NFR-MNT-04). |

---

## 1. Purpose

The scene graph is the **single source of truth** for a scene (constraint C-01). The LLM writes it, the validator fixes it, the browser draws it, Blender compiles it, video prompts are built from it, and the scorer reads it back. This document fixes its structure, units and conventions so that every consumer interprets it identically.

## 2. Conventions

| Topic | Rule |
|---|---|
| **Handedness / up axis** | Right-handed, **+Y up**, matching glTF and three.js. The Blender compiler converts to Blender's +Z-up (`(x, y, z) → (x, -z, y)`). |
| **Forward** | Cameras look along their local **−Z** axis (glTF convention). |
| **Units** | Meters, degrees, seconds. Colors are sRGB hex strings `#RRGGBB`. |
| **Floor** | `environment.floor_y` (default `0.0`). "Grounded" means the bounding-box bottom = `floor_y`. |
| **Position** | An object's `position` is the **center of its bounding box** in world space (or parent space when `parent_id` is set). |
| **Rotation** | `rotation_deg = [x, y, z]`, applied **X first, then Y, then Z about the fixed parent axes**: R = Rz · Ry · Rx. Most objects only need Y (yaw). |
| **Scale** | Objects are defined by `dimensions` (width X, height Y, depth Z, in meters) at scale 1. `scale` is an extra multiplier, default `[1,1,1]`. |
| **Matrices** | Consumers must build the 4×4 world matrix from position, rotation and scale per this table and **set it directly** (three.js `matrix`/quaternion, Blender `matrix_world`). Never re-interpret Euler orders in a tool's own convention. |
| **IDs** | `^[a-z][a-z0-9_]{1,47}$`, unique across objects, lights and shots in a scene (e.g. `car_1`, `lamp_left`). IDs never change once created. |
| **Numbers** | Finite floats. Stored values are rounded to 4 decimals before hashing (§8). |

### 2.1 Camera conventions
- `focal_length_mm` on a **36 mm-wide sensor** (full-frame), horizontal sensor fit.
- Horizontal FOV = `2 · atan(36 / (2 · f))`. Vertical FOV (three.js `fov`) = `2 · atan((36 / aspect) / (2 · f))`, where `aspect = width / height`.
- Blender: `cam.sensor_fit = 'HORIZONTAL'`, `cam.sensor_width = 36`, `cam.lens = f`.
- Camera orientation comes from `position`, `look_at` and `roll_deg` (default 0, world up +Y). `look_at` must not equal `position`.

## 3. Top-level structure

```jsonc
{
  "schema_version": "1.0",
  "scene_id": "scn_01HZX…",          // server-assigned
  "title": "Rainy neon alley",
  "prompt": "a rainy neon alley with a car and two streetlamps",
  "style": { "look": "cinematic photoreal", "mood": "moody, wet reflections", "notes": "" },
  "environment": { … },               // §4.1
  "render": { "fps": 24, "resolution": [1280, 720] },
  "objects": [ … ],                   // §4.2, 1–200 items
  "lights":  [ … ],                   // §4.3, 0–16 items
  "shots":   [ … ]                    // §4.4, 1–12 items (P1: exactly 1)
}
```

## 4. Node types

### 4.1 Environment
| Field | Type | Default | Notes |
|---|---|---|---|
| `floor_y` | float | `0.0` | Ground height |
| `ground` | `{ "kind": "plane" \| "none", "size": [w, d], "color": hex, "material_hint": str }` | plane 50×50, `#808080` | |
| `sky` | `{ "kind": "color" \| "gradient", "top": hex, "bottom": hex }` | gradient | Browser preview only |
| `time_of_day` | `"dawn" \| "day" \| "golden_hour" \| "dusk" \| "night"` | `"day"` | Sets default lights + video prompt |
| `weather` | `"clear" \| "overcast" \| "rain" \| "snow" \| "fog"` | `"clear"` | **Not geometry.** Passed to the video prompt; fog may tint the preview |
| `bounds` | `[x, y, z]` half-extents | `[100, 100, 100]` | Validator clamp box (FR-VAL-04) |

### 4.2 Object
| Field | Type | Req | Notes |
|---|---|---|---|
| `id` | string | ✔ | See §2 |
| `name` | string | ✔ | Human label, e.g. "red sedan" |
| `category` | string | ✔ | Controlled vocabulary (§7), e.g. `vehicle.car`, `furniture.table`, `character.person`, `structure.wall` |
| `asset` | `{ "kind": "primitive", "shape": Shape }` or `{ "kind": "library" \| "generated" \| "upload", "asset_id": str }` | ✔ | `Shape` ∈ `box, plane, cylinder, sphere, cone, room_shell, stairs` |
| `shape_params` | object | — | Per shape, e.g. `room_shell: { "wall_thickness": 0.2, "openings": [...] }`, `stairs: { "steps": 12 }` |
| `position` | `[x, y, z]` | ✔ | Bounding-box center |
| `rotation_deg` | `[x, y, z]` | — | Default `[0, 0, 0]` |
| `dimensions` | `[w, h, d]` | ✔ | Meters; each 0.01–200 |
| `scale` | `[x, y, z]` | — | Default `[1, 1, 1]` |
| `color` | hex | — | Blockout color; default by category |
| `material_hint` | string | — | e.g. "wet asphalt", "chrome". Feeds the video prompt |
| `support` | `"grounded" \| "on_object" \| "hanging" \| "flying"` | — | Default `grounded`. `on_object` requires `supported_by` |
| `supported_by` | object id | — | The object it rests on (e.g. lamp on table) |
| `parent_id` | object id | — | Optional hierarchy; transform is relative to the parent |
| `solid` | bool | — | Default `true`. Non-solid objects (e.g. light beams, decals) skip overlap checks |
| `locked` | bool | — | Default `false` (FR-VAL-08) |
| `visible` | bool | — | Default `true` |
| `tags` | string[] | — | Free tags |
| `references` | `{ "image_ids": [str] }` | — | Identity/style references (P6, FR-VID-11) |

### 4.3 Light
| Field | Type | Req | Notes |
|---|---|---|---|
| `id` | string | ✔ | |
| `type` | `"sun" \| "point" \| "spot" \| "area"` | ✔ | |
| `color` | hex | — | Default `#ffffff` |
| `intensity` | float ≥ 0 | ✔ | Renderer-neutral scale. Per-renderer conversion is defined in the compilers (open issue OI-07) |
| `position` | `[x, y, z]` | point/spot/area | |
| `direction` | `[x, y, z]` | sun/spot | Unit vector the light travels along |
| `size` | `[w, h]` | area | Meters |
| `spot_angle_deg` | float | spot | 1–179 |
| `cast_shadows` | bool | — | Default `true` |
| `attached_to` | object id | — | e.g. a streetlamp's bulb |

### 4.4 Shot
| Field | Type | Req | Notes |
|---|---|---|---|
| `id` | string | ✔ | |
| `name` | string | — | |
| `order` | int | ✔ | Timeline order |
| `duration_s` | float | ✔ | 2–10 (FR-CAM-06) |
| `preset` | `"static" \| "orbit" \| "dolly_in" \| "dolly_out" \| "pan" \| "tilt" \| "truck" \| "crane" \| "flythrough" \| "custom"` | ✔ | `custom` = keyframes edited by hand |
| `preset_params` | object | — | e.g. orbit `{ "radius": 8, "degrees": 90, "height": 1.6 }` |
| `focus_target` | object id | ✔ | |
| `keyframes` | CameraKeyframe[] | ✔ | ≥ 2 (static: 2 identical), sorted by `t` |
| `shot_prompt` | string | — | Extra text for the video model, e.g. "rain streaks, neon reflections" |

**CameraKeyframe**
| Field | Type | Notes |
|---|---|---|
| `t` | float | Seconds from shot start, 0 ≤ t ≤ duration. First = 0, last = duration |
| `position` | `[x, y, z]` | |
| `look_at` | `[x, y, z]` | |
| `focal_length_mm` | float | 10–300 |
| `roll_deg` | float | Default 0 |
| `interp` | `"linear" \| "ease_in_out"` | Interpolation **to the next** keyframe. Default `ease_in_out` |

**Sampling rule:** the camera module samples frame `i` at `t = i / fps`. Position and look_at are interpolated componentwise with the segment's easing (ease_in_out = smoothstep 3u² − 2u³); focal length is interpolated in 1/f and roll linearly, **both with the same eased parameter** s (not the raw u). Frame count = round(duration·fps) + 1. The browser and Blender both use these **pre-sampled per-frame values** (architecture §8).

**Preset framing (`cam-2`, implemented identically in `backend/app/scene/camera.py` and `frontend/src/camera/camera.ts`, golden-tested):** the subject distance is the larger of two fits, both for the 36 mm-wide sensor and the shot's focal length: (a) the subject's extent **perpendicular to the view direction** fills `FRAME_FILL = 0.6` of the frame; (b) the subject's projected area fills `FRAME_AREA = 0.15` of the frame (brings thin or tall subjects closer). The near-face distance is `max(min(fit, by_area), 0.45·fit)`. Dolly moves from 1.3× to 0.8× that distance; flythrough waypoints at 1.6×/1.0×/0.7×. Eye height = `max(c_y + 0.15·h + 0.12·dist, floor + 0.5)`. EV-1 framing pass rate rose from 48 % (`cam-1`) to 91 %.

## 5. Example (abridged)

```json
{
  "schema_version": "1.0",
  "scene_id": "scn_demo",
  "title": "Rainy neon alley",
  "prompt": "a rainy neon alley with a car and two streetlamps",
  "style": { "look": "cinematic photoreal", "mood": "moody, wet reflections", "notes": "" },
  "environment": {
    "floor_y": 0.0,
    "ground": { "kind": "plane", "size": [40, 40], "color": "#2b2b2e", "material_hint": "wet asphalt" },
    "sky": { "kind": "gradient", "top": "#05060a", "bottom": "#1a1030" },
    "time_of_day": "night", "weather": "rain", "bounds": [100, 100, 100]
  },
  "render": { "fps": 24, "resolution": [1280, 720] },
  "objects": [
    { "id": "wall_left", "name": "brick wall left", "category": "structure.wall",
      "asset": { "kind": "primitive", "shape": "box" },
      "position": [-4, 3, 0], "dimensions": [0.4, 6, 30], "color": "#5a3b33", "material_hint": "old brick" },
    { "id": "wall_right", "name": "brick wall right", "category": "structure.wall",
      "asset": { "kind": "primitive", "shape": "box" },
      "position": [4, 3, 0], "dimensions": [0.4, 6, 30], "color": "#5a3b33", "material_hint": "old brick" },
    { "id": "car_1", "name": "dark sedan", "category": "vehicle.car",
      "asset": { "kind": "primitive", "shape": "box" },
      "position": [0.8, 0.7, -2], "rotation_deg": [0, 10, 0], "dimensions": [1.9, 1.4, 4.6],
      "color": "#1d2a3a", "material_hint": "wet glossy paint" },
    { "id": "lamp_1", "name": "streetlamp", "category": "prop.streetlamp",
      "asset": { "kind": "primitive", "shape": "cylinder" },
      "position": [-3.2, 2.25, 4], "dimensions": [0.2, 4.5, 0.2], "color": "#333333" },
    { "id": "lamp_2", "name": "streetlamp", "category": "prop.streetlamp",
      "asset": { "kind": "primitive", "shape": "cylinder" },
      "position": [3.2, 2.25, -8], "dimensions": [0.2, 4.5, 0.2], "color": "#333333" }
  ],
  "lights": [
    { "id": "moon", "type": "sun", "color": "#8fa3ff", "intensity": 0.2, "direction": [0.3, -1, 0.2] },
    { "id": "lamp_1_bulb", "type": "point", "color": "#ffb36b", "intensity": 3.0,
      "position": [-3.2, 4.4, 4], "attached_to": "lamp_1" },
    { "id": "neon_sign", "type": "area", "color": "#ff2fd6", "intensity": 4.0,
      "position": [-3.7, 3.2, -4], "size": [1.5, 0.5] }
  ],
  "shots": [
    { "id": "shot_1", "order": 1, "duration_s": 5, "preset": "dolly_in", "focus_target": "car_1",
      "shot_prompt": "rain streaks, neon reflections on puddles",
      "keyframes": [
        { "t": 0, "position": [0, 1.6, 12], "look_at": [0.8, 0.9, -2], "focal_length_mm": 35 },
        { "t": 5, "position": [0, 1.4, 4],  "look_at": [0.8, 0.9, -2], "focal_length_mm": 35 }
      ] }
  ]
}
```

## 6. Backend frame rules

Shots are authored at `render.fps` and `duration_s`. Before video generation, the render step resamples the per-frame passes to the backend's native grid (FR-CAM-06):

| Backend | Native rule (verify per checkpoint) | Typical 5 s shot |
|---|---|---|
| Wan 2.2 A14B / VACE | frames = 4n + 1, 16 fps | 81 frames |
| Wan 2.2 TI2V-5B | frames = 4n + 1, 24 fps | 121 frames |
| LTX-Video 0.9.8 | frames = 8n + 1, 24–30 fps | 121 frames |

Backends declare these in `capabilities()`. The scorer compares against the passes resampled to the same grid.

## 7. Category vocabulary (initial)

`structure.{wall,floor,ceiling,room,building,stairs,column,door,window,fence}` · `vehicle.{car,truck,bus,bike,motorbike,boat,aircraft}` · `furniture.{table,chair,sofa,bed,shelf,desk,cabinet}` · `prop.{streetlamp,sign,bottle,box,plant,tree,rock,barrel,screen}` · `character.{person,animal,creature}` · `nature.{tree,bush,rock,water,terrain}` · `light_fixture.{lamp,neon,lantern}` · `misc.other`

Categories drive default colors, default dimensions (for LLM sanity checks), library matching and prompt wording. Unknown categories map to `misc.other` with a warning.

## 8. Hashing and versioning

- **Node hash:** `sha256(canonical_json(node))`, where canonical JSON has sorted keys, no whitespace, and floats rounded to 4 decimals.
- **Scene hash:** hash of the ordered list of node hashes plus environment and render.
- **Shot input hash** (for pass/render caching): hash of the shot, environment, render settings, and the hashes of objects/lights **visible in the shot**. P3 uses all objects; frustum-based visibility arrives in P6.
- **Versions:** append-only integers per scene. Every change (generate, patch, chat, revert) creates version N+1 with `parent_version` and `source`.
- **Schema evolution:** `schema_version` is semantic-versioned. Minor versions add optional fields only. Major versions ship a migration function, and stored scenes are migrated on read.

## 9. Scene patch format

A patch is an ordered list of operations addressed by **ID** (not array index), so it stays stable under concurrent edits and is easy for an LLM to produce.

```jsonc
{
  "base_version": 7,
  "ops": [
    { "op": "update", "target": "object", "id": "car_1",
      "set": { "position": [-0.5, 0.7, -2] } },
    { "op": "update", "target": "shot", "id": "shot_1",
      "set": { "duration_s": 3.5 } },
    { "op": "add", "target": "object",
      "value": { "id": "trash_can_1", "name": "metal trash can", "category": "prop.barrel",
                 "asset": { "kind": "primitive", "shape": "cylinder" },
                 "position": [3.2, 0.45, 1], "dimensions": [0.6, 0.9, 0.6] } },
    { "op": "remove", "target": "light", "id": "neon_sign" },
    { "op": "set_environment", "set": { "weather": "fog" } },
    { "op": "apply_preset", "shot_id": "shot_1", "preset": "orbit",
      "preset_params": { "degrees": 60 } }
  ]
}
```

| Op | Fields | Rule |
|---|---|---|
| `add` | `target`, `value` | `value.id` must be new |
| `update` | `target`, `id`, `set` | Shallow merge of the listed fields; unknown fields rejected |
| `remove` | `target`, `id` | Removing an object also removes lights `attached_to` it; shots focused on it fail validation unless retargeted in the same patch |
| `set_environment` | `set` | Shallow merge |
| `apply_preset` | `shot_id`, `preset`, `preset_params` | Server regenerates keyframes deterministically |

`target` ∈ `object | light | shot`. Patches are atomic: all ops apply or none. Ops on `locked` objects are rejected (FR-VAL-08). After applying, the validator runs and may add **fix ops**; they are stored in the validation report, so the client can show and reconcile them.

## 10. Validation rules (summary)

| Rule | Check | Auto-fix |
|---|---|---|
| V1 Schema | Types, ranges, enums, required fields, unique IDs, references resolve | None (reject) |
| V2 Ground | `support = grounded` → bottom = floor_y ± 1 mm | Move Y |
| V3 Support | `on_object` → bottom = top of `supported_by` ± 1 mm, footprint overlap > 0 | Move Y (and XZ to center if no overlap) |
| V4 Overlap | Solid AABB penetration > 1 cm | Push apart along the min-penetration horizontal axis (locked/larger object stays) |
| V5 Bounds | Inside `environment.bounds` | Clamp + warning |
| V6 Camera LOS | Ray camera → focus-target center unoccluded at each keyframe | Raise/offset camera (bounded search) or warning |
| V7 Camera sanity | Camera not inside a solid AABB; look_at ≠ position | Push camera out / reject |
| V8 Plausibility | Dimensions within category ranges (e.g. car length 3–6 m) | Warning only |
| V9 Limits | ≤ 200 objects, ≤ 16 lights, ≤ 12 shots, durations 2–10 s | Reject |

The validator is deterministic (FR-VAL-07): fixed iteration order (by ID), fixed tolerances, and no randomness.
