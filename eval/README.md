# eval/ — evaluation datasets and offline scorer

Dataset version: see `VERSION` (currently **ev-1.0**). Any change to a `.jsonl` file bumps the version,
and every report cites it (docs/08 §6–§7).

| File | Suite | Size | Used for |
|---|---|---|---|
| `ev1_prompts.jsonl` | EV-1 | 100 | generation metrics (JSON/spatial validity, object recall, framing, latency) |
| `ev2_edits.jsonl` | EV-2 | 100 | edit accuracy, each edit paired with an EV-1 prompt |
| `ev3_bakeoff.jsonl` | EV-3 | 20 | video-backend bake-off scenes with a fixed camera preset (locked in P3) |
| `scorer.py` | — | — | FR-MDL-01 offline scorer |
| `reports/` | — | — | `{date}_{suite}_{provider}.md` + `.json` per run |

## Running

From the repo root:

```bash
.venv/bin/python eval/scorer.py --suite ev1 --provider mock            # or: make eval-ev1 PROVIDER=mock
.venv/bin/python eval/scorer.py --suite ev2 --provider mock --limit 20 # or: make eval-ev2 LIMIT=20
.venv/bin/python eval/scorer.py --suite ev1 --out /tmp/x.md            # custom output path
```

`--provider` defaults to env `DE_LLM_PROVIDER` (else `mock`). A report holds the git commit (or
`uncommitted`, `+dirty` when the tree has changes), dataset version, provider/model, prompt-template
and validator versions, the metric table vs the docs/08 §1 targets, latency p50/p95 per stage and a
comparison with the most recent previous report of the same suite in the same directory.

## EV-1 record

```json
{"id": "ev1_001", "prompt": "…", "required_objects": [{"name": "car", "category": "vehicle.car", "count": 1}],
 "expect": {"time_of_day": "night", "weather": "rain", "preset": "orbit"}, "tags": ["outdoor", "vehicle"]}
```

- `required_objects` lists only concrete objects the prompt explicitly asks for; `category` is from the
  docs/05 §7 vocabulary; `count` is the stated number (a plural without a number = 2 or 3, judged loosely).
- `expect` fields are optional; a value may be a list of acceptable values (e.g. "morning" → `["day","dawn"]`).
  Only unambiguous wording sets an expectation.
- Coverage: indoor/outdoor, vehicles, people, animals, props, lighting moods, weather, camera wording,
  short and long (8 prompts ≥ 300 chars), and 7 adversarial prompts (prompt injection, fake JSON,
  repetition, non-English, minimal, absurd limits) that must still produce a valid scene.

### EV-1 metrics

| Metric | Definition (docs/08 §2) |
|---|---|
| JSON validity | `generate_scene` returned a scene (≤ 2 retries) ÷ prompts |
| Spatial validity | `check_spatial(validated scene)` is empty ÷ prompts |
| Pre-fix spatial validity | `check_spatial` on the scene *before* validator fixes ÷ prompts (see below) |
| Object recall | Σ matched ÷ Σ required counts, judge `judge-heuristic-1` (macro mean also reported) |
| Framing pass rate | every keyframe of every shot: focus target's projected AABB ≥ 50% inside the frame, ≥ 5% of the frame area, and the center ray camera→target center unoccluded |
| Env/preset expectations | satisfied `expect` fields ÷ all `expect` fields (tracked, no target) |
| TTFB p50/p95 | `PlanResult.timings_ms.total` (server-side; docs/08 measures it in the client) |

**Pre-fix scene.** The raw LLM text of the accepted attempt (`PlanResult.raw_output`) is parsed again and
passed through the planner's own server-field normalization and preset-keyframe step (`planner._normalize`,
`planner._with_preset_keyframes`; plain pydantic if those helpers ever disappear). That is exactly the
scene the planner hands to `validate_scene`; it is validated with pydantic and `check_spatial` runs on it
without fixes. Raw output that fails the schema counts as pre-fix invalid.

**judge-heuristic-1.** A required object matches a scene object when the categories are equal (or
equivalent: `prop.tree≡nature.tree`, `prop.rock≡nature.rock`, `prop.plant≡nature.bush`,
`character.animal≡character.creature`) **or** the required name's head noun (last word; two-word compounds
such as "street lamp" are joined) or one of its synonyms occurs in the object's name, tags or category leaf.
Each scene object satisfies at most one requirement; requirements with fewer candidates are served first;
at most `count` objects count per requirement. `LLMJudge` is the hook for the versioned LLM judge
(`--judge llm`, not implemented yet). Spot-check 10% by hand (docs/08 §2).

**Framing.** Implemented with `mathutil.look_at_matrix` + `mathutil.project` on the 8 corners of
`camera.object_world_aabb`. Any corner behind the camera fails the keyframe. Occluders: solid, visible
objects other than the target, its ancestors/descendants, and containers (`structure.room/floor`,
`nature.terrain/water`, shapes `room_shell`/`plane`), tested with a slab test against world AABBs (so
it is conservative for rotated/hollow shapes).

## EV-2 record

```json
{"id": "ev2_001", "ev1_id": "ev1_001", "instruction": "move the car two meters to the left",
 "expect": {"ops_kinds": ["update"], "targets": [{"ref": "car", "category": "vehicle.car"}],
            "checks": [{"type": "delta", "id_ref": "car", "field": "position", "axis": 0, "sign": -1, "min_abs": 1.0}]},
 "tags": ["move"]}
```

Mix: move 15, add 12, color 10, environment 10, rotate 8, scale 8, remove 8, camera preset 8,
duplicate 5, timing 5, zoom/lens 4, focus 4, lock/visibility 3.

**Targets** (IDs come from generation, so objects are referenced by category/name):
`{ref, category?, name?, role?: "target"|"anchor", quantifier?: "any"|"all", new?: bool}`.
Resolution: objects whose category matches (with the equivalents above), narrowed to name matches when
any exist; with no category candidates, name matching over all objects. Without `name`, the `ref`
itself is the name hint (`"barrel_new"` → "barrel"). `new: true` resolves among objects that did not
exist before the edit. Existing refs resolve in the *before* scene. `role: "anchor"` objects are used by
checks but must stay unchanged. `quantifier: "all"` requires the check to hold for every resolved object.

**Directions** refer to the default front camera (on +Z looking toward −Z): left = −X, right = +X,
toward the camera = +Z, away = −Z, up = +Y.

**Checks**

| type | passes when |
|---|---|
| `delta` `{id_ref, field, axis, sign, min_abs?}` | after−before of `field[axis]` ≥ min_abs (sign +1), ≤ −min_abs (−1), or \|Δ\| ≥ min_abs (0). Rotation is wrapped to ±180°. Defaults: 0.05 m, 5°, 0.01 |
| `size` `{id_ref, sign, min_ratio, axis?}` | effective size (dimensions×scale; cube root of volume, one axis, or `"xz"` = max horizontal) grows by ≥ min_ratio or shrinks by ≤ 1/min_ratio |
| `color` `{id_ref, hue}` | color family (HSV buckets: red, orange, yellow, green, cyan, blue, purple, pink, brown, white, black, gray) of the object color is in `hue` |
| `count_delta` `{category?, name?, delta}` | (#matching after) − (#matching before) == delta; matching = category or name (as in the judge) |
| `count` `{category?, name?, op, value}` | #matching after `eq`/`ge`/`le` value |
| `absent` `{id_ref}` | resolved object(s) no longer exist |
| `env` `{field, value}` | `environment.field` ∈ value |
| `shot` `{field, value, tol?}` | first shot's field equals value (numbers within tol, default 0.26) |
| `shot_focus` `{id_ref}` | first shot's `focus_target` is a resolved id |
| `duration_change` `{sign}` | duration changed by ≥ 0.25 s in that direction |
| `zoom` `{sign}` | mean focal length × ≥ 1.05 (zoom in) or mean camera–target distance × ≤ 0.95; mirrored for zoom out |
| `focal_change` `{sign}` | mean focal length ratio ≥ 1.05 / ≤ 1/1.05 |
| `focal` `{value, tol}` | every keyframe's focal length within tol |
| `field` `{id_ref, field, value}` | object field equals value (e.g. `locked: true`, `visible: false`) |
| `support` `{id_ref, on_ref}` | `supported_by` is the anchor, or bottom within 2 cm of the anchor's top with XZ overlap |
| `near` `{id_ref, to_ref, max_dist}` | AABB-center distance ≤ max_dist |
| `closer` `{id_ref, to_ref}` | distance to the anchor decreased by > 0.1 m |
| `relative` `{id_ref, to_ref, axis, sign}` | after the edit, center[axis] − anchor center[axis] is > 0.05 (sign +1) or < −0.05 |
| `same_dims` `{id_ref, to_ref}` | effective dimensions within 5% of the anchor's |

**Edit accuracy** = all checks pass, no target ref is unresolved, **and** every node not targeted is
unchanged (4-decimal comparison) except fields listed in the post-edit validator report's fixes. Targeted
= resolved `role: "target"` objects + newly added objects (+ lights attached to targeted objects).
Shots may change for camera/timing/focus checks or `apply_preset`; environment and lights may change for
environment edits (and lights when `expect.allow` contains `"lights"`); new lights are allowed when the
edit adds objects; shots may change when a targeted object is removed (retargeting). `ops_kinds` is
reported separately as "op kinds as expected" and is not part of accuracy.

Per edit the scorer runs `chat_edit` → `apply_patch` → `validate_scene(patched, previous=base)`; the base
scene is generated once per EV-1 prompt and cached. Latency: `edit_total` = chat_edit + apply + validate.

## EV-3 record

`{id, prompt, camera_preset, preset_params, duration_s, focus_hint: {name, category}, tags, locked, scene_hash, notes}`
— 20 scenes covering interiors, streets, vehicles, characters, animals and slow/medium/fast/static camera
moves. In P3 each is generated once, reviewed, then locked (`locked: true`, `scene_hash` recorded) so
backends are compared on identical geometry and passes.
