"""Spatial validator (C5, docs/05 §10, docs/02 §4.2 FR-VAL-01…08).

Pipeline of `validate_scene`:
  V1  migrate (`migrate_scene`) + pydantic validation; errors carry JSON-path-like paths
      ("shots[0].duration_s") and no scene is returned. Count/duration limits (V9) come out of the
      same validation and are tagged "V9".
  normalize: unknown category -> the closest known one (`closest_category`: aliases such as
      "animal.bird" -> character.animal), else "misc.other" (+ warning); tag "orig_category:<x>";
      missing color -> category default.
  locked: with `previous`, objects locked in both versions get position/rotation/dimensions/scale
      restored from `previous`. Locked objects are never moved by any rule.
  V3 support inference (`_infer_support`): a "grounded", unlocked root object placed clearly above
      its ground (> ELEVATED_MIN) whose footprint centre lies over another object, with its bottom
      near that object's top (sunk ≤ SINK_FRACTION or hovering ≤ HOVER_FRACTION of its height), becomes
      `on_object` that object (the highest top beneath it whose base is lower), instead of being
      dropped to the floor and pushed out sideways (e.g. a lighthouse placed on a cliff without
      `supported_by`). Supporters always start lower than what they carry, so no cycles arise.
  object fixpoint (≤ MAX_FIXPOINT rounds): V5 bounds clamp (+ warning) -> V2 ground snap / V3 support
      (topological, supporters first) -> V4 overlap push -> V2/V3 again; stop when nothing moves.
      V4 picks, per penetrating pair, the one horizontal move (either object, ±X/±Z) that creates no new
      overlap with objects that would not yield (walls, locked, larger), preferring the object the
      current edit changed (vs `previous`), then the smaller one, then the shorter move.
  cameras: orbit shots that collide first get their radius shrunk to fit (bounded search, `_fit_orbit`);
      V7 keyframes inside solids pushed out (nearest non-bottom face + 0.3 m) -> V6 line of sight
      (raise 0.5 m steps to +6 m, then lateral ±1..±4 m) -> V7 sampled frames (every 6th) inside
      solids get an inserted keyframe pushed out.
  motion (schema 1.1, `Shot.object_motion`, after the object fixpoint so rest poses are final):
      M1 fixes: keys of a grounded root object keep its rest height (it drives on its ground); keys of
      a scene-layer root object are clamped into the bounds. M2 warnings: a moving solid object runs
      into another solid at a sampled time (every MOTION_STEP_S). M3 warning: the camera is inside a
      moving object. Within a shot, objects that move are not camera blockers or occluders at their
      rest pose (V6/V7), and V6 is skipped when the focus target itself moves.
  V8 plausibility warnings; residual problems become warnings.

Layers and groups (schema 1.1): `layer: "backdrop"` objects (planets, skylines) take part in no rule
except normalize/locked: they are never clamped, snapped, pushed or used as camera blockers. A
scene-layer object larger than SCENE_MAX_DIM_M is moved to the backdrop layer (fix); a scene-layer
object resting on a backdrop becomes `flying`, one parented to a backdrop joins the backdrop layer.
A scatter group is one entry whose AABB is its whole region (`app.scene.scatter.local_extent`): it is snapped
and clamped as a whole but never blocks (no V4/V6/V7), since its instances leave gaps.
  Output floats are rounded to 4 decimals. Iteration is always by id: same input -> same bytes.

Ground height (V2 and check_spatial, see `ground_height_at`): a grounded, non-container root object
whose AABB footprint centre (x, z) lies strictly inside the inner footprint of a visible room_shell
(the room's world AABB inset by the wall thickness × |scale| on X and Z; the room is neither the
object nor one of its ancestors) stands on that room's slab top = room AABB bottom +
floor_thickness × |scale_y| (the highest such slab when several match); otherwise on floor_y.
Room shells are therefore processed before other objects in the V2/V3 pass.

Containers (category structure.room / structure.floor / nature.terrain / nature.water or shape
room_shell) never take part in V4 overlap, V6 occlusion or V7 camera checks. Objects with a
`parent_id` are moved only through their parent; they are skipped by V2/V3/V5 fixes.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

from pydantic import ValidationError

from app.assets.primitives import room_floor_thickness, room_wall_thickness
from app.scene import camera as cam
from app.scene import mathutil as mu
from app.scene import motion as mot
from app.scene.patch_engine import error_path
from app.schemas.categories import closest_category, default_color, dimension_range, is_known
from app.schemas.migrate import MigrationError, migrate_scene
from app.schemas.report import Fix, Issue, ValidationReport
from app.schemas.scene import (
    MAX_LIGHTS,
    MAX_OBJECTS,
    MAX_SHOTS,
    SCENE_MAX_DIM_M,
    CameraKeyframe,
    PrimitiveAsset,
    SceneGraph,
    SceneObject,
    Shot,
)
from app.validate import geometry as g

VALIDATOR_VERSION = (
    "val-4"  # val-2: V3 support inference; val-3: backdrop layer, scatter groups; val-4: motion
)

GROUND_TOL = 0.001  # V2/V3 tolerance (m)
ELEVATED_MIN = (
    0.25  # V3 inference: a "grounded" object this far above its ground is meant to sit on something
)
SINK_FRACTION = 0.5  # V3 inference: its bottom may sink this fraction of its height into the supporter
HOVER_FRACTION = (
    0.5  # V3 inference: ...or float this fraction of its height (min HOVER_MIN) above the supporter
)
HOVER_MIN = 0.3
OVERLAP_TOL = 0.01  # V4 penetration tolerance (m)
PUSH_GAP = 0.001  # gap left after a V4 push (m)
MAX_OVERLAP_ITERS = 20
MAX_FIXPOINT = 6
CAMERA_MARGIN = 0.3  # V7 push-out distance beyond the face (m)
V7_FRAME_STEP = 6
V7_MAX_PUSHES = 6
V7_MAX_INSERTS = 8
MAX_KEYFRAMES = 64
LOS_RAISE_STEP = 0.5
LOS_RAISE_MAX = 6.0
LOS_LATERAL = (1.0, 2.0, 3.0, 4.0)
ORBIT_SHRINK_STEPS = tuple(round(1.0 - 0.05 * k, 2) for k in range(1, 15))  # 0.95 .. 0.30
ORBIT_MIN_CLEARANCE = 0.3  # min distance between the camera and the focus target's footprint (m)
DECIMALS = 4
CONTAINER_CATEGORIES = frozenset({"structure.room", "structure.floor", "nature.terrain", "nature.water"})
LOCK_FIELDS = ("position", "rotation_deg", "dimensions", "scale")
MOTION_STEP_S = 0.25  # M2/M3 sampling interval (s)


# ---------------------------------------------------------------- helpers
def _r(value: Any) -> Any:
    """Round floats (recursively) to DECIMALS; -0.0 -> 0.0."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return round(value, DECIMALS) + 0.0 if math.isfinite(value) else value
    if isinstance(value, list | tuple):
        return [_r(v) for v in value]
    if isinstance(value, dict):
        return {k: _r(v) for k, v in value.items()}
    return value


def _is_room_shell(obj: SceneObject) -> bool:
    return isinstance(obj.asset, PrimitiveAsset) and obj.asset.shape == "room_shell"


def _ground_from_rooms(box: g.AABB, rooms: list[tuple[str, SceneObject, g.AABB]], floor: float) -> float:
    cx, cz = (box[0][0] + box[1][0]) / 2.0, (box[0][2] + box[1][2]) / 2.0
    best: float | None = None
    for _, room, (lo, hi) in rooms:
        wt = room_wall_thickness(room.dimensions, room.shape_params)
        wx, wz = wt * abs(room.scale[0]), wt * abs(room.scale[2])
        if lo[0] + wx < cx < hi[0] - wx and lo[2] + wz < cz < hi[2] - wz:
            top = lo[1] + room_floor_thickness(room.dimensions, room.shape_params) * abs(room.scale[1])
            best = top if best is None else max(best, top)
    return floor if best is None else best


def ground_height_at(scene: SceneGraph, obj: SceneObject) -> float:
    """Height a grounded object's bottom must rest at (V2 / docs/08 §2).

    floor_y, or the slab top of a visible room_shell whose inner footprint (AABB inset by the wall
    thickness) strictly contains the object's AABB footprint centre — the highest one if several.
    Containers themselves, and rooms that are the object or its ancestors, never count.
    """
    floor = scene.environment.floor_y
    if is_container(obj):
        return floor
    skip = {obj.id}
    cur = obj.parent_id
    while cur is not None and cur not in skip:
        skip.add(cur)
        parent = scene.object(cur)
        cur = parent.parent_id if parent is not None else None
    rooms = [
        (o.id, o, cam.object_world_aabb(scene, o))
        for o in sorted(scene.objects, key=lambda o: o.id)
        if _is_room_shell(o) and o.visible and o.id not in skip
    ]
    return _ground_from_rooms(cam.object_world_aabb(scene, obj), rooms, floor)


def is_container(obj: SceneObject) -> bool:
    return obj.category in CONTAINER_CATEGORIES or (
        isinstance(obj.asset, PrimitiveAsset) and obj.asset.shape == "room_shell"
    )


def _blocks(obj: SceneObject) -> bool:
    """Takes part in V4 overlap, V6 occlusion and V7 camera checks."""
    return (
        obj.solid and obj.visible and not is_container(obj) and obj.scatter is None and obj.layer == "scene"
    )


def _rule_for(loc: tuple[int | str, ...], kind: str) -> str:
    if len(loc) == 1 and loc[0] in ("objects", "lights", "shots") and kind == "too_long":
        return "V9"
    if loc and loc[-1] == "duration_s":
        return "V9"
    return "V1"


class _State:
    def __init__(self, scene: SceneGraph, report: ValidationReport) -> None:
        self.scene = scene
        self.report = report
        self.by_id: dict[str, SceneObject] = {o.id: o for o in scene.objects}
        self.all_ids = sorted(self.by_id)
        self.children: dict[str, list[str]] = {i: [] for i in self.all_ids}
        self.dependants: dict[str, list[str]] = {i: [] for i in self.all_ids}
        for i in self.all_ids:
            o = self.by_id[i]
            if o.parent_id:
                self.children[o.parent_id].append(i)
            if o.support == "on_object" and o.supported_by:
                self.dependants[o.supported_by].append(i)
        self._aabb: dict[str, g.AABB] = {}
        self.ids: list[str] = []
        self.rooms: list[str] = []
        self.reindex()
        self._warned: set[tuple[str, str | None, str]] = set()
        self.edited: set[str] = set()  # objects new or moved/resized relative to `previous`

    def reindex(self) -> None:
        """Scene-layer ids (the ones the spatial rules see) after a layer change."""
        self.ids = [i for i in self.all_ids if self.by_id[i].layer == "scene"]
        self.rooms = [i for i in self.ids if _is_room_shell(self.by_id[i]) and self.by_id[i].visible]

    # ----- report
    def fix(self, rule: str, node_id: str, field: str, before: Any, after: Any, message: str) -> None:
        self.report.fixes.append(
            Fix(rule=rule, id=node_id, field=field, before=_r(before), after=_r(after), message=message)
        )

    def warn(self, rule: str, node_id: str | None, message: str, path: str | None = None) -> None:
        key = (rule, node_id, message)
        if key not in self._warned:
            self._warned.add(key)
            self.report.warnings.append(Issue(rule=rule, id=node_id, path=path, message=message))

    # ----- geometry
    def aabb(self, node_id: str) -> g.AABB:
        box = self._aabb.get(node_id)
        if box is None:
            box = cam.object_world_aabb(self.scene, self.by_id[node_id])
            self._aabb[node_id] = box
        return box

    def invalidate(self, node_id: str) -> None:
        self._aabb.pop(node_id, None)
        for c in self.children[node_id]:
            self.invalidate(c)

    def descendants(self, node_id: str) -> list[str]:
        out: list[str] = []
        for c in self.children[node_id]:
            out.append(c)
            out += self.descendants(c)
        return out

    def ancestors(self, node_id: str) -> list[str]:
        out: list[str] = []
        cur = self.by_id[node_id].parent_id
        while cur is not None and cur not in out:
            out.append(cur)
            cur = self.by_id[cur].parent_id
        return out

    def movable(self, node_id: str) -> bool:
        o = self.by_id[node_id]
        return not o.locked and o.parent_id is None

    def translate(self, node_id: str, d: mu.V3) -> None:
        o = self.by_id[node_id]
        o.position = [o.position[0] + d[0], o.position[1] + d[1], o.position[2] + d[2]]
        for nid in [node_id, *self.descendants(node_id)]:
            if nid in self._aabb:
                self._aabb[nid] = g.shift(self._aabb[nid], d)

    def move(self, rule: str, node_id: str, d: mu.V3, message: str) -> None:
        """Translate an object and (horizontally) the movable objects resting on it."""
        group = [node_id]
        if d[0] != 0.0 or d[2] != 0.0:
            stack = list(self.dependants[node_id])
            while stack:
                dep = stack.pop(0)
                if dep in group or not self.movable(dep):
                    continue
                group.append(dep)
                stack += self.dependants[dep]
        for i, nid in enumerate(group):
            before = list(self.by_id[nid].position)
            self.translate(nid, d)
            msg = message if i == 0 else f"moved with its support '{node_id}'"
            self.fix(rule, nid, "position", before, list(self.by_id[nid].position), msg)

    def support_top(self, node_id: str) -> float:
        s = self.by_id[node_id]
        lo, hi = self.aabb(node_id)
        if isinstance(s.asset, PrimitiveAsset) and s.asset.shape == "room_shell":
            return lo[1] + room_floor_thickness(s.dimensions, s.shape_params) * abs(s.scale[1])
        return hi[1]

    def ground_height(self, node_id: str) -> float:
        """See `ground_height_at`; uses the cached AABBs."""
        o = self.by_id[node_id]
        floor = self.scene.environment.floor_y
        if is_container(o):
            return floor
        skip = {node_id, *self.ancestors(node_id)}
        rooms = [(r, self.by_id[r], self.aabb(r)) for r in self.rooms if r not in skip]
        return _ground_from_rooms(self.aabb(node_id), rooms, floor)

    def positions(self) -> list[tuple[float, ...]]:
        return [tuple(self.by_id[i].position) for i in self.ids]


# ---------------------------------------------------------------- V1
def _parse(scene: SceneGraph | dict[str, Any], report: ValidationReport) -> SceneGraph | None:
    if isinstance(scene, SceneGraph):
        data: dict[str, Any] = scene.model_dump(mode="python")
    else:
        try:
            data = migrate_scene(scene)
        except MigrationError as exc:
            report.errors.append(Issue(rule="V1", path="schema_version", message=str(exc)))
            return None
    try:
        return SceneGraph.model_validate(data)
    except ValidationError as exc:
        for err in exc.errors(include_url=False):
            loc = tuple(err["loc"])
            report.errors.append(
                Issue(rule=_rule_for(loc, err["type"]), path=error_path(loc), message=err["msg"])
            )
        return None


# ---------------------------------------------------------------- normalize / locked
def _normalize(st: _State) -> None:
    for i in st.all_ids:
        o = st.by_id[i]
        if not is_known(o.category):
            orig = o.category
            mapped = closest_category(orig)
            o.category = mapped or "misc.other"
            tag = f"orig_category:{orig}"
            if tag not in o.tags and len(o.tags) < 32:
                o.tags = [*o.tags, tag]
            st.fix("normalize", i, "category", orig, o.category, f"unknown category '{orig}'")
            if mapped is None:  # a close match is a routine fix, not something to warn about
                st.warn("normalize", i, f"unknown category '{orig}' mapped to misc.other")
        if o.color is None:
            o.color = default_color(o.category)
            st.fix("normalize", i, "color", None, o.color, "default color for category")


def _restore_locked(st: _State, previous: SceneGraph | None) -> None:
    if previous is None:
        return
    prev = {o.id: o for o in previous.objects}
    for i in st.all_ids:
        o, p = st.by_id[i], prev.get(i)
        if not (o.locked and p is not None and p.locked):
            continue
        for field in LOCK_FIELDS:
            before, after = list(getattr(o, field)), list(getattr(p, field))
            if before != after:
                setattr(o, field, after)
                st.invalidate(i)
                st.fix("locked", i, field, before, after, "locked object restored to its previous value")


def _mark_edited(st: _State, previous: SceneGraph | None) -> None:
    if previous is None:
        return
    prev = {o.id: o for o in previous.objects}
    for i in st.all_ids:
        o, p = st.by_id[i], prev.get(i)
        if p is None or any(list(getattr(o, f)) != list(getattr(p, f)) for f in LOCK_FIELDS):
            st.edited.add(i)


# ---------------------------------------------------------------- layers
def _size_m(o: SceneObject) -> float:
    """Largest extent of one object (one instance for a scatter group), scale included."""
    return max(d * abs(s) for d, s in zip(o.dimensions, o.scale, strict=True))


def _layers(st: _State) -> None:
    for i in st.all_ids:
        o = st.by_id[i]
        if o.layer == "scene" and _size_m(o) > SCENE_MAX_DIM_M:
            o.layer = "backdrop"
            st.fix(
                "layer",
                i,
                "layer",
                "scene",
                "backdrop",
                f"larger than {SCENE_MAX_DIM_M:g} m: drawn as a backdrop",
            )
    changed = True
    while changed:  # children follow a backdrop parent (fixpoint for chains)
        changed = False
        for i in st.all_ids:
            o = st.by_id[i]
            parent = st.by_id.get(o.parent_id) if o.parent_id else None
            if o.layer == "scene" and parent is not None and parent.layer == "backdrop":
                o.layer = "backdrop"
                changed = True
                st.fix("layer", i, "layer", "scene", "backdrop", f"parent '{parent.id}' is a backdrop")
    for i in st.all_ids:
        o = st.by_id[i]
        sup = st.by_id.get(o.supported_by) if o.supported_by else None
        if o.layer == "scene" and sup is not None and sup.layer == "backdrop":
            st.fix("layer", i, "support", o.support, "flying", f"cannot rest on the backdrop '{sup.id}'")
            st.warn("V3", i, f"cannot rest on the backdrop '{sup.id}'; it now floats where it was placed")
            st.dependants[sup.id] = [d for d in st.dependants[sup.id] if d != i]
            o.support = "flying"
            o.supported_by = None
    st.reindex()


# ---------------------------------------------------------------- V5 bounds
def _bounds_shift(box: g.AABB, bounds: list[float]) -> mu.V3:
    lo, hi = box
    d = [0.0, 0.0, 0.0]
    for a in range(3):
        b = bounds[a]
        if hi[a] - lo[a] > 2 * b:
            d[a] = -(lo[a] + hi[a]) / 2.0
        elif lo[a] < -b:
            d[a] = -b - lo[a]
        elif hi[a] > b:
            d[a] = b - hi[a]
    return (d[0], d[1], d[2])


def _v5(st: _State) -> None:
    bounds = st.scene.environment.bounds
    for i in st.ids:
        d = _bounds_shift(st.aabb(i), bounds)
        if d == (0.0, 0.0, 0.0):
            continue
        if not st.movable(i):
            st.warn("V5", i, "object outside the scene bounds (locked or child, not moved)")
            continue
        st.move("V5", i, d, "clamped into the scene bounds")
        st.warn("V5", i, "object was outside the scene bounds and was clamped")


# ---------------------------------------------------------------- V2 / V3
def _infer_support(st: _State) -> None:
    """See the module docstring (V3 support inference).

    Runs before V2 snapping, so it works on predicted heights: objects are visited lowest first and
    each one's vertical shift (to the ground, or onto its inferred supporter) is recorded, so a table
    sunk into the floor still carries the cup placed on its intended top."""
    roots = [i for i in st.ids if st.by_id[i].parent_id is None]
    shift: dict[str, float] = {}
    for i in sorted(roots, key=lambda j: (st.aabb(j)[0][1], j)):
        o = st.by_id[i]
        lo, hi = st.aabb(i)
        grounded = o.support == "grounded" and not o.locked
        shift[i] = st.ground_height(i) - lo[1] if grounded else 0.0
        if (
            not grounded
            or is_container(o)
            or o.scatter is not None
            or lo[1] - st.ground_height(i) <= ELEVATED_MIN
        ):
            continue
        cx, cz = (lo[0] + hi[0]) / 2.0, (lo[2] + hi[2]) / 2.0
        sink = SINK_FRACTION * (hi[1] - lo[1])
        hover = max(HOVER_MIN, HOVER_FRACTION * (hi[1] - lo[1]))
        best: tuple[float, str] | None = None
        for j in roots:
            s = st.by_id[j]
            if (
                j == i
                or j not in shift
                or is_container(s)
                or not s.visible
                or s.supported_by == i
                or s.scatter
            ):
                continue
            slo, shi = st.aabb(j)
            if not (slo[0] < cx < shi[0] and slo[2] < cz < shi[2]):
                continue
            raw_top = st.support_top(j)
            top = raw_top + shift[j]
            # near the supporter's top as placed or as it will land; far above it is more likely flying
            near = any(h - sink <= lo[1] <= h + hover for h in (raw_top, top))
            if near and top < hi[1] and (best is None or top > best[0]):
                best = (top, j)
        if best is None:
            continue
        o.supported_by = best[1]
        o.support = "on_object"
        st.dependants[best[1]].append(i)
        shift[i] = best[0] - lo[1]
        st.fix("V3", i, "supported_by", None, best[1], f"resting on '{best[1]}' (it was placed above it)")


def _support_order(st: _State) -> list[str]:
    """Root objects, supporters before their dependants (Kahn, ties by id). Cycles are skipped."""
    roots = [i for i in st.ids if st.by_id[i].parent_id is None]
    indeg: dict[str, int] = dict.fromkeys(roots, 0)
    edges: dict[str, list[str]] = {i: [] for i in roots}
    for i in roots:
        o = st.by_id[i]
        if o.support == "on_object" and o.supported_by in indeg:
            edges[o.supported_by].append(i)
            indeg[i] += 1
    rooms = set(st.rooms)
    heap = [(0 if i in rooms else 1, i) for i in roots if indeg[i] == 0]  # room shells first
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        _, i = heapq.heappop(heap)
        order.append(i)
        for j in edges[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                heapq.heappush(heap, (0 if j in rooms else 1, j))
    for i in roots:
        if indeg[i] > 0:
            st.warn("V3", i, "support cycle; support not resolved")
    return order


def _v2_v3(st: _State) -> None:
    for i in _support_order(st):
        o = st.by_id[i]
        if o.support in ("hanging", "flying"):
            continue
        lo, hi = st.aabb(i)
        if o.support == "grounded":
            ground = st.ground_height(i)
            if abs(lo[1] - ground) > GROUND_TOL:
                if o.locked:
                    st.warn("V2", i, "locked object is not on the ground")
                    continue
                st.move("V2", i, (0.0, ground - lo[1], 0.0), "snapped to the ground")
            continue
        # on_object
        assert o.supported_by is not None
        slo, shi = st.aabb(o.supported_by)
        dx = dz = 0.0
        fx = min(hi[0], shi[0]) - max(lo[0], slo[0])
        fz = min(hi[2], shi[2]) - max(lo[2], slo[2])
        if fx <= 0 or fz <= 0:
            dx = (slo[0] + shi[0]) / 2.0 - (lo[0] + hi[0]) / 2.0
            dz = (slo[2] + shi[2]) / 2.0 - (lo[2] + hi[2]) / 2.0
        dy = st.support_top(o.supported_by) - lo[1]
        if abs(dy) <= GROUND_TOL:
            dy = 0.0
        if dx == dy == dz == 0.0:
            continue
        if o.locked:
            st.warn("V3", i, f"locked object is not resting on '{o.supported_by}'")
            continue
        st.move("V3", i, (dx, dy, dz), f"placed on '{o.supported_by}'")


# ---------------------------------------------------------------- V4 overlap
def _overlap_pairs(st: _State) -> list[tuple[str, str]]:
    ids = [i for i in st.ids if _blocks(st.by_id[i])]
    boxes = sorted(((st.aabb(i), i) for i in ids), key=lambda e: (e[0][0][0], e[1]))
    pairs: list[tuple[str, str]] = []
    for n, (a_box, a) in enumerate(boxes):
        a_hi_x = a_box[1][0]
        for b_box, b in boxes[n + 1 :]:
            if b_box[0][0] >= a_hi_x - OVERLAP_TOL:
                break
            if g.penetrates(a_box, b_box, OVERLAP_TOL) and not _ignored_pair(st, a, b):
                pairs.append((a, b) if a < b else (b, a))
    pairs.sort()
    return pairs


def _ignored_pair(st: _State, a: str, b: str) -> bool:
    oa, ob = st.by_id[a], st.by_id[b]
    if oa.supported_by == b or ob.supported_by == a:
        return True
    return a in st.ancestors(b) or b in st.ancestors(a)


def _intrinsic_volume(o: SceneObject) -> float:
    return math.prod(d * s for d, s in zip(o.dimensions, o.scale, strict=True))


def _push_candidates(st: _State, mover: str, stayer: str) -> list[tuple[int, float]]:
    """(axis, signed shift) moves of `mover` that clear `stayer` along ±X and ±Z."""
    m_lo, m_hi = st.aabb(mover)
    s_lo, s_hi = st.aabb(stayer)
    out: list[tuple[int, float]] = []
    for axis in (0, 2):
        out.append((axis, s_hi[axis] - m_lo[axis] + PUSH_GAP))  # toward +axis
        out.append((axis, -(m_hi[axis] - s_lo[axis] + PUSH_GAP)))  # toward -axis
    return out


def _collision_cost(st: _State, mover: str, partner: str, d: mu.V3) -> tuple[int, int, int]:
    """(hard, soft, bounds) overlaps the mover's box would have after shifting by d.

    hard = overlaps with objects that would not yield (locked / child objects, or objects at least as
    large as the mover); soft = overlaps with smaller movable objects; bounds = 1 if it leaves the scene.
    """
    box = g.shift(st.aabb(mover), d)
    vol = _intrinsic_volume(st.by_id[mover])
    hard = soft = 0
    for other in st.ids:
        if other in (mover, partner) or not _blocks(st.by_id[other]) or _ignored_pair(st, mover, other):
            continue
        if not g.penetrates(box, st.aabb(other), OVERLAP_TOL):
            continue
        if not st.movable(other) or _intrinsic_volume(st.by_id[other]) >= vol:
            hard += 1
        else:
            soft += 1
    out_of_bounds = int(_bounds_shift(box, st.scene.environment.bounds) != (0.0, 0.0, 0.0))
    return hard, soft, out_of_bounds


def _push(st: _State, a: str, b: str) -> bool:
    """Separate a penetrating pair with one horizontal move (bounded, deterministic).

    Candidates: each movable object of the pair, along ±X and ±Z by just enough to clear the other.
    Ranked by (new overlaps with objects that would not yield, bounds violation, new overlaps with
    smaller objects, mover preference, distance, id/axis). Mover preference: the object changed by the
    current edit (vs `previous`) moves first; otherwise the smaller object (the larger one stays).
    So an object pushed toward a wall moves along the other axis — or its partner moves instead.
    """
    ma, mb = st.movable(a), st.movable(b)
    if not ma and not mb:
        return False
    va, vb = _intrinsic_volume(st.by_id[a]), _intrinsic_volume(st.by_id[b])
    default_mover = b if (va > vb or (va == vb and a < b)) else a
    edited = [i for i in (a, b) if i in st.edited]
    preferred = edited[0] if len(edited) == 1 else default_mover
    best: tuple[tuple[int, int, int, int, float, str, int, float], str, mu.V3] | None = None
    for mover, ok in ((a, ma), (b, mb)):
        if not ok:
            continue
        partner = b if mover == a else a
        for axis, shift in _push_candidates(st, mover, partner):
            d = [0.0, 0.0, 0.0]
            d[axis] = shift
            dv = (d[0], d[1], d[2])
            hard, soft, oob = _collision_cost(st, mover, partner, dv)
            key = (hard, oob, soft, 0 if mover == preferred else 1, abs(shift), mover, axis, shift)
            if best is None or key < best[0]:
                best = (key, mover, dv)
    assert best is not None
    _, mover, delta = best
    stayer = b if mover == a else a
    st.move("V4", mover, delta, f"pushed out of '{stayer}'")
    return True


def _v4(st: _State) -> None:
    for _ in range(MAX_OVERLAP_ITERS):
        pairs = _overlap_pairs(st)
        moved = False
        for a, b in pairs:
            if g.penetrates(st.aabb(a), st.aabb(b), OVERLAP_TOL):
                moved = _push(st, a, b) or moved
        if not moved:
            return


# ---------------------------------------------------------------- cameras
def _camera_blockers(st: _State) -> list[tuple[str, g.AABB]]:
    return [(i, st.aabb(i)) for i in st.ids if _blocks(st.by_id[i])]


def _inside_any(p: mu.V3, blockers: list[tuple[str, g.AABB]]) -> tuple[str, g.AABB] | None:
    for i, box in blockers:
        if g.contains_point(box, p):
            return i, box
    return None


def _push_out(p: mu.V3, box: g.AABB) -> mu.V3:
    lo, hi = box
    options = [
        (p[0] - lo[0], (lo[0] - CAMERA_MARGIN, p[1], p[2])),
        (hi[0] - p[0], (hi[0] + CAMERA_MARGIN, p[1], p[2])),
        (p[2] - lo[2], (p[0], p[1], lo[2] - CAMERA_MARGIN)),
        (hi[2] - p[2], (p[0], p[1], hi[2] + CAMERA_MARGIN)),
        (hi[1] - p[1], (p[0], hi[1] + CAMERA_MARGIN, p[2])),
    ]
    best = min(range(len(options)), key=lambda k: (options[k][0], k))
    return options[best][1]


def _resolve_inside(p: mu.V3, blockers: list[tuple[str, g.AABB]]) -> tuple[mu.V3, list[str]] | None:
    """Push p out of every blocker (bounded). Returns (new point, blockers hit) or None if stuck."""
    hit: list[str] = []
    for _ in range(V7_MAX_PUSHES):
        inside = _inside_any(p, blockers)
        if inside is None:
            return p, hit
        hit.append(inside[0])
        p = _push_out(p, inside[1])
    return (p, hit) if _inside_any(p, blockers) is None else None


def _far_enough(p: mu.V3, look: list[float]) -> bool:
    return mu.norm(mu.sub(p, mu.v3(look))) > 1e-3


def _v7_keyframes(st: _State, shot: Shot, blockers: list[tuple[str, g.AABB]]) -> None:
    for k, kf in enumerate(shot.keyframes):
        p = mu.v3(kf.position)
        if _inside_any(p, blockers) is None:
            continue
        res = _resolve_inside(p, blockers)
        if res is None or not _far_enough(res[0], kf.look_at):
            st.warn(
                "V7", shot.id, f"camera keyframe {k} is inside a solid object", f"keyframes[{k}].position"
            )
            continue
        before = list(kf.position)
        kf.position = list(res[0])
        st.fix(
            "V7",
            shot.id,
            f"keyframes[{k}].position",
            before,
            kf.position,
            f"camera pushed out of '{res[1][0]}'",
        )


def _v7_samples(st: _State, shot: Shot, blockers: list[tuple[str, g.AABB]]) -> int:
    """Insert pushed-out keyframes where sampled frames are inside solids. Returns the count."""
    fps = st.scene.render.fps
    inserted = 0
    for _ in range(V7_MAX_INSERTS):
        bad = None
        for s in cam.sample_shot(shot, fps)[::V7_FRAME_STEP]:
            p = mu.v3(s["position"])
            if _inside_any(p, blockers) is not None and all(
                abs(kf.t - s["t"]) > 1e-6 for kf in shot.keyframes
            ):
                bad = s
                break
        if bad is None:
            return inserted
        res = _resolve_inside(mu.v3(bad["position"]), blockers)
        if len(shot.keyframes) >= MAX_KEYFRAMES or res is None or not _far_enough(res[0], bad["look_at"]):
            st.warn("V7", shot.id, f"camera passes through a solid object at frame {bad['frame']}")
            return inserted
        seg = max(k for k, kf in enumerate(shot.keyframes) if kf.t < bad["t"])
        new = CameraKeyframe(
            t=bad["t"],
            position=list(res[0]),
            look_at=list(bad["look_at"]),
            focal_length_mm=bad["focal_length_mm"],
            roll_deg=bad["roll_deg"],
            interp=shot.keyframes[seg].interp,
        )
        shot.keyframes = [*shot.keyframes[: seg + 1], new, *shot.keyframes[seg + 1 :]]
        inserted += 1
        st.fix(
            "V7",
            shot.id,
            "keyframes",
            None,
            new.model_dump(),
            f"inserted keyframe at t={round(bad['t'], 4)} to keep the camera out of '{res[1][0]}'",
        )
    st.warn("V7", shot.id, "camera path still passes through solid objects")
    return inserted


def _orbit_ok(st: _State, shot: Shot, kfs: list[CameraKeyframe], blockers: list[tuple[str, g.AABB]]) -> bool:
    """No sampled frame inside a solid and the focus target visible from every keyframe."""
    trial = shot.model_copy(update={"keyframes": kfs})
    fps = st.scene.render.fps
    if any(
        _inside_any(mu.v3(s["position"]), blockers) is not None
        for s in cam.sample_shot(trial, fps)[::V7_FRAME_STEP]
    ):
        return False
    if any(_inside_any(mu.v3(k.position), blockers) is not None for k in kfs):
        return False
    target = shot.focus_target
    c = g.center(st.aabb(target))
    excluded = {target, *st.descendants(target), *st.ancestors(target)}
    occ = [b for i, b in blockers if i not in excluded and not g.contains_point(b, c)]
    return all(not g.segment_hits(b, mu.v3(k.position), c) for k in kfs for b in occ)


def _fit_orbit(st: _State, shot: Shot, blockers: list[tuple[str, g.AABB]]) -> None:
    """Orbit collides (camera inside walls / target occluded): shrink its radius to fit (bounded).

    The keyframes' horizontal offsets from the focus target's center are scaled by 0.95, 0.90, …,
    0.30 (never closer than the target's footprint + ORBIT_MIN_CLEARANCE); heights, look_at, times and
    focal lengths are kept. The first factor that fits wins; if none fits, the keyframes are left for
    the V7/V6 fallbacks (push out / raise the camera).
    """
    if shot.preset != "orbit" or _orbit_ok(st, shot, shot.keyframes, blockers):
        return
    lo, hi = st.aabb(shot.focus_target)
    c = g.center((lo, hi))
    min_r = math.hypot(hi[0] - lo[0], hi[2] - lo[2]) / 2.0 + ORBIT_MIN_CLEARANCE
    radius = max(math.hypot(k.position[0] - c[0], k.position[2] - c[2]) for k in shot.keyframes)
    for f in ORBIT_SHRINK_STEPS:
        if radius * f < min_r:
            break
        kfs = [
            k.model_copy(
                update={
                    "position": [
                        c[0] + (k.position[0] - c[0]) * f,
                        k.position[1],
                        c[2] + (k.position[2] - c[2]) * f,
                    ]
                }
            )
            for k in shot.keyframes
        ]
        if any(not _far_enough(mu.v3(k.position), k.look_at) for k in kfs):
            break
        if _orbit_ok(st, shot, kfs, blockers):
            before = [list(k.position) for k in shot.keyframes]
            shot.keyframes = kfs
            if shot.preset_params is not None and "distance" in shot.preset_params:
                shot.preset_params = {**shot.preset_params, "distance": shot.preset_params["distance"] * f}
            st.fix(
                "V7",
                shot.id,
                "keyframes",
                before,
                [list(k.position) for k in kfs],
                f"orbit radius shrunk from {radius:.2f} m to {radius * f:.2f} m to fit between obstacles",
            )
            return


def _v6(st: _State, shot: Shot) -> None:
    target = shot.focus_target
    moving = mot.moving_ids(st.scene, shot)
    if target in moving:
        return  # the subject moves: its rest pose says nothing about the line of sight
    c = g.center(st.aabb(target))
    excluded = {target, *st.descendants(target), *st.ancestors(target), *moving}
    all_blockers = _camera_blockers(st)
    occluders = [(i, b) for i, b in all_blockers if i not in excluded and not g.contains_point(b, c)]
    bounds = st.scene.environment.bounds

    def clear(p: mu.V3) -> bool:
        return all(not g.segment_hits(b, p, c) for _, b in occluders if not g.contains_point(b, p))

    def ok(p: mu.V3, look: list[float]) -> bool:
        return (
            all(abs(p[a]) <= bounds[a] for a in range(3))
            and _inside_any(p, all_blockers) is None
            and _far_enough(p, look)
            and clear(p)
        )

    for k, kf in enumerate(shot.keyframes):
        p = mu.v3(kf.position)
        if clear(p):
            continue
        dh = (c[0] - p[0], 0.0, c[2] - p[2])
        ln = mu.norm(dh)
        right: mu.V3 = (1.0, 0.0, 0.0) if ln < 1e-9 else (-dh[2] / ln, 0.0, dh[0] / ln)
        cands: list[mu.V3] = []
        n_raise = round(LOS_RAISE_MAX / LOS_RAISE_STEP)
        cands += [(p[0], p[1] + LOS_RAISE_STEP * s, p[2]) for s in range(1, n_raise + 1)]
        for off in LOS_LATERAL:
            cands += [mu.add(p, mu.mul(right, off)), mu.add(p, mu.mul(right, -off))]
        found = next((q for q in cands if ok(q, kf.look_at)), None)
        if found is None:
            st.warn("V6", shot.id, f"focus target '{target}' is occluded at keyframe {k}", f"keyframes[{k}]")
            continue
        before = list(kf.position)
        kf.position = list(found)
        st.fix(
            "V6", shot.id, f"keyframes[{k}].position", before, kf.position, "camera moved for line of sight"
        )


# ---------------------------------------------------------------- V8
def _dims_ok(dims: list[float], lo: tuple[float, float, float], hi: tuple[float, float, float]) -> bool:
    def fits(d: list[float]) -> bool:
        return all(lo[a] - 1e-9 <= d[a] <= hi[a] + 1e-9 for a in range(3))

    return fits(dims) or fits([dims[2], dims[1], dims[0]])


def _v8(st: _State) -> None:
    for i in st.ids:
        o = st.by_id[i]
        dims = [d * s for d, s in zip(o.dimensions, o.scale, strict=True)]
        lo, hi = dimension_range(o.category)
        if not _dims_ok(dims, lo, hi):
            st.warn(
                "V8",
                i,
                f"dimensions {_r(dims)} are implausible for '{o.category}' (expected {list(lo)}..{list(hi)})",
                "dimensions",
            )


def _v9(st: _State) -> None:
    sc = st.scene
    for name, n, limit in (
        ("objects", len(sc.objects), MAX_OBJECTS),
        ("lights", len(sc.lights), MAX_LIGHTS),
        ("shots", len(sc.shots), MAX_SHOTS),
    ):
        if n > limit:  # pragma: no cover - pydantic enforces this first
            st.report.errors.append(Issue(rule="V9", path=name, message=f"too many {name}: {n} > {limit}"))


def _srgb_luminance(color: str) -> float:
    def lin(c: int) -> float:
        v = c / 255.0
        return v / 12.92 if v <= 0.04045 else float(((v + 0.055) / 1.055) ** 2.4)

    r, gg, b = (int(color[k : k + 2], 16) for k in (1, 3, 5))
    return 0.2126 * lin(r) + 0.7152 * lin(gg) + 0.0722 * lin(b)


DARK_SKY_LUMINANCE = 0.005  # ≈ #0b1030 and darker on both gradient ends


def look_warnings(scene: SceneGraph) -> list[Issue]:
    """Soft look checks (docs/11 Q1), reported as `advice` (not warnings): never fixed automatically.

    L1 no colour palette; L2 sky nearly black; L3 a dark scene with no glowing objects or practical
    lights (lamps, signs, screens) — such scenes render dull and flat.
    """
    out: list[Issue] = []
    if not scene.style.palette.strip():
        out.append(Issue(rule="L1", path="style.palette", message="no colour palette set"))
    sky = scene.environment.sky
    if max(_srgb_luminance(sky.top), _srgb_luminance(sky.bottom)) < DARK_SKY_LUMINANCE:
        out.append(
            Issue(
                rule="L2",
                path="environment.sky",
                message="the sky is nearly black; use deep blue or purple, a star or nebulae instead",
            )
        )
    dark = scene.environment.time_of_day in ("night", "dusk") or scene.environment.ground.kind == "none"
    practical = any(lt.type in ("point", "spot", "area") for lt in scene.lights)
    if dark and not practical and not any(o.emissive for o in scene.objects):
        out.append(
            Issue(
                rule="L3",
                path="objects",
                message="a dark scene with nothing glowing; make windows, lamps, engines or stars emissive",
            )
        )
    return out


# ---------------------------------------------------------------- motion (M1-M3)
def _motion(st: _State, shot: Shot) -> None:
    """M1 fixes on the keys of moving objects, then M2 collision warnings at sampled times."""
    bounds = st.scene.environment.bounds
    for tr in sorted(shot.object_motion, key=lambda t: t.object_id):
        o = st.by_id[tr.object_id]
        if o.layer != "scene" or o.parent_id is not None:
            continue
        if o.support == "grounded" and not is_container(o):
            for k, key in enumerate(tr.keyframes):
                if abs(key.position[1] - o.position[1]) > GROUND_TOL:
                    before = list(key.position)
                    key.position = [key.position[0], o.position[1], key.position[2]]
                    path = f"shots.{shot.id}.object_motion.{o.id}.keyframes[{k}]"
                    st.fix("M1", o.id, path, before, list(key.position), "kept on the ground while it moves")
        for k, key in enumerate(tr.keyframes):
            d = _bounds_shift(mot.world_aabb_at(st.scene, shot, o, key.t), bounds)
            if d != (0.0, 0.0, 0.0):
                before = list(key.position)
                key.position = [key.position[0] + d[0], key.position[1] + d[1], key.position[2] + d[2]]
                path = f"shots.{shot.id}.object_motion.{o.id}.keyframes[{k}]"
                st.fix("M1", o.id, path, before, list(key.position), "motion clamped into the scene bounds")
    moving = sorted(i for i in mot.moving_ids(st.scene, shot) if i in st.by_id)
    movers = [
        i
        for i in moving
        if st.by_id[i].layer == "scene" and _blocks(st.by_id[i]) and not is_container(st.by_id[i])
    ]
    if not movers:
        return
    others = [i for i in st.ids if _blocks(st.by_id[i]) and not is_container(st.by_id[i])]
    static = {i: st.aabb(i) for i in others if i not in moving}
    hit: set[tuple[str, str]] = set()
    for t in mot.sample_times(shot, MOTION_STEP_S):
        boxes = dict(static)
        for i in others:
            if i in moving:
                boxes[i] = mot.world_aabb_at(st.scene, shot, st.by_id[i], t)
        for a in movers:
            for b in others:
                pair = (a, b) if a < b else (b, a)
                if b == a or pair in hit or _ignored_pair(st, a, b):
                    continue
                if g.penetrates(boxes[a], boxes[b], OVERLAP_TOL):
                    hit.add(pair)
                    st.warn("M2", a, f"shot '{shot.id}': moving '{a}' runs into '{b}' at t={t:.2f}s")


def _m3(st: _State, shot: Shot) -> None:
    moving = [
        i
        for i in sorted(mot.moving_ids(st.scene, shot))
        if st.by_id[i].layer == "scene" and _blocks(st.by_id[i]) and not is_container(st.by_id[i])
    ]
    if not moving:
        return
    fps = st.scene.render.fps
    for s in cam.sample_shot(shot, fps)[:: max(1, round(fps * MOTION_STEP_S))]:
        p = mu.v3(s["position"])
        for i in moving:
            if g.contains_point(mot.world_aabb_at(st.scene, shot, st.by_id[i], s["t"]), p):
                st.warn("M3", shot.id, f"camera is inside moving '{i}' at frame {s['frame']}")
                return


def _residual(st: _State) -> None:
    for a, b in _overlap_pairs(st):
        st.warn("V4", a, f"overlap with '{b}' could not be resolved")


# ---------------------------------------------------------------- public API
def validate_scene(
    scene: SceneGraph | dict[str, Any], *, previous: SceneGraph | None = None
) -> tuple[SceneGraph | None, ValidationReport]:
    """V1 schema check, then deterministic auto-fixes V2–V9. Returns (fixed scene | None, report)."""
    report = ValidationReport()
    parsed = _parse(scene, report)
    if parsed is None:
        return None, report
    st = _State(parsed, report)
    _v9(st)
    if report.errors:  # pragma: no cover
        return None, report
    _normalize(st)
    _layers(st)
    _restore_locked(st, previous)
    _mark_edited(st, previous)
    _infer_support(st)

    for _ in range(MAX_FIXPOINT):
        snapshot = st.positions()
        _v5(st)
        _v2_v3(st)
        _v4(st)
        _v2_v3(st)
        if st.positions() == snapshot:
            break
    _residual(st)

    for shot in sorted(st.scene.shots, key=lambda s: s.id):
        _motion(st, shot)

    all_blockers = _camera_blockers(st)
    for shot in sorted(st.scene.shots, key=lambda s: s.id):
        moving = mot.moving_ids(st.scene, shot)
        blockers = [(i, b) for i, b in all_blockers if i not in moving]
        _fit_orbit(st, shot, blockers)
        _v7_keyframes(st, shot, blockers)
        _v6(st, shot)
        if _v7_samples(st, shot, blockers):
            _v6(st, shot)  # line of sight for the inserted keyframes
        _m3(st, shot)
    _v8(st)

    data = _r(st.scene.model_dump(mode="python"))
    for shot in data["shots"]:
        shot["keyframes"][0]["t"] = 0.0
        shot["keyframes"][-1]["t"] = shot["duration_s"]
    try:
        out = SceneGraph.model_validate(data)
    except ValidationError as exc:  # pragma: no cover - defensive (e.g. rounding collapses look_at)
        for err in exc.errors(include_url=False):
            report.errors.append(Issue(rule="V1", path=error_path(tuple(err["loc"])), message=err["msg"]))
        return None, report
    report.advice.extend(look_warnings(out))
    return out, report


def check_spatial(scene: SceneGraph) -> list[Issue]:
    """Spatial-validity checks without fixing (docs/08 §2). Empty list = spatially valid.

    - no solid AABB penetration > 1 cm (same pair rules as V4);
    - grounded objects' bottom within 1 mm of the floor; on_object within 1 mm of the support top;
    - every object inside the bounds;
    - the camera is not inside any solid object at any sampled frame (every frame).
    """
    st = _State(scene.model_copy(deep=True), ValidationReport())
    issues: list[Issue] = []
    tol = 1e-6
    for a, b in _overlap_pairs(st):
        issues.append(Issue(rule="V4", id=a, message=f"penetrates '{b}' by more than 1 cm"))
    for i in st.ids:
        o = st.by_id[i]
        if o.parent_id is not None:
            continue
        lo, _ = st.aabb(i)
        if o.support == "grounded":
            ground = st.ground_height(i)
            if abs(lo[1] - ground) > GROUND_TOL + tol:
                issues.append(
                    Issue(rule="V2", id=i, message=f"bottom {lo[1]:.4f} is not on the ground {ground:.4f}")
                )
        if o.support == "on_object" and o.supported_by:
            top = st.support_top(o.supported_by)
            if abs(lo[1] - top) > GROUND_TOL + tol:
                issues.append(
                    Issue(
                        rule="V3",
                        id=i,
                        message=f"bottom {lo[1]:.4f} is not on '{o.supported_by}' ({top:.4f})",
                    )
                )
    bounds = scene.environment.bounds
    for i in st.ids:
        lo, hi = st.aabb(i)
        if any(lo[a] < -bounds[a] - tol or hi[a] > bounds[a] + tol for a in range(3)):
            issues.append(Issue(rule="V5", id=i, message="outside the scene bounds"))
    blockers = _camera_blockers(st)
    for shot in sorted(scene.shots, key=lambda s: s.id):
        for s in cam.sample_shot(shot, scene.render.fps):
            inside = _inside_any(mu.v3(s["position"]), blockers)
            if inside is not None:
                issues.append(
                    Issue(rule="V7", id=shot.id, message=f"camera inside '{inside[0]}' at frame {s['frame']}")
                )
                break
    return issues
