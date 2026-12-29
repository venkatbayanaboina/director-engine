"""P6 validator robustness: V4 push-out without ping-pong (taxi / dumpster / wall alley regression) and
orbit-radius shrinking in narrow alleys (V7)."""

from __future__ import annotations

import pytest

from app.scene import camera
from app.schemas.scene import SceneGraph
from app.validate.validator import check_spatial, validate_scene

BOX = {"asset": {"kind": "primitive", "shape": "box"}}


def alley(taxi_x: float, *, dumpster: bool = True) -> SceneGraph:
    objects = [
        {
            "id": "wall_left",
            "name": "wall",
            "category": "structure.wall",
            "position": [-4, 3, 0],
            "dimensions": [0.4, 6, 30],
            **BOX,
        },
        {
            "id": "wall_right",
            "name": "wall",
            "category": "structure.wall",
            "position": [4, 3, 0],
            "dimensions": [0.4, 6, 30],
            **BOX,
        },
        {
            "id": "taxi",
            "name": "taxi",
            "category": "vehicle.car",
            "position": [taxi_x, 0.725, -2],
            "dimensions": [1.8, 1.45, 4.5],
            **BOX,
        },
    ]
    if dumpster:
        objects.append(
            {
                "id": "dumpster",
                "name": "dumpster",
                "category": "prop.box",
                "position": [-2.849, 0.65, -1.427],
                "dimensions": [1.9, 1.3, 1.1],
                **BOX,
            }
        )
    kf = {"position": [0, 1.6, 10], "look_at": [0, 0.7, -2]}
    shot = {"id": "shot_1", "order": 1, "duration_s": 5, "preset": "static", "focus_target": "taxi",
            "keyframes": [{"t": 0, **kf}, {"t": 5, **kf}]}  # fmt: skip
    return SceneGraph.model_validate({"objects": objects, "shots": [shot]})


@pytest.mark.parametrize("with_previous", [True, False])
def test_alley_regression_no_ping_pong(with_previous: bool) -> None:
    previous = alley(0.6) if with_previous else None
    fixed, rep = validate_scene(alley(-1.4), previous=previous)
    assert fixed is not None
    v4 = [f for f in rep.fixes if f.rule == "V4"]
    assert 1 <= len(v4) <= 2 and not rep.warnings, (rep.fixes, rep.warnings)
    assert check_spatial(fixed) == []
    pos = {o.id: o.position for o in fixed.objects}
    assert pos["wall_left"] == [-4, 3, 0] and pos["wall_right"] == [4, 3, 0]  # walls never move
    if with_previous:
        # the user edited the taxi, so the taxi (not the untouched dumpster) is moved
        assert [f.id for f in v4] == ["taxi"] and pos["dumpster"] == [-2.849, 0.65, -1.427]
    # deterministic
    again, _ = validate_scene(alley(-1.4), previous=previous)
    assert again is not None and again.model_dump() == fixed.model_dump()


def test_orbit_shrinks_radius_in_narrow_alley() -> None:
    sc = alley(0.0, dumpster=False)
    kfs = camera.preset_keyframes(sc, "orbit", "taxi", 5.0, {"degrees": 360})
    sc.shots[0].preset = "orbit"
    sc.shots[0].keyframes = kfs
    radius0 = max(abs(k.position[0]) for k in kfs)
    assert radius0 > 4.0  # the default orbit would pass through the walls
    fixed, rep = validate_scene(sc)
    assert fixed is not None
    shrink = [f for f in rep.fixes if f.rule == "V7" and "orbit radius" in f.message]
    assert len(shrink) == 1
    out = fixed.shots[0].keyframes
    assert max(abs(k.position[0]) for k in out) < 3.8
    assert [k.position[1] for k in out] == [k.position[1] for k in kfs]  # not raised
    assert check_spatial(fixed) == []
