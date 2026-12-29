"""(pass, target) training pairs for the adherence LoRA (task 7.5, FR-MDL-04).

For each procedural scene (training/procedural.py — validated by the real validator):
  passes/  depth, edge, seg (+ normal/clay on request) via the real runner `app.blender.runner.render_passes`
  target/  a textured EEVEE render of the *same* compiled geometry, lights and per-frame camera
           (training/adherence_lora/render_target_bpy.py, procedural materials per material family)
  pair.json  prompt (training/verbalize.py), scene + camera documents, frame list, hashes, provenance

    .venv/bin/python training/adherence_lora/make_pairs.py --n-scenes 3 --frames 9 \
        --resolution 320x180 --out training/adherence_lora/out/sample   # git-ignored

The LoRA learns "target video given depth (+ edge) control and the prompt" — the pass renders are the
conditioning the production video backends receive, the textured render is a stand-in for the
footage that follows them exactly, so the adapter is pushed toward pixel-level geometric adherence.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from typing import Any  # noqa: E402

from app.blender import runner  # noqa: E402
from app.schemas.scene import SceneGraph, SceneObject  # noqa: E402
from training.common import ROOT, sha256_text  # noqa: E402
from training.procedural import ProcScene, Rejected, generate  # noqa: E402
from training.verbalize import write_prompts  # noqa: E402

PAIRS_VERSION = "adherence-pairs-1"
TARGET_SCRIPT = Path(__file__).resolve().parent / "render_target_bpy.py"
COMPILE_DIR = runner.COMPILE_SCRIPT.parent
DEFAULT_OUT = ROOT / "training" / "adherence_lora" / "out" / "sample"
CONTROL_PASSES = ("depth", "edge", "seg")

_FAMILY_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("glass", ("glass", "window")),
    ("metal", ("metal", "steel", "chrome", "iron", "aluminium", "aluminum")),
    ("wood", ("wood", "oak", "pine", "plank", "timber", "walnut")),
    ("fabric", ("fabric", "cloth", "velvet", "linen", "leather", "cushion", "upholster")),
    ("stone", ("stone", "concrete", "brick", "marble", "tile", "plaster", "rock")),
    ("asphalt", ("asphalt", "tarmac", "road", "pavement")),
    ("grass", ("grass", "lawn", "turf", "soil", "dirt", "sand")),
    ("plastic", ("plastic", "rubber", "vinyl")),
    ("paint", ("paint", "lacquer", "glossy", "enamel")),
)
_CATEGORY_FAMILY = {
    "vehicle": "paint",
    "character": "fabric",
    "nature": "foliage",
    "structure": "stone",
    "furniture": "wood",
    "street": "metal",
    "electronics": "plastic",
}
_EMISSIVE_WORDS = ("neon", "screen", "monitor", "television", "tv ", "sign light", "display")


def material_family(category: str, material_hint: str, name: str = "") -> str:
    text = f"{material_hint} {name}".lower()
    for fam, words in _FAMILY_WORDS:
        if any(w in text for w in words):
            return fam
    return _CATEGORY_FAMILY.get(category.split(".", 1)[0], "default")


def is_emissive(obj: SceneObject) -> bool:
    text = f" {obj.name} {obj.category} {obj.material_hint} ".lower().replace(".", " ").replace("_", " ")
    return any(w in text for w in _EMISSIVE_WORDS)


def looks_for(scene: SceneGraph, payload: dict[str, Any], samples: int = 16) -> dict[str, Any]:
    """Per payload object: material family, base color (linear), emission — plain data for the bpy script."""
    by_id = {o.id: o for o in scene.objects}
    objects: dict[str, Any] = {}
    for item in payload["objects"]:
        oid = str(item["id"])
        obj = by_id.get(oid)
        if obj is None:  # de_ground
            hint = scene.environment.ground.material_hint
            fam = material_family("ground", hint) if hint else "asphalt"
            objects[oid] = {"family": fam, "color_linear": item["color_linear"], "emissive": False}
            continue
        objects[oid] = {
            "family": material_family(obj.category, obj.material_hint, obj.name),
            "color_linear": item["color_linear"],
            "emissive": is_emissive(obj),
        }
    sky = scene.environment.sky
    top = getattr(sky, "top", None) or getattr(sky, "color", None) or "#8aa4c8"
    bottom = getattr(sky, "bottom", None) or top
    night = scene.environment.time_of_day == "night"
    return {
        "objects": objects,
        "sky": {
            "top_linear": runner.srgb_hex_to_linear(str(top)),
            "bottom_linear": runner.srgb_hex_to_linear(str(bottom)),
            "strength": 0.3 if night else 1.0,
        },
        "samples": samples,
        "exposure": 1.5 if night else 0.0,
    }


def frame_step_for(scene: SceneGraph, shot_id: str, frames: int) -> int:
    """Step so that about `frames` frames (first..last) are rendered."""
    shot = scene.shot(shot_id)
    if shot is None:
        raise ValueError(f"no shot {shot_id}")
    n = round(shot.duration_s * scene.render.fps) + 1
    return max(1, math.ceil((n - 1) / max(frames - 1, 1)))


def render_target(
    scene: SceneGraph,
    shot_id: str,
    out_dir: Path,
    *,
    resolution: tuple[int, int],
    frame_step: int,
    blender_bin: str | None = None,
    timeout_s: float = 900.0,
    samples: int = 16,
) -> dict[str, Any]:
    blender = runner.find_blender(blender_bin)
    payload, _camera_doc, _warnings = runner.build_payload(
        scene, shot_id, passes=("clay",), resolution=resolution, frame_step=frame_step
    )
    looks = looks_for(scene, payload, samples)
    with tempfile.TemporaryDirectory(prefix="de_target_") as tmp:
        pp, lp = Path(tmp) / "payload.json", Path(tmp) / "looks.json"
        pp.write_text(json.dumps(payload), encoding="utf-8")
        lp.write_text(json.dumps(looks), encoding="utf-8")
        cmd = [
            blender,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "2",
            "--python",
            str(TARGET_SCRIPT),
            "--",
            str(COMPILE_DIR),
            str(pp),
            str(lp),
            str(out_dir),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    meta_path = out_dir / "target_meta.json"
    if proc.returncode != 0 or not meta_path.is_file():
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-15:])
        raise RuntimeError(f"target render failed (exit {proc.returncode}): {tail}")
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["families"] = sorted({v["family"] for v in looks["objects"].values()})
    return meta


def make_pair(
    sc: ProcScene,
    out_root: Path,
    *,
    resolution: tuple[int, int],
    frames: int,
    passes: Sequence[str] = CONTROL_PASSES,
    blender_bin: str | None = None,
) -> dict[str, Any]:
    scene = sc.scene
    shot_id = scene.shots[0].id
    step = frame_step_for(scene, shot_id, frames)
    pair_id = f"pair_{sc.seed:06d}"
    pair_dir = out_root / pair_id
    if pair_dir.exists():
        shutil.rmtree(pair_dir)
    pair_dir.mkdir(parents=True)
    t0 = time.perf_counter()
    res = runner.render_passes(
        scene,
        shot_id,
        pair_dir / "passes",
        passes=passes,
        resolution=resolution,
        frame_step=step,
        blender_bin=blender_bin,
    )
    t1 = time.perf_counter()
    tmeta = render_target(
        scene, shot_id, pair_dir, resolution=resolution, frame_step=step, blender_bin=blender_bin
    )
    t2 = time.perf_counter()
    target_frames = sorted(p.name for p in (pair_dir / "target").glob("frame_*.png"))
    pass_frames = {p: sorted(f.name for f in (pair_dir / "passes" / p).glob("frame_*.png")) for p in passes}
    for p, names in pass_frames.items():
        if names != target_frames:
            raise RuntimeError(
                f"{pair_id}: {p} frames {names[:3]}… differ from target frames {target_frames[:3]}…"
            )
    prompt = write_prompts(sc, seed=sc.seed, n=1)[0].text
    scene_json = scene.model_dump_json()
    (pair_dir / "scene.json").write_text(scene_json, encoding="utf-8")
    pair = {
        "pairs_version": PAIRS_VERSION,
        "id": pair_id,
        "prompt": prompt,
        "scene_type": sc.scene_type.key,
        "camera_preset": sc.preset,
        "shot_id": shot_id,
        "resolution": list(resolution),
        "fps": res.fps,
        "frame_step": step,
        "frames": target_frames,
        "passes": list(passes),
        "scene_hash": sha256_text(scene_json),
        "pass_scene_hash": res.scene_hash,
        "camera_max_abs_error": res.camera_max_abs_error,
        "target": {
            "engine": tmeta["engine"],
            "families": tmeta["families"],
            "blender": tmeta["blender_version"],
        },
        "seconds": {"passes": round(t1 - t0, 2), "target": round(t2 - t1, 2)},
        "provenance": {"generator": "procedural", "seed": sc.seed, "license": "project-owned synthetic"},
    }
    (pair_dir / "pair.json").write_text(json.dumps(pair, indent=1), encoding="utf-8")
    return pair


def build_pairs(
    n_scenes: int,
    out: Path,
    *,
    seed: int = 0,
    resolution: tuple[int, int] = (320, 180),
    frames: int = 9,
    passes: Sequence[str] = CONTROL_PASSES,
    blender_bin: str | None = None,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    pairs: list[dict[str, Any]] = []
    rejected = 0
    s = seed
    while len(pairs) < n_scenes:
        try:
            sc = generate(s)
        except Rejected:
            rejected += 1
            s += 1
            continue
        pairs.append(
            make_pair(sc, out, resolution=resolution, frames=frames, passes=passes, blender_bin=blender_bin)
        )
        s += 1
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    manifest = {
        "pairs_version": PAIRS_VERSION,
        "n_pairs": len(pairs),
        "rejected_scenes": rejected,
        "frames_total": sum(len(p["frames"]) for p in pairs),
        "bytes": size,
        "pairs": [p["id"] for p in pairs],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def _res(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-scenes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=9)
    ap.add_argument("--resolution", type=_res, default=(320, 180))
    ap.add_argument("--passes", default=",".join(CONTROL_PASSES))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--blender", default=None)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    man = build_pairs(
        a.n_scenes,
        a.out,
        seed=a.seed,
        resolution=a.resolution,
        frames=a.frames,
        passes=[p.strip() for p in a.passes.split(",") if p.strip()],
        blender_bin=a.blender,
    )
    print(json.dumps({**man, "seconds": round(time.perf_counter() - t0, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
