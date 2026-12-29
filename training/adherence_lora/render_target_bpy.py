"""Textured target render for adherence-LoRA pairs — runs INSIDE Blender (task 7.5).

    blender --background --factory-startup --python render_target_bpy.py -- \
        <compile_bpy_dir> payload.json looks.json out_dir

Reuses the scene compiler's helpers (app/blender/compile_bpy.py, imported unchanged; its main() is
guarded) to build exactly the same geometry, lights and per-frame camera as the pass renders, then
replaces the flat colors with simple procedural materials (noise-modulated base color + bump, per
material family) and a gradient sky, and renders EEVEE frames to out_dir/target/frame_####.png.
The JSON inputs are plain data written by make_pairs.py; nothing in them is executed.
"""

import json
import os
import sys
import time


def _args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) < 4:
        raise RuntimeError(
            "usage: blender -b -P render_target_bpy.py -- compile_dir payload.json looks.json out"
        )
    return argv[0], argv[1], argv[2], argv[3]


COMPILE_DIR, PAYLOAD_PATH, LOOKS_PATH, OUT_DIR = _args()
sys.path.insert(0, COMPILE_DIR)

import bpy  # noqa: E402
import compile_bpy as cb  # noqa: E402

# family -> (noise scale, contrast, roughness, metallic, bump strength)
FAMILIES = {
    "metal": (40.0, 0.10, 0.35, 0.9, 0.05),
    "paint": (25.0, 0.06, 0.30, 0.4, 0.02),
    "wood": (6.0, 0.35, 0.60, 0.0, 0.15),
    "fabric": (80.0, 0.20, 0.90, 0.0, 0.10),
    "stone": (12.0, 0.30, 0.85, 0.0, 0.30),
    "asphalt": (60.0, 0.30, 0.80, 0.0, 0.25),
    "grass": (30.0, 0.45, 0.95, 0.0, 0.35),
    "foliage": (18.0, 0.50, 0.80, 0.0, 0.40),
    "skin": (10.0, 0.05, 0.55, 0.0, 0.02),
    "plastic": (15.0, 0.04, 0.40, 0.0, 0.01),
    "glass": (5.0, 0.02, 0.05, 0.0, 0.0),
    "default": (15.0, 0.15, 0.70, 0.0, 0.05),
}


def _ramp_stop(rgb, k):
    return (min(rgb[0] * k, 1.0), min(rgb[1] * k, 1.0), min(rgb[2] * k, 1.0), 1.0)


def textured_material(name, look):
    fam = FAMILIES.get(look.get("family", "default"), FAMILIES["default"])
    scale, contrast, rough, metal, bump = fam
    rgb = look["color_linear"]
    mat = bpy.data.materials.new(name)
    nt = cb.node_tree_of(mat)
    nodes, links = nt.nodes, nt.links
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 6.0
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = _ramp_stop(rgb, 1.0 - contrast)
    ramp.color_ramp.elements[1].color = _ramp_stop(rgb, 1.0 + contrast)
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if bump > 0:
        bn = nodes.new("ShaderNodeBump")
        bn.inputs["Strength"].default_value = bump
        links.new(noise.outputs["Fac"], bn.inputs["Height"])
        links.new(bn.outputs["Normal"], bsdf.inputs["Normal"])
    if look.get("family") == "glass" and "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.6
    if look.get("emissive"):
        for key in ("Emission Color", "Emission"):
            if key in bsdf.inputs:
                bsdf.inputs[key].default_value = (*rgb, 1.0)
                break
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = float(look.get("emission_strength", 4.0))
    return mat


def gradient_world(top, bottom, strength):
    world = bpy.data.worlds.new("de_world_target")
    nt = cb.node_tree_of(world)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    rng = nt.nodes.new("ShaderNodeMapRange")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    rng.inputs["From Min"].default_value = -0.05
    rng.inputs["From Max"].default_value = 0.8
    ramp.color_ramp.elements[0].color = (*bottom, 1.0)
    ramp.color_ramp.elements[1].color = (*top, 1.0)
    nt.links.new(coord.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], rng.inputs["Value"])
    nt.links.new(rng.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = strength
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return world


def main():
    with open(PAYLOAD_PATH, encoding="utf-8") as fh:
        payload = json.load(fh)
    with open(LOOKS_PATH, encoding="utf-8") as fh:
        looks = json.load(fh)
    t0 = time.perf_counter()
    warnings = []
    scene = cb.reset_scene()
    cb.build_objects(scene, payload, warnings)
    cb.build_lights(scene, payload)
    cb.build_camera(scene, payload)
    cb.common_render_settings(scene, payload)
    for ob in list(scene.objects):
        look = looks["objects"].get(ob.name)
        if look is None or ob.type != "MESH":
            continue
        ob.data.materials.clear()
        ob.data.materials.append(textured_material(f"tex_{ob.name}", look))
    sky = looks["sky"]
    scene.world = gradient_world(sky["top_linear"], sky["bottom_linear"], float(sky.get("strength", 1.0)))
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = int(looks.get("samples", 16))
    scene.eevee.use_shadows = True
    try:
        scene.view_settings.view_transform = "AgX"
    except TypeError:
        scene.view_settings.view_transform = "Filmic"
    scene.render.filter_size = 1.5
    scene.view_settings.exposure = float(looks.get("exposure", 0.0))
    cb.set_output(scene, OUT_DIR, "target", "RGB", "8")
    cb.log("DE_PROGRESS", "0.1000 target")
    bpy.ops.render.render(animation=True, scene=scene.name)
    for w in warnings:
        cb.log("DE_WARNING", w)
    with open(os.path.join(OUT_DIR, "target_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "blender_version": bpy.app.version_string,
                "engine": "BLENDER_EEVEE",
                "seconds": time.perf_counter() - t0,
                "warnings": warnings,
            },
            fh,
        )
    cb.log("DE_PROGRESS", "1.0000 done")


main()
