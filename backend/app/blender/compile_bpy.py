"""Director Engine scene compiler — runs INSIDE Blender (C-04, SI-03, ADR-011).

    blender --background --factory-startup --python compile_bpy.py -- payload.json out_dir

The payload is plain JSON data prepared by `app/blender/runner.py` (meshes, Blender-space world
matrices, lights, pre-sampled per-frame camera matrices — ADR-012). Nothing in it is executed.
This script imports only the Python standard library and bpy/bmesh/mathutils (no `app.*`).

Passes are rendered WITHOUT the compositor, via view-layer material overrides:
  depth  — Cycles, 1 sample, box filter 0.01 px, emission = clamp((viewZ − near)/(far − near)) written
           as a 16-bit grayscale PNG with the 'Raw' view transform (linear, no dithering). Geometry is
           clamped to ≤ 65534/65535, the world emits 2.0 so sky saturates to exactly 65535.
  normal — Cycles, same settings, emission = camera-space shading normal · 0.5 + 0.5, 8-bit RGB PNG.
           Sky = (0, 0, 0).
  clay   — EEVEE, uniform diffuse grey, scene lights + small ambient, 'Standard' view, 8-bit RGB PNG.
           Emissive objects glow in their own colour: object custom properties `de_emit` (strength)
           and `de_emit_rgb` (linear colour), read by Attribute nodes of type OBJECT.
  seg    — Cycles, same settings as depth: emission = Object Info color (each object's `color` is set to
           its exact palette value / 255), 'Raw' view, 8-bit RGB PNG, world and ground black: one flat,
           exact, unique color per object, no anti-aliasing (FR-PAS-09).
Each pass is one animation render (camera keyed on every rendered frame with CONSTANT interpolation).
Moving objects and lights (`frame_matrices`, one world matrix per payload frame) are keyed the same way.
stdout protocol: `DE_PROGRESS <0..1> <pass>`, `DE_TIMING <pass> <seconds>`, `DE_WARNING <text>`.
Files written: out_dir/<pass>/frame_####.png (#### = shot frame index + 1) and out_dir/blender_meta.json.
"""

import json
import math
import os
import sys
import time

import bmesh
import bpy
from mathutils import Matrix

COMPILER_VERSION = "bpy-4"
PAYLOAD_VERSION = "de-bpy-payload-1"
SMOOTH_ANGLE_DEG = 30.0
DATA_PASSES = ("depth", "normal", "seg")


def log(kind, text):
    print(f"{kind} {text}", flush=True)


# ---------------------------------------------------------------- helpers
def node_tree_of(idblock):
    """Node tree of a material/world, enabling nodes on Blender versions that still need it."""
    if getattr(idblock, "node_tree", None) is None:
        idblock.use_nodes = True
    return idblock.node_tree


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras):
        for block in list(coll):
            coll.remove(block)
    return scene


def matrix(rows):
    return Matrix([[float(v) for v in row] for row in rows])


def max_abs_diff(a, b):
    return max(abs(a[i][j] - b[i][j]) for i in range(4) for j in range(4))


# ---------------------------------------------------------------- geometry
def build_mesh(name, vertices, triangles):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in vertices], [], [tuple(t) for t in triangles])
    me.validate(clean_customdata=False)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.normal_update()
    limit = math.radians(SMOOTH_ANGLE_DEG)
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        faces = e.link_faces
        if len(faces) != 2:
            e.smooth = False
        else:
            n0, n1 = faces[0].normal, faces[1].normal
            e.smooth = n0.length > 0 and n1.length > 0 and n0.angle(n1, 0.0) <= limit
    bm.to_mesh(me)
    bm.free()
    me.update()
    return me


def make_material(name, rgb_linear):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb_linear, 1.0)
    nt = node_tree_of(mat)
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*rgb_linear, 1.0)
        bsdf.inputs["Roughness"].default_value = 1.0
    return mat


def key_motion(ob, payload, frame_matrices):
    """Key loc/rot/scale on every payload frame, CONSTANT interpolation (motion is pre-sampled, ADR-012)."""
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "CONSTANT"
    ob.rotation_mode = "QUATERNION"
    for fr, rows in zip(payload["frames"], frame_matrices):
        k = int(fr["blender_frame"])
        ob.matrix_world = matrix(rows)
        ob.keyframe_insert(data_path="location", frame=k)
        ob.keyframe_insert(data_path="rotation_quaternion", frame=k)
        ob.keyframe_insert(data_path="scale", frame=k)


def build_objects(scene, payload, warnings):
    materials = {}
    created = []
    for item in payload["objects"]:
        me = build_mesh(item["id"], item["vertices"], item["triangles"])
        key = tuple(round(c, 6) for c in item["color_linear"])
        if key not in materials:
            materials[key] = make_material(f"mat_{len(materials)}", list(key))
        me.materials.append(materials[key])
        ob = bpy.data.objects.new(item["id"], me)
        scene.collection.objects.link(ob)
        ob.matrix_world = matrix(item["matrix_world"])
        seg = item.get("seg_rgb") or [0, 0, 0]
        ob.color = (seg[0] / 255.0, seg[1] / 255.0, seg[2] / 255.0, 1.0)
        ob["de_emit"] = float(item.get("emission", 0.0))
        ob["de_emit_rgb"] = [float(c) for c in item["color_linear"]]
        created.append((ob, item))
    bpy.context.view_layer.update()
    for ob, item in created:
        want = matrix(item["matrix_world"])
        if item.get("frame_matrices"):
            if max_abs_diff(ob.matrix_world, want) > 1e-5:
                warnings.append(f"object '{item['id']}': moving with shear; shear is dropped")
            key_motion(ob, payload, item["frame_matrices"])
            continue
        if max_abs_diff(ob.matrix_world, want) > 1e-5:
            # Shear (non-uniform parent scale x child rotation) cannot live in loc/rot/scale:
            # bake the exact world matrix into the vertices instead.
            ob.matrix_world = Matrix.Identity(4)
            ob.data.transform(want)
            ob.data.update()
            warnings.append(f"object '{item['id']}': world matrix has shear; baked into the mesh")
    bpy.context.view_layer.update()


def build_lights(scene, payload):
    for item in payload["lights"]:
        ld = bpy.data.lights.new(item["id"], item["type"].upper())
        ld.color = tuple(item["color_linear"])
        ld.energy = float(item["energy"])
        ld.use_shadow = bool(item["cast_shadows"])
        if item["type"] == "sun":
            ld.angle = math.radians(0.5)
        elif item["type"] in ("point", "spot"):
            ld.shadow_soft_size = 0.05
        if item["type"] == "spot":
            ld.spot_size = math.radians(float(item["spot_angle_deg"]))
            ld.spot_blend = 0.15
        if item["type"] == "area":
            ld.shape = "RECTANGLE"
            ld.size = float(item["size"][0])
            ld.size_y = float(item["size"][1])
        ob = bpy.data.objects.new(item["id"], ld)
        scene.collection.objects.link(ob)
        ob.matrix_world = matrix(item["matrix_world"])
        if item.get("frame_matrices"):
            key_motion(ob, payload, item["frame_matrices"])


def build_camera(scene, payload):
    cd = bpy.data.cameras.new("de_camera")
    cd.type = "PERSP"
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = float(payload["sensor_width_mm"])
    cd.shift_x = cd.shift_y = 0.0
    cd.clip_start = float(payload["clip_start"])
    cd.clip_end = float(payload["clip_end"])
    cam = bpy.data.objects.new("de_camera", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.rotation_mode = "QUATERNION"
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "CONSTANT"
    for fr in payload["frames"]:
        k = int(fr["blender_frame"])
        cam.matrix_world = matrix(fr["matrix_world"])
        cd.lens = float(fr["focal_length_mm"])
        cam.keyframe_insert(data_path="location", frame=k)
        cam.keyframe_insert(data_path="rotation_quaternion", frame=k)
        cam.keyframe_insert(data_path="scale", frame=k)
        cd.keyframe_insert(data_path="lens", frame=k)
    return cam


# ---------------------------------------------------------------- pass materials / worlds
def emission_material(name):
    mat = bpy.data.materials.new(name)
    nt = node_tree_of(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat, nt, emit


def depth_material(near, far):
    mat, nt, emit = emission_material("de_depth")
    cam = nt.nodes.new("ShaderNodeCameraData")
    rng = nt.nodes.new("ShaderNodeMapRange")
    rng.clamp = True
    rng.inputs["From Min"].default_value = near
    rng.inputs["From Max"].default_value = far
    rng.inputs["To Min"].default_value = 0.0
    rng.inputs["To Max"].default_value = 1.0
    # keep geometry strictly below the sky code (65535)
    lim = nt.nodes.new("ShaderNodeMath")
    lim.operation = "MINIMUM"
    lim.inputs[1].default_value = 65534.0 / 65535.0
    nt.links.new(cam.outputs["View Z Depth"], rng.inputs["Value"])
    nt.links.new(rng.outputs["Result"], lim.inputs[0])
    nt.links.new(lim.outputs["Value"], emit.inputs["Color"])
    return mat


def normal_material(flip_z):
    mat, nt, emit = emission_material("de_normal")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    xf = nt.nodes.new("ShaderNodeVectorTransform")
    xf.vector_type = "NORMAL"
    xf.convert_from = "WORLD"
    xf.convert_to = "CAMERA"
    norm = nt.nodes.new("ShaderNodeVectorMath")
    norm.operation = "NORMALIZE"
    enc = nt.nodes.new("ShaderNodeVectorMath")
    enc.operation = "MULTIPLY_ADD"
    enc.inputs[1].default_value = (0.5, 0.5, -0.5 if flip_z else 0.5)
    enc.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geo.outputs["Normal"], xf.inputs["Vector"])
    nt.links.new(xf.outputs["Vector"], norm.inputs[0])
    nt.links.new(norm.outputs["Vector"], enc.inputs[0])
    nt.links.new(enc.outputs["Vector"], emit.inputs["Color"])
    return mat


def seg_material():
    mat, nt, emit = emission_material("de_seg")
    info = nt.nodes.new("ShaderNodeObjectInfo")
    nt.links.new(info.outputs["Color"], emit.inputs["Color"])
    return mat


def clay_material(albedo):
    mat = bpy.data.materials.new("de_clay")
    nt = node_tree_of(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = (albedo, albedo, albedo, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.0
    # emissive objects: + emission(colour = de_emit_rgb, strength = de_emit); 0 for everything else
    strength = nt.nodes.new("ShaderNodeAttribute")
    strength.attribute_type = "OBJECT"
    strength.attribute_name = "de_emit"
    color = nt.nodes.new("ShaderNodeAttribute")
    color.attribute_type = "OBJECT"
    color.attribute_name = "de_emit_rgb"
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(color.outputs["Color"], emit.inputs["Color"])
    nt.links.new(strength.outputs["Fac"], emit.inputs["Strength"])
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(bsdf.outputs["BSDF"], add.inputs[0])
    nt.links.new(emit.outputs["Emission"], add.inputs[1])
    nt.links.new(add.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_world(name, rgb, strength):
    world = bpy.data.worlds.new(name)
    world.color = tuple(rgb)
    nt = node_tree_of(world)
    bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
    if bg is None:
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Color"].default_value = (*rgb, 1.0)
    bg.inputs["Strength"].default_value = strength
    return world


# ---------------------------------------------------------------- render setup
def common_render_settings(scene, payload):
    r = scene.render
    r.resolution_x = int(payload["width"])
    r.resolution_y = int(payload["height"])
    r.resolution_percentage = 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    r.use_border = False
    r.dither_intensity = 0.0
    r.use_file_extension = True
    r.use_overwrite = True
    r.use_placeholder = False
    r.film_transparent = False
    r.fps = int(payload["fps"])
    r.fps_base = 1.0
    r.use_persistent_data = True
    scene.frame_start = int(payload["frame_start"])
    scene.frame_end = int(payload["frame_end"])
    scene.frame_step = int(payload["frame_step"])
    vs = scene.view_settings
    vs.look = "None"
    vs.exposure = 0.0
    vs.gamma = 1.0
    vs.use_curve_mapping = False


def setup_cycles_data(scene, payload):
    scene.render.engine = "CYCLES"
    c = scene.cycles
    c.device = "CPU"
    c.samples = 1
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.pixel_filter_type = "BOX"
    c.filter_width = 0.01
    c.seed = int(payload["seed"])
    c.use_animated_seed = False
    c.max_bounces = 0
    c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = c.volume_bounces = 0
    c.transparent_max_bounces = 0
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 0.0
    c.film_exposure = 1.0
    if hasattr(c, "use_auto_tile"):
        c.use_auto_tile = False
    scene.view_settings.view_transform = "Raw"


def setup_eevee_clay(scene, payload):
    scene.render.engine = "BLENDER_EEVEE"
    e = scene.eevee
    e.taa_render_samples = int(payload["clay"]["samples"])
    e.use_shadows = True
    scene.render.filter_size = 1.5
    scene.view_settings.view_transform = "Standard"


def set_output(scene, out_dir, pass_name, color_mode, depth):
    s = scene.render.image_settings
    s.file_format = "PNG"
    s.color_mode = color_mode
    s.color_depth = depth
    s.compression = 15
    if hasattr(s, "color_management"):
        s.color_management = "FOLLOW_SCENE"
    folder = os.path.join(out_dir, pass_name)
    os.makedirs(folder, exist_ok=True)
    scene.render.filepath = os.path.join(folder, "frame_####")


# ---------------------------------------------------------------- main
def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) < 2:
        raise RuntimeError("usage: blender -b -P compile_bpy.py -- payload.json out_dir")
    payload_path, out_dir = argv[0], argv[1]
    with open(payload_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    if payload.get("payload_version") != PAYLOAD_VERSION:
        raise RuntimeError(f"payload version {payload.get('payload_version')!r} != {PAYLOAD_VERSION!r}")
    if payload.get("compiler_version") != COMPILER_VERSION:
        raise RuntimeError(f"compiler version {payload.get('compiler_version')!r} != {COMPILER_VERSION!r}")
    warnings = []
    t0 = time.perf_counter()
    scene = reset_scene()
    build_objects(scene, payload, warnings)
    build_lights(scene, payload)
    cam = build_camera(scene, payload)
    common_render_settings(scene, payload)
    timings = {"build": time.perf_counter() - t0}

    passes = [p for p in payload["passes"] if p in ("depth", "normal", "clay", "seg")]
    worlds = {
        "depth": make_world("de_world_depth", (1.0, 1.0, 1.0), 2.0),
        "normal": make_world("de_world_normal", (0.0, 0.0, 0.0), 0.0),
        "clay": make_world("de_world_clay", tuple(payload["clay"]["ambient_rgb_linear"]), 1.0),
        "seg": make_world("de_world_seg", (0.0, 0.0, 0.0), 0.0),
    }
    overrides = {
        "depth": depth_material(float(payload["near"]), float(payload["far"])),
        "normal": normal_material(bool(payload.get("normal_flip_z", False))),
        "clay": clay_material(float(payload["clay"]["albedo"])),
        "seg": seg_material(),
    }
    n_frames = len(payload["frames"])
    state = {"pass_index": 0, "done": 0, "pass": ""}

    def on_write(_scene, *_args):
        state["done"] += 1
        frac = (state["pass_index"] + state["done"] / max(n_frames, 1)) / max(len(passes), 1)
        log("DE_PROGRESS", f"{frac:.4f} {state['pass']}")

    bpy.app.handlers.render_write.append(on_write)
    view_layer = bpy.context.view_layer
    for i, name in enumerate(passes):
        state["pass_index"], state["done"], state["pass"] = i, 0, name
        t1 = time.perf_counter()
        scene.world = worlds[name]
        view_layer.material_override = overrides[name]
        if name in DATA_PASSES:
            setup_cycles_data(scene, payload)
        else:
            setup_eevee_clay(scene, payload)
        if name == "depth":
            set_output(scene, out_dir, name, "BW", "16")
        else:
            set_output(scene, out_dir, name, "RGB", "8")
        bpy.ops.render.render(animation=True, scene=scene.name)
        timings[name] = time.perf_counter() - t1
        log("DE_TIMING", f"{name} {timings[name]:.3f}")

    # Read the camera back for the runner's cross-check (FR-PAS-06).
    readback = []
    for fr in payload["frames"]:
        scene.frame_set(int(fr["blender_frame"]))
        mw = cam.matrix_world
        readback.append(
            {
                "blender_frame": int(fr["blender_frame"]),
                "matrix_world": [[float(mw[i][j]) for j in range(4)] for i in range(4)],
                "lens": float(cam.data.lens),
                "sensor_width": float(cam.data.sensor_width),
                "sensor_fit": cam.data.sensor_fit,
            }
        )
    for w in warnings:
        log("DE_WARNING", w)
    meta = {
        "compiler_version": COMPILER_VERSION,
        "blender_version": bpy.app.version_string,
        "engines": {"depth": "CYCLES", "normal": "CYCLES", "clay": "BLENDER_EEVEE", "seg": "CYCLES"},
        "timings_s": timings,
        "warnings": warnings,
        "camera": readback,
    }
    with open(os.path.join(out_dir, "blender_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    log("DE_PROGRESS", "1.0000 done")


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:  # the runner passes --python-exit-code so Blender exits non-zero
        print(f"DE_ERROR {type(exc).__name__}: {exc}", flush=True)
        raise
