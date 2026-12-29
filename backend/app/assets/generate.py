"""Hero-asset generation (FR-AST-05/06, P6 task 6.3).

`AssetGenerator` turns (object name, category, target dimensions, optional reference image) into a
.glb that is fitted to the object's bounding box (scaled per axis to `dimensions`, centered on the box
center — the same rule as the browser's `GltfFit` and the Blender compiler), so swapping it into the
scene never changes the object's transform.

Generators:
- `procedural` (default; local, CPU, $0): a low-poly mesh for the category, built with the procedural
  asset library's shape code (`assets_library/build_library.py`, CC0) when it is importable, else from
  this package's primitives. License: CC0-1.0.
- `triposg` (remote; Modal app `director-engine-assets`, `backend/gpu/asset_app.py`, **never run**):
  TripoSG (MIT, VAST-AI-Research). Without a Modal token it fails with `gpu_unavailable`. Output license
  "generated (TripoSG, MIT model)". Hunyuan3D, SF3D, TRELLIS with RMBG-2.0 / nvdiffrast are blocked
  (docs/09).

Cache (FR-AST-06): key = sha256(canonical JSON of category, normalized name, dimensions (4 decimals),
reference image sha256, generator version); the file is `workspace/assets/{key}.glb`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, Field

from app.assets import gltf_io as gio
from app.assets.primitives import primitive_mesh
from app.scene.hashing import canonical_json

REPO_ROOT = Path(__file__).resolve().parents[3]
BUILD_LIBRARY = REPO_ROOT / "assets_library" / "build_library.py"
PROCEDURAL_VERSION = "proc-1"
TRIPOSG_VERSION = "triposg-1"
BLOCKED_GENERATORS = frozenset(
    {"hunyuan3d", "hunyuan3d-2", "hunyuan3d_2", "sf3d", "stable-fast-3d", "trellis", "trellis2", "trellis.2"}
)
MODAL_APP_NAME = "director-engine-assets"
MODAL_CLASS_NAME = "AssetWorker"
GPU_UNAVAILABLE_MESSAGE = (
    "TripoSG runs on Modal, but Modal is not configured (no modal package or token). Use the "
    "'procedural' generator, or configure Modal (see backend/gpu/README.md)."
)


class AssetError(Exception):
    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details: list[dict[str, Any]] = []


class AssetRequest(BaseModel):
    object_name: str = Field(min_length=1, max_length=120)
    category: str = Field(min_length=1, max_length=64)
    dimensions: list[float] = Field(min_length=3, max_length=3)
    image_sha256: str | None = None


class GeneratedAsset(BaseModel):
    glb: bytes
    generator: str
    generator_version: str
    model_versions: dict[str, str]
    license: str
    author: str
    source_url: str
    native_dimensions: list[float]
    gpu_type: str = "local-cpu"
    gpu_seconds: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class AssetGenerator(Protocol):
    name: str
    version: str

    def generate(
        self, req: AssetRequest, image: bytes | None, cancel: threading.Event | None = None
    ) -> GeneratedAsset: ...


def normalized_name(name: str) -> str:
    return " ".join(name.lower().split())


def cache_key(req: AssetRequest, generator_version: str) -> str:
    """Hex sha256 of the generation inputs (FR-AST-06)."""
    payload = {
        "category": req.category,
        "name": normalized_name(req.object_name),
        "dimensions": [round(float(d), 4) for d in req.dimensions],
        "image_sha256": req.image_sha256,
        "generator_version": generator_version,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def fitted_glb(parts: list[gio.MeshPart], dims: list[float], *, name: str, extras: dict[str, Any]) -> bytes:
    """Scale/center parts so their box equals `dims`, then write a .glb."""
    lo = np.min(np.stack([p.positions.min(axis=0) for p in parts]), axis=0).astype(np.float64)
    hi = np.max(np.stack([p.positions.max(axis=0) for p in parts]), axis=0).astype(np.float64)
    size = [float(v) for v in hi - lo]
    center = (lo + hi) / 2.0
    scale = np.array([float(d) / s if s > 1e-9 else 1.0 for d, s in zip(dims, size, strict=True)])
    fitted = [gio.MeshPart((p.positions - center) * scale, p.triangles, p.color) for p in parts]
    return gio.write_glb(fitted, name=name, extras=extras)


# ---------------------------------------------------------------- procedural
_LIB_MODULE: ModuleType | None = None
_LIB_LOCK = threading.Lock()


def _library_module() -> ModuleType | None:
    """assets_library/build_library.py (our own CC0 procedural shape code), or None."""
    global _LIB_MODULE
    with _LIB_LOCK:
        if _LIB_MODULE is not None:
            return _LIB_MODULE
        if not BUILD_LIBRARY.is_file():
            return None
        try:
            spec = importlib.util.spec_from_file_location("de_build_library", BUILD_LIBRARY)
            if spec is None or spec.loader is None:
                return None
            mod = importlib.util.module_from_spec(spec)
            sys.modules["de_build_library"] = mod
            spec.loader.exec_module(mod)
        except Exception:  # an unimportable library falls back to primitives
            sys.modules.pop("de_build_library", None)
            return None
        _LIB_MODULE = mod
        return mod


def _library_parts(category: str, name: str) -> tuple[list[gio.MeshPart], str] | None:
    try:
        from app.assets import library

        match = library.best_match(category, name)
    except (OSError, ValueError, ImportError):
        return None
    mod = _library_module()
    if match is None or mod is None:
        return None
    item = next((d for d in getattr(mod, "ITEMS", []) if d.asset_id == match.asset_id), None)
    if item is None:
        return None
    parts = []
    for p in item.build():
        tris = np.asarray(p.tris, dtype=np.float64)
        parts.append(
            gio.MeshPart(
                tris.reshape(-1, 3), np.arange(len(tris) * 3, dtype=np.int64).reshape(-1, 3), p.color
            )
        )
    return parts, match.asset_id


def _rot_z90(v: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.float64]]:
    out: np.ndarray[Any, np.dtype[np.float64]] = np.stack([-v[:, 1], v[:, 0], v[:, 2]], axis=1)
    return out


def _prim(
    shape: str,
    dims: tuple[float, float, float],
    at: tuple[float, float, float],
    color: str,
    rot: Callable[[np.ndarray[Any, np.dtype[np.float64]]], np.ndarray[Any, np.dtype[np.float64]]]
    | None = None,
) -> gio.MeshPart:
    verts, tris = primitive_mesh(shape, list(dims), None)
    v = np.asarray(verts, dtype=np.float64)
    if rot is not None:
        v = rot(v)
    return gio.MeshPart(v + np.asarray(at), np.asarray(tris, dtype=np.int64), color)


def primitive_parts(category: str) -> list[gio.MeshPart]:
    """Category-shaped composition of primitives in a unit-ish box (fitted to dimensions later)."""
    head = category.split(".")[0]
    leaf = category.rsplit(".", 1)[-1]
    if head == "vehicle":
        parts = [_prim("box", (1.0, 0.45, 2.4), (0.0, 0.5, 0.0), "#6b7c8f"),
                 _prim("box", (0.85, 0.35, 1.2), (0.0, 0.9, -0.1), "#3b4a5c")]  # fmt: skip
        for x in (-0.45, 0.45):
            for z in (-0.8, 0.8):
                parts.append(_prim("cylinder", (0.5, 0.2, 0.5), (x, 0.25, z), "#1e1e1e", _rot_z90))
        return parts
    if head == "character":
        if leaf in ("animal", "creature"):
            return [_prim("box", (0.5, 0.5, 1.2), (0.0, 0.6, 0.0), "#8b6b4a"),
                    _prim("sphere", (0.4, 0.4, 0.4), (0.0, 0.95, 0.7), "#8b6b4a")]  # fmt: skip
        return [_prim("cylinder", (0.45, 1.3, 0.3), (0.0, 0.65, 0.0), "#5b6e8c"),
                _prim("sphere", (0.25, 0.28, 0.25), (0.0, 1.45, 0.0), "#d9a066")]  # fmt: skip
    if leaf in ("tree", "plant", "bush"):
        return [_prim("cylinder", (0.25, 1.0, 0.25), (0.0, 0.5, 0.0), "#5b4030"),
                _prim("cone", (1.4, 2.0, 1.4), (0.0, 2.0, 0.0), "#3f7a34")]  # fmt: skip
    if leaf in ("streetlamp", "lamp", "lantern", "column"):
        return [_prim("cylinder", (0.15, 3.0, 0.15), (0.0, 1.5, 0.0), "#333333"),
                _prim("sphere", (0.4, 0.4, 0.4), (0.0, 3.1, 0.0), "#fff3c4")]  # fmt: skip
    if leaf in ("table", "desk"):
        parts = [_prim("box", (1.2, 0.06, 0.8), (0.0, 0.72, 0.0), "#8b5a2b")]
        for x in (-0.55, 0.55):
            for z in (-0.35, 0.35):
                parts.append(_prim("box", (0.06, 0.7, 0.06), (x, 0.35, z), "#5e3b1d"))
        return parts
    return [_prim("box", (1.0, 1.0, 1.0), (0.0, 0.5, 0.0), "#9a9a9a")]


class ProceduralAssetGenerator:
    """Local CPU generator: library shape code (CC0) or primitives, fitted to the bounding box."""

    name = "procedural"
    version = PROCEDURAL_VERSION

    def generate(
        self, req: AssetRequest, image: bytes | None, cancel: threading.Event | None = None
    ) -> GeneratedAsset:
        del image  # the procedural generator does not use reference images
        lib = _library_parts(req.category, req.object_name)
        warnings: list[str] = []
        if lib is not None:
            parts, source = lib
            how = f"procedural library shape '{source}'"
        else:
            parts, source = primitive_parts(req.category), "primitives"
            how = "procedural primitives"
            warnings.append("no library shape for this category; built from primitives")
        if cancel is not None and cancel.is_set():
            raise AssetError("cancelled", "The asset generation was cancelled.")
        extras = {
            "generator": self.name,
            "generator_version": self.version,
            "source": how,
            "license": "CC0-1.0",
            "author": "Director Engine (procedural)",
            "name": req.object_name,
            "category": req.category,
        }
        glb = fitted_glb(
            parts, [float(d) for d in req.dimensions], name=_safe_name(req.object_name), extras=extras
        )
        return GeneratedAsset(
            glb=glb,
            generator=self.name,
            generator_version=self.version,
            model_versions={"procedural": self.version, "source": source},
            license="CC0-1.0",
            author="Director Engine (procedural)",
            source_url="generated:app/assets/generate.py",
            native_dimensions=[round(float(d), 4) for d in req.dimensions],
            warnings=warnings,
        )


def _safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_ " else "_" for c in name)[:64] or "asset"


# ---------------------------------------------------------------- TripoSG (remote, never run)
def modal_token_configured() -> bool:
    from app.video.executor import modal_token_configured as configured

    return configured()


class TripoSGGenerator:
    """TripoSG (MIT) on a Modal GPU (`backend/gpu/asset_app.py`). NOT RUN: needs Modal + budget (OI-04).

    Contract: `AssetWorker.generate.spawn(request: dict, image_png: bytes | None)` -> dict
    {"glb": bytes, "gpu_type": str, "gpu_seconds": float, "model_versions": {...}}. The returned mesh is
    re-fitted to the bounding box here, so the worker's normalization does not matter.
    """

    name = "triposg"
    version = TRIPOSG_VERSION

    def __init__(self, timeout_s: float = 900.0, poll_s: float = 2.0) -> None:
        self.timeout_s = timeout_s
        self.poll_s = poll_s

    def _modal(self) -> Any:
        try:
            module = importlib.import_module("modal")
        except ImportError as exc:
            raise AssetError("gpu_unavailable", GPU_UNAVAILABLE_MESSAGE) from exc
        if not modal_token_configured():
            raise AssetError("gpu_unavailable", GPU_UNAVAILABLE_MESSAGE)
        return module

    def generate(
        self, req: AssetRequest, image: bytes | None, cancel: threading.Event | None = None
    ) -> GeneratedAsset:
        modal = self._modal()
        try:
            cls = modal.Cls.from_name(MODAL_APP_NAME, MODAL_CLASS_NAME)
            call = cls().generate.spawn(req.model_dump(mode="json"), image)
        except Exception as exc:  # deploy/auth/network problems are infrastructure errors
            raise AssetError(
                "gpu_unavailable",
                f"Could not start the TripoSG job on Modal ({type(exc).__name__}); check that "
                f"'{MODAL_APP_NAME}' is deployed (backend/gpu/README.md).",
                retryable=True,
            ) from exc
        started = time.monotonic()
        while True:
            if cancel is not None and cancel.is_set():
                _safe_cancel(call)
                raise AssetError("cancelled", "The asset generation was cancelled.")
            if time.monotonic() - started > self.timeout_s:
                _safe_cancel(call)
                raise AssetError("asset_failed", "The TripoSG job timed out.", retryable=True)
            try:
                raw = call.get(timeout=self.poll_s)
                break
            except TimeoutError:
                continue
            except Exception as exc:
                raise AssetError("asset_failed", f"The TripoSG worker failed: {type(exc).__name__}") from exc
        parts, _, _, warnings = gio.read_glb_meshes(bytes(raw["glb"]))
        extras = {
            "generator": self.name,
            "generator_version": self.version,
            "license": "generated (TripoSG, MIT model)",
            "name": req.object_name,
            "category": req.category,
        }
        glb = fitted_glb(
            parts, [float(d) for d in req.dimensions], name=_safe_name(req.object_name), extras=extras
        )
        return GeneratedAsset(
            glb=glb,
            generator=self.name,
            generator_version=self.version,
            model_versions={"triposg": str(raw.get("model_versions", {}).get("triposg", "VAST-AI/TripoSG"))},
            license="generated (TripoSG, MIT model)",
            author="Director Engine (TripoSG)",
            source_url="model:VAST-AI/TripoSG",
            native_dimensions=[round(float(d), 4) for d in req.dimensions],
            gpu_type=str(raw.get("gpu_type", "L40S")),
            gpu_seconds=float(raw.get("gpu_seconds", 0.0)),
            warnings=warnings,
        )


def _safe_cancel(call: Any) -> None:
    try:
        call.cancel()
    except Exception:
        return


GENERATORS: dict[str, Callable[[], AssetGenerator]] = {
    "procedural": ProceduralAssetGenerator,
    "triposg": TripoSGGenerator,
}


def default_generator_name(video_executor: str) -> str:
    """`triposg` only when the GPU executor is Modal and a token exists; otherwise `procedural`."""
    if video_executor.strip().lower() == "modal" and modal_token_configured():
        return "triposg"
    return "procedural"


def get_generator(name: str) -> AssetGenerator:
    key = name.strip().lower()
    if key in BLOCKED_GENERATORS:
        raise AssetError(
            "blocked_model",
            f"The 3D generator '{name}' is blocked by the licensing policy (docs/09). Use 'triposg' or "
            "'procedural'.",
        )
    factory = GENERATORS.get(key)
    if factory is None:
        raise AssetError(
            "unknown_generator",
            f"Unknown asset generator '{name}'. Available: {', '.join(sorted(GENERATORS))}.",
        )
    return factory()


def generator_version(name: str) -> str:
    return {"procedural": PROCEDURAL_VERSION, "triposg": TRIPOSG_VERSION}.get(name, name)
