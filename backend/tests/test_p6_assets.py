"""P6: glTF reader/fit, hero-asset generation (FR-AST-05/06) and .glb uploads (FR-AST-07, NFR-SEC-04)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.assets import gltf_io as gio
from app.assets import library
from app.assets import store as asset_store
from app.assets.generate import (
    AssetError,
    AssetRequest,
    ProceduralAssetGenerator,
    TripoSGGenerator,
    cache_key,
    get_generator,
)
from app.assets.upload import UploadError, inspect_glb_isolated, normalize_license
from tests.test_api_renders import wait_job
from tests.test_api_scenes import API, generate, make_project


def cube_parts(size: tuple[float, float, float] = (2.0, 1.0, 4.0)) -> list[gio.MeshPart]:
    from app.assets.primitives import primitive_mesh

    v, t = primitive_mesh("box", list(size), None)
    return [
        gio.MeshPart(np.asarray(v, dtype=np.float64) + np.array([5.0, 1.0, 0.0]), np.asarray(t), "#ff0000")
    ]


def split_glb(data: bytes) -> tuple[dict[str, Any], bytes]:
    return gio.parse_glb(data)


def pack_glb(doc: dict[str, Any], bin_chunk: bytes, *, version: int = 2) -> bytes:
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    bin_chunk += b"\0" * (-len(bin_chunk) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js
    if bin_chunk:
        body += struct.pack("<II", len(bin_chunk), 0x004E4942) + bin_chunk
    return struct.pack("<III", 0x46546C67, version, 12 + len(body)) + body


# ---------------------------------------------------------------- reader / fit / writer
def test_library_glb_box_matches_index_dimensions() -> None:
    for item in library.search()[:10]:
        parts, lo, hi, warnings = gio.read_glb_meshes(library.glb_path(item.asset_id).read_bytes())
        assert parts and not warnings
        assert np.allclose(hi - lo, item.dimensions, atol=2e-3), item.asset_id


def test_fit_to_box_scales_and_centers() -> None:
    parts = cube_parts()
    glb = gio.write_glb(parts, name="cube")
    parts2, lo, hi, _ = gio.read_glb_meshes(glb)
    verts, tris = gio.fit_to_box(parts2, lo, hi, [1.0, 2.0, 3.0])
    v = np.asarray(verts)
    assert np.allclose(v.min(axis=0), [-0.5, -1.0, -1.5]) and np.allclose(v.max(axis=0), [0.5, 1.0, 1.5])
    assert len(tris) == 12
    assert gio.write_glb(parts, name="cube") == glb  # deterministic


def test_node_transforms_are_applied() -> None:
    doc, bin_chunk = split_glb(gio.write_glb(cube_parts((1.0, 1.0, 1.0)), name="c"))
    doc["nodes"][0]["scale"] = [2.0, 3.0, 4.0]
    _, lo, hi, _ = gio.read_glb_meshes(pack_glb(doc, bin_chunk))
    assert np.allclose(hi - lo, [2.0, 3.0, 4.0])


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda d: d["asset"].update(version="1.0"), "invalid_glb"),
        (lambda d: d["buffers"][0].update(uri="https://example.com/x.bin"), "external_reference"),
        (lambda d: d.update(images=[{"uri": "../../secret.png"}]), "external_reference"),
        (lambda d: d["accessors"][0].update(count=10**9), "invalid_glb"),
        (lambda d: d.update(nodes=d["nodes"] * 2001), "glb_too_complex"),
        (lambda d: d["nodes"][0].update(children=[0]), "invalid_glb"),
    ],
)
def test_glb_validation_rejects(mutate: Any, code: str) -> None:
    doc, bin_chunk = split_glb(gio.write_glb(cube_parts(), name="c"))
    mutate(doc)
    with pytest.raises(gio.GlbError) as err:
        data = pack_glb(doc, bin_chunk)
        d2, b2 = gio.parse_glb(data)
        gio.check_document(d2, b2)
        gio.scene_meshes(d2, gio.load_buffers(d2, b2, gio.Limits()))
    assert err.value.code == code


def test_glb_header_checks() -> None:
    good = gio.write_glb(cube_parts(), name="c")
    with pytest.raises(gio.GlbError) as err:
        gio.parse_glb(b"PK\x03\x04" + good[4:])
    assert err.value.code == "unsupported_media_type"
    doc, b = split_glb(good)
    with pytest.raises(gio.GlbError, match="version 1"):
        gio.parse_glb(pack_glb(doc, b, version=1))
    with pytest.raises(gio.GlbError, match="declares"):
        gio.parse_glb(good[:-4])
    bad_json = b"{not json   "
    raw = struct.pack("<II", len(bad_json), 0x4E4F534A) + bad_json
    with pytest.raises(gio.GlbError, match="JSON"):
        gio.parse_glb(struct.pack("<III", 0x46546C67, 2, 12 + len(raw)) + raw)


def test_isolated_inspection(tmp_path: Path) -> None:
    f = tmp_path / "ok.glb"
    f.write_bytes(gio.write_glb(cube_parts(), name="c"))
    info = inspect_glb_isolated(f)
    assert info["dimensions"] == pytest.approx([2.0, 1.0, 4.0]) and info["stats"]["triangles"] == 12
    doc, b = split_glb(f.read_bytes())
    doc["buffers"][0]["uri"] = "file:///etc/passwd"
    bad = tmp_path / "bad.glb"
    bad.write_bytes(pack_glb(doc, b))
    with pytest.raises(UploadError) as err:
        inspect_glb_isolated(bad)
    assert err.value.code == "external_reference" and err.value.status == 422


def test_license_allow_list() -> None:
    assert normalize_license("cc0") == "CC0-1.0" and normalize_license("CC-BY-4.0") == "CC-BY-4.0"
    for bad in ("CC-BY-NC-4.0", "CC-BY-ND-4.0", "unknown", "proprietary"):
        with pytest.raises(UploadError):
            normalize_license(bad)


# ---------------------------------------------------------------- generators
def test_procedural_generator_fits_bbox_and_cache_key() -> None:
    req = AssetRequest(object_name="Yellow Taxi", category="vehicle.car", dimensions=[1.8, 1.45, 4.5])
    out = ProceduralAssetGenerator().generate(req, None)
    _, lo, hi, _ = gio.read_glb_meshes(out.glb)
    assert np.allclose(hi - lo, [1.8, 1.45, 4.5], atol=1e-4) and np.allclose((hi + lo) / 2, 0.0, atol=1e-4)
    assert out.license == "CC0-1.0" and out.model_versions["source"].startswith("lib_")
    same = AssetRequest(object_name="  yellow   taxi ", category="vehicle.car", dimensions=[1.8, 1.45, 4.5])
    assert cache_key(req, "proc-1") == cache_key(same, "proc-1")
    other = AssetRequest(object_name="Yellow Taxi", category="vehicle.car", dimensions=[1.8, 1.45, 4.6])
    assert cache_key(req, "proc-1") != cache_key(other, "proc-1") != cache_key(req, "proc-2")
    odd = ProceduralAssetGenerator().generate(
        AssetRequest(object_name="zorblax", category="prop.generic", dimensions=[1, 2, 3]), None
    )
    assert odd.warnings and np.allclose(
        np.ptp(np.asarray(gio.read_glb_meshes(odd.glb)[1:3]), axis=0), [1, 2, 3]
    )


def test_triposg_without_modal_is_gpu_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.assets.generate.modal_token_configured", lambda: False)
    req = AssetRequest(object_name="car", category="vehicle.car", dimensions=[2, 1.5, 4.5])
    with pytest.raises(AssetError) as err:
        TripoSGGenerator().generate(req, None)
    assert err.value.code == "gpu_unavailable"
    with pytest.raises(AssetError) as err:
        get_generator("Hunyuan3D")
    assert err.value.code == "blocked_model"


# ---------------------------------------------------------------- API
def test_generate_asset_api_cache_and_swap(client: TestClient) -> None:
    pid = make_project(client)
    g = generate(client, pid, "a red car parked on a street next to a streetlamp")
    sid = g["scene_id"]
    car = next(o for o in g["scene"]["objects"] if o["category"].startswith("vehicle."))
    body = {"object_name": car["name"], "category": car["category"], "dimensions": car["dimensions"]}
    r = client.post(f"{API}/assets:generate", json={**body, "scene_id": sid, "object_id": car["id"]})
    assert r.status_code == 202, r.text
    job = wait_job(client, r.json()["job_id"])
    assert job["status"] == "succeeded", job
    res = job["result"]
    assert res["cached"] is False and res["asset_id"].startswith("gen_") and res["scene_version"] == 2
    aid = res["asset_id"]
    ws = client.app.state.ctx.store.ws  # type: ignore[attr-defined]
    assert asset_store.glb_path_for(aid, [asset_store.asset_dir(ws.root)]) is not None
    asset = client.get(f"{API}/assets/{aid}").json()
    assert asset["kind"] == "generated" and asset["license"] == "CC0-1.0"
    glb = client.get(asset["glb_url"])
    assert glb.status_code == 200 and glb.content[:4] == b"glTF"
    v2 = client.get(f"{API}/scenes/{sid}").json()["scene"]
    car2 = next(o for o in v2["objects"] if o["id"] == car["id"])
    assert car2["asset"] == {"kind": "generated", "asset_id": aid}
    for key in ("position", "rotation_deg", "scale", "dimensions"):
        assert car2[key] == car[key], key
    versions = client.get(f"{API}/scenes/{sid}/versions").json()["items"]
    assert [v["source"] for v in versions] == ["generate", "patch"]
    # repeat -> cached
    r = client.post(f"{API}/assets:generate", json=body)
    assert r.status_code == 200 and r.json()["cached"] is True and r.json()["result"]["asset_id"] == aid
    # export lists the generated asset's license
    exp = client.get(f"{API}/scenes/{sid}/export", params={"format": "glb"})
    assert exp.status_code == 200
    doc, _ = gio.parse_glb(exp.content)
    assert any(a["asset_id"] == aid for a in doc["asset"]["extras"]["attributions"])
    # validation
    assert client.post(f"{API}/assets:generate", json={**body, "scene_id": sid}).status_code == 422
    assert client.post(f"{API}/assets:generate", json={**body, "dimensions": [0, 1, 1]}).status_code == 400
    assert client.get(f"{API}/assets/gen_{'0' * 24}").status_code == 404


def test_upload_api(client: TestClient) -> None:
    glb = gio.write_glb(cube_parts(), name="cube")
    files = {"file": ("cube.glb", glb, "model/gltf-binary")}
    r = client.post(f"{API}/assets:upload", files=files, data={"license": "CC0"})
    assert r.status_code == 201, r.text
    a = r.json()
    assert a["asset_id"].startswith("upl_") and a["kind"] == "upload" and a["license"] == "CC0-1.0"
    assert a["dimensions"] == pytest.approx([2.0, 1.0, 4.0]) and a["deduplicated"] is False
    assert client.get(a["glb_url"]).content == glb
    r = client.post(f"{API}/assets:upload", files=files, data={"license": "CC0"})
    assert r.status_code == 200 and r.json()["deduplicated"] is True and r.json()["asset_id"] == a["asset_id"]

    def up(name: str, data: bytes, **form: str) -> Any:
        return client.post(
            f"{API}/assets:upload", files={"file": (name, data, "application/octet-stream")}, data=form
        )

    r = up("x.obj", b"v 0 0 0\n", license="CC0")
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_media_type"
    r = up("x.glb", b"PK\x03\x04" + b"\0" * 40, license="CC0")
    assert r.status_code == 415
    r = up("x.glb", glb, license="CC-BY-NC-4.0")
    assert r.status_code == 422 and r.json()["error"]["code"] == "license_not_allowed"
    r = up("x.glb", glb, license="CC-BY-4.0")
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
    doc, b = split_glb(glb)
    doc["buffers"][0]["uri"] = "http://evil.example/x.bin"
    r = up("ext.glb", pack_glb(doc, b), license="CC-BY-4.0", author="A", source_url="https://example.com/a")
    assert r.status_code == 422 and r.json()["error"]["code"] == "external_reference"
    store_dir = asset_store.asset_dir(client.app.state.ctx.store.ws.root)  # type: ignore[attr-defined]
    assert not list(store_dir.glob("*.partial"))


def test_upload_too_large(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.api.assets.MAX_UPLOAD_BYTES", 1000)
    glb = gio.write_glb(cube_parts(), name="cube") + b""
    big = glb + b"\0" * 2000
    r = client.post(f"{API}/assets:upload", files={"file": ("b.glb", big)}, data={"license": "CC0"})
    assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"
