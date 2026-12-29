"""Provenance (FR-PLT-06, CMP-04): invisible watermark survives MP4 re-encoding and mild resizing;
C2PA manifest signed with the dev certificate verifies, tampering is detected; sidecar fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import pytest
from pydantic import SecretStr

from app.media.encode import read_video, write_mp4
from app.platform import provenance as pv
from app.platform import watermark as wm
from app.platform.settings import PlatformSettings

U8 = npt.NDArray[np.uint8]


def synth_frames(n: int, w: int, h: int, seed: int = 0) -> list[U8]:
    """Textured, moving content (smooth noise + shapes + sensor noise)."""
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.uniform(0, 255, (h * 2, w * 2, 3)).astype(np.float32), (0, 0), 6)
    base = cv2.normalize(base, None, 20, 235, cv2.NORM_MINMAX)
    out = []
    for i in range(n):
        f = base[i * 2 : i * 2 + h, i * 3 : i * 3 + w].copy()
        cv2.rectangle(f, (w // 10 + i * 4, h // 6), (w // 3 + i * 4, h // 2), (250, 40, 40), -1)
        cv2.circle(f, (w // 2, h // 2), h // 5, (10, 200, 60), -1)
        f += rng.normal(0, 3, f.shape).astype(np.float32)
        out.append(np.asarray(np.clip(f, 0, 255), dtype=np.uint8))
    return out


def test_payload_and_crc() -> None:
    p = wm.make_payload("rnd_01jh0000000000000000000000", "director-engine")
    assert 0 <= p < 2**64 and (p >> 48) == wm.issuer_tag("director-engine")
    bits = wm.payload_bits(p)
    assert len(bits) == wm.CODED_BITS and wm.bits_to_int(bits[:64]) == p
    assert wm.crc16(bits[:64]) == bits[64:]
    with pytest.raises(ValueError):
        wm.payload_bits(-1)


def test_watermark_survives_reencode_and_resize(tmp_path: Path) -> None:
    w, h = 832, 480
    frames = synth_frames(12, w, h)
    payload = wm.make_payload("rnd_test_render", "director-engine")
    marked = [wm.embed_frame(f, payload) for f in frames]
    psnr = float(np.mean([cv2.PSNR(a, b) for a, b in zip(frames, marked, strict=True)]))
    assert psnr > 40.0  # invisible
    clean = wm.detect_frames(frames)
    assert not clean.crc_ok and not clean.detected
    assert wm.detect_frames(marked).payload == payload
    write_mp4(marked, tmp_path / "m.mp4", 24)
    decoded = read_video(tmp_path / "m.mp4")
    det = wm.detect_frames(decoded)
    assert det.detected and det.payload == payload and det.payload_hex() == f"{payload:016x}"
    assert wm.detect_frames(decoded, expected=payload).detected
    assert not wm.detect_frames(decoded, key="another-key").crc_ok
    for scale in (0.75, 0.5, 1.25):
        size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
        resized = [
            np.asarray(cv2.resize(f, size, interpolation=cv2.INTER_AREA), dtype=np.uint8) for f in decoded
        ]
        write_mp4(resized, tmp_path / "r.mp4", 24)
        det = wm.detect_frames(read_video(tmp_path / "r.mp4"))
        assert det.crc_ok and det.payload == payload, scale


def _settings(tmp_path: Path, **kw: Any) -> PlatformSettings:
    base: dict[str, Any] = {
        "c2pa_keys_dir": tmp_path / "keys",
        "watermark_key": SecretStr("director-engine-wm-v1"),
        "c2pa_cert_path": None,
        "c2pa_key_path": None,
    }
    base.update(kw)
    return PlatformSettings(**base)


def _render_record(rid: str = "rnd_01jh0000000000000000000001") -> dict[str, object]:
    return {
        "id": rid,
        "lock_id": "lck_x",
        "shot_id": "shot_1",
        "backend": "fake_local",
        "model_versions": {"fake_local": "fake-1"},
        "tier": "draft",
        "fps": 16,
        "input_hash": "sha256:abc",
    }


def test_label_and_verify_c2pa(tmp_path: Path) -> None:
    st = _settings(tmp_path)
    video = tmp_path / "render" / "video.mp4"
    write_mp4(synth_frames(10, 640, 360), video, 16)
    rec = _render_record()
    res = pv.label_output(video, rec, settings=st, keys_dir=tmp_path / "keys")
    assert res.watermark.embedded and res.watermark.payload is not None
    assert res.c2pa.signed and res.c2pa.status == "signed" and res.c2pa.cert_kind == "dev-self-signed"
    assert any("certificate" in p for p in res.pending)
    assert (video.parent / "provenance.json").is_file()
    assert (tmp_path / "keys" / pv.DEV_KEY).stat().st_mode & 0o077 == 0  # private key not world-readable
    assert not list(video.parent.glob("*.wm.mp4")) and not list(video.parent.glob("*.c2pa.mp4"))
    v = pv.verify_output(video, expected_render_id=str(rec["id"]), settings=st, keys_dir=tmp_path / "keys")
    c = v.c2pa
    assert c["present"] and c["valid"] and c["trusted"] and c["validation_state"] == "Trusted"
    assert "c2pa.created" in c["actions"] and c["ai_generated"]
    assert c["render"]["render_id"] == rec["id"] and c["render"]["model_versions"] == rec["model_versions"]
    assert v.watermark["detected"] and v.watermark["matches_render"] and v.watermark["issuer_match"]
    assert v.ai_generated
    # without the dev CA as trust anchor the signature is valid but untrusted
    untrusted = pv.read_c2pa(video, None)
    assert untrusted["valid"] and not untrusted["trusted"]
    # a different render id does not match the watermark
    other = pv.verify_output(video, expected_render_id="rnd_other", settings=st, keys_dir=tmp_path / "keys")
    assert not other.watermark["matches_render"]
    # tampering breaks the C2PA hash
    data = bytearray(video.read_bytes())
    data[-200] ^= 0xFF
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(bytes(data))
    assert pv.read_c2pa(bad, (tmp_path / "keys" / pv.DEV_CA).read_bytes())["validation_state"] == "Invalid"
    # the certificates are reused
    chain1 = (tmp_path / "keys" / pv.DEV_CERT).read_bytes()
    pv.ensure_dev_certs(tmp_path / "keys")
    assert (tmp_path / "keys" / pv.DEV_CERT).read_bytes() == chain1


def test_unlabelled_video_and_sidecar_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st = _settings(tmp_path)
    plain = tmp_path / "plain.mp4"
    write_mp4(synth_frames(6, 320, 180), plain, 16)
    v = pv.verify_output(plain, settings=st, keys_dir=tmp_path / "keys")
    assert not v.c2pa["present"] and not v.watermark["detected"] and not v.ai_generated

    def boom(*a: object, **k: object) -> str:
        raise RuntimeError("c2pa unavailable")

    monkeypatch.setattr(pv, "_sign_c2pa", boom)
    video = tmp_path / "r2" / "video.mp4"
    write_mp4(synth_frames(6, 320, 180), video, 16)
    res = pv.label_output(video, _render_record("rnd_2"), settings=st, keys_dir=tmp_path / "keys")
    assert not res.c2pa.signed and res.c2pa.status == "sidecar_pending"
    sidecar = Path(str(res.c2pa.sidecar_path))
    manifest = json.loads(sidecar.read_text())["manifest"]
    action = manifest["assertions"][0]["data"]["actions"][0]
    assert action["action"] == "c2pa.created" and action["digitalSourceType"] == pv.TRAINED_ALGORITHMIC_MEDIA
    assert action["softwareAgent"]["name"] == "Director Engine"
    v = pv.verify_output(video, expected_render_id="rnd_2", settings=st, keys_dir=tmp_path / "keys")
    assert v.c2pa.get("sidecar") and v.watermark["detected"]
    off = pv.label_output(video, _render_record(), settings=_settings(tmp_path, provenance_enabled=False))
    assert off.c2pa.status == "disabled" and not off.watermark.embedded
    assert "C2PA" in pv.DISCLOSURE_TEXT and res.summary()["watermark"] == res.watermark.payload
