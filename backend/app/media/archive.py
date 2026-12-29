"""Zip a pass set for download (FR-PRJ-04)."""

from __future__ import annotations

import zipfile
from pathlib import Path

from app.media.passes import PASS_KINDS, PassSet

_FIXED_DATE = (2026, 1, 1, 0, 0, 0)  # deterministic archives: same passes → same bytes


def zip_pass_set(pass_dir: Path, out_zip: Path, include_preview: bool = True) -> Path:
    """Write ``camera.json`` + every pass frame (+ preview.mp4 if present) into a zip.

    PNGs are already compressed, so entries are STORED; camera.json is DEFLATED.
    """
    ps = PassSet(pass_dir)
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_zip.with_suffix(".partial.zip")
    root = ps.dir
    with zipfile.ZipFile(tmp, "w") as zf:
        _add(zf, root / "camera.json", "camera.json", zipfile.ZIP_DEFLATED)
        for kind in PASS_KINDS:
            folder = root / kind
            if not folder.is_dir():
                continue
            for f in sorted(folder.glob("frame_*.png")):
                _add(zf, f, f"{kind}/{f.name}", zipfile.ZIP_STORED)
        preview = root / "preview.mp4"
        if include_preview and preview.is_file():
            _add(zf, preview, "preview.mp4", zipfile.ZIP_STORED)
    tmp.replace(out_zip)
    return out_zip


def _add(zf: zipfile.ZipFile, src: Path, arcname: str, compress: int) -> None:
    info = zipfile.ZipInfo(arcname, date_time=_FIXED_DATE)
    info.compress_type = compress
    info.external_attr = 0o644 << 16
    zf.writestr(info, src.read_bytes())
