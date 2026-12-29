"""User .glb uploads (FR-AST-07, NFR-SEC-04): validated in an isolated child process.

The API streams the upload to a temp file (≤ 50 MB, `.glb` name, magic checked in-process), then
`inspect_glb_isolated` runs this module as a separate Python process (`python -I <this file> <path>`)
with a wall-clock timeout and, where the OS supports them, CPU-time / address-space / file-size limits
(`resource.setrlimit`). The child parses the file with our own strict glTF reader (`gltf_io`: magic,
version 2, chunk structure, JSON, no external URIs, node / mesh / vertex limits) and prints one JSON
line: the measured native bounding box and counts, or an error code + message. The parent never parses
untrusted glTF JSON itself.

Declared licenses must be on the allow-list (docs/09: CC0 / CC-BY / permissive, or the user's own work);
CC-BY needs an author and a source URL for attribution.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
CHILD_TIMEOUT_S = 30.0
CHILD_CPU_S = 20
CHILD_MEMORY_BYTES = 1536 * 1024 * 1024
ALLOWED_LICENSES: dict[str, bool] = {  # license -> needs attribution
    "CC0-1.0": False,
    "CC-BY-4.0": True,
    "CC-BY-3.0": True,
    "MIT": True,
    "Apache-2.0": True,
    "BSD-3-Clause": True,
    "own-work": False,  # the uploader created it and grants the project the right to use it
}
_LICENSE_ALIASES = {
    "cc0": "CC0-1.0",
    "cc0-1.0": "CC0-1.0",
    "public domain": "CC0-1.0",
    "cc-by": "CC-BY-4.0",
    "cc-by-4.0": "CC-BY-4.0",
    "cc by 4.0": "CC-BY-4.0",
    "cc-by-3.0": "CC-BY-3.0",
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "bsd-3-clause": "BSD-3-Clause",
    "own-work": "own-work",
    "own work": "own-work",
}


class UploadError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def normalize_license(raw: str) -> str:
    """Canonical license id, or UploadError(422, license_not_allowed)."""
    key = " ".join(raw.strip().lower().split())
    lic = _LICENSE_ALIASES.get(key) or next((k for k in ALLOWED_LICENSES if k.lower() == key), None)
    if lic is None:
        raise UploadError(
            422,
            "license_not_allowed",
            f"License '{raw[:60]}' is not on the allow-list (docs/09). Use one of: "
            f"{', '.join(ALLOWED_LICENSES)}. Non-commercial (NC) or no-derivatives (ND) assets cannot "
            "be used.",
        )
    return lic


def needs_attribution(license_id: str) -> bool:
    return ALLOWED_LICENSES.get(license_id, True)


def _child_env() -> dict[str, str]:
    keep = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "SYSTEMROOT")
    return {k: v for k, v in os.environ.items() if k in keep}


def inspect_glb_isolated(path: Path, *, timeout_s: float = CHILD_TIMEOUT_S) -> dict[str, Any]:
    """Run the validator child on `path`. Returns {"dimensions", "center", "stats", "warnings"}."""
    cmd = [sys.executable, "-I", str(Path(__file__).resolve()), str(path)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=_child_env(),
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise UploadError(
            422, "glb_too_complex", "Validating the .glb took too long; simplify the model."
        ) from exc
    line = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith("{")), "")
    try:
        out: dict[str, Any] = json.loads(line) if line else {}
    except json.JSONDecodeError:
        out = {}
    if out.get("ok") is True:
        return out
    if out.get("ok") is False:
        code = str(out.get("code", "invalid_glb"))
        status = 415 if code == "unsupported_media_type" else 422
        raise UploadError(status, code, str(out.get("message", "The .glb is invalid."))[:500])
    raise UploadError(
        422,
        "invalid_glb",
        "The .glb could not be validated (the checker stopped unexpectedly, e.g. the file needs too much "
        "memory). Simplify or re-export the model.",
    )


# ---------------------------------------------------------------- child process
def _limit_resources() -> None:
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows
        return
    for what, value in (
        ("RLIMIT_CPU", CHILD_CPU_S),
        ("RLIMIT_AS", CHILD_MEMORY_BYTES),
        ("RLIMIT_FSIZE", 0),
        ("RLIMIT_NOFILE", 64),
    ):
        lim = getattr(resource, what, None)
        if lim is None:
            continue
        try:
            _, hard = resource.getrlimit(lim)
            new = value if hard == resource.RLIM_INFINITY else min(value, hard)
            resource.setrlimit(lim, (new, hard))
        except (ValueError, OSError):  # not supported on this OS (e.g. RLIMIT_AS on macOS)
            continue


def _child_main(argv: list[str]) -> int:
    sys.dont_write_bytecode = True
    _limit_resources()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # backend/ (our own code only)
    from app.assets import gltf_io as gio

    try:
        data = Path(argv[0]).read_bytes()
        if len(data) > MAX_UPLOAD_BYTES:
            raise gio.GlbError("The file is larger than 50 MB.", "payload_too_large")
        doc, bin_chunk = gio.parse_glb(data)
        stats = gio.check_document(doc, bin_chunk)
        buffers = gio.load_buffers(doc, bin_chunk, gio.Limits())
        _, lo, hi, warnings = gio.scene_meshes(doc, buffers)
        size = [float(v) for v in (hi - lo)]
        if any(not (s == s) or s < 0 for s in size):  # NaN guard
            raise gio.GlbError("The model's bounding box is invalid.")
        print(
            json.dumps(
                {
                    "ok": True,
                    "dimensions": [round(s, 6) for s in size],
                    "center": [round(float(c), 6) for c in (lo + hi) / 2.0],
                    "stats": stats,
                    "warnings": warnings[:20],
                    "generator": str((doc.get("asset") or {}).get("generator", ""))[:200],
                }
            )
        )
        return 0
    except gio.GlbError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message}))
        return 0
    except MemoryError:
        print(
            json.dumps({"ok": False, "code": "glb_too_complex", "message": "The .glb needs too much memory."})
        )
        return 0
    except Exception as exc:  # any parser crash is reported as an invalid file
        print(
            json.dumps(
                {"ok": False, "code": "invalid_glb", "message": f"Malformed .glb ({type(exc).__name__})."}
            )
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(_child_main(sys.argv[1:]))
