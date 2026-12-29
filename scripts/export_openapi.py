"""Export the REST API's OpenAPI document (FR-PLT-10) to docs/openapi.json.

Usage: .venv/bin/python scripts/export_openapi.py [--out PATH] [--check]
The app is built in a throw-away temporary workspace with auth enabled, so the document carries the
production security schemes (bearer session token / API key), tags and the Idempotency-Key header.
`--check` exits 1 when the committed file is out of date (for CI).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from pydantic import SecretStr  # noqa: E402

from app.main import create_app  # noqa: E402
from app.platform.settings import PlatformSettings  # noqa: E402
from app.settings import Settings  # noqa: E402

DEFAULT_OUT = ROOT / "docs" / "openapi.json"


def build_document() -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="de-openapi-") as tmp:
        settings = Settings(workspace=Path(tmp) / "ws", web_dist=Path(tmp) / "no-web", log_level="WARNING")
        app = create_app(
            settings,
            platform_settings=PlatformSettings(
                auth_enabled=True, signed_url_secret=SecretStr("export-only-" * 4)
            ),
        )
        try:
            doc: dict[str, object] = app.openapi()
        finally:
            app.state.ctx.runner.shutdown(wait=True)
            app.state.ctx.store.db.close()
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true", help="fail if the file on disk differs")
    args = ap.parse_args(argv)
    text = json.dumps(build_document(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    out: Path = args.out
    if args.check:
        current = out.read_text(encoding="utf-8") if out.is_file() else ""
        if current != text:
            print(f"{out} is out of date — run scripts/export_openapi.py", file=sys.stderr)
            return 1
        print(f"{out} is up to date")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text) // 1024} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
