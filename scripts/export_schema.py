"""Export JSON Schemas from the Pydantic models (NFR-MNT-04).

Usage: .venv/bin/python scripts/export_schema.py
Writes backend/app/schemas/generated/*.schema.json, consumed by frontend `npm run gen:types`
and by the LLM gateway (structured output).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.schemas.patch import ChatEditResult, ScenePatch  # noqa: E402
from app.schemas.report import ValidationReport  # noqa: E402
from app.schemas.scene import SceneGraph  # noqa: E402

OUT = ROOT / "backend" / "app" / "schemas" / "generated"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    models: dict[str, type[BaseModel]] = {
        "scene": SceneGraph,
        "patch": ScenePatch,
        "chat_edit_result": ChatEditResult,
        "validation_report": ValidationReport,
    }
    for name, model in models.items():
        schema = model.model_json_schema()
        (OUT / f"{name}.schema.json").write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n")
        print(f"wrote {name}.schema.json")


if __name__ == "__main__":
    main()
