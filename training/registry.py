"""Model registry (FR-MDL-05, task 7.6): every own model version with data hash, config and eval report.

    .venv/bin/python training/registry.py register --model-id scene-director-qwen3-8b-v1 \
        --base Qwen/Qwen3-8B --task scene_director --adapter modal://director-engine-checkpoints/... \
        --data training/data/v2 --config training/configs/scene_director_qwen3_8b.yaml
    .venv/bin/python training/registry.py list
    .venv/bin/python training/registry.py promote scene-director-qwen3-8b-v1 --to candidate \
        --eval-report eval/reports/x.md

Status flow: draft -> candidate -> production (one production model per task; promoting a new one
demotes the previous to candidate). Promotion to candidate/production needs an eval report file;
the base model must pass the license gate (training/models.py) at registration time.
`register` copies the dataset's system profile and prompt hashes (training/profiles.py) into the entry:
the adapter must be served with exactly that system prompt (compact profile -> the app must send the
compact prompt, not the production planner-v3/editor-v3 text).
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
from typing import Any, Literal  # noqa: E402

from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from training.common import ROOT, sha256_file, sha256_files, sha256_text  # noqa: E402
from training.models import check_base_model  # noqa: E402

REGISTRY_PATH = ROOT / "training" / "registry.json"
REGISTRY_SCHEMA = "model-registry-1"
Status = Literal["draft", "candidate", "production"]
_ORDER = {"draft": 0, "candidate": 1, "production": 2}


class RegistryError(ValueError):
    pass


class ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,80}$")
    task: str
    base: str
    adapter_path: str  # local path or URI (modal://volume/path, hf://repo@rev)
    training_data_hash: str
    config_hash: str
    created_at: str
    eval_report_path: str | None = None
    status: Status = "draft"
    license: str
    notes: str = ""
    metrics: dict[str, float] = Field(default_factory=dict)
    # the system prompt the adapter was trained with; serving must send the same one (training/profiles.py)
    system_profile: str = "full"
    system_prompt_hashes: dict[str, str] = Field(default_factory=dict)


class Registry(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    schema_: str = Field(default=REGISTRY_SCHEMA, alias="schema")
    models: list[ModelEntry] = Field(default_factory=list)

    def get(self, model_id: str) -> ModelEntry | None:
        return next((m for m in self.models if m.model_id == model_id), None)


def load(path: Path = REGISTRY_PATH) -> Registry:
    if not path.is_file():
        return Registry()
    return Registry.model_validate(json.loads(path.read_text(encoding="utf-8")))


def save(reg: Registry, path: Path = REGISTRY_PATH) -> None:
    data = reg.model_dump(mode="json", by_alias=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def data_hash(path: Path) -> str:
    """manifest data_hash of a dataset dir, else the hash of the file(s)."""
    if path.is_dir():
        man = path / "manifest.json"
        if man.is_file():
            return str(json.loads(man.read_text(encoding="utf-8"))["data_hash"])
        return sha256_files(p for p in path.iterdir() if p.is_file())
    return sha256_file(path)


def data_profile(path: Path) -> tuple[str, dict[str, str]]:
    """(system profile, system prompt hashes) recorded in a dataset manifest ("full", {} if unknown)."""
    man = path / "manifest.json" if path.is_dir() else None
    if man is None or not man.is_file():
        return "full", {}
    m = json.loads(man.read_text(encoding="utf-8"))
    return str(m.get("system_profile", "full")), dict(m.get("system_prompt_hashes", {}))


def config_hash(path: Path) -> str:
    """Hash of the canonical JSON of a YAML/JSON config (formatting and comments do not matter)."""
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        import yaml  # type: ignore[import-untyped]

        obj = yaml.safe_load(text)
    else:
        obj = json.loads(text)
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":")))


def register(
    reg: Registry,
    *,
    model_id: str,
    base: str,
    task: str,
    adapter_path: str,
    training_data_hash: str,
    config_hash_: str,
    notes: str = "",
    created_at: str | None = None,
    system_profile: str = "full",
    system_prompt_hashes: dict[str, str] | None = None,
) -> ModelEntry:
    if reg.get(model_id) is not None:
        raise RegistryError(f"model {model_id!r} is already registered")
    lic = check_base_model(base, task)
    entry = ModelEntry(
        model_id=model_id,
        task=task,
        base=base,
        adapter_path=adapter_path,
        training_data_hash=training_data_hash,
        config_hash=config_hash_,
        created_at=created_at or dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        license=lic,
        notes=notes,
        system_profile=system_profile,
        system_prompt_hashes=dict(system_prompt_hashes or {}),
    )
    reg.models.append(entry)
    return entry


def promote(
    reg: Registry,
    model_id: str,
    to: Status,
    *,
    eval_report_path: str | None = None,
    metrics: dict[str, float] | None = None,
    root: Path = ROOT,
) -> ModelEntry:
    m = reg.get(model_id)
    if m is None:
        raise RegistryError(f"unknown model {model_id!r}")
    if eval_report_path is not None:
        m.eval_report_path = eval_report_path
    if metrics:
        m.metrics.update(metrics)
    if _ORDER[to] > _ORDER["draft"]:
        if not m.eval_report_path:
            raise RegistryError(f"promoting {model_id!r} to {to} needs an eval report (FR-MDL-05)")
        rp = Path(m.eval_report_path)
        if not (rp if rp.is_absolute() else root / rp).is_file():
            raise RegistryError(f"eval report {m.eval_report_path!r} does not exist")
    if to == "production":
        for other in reg.models:
            if other.task == m.task and other.status == "production" and other.model_id != model_id:
                other.status = "candidate"
    m.status = to
    return m


def _fmt_table(reg: Registry) -> str:
    rows = ["model_id | task | base | status | data | eval report", "---|---|---|---|---|---"]
    for m in reg.models:
        rows.append(
            f"{m.model_id} | {m.task} | {m.base} | {m.status} | {m.training_data_hash[:19]} | "
            f"{m.eval_report_path or '-'}"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register")
    r.add_argument("--model-id", required=True)
    r.add_argument("--base", required=True)
    r.add_argument("--task", default="scene_director")
    r.add_argument("--adapter", required=True)
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--notes", default="")
    sub.add_parser("list")
    p = sub.add_parser("promote")
    p.add_argument("model_id")
    p.add_argument("--to", choices=["draft", "candidate", "production"], required=True)
    p.add_argument("--eval-report", default=None)
    p.add_argument("--metrics", default=None, help='JSON, e.g. {"json_validity": 99.0}')
    s = sub.add_parser("show")
    s.add_argument("model_id")
    a = ap.parse_args(argv)
    reg = load(a.registry)
    try:
        if a.cmd == "register":
            profile, hashes = data_profile(a.data)
            e = register(
                reg,
                model_id=a.model_id,
                base=a.base,
                task=a.task,
                adapter_path=a.adapter,
                training_data_hash=data_hash(a.data),
                config_hash_=config_hash(a.config),
                notes=a.notes,
                system_profile=profile,
                system_prompt_hashes=hashes,
            )
            save(reg, a.registry)
            print(f"registered {e.model_id} ({e.status}, {e.license}, system profile {e.system_profile})")
        elif a.cmd == "promote":
            metrics: dict[str, Any] = json.loads(a.metrics) if a.metrics else {}
            e = promote(reg, a.model_id, a.to, eval_report_path=a.eval_report, metrics=metrics)
            save(reg, a.registry)
            print(f"{e.model_id} -> {e.status}")
        elif a.cmd == "show":
            e2 = reg.get(a.model_id)
            if e2 is None:
                raise RegistryError(f"unknown model {a.model_id!r}")
            print(json.dumps(e2.model_dump(mode="json"), indent=1))
        else:
            print(_fmt_table(reg))
    except (RegistryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
