"""Model comparison on EV-1/EV-2 (task 7.3, FR-MDL-03): two providers side by side.

Usage (repo root):
  .venv/bin/python eval/model_compare.py --a mock --b openai_compatible [--suites ev1,ev2] [--limit N]
      [--prices prices.json] [--out eval/reports/compare_x.md]

Each provider runs the eval/scorer.py pipeline functions (`run_ev1_item`, `run_ev2_item`, aggregation)
unchanged, through a metering wrapper that records every LLM call (latency, tokens). The report has
validity, spatial validity, object recall, framing, edit accuracy, LLM-call latency p50/p95 and cost
per call from a price table:
  {"<provider>[/<model>]": {"usd_per_1m_input": x, "usd_per_1m_output": y}}      hosted API
  {"<provider>[/<model>]": {"gpu_usd_per_s": x, "concurrency": n}}               self-hosted GPU
No hosted-API prices are built in (they change; pass --prices). The verdict applies FR-MDL-03:
B "matches or beats" A when its JSON validity (and edit accuracy) is ≥ A's, with lower p50 latency
or lower cost per call.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

COMPARE_VERSION = "compare-1"
DEFAULT_PRICES: dict[str, dict[str, float]] = {
    "mock": {"usd_per_1m_input": 0.0, "usd_per_1m_output": 0.0},
    # own vLLM server on a Modal L40S ($0.000542/s), ~8 concurrent requests (estimate, measure in P7)
    "openai_compatible": {"gpu_usd_per_s": 0.000542, "concurrency": 8.0},
}
HIGHER_BETTER = (
    "json_validity",
    "spatial_validity",
    "prefix_spatial_validity",
    "object_recall",
    "framing_pass_rate",
    "env_expectation",
    "edit_accuracy",
    "edit_patch_applied",
)
LOWER_BETTER = ("llm_latency_p50_ms", "llm_latency_p95_ms", "usd_per_call", "mean_attempts")


def load_scorer() -> ModuleType:
    name = "de_eval_scorer"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, EVAL_DIR / "scorer.py")
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError("cannot load eval/scorer.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass
class Call:
    schema: str
    latency_ms: float
    wall_ms: float
    input_tokens: int
    output_tokens: int
    ok: bool


@dataclass
class MeteredProvider:
    """Wraps an LLMProvider and records every generate_json call."""

    inner: Any
    calls: list[Call] = field(default_factory=list)

    @property
    def name(self) -> str:
        return str(getattr(self.inner, "name", "unknown"))

    @property
    def model(self) -> str:
        return str(getattr(self.inner, "model", ""))

    def generate_json(
        self,
        system: str,
        user: str,
        json_schema: dict[str, Any],
        *,
        schema_name: str,
        max_tokens: int,
        temperature: float,
    ) -> Any:
        t0 = time.perf_counter()
        try:
            res = self.inner.generate_json(
                system,
                user,
                json_schema,
                schema_name=schema_name,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        except Exception:
            wall = (time.perf_counter() - t0) * 1000.0
            self.calls.append(Call(schema_name, wall, wall, 0, 0, False))
            raise
        wall = (time.perf_counter() - t0) * 1000.0
        self.calls.append(
            Call(
                schema_name,
                float(res.latency_ms) or wall,
                wall,
                int(res.input_tokens),
                int(res.output_tokens),
                True,
            )
        )
        return res


def price_for(prices: dict[str, dict[str, float]], provider: str, model: str) -> dict[str, float] | None:
    return prices.get(f"{provider}/{model}") or prices.get(provider)


def call_cost(call: Call, price: dict[str, float] | None) -> float | None:
    if price is None:
        return None
    if "gpu_usd_per_s" in price:
        return call.wall_ms / 1000.0 * price["gpu_usd_per_s"] / max(price.get("concurrency", 1.0), 1.0)
    return (
        call.input_tokens * price.get("usd_per_1m_input", 0.0)
        + call.output_tokens * price.get("usd_per_1m_output", 0.0)
    ) / 1e6


def call_stats(calls: list[Call], price: dict[str, float] | None) -> dict[str, Any]:
    sc = load_scorer()
    lat = [c.latency_ms for c in calls]
    costs = [call_cost(c, price) for c in calls]
    known = [c for c in costs if c is not None]
    return {
        "calls": len(calls),
        "failed_calls": sum(1 for c in calls if not c.ok),
        "llm_latency_p50_ms": sc._r3(sc.percentile(lat, 50)),
        "llm_latency_p95_ms": sc._r3(sc.percentile(lat, 95)),
        "mean_input_tokens": round(sum(c.input_tokens for c in calls) / len(calls), 1) if calls else None,
        "mean_output_tokens": round(sum(c.output_tokens for c in calls) / len(calls), 1) if calls else None,
        "usd_per_call": round(sum(known) / len(known), 6) if known and len(known) == len(costs) else None,
        "usd_total": round(sum(known), 6) if known and len(known) == len(costs) else None,
    }


def run_provider(provider: Any, suites: list[str], limit: int | None) -> dict[str, Any]:
    sc = load_scorer()
    out: dict[str, Any] = {"provider": provider.name, "model": provider.model, "suites": {}}
    prompts = {r["id"]: r for r in sc.load_jsonl(EVAL_DIR / sc.SUITE_FILES["ev1"])}
    for suite in suites:
        rows = sc.load_jsonl(EVAL_DIR / sc.SUITE_FILES[suite])
        rows = rows[:limit] if limit else rows
        start = len(provider.calls)
        items: list[dict[str, Any]] = []
        if suite == "ev1":
            judge = sc.HeuristicJudge()
            for row in rows:
                res = sc.run_ev1_item(row, provider, judge)
                if not res.get("json_valid"):
                    res["recall_required_total"] = sum(
                        int(r.get("count", 1)) for r in row.get("required_objects", [])
                    )
                items.append(res)
            metrics = sc.aggregate_ev1(items)
        else:
            planner = importlib.import_module("app.scene.planner")
            cache: dict[str, tuple[Any, str | None]] = {}
            for row in rows:
                if row["ev1_id"] not in cache:
                    try:
                        plan = planner.generate_scene(
                            prompts[row["ev1_id"]]["prompt"], provider=provider, scene_id="scn_eval"
                        )
                        cache[row["ev1_id"]] = (plan.scene, None)
                    except Exception as e:
                        cache[row["ev1_id"]] = (None, f"{type(e).__name__}: {str(e)[:200]}")
                base, err = cache[row["ev1_id"]]
                items.append(sc.run_ev2_item(row, base, err, provider))
            metrics = sc.aggregate_ev2(items)
        out["suites"][suite] = {"metrics": metrics, "calls": provider.calls[start:], "n": len(items)}
    return out


def _flat(run: dict[str, Any], prices: dict[str, dict[str, float]]) -> dict[str, Any]:
    price = price_for(prices, run["provider"], run["model"])
    flat: dict[str, Any] = {}
    all_calls: list[Call] = []
    for suite, data in run["suites"].items():
        for k, v in data["metrics"].items():
            if isinstance(v, int | float) or v is None:
                flat[k] = v
        all_calls += data["calls"]
        flat[f"{suite}_n"] = data["n"]
    flat.update(call_stats(all_calls, price))
    return flat


def verdict(a: dict[str, Any], b: dict[str, Any]) -> str:
    def ge(k: str) -> bool:
        return a.get(k) is None or (b.get(k) is not None and b[k] >= a[k])

    def lt(k: str, margin: float) -> bool:
        return a.get(k) is not None and b.get(k) is not None and b[k] < a[k] * (1.0 - margin)

    quality = ge("json_validity") and ge("edit_accuracy")
    cheaper = lt("llm_latency_p50_ms", 0.1) or lt("usd_per_call", 0.0)  # latency: ≥ 10% lower
    if quality and cheaper:
        return "B matches or beats A on validity with lower latency or cost (FR-MDL-03 met)"
    if quality:
        return "B matches A on validity but is not faster or cheaper (FR-MDL-03 not met)"
    return "B is below A on validity (FR-MDL-03 not met)"


def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def render_markdown(report: dict[str, Any]) -> str:
    a, b = report["a"], report["b"]
    fa, fb = report["metrics"]["a"], report["metrics"]["b"]
    lines = [
        f"# Model comparison — {report['created_at']}",
        "",
        f"A = `{a['provider']}` / `{a['model']}`  ·  B = `{b['provider']}` / `{b['model']}`  ",
        f"suites: {', '.join(report['suites'])} · limit: {report['limit']} · "
        f"dataset {report['dataset_version']} · "
        f"{report['compare_version']} / {report['scorer_version']}",
        "",
        "| metric | A | B | better |",
        "|---|---|---|---|",
    ]
    keys = [
        k
        for k in (
            *HIGHER_BETTER,
            *LOWER_BETTER,
            "ttfb_p50_s",
            "edit_latency_p50_s",
            "mean_output_tokens",
            "usd_total",
        )
        if k in fa or k in fb
    ]
    for k in keys:
        va, vb = fa.get(k), fb.get(k)
        better = ""
        if va is not None and vb is not None and va != vb:
            if k in HIGHER_BETTER:
                better = "B" if vb > va else "A"
            elif k in LOWER_BETTER or k.endswith(("_s", "_ms")):
                better = "B" if vb < va else "A"
        lines.append(f"| {k} | {_fmt(va)} | {_fmt(vb)} | {better} |")
    lines += ["", f"**Verdict:** {report['verdict']}", ""]
    if fa.get("usd_per_call") is None or fb.get("usd_per_call") is None:
        lines.append("Cost per call is n/a where no price is configured (pass --prices).")
    return "\n".join(lines) + "\n"


def compare(
    provider_a: Any,
    provider_b: Any,
    *,
    suites: list[str] | None = None,
    limit: int | None = None,
    prices: dict[str, dict[str, float]] | None = None,
    out_dir: Path | None = None,
    out_md: Path | None = None,
) -> dict[str, Any]:
    sc = load_scorer()
    suites = suites or ["ev1", "ev2"]
    table = {**DEFAULT_PRICES, **(prices or {})}
    ma, mb = MeteredProvider(provider_a), MeteredProvider(provider_b)
    ra, rb = run_provider(ma, suites, limit), run_provider(mb, suites, limit)
    fa, fb = _flat(ra, table), _flat(rb, table)
    prompt_version, validator_version = sc._versions()
    report: dict[str, Any] = {
        "compare_version": COMPARE_VERSION,
        "scorer_version": sc.SCORER_VERSION,
        "dataset_version": sc.dataset_version(),
        "prompt_version": prompt_version,
        "validator_version": validator_version,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "suites": suites,
        "limit": limit,
        "a": {"provider": ra["provider"], "model": ra["model"]},
        "b": {"provider": rb["provider"], "model": rb["model"]},
        "metrics": {"a": fa, "b": fb},
        "verdict": verdict(fa, fb),
    }
    md = out_md
    if md is None:
        stamp = dt.date.today().isoformat()
        md = (out_dir or EVAL_DIR / "reports") / f"{stamp}_compare_{ra['provider']}_vs_{rb['provider']}.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(render_markdown(report), encoding="utf-8")
    md.with_suffix(".json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    report["report_path"] = str(md)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="mock", help="baseline provider (e.g. the MVP hosted API)")
    ap.add_argument("--b", default="openai_compatible", help="candidate provider (e.g. own vLLM model)")
    ap.add_argument("--suites", default="ev1,ev2")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--prices", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    gateway = importlib.import_module("app.llm.gateway")
    prices = json.loads(a.prices.read_text(encoding="utf-8")) if a.prices else None
    rep = compare(
        gateway.get_provider(a.a),
        gateway.get_provider(a.b),
        suites=[s.strip() for s in a.suites.split(",") if s.strip()],
        limit=a.limit,
        prices=prices,
        out_md=a.out,
    )
    print(f"wrote {rep['report_path']}")
    print(rep["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
