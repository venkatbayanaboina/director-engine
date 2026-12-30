"""Q7 quality benchmark: run the fixed prompt set through the whole pipeline and build a contact sheet.

For every prompt in ``eval/benchmark/prompts.json``: plan the scene (LLM) -> validate -> lock ->
Blender passes -> render, plus (GPU rounds) a plain-prompt baseline of the same shot with the control
switched off (``conditioning_scale`` 0). Everything is written to ``workspace/benchmarks/<round>/``
(git-ignored): per prompt the locked scene, the prompts used, the passes preview, the videos and
start/middle/end frames, and one ``index.html`` contact sheet with blank rating fields (stored in the
browser's localStorage) and the Camera Lock scores.

The pipeline runs in-process through the app's own API routes and job handlers (FastAPI TestClient on
a private workspace under the round folder), so it never touches the dev server's database.

Run from ``backend/``::

    ../.venv/bin/python scripts/run_benchmark.py                       # free: fake executor, configured LLM
    ../.venv/bin/python scripts/run_benchmark.py --llm mock --only city_day
    ../.venv/bin/python scripts/run_benchmark.py --gpu --round r1      # prints the cost, refuses
    ../.venv/bin/python scripts/run_benchmark.py --gpu --round r1 --yes  # real Modal GPU spend

Exit codes: 0 every prompt rendered, 1 some prompt failed, 2 refused / bad arguments.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import re
import shutil
import sys
import threading
import time
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.settings import REPO_ROOT  # noqa: E402

PROMPTS_PATH = BACKEND_DIR / "eval" / "benchmark" / "prompts.json"
DEFAULT_ROOT = REPO_ROOT / "workspace" / "benchmarks"
API = "/api/v1"
ID_RE = re.compile(r"^[a-z0-9_]{1,40}$")
ROUND_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
REQUIRED_KEYS = ("id", "title", "prompt", "plain_prompt")
# Measured on Modal (docs/11, Q-plan): ~45 s per step on H100, 20 steps.
GPU_USD_PER_SHOT = {"draft": 0.50, "standard": 1.17}
GPU_COLD_START_S = 58.0
BASELINE_SUFFIX = "+plain"  # "<backend>+plain:<prompt id>" -> same backend, plain prompt, no control
SHEET_FRAME_WIDTH = 480
PLAN_RETRY_DELAYS_S = (15.0, 45.0)  # retries of the planning call when the LLM is unavailable
LLM_KEY_FIELDS = {"gemini": "gemini_api_key", "anthropic": "anthropic_api_key", "openai": "openai_api_key"}


class BenchError(Exception):
    """A per-prompt failure (recorded in the contact sheet; the run continues)."""


# ---------------------------------------------------------------- prompt set
def load_prompts(path: Path = PROMPTS_PATH) -> dict[str, Any]:
    """Load and check the prompt set. Raises ValueError with every problem found."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    items = data.get("prompts") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: needs a non-empty 'prompts' list")
    seen: set[str] = set()
    for k, item in enumerate(items):
        if not isinstance(item, dict):
            problems.append(f"prompts[{k}] is not an object")
            continue
        for key in REQUIRED_KEYS:
            v = item.get(key)
            if not isinstance(v, str) or not v.strip():
                problems.append(f"prompts[{k}].{key} must be a non-empty string")
        pid = item.get("id")
        if isinstance(pid, str):
            if not ID_RE.match(pid):
                problems.append(f"prompts[{k}].id {pid!r} must match {ID_RE.pattern}")
            if pid in seen:
                problems.append(f"duplicate id {pid!r}")
            seen.add(pid)
        for key in ("prompt", "plain_prompt"):
            v = item.get(key)
            if isinstance(v, str) and len(v) > 1000:
                problems.append(f"prompts[{k}].{key} is longer than 1000 characters")
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return data


def select_prompts(data: dict[str, Any], only: Sequence[str] | None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = list(data["prompts"])
    if not only:
        return items
    wanted = [w.strip() for chunk in only for w in chunk.split(",") if w.strip()]
    known = {p["id"] for p in items}
    unknown = [w for w in wanted if w not in known]
    if unknown:
        raise ValueError(f"unknown prompt id(s): {', '.join(unknown)} (known: {', '.join(sorted(known))})")
    return [p for p in items if p["id"] in wanted]


# ---------------------------------------------------------------- arguments / cost
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    ap.add_argument("--llm", default=None, help="LLM provider for planning (default: the configured one)")
    ap.add_argument("--executor", choices=("fake",), default="fake", help="local executor (CPU, free)")
    ap.add_argument("--gpu", action="store_true", help="render on Modal GPUs (costs money; needs --yes)")
    ap.add_argument("--yes", action="store_true", help="confirm the GPU spend printed by --gpu")
    ap.add_argument("--round", dest="round_name", default=None, help="round name (folder name)")
    ap.add_argument("--only", action="append", default=None, help="prompt ids, comma separated")
    ap.add_argument("--backend", default="wan22_vace", help="video backend (default wan22_vace)")
    ap.add_argument("--tier", choices=sorted(GPU_USD_PER_SHOT), default="standard")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--duration", type=float, default=None, help="shot seconds (default: from prompts.json)")
    ap.add_argument(
        "--baseline",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="also render the plain-prompt baseline (default: on with --gpu, off otherwise)",
    )
    ap.add_argument("--workspace", type=Path, default=DEFAULT_ROOT, help="benchmarks root folder")
    ap.add_argument("--prompts", type=Path, default=PROMPTS_PATH, help=argparse.SUPPRESS)
    ap.add_argument("--fake-blender", action="store_true", help=argparse.SUPPRESS)  # tests only
    ap.add_argument("--job-timeout", type=float, default=None, help="seconds per job")
    return ap.parse_args(argv)


def estimate_gpu_cost(n_prompts: int, tier: str, baseline: bool) -> float:
    shots = n_prompts * (2 if baseline else 1)
    return round(shots * GPU_USD_PER_SHOT[tier], 2)


def cost_message(n_prompts: int, tier: str, baseline: bool) -> str:
    shots = n_prompts * (2 if baseline else 1)
    total = estimate_gpu_cost(n_prompts, tier, baseline)
    res = "480p draft" if tier == "draft" else "720p"
    return (
        f"GPU round: {n_prompts} prompt(s) x {'2 (pipeline + baseline)' if baseline else '1'} = {shots} "
        f"shot(s) of ~5 s at {res}, about ${GPU_USD_PER_SHOT[tier]:.2f} each "
        f"=> estimated ${total:.2f} on Modal (plus ~{GPU_COLD_START_S:.0f} s cold start)."
    )


def resolve_llm(name: str | None) -> tuple[str, str | None]:
    """(provider to use, warning). Falls back to mock when the provider's API key is not set.
    Only checks whether a key is present; never reads it out."""
    from app.llm.settings import load_settings

    s = load_settings()
    chosen = (name or s.provider or "mock").strip().lower()
    field = LLM_KEY_FIELDS.get(chosen)
    if field is not None:
        secret = getattr(s, field, None)
        if secret is None or not secret.get_secret_value().strip():
            return "mock", f"No API key is set for LLM provider {chosen!r}: planning with 'mock' instead."
    return chosen, None


# ---------------------------------------------------------------- baseline backend
class NoControlBackend:
    """The plain-prompt baseline: wraps a video backend, switches its control off
    (``conditioning_scale`` 0) and sends ``prompt`` verbatim instead of the pipeline's shot prompt.

    Workaround: the render API has no conditioning_scale field and ``shot_prompt_override`` only
    replaces the shot sentence inside the template, so the benchmark exposes this wrapper as the backend
    ``<backend>+plain:<prompt id>`` through ``JobServices.backend_factory``."""

    def __init__(self, inner: Any, name: str, prompt: str) -> None:
        self._inner = inner
        self.name = name
        self.prompt = prompt

    def capabilities(self) -> Any:
        return self._inner.capabilities()

    def render(
        self,
        inputs: Any,
        params: Any,
        out_dir: Path,
        progress_cb: Any = None,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        params = params.model_copy(update={"conditioning_scale": 0.0})
        inputs = inputs.model_copy(update={"prompt": self.prompt})
        return self._inner.render(inputs, params, out_dir, progress_cb, cancel_event)


def baseline_backend_name(backend: str, prompt_id: str) -> str:
    return f"{backend}{BASELINE_SUFFIX}:{prompt_id}"


def benchmark_backend_factory(
    base: Callable[[str], Any], plain_prompts: dict[str, str]
) -> Callable[[str], Any]:
    def factory(name: str) -> Any:
        inner, sep, pid = name.partition(BASELINE_SUFFIX + ":")
        if sep and pid in plain_prompts:
            return NoControlBackend(base(inner), name, plain_prompts[pid])
        return base(name)

    return factory


# ---------------------------------------------------------------- media helpers
def extract_frames(video: Path, out_dir: Path, prefix: str) -> list[str]:
    """Start / middle / end frames as JPEGs (relative names inside out_dir)."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        idx = 0
        while True:  # decode sequentially: seeking is unreliable for some encoders
            ok, frame = cap.read()
            if not ok:
                break
            frames.append((idx, frame))
            idx += 1
            if n and idx > n:
                break
    finally:
        cap.release()
    if not frames:
        raise BenchError(f"could not read frames from {video.name}")
    picks = [frames[0], frames[len(frames) // 2], frames[-1]]
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for label, (_, frame) in zip(("start", "middle", "end"), picks, strict=True):
        name = f"{prefix}_{label}.jpg"
        cv2.imwrite(str(out_dir / name), _resize(frame), [cv2.IMWRITE_JPEG_QUALITY, 88])
        names.append(name)
    return names


def _resize(img: Any) -> Any:
    import cv2

    h, w = img.shape[:2]
    if w <= SHEET_FRAME_WIDTH:
        return img
    return cv2.resize(
        img, (SHEET_FRAME_WIDTH, round(h * SHEET_FRAME_WIDTH / w)), interpolation=cv2.INTER_AREA
    )


def pass_thumbnails(pass_dir: Path, out_dir: Path) -> dict[str, str]:
    """Middle frame of the clay / depth / normal passes as JPEGs."""
    import cv2

    out: dict[str, str] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("clay", "depth", "normal"):
        files = sorted((pass_dir / name).glob("frame_*.png"))
        if not files:
            continue
        img = cv2.imread(str(files[len(files) // 2]), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.dtype != "uint8":  # 16-bit depth -> 8-bit for viewing
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
        if img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        rel = f"{name}_mid.jpg"
        cv2.imwrite(str(out_dir / rel), _resize(img), [cv2.IMWRITE_JPEG_QUALITY, 88])
        out[name] = f"passes/{rel}"
    return out


# ---------------------------------------------------------------- the run
class Bench:
    def __init__(self, args: argparse.Namespace, round_dir: Path, llm: str) -> None:
        self.args = args
        self.round_dir = round_dir
        self.llm = llm
        self.gpu = bool(args.gpu)
        self.baseline = bool(args.baseline if args.baseline is not None else args.gpu)
        self.timeout = float(args.job_timeout or (3600.0 if self.gpu else 900.0))

    def run(self, prompts: list[dict[str, Any]], duration_s: float) -> list[dict[str, Any]]:
        with warnings.catch_warnings():  # starlette's TestClient warns about httpx; harmless here
            warnings.simplefilter("ignore")
            from fastapi.testclient import TestClient

        from app.llm.gateway import get_provider
        from app.main import create_app
        from app.platform.settings import get_platform_settings
        from app.settings import Settings
        from app.video.base import get_backend

        executor = "modal" if self.gpu else "fake"
        os.environ["DE_VIDEO_EXECUTOR"] = executor  # read by app.video.executor.get_executor()
        settings = Settings(
            workspace=self.round_dir / "_app_workspace",
            llm_provider=self.llm,
            video_executor=executor,
            web_dist=self.round_dir / "_no_web_dist",
            log_level="WARNING",
            log_json=False,
        )
        platform = get_platform_settings().model_copy(
            update={"auth_enabled": False, "rate_limit_enabled_raw": False, "quotas_enabled_raw": False}
        )
        app = create_app(settings, platform_settings=platform)
        ctx = app.state.ctx
        services = ctx.services
        plain = {p["id"]: p["plain_prompt"] for p in prompts}
        services.backend_factory = benchmark_backend_factory(get_backend, plain)
        llm = self.llm
        services.llm_factory = lambda: get_provider(llm)  # shot prompt writer uses the same provider
        if self.args.fake_blender:
            services.pass_renderer = _fake_pass_renderer()
        results = []
        try:
            with TestClient(app) as client:
                self.client = client
                self.ctx = ctx
                for item in prompts:
                    results.append(self.run_one(item, duration_s))
        finally:
            ctx.runner.shutdown(wait=True)
        return results

    # -------------------------------------------------- one prompt
    def run_one(self, item: dict[str, Any], duration_s: float) -> dict[str, Any]:
        pid = item["id"]
        out = self.round_dir / pid
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        rec: dict[str, Any] = {
            "id": pid,
            "title": item["title"],
            "prompt": item["prompt"],
            "plain_prompt": item["plain_prompt"],
            "camera": item.get("camera"),
            "llm": self.llm,
            "executor": "modal" if self.gpu else "fake",
            "backend": self.args.backend,
            "tier": self.args.tier,
            "seed": self.args.seed,
            "ok": False,
            "error": None,
            "timings_s": {},
            "pipeline": None,
            "baseline": None,
            "baseline_note": None if self.baseline else "skipped (fake executor)",
        }
        print(f"[{pid}] {item['title']}", flush=True)
        try:
            self._pipeline(item, out, rec, duration_s)
            rec["ok"] = rec["pipeline"] is not None and (not self.baseline or rec["baseline"] is not None)
        except BenchError as exc:
            rec["error"] = str(exc)
            print(f"[{pid}] FAILED: {exc}", flush=True)
        except Exception as exc:  # keep going with the other prompts
            rec["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[{pid}] FAILED: {rec['error']}", flush=True)
        (out / "result.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        return rec

    def _pipeline(self, item: dict[str, Any], out: Path, rec: dict[str, Any], duration_s: float) -> None:
        from app.blender.runner import DEFAULT_PASSES

        c = self.client
        t = time.perf_counter()
        project = self._ok(c.post(f"{API}/projects", json={"name": f"bench {item['id']}"}), "create project")
        body: dict[str, Any] = {"prompt": item["prompt"], "options": {"llm_provider": self.llm}}
        if item.get("camera"):
            body["camera_preset"] = item["camera"]
        url = f"{API}/projects/{project['id']}/scenes:generate"
        for delay in (*PLAN_RETRY_DELAYS_S, None):  # provider overload (HTTP 503) is usually brief
            resp = c.post(url, json=body)
            if delay is None or resp.status_code != 503:
                break
            print(f"    plan: LLM unavailable, retrying in {delay:.0f} s", flush=True)
            time.sleep(delay)
        gen = self._ok(resp, "plan")
        rec["timings_s"]["plan"] = round(time.perf_counter() - t, 2)
        rec["plan"] = {k: gen.get(k) for k in ("attempts", "model", "provider")}
        scene_id, version = gen["scene_id"], gen["version"]
        shot = gen["scene"]["shots"][0]
        shot_id = shot["id"]
        rec["shot_id"] = shot_id
        rec["shots_planned"] = len(gen["scene"]["shots"])
        if abs(float(shot["duration_s"]) - duration_s) > 1e-6:
            op = {"op": "update", "target": "shot", "id": shot_id, "set": {"duration_s": duration_s}}
            patched = self._ok(
                c.post(f"{API}/scenes/{scene_id}/patch", json={"base_version": version, "ops": [op]}),
                "set shot duration",
            )
            version = patched["version"]
        (out / "validation.json").write_text(
            json.dumps(gen.get("validation_report"), indent=2), encoding="utf-8"
        )

        lock = self._ok(c.post(f"{API}/scenes/{scene_id}/locks", json={"version": version}), "lock")
        lock_id = lock["lock_id"]
        rec["lock_id"] = lock_id
        full = self._ok(c.get(f"{API}/locks/{lock_id}"), "read lock")
        (out / "scene.json").write_text(json.dumps(full["scene"], indent=2), encoding="utf-8")

        # passes: same settings as the render's own pass request, so the render reuses them
        t = time.perf_counter()
        w, h = full["scene"]["render"]["resolution"]
        passes_body = {"passes": list(DEFAULT_PASSES), "resolution": [w, h], "preview_mp4": True}
        r = c.post(f"{API}/locks/{lock_id}/shots/{shot_id}/passes", json=passes_body)
        started = self._ok(r, "start passes")
        job = started if started.get("cached") else self._wait(started["job_id"], "passes")
        res = job["result"]
        rec["timings_s"]["passes"] = round(time.perf_counter() - t, 2)
        ps = self.ctx.store.get_pass_set(res["pass_set_id"])
        pass_dir = self.ctx.store.ws.abs(ps.dir_path)
        if ps.preview_path:
            shutil.copy2(self.ctx.store.ws.abs(ps.preview_path), out / "passes_preview.mp4")
            rec["passes_preview"] = "passes_preview.mp4"
        rec["pass_thumbs"] = pass_thumbnails(pass_dir, out / "passes")
        rec["passes"] = {
            "frame_count": res["frame_count"],
            "fps": res["fps"],
            "resolution": res["resolution"],
        }

        rec["pipeline"] = self._render(lock_id, shot_id, out, "pipeline", self.args.backend, rec)
        (out / "prompt.txt").write_text(
            "# Planner prompt\n"
            + item["prompt"]
            + "\n\n# Shot prompt used by the pipeline render ("
            + str(rec["pipeline"]["template_version"])
            + ")\n"
            + str(rec["pipeline"]["prompt"])
            + "\n\n# Plain-prompt baseline\n"
            + item["plain_prompt"]
            + "\n",
            encoding="utf-8",
        )
        if self.baseline:
            backend = baseline_backend_name(self.args.backend, item["id"])
            rec["baseline"] = self._render(lock_id, shot_id, out, "baseline", backend, rec)

    def _render(
        self,
        lock_id: str,
        shot_id: str,
        out: Path,
        label: str,
        backend: str,
        rec: dict[str, Any],
    ) -> dict[str, Any]:
        t = time.perf_counter()
        body = {
            "backend": backend,
            "tier": self.args.tier,
            "controls": ["depth"],
            "seed": self.args.seed,
            "auto_retry": {"enabled": False, "max_retries": 0},
            "side_by_side": label == "pipeline",
        }
        url = f"{API}/locks/{lock_id}/shots/{shot_id}/renders"
        started = self._ok(self.client.post(url, json=body), f"start {label} render")
        job = self._wait(started["job_id"], f"{label} render")
        render = self._ok(self.client.get(f"{API}/renders/{job['result']['render_id']}"), "read render")
        rec["timings_s"][label] = round(time.perf_counter() - t, 2)
        ws = self.ctx.store.ws
        rrec = self.ctx.store.get_render(render["render_id"])
        shutil.copy2(ws.abs(rrec.video_path), out / f"{label}.mp4")
        if rrec.side_by_side_path:
            shutil.copy2(ws.abs(rrec.side_by_side_path), out / f"{label}_side_by_side.mp4")
        frames = extract_frames(out / f"{label}.mp4", out / "frames", label)
        return {
            "render_id": render["render_id"],
            "video": f"{label}.mp4",
            "side_by_side": f"{label}_side_by_side.mp4" if rrec.side_by_side_path else None,
            "frames": [f"frames/{f}" for f in frames],
            "prompt": render["prompt"],
            "template_version": render["template_version"],
            "camera_lock": render.get("camera_lock"),
            "scoring_error": (job.get("result") or {}).get("scoring_error"),
            "gpu": render.get("gpu"),
            "resolution": render.get("resolution"),
            "frames_count": render.get("frames"),
            "fps": render.get("fps"),
            "model_versions": render.get("model_versions"),
        }

    # -------------------------------------------------- http helpers
    def _ok(self, resp: Any, what: str) -> dict[str, Any]:
        if resp.status_code >= 400:
            try:
                err = resp.json().get("error", {})
                msg = f"{err.get('code', resp.status_code)}: {err.get('message', resp.text)}"
            except ValueError:
                msg = f"HTTP {resp.status_code}: {resp.text[:300]}"
            raise BenchError(f"{what} failed ({msg})")
        data: dict[str, Any] = resp.json()
        return data

    def _wait(self, job_id: str, what: str) -> dict[str, Any]:
        t0 = time.monotonic()
        last = ""
        while time.monotonic() - t0 < self.timeout:
            job = self._ok(self.client.get(f"{API}/jobs/{job_id}"), f"poll {what}")
            if job["status"] == "succeeded":
                return job
            if job["status"] in ("failed", "cancelled"):
                err = job.get("error") or {}
                raise BenchError(
                    f"{what} {job['status']}: {err.get('code', '')} {err.get('message', '')}".strip()
                )
            stage = str(job.get("stage") or job["status"])
            if stage != last:  # one line per stage, not per progress tick
                print(f"    {what}: {job.get('progress', 0):.0f}% {stage}", flush=True)
                last = stage
            time.sleep(0.25)
        raise BenchError(f"{what} did not finish within {self.timeout:.0f} s")


def _fake_pass_renderer() -> Any:
    """The test suite's ray-cast pass renderer (no Blender). Only for --fake-blender (tests)."""
    from tests.conftest import fake_render_passes

    return fake_render_passes


# ---------------------------------------------------------------- contact sheet
def _e(v: Any) -> str:
    return html.escape("" if v is None else str(v))


def _cls(block: dict[str, Any] | None) -> str:
    cl = (block or {}).get("camera_lock")
    if not cl:
        err = (block or {}).get("scoring_error")
        return f'<span class="muted">Camera Lock: not scored{" — " + _e(err) if err else ""}</span>'
    verdict = "pass" if cl.get("passed") else "below 70"
    parts = [
        f"{label} {_num(cl.get(key), digits)}{unit}"
        for label, key, digits, unit in (
            ("edge F1", "edge_f1", 2, ""),
            ("depth AbsRel", "depth_absrel", 3, ""),
            ("rot", "rot_err_deg", 2, "°"),
            ("pose", "pose_status", 0, ""),
        )
        if cl.get(key) is not None
    ]
    return (
        f'<span class="cls {"ok" if cl.get("passed") else "bad"}">Camera Lock {_num(cl.get("score"), 1)} '
        f'({verdict})</span> <span class="muted">{" · ".join(parts)}</span>'
    )


def _num(v: Any, digits: int) -> str:
    if isinstance(v, int | float) and not isinstance(v, bool):
        return f"{float(v):.{digits}f}"
    return _e(v)


def _rating(key: str) -> str:
    def sel(field: str, label: str) -> str:
        opts = "".join(f'<option value="{n}">{n}</option>' for n in ("", "1", "2", "3", "4", "5"))
        return f'<label>{label} <select data-key="{_e(key)}" data-field="{field}">{opts}</select></label>'

    return (
        f'<div class="rating">{sel("looks", "Looks 1–5")}{sel("camera", "Follows camera 1–5")}'
        f'<input type="text" placeholder="notes" data-key="{_e(key)}" data-field="notes"></div>'
    )


def _variant_row(rec: dict[str, Any], label: str, title: str) -> str:
    block = rec.get(label)
    key = f"{rec['id']}:{label}"
    if block is None:
        note = rec.get(f"{label}_note") or ("failed" if rec.get("error") else "not rendered")
        return (
            f'<div class="variant"><div class="vhead"><b>{title}</b> '
            f'<span class="muted">{_e(note)}</span></div><div class="frames empty">—</div></div>'
        )
    imgs = "".join(
        f'<figure><img loading="lazy" src="{_e(rec["id"])}/{_e(f)}" alt="{title} {cap}">'
        f"<figcaption>{cap}</figcaption></figure>"
        for f, cap in zip(block["frames"], ("start", "middle", "end"), strict=False)
    )
    links = f'<a href="{_e(rec["id"])}/{_e(block["video"])}">video</a>'
    if block.get("side_by_side"):
        links += f' · <a href="{_e(rec["id"])}/{_e(block["side_by_side"])}">side by side</a>'
    gpu = block.get("gpu") or {}
    cost = gpu.get("cost_estimate_usd")
    meta = (
        f"{_e(block.get('resolution'))} · {_e(block.get('frames_count'))} frames @ {_e(block.get('fps'))} fps"
    )
    if cost:
        meta += f" · ${float(cost):.2f}"
    return (
        f'<div class="variant"><div class="vhead"><b>{title}</b> {links} <span class="muted">{meta}</span>'
        f'<br>{_cls(block)}</div><div class="frames">{imgs}</div>{_rating(key)}'
        f'<details><summary>prompt sent to the video model</summary><p class="prompt">{_e(block["prompt"])}'
        f"</p></details></div>"
    )


def build_contact_sheet(round_dir: Path, order: Sequence[str], meta: dict[str, Any]) -> Path:
    records = []
    for pid in order:
        f = round_dir / pid / "result.json"
        if f.is_file():
            records.append(json.loads(f.read_text(encoding="utf-8")))
    cards = []
    for rec in records:
        thumbs = "".join(
            f'<figure><img loading="lazy" src="{_e(rec["id"])}/{_e(p)}" alt="{_e(n)} pass">'
            f"<figcaption>{_e(n)}</figcaption></figure>"
            for n, p in (rec.get("pass_thumbs") or {}).items()
        )
        preview = (
            f' · <a href="{_e(rec["id"])}/passes_preview.mp4">passes preview</a>'
            if rec.get("passes_preview")
            else ""
        )
        err = f'<p class="error">{_e(rec["error"])}</p>' if rec.get("error") else ""
        files = (
            f'<a href="{_e(rec["id"])}/scene.json">scene.json</a> · <a href="{_e(rec["id"])}/prompt.txt">'
            f'prompt.txt</a> · <a href="{_e(rec["id"])}/result.json">result.json</a>{preview}'
        )
        cards.append(
            f'<section class="card" id="{_e(rec["id"])}"><h2>{_e(rec["title"])} '
            f'<span class="muted">{_e(rec["id"])} · camera {_e(rec.get("camera"))}</span></h2>'
            f'<p class="prompt">{_e(rec["prompt"])}</p><p class="muted">{files}</p>{err}'
            f'<div class="variants">{_variant_row(rec, "pipeline", "Pipeline")}'
            f"{_variant_row(rec, 'baseline', 'Baseline (plain prompt, no control)')}</div>"
            + (
                f'<div class="passes"><span class="muted">Passes (middle frame)</span>'
                f'<div class="frames small">{thumbs}</div></div>'
                if thumbs
                else ""
            )
            + "</section>"
        )
    ok = sum(1 for r in records if r.get("ok"))
    cost = sum(
        float(((r.get(v) or {}).get("gpu") or {}).get("cost_estimate_usd") or 0.0)
        for r in records
        for v in ("pipeline", "baseline")
    )
    head = (
        f"Round <b>{_e(meta['round'])}</b> · {_e(meta['created_at'])} · LLM {_e(meta['llm'])} · executor "
        f"{_e(meta['executor'])} · backend {_e(meta['backend'])} · tier {_e(meta['tier'])} · seed "
        f"{_e(meta['seed'])} · {ok}/{len(records)} rendered · GPU cost ${cost:.2f}"
    )
    notes = "".join(f"<li>{_e(n)}</li>" for n in meta.get("notes", []))
    page = TEMPLATE.replace("{{ROUND}}", _e(meta["round"])).replace("{{HEAD}}", head)
    page = page.replace("{{NOTES}}", notes).replace("{{CARDS}}", "\n".join(cards))
    page = page.replace("{{STORAGE_KEY}}", json.dumps(f"bench-ratings:{meta['round']}"))
    out = round_dir / "index.html"
    out.write_text(page, encoding="utf-8")
    return out


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Benchmark {{ROUND}}</title>
<style>
:root { --bg:#f7f7f5; --card:#fff; --fg:#1d1d1f; --muted:#6b6b70; --line:#e2e2e0; --ok:#1a7f37;
  --bad:#c0392b; --accent:#3557d4; }
@media (prefers-color-scheme: dark) { :root { --bg:#151517; --card:#1f1f22; --fg:#ececec; --muted:#9a9aa2;
  --line:#34343a; --ok:#4ac26b; --bad:#ff7b72; --accent:#8fa8ff; } }
* { box-sizing:border-box; }
body { margin:0; padding:16px; background:var(--bg); color:var(--fg);
  font:14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
header { max-width:1500px; margin:0 auto 16px; }
h1 { font-size:20px; margin:0 0 4px; }
h2 { font-size:16px; margin:0 0 6px; }
a { color:var(--accent); }
.muted { color:var(--muted); font-weight:normal; }
.card { max-width:1500px; margin:0 auto 18px; background:var(--card); border:1px solid var(--line);
  border-radius:10px; padding:14px; }
.prompt { margin:4px 0; }
.error { color:var(--bad); font-weight:600; }
.variants { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:8px; }
@media (max-width:900px) { .variants { grid-template-columns:1fr; } }
.variant { border-top:1px solid var(--line); padding-top:8px; min-width:0; }
.frames { display:grid; grid-template-columns:repeat(3, 1fr); gap:6px; margin:6px 0; }
.frames.small { grid-template-columns:repeat(3, minmax(0, 200px)); }
.frames.empty { display:block; color:var(--muted); padding:30px 0; text-align:center;
  border:1px dashed var(--line); border-radius:6px; }
figure { margin:0; min-width:0; }
figure img { width:100%; height:auto; display:block; border-radius:4px; background:#000; }
figcaption { font-size:11px; color:var(--muted); text-align:center; }
.cls.ok { color:var(--ok); font-weight:600; } .cls.bad { color:var(--bad); font-weight:600; }
.rating { display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin:4px 0; }
.rating input[type=text] { flex:1; min-width:120px; padding:3px 6px; background:var(--bg); color:var(--fg);
  border:1px solid var(--line); border-radius:4px; }
select { background:var(--bg); color:var(--fg); border:1px solid var(--line); border-radius:4px; }
.passes { margin-top:8px; }
.toolbar { display:flex; gap:8px; margin-top:8px; flex-wrap:wrap; }
button { background:var(--card); color:var(--fg); border:1px solid var(--line); border-radius:6px;
  padding:4px 10px; cursor:pointer; }
</style></head>
<body>
<header>
<h1>Director Engine benchmark — {{ROUND}}</h1>
<div class="muted">{{HEAD}}</div>
<ul class="muted">{{NOTES}}</ul>
<div class="toolbar"><button id="export">Export ratings (JSON)</button>
<button id="clear">Clear ratings</button><span class="muted" id="saved"></span></div>
</header>
{{CARDS}}
<script>
(function () {
  var KEY = {{STORAGE_KEY}};
  function load() {
    try { return JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { return {}; }
  }
  function save(d) { try { localStorage.setItem(KEY, JSON.stringify(d)); } catch (e) {} }
  var data = load();
  var fields = document.querySelectorAll("[data-key]");
  fields.forEach(function (el) {
    var v = (data[el.dataset.key] || {})[el.dataset.field];
    if (v !== undefined) el.value = v;
    el.addEventListener("change", function () {
      var d = load();
      d[el.dataset.key] = d[el.dataset.key] || {};
      d[el.dataset.key][el.dataset.field] = el.value;
      save(d);
      document.getElementById("saved").textContent = "saved in this browser";
    });
  });
  document.getElementById("export").addEventListener("click", function () {
    var blob = new Blob([JSON.stringify({ round: KEY.slice(14), ratings: load() }, null, 2)],
                        { type: "application/json" });
    var a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "ratings-" + KEY.slice(14) + ".json";
    a.click();
  });
  document.getElementById("clear").addEventListener("click", function () {
    if (!confirm("Clear every rating of this round in this browser?")) return;
    save({});
    fields.forEach(function (el) { el.value = ""; });
  });
})();
</script>
</body></html>
"""


# ---------------------------------------------------------------- main
def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        data = load_prompts(args.prompts)
        prompts = select_prompts(data, args.only)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    baseline = bool(args.baseline if args.baseline is not None else args.gpu)
    if args.gpu:
        if args.tier not in GPU_USD_PER_SHOT:
            print(f"error: unknown tier {args.tier!r}", file=sys.stderr)
            return 2
        print(cost_message(len(prompts), args.tier, baseline), flush=True)
        if not args.yes:
            print("Refusing to spend GPU money without --yes. Nothing was rendered.", file=sys.stderr)
            return 2
    mode = "gpu" if args.gpu else "fake"
    round_name = args.round_name or f"{mode}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    if not ROUND_RE.match(round_name):
        print(f"error: --round must match {ROUND_RE.pattern}", file=sys.stderr)
        return 2
    llm, warning = resolve_llm(args.llm)
    if warning:
        print(f"warning: {warning}", flush=True)
    round_dir = Path(args.workspace).expanduser().resolve() / round_name
    round_dir.mkdir(parents=True, exist_ok=True)
    executor = "modal" if args.gpu else "fake"
    print(
        f"Round {round_name}: {len(prompts)} prompt(s), LLM {llm}, executor {executor}, "
        f"backend {args.backend}, tier {args.tier} -> {round_dir}",
        flush=True,
    )

    t0 = time.perf_counter()
    duration = float(args.duration if args.duration is not None else data.get("duration_s", 5.0))
    results = Bench(args, round_dir, llm).run(prompts, duration)
    notes = []
    if warning:
        notes.append(warning)
    if not args.gpu:
        notes.append(
            "Fake executor: videos are CPU simulations of the control signal, not model output. Use this "
            "round to check scenes, cameras, passes and Camera Lock wiring, not looks."
        )
    if not baseline:
        notes.append("No plain-prompt baseline in this round (rendered only with --gpu or --baseline).")
    meta = {
        "round": round_name,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "llm": llm,
        "executor": "modal" if args.gpu else "fake",
        "backend": args.backend,
        "tier": args.tier,
        "seed": args.seed,
        "prompt_set": data.get("version"),
        "notes": notes,
    }
    summary_path = round_dir / "summary.json"
    prev: dict[str, Any] = {}
    if summary_path.is_file():  # keep earlier prompts of the same round (e.g. after --only)
        prev = {r["id"]: r for r in json.loads(summary_path.read_text(encoding="utf-8")).get("results", [])}
    prev.update({r["id"]: r for r in results})
    order = [p["id"] for p in data["prompts"]]
    summary = {**meta, "results": [prev[i] for i in order if i in prev]}
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sheet = build_contact_sheet(round_dir, order, meta)
    failed = [r["id"] for r in results if not r["ok"]]
    print(
        f"Done in {time.perf_counter() - t0:.0f} s: {len(results) - len(failed)}/{len(results)} ok"
        + (f" (failed: {', '.join(failed)})" if failed else "")
        + f"\nContact sheet: {sheet}",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
