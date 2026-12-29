"""JobRunner tests (FR-PLT-01, NFR-REL-01/02, NFR-OBS-02): lifecycle, cancel, retry, restart."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.blender.runner import BlenderFailedError
from app.jobs.events import EventBus
from app.jobs.runner import JobContext, JobError, JobRunner, classify
from app.main import create_app
from app.settings import Settings
from app.store import open_store
from app.store.repo import Store
from tests.conftest import fake_render_passes
from tests.test_api_renders import short_scene_lock, wait_job
from tests.test_api_scenes import API


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return open_store(tmp_path / "ws")


def make_runner(store: Store, handlers: dict[str, Any]) -> JobRunner:
    return JobRunner(store, EventBus(), handlers)


def test_success_records_result_progress_and_gpu(store: Store) -> None:
    def work(ctx: JobContext) -> dict[str, Any]:
        ctx.progress(50, "half")
        ctx.add_gpu("H100", 10.0, 0.01, 2.0)
        ctx.add_gpu("H100", 5.0, 0.005)
        return {"ok": True}

    runner = make_runner(store, {"render": work})
    job_id = runner.submit("render", {"x": 1}, project_id=None)
    rec = runner.wait(job_id, timeout=10)
    assert rec.status == "succeeded" and rec.result == {"ok": True} and rec.progress == 100.0
    assert rec.gpu_type == "H100" and rec.gpu_seconds == 15.0 and rec.cost_estimate == 0.015
    assert rec.cold_start_s == 2.0 and rec.attempts == 1 and rec.started_at and rec.finished_at
    runner.shutdown(wait=True)


def test_infrastructure_errors_retry_once_model_errors_do_not(store: Store) -> None:
    calls = {"infra": 0, "model": 0, "always": 0}

    def infra(ctx: JobContext) -> dict[str, Any]:
        calls["infra"] += 1
        if calls["infra"] == 1:
            raise BlenderFailedError("Blender crashed")
        return {"attempt": ctx.attempt}

    def model(ctx: JobContext) -> dict[str, Any]:
        calls["model"] += 1
        raise JobError("render_failed", "The model produced garbage.")

    def always(ctx: JobContext) -> dict[str, Any]:
        calls["always"] += 1
        raise TimeoutError("worker timed out")

    runner = make_runner(store, {"passes": infra, "render": model, "score": always})
    a = runner.wait(runner.submit("passes", {}), timeout=10)
    assert a.status == "succeeded" and a.attempts == 2 and a.result == {"attempt": 2}
    b = runner.wait(runner.submit("render", {}), timeout=10)
    assert b.status == "failed" and calls["model"] == 1 and b.error is not None
    assert b.error["code"] == "render_failed" and b.error["message"] == "The model produced garbage."
    c = runner.wait(runner.submit("score", {}), timeout=10)
    assert c.status == "failed" and calls["always"] == 2 and c.error is not None
    assert c.error["code"] == "infrastructure_error" and "Retry" in c.error["message"]
    runner.shutdown(wait=True)


def test_cancel_running_and_queued_jobs_then_retry(store: Store) -> None:
    started = threading.Event()

    def slow(ctx: JobContext) -> dict[str, Any]:
        started.set()
        while not ctx.cancel.wait(0.01):
            pass
        ctx.check_cancelled()
        return {}

    runner = JobRunner(store, EventBus(), {"passes": slow}, max_blender=1)
    first = runner.submit("passes", {"n": 1})
    second = runner.submit("passes", {"n": 2})  # queued behind the first (1 Blender worker)
    assert started.wait(5)
    assert store.get_job(first).status == "running" and store.get_job(second).status == "queued"
    assert runner.cancel(second).status == "cancelled"
    runner.cancel(first)
    assert runner.wait(first, timeout=10).status == "cancelled"
    assert runner.wait(second, timeout=10).status == "cancelled"

    runner.handlers["passes"] = lambda ctx: {"n": ctx.payload["n"]}
    new_id = runner.retry(first)
    rec = runner.wait(new_id, timeout=10)
    assert rec.status == "succeeded" and rec.retry_of == first and rec.result == {"n": 1}
    with pytest.raises(ValueError):
        runner.retry(new_id)  # succeeded jobs are not retried
    runner.shutdown(wait=True)


def test_restart_marks_running_jobs_failed(api_settings: Settings) -> None:
    store = open_store(api_settings.workspace_dir)
    running = store.create_job("render", {}, project_id=None, status="running")
    queued = store.create_job("passes", {}, project_id=None)
    done = store.create_job("score", {}, project_id=None, status="succeeded")
    app = create_app(api_settings)  # a new server process on the same workspace
    try:
        s = app.state.ctx.store
        for job in (running, queued):
            rec = s.get_job(job.id)
            assert rec.status == "failed" and rec.error is not None
            assert rec.error["code"] == "server_restarted" and "Retry" in rec.error["message"]
        assert s.get_job(done.id).status == "succeeded"
    finally:
        app.state.ctx.runner.shutdown(wait=True)


def test_classify() -> None:
    ev = threading.Event()
    assert classify(BlenderFailedError("x"), ev).retryable is True
    assert classify(JobError("bad", "m"), ev).retryable is False
    assert classify(ValueError("x"), ev).code == "job_failed"
    ev.set()
    assert classify(RuntimeError("x"), ev).cancelled is True


def test_job_api_cancel_and_retry(client: TestClient) -> None:
    gate = threading.Event()
    started = threading.Event()

    def blocking(scene: Any, shot_id: str, out_dir: Path, **kw: Any) -> Any:
        started.set()
        cancel: threading.Event = kw["cancel"]
        while not cancel.is_set() and not gate.is_set():
            time.sleep(0.01)
        return fake_render_passes(scene, shot_id, out_dir, **kw)

    client.app.state.ctx.services.pass_renderer = blocking  # type: ignore[attr-defined]
    pid, _, lock_id, shot_id = short_scene_lock(client)
    r = client.post(f"{API}/locks/{lock_id}/shots/{shot_id}/passes", json={})
    job_id = r.json()["job_id"]
    assert started.wait(10)
    r = client.post(f"{API}/jobs/{job_id}/cancel")
    assert r.status_code == 202 and r.json()["id"] == job_id
    job = wait_job(client, job_id)
    assert job["status"] == "cancelled"
    assert client.post(f"{API}/jobs/{job_id}/cancel").status_code == 409
    gate.set()
    r = client.post(f"{API}/jobs/{job_id}/retry")
    assert r.status_code == 202
    new = wait_job(client, r.json()["job_id"])
    assert new["status"] == "succeeded" and new["retry_of"] == job_id
    r = client.post(f"{API}/jobs/{new['id']}/retry")
    assert r.status_code == 409 and r.json()["error"]["code"] == "job_not_retryable"
    assert client.get(f"{API}/jobs/job_nope").status_code == 404
    statuses = {j["status"] for j in client.get(f"{API}/projects/{pid}/jobs").json()["items"]}
    assert statuses == {"cancelled", "succeeded"}
