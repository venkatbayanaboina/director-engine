"""MCP server (FR-PLT-11): JSON-RPC handling, tool schemas, tool calls against an in-process fake
REST API (httpx.MockTransport), and a stdio round trip of `python -m app.mcp`."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

from app.mcp.server import INVALID_PARAMS, METHOD_NOT_FOUND, PARSE_ERROR, TOOLS, DirectorApi, McpServer

BACKEND = Path(__file__).resolve().parents[1]
EXTRA_TOOLS = [
    "wait_job",
    "cancel_job",
    "retry_job",
    "list_jobs",
    "health",
    "list_projects",
    "get_project",
    "list_versions",
    "patch_scene",
    "revert_scene",
    "apply_camera_preset",
    "validate_scene",
    "export_camera",
    "list_backends",
    "list_renders",
    "score_render",
    "list_upscalers",
    "upscale_render",
    "get_provenance",
    "stitch_sequence",
    "get_sequence",
    "rerender_changed",
]


class FakeApi:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any, dict[str, str]]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body: Any = json.loads(request.content) if request.content else {}
        self.calls.append((request.method, request.url.path, body, dict(request.headers)))
        p, m = request.url.path, request.method
        if m == "POST" and p == "/api/v1/projects":
            return httpx.Response(201, json={"id": "prj_1", "name": body["name"]})
        if m == "POST" and p.endswith("/scenes:generate"):
            return httpx.Response(
                201, json={"scene_id": "scn_1", "version": 1, "scene": {"shots": [{"id": "shot_1"}]}}
            )
        if m == "GET" and p == "/api/v1/scenes/scn_1":
            return httpx.Response(200, json={"scene_id": "scn_1", "version": 3})
        if m == "POST" and p == "/api/v1/scenes/scn_1/chat-edit":
            return httpx.Response(200, json={"scene_id": "scn_1", "version": body["base_version"] + 1})
        if m == "POST" and p == "/api/v1/scenes/scn_1/locks":
            return httpx.Response(201, json={"lock_id": "lck_1"})
        if m == "POST" and p.endswith("/passes"):
            return httpx.Response(202, json={"job_id": "job_p", "cached": False, "status": "queued"})
        if m == "POST" and p.endswith("/renders"):
            return httpx.Response(202, json={"job_id": "job_r", "seed": 5, "status": "queued"})
        if m == "GET" and p == "/api/v1/jobs/job_r":
            return httpx.Response(
                200, json={"id": "job_r", "status": "succeeded", "result": {"render_id": "rnd_1"}}
            )
        if m == "GET" and p == "/api/v1/renders/rnd_1":
            return httpx.Response(200, json={"render_id": "rnd_1", "camera_lock": {"score": 91.0}})
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "nope", "details": []}})


def make_server(api_key: str | None = "de_test_abc") -> tuple[McpServer, FakeApi]:
    fake = FakeApi()
    api = DirectorApi("http://testserver/api/v1", api_key, transport=httpx.MockTransport(fake))
    return McpServer(api), fake


def rpc(server: McpServer, method: str, params: Any = None, id_: int = 1) -> dict[str, Any]:
    msg: dict[str, Any] = {"jsonrpc": "2.0", "id": id_, "method": method}
    if params is not None:
        msg["params"] = params
    resp = server.handle(msg)
    assert resp is not None
    return resp


def call(server: McpServer, name: str, args: dict[str, Any]) -> dict[str, Any]:
    r = rpc(server, "tools/call", {"name": name, "arguments": args})
    assert "result" in r, r
    res: dict[str, Any] = r["result"]
    return res


def test_initialize_and_list() -> None:
    s, _ = make_server()
    r = rpc(
        s, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t"}}
    )
    assert r["result"]["protocolVersion"] == "2025-03-26"
    assert r["result"]["capabilities"] == {"tools": {"listChanged": False}}
    assert r["result"]["serverInfo"]["name"] == "director-engine"
    assert (
        rpc(s, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-06-18"
    )
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None and s.initialized
    assert rpc(s, "ping")["result"] == {}
    tools = rpc(s, "tools/list")["result"]["tools"]
    names = [t["name"] for t in tools]
    assert names == [
        "generate_scene",
        "get_scene",
        "chat_edit",
        "lock_scene",
        "render_passes",
        "render_shot",
        "get_job",
        "get_render",
        *EXTRA_TOOLS,
    ]
    for t in tools:
        sch = t["inputSchema"]
        assert sch["type"] == "object" and sch["additionalProperties"] is False and t["description"]
        assert set(sch["required"]) <= set(sch["properties"])
        ann = t["annotations"]
        assert ann["destructiveHint"] is False and isinstance(ann["readOnlyHint"], bool)
    assert len(TOOLS) == 8 + len(EXTRA_TOOLS)
    by_name = {t["name"]: t["annotations"] for t in tools}
    assert by_name["get_render"]["readOnlyHint"] and by_name["list_upscalers"]["readOnlyHint"]
    for costly in ("render_shot", "upscale_render", "rerender_changed", "retry_job"):
        assert by_name[costly]["openWorldHint"] and not by_name[costly]["readOnlyHint"]


def test_jsonrpc_errors() -> None:
    s, _ = make_server()
    assert json.loads(s.handle_raw("{not json") or "")["error"]["code"] == PARSE_ERROR
    assert rpc(s, "nope/method")["error"]["code"] == METHOD_NOT_FOUND
    assert rpc(s, "tools/call", {"name": "missing_tool"})["error"]["code"] == INVALID_PARAMS
    r = rpc(s, "tools/call", {"name": "get_job", "arguments": {}})
    assert r["error"]["code"] == INVALID_PARAMS and "job_id" in r["error"]["message"]
    r = rpc(
        s,
        "tools/call",
        {"name": "render_shot", "arguments": {"lock_id": "l", "shot_id": "s", "tier": "ultra"}},
    )
    assert r["error"]["code"] == INVALID_PARAMS
    r = rpc(s, "tools/call", {"name": "get_job", "arguments": {"job_id": "j", "extra": 1}})
    assert r["error"]["code"] == INVALID_PARAMS
    assert s.handle({"jsonrpc": "2.0", "method": "unknown/notification"}) is None
    assert s.handle({"id": 1, "method": "ping"})["error"]["code"] == -32600  # type: ignore[index]
    batch = s.handle_raw(
        json.dumps(
            [
                {"jsonrpc": "2.0", "id": 1, "method": "ping"},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
            ]
        )
    )
    assert batch is not None and [m["id"] for m in json.loads(batch)] == [1]


def test_tool_flow_against_fake_api() -> None:
    s, fake = make_server()
    g = call(s, "generate_scene", {"prompt": "a red car at dusk"})
    assert g["isError"] is False and g["structuredContent"]["project_id"] == "prj_1"
    assert json.loads(g["content"][0]["text"])["scene_id"] == "scn_1"
    assert (
        fake.calls[0][1] == "/api/v1/projects" and fake.calls[0][3]["authorization"] == "Bearer de_test_abc"
    )
    assert fake.calls[1][2] == {"prompt": "a red car at dusk"}
    e = call(s, "chat_edit", {"scene_id": "scn_1", "instruction": "move the car left"})
    assert e["structuredContent"]["version"] == 4  # base_version fetched (3) + 1
    assert call(s, "get_scene", {"scene_id": "scn_1"})["structuredContent"]["version"] == 3
    assert call(s, "lock_scene", {"scene_id": "scn_1"})["structuredContent"]["lock_id"] == "lck_1"
    p = call(s, "render_passes", {"lock_id": "lck_1", "shot_id": "shot_1", "passes": ["depth"]})
    assert p["structuredContent"]["job_id"] == "job_p"
    r = call(s, "render_shot", {"lock_id": "lck_1", "shot_id": "shot_1", "tier": "draft", "seed": 5})
    assert r["structuredContent"]["job_id"] == "job_r"
    render_req = fake.calls[-1]
    assert render_req[2] == {"tier": "draft", "seed": 5} and render_req[3]["idempotency-key"].startswith(
        "mcp-"
    )
    assert call(s, "get_job", {"job_id": "job_r"})["structuredContent"]["status"] == "succeeded"
    assert call(s, "get_render", {"render_id": "rnd_1"})["structuredContent"]["camera_lock"]["score"] == 91.0
    err = call(s, "get_render", {"render_id": "rnd_404"})
    assert err["isError"] is True and json.loads(err["content"][0]["text"])["http_status"] == 404
    # generate into an existing project with style
    call(s, "generate_scene", {"prompt": "x", "project_id": "prj_9", "style": "noir"})
    assert (
        fake.calls[-1][1] == "/api/v1/projects/prj_9/scenes:generate" and fake.calls[-1][2]["style"] == "noir"
    )


def test_unreachable_api_is_a_tool_error() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    s = McpServer(DirectorApi("http://localhost:1/api/v1", None, transport=httpx.MockTransport(down)))
    r = call(s, "get_job", {"job_id": "j"})
    assert r["isError"] is True and "DE_API_URL" in r["content"][0]["text"]


def test_stdio_serve_loop() -> None:
    s, _ = make_server()
    lines = (
        "\n".join(
            json.dumps(m)
            for m in (
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-06-18"},
                },
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "get_job", "arguments": {"job_id": "job_r"}},
                },
            )
        )
        + "\n\n"
    )
    out = io.StringIO()
    s.serve(io.StringIO(lines), out)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2] and replies[1]["result"]["isError"] is False


def test_python_m_app_mcp_subprocess() -> None:
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "app.mcp"],
        input="".join(json.dumps(m) + "\n" for m in msgs),
        capture_output=True,
        text=True,
        cwd=BACKEND,
        timeout=60,
        env={"PATH": "/usr/bin:/bin", "DE_API_URL": "http://127.0.0.1:9/api/v1"},
    )
    assert proc.returncode == 0, proc.stderr
    replies = [json.loads(x) for x in proc.stdout.splitlines()]
    assert replies[0]["result"]["serverInfo"]["name"] == "director-engine"
    assert len(replies[1]["result"]["tools"]) == len(TOOLS)


class FakeApi2(FakeApi):
    """Routes for the tools added with the upscale stage."""

    def __init__(self) -> None:
        super().__init__()
        self.job_polls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        p, m = request.url.path, request.method
        body: Any = json.loads(request.content) if request.content else {}
        if m == "POST" and p == "/api/v1/scenes/scn_1/patch":
            self.calls.append((m, p, body, {}))
            return httpx.Response(200, json={"version": body["base_version"] + 1})
        if m == "GET" and p == "/api/v1/scenes/scn_1/shots/shot_1/camera":
            self.calls.append((m, p, dict(request.url.params), {}))
            if request.url.params["format"] == "chan":
                return httpx.Response(200, text="0 0 1.6 5 -5 0 0 35.0\n" * 3)
            return httpx.Response(200, json={"version": "camjson-1"})
        if m == "POST" and p == "/api/v1/renders/rnd_1/upscale":
            self.calls.append((m, p, body, {}))
            if body["target"] == "1080p":
                return httpx.Response(
                    200, json={"cached": True, "upscale": {"url": "/files/a/video_1080p.mp4"}}
                )
            return httpx.Response(202, json={"job_id": "job_u", "cached": False, "status": "queued"})
        if m == "GET" and p == "/api/v1/jobs/job_u":
            self.job_polls += 1
            done = self.job_polls >= 3
            return httpx.Response(200, json={"id": "job_u", "status": "succeeded" if done else "running"})
        if m == "GET" and p == "/api/v1/jobs/job_slow":
            return httpx.Response(200, json={"id": "job_slow", "status": "running"})
        if m == "POST" and p == "/api/v1/locks/lck_2/rerender":
            self.calls.append((m, p, body, {}))
            return httpx.Response(200, json={"changed": ["shot_1"], "jobs": {"shot_1": "job_x"}})
        return super().__call__(request)


def test_new_tools_against_fake_api(monkeypatch: Any) -> None:
    import app.mcp.server as srv

    clock = [0.0]
    monkeypatch.setattr(srv, "_sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(srv, "_now", lambda: clock[0])
    fake = FakeApi2()
    s = McpServer(DirectorApi("http://testserver/api/v1", None, transport=httpx.MockTransport(fake)))

    # patch_scene fetches the latest version when base_version is omitted
    r = call(
        s, "patch_scene", {"scene_id": "scn_1", "ops": [{"op": "update", "target": "object", "id": "a"}]}
    )
    assert r["structuredContent"]["version"] == 4
    assert fake.calls[-1][2]["base_version"] == 3

    # camera export: text formats come back whole, not truncated
    r = call(s, "export_camera", {"scene_id": "scn_1", "shot_id": "shot_1", "format": "chan"})
    assert r["structuredContent"]["content"].count("\n") == 3
    assert call(s, "export_camera", {"scene_id": "scn_1", "shot_id": "shot_1"})["structuredContent"] == {
        "version": "camjson-1"
    }

    # upscale: cached variant (URL made absolute) vs queued job + wait_job
    r = call(s, "upscale_render", {"render_id": "rnd_1", "target": "1080p"})
    assert r["structuredContent"]["upscale"]["url"] == "http://testserver/files/a/video_1080p.mp4"
    r = call(s, "upscale_render", {"render_id": "rnd_1", "target": "2160p"})
    assert fake.calls[-1][2] == {"target": "2160p", "model": "seedvr2_3b"}
    w = call(s, "wait_job", {"job_id": r["structuredContent"]["job_id"]})["structuredContent"]
    assert w["status"] == "succeeded" and w["timed_out"] is False and fake.job_polls == 3
    w = call(s, "wait_job", {"job_id": "job_slow", "timeout_s": 5})["structuredContent"]
    assert w["timed_out"] is True and w["status"] == "running" and 5.0 <= clock[0] - 2.0 <= 6.0

    # render options map onto the REST body
    call(
        s,
        "render_shot",
        {
            "lock_id": "lck_1",
            "shot_id": "shot_1",
            "backend": "fake_local",
            "auto_retry": False,
            "anchor_model": "flux2_klein",
            "upscale_target": "2160p",
            "upscale_model": "lanczos",
        },
    )
    body = next(c[2] for c in reversed(fake.calls) if c[1].endswith("/renders"))
    assert body["auto_retry"] == {"enabled": False, "max_retries": 2}
    assert body["first_frame_anchor"] == {"enabled": True, "model": "flux2_klein"}
    assert body["upscale"] == {"target": "2160p", "model": "lanczos", "only_if_passed": True}
    call(s, "rerender_changed", {"lock_id": "lck_2", "base_lock_id": "lck_1", "tier": "draft"})
    assert fake.calls[-1][2] == {"base_lock_id": "lck_1", "render": {"tier": "draft"}}

    # bad arguments never reach the API
    bad = rpc(s, "tools/call", {"name": "upscale_render", "arguments": {"render_id": "r", "target": "8k"}})
    assert bad["error"]["code"] == INVALID_PARAMS


def test_end_to_end_against_real_app(client: Any) -> None:
    """The MCP tools drive the real FastAPI app in-process: scene -> lock -> render -> 4K -> provenance."""
    api = DirectorApi("http://testserver/api/v1", None, transport=client._transport)
    s = McpServer(api)

    def ok(name: str, args: dict[str, Any]) -> dict[str, Any]:
        r = call(s, name, args)
        assert r["isError"] is False, r
        out: dict[str, Any] = r["structuredContent"]
        return out

    assert ok("health", {})["status"] == "ok"
    assert {u["id"] for u in ok("list_upscalers", {})["items"]} >= {"lanczos", "seedvr2_3b"}
    g = ok("generate_scene", {"prompt": "a red car parked on a street next to a streetlamp"})
    shot = g["scene"]["shots"][0]["id"]
    ok(
        "patch_scene",
        {
            "scene_id": g["scene_id"],
            "ops": [{"op": "update", "target": "shot", "id": shot, "set": {"duration_s": 2.0}}],
        },
    )
    lock = ok("lock_scene", {"scene_id": g["scene_id"]})["lock_id"]
    job = ok("render_shot", {"lock_id": lock, "shot_id": shot, "backend": "fake_local", "seed": 3})["job_id"]
    done = ok("wait_job", {"job_id": job, "timeout_s": 300})
    assert done["status"] == "succeeded", done
    rid = done["result"]["render_id"]
    up = ok("upscale_render", {"render_id": rid, "target": "1080p", "model": "lanczos"})
    up_job = ok("wait_job", {"job_id": up["job_id"], "timeout_s": 300})
    assert up_job["status"] == "succeeded" and up_job["result"]["upscale"]["resolution"] == [1920, 1080]
    render = ok("get_render", {"render_id": rid})
    assert render["urls"]["upscaled"]["1080p_lanczos"].startswith("http://testserver/files/")
    prov = ok("get_provenance", {"render_id": rid, "upscale": "1080p_lanczos"})
    assert prov["verification"]["watermark"]["matches_render"]
    chan = ok("export_camera", {"scene_id": g["scene_id"], "shot_id": shot, "format": "chan"})
    assert len(chan["content"].splitlines()) >= 2
    err = call(s, "get_render", {"render_id": "rnd_nope"})
    assert err["isError"] and json.loads(err["content"][0]["text"])["http_status"] == 404
