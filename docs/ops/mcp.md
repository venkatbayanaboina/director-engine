# MCP server (FR-PLT-11)

Director Engine ships a Model Context Protocol server so agents (Claude Desktop, Claude Code, other MCP
clients) can drive the whole pipeline: generate and edit scenes, lock them, render passes and video, score, upscale
to 1080p/1440p/4K, stitch sequences and verify provenance.

- Transport: **stdio**, newline-delimited JSON-RPC 2.0 (no SDK dependency). Logs go to stderr.
- Protocol versions: `2025-06-18` (default), `2025-03-26`, `2024-11-05`.
- Capabilities: `tools` only.
- Every tool calls the REST API, so auth, quotas, moderation and idempotency apply unchanged.

## Run

The MCP server is a thin client: start the API first (`make dev`, or
`cd backend && ../.venv/bin/python -m uvicorn app.main:app --port 8000`).

```bash
PYTHONPATH=backend DE_API_URL=http://localhost:8000/api/v1 .venv/bin/python -m app.mcp
```

| Variable | Default | |
|---|---|---|
| `DE_API_URL` | `http://localhost:8000/api/v1` | REST base URL |
| `DE_API_KEY` | — | Sent as `Authorization: Bearer`; needed when `DE_AUTH_ENABLED=true`. Use a `de_test_` key for development (fake backend only). |
| `DE_MCP_LOG_LEVEL` | `WARNING` | stderr log level |

### Claude Code (project scope)

Create `.mcp.json` in the repo root (Claude Code asks once before it starts project servers):

```json
{
  "mcpServers": {
    "director-engine": {
      "command": ".venv/bin/python",
      "args": ["-m", "app.mcp"],
      "env": {
        "PYTHONPATH": "backend",
        "DE_API_URL": "${DE_API_URL:-http://localhost:8000/api/v1}",
        "DE_API_KEY": "${DE_API_KEY:-}"
      }
    }
  }
}
```

Or register it for yourself only (absolute paths, from the repo root):

```bash
claude mcp add director-engine --env PYTHONPATH="$PWD/backend" --env DE_API_URL=http://localhost:8000/api/v1 -- "$PWD/.venv/bin/python" -m app.mcp
```

### Other MCP clients (Claude Desktop, Cursor, Codex, ...)

```json
{
  "mcpServers": {
    "director-engine": {
      "command": "/path/to/repo/.venv/bin/python",
      "args": ["-m", "app.mcp"],
      "env": {"PYTHONPATH": "/path/to/repo/backend", "DE_API_URL": "http://localhost:8000/api/v1"}
    }
  }
}
```

### Cost safety

With `DE_VIDEO_EXECUTOR=fake` (the default) every tool is free: real backends and upscalers run
as local simulations (`simulated: true`). With `DE_VIDEO_EXECUTOR=modal`, the tools marked
`openWorldHint` below (`render_shot`, `retry_job`, `score_render`, `upscale_render`,
`rerender_changed`) start billable GPU work; give agents a `de_test_` key (fake backend only) unless
spending is intended.

## Tools (30)

Every tool carries MCP `annotations`: `readOnlyHint` for reads, `openWorldHint` for tools that may
start billable GPU work. Long operations return a `job_id`; `wait_job` blocks until it finishes (up to
`timeout_s`, default 120, max 600) and returns `timed_out` otherwise. Workspace paths
(`/files/...`) in every result are rewritten to absolute URLs, so agents can download videos directly.

| Area | Tool | REST call |
|---|---|---|
| Health | `health()` | `GET /health` |
| Projects | `list_projects()`, `get_project(project_id)` | `GET /projects`, `GET /projects/{id}` (includes scenes) |
| Scenes | `generate_scene(prompt, project_id?, style?, camera_preset?)` | `POST /projects` (if needed) + `POST /projects/{id}/scenes:generate` |
| | `get_scene(scene_id, version?)`, `list_versions(scene_id)` | `GET /scenes/{id}`, `GET /scenes/{id}/versions` |
| | `chat_edit(scene_id, instruction, base_version?)` | `POST /scenes/{id}/chat-edit` |
| | `patch_scene(scene_id, ops, base_version?)` | `POST /scenes/{id}/patch` (structured ops; the description documents the op format) |
| | `revert_scene(scene_id, to_version, base_version?)` | `POST /scenes/{id}/revert` |
| | `apply_camera_preset(scene_id, shot_id, preset, preset_params?, base_version?)` | `POST /scenes/{id}/shots/{shot}/preset` |
| | `validate_scene(scene_id, scene)` | `POST /scenes/{id}/validate` (dry run) |
| | `export_camera(scene_id, shot_id, format?, version?)` | `GET /scenes/{id}/shots/{shot}/camera` (json, chan, usda, fbx_ascii; text returned whole) |
| Locks + passes | `lock_scene(scene_id, version?)` | `POST /scenes/{id}/locks` |
| | `render_passes(lock_id, shot_id, passes?, frame_step?, preview_mp4?, idempotency_key?)` | `POST /locks/{id}/shots/{shot}/passes` (`seg` included) |
| Renders | `list_backends()` | `GET /backends` |
| | `render_shot(lock_id, shot_id, backend?, tier?, seed?, controls?, shot_prompt_override?, auto_retry?, max_retries?, side_by_side?, anchor_model?, upscale_target?, upscale_model?, upscale_only_if_passed?, idempotency_key?)` | `POST /locks/{id}/shots/{shot}/renders` (always sends an `Idempotency-Key`) |
| | `get_render(render_id)`, `list_renders(lock_id)` | `GET /renders/{id}`, `GET /locks/{id}/renders` |
| | `score_render(render_id)` | `POST /renders/{id}/score` |
| | `rerender_changed(lock_id, base_lock_id, ...render options)` | `POST /locks/{id}/rerender` |
| Upscale (ADR-018) | `list_upscalers()` | `GET /upscalers` |
| | `upscale_render(render_id, target, model?)` | `POST /renders/{id}/upscale` (200 cached or 202 job) |
| Provenance | `get_provenance(render_id, upscale?)` | `GET /renders/{id}/provenance[?upscale=]` |
| Sequences | `stitch_sequence(lock_id, shot_ids, render_ids?)`, `get_sequence(sequence_id)` | `POST /locks/{id}/sequence`, `GET /sequences/{id}` |
| Jobs | `get_job(job_id)`, `wait_job(job_id, timeout_s?)`, `cancel_job(job_id)`, `retry_job(job_id)`, `list_jobs(project_id, status?, limit?)` | `GET /jobs/{id}` (polled), `POST /jobs/{id}/cancel`, `/retry`, `GET /projects/{id}/jobs` |

Results come back as `content[0].text` (JSON) plus `structuredContent`. API errors come back as
`isError: true` with `{http_status, error}`. Invalid arguments are JSON-RPC `-32602` errors. Tool
arguments are validated against each tool's `inputSchema` before any HTTP call.

Tests: `backend/tests/test_mcp_server.py`: httpx `MockTransport` tool tests; an end-to-end run of
the tools against the real FastAPI app in-process (generate → patch → lock → render → wait → 4K
upscale → provenance → camera export); and a stdio subprocess run of `python -m app.mcp`. No network
is used.
