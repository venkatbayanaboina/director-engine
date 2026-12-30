"""WebSocket `/ws/projects/{project_id}` (docs/06 §8): job.progress, job.completed, scene.updated.

Clients send only pings (`{"type": "ping"}`), answered with `{"type": "pong"}`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.deps import get_ctx_conn
from app.store.repo import NotFound

router = APIRouter(tags=["events"])


async def project_events(websocket: WebSocket, project_id: str) -> None:
    ctx = get_ctx_conn(websocket)
    try:
        ctx.store.get_project(project_id)
    except NotFound:
        # Accept first: a close before the handshake reaches the browser as a bare 1006 failure, which
        # the client cannot tell apart from a network blip and keeps retrying forever.
        await websocket.accept()
        await websocket.close(code=4404, reason="project not found")
        return
    await websocket.accept()
    sub = ctx.events.subscribe(project_id, asyncio.get_running_loop())

    async def receiver() -> None:
        while True:
            text = await websocket.receive_text()
            try:
                msg = json.loads(text)
            except ValueError:
                continue
            if isinstance(msg, dict) and msg.get("type") == "ping":
                await websocket.send_json({"type": "pong"})

    async def sender() -> None:
        while True:
            event = await sub.queue.get()
            await websocket.send_json(event)

    tasks = [asyncio.create_task(receiver()), asyncio.create_task(sender())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in tasks:
            t.cancel()
        for t in tasks:
            with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                await t
        ctx.events.unsubscribe(sub)


@router.websocket("/ws/projects/{project_id}")
async def ws_root(websocket: WebSocket, project_id: str) -> None:
    await project_events(websocket, project_id)


@router.websocket("/api/v1/ws/projects/{project_id}")
async def ws_api(websocket: WebSocket, project_id: str) -> None:
    await project_events(websocket, project_id)
