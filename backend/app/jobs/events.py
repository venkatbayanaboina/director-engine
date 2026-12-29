"""In-process event bus: job and scene events fanned out to WebSocket subscribers (docs/06 §8).

Publishers run on any thread (job workers, request threads); each subscriber owns an asyncio queue
on its event loop and is fed with `loop.call_soon_threadsafe`.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("app.events")
QUEUE_SIZE = 1000


@dataclass(eq=False)
class Subscriber:
    project_id: str
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[dict[str, Any]] = field(default_factory=lambda: asyncio.Queue(QUEUE_SIZE))


def _put(queue: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
    try:
        queue.put_nowait(event)
    except asyncio.QueueFull:  # a stalled client must not block publishers; polling is the fallback
        log.warning("websocket queue full; event dropped", extra={"event_type": event.get("type")})


class EventBus:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: dict[str, set[Subscriber]] = {}

    def subscribe(self, project_id: str, loop: asyncio.AbstractEventLoop) -> Subscriber:
        sub = Subscriber(project_id=project_id, loop=loop)
        with self._lock:
            self._subs.setdefault(project_id, set()).add(sub)
        return sub

    def unsubscribe(self, sub: Subscriber) -> None:
        with self._lock:
            subs = self._subs.get(sub.project_id)
            if subs is not None:
                subs.discard(sub)
                if not subs:
                    del self._subs[sub.project_id]

    def subscriber_count(self, project_id: str) -> int:
        with self._lock:
            return len(self._subs.get(project_id, ()))

    def publish(self, project_id: str | None, event: dict[str, Any]) -> None:
        if project_id is None:
            return
        with self._lock:
            subs = list(self._subs.get(project_id, ()))
        for sub in subs:
            try:
                sub.loop.call_soon_threadsafe(_put, sub.queue, event)
            except RuntimeError:  # loop closed: the socket is gone
                self.unsubscribe(sub)
