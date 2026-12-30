/**
 * WebSocket subscription to `/ws/projects/{id}` (docs/06 §8) with automatic reconnect.
 * Polling `GET /jobs/{id}` stays the fallback while the socket is down (see state/jobs.ts).
 */
import type { WsEvent } from "./types";

export interface ProjectSocket {
  close(): void;
}

function wsUrl(projectId: string): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/projects/${encodeURIComponent(projectId)}`;
}

/** Close codes the server sends on purpose (project gone / no access / not signed in): retrying cannot help. */
export const FINAL_CLOSE_CODES: ReadonlySet<number> = new Set([4401, 4403, 4404]);

function isWsEvent(x: unknown): x is WsEvent {
  if (typeof x !== "object" || x === null) return false;
  const t = (x as { type?: unknown }).type;
  return t === "job.progress" || t === "job.completed" || t === "scene.updated";
}

export function connectProjectSocket(
  projectId: string,
  onEvent: (e: WsEvent) => void,
  onStatus: (connected: boolean) => void,
): ProjectSocket {
  let ws: WebSocket | null = null;
  let closed = false;
  let retry = 0;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let ping: ReturnType<typeof setInterval> | null = null;

  const open = () => {
    if (closed) return;
    try {
      ws = new WebSocket(wsUrl(projectId));
    } catch {
      schedule();
      return;
    }
    ws.onopen = () => {
      retry = 0;
      onStatus(true);
      ping = setInterval(() => {
        if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "ping" }));
      }, 25000);
    };
    ws.onmessage = (msg) => {
      try {
        const data: unknown = JSON.parse(String(msg.data));
        if (isWsEvent(data)) onEvent(data);
      } catch {
        /* ignore non-JSON frames (pongs) */
      }
    };
    ws.onclose = (ev) => {
      if (ping) clearInterval(ping);
      ping = null;
      onStatus(false);
      if (FINAL_CLOSE_CODES.has(ev.code)) closed = true;
      else schedule();
    };
    ws.onerror = () => {
      ws?.close();
    };
  };

  const schedule = () => {
    if (closed) return;
    const delay = Math.min(15000, 1000 * 2 ** retry);
    retry += 1;
    timer = setTimeout(open, delay);
  };

  open();
  return {
    close() {
      closed = true;
      if (timer) clearTimeout(timer);
      if (ping) clearInterval(ping);
      if (ws) {
        ws.onclose = null;
        ws.close();
      }
      onStatus(false);
    },
  };
}
