/** The socket reconnects after network drops but stops for good on a deliberate server refusal. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { connectProjectSocket } from "./ws";

class FakeSocket {
  static OPEN = 1;
  static all: FakeSocket[] = [];
  readyState = 0;
  onopen: (() => void) | null = null;
  onclose: ((ev: { code: number }) => void) | null = null;
  onmessage: ((m: { data: string }) => void) | null = null;
  onerror: (() => void) | null = null;
  constructor(public url: string) {
    FakeSocket.all.push(this);
  }
  send(): void {}
  close(): void {}
}

describe("connectProjectSocket", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    FakeSocket.all = [];
    vi.stubGlobal("WebSocket", FakeSocket);
    vi.stubGlobal("window", { location: { protocol: "http:", host: "localhost:5173" } });
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("retries after an abnormal close", () => {
    connectProjectSocket("prj_a", () => {}, () => {});
    FakeSocket.all[0]?.onclose?.({ code: 1006 });
    vi.advanceTimersByTime(1000);
    expect(FakeSocket.all).toHaveLength(2);
  });

  it("stops on 4404 (project not found)", () => {
    connectProjectSocket("prj_gone", () => {}, () => {});
    FakeSocket.all[0]?.onclose?.({ code: 4404 });
    vi.advanceTimersByTime(60000);
    expect(FakeSocket.all).toHaveLength(1);
  });
});
