/** Regression (2026-12-29): overlapping selectProject calls (React StrictMode runs initApp twice) each
 * opened a WebSocket and only the last one was ever closed, so orphans reconnected forever. */
import { beforeEach, describe, expect, it, vi } from "vitest";

const sockets: { projectId: string; closed: boolean }[] = [];

vi.mock("../api/ws", () => ({
  connectProjectSocket: (projectId: string) => {
    const s = { projectId, closed: false };
    sockets.push(s);
    return { close: () => (s.closed = true) };
  },
}));

vi.mock("../api/client", async (orig) => {
  const real = await orig<typeof import("../api/client")>();
  return {
    ...real,
    api: {
      ...real.api,
      getProject: (id: string) => new Promise((resolve) => setTimeout(() => resolve({ id, name: id, scenes: [] }), id === "slow" ? 30 : 5)),
    },
  };
});

const { selectProject, useStore } = await import("./store");

describe("selectProject", () => {
  beforeEach(() => {
    sockets.length = 0;
  });

  it("leaves exactly one open socket when calls overlap", async () => {
    await Promise.all([selectProject("prj_a"), selectProject("prj_a")]);
    expect(sockets.filter((s) => !s.closed)).toHaveLength(1);
  });

  it("lets the latest call win even if an earlier one resolves last", async () => {
    await Promise.all([selectProject("slow"), selectProject("prj_b")]);
    expect(useStore.getState().projectId).toBe("prj_b");
    const open = sockets.filter((s) => !s.closed);
    expect(open.map((s) => s.projectId)).toEqual(["prj_b"]);
  });
});
