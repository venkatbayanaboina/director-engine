/** Chat history belongs to a scene: switching scenes shows that scene's conversation, and it survives reloads. */
import { describe, expect, it, vi } from "vitest";
import { demoScene } from "../scene/demo";

const mem = new Map<string, string>();
vi.stubGlobal("localStorage", {
  getItem: (k: string) => mem.get(k) ?? null,
  setItem: (k: string, v: string) => void mem.set(k, v),
  removeItem: (k: string) => void mem.delete(k),
});

const sceneWith = (id: string) => ({ ...demoScene(), scene_id: id, title: id });
const report = { ok: true, errors: [], warnings: [], fixes: [] };

vi.mock("../api/client", async (orig) => {
  const real = await orig<typeof import("../api/client")>();
  return {
    ...real,
    api: {
      ...real.api,
      generateScene: async () => ({ scene_id: "scn_a", version: 1, scene: sceneWith("scn_a"), validation_report: report }),
      getScene: async (id: string) => ({ scene_id: id, version: 1, scene: sceneWith(id), validation_report: report }),
      getProject: async (id: string) => ({ id, name: id, scenes: [] }),
      listVersions: async () => [],
    },
  };
});

const { generateScene, openScene, useStore } = await import("./store");

describe("chat history per scene", () => {
  it("keeps each scene's conversation and restores it from storage", async () => {
    useStore.setState({ apiStatus: "online", projectId: "prj_x", demo: false, sceneId: "scn_old", chat: [] });
    expect(await generateScene("a red car")).toBe(true);
    const texts = () => useStore.getState().chat.map((e) => e.text);
    expect(texts()).toEqual(["Generate: a red car", "Created “scn_a” (version 1)."]);

    await openScene("scn_b");
    expect(texts()).toEqual([]); // another scene: its own (empty) history

    await openScene("scn_a");
    expect(texts()).toEqual(["Generate: a red car", "Created “scn_a” (version 1)."]);
    expect(JSON.parse(mem.get("de.chat.v1") ?? "{}")).toHaveProperty("scn_a");
  });
});
