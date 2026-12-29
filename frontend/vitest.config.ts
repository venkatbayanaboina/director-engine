import { defineConfig } from "vitest/config";

// Unit tests run under Node (camera golden vectors, primitives, patch engine). No DOM needed.
export default defineConfig({
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
