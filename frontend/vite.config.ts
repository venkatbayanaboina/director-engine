import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Dev server on 5173; the FastAPI backend runs on 8000 (`make dev`). Test config: vitest.config.ts.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://localhost:8000", changeOrigin: true },
      "/ws": { target: "ws://localhost:8000", ws: true, changeOrigin: true },
      "/files": { target: "http://localhost:8000", changeOrigin: true },
    },
  },
  build: {
    chunkSizeWarningLimit: 2000,
  },
});
