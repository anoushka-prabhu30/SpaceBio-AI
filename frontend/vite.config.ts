import react from "@vitejs/plugin-react";
import tailwind from "@tailwindcss/vite";
import { defineConfig } from "vitest/config";
export default defineConfig({
  plugins: [react(), tailwind()],
  server: {
    host: "127.0.0.1",
    proxy: {
      "/figures": "http://127.0.0.1:8792",
      "/api": "http://127.0.0.1:8792",
    },
  },
  test: { environment: "jsdom" },
  build: { reportCompressedSize: true },
});
