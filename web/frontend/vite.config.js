import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Khi phát triển (npm run dev, cổng 5173): chuyển /api và /img sang backend FastAPI ở cổng 8000.
// Khi chạy thật: npm run build -> dist/, do web/server.py phục vụ luôn.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/img": "http://127.0.0.1:8000",
    },
  },
});
