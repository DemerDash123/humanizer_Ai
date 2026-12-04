import { defineConfig, devices } from "@playwright/test";

// Starts the backend (serving the built frontend) with a throwaway data dir and a stub LLM.
export default defineConfig({
  testDir: "./e2e",
  timeout: 180_000,
  expect: { timeout: 60_000 },
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: "http://127.0.0.1:8765",
    channel: process.env.PW_CHANNEL ?? "chrome",
    screenshot: "only-on-failure",
    acceptDownloads: true,
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"], channel: process.env.PW_CHANNEL ?? "chrome", viewport: { width: 1440, height: 900 } }, testIgnore: /responsive/ },
    { name: "mobile", use: { ...devices["Pixel 7"], channel: process.env.PW_CHANNEL ?? "chrome" }, testMatch: /responsive/ },
  ],
  webServer: [
    { command: "../.venv/bin/python ../backend/tests/stub_llm.py 11999", port: 11999, reuseExistingServer: false },
    {
      command: "bash -c 'rm -rf /tmp/textlens-e2e && cd ../backend && TEXTLENS_DATA_DIR=/tmp/textlens-e2e TEXTLENS_HUMANIZER_PROVIDER=openai_compatible TEXTLENS_HUMANIZER_BASE_URL=http://127.0.0.1:11999/v1 TEXTLENS_HUMANIZER_MODEL=stub ../.venv/bin/uvicorn app.main:app --port 8765'",
      url: "http://127.0.0.1:8765/api/health", timeout: 120_000, reuseExistingServer: false,
    },
  ],
});
