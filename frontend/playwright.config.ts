import { defineConfig } from "@playwright/test";
import path from "node:path";

const output = process.env.ALPHA_NIGHTLY_REPORT;
if (!output || !process.env.ALPHA_TEST_URL || !process.env.ALPHA_TEST_API) {
  throw new Error("Use the repository nightly runner; test servers must be isolated.");
}

export default defineConfig({
  testDir: "./tests/nightly",
  timeout: 45_000,
  expect: { timeout: 15_000 },
  workers: 1,
  retries: 0,
  outputDir: path.join(output, "browser-artifacts"),
  reporter: [["list"], ["json", { outputFile: path.join(output, "browser.json") }],
    ["junit", { outputFile: path.join(output, "browser.xml") }]],
  use: {
    baseURL: process.env.ALPHA_TEST_URL,
    browserName: "chromium",
    channel: process.env.ALPHA_BROWSER_CHANNEL || undefined,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    serviceWorkers: "block",
  },
  projects: [
    { name: "desktop", use: { viewport: { width: 1440, height: 1000 } } },
    { name: "mobile", use: { viewport: { width: 390, height: 844 } } },
  ],
});
