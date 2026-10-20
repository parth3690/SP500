import { test, expect } from "@playwright/test";
import path from "node:path";

const api = process.env.ALPHA_TEST_API!;
const base = process.env.ALPHA_TEST_URL!;

test.beforeEach(async ({ page }) => {
  await page.request.post(`${api}/__test__/scenario`, { data: { mode: "empty" } });
  await page.route("**/*", route => {
    const url = route.request().url();
    return url.startsWith(base + "/") || url.startsWith(api + "/") ? route.continue() : route.abort();
  });
  await page.addInitScript(() => localStorage.setItem("alpha-stock-lists-v1", JSON.stringify([
    { id: "test", name: "My watchlist", tickers: ["AAPL", "MSFT"] },
    { id: "second", name: "Second list", tickers: ["MSFT"] },
  ])));
});

test("watchlist conditions, source evidence, chart and alert acknowledgements", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto("/alerts");
  await expect(page.getByRole("heading", { name: "Watchlist Alerts", exact: true })).toBeVisible();
  await expect(page.getByRole("navigation", { name: "Main navigation" }).getByRole("link", { name: "Custom Lists" })).toHaveAttribute("aria-current", "page");
  await expect(page.getByLabel("Watchlist", { exact: true })).toHaveValue("test");
  const scanResponse = page.waitForResponse(response => response.url().endsWith("/api/watchlist-alerts/scan"));
  await page.getByRole("button", { name: "Scan watchlist", exact: true }).click();
  const payload = await (await scanResponse).json();
  const activeCount = payload.rows.flatMap((row: { checks: Record<string, { status: string }> }) => Object.values(row.checks))
    .filter((check: { status: string }) => check.status === "triggered").length;
  expect(activeCount).toBeGreaterThanOrEqual(3);
  const conditions = page.getByRole("region", { name: "Watchlist conditions" });
  await expect(conditions).toContainText("2/2 evaluated");
  await expect(conditions).toContainText(`${activeCount} active`);
  await expect(conditions).toContainText("1 unavailable checks");
  await page.getByLabel("Condition status").selectOption("unavailable");
  await expect(conditions.getByRole("link", { name: "MSFT", exact: true })).toBeVisible();
  await expect(conditions.getByRole("link", { name: "AAPL", exact: true })).toHaveCount(0);
  await page.getByLabel("Condition status").selectOption("all");
  await page.getByRole("button", { name: "Details for AAPL", exact: true }).filter({ visible: true }).click();
  await expect(page.getByRole("img", { name: "AAPL price and Fibonacci levels" })).toBeVisible();
  await expect(page.locator(".recharts-line-curve")).toBeVisible();
  await expect(page.getByText(/P\/E \(TTM\): Synthetic nightly fixture/)).toBeVisible();
  const history = page.getByRole("region", { name: "Recent alert history" });
  await expect(history.locator("li")).toHaveCount(activeCount);
  await history.getByRole("button", { name: "Acknowledge AAPL P/E (TTM)", exact: true }).click();
  await page.getByRole("button", { name: "Force refresh all alert data", exact: true }).click();
  await expect(page.getByRole("button", { name: "Scan watchlist", exact: true })).toBeEnabled();
  await expect(history.locator("li")).toHaveCount(activeCount);
  await expect(history.getByRole("button", { name: "Acknowledge AAPL P/E (TTM)", exact: true })).toBeDisabled();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: path.join(process.env.ALPHA_NIGHTLY_REPORT!, `alerts-${test.info().project.name}.png`), fullPage: true });
  await page.reload();
  await expect(history.locator("li")).toHaveCount(activeCount);
  await expect(history.getByRole("button", { name: "Acknowledge AAPL P/E (TTM)", exact: true })).toBeDisabled();
  expect(errors).toEqual([]);
});

test("rules persist per list and changes invalidate previous evaluations", async ({ page }) => {
  await page.goto("/alerts");
  await page.getByLabel("P/E (TTM) threshold").fill("10");
  await page.getByLabel("Fibonacci condition").selectOption("cross_above");
  await page.getByLabel("MACD direction").selectOption("bearish");
  await page.getByRole("button", { name: "Scan watchlist", exact: true }).click();
  await expect(page.getByRole("region", { name: "Watchlist conditions" })).toContainText("1 active");
  await page.getByLabel("P/E (TTM) threshold").fill("30");
  await expect(page.getByRole("region", { name: "Watchlist conditions" })).toContainText("0/2 evaluated");
  await page.getByLabel("Watchlist", { exact: true }).selectOption("second");
  await expect(page.getByLabel("P/E (TTM) threshold")).toHaveValue("25");
  await page.getByLabel("Watchlist", { exact: true }).selectOption("test");
  await expect(page.getByLabel("P/E (TTM) threshold")).toHaveValue("30");
  await page.reload();
  await expect(page.getByLabel("Fibonacci condition")).toHaveValue("cross_above");
  await expect(page.getByLabel("MACD direction")).toHaveValue("bearish");
  await page.getByRole("button", { name: "Edit watchlist", exact: true }).click();
  await expect(page.getByRole("textbox", { name: "Add tickers", exact: true })).toBeVisible();
});

test("scan failures do not present old results as fresh", async ({ page }) => {
  await page.goto("/alerts");
  await page.getByRole("button", { name: "Scan watchlist", exact: true }).click();
  const conditions = page.getByRole("region", { name: "Watchlist conditions" });
  await expect(conditions).toContainText("2/2 evaluated");
  const historyCount = await page.getByRole("region", { name: "Recent alert history" }).locator("li").count();
  await page.route(`${api}/api/watchlist-alerts/scan`, route => route.fulfill({ status: 503, json: { detail: "Synthetic provider failure" } }));
  await page.getByRole("button", { name: "Force refresh all alert data", exact: true }).click();
  await expect(conditions.getByRole("alert")).toContainText("Synthetic provider failure");
  await expect(conditions).toContainText("0/2 evaluated");
  await expect(conditions.getByRole("link", { name: "AAPL", exact: true })).toHaveCount(0);
  await expect(page.getByRole("region", { name: "Recent alert history" }).locator("li")).toHaveCount(historyCount);
  await expect(page.getByRole("button", { name: "Scan watchlist", exact: true })).toBeEnabled();
});

test("larger watchlists scan in bounded batches without hiding missing tickers", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("alpha-stock-lists-v1", JSON.stringify([
    { id: "batch", name: "Batch", tickers: ["AAPL", "MSFT", ...Array.from({ length: 10 }, (_, n) => `MISSING${n}`)] },
  ])));
  const batches: number[] = [];
  page.on("request", request => {
    if (request.url().endsWith("/api/watchlist-alerts/scan")) batches.push(request.postDataJSON().tickers.length);
  });
  await page.goto("/alerts");
  await page.getByRole("button", { name: "Scan watchlist", exact: true }).click();
  const conditions = page.getByRole("region", { name: "Watchlist conditions" });
  await expect(conditions).toContainText("12/12 evaluated");
  expect(batches).toEqual([10, 2]);
  await expect(conditions).toContainText("41 unavailable checks");
  await page.getByLabel("Filter alert tickers").fill("MISSING9");
  await expect(conditions.locator("article")).toHaveCount(1);
});
