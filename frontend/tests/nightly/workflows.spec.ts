import { test, expect, type Page } from "@playwright/test";
import path from "node:path";

const api = process.env.ALPHA_TEST_API!;
const base = process.env.ALPHA_TEST_URL!;
const plotly = require.resolve("plotly.js-dist-min/plotly.min.js");
const pageErrors = new WeakMap<Page, string[]>();

async function scenario(page: Page, mode: string) {
  const response = await page.request.post(`${api}/__test__/scenario`, { data: { mode } });
  expect(response.ok()).toBeTruthy();
  return response.json();
}

test.beforeEach(async ({ page }) => {
  const errors: string[] = [];
  pageErrors.set(page, errors);
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", async route => {
    const url = route.request().url();
    if (url.startsWith("https://cdn.plot.ly/")) {
      return route.fulfill({ path: plotly, contentType: "application/javascript" });
    }
    if (url.startsWith(base + "/") || url.startsWith(api + "/")) return route.continue();
    return route.abort("blockedbyclient");
  });
});

test.afterEach(async ({ page }) => {
  expect(pageErrors.get(page), "No unhandled browser errors").toEqual([]);
});

test("stale session automatically refreshes and preserves the custom universe", async ({ page }) => {
  const state = await scenario(page, "stale");
  await page.goto("/?view=today");
  await expect(page.getByText(`Prices: ${state.expectedSession}`, { exact: true })).toBeVisible();
  await expect(page.getByText("1 long setups", { exact: true })).toBeVisible();
  const data = await (await page.request.get(`${api}/api/v1/evidence`)).json();
  expect(data.dataHealth.snapshot.scope).toBe("custom_current_universe");
  expect(data.dataHealth.snapshot.universe).toEqual(["AAPL", "MSFT"]);
  expect(data.jobs[0].status).toBe("completed");
  expect(data.decisions.liveEligible).toBe(false);
});

test("failed feed keeps stale plans blocked and offers bounded retry", async ({ page }) => {
  await scenario(page, "failed");
  await page.goto("/?view=today");
  await expect(page.getByText(/Automatic retry is paused/)).toBeVisible();
  const data = await (await page.request.get(`${api}/api/v1/evidence`)).json();
  expect(data.today).toHaveLength(2);
  expect(data.today.every((r: any) => r.action === "DATA BLOCKED" && r.plan === null)).toBe(true);
  const attempts = data.jobs.length;
  await page.request.post(`${api}/api/v1/evidence/sync`, { data: {} });
  expect((await (await page.request.get(`${api}/api/v1/evidence`)).json()).jobs.length).toBe(attempts);
});

test("empty data remains explicit and does not trigger a full-universe download", async ({ page }) => {
  await scenario(page, "empty");
  await page.goto("/?view=today");
  await expect(page.getByText(/No market snapshot yet/)).toBeVisible();
  expect((await (await page.request.get(`${api}/api/v1/evidence`)).json()).jobs).toHaveLength(0);
});

test("decision details, filters, refresh and graph lineage remain consistent", async ({ page }) => {
  await scenario(page, "fresh");
  await page.goto("/?view=today");
  await page.getByLabel("Decision filter").selectOption("LONG SETUP");
  await expect(page.locator("tbody tr")).toHaveCount(1);
  await page.getByRole("button", { name: "Review AAPL decision", exact: true }).click();
  await expect(page.getByRole("dialog", { name: "AAPL decision" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Paper entry scenario / 21 sessions" })).toBeVisible();
  const row = await (await page.request.get(`${api}/api/v1/evidence/ticker/AAPL`)).json();
  expect(row.observation.plan.stop).toBeLessThan(row.observation.plan.entryLow);
  expect(row.observation.probability).toBeNull();
  expect(row.options.action).toBe("NO TRADE");
  expect(await page.getByRole("dialog").evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Data lineage for AAPL", exact: true }).click();
  await expect(page.getByRole("dialog", { name: "Evidence lineage" })).toBeVisible();
  await page.keyboard.press("Escape");
  const request = page.waitForRequest(r => r.url().endsWith("/evidence/commands") && r.method() === "POST");
  await page.getByRole("button", { name: "Refresh market data and decisions", exact: true }).click();
  expect((await request).postDataJSON()).toMatchObject({ command: "refresh", useActiveUniverse: true });
  await expect(page.getByRole("button", { name: "Refresh market data and decisions", exact: true })).toBeEnabled();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: path.join(process.env.ALPHA_NIGHTLY_REPORT!, `today-${test.info().project.name}.png`) });
});

test("journal notes persist, model reports render, and data issues stay visible", async ({ page }) => {
  await scenario(page, "fresh");
  await page.goto("/?view=today");
  await page.getByLabel("More views").selectOption("journal");
  await page.getByRole("button", { name: "Add note", exact: true }).first().click();
  await page.getByLabel("Thesis / journal note").fill("Nightly fixture note, never production data");
  await page.getByRole("button", { name: "Save note", exact: true }).click();
  await page.getByRole("button", { name: "View note", exact: true }).first().click();
  await expect(page.getByLabel("Thesis / journal note")).toHaveValue("Nightly fixture note, never production data");
  await page.keyboard.press("Escape");
  await page.getByLabel("More views").selectOption("models");
  await page.getByRole("button", { name: "Open 12-1 momentum report for 21 sessions", exact: true }).first().click();
  await expect(page.locator(".recharts-line-curve").first()).toBeVisible();
  await page.keyboard.press("Escape");
  await scenario(page, "degraded");
  await page.goto("/?view=data");
  await expect(page.getByText("1 missing exchange sessions", { exact: true })).toBeVisible();
  const data = await (await page.request.get(`${api}/api/v1/evidence`)).json();
  expect(data.dataHealth.status).toBe("degraded");
  expect(data.dataHealth.snapshot.ready).toBe(2);
  expect(data.today.find((row: any) => row.ticker === "MSFT")).toMatchObject({ action: "DATA BLOCKED", plan: null });
});

test("research quote basis, decision and three real chart renderers load", async ({ page }) => {
  await scenario(page, "fresh");
  await page.goto("/research/AAPL");
  await expect(page.getByRole("heading", { name: "Decision evidence", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Paper entry scenario / 21 sessions" })).toBeVisible();
  await expect(page.locator(".js-plotly-plot")).toHaveCount(3);
  await expect(page.locator(".js-plotly-plot .main-svg").first()).toBeVisible();
  const data = await (await page.request.get(`${api}/api/research/AAPL`)).json();
  expect(data.currentPrice).toBeCloseTo(data.ohlcv.close.at(-1), 2);
  expect(data.ohlcv.dates.length).toBeGreaterThan(200);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: path.join(process.env.ALPHA_NIGHTLY_REPORT!, `research-${test.info().project.name}.png`) });
});
