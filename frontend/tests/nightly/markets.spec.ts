import { test, expect } from "@playwright/test";
import path from "node:path";

const api = process.env.ALPHA_TEST_API!;
const base = process.env.ALPHA_TEST_URL!;

test.beforeEach(async ({ page }) => {
  await page.request.post(`${api}/__test__/scenario`, { data: { mode: "empty" } });
  await page.route("**/*", route => {
    const url = route.request().url();
    if (url.startsWith("https://cdn.plot.ly/")) return route.fulfill({
      path: require.resolve("plotly.js-dist-min/plotly.min.js"), contentType: "application/javascript",
    });
    return url.startsWith(base + "/") || url.startsWith(api + "/") ? route.continue() : route.abort();
  });
  await page.addInitScript(() => {
    if (!localStorage.getItem("alpha-stock-lists-v1")) localStorage.setItem("alpha-stock-lists-v1", JSON.stringify([
      { id: "first", name: "First list", tickers: ["AAPL"] }, { id: "second", name: "Second list", tickers: ["NVDA"] },
    ]));
  });
});

test("Nasdaq has the full dashboard and switches without cross-market data", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto("/");
  await expect(page.getByRole("region", { name: "All S&P 500 stocks", exact: true }).locator("tbody tr")).toHaveCount(2);
  await page.getByRole("link", { name: "Nasdaq-100 (QQQ)", exact: true }).click();
  const stocks = page.getByRole("region", { name: "All Nasdaq-100 stocks", exact: true });
  await expect(stocks.locator("tbody tr")).toHaveCount(2);
  await expect(stocks.getByRole("link", { name: "NVDA", exact: true })).toBeVisible();
  await expect(stocks.getByRole("link", { name: "AAPL", exact: true })).toHaveCount(0);
  await expect(stocks.getByRole("button", { name: "Forward P/E" })).toBeVisible();
  for (const name of ["Weekly RSI Overbought Stocks", "Daily RSI Oversold Stocks", "200-Week Moving Average Watch", "Nasdaq-100 heatmap"])
    await expect(page.getByRole("heading", { name, exact: true })).toBeVisible();
  await expect(page.locator(".recharts-bar-rectangle").first()).toBeVisible();
  await expect(page.getByRole("link", { name: "Download CSV" })).toHaveAttribute("href", /market=nasdaq100/);
  const refreshed: string[] = [];
  page.on("request", request => { if (request.url().includes("refresh=true")) refreshed.push(request.url()); });
  await page.getByRole("button", { name: "Refresh All Data", exact: true }).click();
  await expect(page.getByRole("button", { name: "Refresh All Data", exact: true })).toBeEnabled();
  expect(refreshed).toHaveLength(8);
  expect(refreshed.every(url => new URL(url).searchParams.get("market") === "nasdaq100")).toBe(true);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.evaluate(() => scrollTo(0, 0));
  await page.screenshot({ path: path.join(process.env.ALPHA_NIGHTLY_REPORT!, `nasdaq-${test.info().project.name}.png`) });
  await page.goBack();
  const sp = page.getByRole("region", { name: "All S&P 500 stocks", exact: true });
  await expect(sp.getByRole("link", { name: "AAPL", exact: true })).toBeVisible();
  await expect(sp.getByRole("link", { name: "NVDA", exact: true })).toHaveCount(0);
  await page.goForward();
  await expect(stocks.getByRole("link", { name: "NVDA", exact: true })).toBeVisible();
  expect(errors).toEqual([]);
});

test("failed Nasdaq universe refresh withholds old tables", async ({ page }) => {
  await page.goto("/nasdaq");
  await expect(page.getByRole("region", { name: "All Nasdaq-100 stocks", exact: true }).locator("tbody tr")).toHaveCount(2);
  await page.route(`${api}/api/constituents?*`, route => route.fulfill({ status: 503, json: { detail: "Nasdaq membership unavailable" } }));
  await page.getByRole("button", { name: "Refresh All Data", exact: true }).click();
  await expect(page.getByText("Nasdaq membership unavailable", { exact: true }).first()).toBeVisible();
  await expect(page.getByRole("region", { name: "All Nasdaq-100 stocks", exact: true })).toHaveCount(0);
});

test("custom lists persist edits and scope overview, rankings and alerts", async ({ page }) => {
  await page.goto("/lists");
  const first = page.getByRole("region", { name: "All First list stocks", exact: true });
  await expect(first.locator("tbody tr")).toHaveCount(1);
  await page.getByLabel("Watchlist", { exact: true }).selectOption("second");
  await expect(page.getByRole("region", { name: "All Second list stocks", exact: true }).getByRole("link", { name: "NVDA", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Edit watchlist", exact: true }).click();
  await page.getByRole("textbox", { name: "List name", exact: true }).fill("My tech");
  await page.getByRole("button", { name: "Save list name", exact: true }).click();
  await page.getByRole("textbox", { name: "Add tickers", exact: true }).fill("MSFT, NVDA");
  await page.getByRole("button", { name: "Add tickers", exact: true }).click();
  await expect(page.getByRole("region", { name: "All My tech stocks", exact: true }).locator("tbody tr")).toHaveCount(2);
  await page.reload();
  await expect(page.getByLabel("Watchlist", { exact: true })).toHaveValue("second");
  await expect(page.getByRole("region", { name: "All My tech stocks", exact: true }).locator("tbody tr")).toHaveCount(2);
  let ranked: string[] = [];
  await page.route(`${api}/api/alpha-watchlist`, route => {
    ranked = route.request().postDataJSON().tickers;
    return route.fulfill({ status: 503, json: { detail: "Synthetic ranking unavailable" } });
  });
  await page.getByRole("link", { name: "Alpha Rankings", exact: true }).click();
  await expect(page.getByText("Synthetic ranking unavailable", { exact: true })).toBeVisible();
  expect(ranked).toEqual(["NVDA", "MSFT"]);
  await expect(page.getByLabel("Watchlist", { exact: true })).toHaveCount(1);
  await page.getByRole("link", { name: "Alerts", exact: true }).click();
  await page.getByRole("button", { name: "Scan watchlist", exact: true }).click();
  const conditions = page.getByRole("region", { name: "Watchlist conditions", exact: true });
  await expect(conditions).toContainText("2/2 evaluated");
  await expect(conditions.getByRole("link", { name: "AAPL", exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "Edit watchlist", exact: true }).click();
  expect(await page.getByRole("textbox", { name: "Add tickers", exact: true }).evaluate(element => element.getBoundingClientRect().width)).toBeGreaterThan(180);
  await page.getByRole("button", { name: "Remove MSFT", exact: true }).click();
  await expect(conditions).toContainText("0/1 evaluated");
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: path.join(process.env.ALPHA_NIGHTLY_REPORT!, `lists-${test.info().project.name}.png`) });
  await page.getByRole("link", { name: "All Journal", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Portfolio & Journal", exact: true })).toBeVisible();
});

test("empty lists survive reload and invalid or oversized additions are rejected", async ({ page }) => {
  await page.goto("/lists?tab=alerts");
  await page.getByLabel("New list name").fill("Empty research");
  await page.getByRole("button", { name: "Create watchlist", exact: true }).click();
  await expect(page.getByText("This watchlist has no stocks.", { exact: true })).toBeVisible();
  await page.getByRole("textbox", { name: "Add tickers", exact: true }).fill("BAD! AAPL");
  await page.getByRole("button", { name: "Add tickers", exact: true }).click();
  await expect(page.getByRole("main").getByRole("alert")).toContainText("Invalid ticker");
  await page.getByRole("textbox", { name: "Add tickers", exact: true }).fill(Array.from({ length: 101 }, (_, n) => `T${n}`).join(","));
  await page.getByRole("button", { name: "Add tickers", exact: true }).click();
  await expect(page.getByRole("main").getByRole("alert")).toContainText("up to 100");
  await page.reload();
  await expect(page.getByText("This watchlist has no stocks.", { exact: true })).toBeVisible();
  await expect(page.getByLabel("Watchlist", { exact: true })).toContainText("Empty research (0)");
  await page.getByRole("button", { name: "Edit watchlist", exact: true }).click();
  page.once("dialog", dialog => dialog.accept());
  await page.getByRole("button", { name: "Delete watchlist", exact: true }).click();
  await expect(page.getByLabel("Watchlist", { exact: true })).toHaveValue("first");
  await expect(page.getByLabel("Watchlist", { exact: true })).not.toContainText("Empty research");
});

test("research directory supports Nasdaq and arbitrary ticker research", async ({ page }) => {
  await page.goto("/research");
  await page.getByLabel("Stock directory", { exact: true }).selectOption("nasdaq100");
  await expect(page.getByRole("heading", { name: "Nasdaq-100 directory", exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "Research NVDA: Synthetic NVDA", exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "Research AAPL: Synthetic AAPL", exact: true })).toHaveCount(0);
  await page.getByRole("link", { name: "Research NVDA: Synthetic NVDA", exact: true }).click();
  await expect(page.getByRole("heading", { name: "NVDA", exact: true })).toBeVisible();
});
