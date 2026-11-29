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
});

test("home restores all stocks, valuations, RSI, moving averages and graphics", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  const requests: string[] = [];
  page.on("request", request => requests.push(request.url()));
  const movers = page.waitForResponse(response => response.url().includes("/api/movers?"));
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "S&P 500 Monthly Movers Analyzer", exact: true })).toBeVisible();
  const payload = await (await movers).json();
  expect(payload.all).toHaveLength(2);
  const stocks = page.getByRole("region", { name: "All S&P 500 stocks", exact: true });
  await expect(stocks.locator("tbody tr")).toHaveCount(2);
  await expect(stocks.getByRole("button", { name: "Trailing P/E" })).toBeVisible();
  await expect(stocks.getByRole("button", { name: "Forward P/E" })).toBeVisible();
  await expect(stocks.getByText("20.00", { exact: true }).first()).toBeVisible();
  for (const heading of ["Weekly RSI Overbought Stocks", "Weekly RSI Oversold Stocks", "Daily RSI Oversold Stocks",
    "Daily RSI Overbought Stocks", "Moving Average Crossover Signals", "200-Week Moving Average Watch", "S&P 500 heatmap"]) {
    await expect(page.getByRole("heading", { name: heading, exact: true })).toBeVisible();
  }
  await expect(page.getByRole("button", { name: "200 DMA", exact: true })).toBeVisible();
  await expect(page.locator(".recharts-bar-rectangle").first()).toBeVisible();
  await expect(page.getByLabel("Heatmap sector")).toBeVisible();
  await page.getByLabel("Search", { exact: true }).fill("synthetic msft");
  await expect(stocks.locator("tbody tr")).toHaveCount(1);
  await expect(stocks.getByRole("link", { name: "MSFT", exact: true })).toBeVisible();
  await page.getByLabel("Search", { exact: true }).fill("");
  await expect(stocks.locator("tbody tr")).toHaveCount(2);
  const scans = requests.filter(url => /\/api\/(rsi-|crossovers|weekly-ma-watch)/.test(url)).length;
  const updated = page.waitForResponse(response => response.url().includes("/api/movers?") && response.url().includes("limit=25"));
  await page.locator("select").filter({ has: page.locator('option[value="25"]') }).selectOption("25");
  await updated;
  expect(requests.filter(url => /\/api\/(rsi-|crossovers|weekly-ma-watch)/.test(url))).toHaveLength(scans);
  expect(requests.some(url => url.includes("/api/v1/evidence"))).toBe(false);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.evaluate(() => scrollTo(0, 0));
  await page.screenshot({ path: path.join(process.env.ALPHA_NIGHTLY_REPORT!, `dashboard-${test.info().project.name}.png`) });
  expect(errors).toEqual([]);
});

test("stock pagination searches beyond the first page and resets after filtering", async ({ page }) => {
  await page.route(`${api}/api/movers?*`, async route => {
    const response = await route.fetch();
    const payload = await response.json();
    payload.all = Array.from({ length: 61 }, (_, index) => ({ ...payload.all[0],
      ticker: `TEST${String(index).padStart(2, "0")}`, companyName: `Synthetic company ${index}`, rank: index + 1,
    }));
    payload.meta.computed = payload.meta.total = 61;
    await route.fulfill({ json: payload });
  });
  await page.goto("/");
  const stocks = page.getByRole("region", { name: "All S&P 500 stocks", exact: true });
  await expect(stocks.locator("tbody tr")).toHaveCount(50);
  await stocks.getByRole("button", { name: "Next stocks", exact: true }).click();
  await expect(stocks.locator("tbody tr")).toHaveCount(11);
  await expect(stocks.getByText("51-61 of 61 stocks", { exact: true })).toBeVisible();
  await page.getByLabel("Search", { exact: true }).fill("TEST60");
  await expect(stocks.locator("tbody tr")).toHaveCount(1);
  await expect(stocks.getByRole("link", { name: "TEST60", exact: true })).toBeVisible();
  await expect(stocks.getByRole("button", { name: "Previous stocks", exact: true })).toBeDisabled();
  await page.getByLabel("Search", { exact: true }).fill("");
  await expect(stocks.locator("tbody tr")).toHaveCount(50);
});

test("research search, secondary reports and browser navigation stay connected", async ({ page }) => {
  await page.goto("/research");
  const navigation = page.getByRole("navigation", { name: "Main navigation", exact: true });
  await expect(navigation.getByRole("link", { name: "Stock Research", exact: true })).toHaveAttribute("aria-current", "page");
  await expect(navigation.getByRole("link", { name: "Model Health", exact: true })).toHaveCount(0);
  await expect(navigation.getByRole("link", { name: "Data Health", exact: true })).toHaveCount(0);
  await expect(navigation.getByRole("link")).toHaveText(["Markets", "Custom Lists", "Stock Research", "Legacy", "Research Terminal"]);
  await expect(page.getByRole("button", { name: "Analyze", exact: true })).toBeDisabled();
  await page.getByLabel("Ticker or company").fill("Synthetic AAPL");
  await expect(page.getByRole("link", { name: "Research AAPL: Synthetic AAPL", exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "Research MSFT: Synthetic MSFT", exact: true })).toHaveCount(0);
  await page.getByLabel("Ticker or company").fill(" aapl ");
  await page.getByRole("button", { name: "Analyze", exact: true }).click();
  await expect(page).toHaveURL(/\/research\/AAPL$/);
  await expect(page.getByRole("heading", { name: "AAPL", exact: true })).toBeVisible();
  await page.goBack();
  await expect(page.getByRole("heading", { name: "Stock Research", exact: true })).toBeVisible();
  await page.getByLabel("More views").selectOption("models");
  await expect(page.getByRole("heading", { name: "Model Health", exact: true })).toBeVisible();
  await page.getByRole("navigation", { name: "System reports", exact: true }).getByRole("link", { name: "Data Health", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Data Health", exact: true })).toBeVisible();
  await page.reload();
  await expect(page.getByLabel("More views")).toHaveValue("data");
  await page.getByLabel("More views").selectOption("today");
  await expect(page.getByText(/No market snapshot yet/)).toBeVisible();
  await page.goBack();
  await expect(page.getByRole("heading", { name: "Data Health", exact: true })).toBeVisible();
  await navigation.getByRole("link", { name: "Stock Research", exact: true }).click();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await expect(page.getByRole("link", { name: "Research AAPL: Synthetic AAPL", exact: true })).toBeVisible();
  await page.screenshot({ path: path.join(process.env.ALPHA_NIGHTLY_REPORT!, `research-search-${test.info().project.name}.png`) });
});

test("failed stock directory leaves arbitrary-ticker research available", async ({ page }) => {
  await page.route(`${api}/api/constituents?*`, route => route.fulfill({ status: 503, json: { detail: "Synthetic directory failure" } }));
  await page.goto("/research");
  await expect(page.getByRole("region", { name: "S&P 500 directory" }).getByRole("alert")).toContainText("Synthetic directory failure");
  await page.getByLabel("Ticker or company").fill("../../bad ticker");
  await expect(page.getByRole("button", { name: "Analyze", exact: true })).toBeDisabled();
  await page.getByLabel("Ticker or company").fill("spy");
  await page.getByRole("button", { name: "Analyze", exact: true }).click();
  await expect(page).toHaveURL(/\/research\/SPY$/);
  await expect(page.getByRole("heading", { name: "SPY", exact: true })).toBeVisible();
});

test("failed RSI scans remain visible and retry restores their data", async ({ page }) => {
  let fail = true;
  await page.route(`${api}/api/rsi-daily-oversold?*`, route => fail
    ? route.fulfill({ status: 503, json: { detail: "Synthetic RSI provider failure" } }) : route.continue());
  await page.goto("/");
  await expect(page.getByText("Synthetic RSI provider failure", { exact: true })).toBeVisible();
  fail = false;
  await page.getByRole("button", { name: "Retry Daily RSI Oversold Stocks", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Daily RSI Below 30", exact: true })).toBeVisible();
  await expect(page.getByText("Synthetic RSI provider failure", { exact: true })).toHaveCount(0);
});
