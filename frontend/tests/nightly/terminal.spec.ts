import { test, expect } from "@playwright/test";
import path from "node:path";

const api = process.env.ALPHA_TEST_API!;
const base = process.env.ALPHA_TEST_URL!;

test.beforeEach(async ({ page }) => {
  await page.request.post(`${api}/__test__/scenario`, { data: { mode: "fresh" } });
  await page.route("**/*", route => {
    const url = route.request().url();
    return url.startsWith(base + "/") || url.startsWith(api + "/") ? route.continue() : route.abort();
  });
  await page.addInitScript(() => localStorage.setItem("alpha-stock-lists-v1", JSON.stringify([
    { id: "one", name: "Single name", tickers: ["AAPL"] }, { id: "missing", name: "Not loaded", tickers: ["NVDA"] },
  ])));
});

test("terminal ranks, universe, ticker chart, info and fundamentals share the selected data", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto("/terminal");
  await expect(page.getByRole("navigation", { name: "Main navigation" }).getByRole("link", { name: "Research Terminal", exact: true })).toHaveAttribute("aria-current", "page");
  await expect(page.getByRole("region", {name:"Relative-strength ranks", exact:true}).locator("tbody tr")).toHaveCount(2);
  await page.getByLabel("Terminal universe", { exact: true }).selectOption("one");
  await expect(page.getByRole("region", {name:"Relative-strength ranks", exact:true}).locator("tbody tr")).toHaveCount(1);
  await page.getByText("Info: Risk-adjusted relative strength", { exact: true }).click();
  await expect(page.getByText("Rank is relative ordering, not probability or expected future return. Paper setup classification uses the existing 21-session policy.", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "AAPL", exact: true }).first().click();
  await expect(page.getByRole("img", { name: "Adjusted daily close and moving averages", exact: true })).toBeVisible();
  await expect(page.locator(".recharts-line-curve").first()).toBeVisible();
  await page.getByRole("button", { name: "Fetch current fundamentals", exact: true }).click();
  await expect(page.getByText("20.00", { exact: true })).toBeVisible();
  await expect(page.getByText("Unavailable", { exact: true }).first()).toBeVisible();
  await page.getByText("Info: Fundamentals", { exact: true }).click();
  await expect(page.getByText("Retrieval time is not a publication timestamp.", { exact: false })).toBeVisible();
  await page.getByLabel("Price chart history", { exact: true }).selectOption("126");
  await expect(page.getByRole("img", { name: "Adjusted daily close and moving averages", exact: true })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: path.join(process.env.ALPHA_NIGHTLY_REPORT!, `terminal-ticker-${test.info().project.name}.png`), fullPage: true });
  expect(errors).toEqual([]);
});

test("history lab stores cost-aware study with charts, info, lineage and export", async ({ page }) => {
  await page.goto("/terminal?tab=history&ticker=MSFT");
  await page.getByLabel("Study horizon", { exact: true }).selectOption("5");
  await page.getByRole("button", { name: "Run study", exact: true }).click();
  await expect(page.getByRole("img", { name: "Historical net-return histogram", exact: true })).toBeVisible();
  await expect(page.locator(".recharts-bar-rectangle").first()).toBeVisible();
  await expect(page.getByRole("img", { name: "Uncalibrated bootstrap quantile paths", exact: true })).toBeVisible();
  await expect(page.locator(".recharts-line-curve").first()).toBeVisible();
  await expect(page.getByRole("heading", { name: "Complete-month seasonality", exact: true })).toBeVisible();
  await page.getByText("Info: Historical rule occurrences", { exact: true }).first().click();
  await expect(page.getByRole("region", {name:/Rule evidence/}).getByText("Pending and incomplete paths are counted, not zero-filled.", { exact: false })).toBeVisible();
  await page.getByRole("button", { name: "Lineage", exact: true }).click();
  await expect(page.getByRole("region", { name: "Study lineage", exact: true })).toContainText("derived_from");
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export stored study JSON", exact: true }).click();
  expect((await download).suggestedFilename()).toMatch(/^alpha-study-.*\.json$/);
  await page.getByLabel("Study cost basis points", { exact: true }).fill("125");
  await expect(page.getByText("Parameters changed.", { exact: false })).toBeVisible();
  await page.getByRole("button", { name: "Run study", exact: true }).click();
  await expect(page.getByText("Parameters changed.", { exact: false })).toHaveCount(0);
  await expect(page.getByText("5 sessions · 125 bps", { exact: false })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.evaluate(() => scrollTo(0, 0));
  await page.screenshot({ path: path.join(process.env.ALPHA_NIGHTLY_REPORT!, `terminal-history-${test.info().project.name}.png`), fullPage: true });
});

test("unavailable contracts and disclosures are truthful, journal notes persist", async ({ page }) => {
  await page.goto("/terminal?tab=options&ticker=AAPL");
  await expect(page.getByText("NO TRADE: executable quote times, Greeks, event checks and validation are unavailable.", { exact: false })).toBeVisible();
  await page.getByText("Info: Option book, surface and archive", { exact: true }).click();
  await expect(page.getByText("Unknown quote age blocks execution", { exact: false })).toBeVisible();
  await page.getByRole("link", { name: "Disclosures", exact: true }).click();
  await expect(page.getByRole("link", { name: "Situational Awareness", exact: false })).toHaveAttribute("href", "/research/funds?cik=0002045724");
  await expect(page.getByText("Automatic off-exchange tape and Form 4 feeds are not connected.", { exact: false })).toBeVisible();
  await page.getByRole("link", { name: "Journal & Health", exact: true }).click();
  await expect(page.getByRole("heading", { name: "AAPL forward journal", exact: true })).toBeVisible();
  await page.getByLabel("Terminal journal note", { exact: true }).fill("Terminal note from isolated regression");
  await page.getByRole("button", { name: "Add note", exact: true }).click();
  await expect(page.getByText("Terminal note from isolated regression", { exact: true })).toBeVisible();
  await page.reload();
  await expect(page.getByText("Terminal note from isolated regression", { exact: true })).toBeVisible();
  await page.getByLabel("Terminal ticker", { exact: true }).fill("MSFT");
  await page.getByRole("button", { name: "Research ticker", exact: true }).click();
  await page.getByRole("link", { name: "Journal & Health", exact: true }).click();
  await expect(page.getByText("No recorded forecasts for MSFT.", { exact: false })).toBeVisible();
  await expect(page.getByText("Terminal note from isolated regression", { exact: true })).toHaveCount(0);
});

test("missing and stale snapshots stay explicit and refresh reuses the evidence pipeline", async ({ page }) => {
  await page.goto("/terminal");
  await page.getByLabel("Terminal universe", { exact: true }).selectOption("missing");
  await expect(page.getByText("Missing from snapshot: NVDA", { exact: true })).toBeVisible();
  await expect(page.getByRole("region", {name:"Relative-strength ranks", exact:true}).locator("tbody tr")).toHaveCount(0);
  await page.getByRole("button", { name: "Refresh terminal data", exact: true }).click();
  await expect(page.getByRole("button", { name: "Refresh terminal data", exact: true })).toBeEnabled({ timeout: 30_000 });
  await expect(page.getByRole("region", {name:"Relative-strength ranks", exact:true}).locator("tbody tr")).toHaveCount(1);
  await expect(page.getByRole("button", { name: "NVDA", exact: true }).first()).toBeVisible();
  await page.request.post(`${api}/__test__/scenario`, { data: { mode: "stale" } });
  await page.reload();
  await expect(page.getByText("STALE", { exact: true })).toBeVisible();
  await expect(page.getByText("Live: NO TRADE", { exact: true })).toBeVisible();
  await page.request.post(`${api}/__test__/scenario`, { data: { mode: "empty" } });
  await page.reload();
  await expect(page.getByText("No evidence snapshot is stored.", { exact: false })).toBeVisible();
});

test("all rules, cross-asset studies and matched paths expose actual definitions", async ({page}) => {
  await page.goto("/terminal?tab=history&ticker=AAPL");
  await expect(page.getByLabel("Historical rule",{exact:true}).locator("option")).toHaveCount(43);
  await page.getByLabel("Historical rule",{exact:true}).selectOption("gap_up");
  await page.getByText("Info: Gap up",{exact:true}).click();
  await expect(page.getByText("Open 103 after close 100 is a 3% gap up.",{exact:true})).toBeVisible();
  await page.getByLabel("Historical rule",{exact:true}).selectOption("rsi_oversold");
  await page.getByLabel("Cross asset target",{exact:true}).fill("MSFT");
  await page.getByLabel("Study horizon",{exact:true}).selectOption("5");
  await page.getByLabel("Seasonality grouping",{exact:true}).selectOption("half_month");
  await page.getByRole("button",{name:"Run study",exact:true}).click();
  await expect(page.getByRole("heading",{name:"Quant rule feed · before holdout",exact:true})).toBeVisible();
  await expect(page.getByText("Jan H1",{exact:true})).toBeVisible();
  await page.getByLabel("Study mode",{exact:true}).selectOption("patterns");
  await page.getByRole("button",{name:"Run study",exact:true}).click();
  await expect(page.getByText("Parameters changed.",{exact:false})).toHaveCount(0);
  await expect(page.getByRole("img",{name:"Matched gross historical continuations",exact:true})).toBeVisible();
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
});

test("option snapshots drive book, surface, comparison, archive and premium receipts", async ({page}) => {
  await page.goto("/terminal?tab=options&ticker=AAPL");
  await page.getByRole("button",{name:"Fetch option chain",exact:true}).click();
  await expect(page.getByText("500",{exact:true}).first()).toBeVisible();
  await page.getByRole("button",{name:"Fetch option chain",exact:true}).click();
  await expect(page.getByRole("button",{name:"Fetch option chain",exact:true})).toBeEnabled();
  await page.getByRole("tab",{name:"Surface",exact:true}).click();
  await expect(page.getByText("AAPLP100",{exact:true})).toBeVisible();
  await page.getByRole("tab",{name:"Flow",exact:true}).click();
  await expect(page.getByText("AAPLP100",{exact:true})).toBeVisible();
  await page.getByRole("tab",{name:"Premium",exact:true}).click();
  await expect(page.getByText("199",{exact:true})).toBeVisible();
  await expect(page.getByText("9,801",{exact:true})).toBeVisible();
  await page.getByText("Info: Premium condition screen",{exact:true}).click();
  await expect(page.getByText("High IV can mean higher event risk.",{exact:false})).toBeVisible();
  await page.getByRole("tab",{name:"Archive",exact:true}).click();
  await expect(page.getByLabel("Option archive",{exact:true}).locator("option")).toHaveCount(3);
  await page.getByLabel("Option archive",{exact:true}).selectOption({index:2});
  await expect(page.getByText("ARCHIVED CAPTURE",{exact:false})).toBeVisible();
  await page.getByRole("button",{name:"Return to latest",exact:true}).click();
  await page.getByRole("tab",{name:"Compare",exact:true}).click();
  await page.getByRole("button",{name:"Compare stored captures",exact:true}).click();
  await expect(page.getByText("unavailable",{exact:true})).toBeVisible();
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
  await page.screenshot({path:path.join(process.env.ALPHA_NIGHTLY_REPORT!,`terminal-options-${test.info().project.name}.png`),fullPage:true});
});

test("statements, saved lists, revision backups and acknowledged alerts persist", async ({page}) => {
  await page.goto("/terminal?tab=ticker&ticker=AAPL");
  await page.getByRole("button",{name:"Fetch company statements",exact:true}).click();
  await expect(page.getByText("2024-12-31",{exact:true}).first()).toBeVisible();
  await page.getByLabel("Fundamental period",{exact:true}).selectOption("ttm");
  await page.getByLabel("Fundamental screen",{exact:true}).selectOption("margin");
  await page.getByRole("button",{name:"Fetch current fundamentals",exact:true}).click();
  await page.getByRole("link",{name:"Workspace & Alerts",exact:true}).click();
  await page.getByRole("button",{name:"Import browser lists",exact:true}).click();
  await page.getByRole("button",{name:"Save workspace",exact:true}).click();
  await expect(page.getByText("Saved revision 1",{exact:true})).toBeVisible();
  await page.getByLabel("Terminal list name",{exact:true}).fill("Research saved");
  await page.getByLabel("Terminal list tickers",{exact:true}).fill("AAPL, MSFT");
  await page.getByRole("button",{name:"Save workspace",exact:true}).click();
  await expect(page.getByText("Saved revision 2",{exact:true})).toBeVisible();
  const download=page.waitForEvent("download");await page.getByRole("button",{name:"Export workspace",exact:true}).click();expect((await download).suggestedFilename()).toBe("alpha-workspace.json");
  await page.getByRole("button",{name:"Scan saved list",exact:true}).click();
  await expect(page.getByRole("button",{name:"Acknowledge AAPL pe",exact:true})).toBeVisible();
  await page.getByRole("button",{name:"Acknowledge AAPL pe",exact:true}).click();
  await page.reload();
  await expect(page.getByLabel("Terminal list name",{exact:true})).toHaveValue("Research saved");
  await expect(page.getByRole("button",{name:"Acknowledge AAPL pe",exact:true})).toHaveCount(0);
  await expect(page.getByText("Acknowledged",{exact:true}).first()).toBeVisible();
  await page.getByLabel("Terminal universe",{exact:true}).selectOption("one");
  await page.getByRole("link",{name:"History Lab",exact:true}).click();
  await expect(page).toHaveURL(/scope=one/);
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
});
