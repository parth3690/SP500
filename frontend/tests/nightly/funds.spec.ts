import { test, expect } from "@playwright/test";
import path from "node:path";

const api = process.env.ALPHA_TEST_API!;
const base = process.env.ALPHA_TEST_URL!;
const cik = "0002045724";

test.beforeEach(async ({ page }) => {
  await page.request.post(`${api}/__test__/scenario`, { data: { mode: "empty" } });
  await page.route("**/*", route => {
    const url = route.request().url();
    return url.startsWith(base + "/") || url.startsWith(api + "/") ? route.continue() : route.abort();
  });
});

test("fund research reconciles values, separates options, filters holdings and retains provenance", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto("/research");
  await page.getByRole("link", { name: "Fund Filings", exact: true }).click();
  await expect(page.getByTestId("reported-value")).toHaveText("$12B");
  await expect(page.getByText("Cover totals reconciled", { exact: true })).toBeVisible();
  await expect(page.getByText("Downloaded from SEC", { exact: true })).toBeVisible();
  await expect(page.getByText("26 shown · 1/26 filings loaded", { exact: true })).toBeVisible();
  await expect(page.locator("tbody tr")).toHaveCount(3);
  await expect(page.getByRole("link", { name: "SEC filing", exact: true })).toHaveAttribute("href", /0002045724-26-000002-index.html$/);
  expect(await page.getByLabel("Filing period", { exact: true }).evaluate(element => element.getBoundingClientRect().width)).toBeGreaterThan(280);
  await page.getByLabel("Holding type", { exact: true }).selectOption("CALL");
  await expect(page.locator("tbody tr")).toHaveCount(1);
  await expect(page.locator("tbody")).toContainText("SYNTHETIC BETA INC");
  await expect(page.locator("tbody")).toContainText("25.00%");
  await page.getByLabel("Search holdings", { exact: true }).fill("no match");
  await expect(page.getByText("No holdings match these filters.", { exact: true })).toBeVisible();
  await page.getByLabel("Search holdings", { exact: true }).fill("");
  await page.getByLabel("Holding type", { exact: true }).selectOption("ALL");
  await page.getByText("Filing provenance", { exact: true }).click();
  await expect(page.getByText("sec-13f-v1", { exact: true })).toBeVisible();
  const barWidths = await page.getByTestId("holding-bar").evaluateAll(elements => elements.map(element => element.getBoundingClientRect().width));
  expect(barWidths.every(width => width > 0)).toBe(true);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.evaluate(() => scrollTo(0, 0));
  await page.screenshot({ path: path.join(process.env.ALPHA_NIGHTLY_REPORT!, `funds-${test.info().project.name}.png`), fullPage: true });
  await page.getByLabel("Filing period", { exact: true }).selectOption(`${cik}-26-000001`);
  await expect(page.getByRole("link", { name: "SEC filing", exact: true })).toHaveAttribute("href", /0002045724-26-000001-index.html$/);
  await expect(page.getByLabel("Filing period", { exact: true })).toBeEnabled();
  await page.reload();
  await expect(page.getByLabel("Filing period", { exact: true })).toHaveValue(`${cik}-26-000001`);
  expect(errors).toEqual([]);
});

test("manager selection and size filters do not reuse another fund's holdings", async ({ page }) => {
  await page.goto("/research/funds");
  await expect(page.getByTestId("reported-value")).toHaveText("$12B");
  await page.getByLabel("Search funds", { exact: true }).fill("VARA");
  if (test.info().project.name === "mobile") await page.getByLabel("Select fund", { exact: true }).selectOption("0001963565");
  else await page.getByRole("link", { name: "VARA Not loaded", exact: true }).click();
  await expect(page.getByTestId("reported-value")).toHaveText("$41B");
  await expect(page.locator("tbody")).toContainText("SYNTHETIC REFERENCE CALL");
  await expect(page.locator("tbody")).not.toContainText("SYNTHETIC ALPHA CORP");
  await page.getByLabel("$10B-$40B in loaded, reconciled filings", { exact: true }).check();
  await expect(page.getByText("No managers match. Missing filing values are excluded from size filters.", { exact: true })).toBeVisible();
  await page.getByLabel("Search funds", { exact: true }).fill("");
  await expect(page.getByText("1 shown · 2/26 filings loaded", { exact: true })).toBeVisible();
  await page.goBack();
  await expect(page.getByTestId("reported-value")).toHaveText("$12B");
});

for (const result of ["stale data", "stale error"] as const) {
  test(`older catalog ${result} cannot overwrite a refreshed filing directory`, async ({ page }) => {
    const original = await (await page.request.get(`${api}/api/funds`)).json();
    let release!: () => void;
    const held = new Promise<void>(resolve => { release = resolve; });
    let initial = true;
    await page.route(`${api}/api/funds`, async route => {
      if (!initial) return route.continue();
      initial = false;
      await held;
      await route.fulfill(result === "stale data" ? { json: original } :
        { status: 503, json: { detail: "Obsolete directory failure" } });
    });
    try {
      await page.goto("/research/funds");
      await expect(page.getByTestId("reported-value")).toHaveText("$12B");
      await expect(page.getByText("26 shown · 1/26 filings loaded", { exact: true })).toBeVisible();
      const finished = page.waitForEvent("requestfinished", request => request.url() === `${api}/api/funds`);
      release();
      await finished;
      // Let the late fetch settle and React render before checking retained state.
      await page.evaluate(() => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
      await page.getByLabel("$10B-$40B in loaded, reconciled filings", { exact: true }).check();
      await expect(page.getByText("1 shown · 1/26 filings loaded", { exact: true })).toBeVisible();
      await expect(page.getByRole("main").getByRole("alert")).toHaveCount(0);
      await expect(page.getByTestId("reported-value")).toHaveText("$12B");
    } finally {
      release();
    }
  });
}

test("refresh failure leaves dated data with a visible failure, never a success state", async ({ page }) => {
  await page.goto("/research/funds");
  await expect(page.getByTestId("reported-value")).toHaveText("$12B");
  const stored = await (await page.request.get(`${api}/api/funds/${cik}`)).json();
  await page.route(`${api}/api/funds/${cik}/refresh`, route => route.fulfill({ json: { ...stored, error: "SEC declined automated access" } }));
  await page.getByRole("button", { name: "Refresh fund filings", exact: true }).click();
  await expect(page.getByRole("main").getByRole("alert")).toContainText("SEC declined automated access");
  await expect(page.getByRole("main").getByRole("alert")).toContainText("not a successful live refresh");
  await expect(page.getByTestId("reported-value")).toHaveText("$12B");
});

test("blocked archive has original links, no fabricated values, and supports validated imports", async ({ page }) => {
  const latest = `${cik}-26-000002`;
  const real = await (await page.request.post(`${api}/api/funds/${cik}/refresh`, { data: {} })).json();
  const blocked = { ...real, report: null, summary: null, contactConfigured: false, error: "SEC contact configuration missing" };
  await page.request.post(`${api}/__test__/scenario`, { data: { mode: "empty" } });
  await page.route(`${api}/api/funds/${cik}/refresh`, route => route.fulfill({ json: blocked }));
  await page.goto("/research/funds");
  await expect(page.getByRole("heading", { name: "Holdings unavailable", exact: true })).toBeVisible();
  await expect(page.getByTestId("reported-value")).toHaveCount(0);
  await expect(page.getByRole("link", { name: "Full submission", exact: true })).toHaveAttribute("href", new RegExp(`${latest}.txt$`));
  await page.getByLabel("SEC submission file", { exact: true }).setInputFiles({ name: "bad.txt", mimeType: "text/plain", buffer: Buffer.from("This is not a complete SEC submission. Invalid file contents.") });
  await expect(page.getByRole("main").getByRole("alert")).toContainText("missing ACCESSION NUMBER");
  const text = `<SEC-HEADER>\nACCESSION NUMBER: ${latest}\nCONFORMED SUBMISSION TYPE: 13F-HR\nCONFORMED PERIOD OF REPORT: 20260630\nFILED AS OF DATE: 20260814\nCENTRAL INDEX KEY: ${cik}\n</SEC-HEADER>
<DOCUMENT><XML><edgarSubmission><reportCalendarOrQuarter>06-30-2026</reportCalendarOrQuarter><filingManager><name>USER IMPORT TEST</name></filingManager><tableEntryTotal>1</tableEntryTotal><tableValueTotal>1000</tableValueTotal></edgarSubmission></XML></DOCUMENT>
<DOCUMENT><XML><informationTable><infoTable><nameOfIssuer>IMPORTED TEST POSITION</nameOfIssuer><titleOfClass>COM</titleOfClass><cusip>111111111</cusip><value>1000</value><shrsOrPrnAmt><sshPrnamt>10</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt></infoTable></informationTable></XML></DOCUMENT>`;
  await page.getByLabel("SEC submission file", { exact: true }).setInputFiles({ name: "filing.txt", mimeType: "text/plain", buffer: Buffer.from(text) });
  await expect(page.getByTestId("reported-value")).toHaveText("$1K");
  await expect(page.getByText("User import · not SEC-authenticated", { exact: true })).toBeVisible();
  await page.reload();
  await expect(page.getByTestId("reported-value")).toHaveText("$1K");
  await expect(page.locator("tbody")).toContainText("IMPORTED TEST POSITION");
});
