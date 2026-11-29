import { test, expect } from "@playwright/test";
const api = process.env.ALPHA_TEST_API!;
const base = process.env.ALPHA_TEST_URL!;
test.beforeEach(async ({ page }) => {
  await page.request.post(`${api}/__test__/scenario`, { data: { mode: "empty" } });
  await page.route("**/*", route => route.request().url().startsWith(base + "/") || route.request().url().startsWith(api + "/") ? route.continue() : route.abort());
});
test("Legacy navigation preserves scanner links, method explanations and SEC workflow", async ({ page }) => {
  const errors: string[] = []; page.on("pageerror", e => errors.push(e.message));
  await page.goto("/terminal");
  await page.getByRole("navigation", { name: "Main navigation", exact: true }).getByRole("link", { name: "Legacy", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Legacy research", exact: true })).toBeVisible();
  await expect(page.getByRole("navigation", { name: "Main navigation", exact: true }).getByRole("link", { name: "Legacy", exact: true })).toHaveAttribute("aria-current", "page");
  for (const [name, href] of [["Alpha Candidates", "/?view=alpha"], ["Agent Bot", "/?view=agent"], ["Institutional Scanner", "/?view=institutional"], ["NYSE SMID Agent", "/?view=nyse_smid"], ["US Multibagger Scanner", "/?view=multibagger"], ["Custom Lists", "/lists"]]) {
    await expect(page.getByRole("main").getByRole("link", { name, exact: true })).toHaveAttribute("href", href);
  }
  await page.getByText("Info: SEC Fund Filings · 13F", { exact: true }).click();
  await expect(page.getByText(/Options values are underlying reported value/)).toBeVisible();
  await expect(page.getByRole("heading", { name: "Quantitative Stock Screening · historical guide", exact: true })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  await page.getByRole("link", { name: "Open SEC Fund Filings", exact: true }).click();
  await expect(page.getByTestId("reported-value")).toHaveText("$12B");
  await expect(page.getByText("Cover totals reconciled", { exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "SEC filing", exact: true })).toHaveAttribute("href", /-index.html$/);
  await expect(page.getByText("26 shown · 1/26 filings loaded", { exact: true })).toBeVisible();
  await expect(page.getByLabel("Filing period", { exact: true })).toHaveValue("0002045724-26-000002");
  await expect(page.getByRole("button", { name: "Refresh fund filings", exact: true })).toBeEnabled();
  await expect(page.getByRole("button", { name: "Import SEC submission", exact: true })).toBeEnabled();
  await expect(page.getByText("Not assets under management", { exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "Full submission", exact: true })).toHaveAttribute("href", /0002045724-26-000002.txt$/);
  expect(errors).toEqual([]);
});
test("Legacy move finder surfaces missing provider configuration without fetching on page load", async ({ page }) => {
  let calls = 0;
  await page.route(`${api}/api/move-finder**`, route => { calls++; return route.fulfill({ status: 422, contentType: "application/json", body: JSON.stringify({ detail: "Move finder requires FMP_API_KEY and biggest-gainers endpoint access." }) }); });
  await page.goto("/legacy");
  await expect(page.getByRole("heading", { name: "Legacy research", exact: true })).toBeVisible();
  expect(calls).toBe(0);
  await page.getByRole("button", { name: "Run move finder", exact: true }).click();
  await expect(page.getByRole("main").getByRole("alert")).toContainText("requires FMP_API_KEY");
  expect(calls).toBe(1);
});
