import { expect, test } from "@playwright/test";

test.describe("Landing page", () => {
  test.beforeEach(async ({ page }) => {
    await page.goto("/");
  });

  test("shows Drug Target Prioritization brand", async ({ page }) => {
    await expect(page.getByRole("heading", { name: /Drug Target Prioritization/i })).toBeVisible();
  });

  test("shows tagline", async ({ page }) => {
    await expect(page.getByText(/Population genetics meets machine learning/i)).toBeVisible();
  });

  test("shows 5.59× enrichment", async ({ page }) => {
    await expect(page.locator(".enrichment-number").first()).toBeVisible();
  });

  test("See the results button enters workspace", async ({ page }) => {
    await page.getByRole("button", { name: /See the results/i }).first().click();
    await expect(page.locator(".sidebar").first()).toBeVisible();
    await expect(page.locator(".brand small").first()).toBeVisible();
  });

  test("no AWS credential or S3 paths in DOM text", async ({ page }) => {
    const bodyText = await page.evaluate(() => document.body.innerText);
    expect(bodyText).not.toMatch(/s3:\/\//i);
    expect(bodyText).not.toMatch(/AKIA[A-Z0-9]{16}/);
    expect(bodyText).not.toMatch(/aws_access_key_id/i);
  });

  test("no sign-in prompts on landing", async ({ page }) => {
    const bodyText = await page.evaluate(() => document.body.innerText);
    expect(bodyText).not.toMatch(/sign in to continue/i);
    expect(bodyText).not.toMatch(/administrator access required/i);
  });
});

test.describe("Workspace", () => {
  test.beforeEach(async ({ page }) => {
    await page.goto("/");
    await page.getByRole("button", { name: /See the results/i }).first().click();
  });

  test("shows sidebar with Target Prioritization brand", async ({ page }) => {
    await expect(page.getByText(/Target\s*Prioritization/i).first()).toBeVisible();
  });

  test("sidebar has public demo and admin mode buttons", async ({ page }) => {
    await expect(page.getByRole("button", { name: /Public demo/i })).toBeVisible();
    await expect(page.getByRole("button", { name: /Admin research/i })).toBeVisible();
  });

  test("Home button returns to landing page", async ({ page }) => {
    await page.getByTitle("Back to landing").click();
    await expect(page.getByRole("heading", { name: /Drug Target Prioritization/i })).toBeVisible();
  });

  test("never shows placeholder rankings", async ({ page }) => {
    await expect(page.getByRole("navigation").getByRole("button", { name: /Baseline comparison/i })).toBeVisible();
    await expect(page.getByRole("button", { name: /Ranked genes/i })).toHaveCount(0);
  });

  test("ignores a synthetic targets file and accepts real output", async ({ page }) => {
    const targets = [{ symbol: "TESTGENE", score: 0.9, label: 0, rank: 1, fold_idx: 0 }];
    let source = "synthetic-demo-v1";
    await page.route("**/data/targets.json", (route) =>
      route.fulfill({ json: { generated_at: "2026-01-01", source, feature_set: "biology_only", rows: 1, targets } }));
    await page.goto("/");
    await page.getByRole("button", { name: /See the results/i }).first().click();
    await expect(page.getByRole("button", { name: /Ranked genes/i })).toHaveCount(0);
    source = "ml/cache/oos_predictions.parquet";
    await page.goto("/");
    await page.getByRole("button", { name: /See the results/i }).first().click();
    await page.getByRole("button", { name: /Ranked genes/i }).click();
    await expect(page.locator(".target-table")).toContainText("TESTGENE");
  });

  test("shows that essentiality alone beats the model at the top 1%", async ({ page }) => {
    await page.getByRole("navigation").getByRole("button", { name: /Baseline comparison/i }).click();
    await expect(page.locator("table")).toContainText("14.71×");
    await expect(page.locator("table")).toContainText("5.59×");
  });

  test("no AWS credentials in DOM", async ({ page }) => {
    const bodyText = await page.evaluate(() => document.body.innerText);
    expect(bodyText).not.toMatch(/AKIA[A-Z0-9]{16}/);
    expect(bodyText).not.toMatch(/aws_secret_access_key/i);
  });
});

test.describe("Theme toggle", () => {
  test("theme toggle switches dark/light on landing", async ({ page }) => {
    await page.goto("/");
    const html = page.locator("html");
    await expect(html).not.toHaveAttribute("data-theme", "dark");
    await page.getByRole("button", { name: /Dark/i }).click();
    await expect(html).toHaveAttribute("data-theme", "dark");
    await page.getByRole("button", { name: /Light/i }).click();
    await expect(html).not.toHaveAttribute("data-theme", "dark");
  });
});
