import { expect, test } from "@playwright/test";
import path from "node:path";

const FILES = path.resolve(process.cwd(), "../backend/tests/fixtures/files");
const shots = path.resolve(process.cwd(), "../docs/screenshots");

test("mobile layout has no horizontal overflow", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Create one" }).click();
  await page.getByLabel("Email").fill(`m${Date.now()}@example.com`);
  await page.getByLabel("Password").fill("a-very-long-password");
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page.getByRole("heading", { name: /Welcome/ })).toBeVisible();
  const overflow = async () => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(await overflow()).toBeLessThanOrEqual(1);
  await page.getByRole("button", { name: "Open menu" }).click();
  await page.getByRole("link", { name: "AI Detector", exact: true }).click();
  await page.getByLabel("Choose files to upload").setInputFiles(path.join(FILES, "mixed.txt"));
  await page.getByRole("button", { name: "Analyze document" }).click();
  await expect(page.getByText("Document AI-indicator score")).toBeVisible();
  expect(await overflow()).toBeLessThanOrEqual(1);
  await page.screenshot({ path: `${shots}/mobile-analysis.png`, fullPage: false });
});
