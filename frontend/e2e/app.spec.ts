import { expect, test, type Page } from "@playwright/test";
import path from "node:path";

const FILES = path.resolve(process.cwd(), "../backend/tests/fixtures/files");
const shots = path.resolve(process.cwd(), "../docs/screenshots");

async function register(page: Page, email: string) {
  await page.goto("/");
  await page.getByRole("button", { name: "Create one" }).click();
  await page.getByLabel("Name").fill("Test User");
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password").fill("a-very-long-password");
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page.getByRole("heading", { name: /Welcome/ })).toBeVisible();
}

test("full workflow: upload → detect → highlight → download → humanize → review → re-analyse", async ({ page }) => {
  await register(page, `e2e${Date.now()}@example.com`);
  await page.screenshot({ path: `${shots}/dashboard-empty.png` });

  // ---- detector: upload Word document
  await page.getByRole("link", { name: "AI Detector" }).first().click();
  await page.getByLabel("Choose files to upload").setInputFiles(path.join(FILES, "mixed.docx"));
  await page.getByRole("button", { name: "Analyze document" }).click();
  await expect(page.getByText("Document AI-indicator score")).toBeVisible();
  const marks = page.locator("mark.hl-ai");
  await expect(marks.first()).toBeVisible();
  expect(await marks.count()).toBeGreaterThan(0);
  await page.screenshot({ path: `${shots}/analysis.png`, fullPage: false });

  // navigate & inspect a highlighted passage
  await page.getByRole("button", { name: "Next highlighted passage" }).click();
  await expect(page.getByText(/Elevated AI indicators|Uncertain — review/).first()).toBeVisible();
  await page.getByRole("button", { name: "Zoom in" }).click();
  await expect(page.getByText("110%")).toBeVisible();
  await page.screenshot({ path: `${shots}/analysis-selected.png` });

  // downloads
  const [pdf] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Annotated PDF" }).click()]);
  expect(pdf.suggestedFilename()).toMatch(/annotated\.pdf$/);
  const [wordFile] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Annotated Word" }).click()]);
  expect(wordFile.suggestedFilename()).toMatch(/annotated\.docx$/);

  // page view renders annotated pages
  await page.getByRole("tab", { name: "Page view" }).click();
  await expect(page.getByAltText("Page 1 with highlights")).toBeVisible();
  await page.screenshot({ path: `${shots}/page-view.png` });
  await page.getByRole("tab", { name: "Interactive" }).click();

  // ---- send flagged paragraph to humanizer
  await page.getByRole("button", { name: "Next highlighted passage" }).click();
  await page.getByRole("button", { name: "Revise this paragraph in Humanizer" }).click();
  await expect(page.getByRole("heading", { name: "Humanizer" })).toBeVisible();
  await expect(page.getByText(/Selected passages only \(1\)/)).toBeVisible();
  await page.getByLabel("Writing style").selectOption("academic");
  await page.screenshot({ path: `${shots}/humanizer.png` });
  await page.getByRole("button", { name: "Humanize", exact: true }).click();
  await expect(page.getByText(/paragraphs changed/)).toBeVisible();
  await page.screenshot({ path: `${shots}/revision.png` });

  // reject one change, then save and export
  const change = page.locator("button[aria-pressed]").first();
  await change.click();
  await expect(change).toHaveAttribute("aria-pressed", "false");
  await page.getByRole("button", { name: "Save changes" }).click();
  await expect(page.getByText("Revision saved.")).toBeVisible();
  const [rev] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Word" }).click()]);
  expect(rev.suggestedFilename()).toMatch(/revised\.docx$/);
  const [txt] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "TXT" }).click()]);
  expect(txt.suggestedFilename()).toMatch(/revised\.txt$/);

  // manual edit + restore
  await page.getByRole("button", { name: "Edit" }).first().click();
  await page.getByLabel(/Edit paragraph/).first().fill("Manually edited paragraph.");
  await page.getByRole("button", { name: "Done" }).click();
  await expect(page.getByText("Manually edited paragraph.")).toBeVisible();
  await page.getByRole("button", { name: "Restore original" }).click();

  // re-analyse revised text
  await page.getByRole("button", { name: "Analyze revised text" }).click();
  await expect(page.getByText("Document AI-indicator score")).toBeVisible();
  await expect(page.getByRole("heading", { name: /revision/ })).toBeVisible();

  // ---- paste text
  await page.getByRole("link", { name: "AI Detector" }).first().click();
  await page.getByRole("tab", { name: "Paste text" }).click();
  await page.getByLabel("Text").fill("This is far too short.");
  await page.getByRole("button", { name: "Analyze text" }).click();
  await expect(page.getByText("Too little text").first()).toBeVisible();

  // ---- invalid file shows a clear error
  await page.getByRole("link", { name: "AI Detector" }).first().click();
  await page.getByLabel("Choose files to upload").setInputFiles([path.join(FILES, "corrupt.pdf"), path.join(FILES, "mixed.txt")]);
  await page.getByRole("button", { name: "Analyze 2 documents" }).click();
  await expect(page.getByText(/appears to be corrupted/)).toBeVisible();

  // ---- history: rename, delete
  await page.getByRole("link", { name: "History" }).first().click();
  await expect(page.getByText("mixed").first()).toBeVisible();
  await page.screenshot({ path: `${shots}/history.png` });
  await page.getByRole("button", { name: /Rename mixed/ }).first().click();
  await page.getByLabel("New name").fill("Renamed essay");
  await page.getByRole("button", { name: "Save" }).click();
  await expect(page.getByText("Renamed essay")).toBeVisible();
  await page.getByRole("button", { name: /Delete Renamed essay/ }).click();
  await page.getByRole("button", { name: "Delete", exact: true }).click();
  await expect(page.getByText("Renamed essay")).toHaveCount(0);

  // ---- dashboard stats & dark mode
  await page.getByRole("link", { name: "Dashboard" }).click();
  await expect(page.getByText("Recent analyses")).toBeVisible();
  await page.getByRole("button", { name: /Switch to dark theme/ }).click();
  await expect(page.locator("html")).toHaveClass(/dark/);
  await page.screenshot({ path: `${shots}/dashboard-dark.png` });
  await page.getByRole("link", { name: "Settings" }).click();
  await expect(page.getByText("Reachable")).toBeVisible();
});

test("session persists across reload and logout works", async ({ page }) => {
  await register(page, `e2e-s${Date.now()}@example.com`);
  await page.reload();
  await expect(page.getByRole("heading", { name: /Welcome/ })).toBeVisible();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();
});
