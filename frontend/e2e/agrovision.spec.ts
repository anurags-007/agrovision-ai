import path from "node:path";
import { expect, test } from "@playwright/test";

const ROOT_DIR = path.resolve(process.cwd(), "..");
const TEST_LEAF = path.join(
  ROOT_DIR,
  "ml",
  "dataset",
  "raw",
  "Tomato___Early_blight",
  "pv_00594.jpg"
);
const OOD_LEAF = path.join(
  ROOT_DIR,
  "ml",
  "dataset",
  "ood",
  "Peach___Bacterial_spot",
  "ood_000.jpg"
);
const SCREENSHOTS_DIR = path.join(ROOT_DIR, "docs", "screenshots");

test.describe("AgroVision AI End-to-End Verification", () => {
  test("full user & admin workflow across /, /login, /detect, /dashboard, /history, /admin", async ({
    page,
    context,
  }, testInfo) => {
    const isDesktop = testInfo.project.name === "chromium-desktop";
    const consoleErrors: string[] = [];
    const serverErrors: string[] = [];

    page.on("console", (msg) => {
      if (msg.type() === "error") {
        consoleErrors.push(msg.text());
      }
    });
    page.on("pageerror", (err) => {
      consoleErrors.push(err.message);
    });
    page.on("response", (resp) => {
      if (resp.status() >= 500) {
        serverErrors.push(`${resp.status()} ${resp.url()}`);
      }
    });

    // 1. Landing Page
    await page.goto("/");
    await expect(
      page.getByRole("heading", { name: /Detect Crop Leaf Diseases Early/i })
    ).toBeVisible();
    await expect(page.getByText(/Tomato/i).first()).toBeVisible();
    await expect(page.getByText(/Potato/i).first()).toBeVisible();
    await expect(page.getByText(/Bell Pepper/i).first()).toBeVisible();
    if (isDesktop) {
      await page.screenshot({
        path: path.join(SCREENSHOTS_DIR, "01_landing_page.png"),
        fullPage: true,
      });
    }

    // 2. Login as seeded admin
    await page.goto("/login");
    await page.getByLabel("Email Address").fill("admin@agrovision.ai");
    await page.getByLabel("Password").fill("AgroAdmin123!");
    await page.getByRole("button", { name: /Sign In/i }).click();
    await expect(page).toHaveURL(/\/dashboard/);

    // 3. Disease Detection & Results (Valid Leaf) + PDF Download
    await page.goto("/detect");
    await page.locator("#leaf-upload").setInputFiles(TEST_LEAF);
    await page.getByRole("button", { name: /Analyze Leaf/i }).click();
    await expect(page.getByText(/Diagnostic Report/i)).toBeVisible({ timeout: 25000 });
    await expect(page.getByText(/Tomato — Early Blight/i)).toBeVisible();
    await expect(page.getByAltText(/Lesion segmentation overlay mask/i)).toBeVisible();
    if (isDesktop) {
      const saliencyBtn = page.getByRole("button", { name: /Show Saliency/i });
      if ((await saliencyBtn.count()) > 0) {
        await saliencyBtn.click();
        await expect(page.getByRole("button", { name: /Show Original/i })).toBeVisible();
        await page.getByRole("button", { name: /Show Original/i }).click();
      }
      const [pdfDownload] = await Promise.all([
        page.waitForEvent("download"),
        page.getByRole("button", { name: /PDF Report/i }).click(),
      ]);
      expect(pdfDownload.suggestedFilename()).toMatch(/agrovision_scan_\d+\.pdf/);
      await page.screenshot({
        path: path.join(SCREENSHOTS_DIR, "02_detect_results.png"),
        fullPage: true,
      });

      // Verify Permalink /results/:id loads stored leaf, overlay, and localized guidance
      await page.getByRole("link", { name: /Open Permalink Report/i }).click();
      await expect(page).toHaveURL(/\/results\/\d+/);
      await expect(page.getByText(/Tomato — Early Blight/i)).toBeVisible();
      await expect(page.getByAltText(/Lesion segmentation overlay mask/i)).toBeVisible();
      await page.goto("/detect");
    }

    // 3b. OOD Unseen Crop Rejection, Language Switcher, and Offline Queue Check
    if (isDesktop) {
      await page.locator("#leaf-upload").setInputFiles(OOD_LEAF);
      await page.getByRole("button", { name: /Analyze Leaf/i }).click();
      await expect(
        page.getByText(/Unable to Confirm a Supported Crop Disease/i)
      ).toBeVisible({ timeout: 25000 });

      const langSelect = page.getByLabel("Language");
      await langSelect.selectOption("hi");
      await expect(page.getByRole("heading", { name: /पत्ती रोग पहचान/i })).toBeVisible();
      await langSelect.selectOption("mr");
      await expect(page.getByRole("heading", { name: /पान रोग निदान/i })).toBeVisible();
      await langSelect.selectOption("en");
      await expect(page.getByRole("heading", { name: /Leaf Disease Detection/i })).toBeVisible();

      // Offline PWA queue & online sync
      await context.setOffline(true);
      await page.locator("#leaf-upload").setInputFiles(TEST_LEAF);
      await page.getByRole("button", { name: /Analyze Leaf/i }).click();
      await expect(page.getByText(/Offline mode: leaf photo saved/i)).toBeVisible();
      await context.setOffline(false);
      await page.getByRole("button", { name: /Sync Now/i }).click();
      await expect(page.getByText(/Synced 1 offline queued scan/i)).toBeVisible({ timeout: 25000 });
    }

    // 4. Dashboard with Recharts
    await page.goto("/dashboard");
    await expect(page.getByText(/Farm Health Dashboard/i)).toBeVisible();
    await expect(page.getByText(/Total Scans/i)).toBeVisible();
    await expect(page.locator(".recharts-wrapper").first()).toBeVisible();
    if (isDesktop) {
      await page.screenshot({
        path: path.join(SCREENSHOTS_DIR, "03_dashboard.png"),
        fullPage: true,
      });
    }

    // 5. History Page + CSV Export + Delete Flow
    await page.goto("/history");
    await expect(page.getByRole("heading", { name: /Scan History/i })).toBeVisible();
    await expect(page.getByText(/Tomato — Early Blight/i).first()).toBeVisible();
    if (isDesktop) {
      const [csvDownload] = await Promise.all([
        page.waitForEvent("download"),
        page.getByRole("button", { name: /Export CSV/i }).click(),
      ]);
      expect(csvDownload.suggestedFilename()).toBe("agrovision_scan_history.csv");
      await page.getByPlaceholder(/Search crop/i).fill("Tomato");
      await page.getByRole("button", { name: /^Search$/i }).click();
      await expect(page.getByText(/Tomato — Early Blight/i).first()).toBeVisible();

      const rowCheckboxes = page.getByRole("checkbox", { name: /^Select scan /i });
      if ((await rowCheckboxes.count()) >= 1) {
        await rowCheckboxes.first().check();
        await page.getByRole("button", { name: /Delete Selected/i }).click();
      }
      await page.screenshot({
        path: path.join(SCREENSHOTS_DIR, "04_history.png"),
        fullPage: true,
      });
    }

    // 6. Admin Console (Confusion Matrix + Per-Class Table) & Agronomist Reviews Queue
    await page.goto("/reviews");
    await expect(page.getByRole("heading", { name: /Agronomist Review Queue/i })).toBeVisible();

    await page.goto("/admin");
    await expect(
      page.getByRole("heading", { name: /Admin System & Model Console/i })
    ).toBeVisible();
    await expect(page.getByText(/97\.39%/i)).toBeVisible();
    await expect(page.getByText(/convnext_tiny/i).first()).toBeVisible();
    if (isDesktop) {
      await expect(page.getByAltText(/Test Confusion Matrix/i)).toBeVisible();
      await page.screenshot({
        path: path.join(SCREENSHOTS_DIR, "05_admin.png"),
        fullPage: true,
      });
      const langSelectAdmin = page.getByLabel("Language");
      await langSelectAdmin.selectOption("hi");
      await expect(page.getByText(/मॉडल संस्करण/i)).toBeVisible();
      await langSelectAdmin.selectOption("mr");
      await expect(page.getByText(/मॉडेल आवृत्ती/i)).toBeVisible();
      await langSelectAdmin.selectOption("en");
      await expect(page.getByText(/Model Version/i)).toBeVisible();
    } else {
      await page.screenshot({
        path: path.join(SCREENSHOTS_DIR, "06_mobile_admin.png"),
        fullPage: true,
      });
    }

    // 7. Forgot Password route + EN -> HI -> MR localization check after logout
    if (isDesktop) {
      await page.getByRole("button", { name: /Logout/i }).click();
      await page.goto("/forgot-password");
      await expect(page.getByRole("heading", { name: /Reset Your Password/i })).toBeVisible();
      const langSelectForgot = page.getByLabel("Language");
      await langSelectForgot.selectOption("hi");
      await expect(page.getByRole("heading", { name: /अपना पासवर्ड रीसेट करें/i })).toBeVisible();
      await langSelectForgot.selectOption("mr");
      await expect(page.getByRole("heading", { name: /तुमचा पासवर्ड रीसेट करा/i })).toBeVisible();
      await langSelectForgot.selectOption("en");
      await page.getByLabel(/Email/i).fill("nobody@example.com");
      await page.getByRole("button", { name: /Send Reset Token/i }).click();
      await expect(page.getByText(/password reset instructions/i)).toBeVisible();
    }

    expect(consoleErrors).toEqual([]);
    expect(serverErrors).toEqual([]);
  });
});
