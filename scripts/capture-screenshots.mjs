import { chromium } from "playwright";
import fs from "node:fs/promises";

const output = "docs/screenshots";
await fs.mkdir(output, { recursive: true });
const browser = await chromium.launch({ headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1 });
await page.goto("http://127.0.0.1:4173/amazon.html", { waitUntil: "networkidle", timeout: 120000 });
await page.waitForTimeout(500);
await page.screenshot({ path: `${output}/01-amazon-style-storefront.png`, fullPage: true });
await browser.close();
console.log("Captured the repository's actual static storefront page.");
