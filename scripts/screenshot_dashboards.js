// Render dashboard HTML files to PNG with headless Chromium.
// Usage: node scripts/screenshot_dashboards.js <dashboards dir> <out dir> <path to plotly.min.js>
// plotly.js is served from a local file instead of the CDN, so this works offline.
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

(async () => {
  const [src, dst, plotlyJs] = process.argv.slice(2);
  fs.mkdirSync(dst, { recursive: true });
  const js = fs.readFileSync(plotlyJs, "utf8");
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1150, height: 900 }, deviceScaleFactor: 2 });
  await page.route("**/cdn.plot.ly/**", (route) =>
    route.fulfill({ body: js, contentType: "application/javascript" }));
  for (const f of fs.readdirSync(src).filter((n) => n.endsWith(".html")).sort()) {
    await page.goto("file://" + path.resolve(src, f));
    await page.waitForTimeout(1500);
    const out = path.join(dst, f.replace(/\.html$/, ".png"));
    await page.screenshot({ path: out, fullPage: true });
    console.log("wrote " + out);
  }
  await browser.close();
})();
