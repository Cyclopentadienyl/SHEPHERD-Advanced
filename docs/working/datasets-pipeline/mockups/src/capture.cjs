// Capture the real shell once: Gradio's own style sheets and the page's body as the running
// service draws Research › Datasets (the dashboard's head, its style and scripts, comes from
// the code itself: build.py calls src.webui.app.dashboard_head()). Usage:
//   node capture.cjs http://127.0.0.1:8891/ui/ out.json [ro]
const { chromium } = require('playwright');
const fs = require('fs');
const [,, url, out, readOnly] = process.argv;
(async () => {
  const browser = await chromium.launch();
  // A read-only viewer is a request with a forwarding header (D8), as the shared walk asks.
  const ctx = await browser.newContext({ viewport: { width: 1850, height: 960 }, deviceScaleFactor: 1,
    extraHTTPHeaders: readOnly ? { 'X-Forwarded-For': '203.0.113.7' } : {} });
  const page = await ctx.newPage();
  await page.goto(url, { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#shep-tab-research-button', { timeout: 90000 });
  await page.waitForSelector('#shep-chips .shep-chips', { timeout: 90000 });
  await page.waitForTimeout(1500);
  await page.click('#shep-tab-research-button'); await page.waitForTimeout(800);
  await page.click('#shep-page-datasets-button'); await page.waitForTimeout(3000);
  const got = await page.evaluate(() => {
    const sheets = [];
    for (const s of document.styleSheets) {
      let text = '';
      try { text = [...s.cssRules].map((r) => r.cssText).join('\n'); } catch (e) { text = ''; }
      const own = s.ownerNode;
      sheets.push({ href: s.href, inline: !!(own && own.tagName === 'STYLE'), dashboard: !!(own && own.textContent && own.textContent.includes('--shep-bg:')), text });
    }
    const body = document.body.cloneNode(true);
    body.querySelectorAll('script').forEach((n) => n.remove());
    return { sheets, body: body.outerHTML, title: document.title };
  });
  fs.writeFileSync(out, JSON.stringify(got));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
