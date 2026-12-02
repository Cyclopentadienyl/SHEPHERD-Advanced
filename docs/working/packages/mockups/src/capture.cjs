// Capture the real shell once per base view: Gradio's own style sheets and the page's body as
// the running service draws it (the dashboard's head, its style and scripts, comes from the code
// itself: build.py calls src.webui.app.dashboard_head()). The Datasets mockups' capture.cjs,
// driven to the views the package states start from. Usage:
//   node capture.cjs http://127.0.0.1:8931/ui/ <out dir> [view ...]
// Views: ds (Research › Datasets › Workspaces, demo selected), ds_ro (the same, read-only),
// mp (Research › Models, Newest first, the second fine-tune selected), mp_family (By family,
// the same model selected), mp_results (its detail's Results segment).
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const [,, url, outDir, ...only] = process.argv;
const VIEWS = ['ds', 'ds_ro', 'mp', 'mp_family', 'mp_results'];
const FT2 = 'disease-tuned';

async function open(browser, readOnly) {
  // A read-only viewer is a request with a forwarding header (D8), as the shared walk asks.
  const ctx = await browser.newContext({ viewport: { width: 1850, height: 960 }, deviceScaleFactor: 1,
    extraHTTPHeaders: readOnly ? { 'X-Forwarded-For': '203.0.113.7' } : {} });
  const page = await ctx.newPage();
  await page.goto(url, { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#shep-tab-research-button', { timeout: 90000 });
  await page.waitForSelector('#shep-chips .shep-chips', { timeout: 90000 });
  await page.waitForTimeout(1500);
  await page.click('#shep-tab-research-button'); await page.waitForTimeout(800);
  return { ctx, page };
}

async function datasets(page) {
  await page.click('#shep-page-datasets-button'); await page.waitForTimeout(3000);
}

async function models(page, order, segment) {
  await page.click('#shep-page-models-button'); await page.waitForTimeout(4000);
  // Select the second fine-tune's latest save: its run row unfolds, then its file row selects.
  await page.locator(`#shep-page-models tr:has-text("${FT2}")`).first().click();
  await page.waitForTimeout(1500);
  await page.locator('#shep-page-models tr:has-text("Latest save")').first().click();
  await page.waitForTimeout(2500);
  if (order) {
    await page.click(`#shep-mp-order label:has-text("${order}")`); await page.waitForTimeout(3500);
  }
  if (segment) {
    await page.click(`#shep-mp-seg label:has(input[value="${segment}"])`); await page.waitForTimeout(3000);
  }
}

async function grab(page, file) {
  const got = await page.evaluate(() => {
    const sheets = [];
    for (const s of document.styleSheets) {
      let text = '';
      try { text = [...s.cssRules].map((r) => r.cssText).join('\n'); } catch (e) { text = ''; }
      const own = s.ownerNode;
      sheets.push({ href: s.href, inline: !!(own && own.tagName === 'STYLE'), dashboard: !!(own && own.textContent && own.textContent.includes('--shep-bg:')), text });
    }
    // A field's value and a box's tick live in properties the clone would drop: kept as attributes.
    for (const i of document.querySelectorAll('input, textarea')) {
      if (i.type === 'checkbox' || i.type === 'radio') { if (i.checked) i.setAttribute('checked', ''); else i.removeAttribute('checked'); }
      else i.setAttribute('value', i.value);
    }
    const body = document.body.cloneNode(true);
    body.querySelectorAll('script').forEach((n) => n.remove());
    return { sheets, body: body.outerHTML, title: document.title, root: document.documentElement.outerHTML.slice(0, 600) };
  });
  fs.writeFileSync(file, JSON.stringify(got));
}

(async () => {
  fs.mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch();
  for (const view of VIEWS.filter((v) => !only.length || only.includes(v))) {
    const { ctx, page } = await open(browser, view === 'ds_ro');
    if (view.startsWith('ds')) await datasets(page);
    else await models(page, view === 'mp_family' ? 'By family' : '', view === 'mp_results' ? 'results' : '');
    await grab(page, path.join(outDir, `capture_${view}.json`));
    await page.screenshot({ path: path.join(outDir, `capture_${view}.png`) });
    console.log('captured', view);
    await ctx.close();
  }
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
