// Screenshot every state of the Datasets mockups and measure what the skill's checks ask for.
// Usage: node shoot.cjs <mockups dir> [state ...]
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const dir = path.resolve(process.argv[2]);
const only = process.argv.slice(3);
const states = JSON.parse(fs.readFileSync(path.join(dir, 'states.json'), 'utf8')).filter((s) => !only.length || only.includes(s));
const SIZES = [[1850, 960], [1280, 720]];
const shots = path.join(dir, 'shots');
fs.mkdirSync(shots, { recursive: true });

// What each screenshot is checked for (measured in the page, after the shell's layout pass):
// the smallest text drawn, sideways scroll of the page, the scroll regions and their cue,
// buttons and fields that overlap one another, and text cut by its own box.
const MEASURE = () => {
  const out = { minFont: 99, minFontText: '', sideways: false, regions: [], overlaps: [], clipped: [] };
  const de = document.documentElement;
  out.sideways = de.scrollWidth > de.clientWidth + 1;
  out.layout = de.getAttribute('data-shep-layout');
  const page = document.getElementById('shep-page-datasets');
  const walker = document.createTreeWalker(page, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    const p = n.parentElement;
    if (!n.data.trim() || !p || !p.getClientRects().length) continue;
    if (p.closest('[hidden], .sr-only, .shep-ds-helps')) continue;
    const cs = getComputedStyle(p);
    if (cs.visibility === 'hidden' || cs.display === 'none') continue;
    const f = parseFloat(cs.fontSize);
    if (f < out.minFont) { out.minFont = f; out.minFontText = n.data.trim().slice(0, 40); }
  }
  for (const el of page.querySelectorAll('*')) {
    const cs = getComputedStyle(el);
    if ((cs.overflowY === 'auto' || cs.overflowY === 'scroll') && el.scrollHeight > el.clientHeight + 1 && el.clientHeight > 40) {
      out.regions.push({ id: el.id || el.className.slice(0, 40), more: el.hasAttribute('data-shep-more'), edge: el.hasAttribute('data-shep-more-edge'), h: el.clientHeight, sh: el.scrollHeight });
    }
  }
  const seen = (c) => { const q = c.getBoundingClientRect(); if (!q.width || !q.height) return false;
    const hit = document.elementFromPoint(q.left + q.width / 2, q.top + q.height / 2); return !!hit && (c.contains(hit) || hit.contains(c)); };
  const ctrls = [...page.querySelectorAll('button, input:not([type=radio]):not([type=hidden]), fieldset.shep-seg')].filter((c) => c.getClientRects().length && seen(c));
  // Each control's drawn box: its box cut by every ancestor that clips (a scroll region's edge).
  const drawnBox = (c) => {
    let q = c.getBoundingClientRect(); let box = { left: q.left, top: q.top, right: q.right, bottom: q.bottom };
    for (let a = c.parentElement; a; a = a.parentElement) {
      const s = getComputedStyle(a);
      if (s.overflowX === 'visible' && s.overflowY === 'visible') continue;
      const r = a.getBoundingClientRect();
      box = { left: Math.max(box.left, r.left), top: Math.max(box.top, r.top), right: Math.min(box.right, r.right), bottom: Math.min(box.bottom, r.bottom) };
    }
    return box;
  };
  const rects = ctrls.map(drawnBox);
  for (let i = 0; i < ctrls.length; i++) {
    for (let j = i + 1; j < ctrls.length; j++) {
      if (ctrls[i].contains(ctrls[j]) || ctrls[j].contains(ctrls[i])) continue;
      const a = rects[i], b = rects[j];
      const x = Math.min(a.right, b.right) - Math.max(a.left, b.left), y = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (x > 1 && y > 1) out.overlaps.push([(ctrls[i].innerText || ctrls[i].id || '').slice(0, 30), (ctrls[j].innerText || ctrls[j].id || '').slice(0, 30)]);
    }
  }
  for (const el of page.querySelectorAll('button, td, dd, p, span.shep-st-w, label')) {
    if (!el.getClientRects().length) continue;
    const cs = getComputedStyle(el);
    if (cs.overflowX !== 'visible' && el.scrollWidth > el.clientWidth + 1 && cs.textOverflow !== 'ellipsis') out.clipped.push((el.innerText || '').slice(0, 40));
  }
  return out;
};

(async () => {
  const browser = await chromium.launch();
  const report = {};
  for (const state of states) {
    report[state] = {};
    for (const [w, h] of SIZES) {
      const ctx = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2 });
      const page = await ctx.newPage();
      await page.goto('file://' + path.join(dir, state + '.html'));
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(400);
      await page.evaluate(() => window.ShepShell && window.ShepShell.update());
      await page.waitForTimeout(600);
      await page.screenshot({ path: path.join(shots, `${state}_${w}x${h}.png` ) });
      report[state][`${w}x${h}`] = await page.evaluate(MEASURE);
      await ctx.close();
    }
  }
  fs.writeFileSync(path.join(shots, 'check.json'), JSON.stringify(report, null, 1));
  for (const [s, v] of Object.entries(report)) {
    for (const [size, m] of Object.entries(v)) {
      console.log(`${s} ${size} layout=${m.layout} min=${m.minFont} sideways=${m.sideways} regions=${m.regions.map((r) => r.id + (r.more ? '+cue' : '')).join(',')} overlaps=${m.overlaps.length} clipped=${m.clipped.length}`);
    }
  }
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
