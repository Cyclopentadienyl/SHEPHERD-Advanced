// Screenshot every state of the package mockups and measure what the skill's checks ask for
// (the Datasets mockups' shoot.cjs, with the footer and mark-contrast checks added).
// Usage: node shoot.cjs <out dir> [state ...]
// Sizes: 1850 x 960 (the owner's window) and 1280 x 720 (the display floor) for every state;
// 960 x 1080 (stacked) for the states states.json marks `stacked`, the place the state is
// about brought into view first, as the page's own scroll does (E.9).
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const dir = path.resolve(process.argv[2]);
const only = process.argv.slice(3);
const states = JSON.parse(fs.readFileSync(path.join(dir, 'states.json'), 'utf8'))
  .filter((s) => !only.length || only.includes(s.state));
const shots = path.join(dir, 'shots');
fs.mkdirSync(shots, { recursive: true });

// What each screenshot is checked for, measured in the page after the shell's layout pass:
// - minFont: the smallest text drawn (every text node drawn and not kept for a screen reader);
// - sideways: the page scrolls sideways; pageScrolls: the frame itself scrolls down;
// - regions: every element that scrolls (more than it shows), with its cue, and the most in one
//   panel (`perPanel`, the one-scroll-region rule);
// - overlaps: drawn controls over one another (each box cut by its scroll region's edge);
// - clipped: text cut by its own box;
// - footer: each footer's buttons inside the window (the footer in view);
// - marks: each status mark's contrast with its ground (3:1, a graphic) and its word's (4.5:1),
//   the grey generation's border (3:1) and text (4.5:1); the lowest of each, and any under;
// - sidewaysRegions: every element that scrolls sideways (more than it shows), with its cue;
// - famSel: the selected family node wholly inside what clips it and the window, or its region
//   showing its cue (review PKM-05: the lit node was cut at the floor and nothing measured it);
// - rowMarked: a list row drawn as the one beside its details (its tint), and aria-current
//   (review PKM-02: the import form and a package job mark none);
// - decisions: on the import preview, whether the workspace name field, the results box and its
//   duty line are wholly in view while Import package is enabled (review PKM-03, PKM-04).
const MEASURE = () => {
  const out = { minFont: 99, minFontText: '', sideways: false, pageScrolls: false, regions: [], perPanel: 0,
    overlaps: [], clipped: [], footer: [], marks: { lowShape: 99, lowWord: 99, under: [] },
    sidewaysRegions: [], famSel: null, rowMarked: null };
  const de = document.documentElement;
  out.layout = de.getAttribute('data-shep-layout');
  out.sideways = de.scrollWidth > de.clientWidth + 1;
  const page = ['shep-page-datasets', 'shep-page-models'].map((id) => document.getElementById(id))
    .find((p) => p && p.getClientRects().length && p.getBoundingClientRect().height > 0);
  const vis = (el) => { if (!el.getClientRects().length) return false; const cs = getComputedStyle(el);
    return cs.visibility !== 'hidden' && cs.display !== 'none'; };
  const walker = document.createTreeWalker(page, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    const p = n.parentElement;
    if (!n.data.trim() || !p || !vis(p)) continue;
    if (p.closest('[hidden], .sr-only, #shep-pk-helps, details:not([open]) > :not(summary)')) continue;
    const f = parseFloat(getComputedStyle(p).fontSize);
    if (f < out.minFont) { out.minFont = f; out.minFontText = n.data.trim().slice(0, 40); }
  }
  const scrollers = [];
  for (const el of document.querySelectorAll('body *')) {
    const cs = getComputedStyle(el);
    if ((cs.overflowY === 'auto' || cs.overflowY === 'scroll') && el.scrollHeight > el.clientHeight + 1 && el.clientHeight > 40 && vis(el)) {
      scrollers.push(el);
      out.regions.push({ id: el.id || String(el.className).slice(0, 40), more: el.hasAttribute('data-shep-more'),
        edge: el.hasAttribute('data-shep-more-edge'), h: el.clientHeight, sh: el.scrollHeight });
    }
  }
  for (const el of page.querySelectorAll('*')) {
    const cs = getComputedStyle(el);
    if ((cs.overflowX === 'auto' || cs.overflowX === 'scroll') && el.scrollWidth > el.clientWidth + 1 && vis(el)) {
      out.sidewaysRegions.push({ id: el.id || String(el.className).slice(0, 40), w: el.clientWidth, sw: el.scrollWidth });
    }
  }
  const sel = page.querySelector('.shep-fam-node.shep-sel');
  if (sel && vis(sel)) {
    const q = sel.getBoundingClientRect();
    let box = { left: 0, top: 0, right: innerWidth, bottom: innerHeight }, cue = false;
    for (let a = sel.parentElement; a; a = a.parentElement) {
      const s = getComputedStyle(a);
      if (s.overflowX === 'visible' && s.overflowY === 'visible') continue;
      const r = a.getBoundingClientRect();
      box = { left: Math.max(box.left, r.left), top: Math.max(box.top, r.top), right: Math.min(box.right, r.right), bottom: Math.min(box.bottom, r.bottom) };
      if (a.hasAttribute('data-shep-more') || a.hasAttribute('data-shep-more-edge')) cue = true;
    }
    const whole = q.left >= box.left - 0.5 && q.right <= box.right + 0.5 && q.top >= box.top - 0.5 && q.bottom <= box.bottom + 0.5;
    out.famSel = { whole, cue, orient: (document.querySelector('[data-fam-orient]') || de).getAttribute('data-fam-orient') };
  }
  const wholeIn = (el) => {
    if (!el || !vis(el)) return null;
    const q = el.getBoundingClientRect();
    let box = { left: 0, top: 0, right: innerWidth, bottom: innerHeight };
    for (let a = el.parentElement; a; a = a.parentElement) {
      const s = getComputedStyle(a);
      if (s.overflowX === 'visible' && s.overflowY === 'visible') continue;
      const r = a.getBoundingClientRect();
      box = { left: Math.max(box.left, r.left), top: Math.max(box.top, r.top), right: Math.min(box.right, r.right), bottom: Math.min(box.bottom, r.bottom) };
    }
    return q.top >= box.top - 0.5 && q.bottom <= box.bottom + 0.5;
  };
  const go = document.querySelector('#shep-ds-pkg-go');
  if (go && document.querySelector('#shep-ds-pkg-results')) {
    out.decisions = { go: go.disabled ? 'dimmed' : go.innerText.trim(),
      name: wholeIn(document.querySelector('#shep-in-shep-ds-pkg-name')),
      box: wholeIn(document.querySelector('#shep-ds-pkg-results label')),
      duty: wholeIn(document.querySelector('[data-pk-check="duty"]')) };
  }
  const marked = document.querySelector('#shep-ds-table tr.shep-on');
  if (marked) {
    const td = marked.querySelector('td');
    out.rowMarked = { tinted: getComputedStyle(td).backgroundColor !== 'rgba(0, 0, 0, 0)', current: marked.hasAttribute('aria-current') };
  }
  const panels = [...page.querySelectorAll('.shep-panel, .shep-model-main, .shep-model-foot, .shep-model-aside')].filter(vis);
  for (const p of panels) out.perPanel = Math.max(out.perPanel, scrollers.filter((s) => p.contains(s)).length);
  const scroller = document.scrollingElement;
  out.pageScrolls = scroller.scrollHeight > scroller.clientHeight + 1;
  const seen = (c) => { const q = c.getBoundingClientRect(); if (!q.width || !q.height) return false;
    const hit = document.elementFromPoint(q.left + q.width / 2, q.top + q.height / 2); return !!hit && (c.contains(hit) || hit.contains(c)); };
  // A control in a closed disclosure is not drawn (Chromium keeps its box): never counted.
  const ctrls = [...page.querySelectorAll('button, input:not([type=radio]):not([type=hidden]), fieldset.shep-seg')]
    .filter((c) => vis(c) && seen(c) && !c.closest('details:not([open]) > :not(summary)'));
  const drawnBox = (c) => {
    const q = c.getBoundingClientRect(); let box = { left: q.left, top: q.top, right: q.right, bottom: q.bottom };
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
      if (ctrls[i].contains(ctrls[j]) || ctrls[j].contains(ctrls[i]) || ctrls[i].closest('label') === ctrls[j].closest('label') && ctrls[i].closest('label')) continue;
      const a = rects[i], b = rects[j];
      const x = Math.min(a.right, b.right) - Math.max(a.left, b.left), y = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (x > 1 && y > 1) out.overlaps.push([(ctrls[i].innerText || ctrls[i].id || '').slice(0, 30), (ctrls[j].innerText || ctrls[j].id || '').slice(0, 30)]);
    }
  }
  for (const el of page.querySelectorAll('button, td, dd, dt, p, span.shep-st-w, label, h2, h3')) {
    if (!vis(el)) continue;
    const cs = getComputedStyle(el);
    if (cs.overflowX !== 'visible' && el.scrollWidth > el.clientWidth + 1 && cs.textOverflow !== 'ellipsis') out.clipped.push((el.innerText || '').slice(0, 40));
  }
  for (const ft of page.querySelectorAll('.shep-panel-ft, .shep-model-foot, .shep-mp-aside-ft')) {
    if (!vis(ft)) continue;
    for (const b of ft.querySelectorAll(':scope > button, :scope > .block button')) {
      if (!vis(b) || b.closest('#shep-mp-detail')) continue;
      const q = b.getBoundingClientRect();
      out.footer.push({ b: (b.innerText || '').trim().slice(0, 28), inView: q.top >= 0 && q.bottom <= innerHeight + 0.5 && q.left >= 0 && q.right <= innerWidth + 0.5 });
    }
  }
  // Contrast: each colour against the ground drawn under it (the nearest ground with alpha).
  const rgb = (s) => { const m = s.match(/[\d.]+/g); return m ? m.map(Number) : [0, 0, 0, 1]; };
  const ground = (el) => { for (let a = el; a; a = a.parentElement) { const c = rgb(getComputedStyle(a).backgroundColor); if ((c[3] === undefined ? 1 : c[3]) > 0.5) return c; } return [255, 255, 255, 1]; };
  const lum = (c) => { const [r, g, b] = c.slice(0, 3).map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  const ratio = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
  for (const m of page.querySelectorAll('.shep-st, .shep-nb-mark')) {
    if (!vis(m)) continue;
    const shape = m.classList.contains('shep-nb-mark') ? m : m.querySelector('.shep-st-shape');
    if (shape && vis(shape)) {
      const k = ratio(rgb(getComputedStyle(shape).color), ground(shape));
      out.marks.lowShape = Math.min(out.marks.lowShape, +k.toFixed(2));
      if (k < 3) out.marks.under.push(['shape', (m.innerText || '').slice(0, 30), +k.toFixed(2)]);
    }
    const word = m.classList.contains('shep-nb-mark') ? m.parentElement.querySelector('.shep-st-w, .shep-nb-text') : m.querySelector('.shep-st-w');
    if (word && vis(word)) {
      const k = ratio(rgb(getComputedStyle(word).color), ground(word));
      out.marks.lowWord = Math.min(out.marks.lowWord, +k.toFixed(2));
      if (k < 4.5) out.marks.under.push(['word', (word.innerText || '').slice(0, 30), +k.toFixed(2)]);
    }
  }
  for (const g of page.querySelectorAll('.shep-fam-gone')) {
    if (!vis(g)) continue;
    const cs = getComputedStyle(g);
    const b = ratio(rgb(cs.borderTopColor), ground(g.parentElement)), t = ratio(rgb(cs.color), ground(g));
    out.marks.greyBorder = +b.toFixed(2); out.marks.greyText = +t.toFixed(2);
    if (b < 3) out.marks.under.push(['grey border', '', +b.toFixed(2)]);
    if (t < 4.5) out.marks.under.push(['grey text', '', +t.toFixed(2)]);
  }
  return out;
};

(async () => {
  const browser = await chromium.launch();
  const report = {};
  for (const s of states) {
    report[s.state] = {};
    const sizes = [[1850, 960], [1280, 720]].concat(s.stacked ? [[960, 1080]] : []);
    for (const [w, h] of sizes) {
      const ctx = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1 });
      const page = await ctx.newPage();
      await page.goto('file://' + path.join(dir, s.state + '.html'));
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(400);
      await page.evaluate(() => window.ShepShell && window.ShepShell.update());
      await page.waitForTimeout(600);
      if (s.show) {
        await page.evaluate((sel) => { const el = document.querySelector(sel); if (el) el.scrollIntoView({ block: 'center' }); }, s.show);
        await page.waitForTimeout(300);
      } else if (w < h) {
        await page.evaluate(() => {
          const el = document.querySelector('#shep-ds-pkg-panel, #shep-mp-export-panel, .shep-fam-forest');
          if (el) el.scrollIntoView({ block: 'start' });
        });
        await page.waitForTimeout(300);
      }
      await page.screenshot({ path: path.join(shots, `${s.state}_${w}x${h}.png`) });
      report[s.state][`${w}x${h}`] = await page.evaluate(MEASURE);
      await ctx.close();
    }
  }
  fs.writeFileSync(path.join(dir, 'check.json'), JSON.stringify(report, null, 1) + '\n');
  for (const [s, v] of Object.entries(report)) {
    for (const [size, m] of Object.entries(v)) {
      const offFooter = m.footer.filter((f) => !f.inView).map((f) => f.b);
      console.log(`${s} ${size} layout=${m.layout} min=${m.minFont} sideways=${m.sideways} pageScrolls=${m.pageScrolls} ` +
        `perPanel=${m.perPanel} regions=${m.regions.map((r) => r.id + (r.more ? '+cue' : r.edge ? '+edge' : '')).join(',')} ` +
        `overlaps=${m.overlaps.length} clipped=${m.clipped.length} footerOut=${offFooter.join('|')} ` +
        `marks=${m.marks.lowShape}/${m.marks.lowWord}${m.marks.greyBorder ? ` grey=${m.marks.greyBorder}/${m.marks.greyText}` : ''} under=${m.marks.under.length}` +
        ` sidewaysRegions=${m.sidewaysRegions.map((r) => r.id).join(',')}` +
        (m.famSel ? ` famSel=${m.famSel.orient}/${m.famSel.whole ? 'whole' : m.famSel.cue ? 'cue' : 'CUT'}` : '') +
        (m.rowMarked ? ` row=${m.rowMarked.tinted ? 'tinted' : 'plain'}/${m.rowMarked.current ? 'current' : '-'}` : '') +
        (m.decisions ? ` decisions=go:${m.decisions.go},name:${m.decisions.name},box:${m.decisions.box},duty:${m.decisions.duty}` : ''));
    }
  }
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
