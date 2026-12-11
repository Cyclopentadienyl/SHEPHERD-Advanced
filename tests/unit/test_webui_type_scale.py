"""
The type scale follows the reader's text size (LR2h)
=====================================================
The owner's supplement LR-S O4; docs/working/layout-robustness/PLAN.md §7 (LR2h); the
WebUI skill's §2 (three sizes, two weights) and §10 (the 14 px floor, 1.4.4).

- The shared tokens (`style.SHELL_CSS`' ``--shep-title-size``, ``--shep-body-size``,
  ``--shep-key-size``, ``--shep-label-size``) and the Gradio theme's text sizes
  (`app.TEXT_SIZE`) are in rem: 20, 15 and 14 px at the browser's default 16 px, the
  14 px floor 0.875rem of whatever the reader sets.
- Every style sheet sizes its text by those tokens: no page converts a size of its
  own, nothing sets the root's size, and the only px font sizes left are the close
  glyphs (``×``) drawn in a px hit box (`KEPT_PX`, each with its reason).
- In Chromium, under the browser's own default-font-size setting (a persistent
  profile whose Preferences set ``webkit.webprefs.default_font_size``, LR1e's method:
  the browser's text setting, not an injected style), every token, the controls that
  inherit them (a Gradio label, input and button, a tab, a table cell, the help bubble,
  the footer) and every text drawn on the page are today's sizes at 16 px and exactly
  twice those at 32 px, none under 0.875rem of the setting.

Module: tests/unit/test_webui_type_scale.py
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WEBUI = ROOT / "src" / "webui"

#: The tokens and their size at the browser's default 16 px (the skill's §2).
TOKENS = {"--shep-title-size": ("1.25rem", 20), "--shep-body-size": ("0.9375rem", 15),
          "--shep-key-size": ("0.875rem", 14)}
#: **The font sizes left in px**, each the close glyph ``×`` of a control whose box is a px hit
#: target (WCAG 2.5.8): an icon, not text, sized with its box; its control is named by its
#: ``aria-label``. Anything else in px is a size that does not follow the reader's setting.
KEPT_PX = {
    "button.shep-dx-x": "the Diagnosis change notice's dismiss ×, beside its words",
    "button.shep-dx-close": "a Diagnosis drawer's close ×",
    ".shep-pop-x": "Training's dataset details close ×, in its 28 px square",
    ".shep-bubble-x": "the help bubble's close ×, in its 26 px box (its Esc keycap follows)",
}
#: The values a style sheet's ``font-size`` may take.
ALLOWED = {"var(--shep-title-size)", "var(--shep-body-size)", "var(--shep-key-size)",
           "var(--shep-label-size)", "inherit", "0"}


def _sheets() -> str:
    """Every style sheet the dashboard serves (the head's style element, the mount's ``css``),
    comments removed."""
    from src.webui.app import DASHBOARD_CSS, DASHBOARD_HEAD

    css = DASHBOARD_HEAD[:DASHBOARD_HEAD.index("</style>")] + DASHBOARD_CSS
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def test_the_tokens_and_the_theme_are_in_rem_at_todays_sizes():
    from src.webui.app import TEXT_SIZE, _dashboard_theme
    from src.webui.style import SHELL_CSS

    root = re.search(r":root \{(.*?)\n\}", SHELL_CSS, re.S).group(1)
    for token, (rem, px) in TOKENS.items():
        assert f"{token}: {rem};" in root and float(rem[:-3]) * 16 == px
    assert "--shep-label-size: var(--shep-key-size);" in root
    theme = _dashboard_theme()
    sizes = {name: getattr(theme, f"text_{name}") for name in ("xxs", "xs", "sm", "md", "lg", "xl", "xxl")}
    assert sizes == {"xxs": "0.875rem", "xs": "0.875rem", "sm": "0.875rem", "md": "0.9375rem",
                     "lg": "0.9375rem", "xl": "1.25rem", "xxl": "1.25rem"}
    assert TEXT_SIZE.md == TOKENS["--shep-body-size"][0]


def test_every_style_sheet_sizes_its_text_by_the_tokens():
    """No page converts a size of its own (LR-S O4): each ``font-size`` is a token, ``inherit``
    or ``0`` (a spacer), or a close glyph of `KEPT_PX`; nothing sets the root's size."""
    css = _sheets()
    stray = []
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        for value in re.findall(r"font-size\s*:\s*([^;]+?)\s*(?:!important)?\s*(?:;|$)", body):
            if value in ALLOWED:
                continue
            kept = [k for k in KEPT_PX if k in selector]
            if not (kept and value == "20px"):
                stray.append(f"{selector.strip()[-70:]} {{ font-size: {value} }}")
    assert not stray, stray
    assert not re.search(r"(?:^|[},])\s*(?:html|:root)\s*\{[^}]*font-size", css)


def test_no_shared_box_of_a_line_of_text_keeps_a_px_line_or_height():
    """**The regression** (the review of LR2b, R2-TR-3; fails on eff7330): the shared rules for
    a Details › summary, a record fold's summary and a version's units kept a 24 px line, and
    Copy and a field row's button a px height, so text that follows the reader's setting stood
    out of them or overlapped its own lines. Their lines are in rem (24 px at the default) and
    their boxes grow with their words (a min-height). The Models page's own copies of the
    summary rule go with the page in LR3b."""
    from src.webui.components import help as help_module
    from src.webui.components import renderers
    from src.webui.style import SHELL_CSS

    sheets = re.sub(r"/\*.*?\*/", "", SHELL_CSS + help_module.HELP_CSS
                    + renderers.version_units_css(".page"), flags=re.S)
    assert re.findall(r"summary\s*\{[^}]*line-height:\s*\d+px", sheets) == []
    copy = re.search(r"button\.shep-copy\s*\{([^}]*)\}", sheets).group(1)
    field = re.search(r"\.shep-field-row > button\s*\{([^}]*)\}", sheets).group(1)
    assert "min-height: 28px" in copy and not re.search(r"(?<!-)height:\s*28px", copy)
    assert "min-height: var(--shep-field-box-h)" in field and "height: auto" in field


def test_no_markup_or_script_sets_a_size_of_its_own():
    """No inline style sizes text, and no script writes a font size or draws text at a px size
    (the head's scripts and the chart module: its axes take the key size from the plot's box)."""
    from src.webui.app import DASHBOARD_HEAD

    inline = [f"{p.relative_to(ROOT)}:{n}" for p in WEBUI.rglob("*.py")
              for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
              if re.search(r"style=[^>]*font-size", line)]
    assert not inline, inline
    scripts = {"head": DASHBOARD_HEAD[DASHBOARD_HEAD.index("</style>"):],
               **{p.name: p.read_text(encoding="utf-8") for p in (WEBUI / "static" / "js").glob("*.js")}}
    writes = [name for name, js in scripts.items()
              if re.search(r"[0-9]px ['\"]|fontSize\s*=[^=]|font-size\s*:\s*[0-9]", js)]
    assert not writes, writes


#: **The page read under the browser's default font size**: for each size given, a persistent
#: Chromium profile (the full build in new headless mode, `channel: 'chromium'`; the headless
#: shell ignores the setting) whose Preferences set it, Models opened, and read: the root's and a
#: ``medium`` text's size (the setting as the page got it), the tokens, the named controls, the
#: help bubble's text, and every text the page draws (keyed by its place).
TYPE_JS = r"""
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const [url, dir, ...sizes] = process.argv.slice(2);
const MEASURE = () => {
  const shown = (e) => e.getClientRects().length > 0
    && (!e.checkVisibility || e.checkVisibility({ opacityProperty: true, visibilityProperty: true }));
  // A text by what it is, not where it is drawn (a stacked page draws the same texts in other
  // boxes, and Gradio's own ids are new on every load): its element, its class and its words.
  const own = (e) => [...e.childNodes].filter((n) => n.nodeType === 3).map((n) => n.data).join(' ')
    .replace(/\s+/g, ' ').trim();
  const keyOf = (e) => `${e.tagName.toLowerCase()}.${String(e.className).trim()} "${own(e).slice(0, 40)}"`;
  const px = (e) => parseFloat(getComputedStyle(e).fontSize);
  const probe = document.createElement('span');
  document.querySelector('.gradio-container').appendChild(probe);
  const tokens = {};
  for (const t of ['--shep-title-size', '--shep-body-size', '--shep-key-size', '--shep-label-size',
                   '--text-sm', '--text-md', '--text-xl', '--block-label-text-size', '--block-info-text-size',
                   '--input-text-size', '--button-large-text-size', '--button-small-text-size']) {
    probe.style.fontSize = `var(${t})`;
    tokens[t] = px(probe);
  }
  probe.remove();
  const first = (sel) => [...document.querySelectorAll(sel)].find(shown);
  const named = {};
  for (const [name, sel] of Object.entries({
    label: '[data-testid="block-info"]', input: '#shep-models-research-search textarea, #shep-models-research-search input',
    button: '.gradio-container button.lg, .gradio-container button.md, .gradio-container button.sm',
    tab: '#shep-page-models-button', table_cell: '.shep-tbl td', table_head: '.shep-tbl th',
    footer: '#runtime_footer', brand: '.shep-brand' })) {
    const e = first(sel);
    named[name] = e ? px(e) : null;
  }
  const texts = {};
  for (const e of document.querySelectorAll('body *')) {
    if (['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE'].includes(e.tagName) || !shown(e)) { continue; }
    if (own(e)) {
      const k = keyOf(e);
      texts[k] = [...new Set([...(texts[k] || []), px(e)])].sort((a, b) => a - b);
    }
  }
  const medium = document.createElement('p');
  medium.style.fontSize = 'medium';
  document.body.appendChild(medium);
  const out = { root: px(document.documentElement), medium: px(medium), tokens, named, texts };
  medium.remove();
  return out;
};
(async () => {
  const seen = {};
  for (const size of sizes) {
    const profile = fs.mkdtempSync(path.join(dir, `profile-${size}-`));
    fs.mkdirSync(path.join(profile, 'Default'));
    fs.writeFileSync(path.join(profile, 'Default', 'Preferences'), JSON.stringify(
      { webkit: { webprefs: { default_font_size: Number(size) } } }));
    // The singleton socket needs a short temporary path (LR1e).
    const env = { ...process.env, ...((process.env.TMPDIR || '').length > 48 ? { TMPDIR: '/tmp' } : {}) };
    const ctx = await chromium.launchPersistentContext(profile, { headless: true, channel: 'chromium', env,
      viewport: { width: 1850, height: 960 }, deviceScaleFactor: 1 });
    const page = ctx.pages()[0] || await ctx.newPage();
    await page.goto(url);
    await page.waitForSelector('#shep-nav', { timeout: 120000 });
    await page.evaluate(() => document.fonts.ready);
    await page.click('#shep-tab-research-button', { force: true });
    await page.waitForSelector('#shep-tab-research-button[aria-selected="true"]');
    await page.click('#shep-page-models-button', { force: true });
    await page.waitForSelector('#shep-page-models-button[aria-selected="true"]');
    await page.waitForSelector('.shep-tbl td', { state: 'visible', timeout: 60000 });
    await page.waitForLoadState('networkidle').catch(() => {});
    await page.waitForTimeout(1000);
    const m = await page.evaluate(MEASURE);
    // The help bubble: the first ⓘ shown, pinned by a click, read, closed.
    for (const b of await page.$$('button.shep-i')) {
      if (!(await b.isVisible())) { continue; }
      await b.click({ force: true });
      await page.waitForSelector('#shep-help-bubble:not([hidden])', { timeout: 10000 });
      m.named.bubble = await page.$eval('#shep-help-bubble .shep-bubble-bd', (e) => parseFloat(getComputedStyle(e).fontSize));
      m.named.bubble_kbd = await page.$eval('#shep-help-bubble .shep-kbd', (e) => parseFloat(getComputedStyle(e).fontSize));
      await page.keyboard.press('Escape');
      break;
    }
    // The shared boxes that hold a line of text (the review of LR2b, R2-TR-3): a Details ›
    // summary, a record fold's summary, Copy and a field row's button, drawn in the page by the
    // dashboard's own sheets: each line as tall as its text at least, each text inside its box.
    m.boxes = await page.evaluate(() => {
      const host = document.createElement('div');
      host.innerHTML = '<div style="width: 260px"><details class="shep-more"><summary>Details › of a summary '
        + 'long enough to wrap</summary></details><details class="shep-rec-fold"><summary>Earlier records, '
        + 'three of them</summary></details><button class="shep-copy"><span class="shep-copy-label">Copy'
        + '</span></button></div><div class="shep-field-row"><button>Start</button></div>'
        + '<span class="dr14-label" style="font-size: var(--shep-label-size)">Epochs<button class="shep-i">__I_ICON__</button></span>'
        + '<button class="shep-copy shep-copy-icon">__COPY_ICON__<span class="shep-copy-label">Copy</span></button>'
        // A field as Gradio draws Training's Run name: its block hides its overflow, its label a
        // centred row of the words, the field's ⓘ and the 40 px input.
        + '<div class="dr14-field" style="overflow: hidden; width: 600px"><label style="display: flex; '
        + 'align-items: center; gap: 8px"><span style="font-size: var(--shep-label-size)">Run name</span>'
        + '<button class="shep-i shep-i-field">__I_ICON__</button><input style="height: 40px; '
        + 'box-sizing: border-box; flex: 1"></label></div>';
      document.querySelector('.gradio-container').appendChild(host);
      const read = (sel) => {
        const e = host.querySelector(sel), cs = getComputedStyle(e), range = document.createRange();
        range.selectNodeContents(e);
        const box = e.getBoundingClientRect(), text = range.getBoundingClientRect();
        return { font: parseFloat(cs.fontSize), line: parseFloat(cs.lineHeight) || null,
                 height: Math.round(box.height), inside: text.top >= box.top - 0.5 && text.bottom <= box.bottom + 0.5 };
      };
      const out = { more: read('.shep-more > summary'), fold: read('.shep-rec-fold > summary'),
                    copy: read('button.shep-copy'), field: read('.shep-field-row > button') };
      // DR-14: the ⓘ's mark beside a label's words and Copy's mark in its own, each with its text's
      // size and the hit box it is drawn in.
      const mark = (sel, text) => {
        const b = host.querySelector(sel), m = b.querySelector('svg').getBoundingClientRect(), box = b.getBoundingClientRect();
        return { mark: m.height, text: parseFloat(getComputedStyle(host.querySelector(text)).fontSize),
                 box: Math.min(box.width, box.height) };
      };
      out.info = mark('.dr14-label > button.shep-i', '.dr14-label');
      out.copy_mark = mark('button.shep-copy-icon', 'button.shep-copy-icon');
      // The field's ⓘ, its hit box and its ring (``::before``), each by how far it passes the
      // field's box that hides its overflow (0: drawn whole).
      const field = host.querySelector('.dr14-field'), fi = field.querySelector('button.shep-i');
      const fr = field.getBoundingClientRect(), br = fi.getBoundingClientRect(), ring = getComputedStyle(fi, '::before');
      const past = (r) => Math.max(0, fr.top - r.top, r.bottom - fr.bottom);
      out.field_info = { box: past(br), ring: past({ top: br.top + parseFloat(ring.top),
                                                     bottom: br.bottom - parseFloat(ring.bottom) }),
                         height: br.height, row: fr.height };
      host.remove();
      return out;
    });
    seen[size] = m;
    await ctx.close();
    fs.rmSync(profile, { recursive: true, force: true });
  }
  console.log(JSON.stringify(seen));
})();
"""


def test_the_text_follows_the_browsers_default_font_size_in_a_browser(tmp_path):
    """LR-S O4 at its root: under the browser's own text setting, today's sizes at 16 px (the
    tokens 20, 15 and 14; a label and a key 14; a value, an input, a tab, a table cell and the
    bubble's text 15) and every one of them, and every text Models draws, exactly doubled at
    32 px, none under the 14 px floor read as 0.875rem of the setting. On 0d4d1a0 (px tokens
    and theme) every size stayed put at 32 px. The shared boxes of a line of text (a Details ›
    summary, a record fold, Copy, a field row's button) grow with it, and so do the ⓘ's mark and
    Copy's beside their words (DR-14), a field's ⓘ drawn whole in its field's box."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.models_states import build_world, use_state
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    world = build_world(tmp_path / "world")
    with use_state("idle", world), served(create_gradio_app(), **mount_options()) as base:
        from src.webui.components.help import _COPY_ICON, _I_ICON
        script = TYPE_JS.replace("__I_ICON__", _I_ICON).replace("__COPY_ICON__", _COPY_ICON)
        seen = run_node(script, tmp_path, base[:-len("gradio_api")], str(tmp_path), "16", "32",
                        timeout=600)
    at16, at32 = seen["16"], seen["32"]
    # The setting as the page got it (the browser's text setting, not an injected style).
    assert (at16["root"], at16["medium"], at32["root"], at32["medium"]) == (16, 16, 32, 32)
    # Today's sizes at the default.
    assert {t: at16["tokens"][t] for t in TOKENS} == {t: px for t, (_rem, px) in TOKENS.items()}
    assert at16["tokens"]["--shep-label-size"] == 14
    assert {k: at16["named"][k] for k in ("label", "input", "tab", "table_cell", "table_head",
                                          "footer", "brand", "bubble", "bubble_kbd")} == {
        "label": 14, "input": 15, "tab": 15, "table_cell": 15, "table_head": 14, "footer": 14,
        "brand": 15, "bubble": 15, "bubble_kbd": 14}
    assert at16["named"]["button"] in (14, 15)
    # Doubled at 32 px: the tokens (the theme's included), the controls, every text drawn.
    assert at32["tokens"] == {t: 2 * v for t, v in at16["tokens"].items()}
    assert at32["named"] == {k: 2 * v for k, v in at16["named"].items()}, (at16["named"], at32["named"])
    same = sorted(set(at16["texts"]) & set(at32["texts"]))
    assert len(same) > 40, (len(same), len(at16["texts"]), len(at32["texts"]))
    unscaled = [(k[-80:], at16["texts"][k], at32["texts"][k]) for k in same
                if at32["texts"][k] != [2 * v for v in at16["texts"][k]]]
    assert not unscaled, unscaled
    floor = 0.875 * 32
    small = [(k[-80:], v) for k, v in at32["texts"].items() if min(v) < floor]
    assert not small, small
    # The shared boxes of a line of text (the review of LR2b, R2-TR-3; fails on eff7330, whose
    # summaries kept a 24 px line under 30 px text and whose Copy and field-row buttons kept
    # their px heights): today's at the default, growing with the setting.
    assert (at16["boxes"]["more"]["line"], at16["boxes"]["fold"]["line"]) == (24, 24)
    assert (at16["boxes"]["copy"]["height"], at16["boxes"]["field"]["height"]) == (28, 41)
    for size, boxes in (("16", at16["boxes"]), ("32", at32["boxes"])):
        for name in ("more", "fold"):
            assert boxes[name]["line"] >= boxes[name]["font"], (size, name, boxes[name])
        for name in ("copy", "field"):
            assert boxes[name]["inside"], (size, name, boxes[name])
    # DR-14: the ⓘ's mark and Copy's keep their size to the words they stand beside as the text
    # setting doubles (they stayed 12 and 14 px beside 28 px words), today's at the default, each
    # hit box 24 px at least (WCAG 2.5.8). Fails on aa529e2, whose marks were px.
    for name in ("info", "copy_mark"):
        small, large = at16["boxes"][name], at32["boxes"][name]
        assert large["text"] == 2 * small["text"], (name, small, large)
        assert abs(large["mark"] - 2 * small["mark"]) <= 1, (name, small, large)
        assert small["box"] >= 24 and large["box"] >= 24, (name, small, large)
    assert (round(at16["boxes"]["info"]["mark"]), round(at16["boxes"]["copy_mark"]["mark"])) == (12, 14), at16["boxes"]
    # A field's ⓘ is drawn whole in its field's box as the text grows (checkpoint B, 2026-12-11):
    # under 200 % text the ⓘ's ring is taller than the field's words and its input and sets its
    # row, and its hit box (the ring and a 2 px rim, lifted 1 px) passed that row by 3 px, cut by
    # Gradio's block (Training's Run name at 1280 x 720). Fails on 366ed90 (3 px at 32 px, the
    # ring 1 px); its hit box stays at least 24 px.
    for size, boxes in (("16", at16["boxes"]), ("32", at32["boxes"])):
        info = boxes["field_info"]
        assert info["box"] == 0 and info["ring"] == 0 and info["height"] >= 24, (size, info)

