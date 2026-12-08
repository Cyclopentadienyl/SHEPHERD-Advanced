"""
The compact navigation (LR2i; LR-S2 §2, the owner's and Codex's supplement of 2026-12-08)
==========================================================================================
`src/webui/shell.py` (`COMPACT_NAV`, the head script's ``cnav`` and ``layout``),
`src/webui/style.py` (the compact grid), `src/webui/components/chips.py` (``Chip.short``).
What these hold, as relations between what the browser draws and does, never a line count,
an arrangement's direction or a symbol's presence (LR-S2's test rule):

- **the list is the shell's own navigation**: its items are the two tablists' pages in their
  order, the research pages grouped as `shell.TAB_GROUPS` under their stage words
  (`shell.STAGES`) and the research area as labels, never items;
- **the chips' short words** keep each state's own words and mark, hidden from a screen reader
  (which reads the whole words), escaped;
- **in a real browser**, at the narrow and short windows the header has no room in (640 x 360,
  320 x 568, the 320 x 180 extreme) and at the owner's two windows: where the reader is (area,
  page, stage) is named in view at the top state; the control is reached by the real Tab and
  the pointer, opens its list and Esc closes it with the focus back on it; a pick sends the
  location requests the same tab clicks send, one for a page of the area shown, and lands on
  that page with what was entered kept; a window's change between the forms keeps the page,
  the input and the focus (moved to the form drawn) and sends nothing; no separator starts or
  ends a line of the header; the page's primary action is reached uncovered; a refusal's
  reason stays on the page beside its control, never only in the list.

Module: tests/unit/test_webui_compact_nav.py
"""
from __future__ import annotations

import html
import json

import pytest

gr = pytest.importorskip("gradio")

from src.webui import shell  # noqa: E402


# --------------------------------------------------------------------------- the list's content
def test_the_compact_list_is_the_two_tablists_pages_grouped_by_the_shells_own_mappings():
    """The list holds every area and every research page once, in the tablists' order, the
    research pages in `TAB_GROUPS` under the stage their group belongs to (`STAGES`, labelled with
    the stage hint's words), the research area a label: no page, group or stage of its own."""
    nav = shell.COMPACT_NAV
    areas = [a["id"] for a in nav["areas"]]
    assert areas == [shell.CLINICAL, shell.RESEARCH, shell.SETTINGS]
    research = next(a for a in nav["areas"] if a["id"] == shell.RESEARCH)
    groups = [tuple(p["id"] for p in group) for stage in research["stages"] for group in stage["groups"]]
    assert groups == [tuple(g) for g in shell.TAB_GROUPS]
    for stage in research["stages"]:
        assert stage["label"] == f"{shell.STAGE_WORD}: {stage['stage']}"
        assert {shell.STAGES[p["id"]] for group in stage["groups"] for p in group} == {stage["stage"]}
    assert [page for group in groups for page in group] == list(shell.RESEARCH_PAGES)
    labels = {p["id"]: p["label"] for stage in research["stages"] for g in stage["groups"] for p in g}
    assert labels == {p: shell.LABELS[p] for p in shell.RESEARCH_PAGES}
    assert {a["id"]: a["label"] for a in nav["areas"]} == {k: shell.LABELS[k] for k in areas}
    # The head script carries it, as data the script draws by textContent.
    assert json.dumps(nav["labels"][shell.TRAINING]) in shell.SHELL_HEAD
    assert all(_area_word(a) == w for a, w in shell.AREA_WORDS.items() if a != shell.SETTINGS)


# --------------------------------------------------------------------------- the chips' short words
def test_each_chip_keeps_its_states_words_and_mark_in_its_short_form():
    """`Chip.short` drops only a state's details (the condition that failed, where the job runs,
    a holder's process), never its state: each kind's short words name the state, the read-only
    chip keeps its lock, and the short words are hidden from a screen reader beside the whole
    words, every value escaped."""
    from src.utils.operator_access import OperatorAccess
    from src.webui.components import chips as c

    on = c.d8_chip(OperatorAccess(True, "enabled", ""))
    off = c.d8_chip(OperatorAccess(False, "not_loopback", "Not local."))
    assert (on.short, off.short) == (c.D8_ON_SHORT, c.D8_READONLY_SHORT)
    unset = c.gpu_chip_from(None, {"unset": True}, operator=True)
    none = c.gpu_chip_from(None, {"held_by": None}, operator=True)
    runner = c.gpu_chip_from({"job_type": "training", "status": "running"}, {}, operator=True)
    stopping = c.gpu_chip_from({"job_type": "test", "status": "stopping"}, {}, operator=True)
    held = c.gpu_chip_from(None, {"held_by": "x", "holder": {"command": "python <b>x</b>.py", "pid": 7},
                                  "holder_alive": True}, operator=True)
    for chip, state in ((unset, "not set up"), (none, "none"), (runner, "training"),
                        (stopping, "stopping"), (held, "in use")):
        assert state in (chip.short or chip.text), chip
    for chip in (on, off, unset, none, runner, stopping, held):
        drawn = c.chip_html(chip, which="d8" if chip in (on, off) else "gpu")
        short = html.escape(chip.short or chip.text)
        assert f'<span class="shep-chip-short" aria-hidden="true">{short}</span>' in drawn, drawn
        assert f">{html.escape(chip.text)}</span>" in drawn
    assert "<b>" not in c.chip_html(held, which="gpu")
    assert c.chip_html(off, which="d8").index("<svg") < c.chip_html(off, which="d8").index("shep-chip-short")


# --------------------------------------------------------------------------- in a browser
def _compact_page():
    """The shell with stand-in pages: Training holds a field and a primary action D8 refuses
    (dimmed, with its reason's phrase beside it, `chips.operator_only`); Models a button that
    answers the session's location as the server holds it (what every page's poll reads)."""
    from src.webui.components.chips import LOCK, operator_only

    def training(ctx):
        gr.Textbox(label="Run name", elem_id="cn-input")
        with gr.Row():
            gr.Button(f"{LOCK} Start", interactive=False, elem_id="cn-start")
            shell.plain_html(operator_only(control="cn-start"), elem_id="cn-why")

    def models(ctx):
        where = gr.Textbox(elem_id="where")
        gr.Button("Where", elem_id="ask-where").click(lambda location: location, inputs=[ctx.location],
                                                      outputs=[where])

    pages = {**{page: (lambda ctx: None) for page in (*shell.RESEARCH_PAGES, shell.SETTINGS,
                                                       shell.CLINICAL)},
             shell.TRAINING: training, shell.MODELS: models}
    with gr.Blocks() as demo:
        shell.build_shell(demo, pages)
    return demo


#: Every listener that writes the session's location (`shell.LOCATION_WRITES`), by its name.
_WRITERS = ["_shown_clinical", "_shown_settings", "_open_research",
            *(f"_open_{page}" for page in shell.RESEARCH_PAGES)]

#: The windows the header has no room in, then the owner's two. Each is a new page.
_COMPACT_WINDOWS = [[640, 360], [320, 568], [320, 180]]
_FULL_WINDOWS = [[1850, 960], [1550, 830]]

#: At each window: where the reader is as drawn at the top state (on Diagnosis, then on
#: Training), the header's separators at a line's ends, the header's controls and the page's
#: primary action reached and uncovered, the refusal's phrase; in the compact form also the
#: control by the real Tab, Enter, Esc, the pointer, picks across and within the area (each
#: counted in location requests) by pointer and by keys, the field's words across picks, and a
#: window's change to the full form and back (the focus, the page, the field, the requests). At
#: the owner's window, the location requests the full form's tab clicks send, for comparison.
_COMPACT_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__;
const WRITERS = __WRITERS__;
(async () => {
  const base = process.argv[2];
  const browser = await ENGINE.launch();
  const cfg = await (await fetch(base + 'config')).json();
  const writers = cfg.dependencies.filter((d) => WRITERS.includes(d.api_name)).map((d) => d.id);
  const frames = (page) => page.evaluate(() => new Promise((r) => requestAnimationFrame(
    () => requestAnimationFrame(() => requestAnimationFrame(r)))));
  const idle = async (page) => {
    await page.waitForFunction(() => window.__shepQueue && window.__shepQueue.idle(), null, { timeout: 30000 });
    await frames(page);
  };
  const joins = (page) => page.evaluate((ids) => window.__shepQueue.joins.filter((j) => ids.includes(j.fn_index)).length,
                                        writers);
  const open = async (w, h) => {
    const page = await (await browser.newContext({ viewport: { width: w, height: h } })).newPage();
    page.setDefaultTimeout(15000);
    await page.addInitScript(QUEUE_JS);
    await page.goto(base, { waitUntil: 'load' });
    await page.waitForFunction(() => window.ShepShell && document.querySelector('#shep-chips .shep-chip')
      && [...document.querySelectorAll('#shep-chips .shep-chip')].every((c) => c.dataset.state !== 'pending'),
      null, { timeout: 60000 });
    await idle(page);
    return page;
  };
  // What the header says and does as drawn, at the window's top state.
  const facts = (page) => page.evaluate(() => {
    window.scrollTo(0, 0);
    const SEPS = '·│|';
    const drawn = (e) => !!e && e.getClientRects().length > 0 && getComputedStyle(e).visibility === 'visible';
    const inView = (e) => { const r = e.getBoundingClientRect();
      return r.top >= -0.5 && r.left >= -0.5 && r.bottom <= innerHeight + 0.5 && r.right <= innerWidth + 0.5; };
    const hit = (e) => { const r = e.getBoundingClientRect();
      const top = document.elementsFromPoint(r.left + r.width / 2, r.top + r.height / 2)[0];
      return !!top && (top === e || e.contains(top)); };
    const words = (e) => (e.innerText || '').replace(/\s+/g, ' ').trim();
    const sel = (nav) => { const b = document.querySelector(`#${nav} > .tab-wrapper [role="tab"][aria-selected="true"]`);
      return b ? b.getAttribute('data-tab-id') : null; };
    const outer = sel('shep-nav'), shown = outer === 'research' ? sel('shep-research-nav') : outer;
    const btn = document.getElementById('shep-cnav-btn'), list = document.getElementById('shep-cnav-list');
    const named = [];
    if (drawn(btn)) { named.push({ what: 'control', words: words(btn), inView: inView(btn), hit: hit(btn) }); }
    document.querySelectorAll('#shep-nav > .tab-wrapper [role="tab"][aria-selected="true"], '
      + '#shep-research-nav > .tab-wrapper [role="tab"][aria-selected="true"]').forEach((t) => {
      if (drawn(t)) { named.push({ what: 'tab', words: words(t), inView: inView(t), hit: hit(t) }); } });
    const stage = [...document.querySelectorAll('#shep-cnav-stage, #shep-research-nav .shep-stage')].find(drawn);
    // The header's controls, each where it is drawn: inside the window's width and not covered.
    const head = '#shep-brand, #shep-chips, #shep-nav > .tab-wrapper, #shep-research-nav > .tab-wrapper, #shep-cnav';
    const controls = [...document.querySelectorAll(head)].flatMap((p) => [...p.querySelectorAll('button')])
      .filter(drawn).map((b) => { const r = b.getBoundingClientRect();
        return { words: words(b) || b.getAttribute('aria-label') || b.id, inside: r.left >= -0.5 && r.right <= innerWidth + 0.5,
                 hit: hit(b) }; });
    // A separator glyph at a line's start or end: each drawn header text's characters by line.
    const ends = [];
    for (const part of document.querySelectorAll(head)) {
      const walk = document.createTreeWalker(part, NodeFilter.SHOW_TEXT);
      const chars = [];
      for (let t = walk.nextNode(); t; t = walk.nextNode()) {
        if (!drawn(t.parentElement) || t.parentElement.closest('[hidden], .shep-vh')) { continue; }
        for (let i = 0; i < t.data.length; i++) {
          if (!t.data[i].trim()) { continue; }
          const g = document.createRange(); g.setStart(t, i); g.setEnd(t, i + 1);
          const r = [...g.getClientRects()].find((q) => q.width > 0);
          if (r && r.width > 0) { chars.push({ c: t.data[i], top: r.top, h: r.height, left: r.left }); }
        }
      }
      const lines = [];
      for (const ch of chars) {
        const line = lines.find((l) => Math.abs(l.top - ch.top) < ch.h / 2);
        if (line) { line.chars.push(ch); } else { lines.push({ top: ch.top, chars: [ch] }); }
      }
      for (const l of lines) {
        l.chars.sort((a, b) => a.left - b.left);
        for (const ch of [l.chars[0], l.chars[l.chars.length - 1]]) {
          if (SEPS.includes(ch.c)) { ends.push(`${ch.c} at a line's end in ${part.id || part.className}`); }
        }
      }
    }
    // The research tabs' drawn group separators (a decorative ::before): none at a line's start, and
    // a group set apart from the one before it on its line by more than two tabs of one group are.
    const tabs = [...document.querySelectorAll('#shep-research-nav > .tab-wrapper > .tab-container > button[role="tab"]')]
      .filter(drawn);
    const groups = { gaps: [], within: [] };
    tabs.forEach((t, i) => {
      const r = t.getBoundingClientRect(), before = getComputedStyle(t, '::before'), prev = tabs[i - 1];
      const starts = !prev || r.top >= prev.getBoundingClientRect().top + r.height / 2;
      if (before.content !== 'none' && before.display !== 'none' && parseFloat(before.width) > 0 && starts) {
        ends.push(`a group separator before ${words(t)} at a line's start`);
      }
      if (prev && !starts) {
        const gap = r.left - prev.getBoundingClientRect().right;
        (t.hasAttribute('data-shep-group-first') || ['Training', 'Test'].includes(words(t)) ? groups.gaps : groups.within).push(gap);
      }
    });
    const start = document.getElementById('cn-start');
    return { shown, outer, named, stage: stage ? { words: words(stage), inView: inView(stage) } : null,
             controls, ends, groups,
             open: !!btn && btn.getAttribute('aria-expanded') === 'true', listDrawn: drawn(list),
             items: list ? [...list.querySelectorAll('button[data-shep-nav]')].map((b) => [b.getAttribute('data-shep-nav'),
                                                                                         b.getAttribute('aria-current')]) : [],
             listGroups: list ? [...list.querySelectorAll('ul.shep-cnav-group')].map((ul) =>
               [...ul.querySelectorAll('button')].map((b) => b.getAttribute('data-shep-nav'))) : [],
             labels: list ? [...list.querySelectorAll('.shep-cnav-label, .shep-cnav-sublabel')].map(words) : [],
             labelsFocusable: list ? [...list.querySelectorAll('.shep-cnav-label, .shep-cnav-sublabel')]
               .filter((l) => l.tabIndex >= 0 || l.closest('button')).length : 0,
             listText: list ? words(list) : '', active: document.activeElement && document.activeElement.id,
             value: (document.querySelector('#cn-input textarea, #cn-input input') || {}).value,
             overX: document.scrollingElement.scrollWidth - document.scrollingElement.clientWidth,
             start: !!start };
  });
  // The page's primary action brought into view: reached and uncovered; its refusal's phrase drawn
  // on the page beside it (named by its aria-describedby, in view with it), never in the list.
  const action = (page) => page.evaluate(() => {
    const b = document.getElementById('cn-start');
    if (!b) { return null; }
    b.scrollIntoView({ block: 'center' });
    const r = b.getBoundingClientRect(), top = document.elementsFromPoint(r.left + r.width / 2, r.top + r.height / 2)[0];
    const ids = (b.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean);
    const phrase = ids.map((id) => document.getElementById(id)).find((e) => e && e.getClientRects().length > 0);
    const pr = phrase ? phrase.getBoundingClientRect() : null;
    const out = { hit: !!top && (top === b || b.contains(top)), inView: r.top >= 0 && r.bottom <= innerHeight,
                  phrase: phrase ? (phrase.innerText || '').trim() : null,
                  phraseInView: !!pr && pr.top >= 0 && pr.bottom <= innerHeight && pr.left >= 0 && pr.right <= innerWidth,
                  phraseInNav: !!phrase && !!phrase.closest('#shep-cnav, #shep-nav > .tab-wrapper') };
    window.scrollTo(0, 0);
    return out;
  });
  const pick = async (page, id, how) => {
    const before = await joins(page);
    if (how === 'keys') {
      await page.focus('#shep-cnav-btn');
      await page.keyboard.press('Enter');
      for (let i = 0; i < 12; i++) {
        await page.keyboard.press('ArrowDown');
        if (await page.evaluate((x) => document.activeElement && document.activeElement.getAttribute('data-shep-nav') === x, id)) { break; }
      }
      await page.keyboard.press('Enter');
    } else {
      await page.click('#shep-cnav-btn');
      await page.click(`#shep-cnav-list button[data-shep-nav="${id}"]`);
    }
    const button = (id === 'clinical' || id === 'settings') ? `#shep-tab-${id}-button` : `#shep-page-${id}-button`;
    await page.waitForSelector(button + '[aria-selected="true"]', { state: 'attached', timeout: 20000 });
    await idle(page);
    return { sent: (await joins(page)) - before, ...(await facts(page)) };
  };
  const out = { full: {}, compact: {} };
  // The full form: what the tabs' own clicks send (Diagnosis to Research's first page, then a page of Research).
  for (const [w, h] of [[1850, 960], ...__FULL__.slice(1)]) {
    const page = await open(w, h);
    const at = { diagnosis: await facts(page) };
    if (w === 1850 && await page.$eval('#shep-tab-research-button', (b) => getComputedStyle(b).visibility === 'visible')) {
      // Research opened once and left, as the compact windows below open it first (its tabs mount).
      await page.click('#shep-tab-research-button');
      await page.waitForSelector('#shep-page-training-button[aria-selected="true"]', { timeout: 20000 });
      await idle(page);
      await page.click('#shep-tab-clinical-button');
      await page.waitForSelector('#shep-tab-clinical-button[aria-selected="true"]');
      await idle(page);
      let before = await joins(page);
      await page.click('#shep-tab-research-button');
      await page.waitForSelector('#shep-page-training-button[aria-selected="true"]', { timeout: 20000 });
      await idle(page);
      at.acrossSent = (await joins(page)) - before;
      before = await joins(page);
      await page.click('#shep-page-models-button');
      await page.waitForSelector('#shep-page-models-button[aria-selected="true"]');
      await idle(page);
      at.withinSent = (await joins(page)) - before;
      await page.click('#shep-page-training-button');
      await page.waitForSelector('#shep-page-training-button[aria-selected="true"]');
      await idle(page);
    } else {
      // Research's first opening by its tabs' own clicks, to a page other than its first: what
      // they send. Then, on a new page, the shell's own path (a notice's link, `ShepShell.go`)
      // to that page on Research's first opening: where it lands, and what it sends.
      let before = await joins(page);
      await page.click('#shep-tab-research-button');
      await page.waitForSelector('#shep-page-training-button[aria-selected="true"]', { timeout: 20000 });
      await idle(page);
      await page.click('#shep-page-models-button');
      await page.waitForSelector('#shep-page-models-button[aria-selected="true"]');
      await idle(page);
      at.firstSent = (await joins(page)) - before;
      const other = await open(w, h);
      before = await joins(other);
      await other.evaluate(() => window.ShepShell.go('models', '', 120));
      await other.waitForSelector('#shep-page-models-button', { state: 'attached', timeout: 20000 });
      await idle(other);
      await other.waitForTimeout(1500);
      await idle(other);
      at.firstGo = { shown: (await facts(other)).shown, sent: (await joins(other)) - before };
      await other.close();
      await page.evaluate(() => window.ShepShell.go('training', '', 120));
      await page.waitForSelector('#shep-page-training-button[aria-selected="true"]', { timeout: 20000 });
      await idle(page);
    }
    at.training = await facts(page);
    at.action = await action(page);
    out.full[`${w}x${h}`] = at;
    await page.close();
  }
  for (const [w, h] of __COMPACT__) {
    const page = await open(w, h);
    const at = { diagnosis: await facts(page) };
    // A pick from Diagnosis of a page other than Research's first, on Research's first opening.
    try { at.first = await pick(page, 'models', 'pointer'); } catch (e) {
      at.first = { error: String(e.message || e).split('\n')[0], ...(await facts(page)) }; }
    // Training opened by the shell's own cross-link path (what a notice's link does), whatever
    // the header draws: where the reader is, and the page's action, read as at the full form.
    await page.evaluate(() => window.ShepShell.go('training', '', 120));
    await page.waitForSelector('#shep-page-training-button[aria-selected="true"]', { state: 'attached', timeout: 20000 });
    await idle(page);
    at.training = await facts(page);
    at.action = await action(page);
    await page.evaluate(() => window.ShepShell.go('clinical', '', 120));
    await page.waitForSelector('#shep-tab-clinical-button[aria-selected="true"]', { state: 'attached', timeout: 20000 });
    await idle(page);
    try {
    // The real Tab from the page's start reaches the control; Enter opens its list, Esc closes it.
    await page.evaluate(() => { const s = document.createElement('span'); s.tabIndex = 0; s.id = 'cn-from';
                                document.body.prepend(s); s.focus(); });
    let reached = false;
    for (let i = 0; i < 30 && !reached; i++) {
      await page.keyboard.press('Tab');
      reached = await page.evaluate(() => document.activeElement && document.activeElement.id === 'shep-cnav-btn');
    }
    at.tabReached = reached;
    await page.keyboard.press('Enter');
    await frames(page);
    at.entered = await facts(page);
    await page.keyboard.press('Escape');
    await frames(page);
    at.escaped = await facts(page);
    // Picks: across the areas (to Research's first page), a field's words, within the area by
    // pointer and back by keys, and the list open by the pointer.
    at.across = await pick(page, 'training', 'pointer');
    await page.fill('#cn-input textarea, #cn-input input', 'kept 320');
    await idle(page);
    at.within = await pick(page, 'models', 'pointer');
    const before = await page.inputValue('#where textarea');
    await page.click('#ask-where');
    await page.waitForFunction((b) => document.querySelector('#where textarea').value !== b, before, { timeout: 20000 });
    at.where = await page.inputValue('#where textarea');
    at.back = await pick(page, 'training', 'keys');
    await page.click('#shep-cnav-btn');
    await frames(page);
    at.pointerOpen = await facts(page);
    await page.click('#shep-cnav-btn');
    // A window's change to the full form and back, the control focused: nothing sent, the page,
    // the field and the focus kept (the focus moved to the form drawn).
    await page.focus('#shep-cnav-btn');
    const sent = await joins(page);
    await page.setViewportSize({ width: 1850, height: 960 });
    await frames(page); await frames(page);
    at.widened = await facts(page);
    await page.setViewportSize({ width: w, height: h });
    await frames(page); await frames(page);
    at.narrowed = await facts(page);
    at.reflowSent = (await joins(page)) - sent;
    } catch (e) { at.error = String(e.message || e).split('\n')[0]; }
    out.compact[`${w}x${h}`] = at;
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def compact_seen(tmp_path_factory):
    """`_COMPACT_JS` once for this module (Node and Playwright, skipped without), on the shell
    mounted as the service mounts it (`app.mount_options`) with `_compact_page`'s stand-ins."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    script = (_COMPACT_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
              .replace("__WRITERS__", json.dumps(_WRITERS))
              .replace("__FULL__", json.dumps(_FULL_WINDOWS))
              .replace("__COMPACT__", json.dumps(_COMPACT_WINDOWS)))
    with served(_compact_page(), **mount_options()) as base:
        return run_node(script, tmp_path_factory.mktemp("compact-nav"), base[:-len("gradio_api")], timeout=600)


def _area_word(area):
    """An area's name as either form says it: the first word of its tab's label ("Research" of
    "Research (pre-clinical)"), which is the compact control's word (`shell.AREA_WORDS`)."""
    return shell.LABELS[area].split()[0]


def _named_in_view(facts, *words):
    """Where the reader is, as drawn at the top state: each of `words` (the area, the page) is
    said by something drawn in view and not covered: the compact control or the selected tabs."""
    seen = [n for n in facts["named"] if n["inView"] and n["hit"]]
    return all(any(w in n["words"] for n in seen) for w in words), facts["named"]


@pytest.mark.parametrize("window", [f"{w}x{h}" for w, h in _COMPACT_WINDOWS + _FULL_WINDOWS])
def test_where_the_reader_is_is_named_in_view_and_no_separator_ends_a_header_line(compact_seen, window):
    """**Where the reader is** (LR-S2 §2: area, page and stage known at once): at the top state,
    the area and the page shown are said by something drawn in view and uncovered (the selected
    tabs, or the compact control), and on a research page its stage beside them; every control of
    the header lies inside the window and is what the pointer meets at its centre; no separator
    starts or ends a line of the header, and two groups of the research tabs on one line are set
    apart by more than two tabs of one group. At ``df0c96d`` the 320 x 180 window failed: the
    header took 361 px, the selected research tab and the stage drawn below the window's foot."""
    seen = compact_seen["full"].get(window) or compact_seen["compact"][window]
    diagnosis, training = seen["diagnosis"], seen["training"]
    ok, named = _named_in_view(diagnosis, _area_word(shell.CLINICAL))
    assert ok, (window, named)
    ok, named = _named_in_view(training, _area_word(shell.RESEARCH), shell.LABELS[shell.TRAINING])
    assert ok, (window, named)
    assert training["stage"] and training["stage"]["inView"], (window, training["stage"])
    assert training["stage"]["words"].replace(" ", "") == f"{shell.STAGE_WORD}:{shell.STAGES[shell.TRAINING]}"
    for facts in (diagnosis, training):
        assert facts["ends"] == [], (window, facts["ends"])
        assert [c for c in facts["controls"] if not (c["inside"] and c["hit"])] == [], (window, facts["controls"])
        if facts["groups"]["gaps"]:
            assert min(facts["groups"]["gaps"]) > max(facts["groups"]["within"] or [0]), (window, facts["groups"])


@pytest.mark.parametrize("window", [f"{w}x{h}" for w, h in _COMPACT_WINDOWS + _FULL_WINDOWS])
def test_the_pages_primary_action_is_reached_and_its_refusal_stays_beside_it(compact_seen, window):
    """**The work keeps its room** (judged by the gate's own rules, no share of the window): the
    page's primary action, brought into view, is what the pointer meets at its centre; its
    refusal's reason ("Operator controls only", D8) is drawn on the page beside it, named by its
    ``aria-describedby`` and in view with it, never in the header or only in the list."""
    seen = compact_seen["full"].get(window) or compact_seen["compact"][window]
    act = seen["action"]
    assert act["hit"] and act["inView"], (window, act)
    assert act["phrase"] and act["phraseInView"] and not act["phraseInNav"], (window, act)
    if "pointerOpen" in seen:
        assert "Operator controls only" not in seen["pointerOpen"]["listText"], seen["pointerOpen"]["listText"]


@pytest.mark.parametrize("window", [f"{w}x{h}" for w, h in _COMPACT_WINDOWS])
def test_the_compact_control_opens_by_keys_and_pointer_and_esc_gives_the_focus_back(compact_seen, window):
    """**The control** (a disclosure button): the real Tab from the page's start reaches it;
    Enter opens its list (``aria-expanded``), drawn with every page once, the page shown marked
    ``aria-current``, the research pages grouped as `TAB_GROUPS` under the stage words and the
    research area as labels that take no focus; Esc closes the list and the focus stays on the
    control; the pointer opens it too. At ``df0c96d`` there was no control: the tabs wrapped into
    stacked boxes and two tab lines at 320 CSS px."""
    seen = compact_seen["compact"][window]
    assert "error" not in seen and seen["tabReached"], (window, seen.get("error"))
    entered, escaped = seen["entered"], seen["escaped"]
    assert entered["open"] and entered["listDrawn"], (window, entered)
    order = [shell.CLINICAL, *shell.RESEARCH_PAGES, shell.SETTINGS]
    assert [i[0] for i in entered["items"]] == order
    assert [i[0] for i in entered["items"] if i[1] == "page"] == [shell.CLINICAL]
    assert entered["listGroups"] == [list(g) for g in shell.TAB_GROUPS]
    research = next(a for a in shell.COMPACT_NAV["areas"] if a["id"] == shell.RESEARCH)
    assert entered["labels"] == [shell.LABELS[shell.RESEARCH], *(s["label"] for s in research["stages"])]
    assert entered["labelsFocusable"] == 0
    assert not escaped["open"] and not escaped["listDrawn"] and escaped["active"] == "shep-cnav-btn", escaped
    assert seen["pointerOpen"]["open"] and seen["pointerOpen"]["listDrawn"]


@pytest.mark.parametrize("window", [f"{w}x{h}" for w, h in _COMPACT_WINDOWS])
def test_a_pick_is_the_tabs_own_switch_and_keeps_what_was_entered(compact_seen, window):
    """**One switch, one event** (no page state, event or request of the list's own): a pick
    across the areas sends the location requests the full form's tab click sends (at the owner's
    window, Diagnosis to Research), a pick of a page in the area shown exactly one, by the
    pointer or by keys; each lands on its page (the server's location says so), closes the list
    and leaves the focus on the control, which names the page; what was entered on Training is
    still there after Models and back."""
    seen, full = compact_seen["compact"][window], compact_seen["full"]["1850x960"]
    assert "error" not in seen, (window, seen["error"])
    assert full["withinSent"] == 1, full
    assert seen["across"]["sent"] == full["acrossSent"], (seen["across"]["sent"], full["acrossSent"])
    assert seen["within"]["sent"] == 1 and seen["back"]["sent"] == 1, (seen["within"]["sent"], seen["back"]["sent"])
    assert seen["where"] == shell.MODELS
    for step, page in (("across", shell.TRAINING), ("within", shell.MODELS), ("back", shell.TRAINING)):
        facts = seen[step]
        assert facts["shown"] == page and not facts["open"] and facts["active"] == "shep-cnav-btn", (step, facts)
        ok, named = _named_in_view(facts, shell.LABELS[page])
        assert ok, (step, named)
    assert seen["back"]["value"] == "kept 320"


@pytest.mark.parametrize("window", ["1550x830", *(f"{w}x{h}" for w, h in _COMPACT_WINDOWS)])
def test_researchs_first_opening_lands_on_the_page_asked_with_the_tabs_own_requests(compact_seen, window):
    """**Research's first opening** (the shared root a pick and a notice's link both take,
    `ShepShell.go`): Gradio draws the research tabs, then sends the page they show its select and
    renders that page, and a click on another page's tab before that render was undone by it.
    From Diagnosis on a new page, Models asked by the shell's own path (at the owner's laptop
    window) and picked in the compact list (at the narrow and short windows) is the page shown,
    and the requests sent are the ones the tabs' own two clicks send there (Research, its first
    page as it mounts, Models). At ``df0c96d`` the shell's path landed on Training (LR2i)."""
    full = compact_seen["full"]["1550x830"]
    assert full["firstSent"] >= 2, full["firstSent"]
    seen = full["firstGo"] if window == "1550x830" else compact_seen["compact"][window]["first"]
    assert "error" not in seen, (window, seen.get("error"), seen.get("shown"))
    assert seen["shown"] == shell.MODELS, (window, seen["shown"])
    assert seen["sent"] == full["firstSent"], (window, seen["sent"], full["firstSent"])


@pytest.mark.parametrize("window", [f"{w}x{h}" for w, h in _COMPACT_WINDOWS])
def test_a_window_change_between_the_forms_keeps_the_page_the_input_and_the_focus(compact_seen, window):
    """**A reflow never resets** (LR-S2 §2; the skill's §2): with the control focused, the window
    widened to the owner's and narrowed back sends no request; the page shown and the field's words
    stay; the focus moves to the form drawn (the selected tab, then the control), never to the
    page's body."""
    seen = compact_seen["compact"][window]
    assert "error" not in seen, (window, seen["error"])
    widened, narrowed = seen["widened"], seen["narrowed"]
    assert seen["reflowSent"] == 0
    for facts in (widened, narrowed):
        assert facts["shown"] == shell.TRAINING and facts["value"] == "kept 320", facts
    assert widened["active"] == shell.page_elem_id(shell.TRAINING) + "-button", widened["active"]
    assert narrowed["active"] == "shep-cnav-btn", narrowed["active"]
