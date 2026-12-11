"""
A real headless browser for tests: Node with Playwright, where installed
========================================================================
The WebUI tests that measure what a browser draws (the shared ⓘ's bubble,
the header's layout) run a small Node script that drives Playwright's
Chromium. `node_with_playwright` finds Node and a ``NODE_PATH`` under which it
resolves Playwright (npm's global root, where it is pre-installed); a test
skips without it. Nothing is installed.

Moved here from the help tests, so the shell's tests use the same.

**What a page asks of the server** (`QUEUE_JS`, a page init script): every
queue join the page sends (its listener's ``fn_index``, ``trigger_id`` and
``event_id``) and every event's completion on the page's event stream, as
``window.__shepQueue``: ``joins``, ``done`` (event ids answered),
``inflight`` (joined, not yet answered), ``direct`` (a ``queue=False``
listener's requests not yet answered) and ``idle()`` (nothing unanswered). A
test counts the requests one act sent and waits for what it asked to be
answered, never for a fixed time. Each request is also told apart by what
triggered it (``background``: a shell timer's tick or a chain its tick
started, read from the page's Gradio config and the request's payload), and
``ownIdle()``, ``hold()`` and ``held()`` are the walk's wait (`UI_WALK_JS`):
none of the page's own requests asked or answered for a window of frames, the
timers' polls aside. `run_node` runs a script and reads the JSON it prints.

**What a page draws, measured where the browser draws it** (`LOOK_JS`, a page
init script; T04, the WebUI's shared tokens): ``window.__shepLook`` reads
Gradio's effective styles, never the style sheet's text:

- ``typeScale(root)``: each visible text's size and weight (``"15/400"`` with
  a count and examples) and the visible texts drawn upper case; a text is a
  node with a letter or a digit (a glyph alone, ×, ⓘ or ↻, is an icon);
- ``fields(root)``: every visible text box, number box, text area and select
  wrap (a select's border is its wrap's), with its border's width and its
  contrast against what is behind it, and whether it is disabled;
- ``labels(root)``: every visible field label, Gradio's (``block-info``) and
  the pages' own (`renderers.FIELD_ROWS` keys and the classes listed in
  ``LABELS``), with its text and style (size, weight, colour, case) and
  whether the field it names cuts it (it runs past that block's box);
- ``pseudo(el, which)``: a ``::before`` or ``::after`` box from its computed
  position, in page coordinates, with its content and type;
- ``topAt(x, y)``: what ``document.elementsFromPoint`` finds first there;
- ``ratio(a, b)`` and ``behind(el)``: WCAG contrast of two computed colours,
  and the first opaque background behind an element;
- ``words(el)``: a block's words as drawn (its ``innerText``, trimmed), never
  the words of a Gradio status tracker that is not drawn (a drawn one's are
  read like any other): the one way a walk's fact reader reads words.

``typeScale`` also lists every visible text under 14 px, a glyph included.

**The shared UI measurement check** (D08, INT-AUDIT): `LOOK_JS` also measures
one window of the page shown, ``check()`` (no sideways page scroll, its scroll
regions with their panel and the regions they are inside, ``typeScale``,
``fields``, ``labels``, the stage hint of the research pages' row against
the row and its tabs, the words of its radios and segments) and
``focusWalk(scope)``: each control drawn (in ``scope`` when given), focused as
a keyboard focuses it, what is over its centre (another control's own
overlay, the help bubble or an open list it leaves behind, aside) and its
focus cue's contrast. `walk_ui` drives one browser through a list of stops
(`UI_WALK_JS`: a page at a window size, with a drawer of it opened where a
stop asks; the page's requests answered and its drawing still before it
measures; the selects' options read where a stop asks; a drawer opened, and
a row of it chosen, where a stop asks), and `ui_problems`
turns what it saw into one line per broken rule. The representative windows
are `UI_SIZES`, the pages `UI_PAGES`. The walk also counts each fingerprint
drawn in the page's visible text (``repeats``; `repeat_problems`), can run a
diagnosis at a stop (``diagnose``), and can walk as a read-only viewer
(`READ_ONLY_HEADERS`) or on a high-DPI screen (``device_scale``);
`PTR_SIZES` are PLAN_TEST_RESULTS §6's acceptance windows the representative
ones leave out (T06-D: INT-AUDIT, PTR-LAYOUT).

**The layout rules** (the UI sweep of 2026-11-22): `LOOK_JS`'s ``layout``
(recorded in every checked stop's ``check``) measures what the sweep's
findings were (a message beside fields, a squeezed box, a choice group
leaving one option alone, two left edges, a notice said twice, the tab
groups' separators) and what the L6 after screenshots saw that those missed (a
page cut at its foot with no scroll cue, words cut by a box, a wrapped group
pushed to the line's end, a disabled button with nothing said, a token or a
fact broken where it fits, labels of one row off one line); `layout_problems`
turns it into lines. A walk can serve the dashboard at first use or with an
empty workspaces folder (`walk_state`, `WALK_STATES`) and measure each page at
the layout windows (`layout_stops`, `LAYOUT_SIZES`); a stop measures once none
of the page's own requests has been asked or answered for ten frames in a row,
and for at least as long as ten frames take at 60 a second (a page's opening
chain is idle for an instant between two of its events; the shell timers'
polls, which tick whatever the page shows, neither start nor end that
window: `QUEUE_JS`' ``held``). **The display floor** (`floor_size`; the
owner's decisions of 2026-11-23 and R-ARR, D11 of 2026-11-24) is where a
window wider than tall starts to try side by side; **no window is drawn
larger than itself** (LR-S O3, O5; LR2g), so ``check``'s ``floor`` (the
page's panels side by side as drawn, the arrangement the layout pass claims,
the frame, the document's scroll, what is fixed or sticky) is held at every
window, as ``in-view`` and ``sideways-scroll`` are.

**Two classes of finding** (LR1a; the WebUI skill's §12, LR-D4, LR-S O1 and O2;
`tests.fixtures.review`): each rule of `layout_findings`, `ui_findings` and
`repeat_findings` is the gate's or visual review's (copy review included),
`review.RULES`. `layout_problems`, `ui_problems` and `repeat_problems` return
the gate's lines, which a test holds at zero, and write each review finding to
the walk's report (``review.jsonl`` beside its stops, named in each stop with
its screenshot, state and condition) and the run's, never failing and never
dropped. The floor rule holds every window at its own size (LR-S O3, O5; LR2g).

**The relations** (LR1c; the skill's §2 and §12): after a stop's screenshot `LOOK_JS`'
``relations`` (adjacency, reach, next step, the sideways frame's rows, no sideways frame in
another) brings parts into view by the browser's own scroll and reads what is seen by a hit test,
every scroll put back; and `SCROLL_WALK_JS` scrolls each region by real keys and the wheel and
Tabs out of it (`scroll_lines`). Their findings are gate rules of `layout_findings`; where a
reason stands (``reason-place``: the old ``disabled-reason``'s reading by place) is visual review.

**Verified independently** (LR1b; LR-E2, the skill's §12): the walk shares the
components' marks (`WALK_MARKS`) and the browser's basic primitives (line
boxes, a box's own scroller, computed styles as drawn), and every gate verdict
comes from the browser: hit tests (`document.elementsFromPoint`), focus, the
document's and a region's own scroll, what is drawn. It never calls the
layout pass (``window.ShepShell``, ``cutOf``, ``fadeAt``) and never reads the
marks it sets (``data-shep-more-edge``, a fold or narrow mark, the fade's
length variable) for a verdict; a test over its source holds that
(`test_webui_walk_independence.py`).

Module: tests/fixtures/browser.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def node_with_playwright() -> tuple[str, dict[str, str]] | None:
    """Node and a NODE_PATH under which it resolves Playwright, or None."""
    node = shutil.which("node")
    if node is None:
        return None
    env = dict(os.environ)
    npm = shutil.which("npm")
    if npm:
        found = subprocess.run([npm, "root", "-g"], capture_output=True, text=True, timeout=60)
        if found.returncode == 0 and found.stdout.strip():
            env["NODE_PATH"] = os.pathsep.join(
                p for p in (env.get("NODE_PATH"), found.stdout.strip()) if p)
    probe = subprocess.run([node, "-e", "require.resolve('playwright')"], env=env,
                           capture_output=True, timeout=60)
    return (node, env) if probe.returncode == 0 else None


#: The page's queue as the page itself sees it (Gradio 6.30's client joins with
#: ``fetch`` and reads its event stream with ``fetch`` too): installed with
#: ``page.addInitScript`` before the page loads.
QUEUE_JS = r"""
(() => {
  const q = window.__shepQueue = {joins: [], done: {}, inflight: 0, direct: 0, directs: [], took: {},
                                  ownAt: 0, window: null};
  /* The listener `fnIndex`'s joins, and how many of them were answered. */
  q.count = (fnIndex) => q.joins.filter((j) => j.fn_index === fnIndex).length;
  q.answered = (fnIndex) => q.joins.filter((j) => j.fn_index === fnIndex && j.event_id !== null
                                            && j.event_id in q.done).length;
  /* Nothing asked is unanswered: every join, and every listener that skips the
     queue (``queue=False``, answered by its own request); and the page's fonts
     are in (`served` serves them; drawn in a fallback first, a text is drawn
     again when its font arrives). */
  q.idle = () => q.inflight === 0 && q.direct === 0 && q.joins.every((j) => j.event_id !== null)
    && document.fonts.status === 'loaded';
  /* **A request a shell timer asked** (``background``), told by what triggered it, from the
     page's Gradio config and the request's payload: its listener's chain (its ``trigger_after``
     ancestry, ``.then`` and ``.success`` steps) starts at a ``tick`` of a ``gr.Timer``, and the
     payload's ``trigger_id`` is that timer (Gradio 6.30's client sends a chain's every event
     with the trigger_id of the event the chain began with). The shell's timers tick every
     1.5 s and 5 s whatever the page shows, each tick a request (`shell.build_shell`); every
     other request is the page's own: an act's, its chain's, a load's, and a ``.change`` a
     poll's answer started (that one redraws the page). A trigger_id alone is no proof: one sent
     with no event (a ``.failure`` step, a load) is a listener's id, which may equal a
     component's. */
  let config = null, deps = null, timers = null;
  q.background = (fn, trigger) => {
    const cfg = window.gradio_config;
    if (!cfg || trigger === null || trigger === undefined) { return false; }
    if (cfg !== config) {
      config = cfg;
      deps = new Map((cfg.dependencies || []).map((d) => [d.id, d]));
      timers = new Set((cfg.components || []).filter((c) => c.type === 'timer').map((c) => c.id));
    }
    if (!timers.has(trigger)) { return false; }
    let d = deps.get(fn);
    for (let i = 0; d && d.trigger_after !== null && d.trigger_after !== undefined && i < 100; i++) {
      d = deps.get(d.trigger_after);
    }
    return !!d && (d.targets || []).some(([id, event]) => id === trigger && event === 'tick');
  };
  /* None of the page's own requests unanswered (the timers' aside), and its fonts in. */
  q.ownIdle = () => q.directs.every((d) => d.background)
    && q.joins.every((j) => j.background || (j.event_id !== null && j.event_id in q.done))
    && document.fonts.status === 'loaded';
  /* When one of the page's own requests was last asked or answered. */
  const own = () => { q.ownAt = performance.now(); };
  /* **The walk's wait** (`UI_WALK_JS`' ``idle``): `hold` starts a window, and `held`, read once
     a frame, says whether none of the page's own requests has been asked or answered and its
     fonts have been in for `FRAMES` frames in a row since, and for at least as long as that
     many frames take at 60 a second. Frames, since a chain's next event joins in the page's
     next turns after the one before is answered, however slowly it draws (`.then` after
     `.then`, the queue idle for an instant between two; d746a0f: Fine-tune's reason beside its
     disabled Start, drawn late in its chain, was missed at one stop in two); the time floor,
     so a faster display draws no shorter window. The timers' polls neither start nor end it: a
     window that waited for no request at all never fitted between two ticks at 5 frames a
     second (the external review of ffb1483, UI-SW-ER1). */
  const FRAMES = 10, MS = FRAMES * 1000 / 60;
  q.hold = () => { q.window = {at: q.ownAt, frames: 0, from: performance.now()}; };
  q.held = () => {
    if (!q.window) { q.hold(); }
    const w = q.window, now = performance.now(), calm = q.ownIdle();
    if (!calm || w.at !== q.ownAt) {
      Object.assign(w, {at: calm ? q.ownAt : null, frames: 0, from: now});
      return false;
    }
    w.frames += 1;
    return w.frames >= FRAMES && now - w.from >= MS;
  };
  const original = window.fetch;
  window.fetch = function (input, init) {
    const url = typeof input === 'string' ? input : (input && input.url) || String(input);
    const sent = original.apply(this, arguments);
    if (url.includes('/run/predict')) {
      /* Its listener kept while unanswered (`directs`), for a walk that names what it waited on. */
      let body = {};
      try { body = JSON.parse((init && init.body) || '{}'); } catch (e) { body = {}; }
      const fn = body.fn_index === undefined ? null : body.fn_index;
      const entry = {fn_index: fn, trigger_id: body.trigger_id, t0: performance.now(),
                     background: q.background(fn, body.trigger_id)};
      q.direct += 1;
      q.directs.push(entry);
      if (!entry.background) { own(); }
      sent.finally(() => {
        q.direct -= 1; q.directs.splice(q.directs.indexOf(entry), 1);
        if (!entry.background) { own(); }
        /* How long its last answers took (ms), for the same report. */
        (q.took[fn] = q.took[fn] || []).push(Math.round(performance.now() - entry.t0));
        if (q.took[fn].length > 5) { q.took[fn].shift(); }
      }).catch(() => {});
      return sent;
    }
    if (url.includes('/queue/join')) {
      /* Counted when it is asked, before any answer: a second request an act
         sends is counted before the first one's answer is read. */
      let body = {};
      try { body = JSON.parse((init && init.body) || '{}'); } catch (e) { body = {}; }
      const entry = {fn_index: body.fn_index, trigger_id: body.trigger_id, event_id: null,
                     background: q.background(body.fn_index, body.trigger_id)};
      q.joins.push(entry);
      q.inflight += 1;
      if (!entry.background) { own(); }
      sent.then((res) => res.clone().json()).then((j) => {
        entry.event_id = j.event_id;
        if (!entry.background) { own(); }
      }).catch(() => {});
      return sent;
    }
    if (!url.includes('/queue/data')) { return sent; }
    return sent.then((res) => {
      if (!res.body) { return res; }
      const [mine, theirs] = res.body.tee();
      (async () => {
        const reader = theirs.getReader(), dec = new TextDecoder();
        let buf = '';
        for (;;) {
          const {done, value} = await reader.read();
          if (done) { break; }
          buf += dec.decode(value, {stream: true});
          let i;
          while ((i = buf.indexOf('\n\n')) >= 0) {
            const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
            try {
              const m = JSON.parse(chunk.replace(/^data: /, ''));
              if (m.msg === 'process_completed' && !(m.event_id in q.done)) {
                q.done[m.event_id] = m.success !== false;
                q.inflight -= 1;
                /* An answer read before its join's own answer (its event id not known yet)
                   counts when that is read (above). */
                const asked = q.joins.find((j) => j.event_id === m.event_id);
                if (asked && !asked.background) { own(); }
              }
            } catch (e) { /* a heartbeat */ }
          }
        }
      })().catch(() => {});
      return new Response(mine, {status: res.status, statusText: res.statusText,
                                 headers: res.headers});
    });
  };
})();
"""


#: The page's own measure of what it draws (module docstring): installed with
#: ``page.addInitScript`` before the page loads.
LOOK_JS = r"""
(() => {
  const parse = (c) => {
    const m = c && c.match(/rgba?\(([^)]+)\)/);
    if (!m) { return null; }
    const p = m[1].split(',').map((x) => parseFloat(x));
    return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 };
  };
  const lum = (c) => {
    const f = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
  };
  const ratio = (a, b) => {
    const x = typeof a === 'string' ? parse(a) : a, y = typeof b === 'string' ? parse(b) : b;
    const la = lum(x), lb = lum(y);
    return +(((Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05)).toFixed(2));
  };
  const behind = (el) => {
    for (let e = el; e; e = e.parentElement) {
      const c = parse(getComputedStyle(e).backgroundColor);
      if (c && c.a > 0.5) { return c; }
    }
    return { r: 255, g: 255, b: 255, a: 1 };
  };
  const shown = (el) => {
    const r = el.getBoundingClientRect();
    if (r.width < 1 || r.height < 1) { return false; }
    const s = getComputedStyle(el);
    return s.visibility !== 'hidden' && s.display !== 'none' && +s.opacity > 0.05;
  };
  /* **The text floor, relative to the reader's setting** (the PLAN's §5.2, the skill's §12: "the
     14 px floor read relative to the default size (0.875rem)"): 0.875 of the browser's default
     font size, read from a box of ``font-size: medium`` (16 px by default: 14 px; under the
     browser's 200 % text setting, 28 px). A page whose px sizes ignore the reader's setting is
     found under it (WCAG 1.4.4; LR2h moves the type to rem), never passed by a fixed 14 px. */
  const textFloor = () => {
    const probe = document.createElement('div');
    probe.style.cssText = 'position:absolute;visibility:hidden;font-size:medium';
    (document.body || document.documentElement).appendChild(probe);
    const medium = parseFloat(getComputedStyle(probe).fontSize) || 16;
    probe.remove();
    return +(0.875 * medium).toFixed(2);
  };
  const typeScale = (root) => {
    const pairs = {}, upper = [], small = [], floor = textFloor();
    const walk = document.createTreeWalker(root || document.body, NodeFilter.SHOW_TEXT);
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      const t = n.textContent.trim();
      if (!t) { continue; }
      const el = n.parentElement;
      if (!el || !shown(el) || el.closest('.sr-only, .shep-vh, script, style, [hidden]')) { continue; }
      const s = getComputedStyle(el), at = byPoints(t, 30);
      if (parseFloat(s.fontSize) < floor - 0.01) { small.push(s.fontSize + ' ' + at); }
      if (!/[\p{L}\p{N}]/u.test(t)) { continue; }
      const k = parseFloat(s.fontSize) + '/' + s.fontWeight;
      const p = pairs[k] || (pairs[k] = { n: 0, ex: [] });
      p.n += 1;
      if (p.ex.length < 4 && !p.ex.includes(at)) { p.ex.push(at); }
      if (s.textTransform === 'uppercase') { upper.push(at); }
    }
    return { pairs, upper, small, floor };
  };
  const FIELDS = 'input:not([type=checkbox]):not([type=radio]):not([type=range]):not([type=file])' +
                 ':not([role=combobox]), textarea, .wrap:has(> .wrap-inner)';
  const fields = (root) => [...(root || document).querySelectorAll(FIELDS)]
    .filter((e) => shown(e) && !e.closest('#shep-help-texts'))
    .map((e) => {
      const s = getComputedStyle(e), w = parseFloat(s.borderTopWidth), c = parse(s.borderTopColor);
      return { id: (e.closest('[id]') || {}).id || '', tag: e.tagName, width: w, color: s.borderTopColor,
               background: s.backgroundColor,
               ratio: c && w > 0 && c.a > 0.5 ? ratio(c, behind(e.parentElement)) : 0,
               disabled: !!(off(e) || (e.querySelector && e.querySelector('input:disabled'))) };
    });
  const LABELS = 'span[data-testid="block-info"], .shep-kv-field > .shep-k, .shep-rb-k, .shep-ft-k, ' +
                 '.shep-dx-card-title, .shep-dx-opt';
  /* A label is cut when it runs past the field it names: the nearest block
     drawn as a box (a block drawn with display: contents is its parent's). */
  const cutBy = (e) => {
    let b = e.parentElement && e.parentElement.closest('.block');
    while (b && getComputedStyle(b).display === 'contents') { b = b.parentElement && b.parentElement.closest('.block'); }
    if (!b) { return false; }
    const r = e.getBoundingClientRect(), k = b.getBoundingClientRect();
    return r.right > k.right + 1 || r.left < k.left - 1;
  };
  const labels = (root) => [...(root || document).querySelectorAll(LABELS)]
    .filter((e) => { const r = e.getBoundingClientRect(); return r.width > 4 && r.height > 4 && shown(e); })
    .map((e) => { const s = getComputedStyle(e);
      return { text: e.textContent.trim(), style: [s.fontSize, s.fontWeight, s.color, s.textTransform],
               cut: cutBy(e) }; });
  const pseudo = (el, which) => {
    const s = getComputedStyle(el, which), r = el.getBoundingClientRect();
    const left = parseFloat(s.left), top = parseFloat(s.top);
    return { content: s.content, display: s.display, fontSize: s.fontSize, fontWeight: s.fontWeight,
             textTransform: s.textTransform, pointerEvents: s.pointerEvents, color: s.color,
             left: r.left + left, top: r.top + top, width: parseFloat(s.width), height: parseFloat(s.height) };
  };
  const topAt = (x, y) => {
    const t = document.elementsFromPoint(x, y)[0];
    return t ? { tag: t.tagName, id: t.id, role: t.getAttribute('role'),
                 tab: !!t.closest('[role="tab"]'), cls: String(t.className).slice(0, 60) } : null;
  };
  /* The shared UI measurement check (D08): `check`, `focusWalk`. */
  const drawn = (e) => e.getClientRects().length > 0;
  /* **Disabled for the reader** (the recheck of LR1, R2-TAB-2): what the browser holds disabled,
     `:disabled`, a control inside a disabled ``fieldset`` included (its own ``.disabled`` is false,
     yet Tab skips it and it takes no input). Every reading of "enabled" in the walk asks this. */
  const off = (e) => !!e && !!e.matches && e.matches(':disabled');
  const frame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  const named = (e) => {
    if (e === document.scrollingElement) { return 'page'; }
    const holder = e.id ? null : e.closest('[id]'), cls = typeof e.className === 'string' ? e.className.trim() : '';
    return (e.id ? '#' + e.id : (holder ? '#' + holder.id + ' ' : '') + e.tagName.toLowerCase()
            + (cls ? '.' + cls.split(/\s+/).filter((c) => !c.startsWith('svelte-')).slice(0, 2).join('.') : ''));
  };
  /* The page shown (level 1, or the research tab within it) and its panels:
     the children of its innermost one-child box. */
  const shownPage = () => {
    const outer = document.querySelector('#shep-nav > .tab-wrapper [role="tab"][aria-selected="true"]');
    if (!outer) { return { tab: null, box: null, panels: [] }; }
    let tab = document.getElementById('shep-tab-' + outer.getAttribute('data-tab-id'));
    if (outer.getAttribute('data-tab-id') === 'research') {
      const inner = document.querySelector('#shep-research-nav > .tab-wrapper [role="tab"][aria-selected="true"]');
      tab = inner && document.getElementById('shep-page-' + inner.getAttribute('data-tab-id'));
    }
    let box = tab && [...tab.querySelectorAll('.shep-page')].find(drawn), kids = [];
    while (box) {
      kids = [...box.children].filter(drawn);
      if (kids.length === 1 && kids[0].children.length) { box = kids[0]; } else { break; }
    }
    return { tab, box, panels: kids };
  };
  /* An overlay a control opens and closes on its own: the help bubble (when
     its ⓘ is not `c`) and a select's open list (when not `c`'s). */
  const passing = (e, c) => (e.closest('#shep-help-bubble')
                             && !(c.matches('.shep-i') && c.getAttribute('aria-expanded') === 'true'))
    || (!!e.closest('ul.option-list, .options:has(> ul.option-list)') && !(c.closest('.block') || c).contains(e));
  /* Every region that scrolls vertically (the page itself when it does),
     with the area it is in (its panel, or an area the page marks inside one,
     `.shep-area`: the Diagnosis load drawer's list and its chosen model's
     details, side by side) and the regions it is inside. */
  const regions = () => {
    const se = document.scrollingElement, found = [];
    if (se.scrollHeight > se.clientHeight + 1) { found.push(se); }
    for (const e of document.body.querySelectorAll('*')) {
      if (e.scrollHeight <= e.clientHeight + 1 || !drawn(e)) { continue; }
      if (e.matches('textarea, select') || e.closest('#shep-help-bubble, ul.option-list')) { continue; }
      if (/(auto|scroll)/.test(getComputedStyle(e).overflowY) && shown(e)) { found.push(e); }
    }
    const { panels } = shownPage();
    return found.map((e) => {
      const k = e === se ? -1 : panels.findIndex((p) => p.contains(e));
      const fixed = e !== se && getComputedStyle(e).position === 'fixed';
      const own = k < 0 ? null : e.closest('.shep-area');
      const sub = own && own !== panels[k] && panels[k].contains(own) ? ' ' + named(own) : '';
      return { name: named(e), area: k < 0 ? 'page' : 'panel ' + (k + 1) + sub,
               inside: found.filter((o) => o !== e && (o === se ? !fixed : o.contains(e))).map(named) };
    });
  };
  /* **Whether the document itself scrolls in an axis** (LR1b): the viewport's overflow (the
     root's, or the body's where the root's is visible, as CSS Overflow 3 propagates it) lets it,
     and the document's content runs past the window: what a wheel or a key over the page moves. */
  const docScrolls = (axis) => {
    const se = document.scrollingElement, k = axis === 'y' ? 'overflowY' : 'overflowX';
    let v = getComputedStyle(document.documentElement)[k];
    if (v === 'visible' && document.body) { v = getComputedStyle(document.body)[k]; }
    const room = axis === 'y' ? se.scrollHeight - se.clientHeight : se.scrollWidth - se.clientWidth;
    return !/(hidden|clip)/.test(v) && room > 1;
  };
  /* **Two of the page's panels side by side**, as drawn (LR1b): its outermost panels
     (`.shep-panel`, else the children of its innermost one-child box), two of them on one line
     (overlapping by half the shorter's height) and apart (neither over the other). */
  const sideBySide = () => {
    const { tab, panels } = shownPage();
    const outer = tab ? [...tab.querySelectorAll('.shep-panel')]
      .filter((p) => drawn(p) && shown(p) && !p.parentElement.closest('.shep-panel')) : [];
    const boxes = (outer.length ? outer : panels).map((p) => p.getBoundingClientRect())
      .filter((r) => r.width > 1 && r.height > 1);
    return boxes.some((a, i) => boxes.some((b, j) => j > i
      && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 0.5 * Math.min(a.height, b.height)
      && (a.right <= b.left + 1 || b.right <= a.left + 1)));
  };
  /* **A cue as drawn** (LR1b, LR1c; the skill's §2), read from computed styles, never from a
     mark the layout pass sets: an inset shadow on one side of a box (`insetAt`: a negative
     offset towards that side, in a colour that shows), a mask over it, a shade (a gradient
     background layer fixed to the frame, ``background-attachment: scroll``, at that edge, with
     a colour that shows). `cueX` names the cue on the side where more lies sideways, or null. */
  const layersOf = (v) => { const out = []; let depth = 0, cur = '';
    for (const ch of String(v)) {
      if (ch === '(') { depth += 1; } else if (ch === ')') { depth -= 1; }
      if (ch === ',' && depth === 0) { out.push(cur.trim()); cur = ''; } else { cur += ch; }
    }
    out.push(cur.trim()); return out; };
  const insetAt = (e, side) => layersOf(getComputedStyle(e).boxShadow).some((part) => {
    if (!/\binset\b/.test(part)) { return false; }
    const c = parse(part), px = (part.replace(/rgba?\([^)]*\)/g, '').match(/-?[\d.]+px/g) || []).map(parseFloat);
    if (!c || c.a <= 0.05 || px.length < 2) { return false; }
    return { bottom: px[1] < 0, top: px[1] > 0, right: px[0] < 0, left: px[0] > 0 }[side];
  });
  /* A mask that fades `side` (LR1's pass condition): a linear gradient whose alpha falls towards
     that side (its direction, ``to right`` or ``90deg``, the default ``to bottom``, and its first
     and last stops), or a mask of another kind, taken as drawn on every side. A downward fade is
     no sideways cue, and a sideways fade no cue for what lies below (the Models detail scrolled
     12 px sideways under its downward fade alone and passed). */
  const maskAt = (e, side) => {
    const s = getComputedStyle(e), m = s.maskImage || s.webkitMaskImage;
    if (!m || m === 'none') { return false; }
    const opposite = { top: 'bottom', bottom: 'top', left: 'right', right: 'left' };
    return layersOf(m).some((img) => {
      const g = img.match(/^(?:-webkit-)?linear-gradient\(([\s\S]*)\)$/);
      if (!g) { return true; }
      const parts = layersOf(g[1]), first = parts[0].trim();
      const deg = first.match(/^(-?[\d.]+)deg$/), to = first.match(/^to\s+(.+)$/);
      let dirs = ['bottom'], stops = parts;
      if (deg || to) {
        stops = parts.slice(1);
        if (deg) { const a = ((parseFloat(deg[1]) % 360) + 360) % 360;
          dirs = a < 45 || a >= 315 ? ['top'] : a < 135 ? ['right'] : a < 225 ? ['bottom'] : ['left']; }
        else { dirs = to[1].trim().split(/\s+/); }
      }
      const alpha = (p) => { const c = parse(p); return c ? c.a : (/transparent/.test(p) ? 0 : 1); };
      const a0 = alpha(stops[0]), a1 = alpha(stops[stops.length - 1]);
      const fades = a1 < a0 ? dirs : a0 < a1 ? dirs.map((d) => opposite[d]) : [];
      return fades.includes(side);
    });
  };
  /* A shade a box declares at `side`'s edge (the Results table's: a gradient layer attached to
     the box, not its content, so it stays at the edge as the content scrolls), and its darkest
     colour (the stop of most alpha) laid over the box's background, with that colour's contrast
     against the background: the cue's contrast is reported (``cue-contrast``, visual review;
     BACKLOG 100 (b)'s question, whether the shade is enough), never taken as a pass. Whether the
     shade is seen at all is `shadeShows`'. */
  const shadeOf = (e, side) => {
    const s = getComputedStyle(e), images = layersOf(s.backgroundImage);
    const at = layersOf(s.backgroundAttachment), xs = layersOf(s.backgroundPositionX);
    for (let i = 0; i < images.length; i++) {
      const img = images[i];
      if (!/gradient\(/.test(img) || (at[i % at.length] || 'scroll') !== 'scroll') { continue; }
      const x = (xs[i % xs.length] || '0%').trim();
      const edge = side === 'right' ? /^(100%|right)/.test(x) : /^(0%|0px|left)/.test(x);
      const cs = (img.match(/rgba?\([^)]*\)/g) || []).map(parse).filter((c) => c && c.a > 0.05 && c.a < 1);
      if (!edge || !cs.length) { continue; }
      const dark = cs.reduce((a, b) => (b.a > a.a ? b : a)), bg = behind(e);
      const mix = (k) => dark[k] * dark.a + bg[k] * (1 - dark.a);
      return { ratio: ratio({ r: mix('r'), g: mix('g'), b: mix('b'), a: 1 }, bg) };
    }
    return null;
  };
  /* Whether a box's own shade at `side` is seen (the review of LR1: "as drawn" meant declared):
     at the middle of each of its rows (a table's) or lines in view, just inside its edge, no box
     with an opaque background or a picture lies between the top of what is drawn there and the
     box itself (a cell painted over it hides it: the Results table's header cells do). Read with
     the box brought into view where none of it lies in the window, every scroll put back. */
  const shadeShows = (g, side) => {
    const sample = () => {
      const r = g.getBoundingClientRect(), left = r.left + g.clientLeft, x = side === 'right'
        ? left + g.clientWidth - 3 : left + 3;
      const top = Math.max(r.top + g.clientTop, 0), bottom = Math.min(r.top + g.clientTop + g.clientHeight, innerHeight);
      if (bottom - top < 1 || x < 0 || x > innerWidth) { return null; }
      const ys = [...g.querySelectorAll('tr')].map((row) => row.getBoundingClientRect())
        .filter((q) => q.height > 1 && q.top >= top - 0.5 && q.bottom <= bottom + 0.5).map((q) => (q.top + q.bottom) / 2);
      if (!ys.length) { ys.push((top + bottom) / 2); }
      return ys.slice(0, 12).some((y) => {
        for (const e of document.elementsFromPoint(x, y)) {
          if (e === g) { return true; }
          if (!g.contains(e)) { return false; }
          const c = parse(getComputedStyle(e).backgroundColor);
          if ((c && c.a >= 0.99) || e.matches('img, svg, canvas, video')) { return false; }
        }
        return false;
      });
    };
    const now = sample();
    if (now !== null) { return now; }
    const back = keepScrolls(g);
    try { bring(g); return !!sample(); } finally { back(); }
  };
  /* The sideways cue on `side` (where more lies from where the frame is scrolled, unless asked),
     as drawn: a mask fading that side, an inset shadow there, or the frame's own shade where it
     is seen (`shadeShows`). */
  const cueX = (g, want) => {
    const side = want || (g.scrollLeft < g.scrollWidth - g.clientWidth - 1 ? 'right' : 'left');
    if (maskAt(g, side)) { return 'mask'; }
    if (insetAt(g, side)) { return 'shadow'; }
    if (shadeOf(g, side) && shadeShows(g, side)) { return 'shade'; }
    return null;
  };
  /* The stage hint (the shell's, after the research pages' tablist), when
     drawn: its words, whether it lies inside the row and off every tab, is
     cut, sits in the tablist, or could be taken for a control (a role, a
     focus stop, a link or button, a live region, the pointer's hand). */
  const stageHint = () => {
    let row = document.querySelector('#shep-research-nav > .tab-wrapper');
    let hint = row && row.querySelector(':scope > .shep-stage');
    if (!hint || !drawn(hint) || !shown(hint)) {
      // The compact navigation (the shell's LR2i) says the stage beside its control, in its bar.
      row = document.querySelector('#shep-cnav .shep-cnav-bar');
      hint = row && row.querySelector(':scope > .shep-cnav-stage');
      if (!hint || !drawn(hint) || !shown(hint)) { return null; }
    }
    const r = hint.getBoundingClientRect(), w = row.getBoundingClientRect();
    const tabs = [...row.querySelectorAll('[role="tab"]')].filter(drawn).map((t) => t.getBoundingClientRect());
    const CONTROL = 'a, button, input, select, textarea, [role], [tabindex], [aria-live], [contenteditable]';
    return { words: words(hint).replace(/\s+/g, ' '), size: parseFloat(getComputedStyle(hint).fontSize),
             inRow: r.left >= w.left - 0.5 && r.right <= w.right + 0.5 && r.top >= w.top - 0.5 && r.bottom <= w.bottom + 0.5,
             overTab: tabs.some((b) => r.left < b.right - 0.5 && r.right > b.left + 0.5 && r.top < b.bottom - 0.5 && r.bottom > b.top + 0.5),
             cut: hint.scrollWidth > hint.clientWidth + 1 || hint.scrollHeight > hint.clientHeight + 1,
             inTablist: !!hint.closest('[role="tablist"]'),
             control: hint.matches(CONTROL) || !!hint.querySelector(CONTROL) || getComputedStyle(hint).cursor === 'pointer' };
  };
  /* What a choice drawn in the page says: a radio's or a segment's words. */
  const choices = () => [...document.querySelectorAll('label:has(> input[type=radio]), .shep-seg label, [role=radio]')]
    .filter((e) => drawn(e) && shown(e)).map((e) => e.textContent.trim());

  /* **The layout rules** (the UI sweep of 2026-11-22; `layout_problems`): what the page shown
     draws, each measured relative to what is drawn, never against a window size or a pixel
     figure of one screen:
     - beside: a text block (no field in it) drawn on more than one line that stands beside a
       field or a button of its region (its panel; outside every panel, its bar: Training's run
       bar), overlapping its line by half the control's height: only a one-line relation sits
       beside the control it explains (the skill's §2); the words of one area a page marks
       (`.shep-area`: a list and its chosen item's details) beside another area's button aside;
     - narrow: a text box or a select whose inner width holds fewer than 10 of its own "0";
     - overlap: two controls that overlap by more than 2 x 2 px (a ⓘ's cover over its disabled
       button aside, and a control of an open drawer where the drawer is drawn over the other: a
       layer, absolute or fixed and no control, that holds one and not the other and is the top
       element where they meet);
     - orphan: a choice group on two or more lines whose last line holds one option and whose
       first holds more;
     - centred: a field or a button centred in a row more than two and a half times its own
       height, at least half its height below the row's top (relations to what is drawn, no px
       figure; for the pages' 39-40 px buttons no looser than the twice-plus-24-px it replaced:
       Fine-tune's Start in its 105 px row and Check in its 115 px one are found);
     - split: the controls of one group (`.shep-grp`) not on one line (a ⓘ, a Copy and a
       "Details ›" link aside);
     - edge: in a panel's left part, a heading, paragraph, reason, notice, empty state, field
       label or field box whose left edge is 1 px to 2em off the panel heading's (lists, tables,
       term rows and the words after a status mark aside); a text by where its drawn words
       start (a status mark in the design's column of its own, 1em wide and drawing a shape,
       by that column, never by where the font drawing its shape starts it), and none whose
       placement at its end or centre (its ``text-align``, a flex row's ``justify-content``, an
       auto margin) moved the words of its one line;
     - clipped: a control cut by an ancestor that hides its overflow and is no scroll region (a
       box of ``display: contents`` draws no box, so it clips nothing);
     - empty: a panel with no visible words or control under its header;
     - help: a registered help text drawn on the page outside the bubble;
     - notices: each notice key (`data-notice`, `data-notice-also`) and how often it is drawn;
     - tabs: the research tabs' lines, their order, and each separator drawn at a line's start,
       and anything in the tablist that is not a tab. */
  // D8's conditions in its own short words (`chips.D8_SHORT`), and words that point at a reason
  // drawn elsewhere (R-WHY: never "see above", "see below", "the reason is with" or a
  // parenthesised "(see <place>)").
  const D8_WORDS = __D8_WORDS__;
  const POINTER = /\bsee (above|below)\b|\bthe reason is with\b|\(see [^)]+\)/i;
  const INTERACTIVE = 'button, input:not([type=hidden]), textarea, select, a[href], [role=button], '
    + '[role=tab], [role=radio], [role=checkbox], [role=switch], summary';
  const SKIP = 'script, style, noscript, .sr-only, .shep-vh, [hidden], #shep-help-texts, '
    + '#shep-help-bubble, ul.option-list';
  const BOXES = 'input[type=text], input[type=number], input[type=search], input:not([type]), '
    + 'input[role=combobox], textarea';
  const visible = (e) => {
    if (!shown(e)) { return false; }
    for (let a = e; a && a !== document.body; a = a.parentElement) {
      if (+getComputedStyle(a).opacity < 0.05) { return false; }
    }
    return true;
  };
  const blockOf = (el) => {
    let e = el;
    while (e && e !== document.body && /^(inline|contents)/.test(getComputedStyle(e).display)) { e = e.parentElement; }
    return e;
  };
  const zeroOf = (e) => {
    const s = getComputedStyle(e);
    const c = (zeroOf.c || (zeroOf.c = document.createElement('canvas'))).getContext('2d');
    c.font = `${s.fontStyle} ${s.fontWeight} ${s.fontSize} ${s.fontFamily}`;
    return c.measureText('0').width || parseFloat(s.fontSize) * 0.55;
  };
  /* Rendered at all: not in a subtree the browser skips (a closed disclosure's body, whose boxes a
     geometry query still lays out and reports: Settings' folded "Advanced: source ›" read as words
     over the Check under it), by the cross-browser `checkVisibility`. */
  const rendered = (e) => !e.checkVisibility || e.checkVisibility();
  const textNodes = (root) => {
    const out = [], w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let n = w.nextNode(); n; n = w.nextNode()) {
      const t = n.textContent.trim(), el = n.parentElement;
      if (!t || !el || el.closest(SKIP) || !visible(el)) { continue; }
      const range = document.createRange();
      range.selectNodeContents(n);
      const rects = [...range.getClientRects()].filter((r) => r.width > 0.5 && r.height > 0.5);
      if (rects.length) { out.push({ node: n, el, t, rects }); }
    }
    return out;
  };
  // By code points, never half of a surrogate pair (an astral mark such as the lock's 🔒 at the
  // cut reached the report as a lone surrogate, which no UTF-8 file holds: the review of LR1).
  const byPoints = (s, n) => Array.from(s).slice(0, n).join('');
  // A cut by code units (an excerpt around a match) with any half pair it left dropped.
  const whole = (s) => Array.from(s).filter((ch) => !/^[\uD800-\uDFFF]$/.test(ch)).join('');
  const clip = (s, n = 60) => byPoints(s.replace(/\s+/g, ' ').trim(), n);
  /* How many lines an element's words are drawn on: its text's boxes in order, a box that
     overlaps the line before it by half its own height on that line (a status mark and the
     words after it share one). */
  const linesOf = (el) => {
    const range = document.createRange();
    range.selectNodeContents(el);
    const rects = [...range.getClientRects()].filter((q) => q.width > 0.5 && q.height > 0.5)
      .sort((a, b) => a.top - b.top);
    let n = 0, bottom = -Infinity;
    for (const q of rects) {
      if (q.top > bottom - q.height / 2) { n += 1; bottom = q.bottom; } else { bottom = Math.max(bottom, q.bottom); }
    }
    return n;
  };
  /* A ⓘ's cover over the disabled button it explains (the gated-button rule) is meant to lie
     over it. */
  const coverOf = (a, b) => a.matches('.shep-i-cover') || b.matches('.shep-i-cover');
  /* The part of an element its ancestors that clip or scroll leave in view. */
  const seenRect = (e) => {
    const r = e.getBoundingClientRect();
    let L = r.left, T = r.top, R = r.right, B = r.bottom;
    for (let a = e.parentElement; a && a !== document.documentElement; a = a.parentElement) {
      const s = getComputedStyle(a);
      if (s.display === 'contents') { continue; }
      if (s.overflowX !== 'visible' || s.overflowY !== 'visible') {
        const q = a.getBoundingClientRect();
        if (s.overflowX !== 'visible') { L = Math.max(L, q.left); R = Math.min(R, q.right); }
        if (s.overflowY !== 'visible') { T = Math.max(T, q.top); B = Math.min(B, q.bottom); }
      }
      if (s.position === 'fixed') { break; }
    }
    return { left: L, top: T, right: R, bottom: B, width: Math.max(0, R - L), height: Math.max(0, B - T),
             whole: r.width * r.height };
  };
  /* **What is drawn at a point**, the topmost first, whether or not it takes the pointer: one hit
     test (`document.elementsFromPoint`) under a sheet of the walk's own that gives every element
     the pointer, adopted for that test and taken away again (no element's style or attribute
     changes, so no observer of the page's runs). A hit test alone never returns words that take
     no pointer (the header's brand) and reads what lies under them as drawn on top. */
  let everyPointer = null;
  const paintedAt = (x, y) => {
    if (!everyPointer) {
      everyPointer = new CSSStyleSheet();
      everyPointer.replaceSync('* { pointer-events: auto !important; }');
    }
    // A copy: the page's list is live, and set back as itself it would keep the walk's sheet.
    const had = [...document.adoptedStyleSheets];
    document.adoptedStyleSheets = [...had, everyPointer];
    try { return document.elementsFromPoint(x, y); } finally { document.adoptedStyleSheets = had; }
  };
  /* A box whose background hides what lies under it: a colour of full alpha. */
  const opaqueBg = (e) => {
    const c = getComputedStyle(e).backgroundColor;
    if (!c || c === 'transparent') { return false; }
    const m = c.match(/^rgba\([^,]+,[^,]+,[^,]+,\s*([\d.]+)\)$/) || c.match(/\/\s*([\d.]+)(%?)\s*\)$/);
    return !m || parseFloat(m[1]) >= (m[2] === '%' ? 100 : 1);
  };
  /* **A control drawn in an open drawer, over another** (`overlap`): `a` lies in a layer meant to
     cover what lies under it, one that does not hold `b`: a box drawn absolute or fixed that is no
     control, below the first box they share, and draws its own opaque surface (a drawer's panel,
     a popover, the help bubble); and at the point (x, y) that surface is drawn over `b`, the order
     read with every element taking the pointer (`paintedAt`). A control drawn over another in their
     own box (a Clear over a switch) is an overlap, and so is one in a positioned box that draws no
     surface (the header's chips box, `#shep-chips`: its chips meet the brand whichever of the two
     is drawn on top), and words that take no pointer drawn over a drawer's control (the recheck
     after LR1's second round, N-OVL-LAYER: any positioned box was a layer, and a hit test that
     passed through the brand's words landed on the chip or its box, so both orders were
     exempt). */
  const drawnOver = (a, b, x, y) => {
    let layer = null;
    for (let p = a.parentElement; p && p !== document.body && !p.contains(b); p = p.parentElement) {
      if (!/^(absolute|fixed)$/.test(getComputedStyle(p).position) || p.matches(INTERACTIVE) || !opaqueBg(p)) { continue; }
      const r = p.getBoundingClientRect();
      if (x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) { layer = p; break; }
    }
    if (!layer) { return false; }
    // `b` as drawn: words are drawn by the nearest box that holds them (one drawn as no box aside).
    let under = b;
    while (under && getComputedStyle(under).display === 'contents') { under = under.parentElement; }
    const at = paintedAt(x, y), over = at.indexOf(layer), them = at.indexOf(under);
    return over >= 0 && them >= 0 && over < them;
  };
  /* What a text draws, as client rects: its visible text nodes (`Range`), an icon in its line
     (an ``svg`` or an ``img``) and a box drawn inside it (a tag or a chip, with a background or
     a left border: Diagnosis' "○ Not loaded" tag starts at its border, its words 9 px in).
     A status mark in a column of its own (`MARK_COLUMN`) is read once, by `markColumn`: as the
     column when it is the design's (at most 1em wide, drawing a shape), else by what it draws. */
  const drawsBox = (x) => {
    const cs = getComputedStyle(x);
    return !/^(transparent|rgba\(0, 0, 0, 0\))$/.test(cs.backgroundColor) || cs.backgroundImage !== 'none'
      || (parseFloat(cs.borderLeftWidth) > 0 && !['none', 'hidden'].includes(cs.borderLeftStyle));
  };
  /* A box where it is laid out: a turned one (a spinner's ring) by its own width and height, at
     the centre it turns about, never the box round its turned corners, which grows and shrinks
     as it turns (2026-11-29, the Datasets round's GUI fix stage: a sending line's spinner on a
     panel's edge read 2 px off it at some frames). A scale is kept; an svg is read as drawn. */
  const unturned = (x) => {
    const r = x.getBoundingClientRect(), t = getComputedStyle(x).transform;
    if (t === 'none' || !(x instanceof HTMLElement)) { return r; }
    const m = new DOMMatrixReadOnly(t);
    const w = x.offsetWidth * Math.hypot(m.a, m.b), h = x.offsetHeight * Math.hypot(m.c, m.d);
    return new DOMRect((r.left + r.right - w) / 2, (r.top + r.bottom - h) / 2, w, h);
  };
  /* **A status mark set in a column of its own** (`renderers._marked`: a notice's line, a marked
     reason line; the shared notice style centres the shape in a 1em column so a wrapped line
     starts under the words) is read by that column, where the line's layout puts it: where the
     shape's own advance starts inside it depends on the font that draws the shape, and the
     page's font has no ○, so a fallback draws it (on this x86 host Inter's, 13.7 px wide at
     15 px, 0.6 px in; Liberation Sans', 9.1 px, 3 px in: the Codex review of 88bbccd read the
     Datasets notice "+3 px off" its title on its host, the column on the title's edge). Only
     the design's column is so read (`markColumn`): at most 1em of its line wide (the notice
     style's ``--shep-nb-mark-w``), within a pixel (`ON_EDGE`), and drawing a shape. A column
     that draws nothing (Running's mark has no shape: `_marked` writes only the space of no
     width, and the line's grid still stretches the column to 1em, its words 21 px in) or one
     set wider (its shape centred well off the edge) is read by what it draws, as any text (the
     review of this reading, R12T-1). Where the mark is no column (a flex item, inline) its box
     is its shape's either way. */
  const MARK_COLUMN = '.shep-nb-mark';
  /* The rounding of a pixel either side: two texts within it are on one edge (`sameEdge`), and a
     mark column within it of 1em is the design's (`markColumn`). */
  const ON_EDGE = 1;
  /* A mark column `c` (`MARK_COLUMN`) as the line draws it: its box when it is the design's
     column and draws a shape, else what it draws (its shape, or nothing). */
  const markColumn = (c) => {
    const drawn = marks(c), box = unturned(c);
    const em = parseFloat(getComputedStyle(c.parentElement).fontSize);
    return drawn.length && box.width <= em + ON_EDGE ? [box] : drawn;
  };
  const marks = (e) => {
    const out = [];
    const take = (q) => { if (q.width > 0 && q.height > 0) { out.push(q); } };
    // An svg is one icon: its box, never its parts; a mark column read once, as a whole (`markColumn`).
    const inColumn = (x) => { const c = x.parentElement.closest(MARK_COLUMN); return !!c && c !== e && e.contains(c); };
    const walker = document.createTreeWalker(e, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT,
      (x) => (x.parentElement.closest('svg') || inColumn(x) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT));
    const range = document.createRange();
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      if (getComputedStyle(n.nodeType === 3 ? n.parentElement : n).visibility !== 'visible') { continue; }
      if (n.nodeType === 1) {
        if (n.matches(MARK_COLUMN)) { markColumn(n).forEach(take); }
        if (n.matches('svg, img') || drawsBox(n)) { take(unturned(n)); }
        continue;
      }
      if (!/\S/.test(n.data)) { continue; }
      range.selectNodeContents(n);
      for (const q of range.getClientRects()) { take(q); }
    }
    return out;
  };
  const leftOf = (q) => q.reduce((m, x) => Math.min(m, x.left), Infinity);
  /* The width of a margin the browser read as ``auto`` on side ``k`` (``left``, ``right``), as
     drawn; 0 for any other margin. */
  const autoMargin = (x, k) => {
    const m = x.computedStyleMap ? x.computedStyleMap() : null;
    return m && String(m.get(`margin-${k}`)) === 'auto'
      ? parseFloat(getComputedStyle(x)[k === 'left' ? 'marginLeft' : 'marginRight']) || 0 : 0;
  };
  /* Where an element's own words or box start: a box (a field, a select's wrap) at its border;
     a text where what it draws starts (`marks`), never where the box holding it starts; one
     that draws nothing at its content edge (after its padding and border). */
  const startOf = (e) => {
    const r = e.getBoundingClientRect();
    if (e.matches('input, textarea, .wrap')) { return r.left; }
    const left = leftOf(marks(e));
    if (left < Infinity) { return left; }
    const s = getComputedStyle(e);
    return r.left + (parseFloat(s.paddingLeft) || 0) + (parseFloat(s.borderLeftWidth) || 0);
  };
  /* **Two texts on one edge**, as the edge rule reads them (`startOf`): within the rounding of a
     pixel either side (`ON_EDGE`), so a test asks the rule's own question of one pair. */
  const sameEdge = (a, b) => Math.abs(Math.round(startOf(a) - startOf(b))) <= ON_EDGE;
  /* Where a text's content is placed along its line (``start``, ``centre`` or ``end``), as it
     says itself: its ``text-align``; the ``justify-content`` of a flex row (its main axis
     reversed by ``row-reverse``); or an auto margin that pushed it, its own or its first child
     box's when no words come before that box (a margin the browser read as auto and drew wider
     than a pixel). A text placed at its end stands by what is at its right, as R-WHY's phrase
     under the controls it explains, never on a column's left edge. */
  const placed = (e) => {
    const s = getComputedStyle(e);
    const auto = (x) => (autoMargin(x, 'left') > 1 ? (autoMargin(x, 'right') > 1 ? 'centre' : 'end') : null);
    if (['right', '-webkit-right', 'end'].includes(s.textAlign)) { return 'end'; }
    if (['center', '-webkit-center'].includes(s.textAlign)) { return 'centre'; }
    if (s.display.includes('flex') && s.flexDirection.startsWith('row')) {
      // A flex row's own start and end by either serialization of its computed value: Chromium 158
      // reads ``flex-end`` back as ``flow-end`` (and ``flex-start`` as ``flow-start``), and a text
      // packed at its row's end read as placed at its start (checkpoint B, 2026-12-11).
      const j = s.justifyContent, reversed = s.flexDirection === 'row-reverse';
      const flexEnd = ['flex-end', 'flow-end'], flexStart = ['normal', 'flex-start', 'flow-start'];
      if (j === 'center') { return 'centre'; }
      if (['end', 'right'].includes(j) || (reversed ? flexStart : flexEnd).includes(j)) { return 'end'; }
    }
    const own = auto(e);
    if (own) { return own; }
    for (const c of e.childNodes) {
      if (c.nodeType === 3 && /\S/.test(c.data)) { break; }
      if (c.nodeType !== 1) { continue; }
      const cs = getComputedStyle(c);
      if (cs.display === 'none' || cs.position === 'absolute' || cs.position === 'fixed') { continue; }
      return auto(c) || 'start';
    }
    return 'start';
  };
  /* A text whose placement moved its words off a left edge: placed at its end or centred
     (`placed`), drawn on one line (the middle of each thing it draws lies within the height of
     each other: an icon or a tag beside its words is on their line, a second line's words lie
     below the first's), and its words start right of where they would placed at its start (its
     content edge, before a left margin the browser read as auto: one that pushed its own box).
     A text that says it is so placed and still draws its words there (a box shrink-wrapped
     round them, a line that fills its box) or wraps (the text brief allows ``right`` and
     ``center`` on one-line text only, and a wrapped line starts near its box's left edge) is
     read where its words start, as any text (the review of the UI-SW-ER3 C change). */
  const movedOff = (e) => {
    if (placed(e) === 'start') { return false; }
    const q = marks(e);
    if (!q.length) { return false; }
    const mids = q.map((x) => (x.top + x.bottom) / 2);
    const oneLine = Math.max(...mids) <= Math.min(...q.map((x) => x.bottom))
      && Math.min(...mids) >= Math.max(...q.map((x) => x.top));
    const r = e.getBoundingClientRect(), s = getComputedStyle(e);
    const rest = r.left - autoMargin(e, 'left') + (parseFloat(s.paddingLeft) || 0) + (parseFloat(s.borderLeftWidth) || 0);
    return oneLine && leftOf(q) > rest + 1;
  };
  const layout = () => {
    const shownNow = shownPage(), tab = shownNow.tab;
    /* The page's panels: its outermost `.shep-panel`s (a run bar, a drawer included), else the
       children of its innermost one-child box. */
    const outer = tab ? [...tab.querySelectorAll('.shep-panel')]
      .filter((p) => visible(p) && !p.parentElement.closest('.shep-panel')) : [];
    const panels = outer.length ? outer
      : shownNow.panels.filter((p) => !p.matches('[data-testid="status-tracker"]'));
    const scope = tab || document.body, out = { beside: [], narrow: [], overlap: [], orphan: [], centred: [],
      split: [], edge: [], clipped: [], empty: [], help: [], notices: {}, tabs: null, inview: [], cue: [],
      wrapEnd: [], disabled: [], token: [], sepEnd: [], chain: [], rowTop: [], rowCtl: [], rowHeight: [],
      sideways: [], fadeCover: [], reasons: {}, pointer: [], dimmed: [], sliver: [], leadPunct: [],
      punctSplit: [], cueContrast: [] };
    const panelOf = (e) => panels.findIndex((p) => p.contains(e));
    /* A text's region for `beside`: its panel, else the outermost bar it is in (Training's run
       bar is no panel), else none (-1 on a page with no panels). */
    const regionOf = (e) => {
      const k = panelOf(e);
      if (k >= 0) { return k; }
      let bar = null;
      for (let b = e.closest('.shep-bar'); b; b = b.parentElement && b.parentElement.closest('.shep-bar')) { bar = b; }
      return bar || (panels.length ? null : -1);
    };
    const ctl = [...scope.querySelectorAll(INTERACTIVE)].filter((e) => !e.closest(SKIP) && visible(e));
    const fieldsAndButtons = ctl.filter((c) => c.matches('input, textarea, button, [role=combobox]')
      && !c.matches('.shep-i, .shep-copy, .shep-nb-go, .shep-link'));
    const texts = textNodes(scope);
    // beside
    const blocks = new Set(texts.map((x) => blockOf(x.el)));
    for (const b of blocks) {
      if (!b || b === scope || b.querySelector('input, textarea, select')) { continue; }
      // A table's cells, a summary list's rows and a control's own words are their own forms,
      // not a message beside a control.
      if (b.closest('table, dl, label, [role=tablist]') || b.closest(INTERACTIVE)) { continue; }
      // A closed disclosure's body is laid out but not drawn.
      if (b.closest('details:not([open])') && !b.closest('summary')) { continue; }
      const words = (b.innerText || '').trim();
      if (linesOf(b) < 2) { continue; }
      const r = b.getBoundingClientRect(), k = regionOf(b);
      if (k === null) { continue; }
      const near = fieldsAndButtons.filter((c) => {
        if (regionOf(c) !== k || b.contains(c)) { return false; }
        const q = c.getBoundingClientRect(), over = Math.min(q.bottom, r.bottom) - Math.max(q.top, r.top);
        if (!(over > 0.5 * q.height && (q.right <= r.left + 2 || q.left >= r.right - 2))) { return false; }
        // Beside it in one row, not a column of a form beside another: the branch that holds the
        // words, under the box that holds both, has no field of its own.
        let branch = b;
        while (branch.parentElement && !branch.parentElement.contains(c)) { branch = branch.parentElement; }
        // Two areas a page marks side by side (`.shep-area`: a list and its chosen item's
        // details) are two regions: the details' words are not a message beside the list.
        const area = b.closest('.shep-area');
        if (area && !area.contains(c)) { return false; }
        return !branch.querySelector('input:not([type=hidden]), textarea, select');
      });
      if (near.length) { out.beside.push(`${named(b)} "${clip(words, 50)}" beside ${named(near[0])}`); }
    }
    // narrow
    for (const f of [...scope.querySelectorAll(BOXES)].filter((e) => !e.closest(SKIP) && visible(e))) {
      const s = getComputedStyle(f), r = f.getBoundingClientRect();
      const inner = r.width - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight), zeros = inner / zeroOf(f);
      if (zeros < 10) { out.narrow.push(`${named(f.closest('.block[id], [id]') || f)} holds ${zeros.toFixed(1)} "0"`); }
    }
    // overlap and clipped
    // Each control by each box it is drawn in (the recheck of LR1, R2-OVL-1): a link running from one
    // line onto the next is two boxes, and their union, its bounding box, holds the words and the
    // controls before it on its first line and after it on its last, which it is not drawn over;
    // each box cut by what clips the control (`seenRect`).
    // An inline box takes its line-height in its line, centred on its glyphs' box (CSS 2's inline
    // layout): under a line-height smaller than the font's ascent and descent, two lines' glyph boxes
    // meet by their leading, and neither is drawn over the other. A text's box, and an inline
    // control's, are read as that part of their line.
    const inlineBox = (el, q) => {
      const lh = parseFloat(getComputedStyle(el).lineHeight);
      if (!(lh > 0) || lh >= q.bottom - q.top) { return q; }
      const mid = (q.top + q.bottom) / 2;
      return { left: q.left, right: q.right, top: mid - lh / 2, bottom: mid + lh / 2 };
    };
    const partsOf = (c, rc) => {
      const inline = getComputedStyle(c).display === 'inline';
      return [...c.getClientRects()].map((q) => (inline ? inlineBox(c, q) : q)).map((q) => ({
        left: Math.max(q.left, rc.left), top: Math.max(q.top, rc.top),
        right: Math.min(q.right, rc.right), bottom: Math.min(q.bottom, rc.bottom) }))
        .filter((q) => q.right - q.left > 2 && q.bottom - q.top > 2);
    };
    const meet = (a, b) => Math.min(a.right, b.right) - Math.max(a.left, b.left) > 2
      && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 2;
    const boxes = ctl.map((e) => [e, seenRect(e)]).filter(([, r]) => r.width > 2 && r.height > 2
                                                         && r.width * r.height > 0.5 * r.whole)
      .map(([e, r]) => [e, r, partsOf(e, r)]);
    for (let i = 0; i < boxes.length; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        const [a, , pa] = boxes[i], [b, , pb] = boxes[j];
        if (a.contains(b) || b.contains(a) || coverOf(a, b) || coverOf(b, a)) { continue; }
        const la = a.closest('label');
        if (la && la === b.closest('label')) { continue; }
        let ra = null, rb = null;
        for (const q of pa) { rb = pb.find((r) => meet(q, r)) || null; if (rb) { ra = q; break; } }
        if (!ra) { continue; }
        const w = Math.min(ra.right, rb.right) - Math.max(ra.left, rb.left);
        const h = Math.min(ra.bottom, rb.bottom) - Math.max(ra.top, rb.top);
        // Where they meet, an open drawer holding one is drawn over the other: no overlap.
        const x = Math.max(ra.left, rb.left) + w / 2, y = Math.max(ra.top, rb.top) + h / 2;
        if (drawnOver(a, b, x, y) || drawnOver(b, a, x, y)) { continue; }
        out.overlap.push(`${named(a)} and ${named(b)} by ${Math.round(w)} x ${Math.round(h)} px`);
      }
    }
    // overlap, words over a control (the review of LR1: under doubled type at 1280 x 720 the
    // header's brand was drawn over the area switch, and no rule judged words, nor the shell's
    // header): a line of words drawn over a control's part in view, anywhere in the page drawn
    // (the header, the area switch, the chips and the page shown alike), by geometry, since words
    // that take no pointer (the brand's) are never what a hit test returns. A control's own words
    // and a control's under an open layer (a drawer, a toast: `underLayer`) aside; words of
    // another control are the pairs' above.
    // A text's line cut by its own box first (a chip's words cut to an ellipsis lie, laid out, under
    // the ⓘ after them; what its box hides is not drawn).
    const ownPart = (el, q) => {
      const st = getComputedStyle(el);
      let L = q.left, T = q.top, R = q.right, B = q.bottom;
      if (st.overflowX !== 'visible' || st.overflowY !== 'visible') {
        const p = padOf(el);
        if (st.overflowX !== 'visible') { L = Math.max(L, p.left); R = Math.min(R, p.right); }
        if (st.overflowY !== 'visible') { T = Math.max(T, p.top); B = Math.min(B, p.bottom); }
      }
      return { left: L, top: T, right: Math.max(L, R), bottom: Math.max(T, B) };
    };
    const allCtl = [...document.body.querySelectorAll(INTERACTIVE)].filter((e) => !e.closest(SKIP) && visible(e)
      && rendered(e) && !underLayer(e));
    const allText = textNodes(document.body).filter((x) => !x.el.closest(INTERACTIVE) && rendered(x.el));
    for (const c of allCtl) {
      const rc = seenRect(c);
      if (rc.width <= 2 || rc.height <= 2) { continue; }
      const parts = partsOf(c, rc);
      for (const x of allText) {
        if (c.contains(x.node) || coverOf(c, x.el)) { continue; }
        let part = null;
        const over = x.rects.map((q) => viewPart(x.el, ownPart(x.el, inlineBox(x.el, q)))).find((q) => {
          part = parts.find((b) => meet(q, b)) || null;
          if (!part) { return false; }
          // Where they meet, a layer holding the control and not the words (an open drawer, its own
          // opaque surface) is drawn over the words: they lie under it, not over the control (the
          // recheck of LR1: the page's words under the Diagnosis Load drawer read as drawn over its
          // select and links), as the pairs of controls above. Only such a layer (`drawnOver`): the
          // brand over or under a chip in the header's positioned chips box is an overlap.
          const mx = (Math.max(q.left, part.left) + Math.min(q.right, part.right)) / 2;
          const my = (Math.max(q.top, part.top) + Math.min(q.bottom, part.bottom)) / 2;
          if (drawnOver(c, x.el, mx, my)) { part = null; return false; }
          return true; });
        if (over) {
          const w = Math.min(over.right, part.right) - Math.max(over.left, part.left);
          const h = Math.min(over.bottom, part.bottom) - Math.max(over.top, part.top);
          out.overlap.push(`words "${clip(x.t, 30)}" (${named(x.el)}) drawn over ${named(c)} "${clip(c.innerText || c.value
            || c.getAttribute('aria-label') || '', 24)}" by ${Math.round(w)} x ${Math.round(h)} px`);
          break;
        }
      }
    }
    // clipped: cut by an ancestor that hides overflow, before any scroll region (what a scroll
    // region holds beyond its box is scrolled out of view, not cut). A box cut is cut whatever its
    // own ``text-overflow`` (the review of LR1: a combobox's ellipsis, its own words', exempted a
    // select cut in half by its panel); the ellipsis allowance is the text lines' (below), where
    // the whole words are the element's title.
    for (const e of ctl) {
      const r = e.getBoundingClientRect();
      if (r.width <= 2 || r.height <= 2) { continue; }
      for (let a = e.parentElement; a && a !== document.documentElement; a = a.parentElement) {
        const s = getComputedStyle(a);
        if (s.display === 'contents') { continue; }
        if (s.position === 'fixed' || /(auto|scroll)/.test(s.overflowX + ' ' + s.overflowY)) { break; }
        if (!/(hidden|clip)/.test(s.overflowX + ' ' + s.overflowY)) { continue; }
        const q = a.getBoundingClientRect();
        const cut = (/(hidden|clip)/.test(s.overflowX) && (r.left < q.left - 1 || r.right > q.right + 1))
          || (/(hidden|clip)/.test(s.overflowY) && (r.top < q.top - 1 || r.bottom > q.bottom + 1));
        if (cut) { out.clipped.push(`${named(e)} cut by ${named(a)}`); break; }
      }
    }
    // centred
    const rows = new Set();
    for (const c of fieldsAndButtons) {
      const q = c.getBoundingClientRect();
      for (let a = c.parentElement; a && a !== scope; a = a.parentElement) {
        const s = getComputedStyle(a), ar = a.getBoundingClientRect();
        if ((s.display.includes('flex') && s.flexDirection.startsWith('row')) || s.display.includes('grid')) {
          // A grid's row is its row track: of a grid of several rows, the tracks the control's box
          // spans (Models' foot stacks its details, Load, Load's reason and its note in four
          // tracks at 390 px: Load stood near the foot's middle in a track of its own height).
          let top = ar.top, bottom = ar.bottom;
          const tracks = s.display.includes('grid')
            ? s.gridTemplateRows.split(' ').map(parseFloat).filter((n) => !isNaN(n)) : [];
          if (tracks.length > 1) {
            let y = ar.top + parseFloat(s.borderTopWidth) + parseFloat(s.paddingTop), first = null, last = null;
            for (const t of tracks) {
              if (y + t > q.top + 0.5 && y < q.bottom - 0.5) { first = first === null ? y : first; last = y + t; }
              y += t + (parseFloat(s.rowGap) || 0);
            }
            if (first !== null) { top = first; bottom = last; }
          }
          const h = bottom - top;
          if (h > 2.5 * q.height && q.top - top >= q.height / 2
              && Math.abs((q.top + q.bottom) / 2 - (top + bottom) / 2) < 0.2 * h && !rows.has(a)) {
            rows.add(a);
            out.centred.push(`${named(c)} in ${named(a)} (${Math.round(h)} px tall)`);
          }
          break;
        }
        if (ar.height > 1.2 * q.height) { break; }
      }
    }
    // orphan
    const groups = new Set([...scope.querySelectorAll('input[type=radio], input[type=checkbox]')]
      .filter((i) => visible(i.closest('label') || i)).map((i) => (i.closest('label') || i).parentElement));
    for (const g of groups) {
      const items = [...g.children].filter((c) => visible(c) && c.querySelector('input[type=radio], input[type=checkbox]'));
      if (items.length < 2) { continue; }
      const lines = {};
      for (const it of items) { const k = Math.round(it.getBoundingClientRect().top / 6); lines[k] = (lines[k] || 0) + 1; }
      const counts = Object.keys(lines).sort((a, b) => a - b).map((k) => lines[k]);
      if (counts.length > 1 && counts[counts.length - 1] === 1 && counts[0] > 1) {
        out.orphan.push(`${named(g.closest('.block[id]') || g)}: ${counts.join(' + ')} options a line`);
      }
    }
    // split
    for (const g of scope.querySelectorAll('.shep-grp')) {
      const parts = [...g.querySelectorAll('input:not([type=radio]):not([type=checkbox]), textarea, button, .wrap:has(> .wrap-inner)')]
        .filter((c) => visible(c) && !c.matches('.shep-i, .shep-copy, .shep-link') && !c.closest('.wrap:has(> .wrap-inner) input') )
        .map((c) => c.getBoundingClientRect());
      if (parts.length > 1 && Math.max(...parts.map((r) => r.top)) >= Math.min(...parts.map((r) => r.bottom))) {
        out.split.push(`${named(g)} on ${new Set(parts.map((r) => Math.round(r.top / 8))).size} lines`);
      }
    }
    // edge
    const EDGE = 'h2, h3, p, .shep-reason, .shep-nb, .shep-empty, span[data-testid="block-info"], '
      + 'input[type=text], input[type=number], textarea, .wrap:has(> .wrap-inner)';
    const HANG = 'li, td, th, dd, dt, .shep-nb-text, .shep-nb-next, .shep-nb-steps, .shep-nb-more, '
      + '.shep-kv, table, .shep-seg, [role=tablist], .shep-bubble, .shep-panel-hd .shep-panel-right';
    for (const p of panels) {
      const head = p.querySelector('.shep-panel-hd h2, .shep-panel-hd h3, h2');
      if (!head || !visible(head)) { continue; }
      const pr = p.getBoundingClientRect(), edge = startOf(head);
      const em = parseFloat(getComputedStyle(head).fontSize) * 2;
      // A text by where its drawn words start, and none whose one line its placement at its end
      // or centre moved off its left edge (the external review of ffb1483, UI-SW-ER3 C:
      // Diagnosis' "Operator controls only", aligned right under the buttons it explains, was
      // read by its paragraph's left edge, 14 px off the title's); a box by its border, unless
      // its own words are centred.
      const off = [...p.querySelectorAll(EDGE)].filter((e) => visible(e) && !e.closest(HANG) && !e.closest(SKIP))
        .filter((e) => (e.matches('input, textarea, .wrap') ? getComputedStyle(e).textAlign !== 'center'
                                                             : !movedOff(e)))
        .map((e) => [e, startOf(e)])
        .filter(([, x]) => x < pr.left + 0.4 * pr.width)
        .map(([e, x]) => [e, Math.round(x - edge)])
        .filter(([, dx]) => Math.abs(dx) > ON_EDGE && Math.abs(dx) <= em);
      for (const [e, dx] of off.slice(0, 6)) { out.edge.push(`${named(e)} ${dx > 0 ? '+' : ''}${dx} px off ${named(head)}`); }
    }
    // empty
    for (const p of panels) {
      const said = textNodes(p).some((x) => !x.el.closest('.shep-panel-hd') && /[\p{L}\p{N}]/u.test(x.t));
      const acts = [...p.querySelectorAll(INTERACTIVE)].some((e) => !e.closest(SKIP) && visible(e));
      if (!said && !acts) { out.empty.push(named(p)); }
    }
    // help texts drawn on the page
    const helps = [...document.querySelectorAll('#shep-help-texts [id^="shep-help-text-"]')]
      .map((h) => clip(h.textContent, 40)).filter((h) => h.length >= 20);
    for (const x of textNodes(document.body)) {
      const t = clip(x.t, 40);
      if (t.length >= 20 && helps.some((h) => h.startsWith(t) || t.startsWith(h))) { out.help.push(`${named(x.el)} "${t}"`); }
    }
    // notices
    for (const e of document.querySelectorAll('[data-notice], [data-notice-also]')) {
      if (!visible(e)) { continue; }
      for (const key of `${e.getAttribute('data-notice') || ''} ${e.getAttribute('data-notice-also') || ''}`.split(/\s+/)) {
        if (key) { out.notices[key] = (out.notices[key] || 0) + 1; }
      }
    }
    // reasons (R-WHY's one source per cause, the owner's D6 of 2026-11-24): each cause's whole
    // reason drawn on this screen, how often. A notice by its key (as ``notices``); D8's refusal
    // by the header chip that carries it (``data-reason="d8"``) and every block of the page that
    // says the chip's condition in D8's own short words (`chips.D8_SHORT`).
    Object.assign(out.reasons, out.notices);
    const d8 = [...document.querySelectorAll('[data-reason="d8"]')].find((c) => visible(c));
    const d8words = d8 ? D8_WORDS.find((w) => (d8.textContent || '').toLowerCase().includes(w.toLowerCase())) : null;
    // The innermost blocks of the page whose words hold `re` (a block holding another that does
    // is not counted again).
    const saying = (test) => {
      const found = [...new Set(texts.map((x) => blockOf(x.el)))].filter((blk) => blk && scope.contains(blk)
        && !blk.closest('[data-reason]') && test(blk.innerText || ''));
      return found.filter((blk) => !found.some((o) => o !== blk && blk.contains(o)));
    };
    if (d8words) {
      out.reasons.d8 = 1 + saying((t) => t.toLowerCase().includes(d8words.toLowerCase())).length;
    }
    // pointer: words that point at a reason elsewhere ("see above", "see below", "the reason is
    // with", "(see Data)"): the place pointed at may have scrolled away or be in another region
    // (R-WHY).
    for (const blk of saying((t) => POINTER.test(t))) {
      out.pointer.push(`${named(blk)} "${clip((blk.innerText.match(POINTER) || [''])[0], 30)}" in "${clip(blk.innerText, 60)}"`);
    }
    // the research tabs
    const list = document.querySelector('#shep-research-nav > .tab-wrapper > .tab-container');
    if (list && drawn(list)) {
      const kids = [...list.children].filter((k) => drawn(k));
      const tabs = kids.filter((k) => k.getAttribute('role') === 'tab');
      const lines = [], seps = [];
      let lastTop = null;
      for (const t of tabs) {
        const top = Math.round(t.offsetTop / 4), first = lastTop === null || top !== lastTop;
        if (first) { lines.push([]); }
        lines[lines.length - 1].push(t.getAttribute('data-tab-id'));
        const before = getComputedStyle(t, '::before');
        if (before.content !== 'none' && before.content !== 'normal' && before.display !== 'none'
            && parseFloat(before.width) > 0) { seps.push({ tab: t.getAttribute('data-tab-id'), lineStart: first }); }
        lastTop = top;
      }
      out.tabs = { lines, seps, others: kids.filter((k) => k.getAttribute('role') !== 'tab').map(named),
                   focusable: [...list.querySelectorAll('[tabindex]:not([role=tab])')].map(named) };
    }
    seeAll(scope, panels, texts, ctl, regionOf, panelOf, out);
    return out;
  };
  /* **What the after screenshots saw** (the sweep's L7: SW-LK1..10; `layout_problems`' in-view,
     scroll-cue, clipped text, wrap-end, disabled-reason, token-break, sep-end, row-top and
     row-height), each a relation to what is drawn, never a pixel figure of one screen:
     - inview: a control or a text line drawn past the window's bottom or right edge that no
       scroll region in view holds (`layout_problems` holds it at every window: side by side a
       page's task fits or one region scrolls inside, never the page); stacked, the page flows
       and the document scrolls down to what is under the window, never sideways;
     - cue: a scroll region (the page's own tab item included, never the document) whose drawn
       content runs past its edge, below it with no scroll cue (the shared R-73 cue: a mask drawn
       while more is below, or R-CUE's edge cue, an inset shadow drawn at its foot where the edge
       falls in a gap, each read as drawn, never by the layout pass's marks), or with a fade that lies over no
       line of text it fades out (a gap, a box's border, a graphic's blank, a line whose foot
       lies in the fade's upper half, left whole, or one cut by the edge with less than half its
       height above it, a sliver: R-CUE, the owner's D4 of 2026-11-24), sideways
       with no sideways cue (a mask, an inset shadow or a shade); what runs past a nested region is that region's own;
     - fadeCover (LR-S2 §3; checkpoint A's question 10, (b), 2026-12-09): at a region's top
       state its fade over a control of its own or a field's label or note (a title alone under
       the fade is allowed: D4 withdrawn for titles, the old edgeHead retired);
     - clipped (text): a text line cut by an ancestor that hides its overflow in that axis (no
       scroll region of that axis between them), a cut to an ellipsis included unless the whole
       words are its ``title``;
     - wrapEnd: in a bar (`.shep-bar`), a later line of groups that does not start on the bar's
       start edge (a group pushed to the end leaves the start empty);
     - disabled: a disabled button drawn with no shared reason (a reason line ``shep-reason``, a
       relation ``data-notice-rel``, its bar's note ``shep-bar-note``) in its group or bar, on its
       line or just under it (within its own height), unless it is no primary action and its
       region draws the notice or a relation; words a page drew there in a form of its own are
       named as such (C11: a disabled control is said one way on every page);
     - token: a literal token (``code``, ``shep-mono``, a fingerprint, ``shep-full``) whose line
       ends at a hyphen inside a word (it reads hyphenated), or that breaks a word that fits its
       box on a line of its own (a flag cut in two);
     - sepEnd: a separator (" · ") that ends a line, its next fact on the next line;
     - chain: a fact of a " · " chain (the words between two separators) drawn over two lines
       though it fits its block on a line of its own;
     - rowTop: two labelled fields side by side in one row of fields (their nearest shared box
       a row; each the one labelled field of its branch) whose labels do not share a top line
       (a quarter of the label's height apart or more);
     - rowCtl (R-ALIGN): the same pairs, each label on one line, whose first controls' tops are
       more than 2 px apart (a note between one field's label and its control); bottoms are never
       compared, so a note after a control or a taller control passes;
     - rowHeight: a table row inside a sideways scroll box whose height is set by a cell out of
       the box's view (its words over one and a half times as tall as every cell in view, the
       row at least that tall);
     - sideways: a region whose drawn content runs past its right edge (it scrolls sideways),
       masked or not. */
  const seeAll = (scope, panels, allTexts, allCtl, regionOf, panelOf, out) => {
    // A closed disclosure's body is laid out (a geometry query lays it out) but not drawn.
    const folded = (e) => { const d = e.closest('details:not([open])'), s = e.closest('summary');
      return !!d && !(s && s.parentElement === d); };
    const texts = allTexts.filter((x) => !folded(x.el)), ctl = allCtl.filter((c) => !folded(c));
    const flow = (e, axis) => getComputedStyle(e)[axis === 'y' ? 'overflowY' : 'overflowX'];
    const scrolls = (e, axis) => /(auto|scroll)/.test(flow(e, axis));
    const hides = (e, axis) => /(hidden|clip)/.test(flow(e, axis));
    // An element's padding box: where its overflow is cut or scrolled.
    const pad = (e) => { const r = e.getBoundingClientRect(), left = r.left + e.clientLeft, top = r.top + e.clientTop;
      return { left, top, right: left + e.clientWidth, bottom: top + e.clientHeight }; };
    const masked = (e) => maskAt(e, 'bottom');
    const say = (e) => clip((e.innerText || e.getAttribute('aria-label') || e.value || e.getAttribute('placeholder')
      || e.id || '').trim(), 30);
    // A box drawn as no box (``display: contents``: Gradio's blocks and forms around a field)
    // clips nothing and scrolls nothing.
    const boxed = (e) => getComputedStyle(e).display !== 'contents';
    // Words hidden on purpose and kept for a screen reader (a 1 px box that clips them, or a
    // ``clip`` rectangle: the icon Copy's label): never drawn, so never cut.
    const quiet = new Map();
    const unseen = (e) => {
      if (quiet.has(e)) { return quiet.get(e); }
      const s = getComputedStyle(e), r = e.getBoundingClientRect();
      const found = (s.display !== 'contents'
          && ((s.clip !== 'auto' && s.clip !== '' && s.position === 'absolute')
              || (/(hidden|clip)/.test(s.overflowX + s.overflowY) && (r.width <= 1 || r.height <= 1))))
        || (!!e.parentElement && e.parentElement !== document.body && unseen(e.parentElement));
      quiet.set(e, found);
      return found;
    };
    // The lines of text a page draws (each line box of its words, and a field's value or
    // placeholder line: its content box), with the element each belongs to (R-CUE).
    const valueLine = (c) => {
      if (!c.matches('input:not([type=checkbox]):not([type=radio]):not([type=range]):not([type=file]), textarea, select')
          || !(c.value || c.placeholder)) { return null; }
      const r = c.getBoundingClientRect(), s = getComputedStyle(c);
      const above = parseFloat(s.paddingTop) + parseFloat(s.borderTopWidth), under = parseFloat(s.paddingBottom) + parseFloat(s.borderBottomWidth);
      return { left: r.left, right: r.right, width: r.width, top: r.top + above, bottom: r.bottom - under, height: r.height - above - under };
    };
    const lines = [...texts.flatMap((x) => x.rects.map((r) => ({ el: x.el, r, t: x.t, text: true }))),
                   ...ctl.map((c) => ({ el: c, r: valueLine(c), t: say(c) })).filter((it) => it.r)]
      .filter((it) => it.r.width > 0.5 && it.r.height > 0.5 && !unseen(it.el));
    // Where a line's ink starts (LR1d, `sliver`): a text line's box is its font's ascent over the
    // baseline, so its glyphs' tops lie the font's ascent less its text's own ascent below the
    // box's top (canvas `measureText` in the element's font); a field's value line by its box.
    const inkTop = (it) => {
      if (!it.text) { return it.r.top; }
      const st = getComputedStyle(it.el);
      const c = (inkTop.c || (inkTop.c = document.createElement('canvas'))).getContext('2d');
      c.font = `${st.fontStyle} ${st.fontWeight} ${st.fontSize} ${st.fontFamily}`;
      const m = c.measureText(it.t);
      const gap = (m.fontBoundingBoxAscent || 0) - (m.actualBoundingBoxAscent || 0);
      return it.r.top + Math.max(0, gap);
    };
    // The edge cue where a region's edge falls in a gap (R-CUE), as drawn (LR1b, LR-E2): an inset
    // shadow at the region's foot (a negative vertical offset) in a colour that shows, read from
    // its computed box-shadow, never from the mark the layout pass sets (the pass may set its mark
    // and draw nothing, or draw a cue its mark does not say).
    const edgeCue = (e) => insetAt(e, 'bottom');
    // A field's own words: its label and its note (Gradio's ``info=`` line), which no cue covers.
    const OWN_WORDS = '[data-testid="block-info"], .info-text';
    // What a page draws, each line of text and each control, with the element it belongs to.
    const items = [...texts.flatMap((x) => x.rects.map((r) => ({ el: x.el, r, t: x.t }))),
                   ...ctl.map((c) => ({ el: c, r: c.getBoundingClientRect(), t: say(c) }))]
      .filter((it) => it.r.width > 0.5 && it.r.height > 0.5 && !unseen(it.el));
    // How far past an edge, downwards, a line or a control runs before something of it is cut:
    // a quarter of its own height (a line's box holds its half-leading, a ⓘ's box its target's
    // room round the drawn mark); sideways a glyph run ends at its last glyph, so 1 px.
    const past = (r) => Math.max(1, 0.25 * r.height);
    // The scroll region of an axis an element is in (itself, when it is one), below the document.
    const nearest = new Map();
    const scroller = (e, axis) => {
      const cache = nearest.get(e) || {};
      if (axis in cache) { return cache[axis]; }
      let found = null;
      // One that scrolls in that axis now: a box whose overflow style scrolls but whose content
      // fits it (a Gradio block of radios, overflow auto) cuts nothing, and naming it hid the
      // cut its real region made (the sweep's L7 check, C4: Fine-tune's Device radios under the
      // form's edge were judged by their own block's).
      const over = (a) => (axis === 'y' ? a.scrollHeight > a.clientHeight + 1 : a.scrollWidth > a.clientWidth + 1);
      for (let a = e; a && a !== document.body && a !== document.documentElement; a = a.parentElement) {
        if (scrolls(a, axis) && boxed(a) && over(a)) { found = a; break; }
      }
      cache[axis] = found; nearest.set(e, cache);
      return found;
    };
    // Under an open layer (a drawer: a box drawn absolute or fixed, no control, that does not
    // hold it) where its middle is drawn: not seen at this stop, so no word or control of its is
    // judged there (a ⓘ's cover over its disabled button is no layer).
    const layered = (e) => {
      const r = e.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
      if (r.width < 1 || r.height < 1 || x < 0 || y < 0 || x > innerWidth || y > innerHeight) { return false; }
      const t = document.elementFromPoint(x, y);
      if (!t || e.contains(t) || t.contains(e) || t.closest('.shep-i-cover')) { return false; }
      for (let p = t; p && p !== document.body; p = p.parentElement) {
        if (p.contains(e)) { return false; }
        if (/^(absolute|fixed)$/.test(getComputedStyle(p).position) && !p.matches(INTERACTIVE)) { return true; }
      }
      return false;
    };
    // inview: what lies under the window's bottom is the document's to reach where the document
    // itself scrolls there (`docScrolls`: its viewport lets it, and its content runs past the
    // window), read from the browser (LR1b, LR-E2), never from the arrangement the layout pass
    // marks. What lies past the right edge is the document's to reach likewise where it scrolls
    // sideways (the page's sideways scroll is the gate's ``page-sideways``, said once for the
    // page). Held at every window (the review of LR1: below the floor's constants it was dropped
    // on the old reasoning that "the document scrolls there", while a finding under the window
    // only ever arises where it does not). Side by side the document never scrolls (the ``floor``
    // rule's at-floor branch holds that).
    const outs = new Set(), se = document.scrollingElement;
    const pageScrolls = docScrolls('y'), pageScrollsX = docScrolls('x');
    const reachedDown = (a) => {
      if (pageScrolls) { return true; }
      for (let b = a.parentElement; b && b !== document.body; b = b.parentElement) {
        if (scrolls(b, 'y') && boxed(b) && b.getBoundingClientRect().bottom <= innerHeight + 1) { return true; }
      }
      return false;
    };
    // Cut sideways on its way to the document by a box that hides its overflow and does not
    // scroll: the document's own sideways scroll never brings it into view.
    const cutX = (e, r) => {
      for (let a = e.parentElement; a && a !== document.body && a !== document.documentElement; a = a.parentElement) {
        const ox = getComputedStyle(a).overflowX;
        if (/(auto|scroll)/.test(ox)) { return false; }
        if (/(hidden|clip)/.test(ox) && a.getBoundingClientRect().right < r.right - 1) { return true; }
      }
      return false;
    };
    for (const it of items) {
      const outY = it.r.bottom > innerHeight + past(it.r) && !pageScrolls;
      const outX = it.r.right > innerWidth + 1 && !(pageScrollsX && !cutX(it.el, it.r));
      if ((!outY && !outX) || outs.has(it.el)) { continue; }
      let reach = false;
      for (let a = it.el; a && a !== document.body && a !== document.documentElement; a = a.parentElement) {
        if (((outY && scrolls(a, 'y')) || (outX && scrolls(a, 'x'))) && boxed(a)) {
          const q = a.getBoundingClientRect();
          // A sideways frame under the window is reached as a reader reaches it: the scroll that
          // brings it into view (the document's own, or a region's in view), then its own (LR1's
          // pass condition: the Results table stacked under the window at zoom 200 %, doubled type
          // and DejaVu Sans' portrait windows was called out of reach).
          if ((q.bottom <= innerHeight + 1 || (outX && !outY && reachedDown(a)))
              && (q.right <= innerWidth + 1 || (pageScrollsX && !cutX(a, q)))) {
            reach = true; break;
          }
        }
      }
      if (reach) { continue; }
      outs.add(it.el);
      if (outs.size <= 8) {
        out.inview.push(`${named(it.el)} "${clip(it.t, 30)}" drawn ${outY ? Math.round(it.r.bottom - innerHeight) + ' px under the window' : Math.round(it.r.right - innerWidth) + ' px right of the window'}, in no scroll region in view`);
      }
    }
    if (outs.size > 8) { out.inview.push(`and ${outs.size - 8} more out of view`); }
    // cue
    const boxes = [scope, ...scope.querySelectorAll('*')].filter((e) => drawn(e) && visible(e)
      && !e.matches('textarea, select, input') && !e.closest('#shep-help-bubble, ul.option-list, #shep-help-texts'));
    for (const g of boxes) {
      const sy = scrolls(g, 'y') && g.scrollHeight > g.clientHeight + 1;
      const sx = scrolls(g, 'x') && g.scrollWidth > g.clientWidth + 1;
      if (!sy && !sx) { continue; }
      const box = pad(g), mine = items.filter((it) => g.contains(it.el));
      const below = sy ? mine.filter((it) => scroller(it.el, 'y') === g && it.r.bottom > box.bottom + past(it.r))
        .sort((a, b) => a.r.top - b.r.top) : [];
      // sliver (LR1d; BACKLOG 101; R-CUE: "no sliver of a line is drawn under either cue"): a
      // line of the region's own (its words, or a field's value line) that its edge cuts while
      // less than half of it shows above the edge and some of its ink does (where its glyphs'
      // tops are, from its font's metrics: `inkTop`), judged by this geometry under the fade, the
      // edge cue or none alike. The edge cue no longer exempts the region from it (it did,
      // browser.py:1101-1102 at c52db25: a crisp sliver over the edge cue was accepted outright).
      // Read at the region's top state only (scrolled 1 px or less; checkpoint A's question 2, the
      // owner's (a) of 2026-12-09: a part of a line an ordinary scroll reveals is allowed, as the
      // shared cut is the top state's alone); a focused control covered in any scroll state stays
      // `focus-sticky`'s and `focus-covered`'s.
      if (sy && g.scrollTop <= 1) {
        const cueName = edgeCue(g) ? 'the edge cue' : masked(g) ? 'the fade' : 'no cue';
        const cut = new Set();
        for (const it of lines) {
          if (!g.contains(it.el) || scroller(it.el, 'y') !== g || cut.has(it.el)) { continue; }
          const r = it.r;
          if (!(r.top < box.bottom - 0.5 && r.bottom > box.bottom + 0.5) || box.bottom - r.top >= r.height / 2) { continue; }
          const ink = inkTop(it);
          if (ink >= box.bottom - 0.5) { continue; }
          cut.add(it.el);
          out.sliver.push(`${named(g)} cuts "${clip(it.t, 30)}" (${named(it.el)}) at its edge under ${cueName}: `
            + `${Math.round(box.bottom - r.top)} of its ${Math.round(r.height)} px above the edge, `
            + `${Math.round(box.bottom - ink)} px of its ink`);
        }
      }
      if (sy && below.length && edgeCue(g)) {
        // R-CUE's gap case: the region's foot draws the one content-independent edge cue (the
        // cue rule's; a sliver under it is `sliver`'s, above).
      } else if (sy && !masked(g)) {
        if (below.length) {
          out.cue.push(`${named(g)} holds ${Math.round(Math.max(...below.map((it) => it.r.bottom)) - box.bottom)} px `
            + `of content under its edge with no scroll cue (first: "${clip(below[0].t, 30)}")`);
        }
      } else if (below.length) {
        // A cue is seen only where it fades a text line (R-CUE, the owner's D4 of 2026-11-24; the
        // sweep's L7 check, C1, before it): the fade (its length read from the region's own mask)
        // over a gap between fields, a box's lower border or a graphic's blank reads as nothing,
        // the next field under the edge unseen. A line of words or a field's value line drawn in
        // the fade by a quarter of its own height or more, and shown above the edge by half of it
        // (its words read, not a sliver of their tops), shows it, where the fade draws it out:
        // its foot in the fade's lower half or under the edge (LOOK5 of the L8 sweep, L8-2 and
        // L8-4: a 32 px fade whose top 10 px met a title 22 px over the edge left the title whole
        // and faded only blank, Settings' torch.compile and Test's last rows hidden under it; the
        // L8 close's final check, F3: at first use at 1366 x 768 Data locations' 28 px fade lay
        // over the top 6 px of "Create suggested folder", the region read as ended).
        const m = /calc\(100% - ([\d.]+)px\)/.exec(String(getComputedStyle(g).maskImage || getComputedStyle(g).webkitMaskImage));
        const fade = m ? parseFloat(m[1]) : 0, top = box.bottom - fade;
        const into = (r) => Math.min(r.bottom, box.bottom) - Math.max(r.top, top);
        const shown = (r) => r.top <= box.bottom - Math.max(1, r.height / 2);
        const inFade = lines.filter((it) => g.contains(it.el) && scroller(it.el, 'y') === g && into(it.r) >= past(it.r));
        const seen = inFade.some((it) => shown(it.r) && it.r.bottom >= box.bottom - fade / 2);
        if (fade > 0 && !seen) {
          const last = inFade.reduce((a, b) => (!a || b.r.bottom > a.r.bottom ? b : a), null);
          const why = !last ? '' : shown(last.r)
            ? ` it fades out (its last line ends ${Math.round(box.bottom - last.r.bottom)} px over the edge, in the `
              + `fade's upper half)`
            : ` it fades out (its last line, "${clip(last.t, 30)}", shows ${Math.round(box.bottom - last.r.top)} of its `
              + `${Math.round(last.r.height)} px above the edge)`;
          out.cue.push(`${named(g)} fades its last ${Math.round(fade)} px over no line of text${why}: what lies `
            + `under its edge starts ${Math.round(below[0].r.top - box.bottom)} px below it, no cue seen `
            + `(first: "${clip(below[0].t, 30)}")`);
        }
      }
      // fadeCover (LR-S2 §3: the cue never covers text in use, an operable area or the focus;
      // checkpoint A's question 10, the owner's (b) of 2026-12-09, D4 withdrawn for titles): at a
      // region's top state (scrolled 1 px or less), its fade lies over a control of its own scroll
      // or a field's own words (its label, its note), which it would dim. A heading or any other
      // line of words under the fade is the fade's purpose, a title alone at the edge included (it
      // was `edgeHead`, a region ending at a lone title, D4). Scrolled, content passes the edge
      // under the fade; the focused control's cover is `focus-sticky`'s and `focus-covered`'s.
      if (sy && g.scrollTop <= 1 && masked(g)) {
        const m = /calc\(100% - ([\d.]+)px\)/.exec(String(getComputedStyle(g).maskImage || getComputedStyle(g).webkitMaskImage));
        const fade = m ? parseFloat(m[1]) : 0, from = box.bottom - fade;
        const into = (q) => q.width >= 1 && q.height >= 1 && q.bottom > from + 0.5 && q.top < box.bottom - 0.5;
        const under = fade <= 0 ? [] : [
          ...ctl.filter((c) => g.contains(c) && scroller(c, 'y') === g && !unseen(c) && into(c.getBoundingClientRect()))
            .map((c) => ({ el: c, t: say(c), what: 'control' })),
          ...texts.filter((x) => g.contains(x.el) && scroller(x.el, 'y') === g && x.el.closest(OWN_WORDS)
            && x.rects.some(into)).map((x) => ({ el: x.el, t: x.t, what: 'field\'s words' }))];
        if (under.length) {
          out.fadeCover.push(`${named(g)} fades its last ${Math.round(fade)} px at its top over a ${under[0].what} `
            + `it may not cover: "${clip(under[0].t, 30)}" (${named(under[0].el)})`
            + `${under.length > 1 ? `, and ${under.length - 1} more` : ''}`);
        }
      }
      // Sideways (LR1c, the skill's §2 sideways frame: "an edge cue on each side shows where more
      // lies"): a cue on the side where more lies, as drawn (`cueX`), else the content past that
      // edge is found.
      if (sx && !cueX(g)) {
        const right = mine.filter((it) => scroller(it.el, 'x') === g && it.r.right > box.right + 1)
          .sort((a, b) => a.r.left - b.r.left);
        if (right.length) {
          out.cue.push(`${named(g)} holds ${Math.round(Math.max(...right.map((it) => it.r.right)) - box.right)} px `
            + `of content past its right edge with no sideways cue (cut: "${clip(right[0].t, 30)}")`);
        }
      }
      // Its contrast where the cue is a shade (the review of LR1; BACKLOG 100 (b)'s question,
      // "whether that shade is enough"): reported under 3:1 (WCAG 1.4.11's figure), visual review.
      if (sx && cueX(g) === 'shade') {
        const side = g.scrollLeft < g.scrollWidth - g.clientWidth - 1 ? 'right' : 'left', sh = shadeOf(g, side);
        if (sh && sh.ratio < 3) {
          out.cueContrast.push(`${named(g)}'s sideways cue, a shade on its ${side} side, is ${sh.ratio}:1 against `
            + 'the frame at its darkest (under 3:1)');
        }
      }
    }
    // sideways: the skill's §2 sideways frame, restated as a relation (LR1c): no longer "a region
    // scrolls sideways at all" (a frame with its cue, keyboard and the row's identity is the
    // design's), but its conditions, read in `relations` (the row's identity at the frame's far
    // end, no frame nested in a frame of its axis) and by the walk's own keys (`SCROLL_WALK_JS`).
    // clipped text
    const cutAt = new Set();
    for (const x of texts) {
      if (unseen(x.el)) { continue; }
      for (const r of x.rects) {
        let doneX = false, doneY = false, cut = null;
        for (let a = x.el; a && a !== document.body && a !== document.documentElement; a = a.parentElement) {
          const s = getComputedStyle(a);
          if (s.display === 'contents') { continue; }
          const q = pad(a);
          if (!doneX && hides(a, 'x') && (r.left < q.left - 1 || r.right > q.right + 1)) { cut = [a, 'x', Math.max(q.left - r.left, r.right - q.right)]; break; }
          if (!doneY && hides(a, 'y') && (r.top < q.top - past(r) || r.bottom > q.bottom + past(r))) { cut = [a, 'y', Math.max(q.top - r.top, r.bottom - q.bottom)]; break; }
          doneX = doneX || scrolls(a, 'x'); doneY = doneY || scrolls(a, 'y');
          if ((doneX && doneY) || s.position === 'fixed') { break; }
        }
        if (!cut || cutAt.has(x.node)) { continue; }
        const [a, axis, by] = cut;
        // An ellipsis says the words go on; its whole words are then the element's title.
        if (axis === 'x' && getComputedStyle(a).textOverflow === 'ellipsis') {
          const titled = x.el.closest('[title]');
          if (titled && clip(titled.getAttribute('title') || '', 400).includes(clip(x.t, 200))) { continue; }
        }
        cutAt.add(x.node);
        out.clipped.push(`text "${clip(x.t, 30)}" (${named(x.el)}) cut by ${named(a)} by ${Math.round(by)} px `
          + `${axis === 'x' ? 'sideways' : 'at its foot'}`);
      }
    }
    // wrapEnd
    const flexItems = (box) => {
      const found = [];
      for (const k of box.children) {
        const s = getComputedStyle(k);
        if (s.display === 'contents') { found.push(...flexItems(k)); continue; }
        if (s.display === 'none' || /^(absolute|fixed)$/.test(s.position) || !drawn(k)) { continue; }
        const q = k.getBoundingClientRect();
        if (q.width >= 1 && q.height >= 1) { found.push([k, q]); }
      }
      return found;
    };
    for (const bar of scope.querySelectorAll('.shep-bar')) {
      if (!visible(bar) || bar.closest(SKIP) || layered(bar)) { continue; }
      const lines = [];
      for (const [k, q] of flexItems(bar)) {
        const line = lines[lines.length - 1];
        if (line && q.top < line.bottom - 1 && q.bottom > line.top + 1) {
          line.items.push([k, q]); line.top = Math.min(line.top, q.top); line.bottom = Math.max(line.bottom, q.bottom);
        } else { lines.push({ items: [[k, q]], top: q.top, bottom: q.bottom }); }
      }
      const s = getComputedStyle(bar), start = bar.getBoundingClientRect().left + bar.clientLeft + parseFloat(s.paddingLeft);
      lines.slice(1).forEach((line, i) => {
        const first = line.items.reduce((a, b) => (b[1].left < a[1].left ? b : a));
        if (first[1].left - start > 1) {
          out.wrapEnd.push(`${named(bar)} line ${i + 2} starts ${Math.round(first[1].left - start)} px in from the bar's `
            + `start edge (${named(first[0])}), the start of its line left empty`);
        }
      });
    }
    // disabled
    // The shared reason forms: a reason line, a relation to the notice, a bar's note under its
    // group (the skill's §2), each drawn with words.
    const reasons = [...scope.querySelectorAll('.shep-reason, [data-notice-rel], .shep-bar-note, button.shep-why')]
      .filter((e) => visible(e) && drawn(e) && !e.closest(SKIP) && /[\p{L}\p{N}]/u.test(e.innerText || ''));
    const outermost = (e, sel) => { let found = null;
      for (let b = e.closest(sel); b; b = b.parentElement && b.parentElement.closest(sel)) { found = b; } return found; };
    // On the button's line, or under it within its own height and across its width.
    const besideOrUnder = (p, r) => (p.top < r.bottom && p.bottom > r.top)
      || (p.top >= r.bottom - 1 && p.top <= r.bottom + r.height && p.left < r.right && p.right > r.left);
    for (const b of scope.querySelectorAll('button, [role=button]')) {
      if (!(off(b) || b.getAttribute('aria-disabled') === 'true') || b.closest(SKIP) || !visible(b)
          || b.matches('.shep-i, .shep-copy, .shep-link, [role=tab]') || layered(b)) { continue; }
      const r = b.getBoundingClientRect();
      if (r.width < 2 || r.height < 2) { continue; }
      const k = regionOf(b), grp = b.closest('.shep-grp'), bar = outermost(b, '.shep-bar');
      const nearBy = reasons.filter((q) => ((grp && grp.contains(q)) || (bar && bar.contains(q)))
        || (regionOf(q) === k && besideOrUnder(q.getBoundingClientRect(), r)));
      // dimmed: the words that describe it (``aria-describedby``) or stand beside it as its
      // reason never say "disabled" (SW-C11: the dimmed look says it; the words say its need).
      const described = (b.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean)
        .map((id) => document.getElementById(id)).filter(Boolean);
      const said11 = [...described, ...nearBy].find((q) => /\bdisabled\b/i.test(q.textContent || ''));
      if (said11) {
        out.dimmed.push(`${named(b)} "${say(b)}" said "disabled" by ${named(said11)} ("${clip(said11.textContent || '', 40)}")`);
      }
      if (nearBy.length) { continue; }
      const region = typeof k === 'number' ? (k >= 0 ? panels[k] : null) : k;
      const said = !!region && [...region.querySelectorAll('[data-notice], [data-notice-rel]')].some((n) => visible(n) && drawn(n));
      if (said && !b.matches('.primary')) { continue; }
      // Words a page drew beside it in a form of its own (not the shared reason line, C11).
      const own = texts.find((x) => regionOf(x.el) === k && !b.contains(x.el) && !x.el.closest(INTERACTIVE)
        && /[\p{L}\p{N}]/u.test(x.t) && x.rects.some((q) => besideOrUnder(q, r)));
      out.disabled.push(`${named(b)} "${say(b)}" disabled with `
        + (own ? `its reason in a page's own form, no shared reason line ("${clip(own.t, 30)}", ${named(own.el)})`
               : 'nothing said in its group, beside or under it')
        + (said ? '; its region\'s notice does not cover a primary action' : ''));
    }
    // token
    const TOKEN = 'code, kbd, samp, .shep-mono, .shep-fpv, .shep-full';
    const tokens = new Set(texts.map((x) => x.el.closest(TOKEN)).filter((t) => t && scope.contains(t)
      && !(t.parentElement && t.parentElement.closest(TOKEN))));
    for (const t of tokens) {
      if (linesOf(t) < 2 || unseen(t) || layered(t)) { continue; }
      const chars = [];
      const w = document.createTreeWalker(t, NodeFilter.SHOW_TEXT);
      for (let n = w.nextNode(); n; n = w.nextNode()) {
        if (!visible(n.parentElement)) { continue; }
        for (let i = 0; i < n.data.length; i++) {
          const rg = document.createRange(); rg.setStart(n, i); rg.setEnd(n, i + 1);
          chars.push({ c: n.data[i], r: [...rg.getClientRects()].find((q) => q.width > 0.1) || null });
        }
      }
      let line = -1, bottom = -Infinity;
      for (const ch of chars) {
        if (!ch.r || /\s/.test(ch.c)) { ch.line = null; continue; }
        if (ch.r.top > bottom - ch.r.height / 2) { line += 1; bottom = ch.r.bottom; } else { bottom = Math.max(bottom, ch.r.bottom); }
        ch.line = line;
      }
      const box = blockOf(t), bs = getComputedStyle(box);
      const room = box.clientWidth - parseFloat(bs.paddingLeft) - parseFloat(bs.paddingRight);
      let word = [];
      const judge = () => {
        const drawnChars = word.filter((ch) => ch.line !== null);
        for (let i = 0; i + 1 < drawnChars.length; i++) {
          if (drawnChars[i].line === drawnChars[i + 1].line) { continue; }
          const text = word.map((ch) => ch.c).join(''), width = drawnChars.reduce((a, ch) => a + ch.r.width, 0);
          if (drawnChars[i].c === '-') {
            out.token.push(`${named(t)} "${clip(text, 40)}" ends a line at a hyphen inside a word (reads hyphenated)`);
          } else if (width <= room - 1) {
            out.token.push(`${named(t)} "${clip(text, 40)}" broken over two lines though it fits its box on a line of `
              + `its own (${Math.round(width)} of ${Math.round(room)} px)`);
          } else { continue; }
          break;
        }
        word = [];
      };
      for (const ch of chars) { if (/\s/.test(ch.c)) { judge(); } else { word.push(ch); } }
      judge();
    }
    // sepEnd
    // The first character drawn after `from` in a text node, and the words from it.
    const firstChar = (node, from) => {
      for (let j = from; j < node.data.length; j++) {
        if (/\s/.test(node.data[j])) { continue; }
        const q = document.createRange(); q.setStart(node, j); q.setEnd(node, j + 1);
        const r = [...q.getClientRects()].find((x) => x.width > 0.1);
        if (r) { return [r, node.data.slice(j)]; }
      }
      return null;
    };
    // ... and after the text `k`'s character `at`, in its own node or the next ones of its block.
    const firstAfter = (k, at, block) => {
      const here = firstChar(texts[k].node, at + 1);
      if (here) { return here; }
      for (let i = k + 1; i < texts.length && block.contains(texts[i].node); i++) {
        const found = firstChar(texts[i].node, 0);
        if (found) { return found; }
      }
      return null;
    };
    texts.forEach((x, k) => {
      for (let at = x.node.data.indexOf('·'); at >= 0; at = x.node.data.indexOf('·', at + 1)) {
        const rg = document.createRange(); rg.setStart(x.node, at); rg.setEnd(x.node, at + 1);
        const dot = [...rg.getClientRects()].find((q) => q.width > 0.1);
        const next = dot && !unseen(x.el) && !layered(x.el) && firstAfter(k, at, blockOf(x.el));
        if (next && next[0].top >= dot.bottom - dot.height / 2) {
          out.sepEnd.push(`${named(blockOf(x.el))} ends a line with " · " before "${clip(next[1], 24)}"`);
        }
      }
    });
    // chain (a chip): a mark or a tag, a few words in one border, is one unit; drawn over two
    // lines inside its border it reads as two facts in one box (the sweep's L7 check, D5:
    // Datasets' "serving reads this workspace" at 1366 x 768).
    for (const chip of document.querySelectorAll('.shep-mark, .shep-tag')) {
      if (!drawn(chip) || !visible(chip) || layered(chip) || unseen(chip)) { continue; }
      const rg = document.createRange(); rg.selectNodeContents(chip);
      const rs = [...rg.getClientRects()].filter((q) => q.width > 0.5 && q.height > 0.5).sort((a, b) => a.top - b.top);
      let lines = 0, low = -Infinity;
      for (const q of rs) { if (q.top >= low - q.height / 2) { lines += 1; low = q.bottom; } else { low = Math.max(low, q.bottom); } }
      if (lines > 1) {
        out.chain.push(`${named(chip)} draws the chip "${clip(chip.textContent.trim(), 40)}" over ${lines} lines inside its border`);
      }
    }
    // chain (R9, LR1d): a unit the renderer marks as one (`renderers.bound_html`'s ``shep-unit``,
    // `chain_html`'s ``shep-fact``, `run_words_html`'s and `whole_words`' ``shep-nowrap``), drawn
    // over two lines though it fits its block on a line of its own. Units are read from the
    // markup, never inferred from " · " (BACKLOG 100 (a): the text from the last separator to
    // the block's end, a sentence's tail "stay here." and "Details ›" with it, was counted as a
    // run's fact). A unit holding a broken unit is not named again.
    const UNITS = '.shep-unit, .shep-fact, .shep-nowrap';
    const brokenUnits = [];
    for (const u of scope.querySelectorAll(UNITS)) {
      if (!drawn(u) || !visible(u) || layered(u) || unseen(u) || u.closest(SKIP) || folded(u)) { continue; }
      const rg = document.createRange(); rg.selectNodeContents(u);
      const rs = [...rg.getClientRects()].filter((q) => q.width > 0.5 && q.height > 0.5).sort((a, b) => a.top - b.top);
      let lines = 0, low = -Infinity;
      for (const q of rs) { if (q.top >= low - q.height / 2) { lines += 1; low = q.bottom; } else { low = Math.max(low, q.bottom); } }
      if (lines < 2) { continue; }
      // Its width on one line: its glyphs' advance, read character by character.
      let width = 0;
      const wk = document.createTreeWalker(u, NodeFilter.SHOW_TEXT);
      for (let n = wk.nextNode(); n; n = wk.nextNode()) {
        for (let i = 0; i < n.data.length; i++) {
          const c = document.createRange(); c.setStart(n, i); c.setEnd(n, i + 1);
          const q = [...c.getClientRects()].find((x) => x.width > 0.1);
          if (q) { width += q.width; } else if (/\s/.test(n.data[i])) { width += zeroOf(u.parentElement || u) * 0.5; }
        }
      }
      const blk = blockOf(u.parentElement || u), bs = getComputedStyle(blk);
      const room = blk.clientWidth - parseFloat(bs.paddingLeft) - parseFloat(bs.paddingRight);
      if (width <= room - 1) { brokenUnits.push([u, width, room, lines]); }
    }
    for (const [u, width, room, lines] of brokenUnits) {
      if (brokenUnits.some(([o]) => o !== u && u.contains(o))) { continue; }
      out.chain.push(`${named(u)} draws the unit "${clip(u.textContent, 40)}" over ${lines} lines though it fits `
        + `on a line of its own (${Math.round(width)} of ${Math.round(room)} px)`);
    }
    // leadPunct (BACKLOG 99, the mirror of `sepEnd`; visual review, LR-S O2): a line led by
    // closing punctuation (``, . : ; ! ? ) ] } %`` and closing quotes), the character before it
    // drawn on the line above; a literal token's own break before its separators aside (its
    // role, `renderers.token_html`). Named with what makes it, where the markup says: the unit
    // before it (``shep-unit``, ``shep-nowrap``, ``shep-fact``) ending before its punctuation,
    // and its block's ``text-wrap: balance``. punctSplit (the gate's, where it misleads): a
    // number parted at its own punctuation, a digit each side ("1" / ",234", "0" / ".75"), read
    // as two numbers.
    const CLOSING = /[,.:;!?)\]}%»”’]/;
    const lastDrawn = (node, to) => {
      for (let j = to; j >= 0; j--) {
        if (/\s/.test(node.data[j])) { continue; }
        const q = document.createRange(); q.setStart(node, j); q.setEnd(node, j + 1);
        const r = [...q.getClientRects()].find((x) => x.width > 0.1);
        if (r) { return { r, c: node.data[j], node }; }
      }
      return null;
    };
    texts.forEach((x, k) => {
      if (x.el.closest(TOKEN) || unseen(x.el) || layered(x.el)) { return; }
      const blk = blockOf(x.el);
      for (let at = 0; at < x.node.data.length; at++) {
        if (!CLOSING.test(x.node.data[at])) { continue; }
        const rg = document.createRange(); rg.setStart(x.node, at); rg.setEnd(x.node, at + 1);
        const mark = [...rg.getClientRects()].find((q) => q.width > 0.1);
        if (!mark) { continue; }
        let prev = lastDrawn(x.node, at - 1);
        for (let i = k - 1; !prev && i >= 0 && blk.contains(texts[i].node); i--) {
          prev = lastDrawn(texts[i].node, texts[i].node.data.length - 1);
        }
        if (!prev || mark.top < prev.r.bottom - prev.r.height / 2) { continue; }
        const after = x.node.data.slice(at + 1).trimStart()[0] || '';
        const words = `"${clip(prev.c + ' / ' + x.node.data.slice(at), 28)}"`;
        if (/\d/.test(prev.c) && /\d/.test(after)) {
          out.punctSplit.push(`${named(blk)} parts a number at its "${x.node.data[at]}": ${words}, read as two numbers`);
          continue;
        }
        const unit = prev.node.parentElement && prev.node.parentElement.closest('.shep-unit, .shep-nowrap, .shep-fact');
        const ts = getComputedStyle(blk), wrap = `${ts.textWrap || ''} ${ts.textWrapStyle || ''}`;
        const root = [unit && !unit.contains(x.node) ? `the unit before it (${named(unit)}, its renderer's `
          + `${[...unit.classList].filter((c) => ['shep-unit', 'shep-nowrap', 'shep-fact'].includes(c)).join(' ')}) ends before its `
          + 'punctuation, a break opportunity in between (renderers.bound_html, BACKLOG 99, LR2a)' : '',
                      /balance/.test(wrap) ? 'its block\'s text-wrap: balance prefers that break' : '']
          .filter(Boolean).join('; ');
        out.leadPunct.push(`${named(blk)} starts a line with "${x.node.data[at]}": ${words}${root ? ` (${root})` : ''}`);
      }
    });
    // rowTop
    const fieldsDrawn = [...scope.querySelectorAll('.block')].filter((f) => visible(f) && drawn(f) && !f.closest(SKIP))
      .map((f) => [f, [...f.querySelectorAll('span[data-testid="block-info"]')]
        .find((l) => l.closest('.block') === f && visible(l) && l.getBoundingClientRect().height > 4)])
      .filter(([, l]) => l);
    const layer = (c) => { let e = c; while (e && getComputedStyle(e).display === 'contents') { e = e.parentElement; } return e; };
    // A field's first control as drawn: its box (a select's frame, a choice's option), never the
    // dot of a radio or the borderless input inside a select.
    const firstControl = (f) => {
      const c = [...f.querySelectorAll('textarea, input:not([type=hidden]), select, [role=combobox]')]
        .find((x) => visible(x) && !x.closest(SKIP));
      if (!c) { return null; }
      return c.closest('.wrap:has(> .wrap-inner)')
        || (c.matches('input[type=radio], input[type=checkbox]') ? c.closest('label') || c : c);
    };
    for (let i = 0; i < fieldsDrawn.length; i++) {
      for (let j = i + 1; j < fieldsDrawn.length; j++) {
        const [a, la] = fieldsDrawn[i], [b, lb] = fieldsDrawn[j];
        if (panelOf(a) !== panelOf(b) || layered(la) || layered(lb)) { continue; }
        const ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
        if (Math.min(ra.bottom, rb.bottom) - Math.max(ra.top, rb.top) < 0.5 * Math.min(ra.height, rb.height)
            || !(ra.right <= rb.left + 1 || rb.right <= ra.left + 1)) { continue; }
        let c = a.parentElement;
        while (c && !c.contains(b)) { c = c.parentElement; }
        const cs = c && getComputedStyle(layer(c));
        if (!cs || !((cs.display.includes('flex') && cs.flexDirection.startsWith('row')) || cs.display.includes('grid'))) { continue; }
        const branch = (e) => { let x = e; while (x.parentElement !== c) { x = x.parentElement; } return x; };
        const one = (x) => fieldsDrawn.filter(([f]) => x.contains(f)).length === 1;
        if (!one(branch(a)) || !one(branch(b))) { continue; }
        const pa = la.getBoundingClientRect(), pb = lb.getBoundingClientRect(), dy = Math.abs(pa.top - pb.top);
        if (dy >= 0.25 * Math.min(pa.height, pb.height)) {
          out.rowTop.push(`${named(a)} "${clip(la.textContent, 20)}" and ${named(b)} "${clip(lb.textContent, 20)}": `
            + `labels ${Math.round(dy)} px apart in one row (${named(c)})`);
        }
        // rowCtl (R-ALIGN): the same pair, each label on one line (a wrapped label is a width
        // matter), its first controls' tops within 2 px; bottoms are never compared.
        const ca = firstControl(a), cb = firstControl(b);
        if (ca && cb && linesOf(la) === 1 && linesOf(lb) === 1) {
          const ta = ca.getBoundingClientRect().top, tb = cb.getBoundingClientRect().top;
          if (Math.abs(ta - tb) > 2) {
            out.rowCtl.push(`${named(a)} "${clip(la.textContent, 20)}" and ${named(b)} "${clip(lb.textContent, 20)}": `
              + `first controls ${Math.round(Math.abs(ta - tb))} px apart in one row (${named(c)})`);
          }
        }
      }
    }
    // rowHeight
    const inks = (cell) => { const r = document.createRange(); r.selectNodeContents(cell);
      const q = [...r.getClientRects()].filter((x) => x.width > 0.5 && x.height > 0.5);
      return q.length ? Math.max(...q.map((x) => x.bottom)) - Math.min(...q.map((x) => x.top)) : 0; };
    for (const tr of scope.querySelectorAll('tr')) {
      if (!visible(tr) || tr.closest(SKIP) || layered(tr)) { continue; }
      const sc = scroller(tr, 'x');
      if (!sc || !(sc.scrollWidth > sc.clientWidth + 1)) { continue; }
      const box = pad(sc), cells = [...tr.children].filter((c) => visible(c) && drawn(c));
      const seen = cells.filter((c) => { const q = c.getBoundingClientRect(); return q.left < box.right - 1 && q.right > box.left + 1; });
      const away = cells.filter((c) => !seen.includes(c));
      if (!seen.length || !away.length) { continue; }
      const inView = Math.max(...seen.map(inks)), tall = Math.max(...away.map(inks)), h = tr.getBoundingClientRect().height;
      if (inView > 0 && tall > 1.5 * inView && h >= 1.5 * inView) {
        out.rowHeight.push(`${named(tr)} ${Math.round(h)} px tall, set by a cell out of ${named(sc)}'s view `
          + `(${Math.round(tall)} px of words against ${Math.round(inView)} px in view)`);
      }
    }
  };
  /* **The relations** (LR1c; the skill's §2 and §12, the PLAN's §7 LR1c): what a reader must be
     able to do, read from the browser, never a shape. Each brings a part into view by the
     browser's own scroll (``scrollIntoView``, instant), reads what is seen by a hit test
     (`document.elementsFromPoint`) inside every box that clips or scrolls it, and puts every
     scroll back as it was; run after a stop's screenshot (`UI_WALK_JS`), so nothing it moves is
     in the stop's picture.
     - adjacency: each dimmed button (`dimmedOf`) has an ``aria-describedby`` naming words that
       exist, are drawn and say something; they come next in reading order (no other control
       between them, but one described by the same words, a ⓘ or a Copy; never before it:
       the owner's answer 1 (b) of 2026-12-09, a phrase follows the controls it explains); and
       they are seen with
       it when either is brought into view; a phrase (``shep-why``) points at a reason that is
       there (a notice drawn, a place to open, or a help text with words);
     - reach: a folded fact is one activation away: a closed disclosure's toggle is drawn and
       seen, and no closed disclosure holding words lies inside another closed one; a control
       that unfolds a part (``aria-expanded="false"`` with ``aria-controls``) is drawn and
       enabled;
     - nextStep: a primary action (``.primary``, enabled) and the line that says what it does
       (its ``aria-describedby`` words, a status or live line in its group, else its bar) are
       seen together when either is brought into view;
     - sideways (the skill's §2 sideways frame): a table in a frame that scrolls sideways keeps
       each row's identity (its row header, else its first cell) in view at the frame's far end;
     - nestX: no frame that scrolls sideways inside another of its axis.
     The vertical regions' nesting is the shared UI check's (``region-nested``,
     ``regions-per-area``); their keys, wheel and Tab are the walk's (`SCROLL_WALK_JS`). */
  const padOf = (e) => { const r = e.getBoundingClientRect(), left = r.left + e.clientLeft, top = r.top + e.clientTop;
    return { left, top, right: left + e.clientWidth, bottom: top + e.clientHeight }; };
  /* The part of `r` (an element's box or line) in view: inside the window and the padding box
     of every ancestor that clips or scrolls it, up to a fixed box. */
  const viewPart = (e, r) => {
    let L = Math.max(r.left, 0), T = Math.max(r.top, 0), R = Math.min(r.right, innerWidth), B = Math.min(r.bottom, innerHeight);
    for (let a = e.parentElement; a && a !== document.body && a !== document.documentElement; a = a.parentElement) {
      const s = getComputedStyle(a);
      if (s.display === 'contents') { continue; }
      if (s.overflowX !== 'visible' || s.overflowY !== 'visible') {
        const q = padOf(a);
        if (s.overflowX !== 'visible') { L = Math.max(L, q.left); R = Math.min(R, q.right); }
        if (s.overflowY !== 'visible') { T = Math.max(T, q.top); B = Math.min(B, q.bottom); }
      }
      if (s.position === 'fixed') { break; }
    }
    return { left: L, top: T, right: R, bottom: B, width: Math.max(0, R - L), height: Math.max(0, B - T) };
  };
  /* What an element is seen by: a control by its box, words by their first line. */
  const lineOf = (e) => {
    if (e.matches(INTERACTIVE) || e.matches('input, textarea, select')) { return e.getBoundingClientRect(); }
    const t = textNodes(e)[0];
    return t ? t.rects[0] : e.getBoundingClientRect();
  };
  /* Seen: half its line's height and half its line's width in view (the review of LR1: 4 px of
     its width once counted as seen), and at that part's middle the top element (the help bubble
     and an open list aside) is its own, or a ⓘ's cover over it. */
  const seenNow = (e) => {
    const r = lineOf(e);
    if (!r || r.width < 0.5 || r.height < 0.5) { return false; }
    const v = viewPart(e, r);
    if (v.height < 0.5 * r.height || v.width < 0.5 * r.width) { return false; }
    const top = document.elementsFromPoint((v.left + v.right) / 2, (v.top + v.bottom) / 2)
      .find((t) => !t.closest('#shep-help-bubble, ul.option-list'));
    return !!top && (e.contains(top) || top.contains(e) || !!top.closest('.shep-i-cover'));
  };
  /* Every scroll on `els`' ancestor chains and the document's, to put back. */
  const keepScrolls = (...els) => {
    const kept = [], had = new Set(), se = document.scrollingElement;
    for (const e of els) {
      for (let a = e; a; a = a.parentElement) {
        if (had.has(a)) { continue; }
        had.add(a);
        if (a.scrollHeight > a.clientHeight || a.scrollWidth > a.clientWidth) { kept.push([a, a.scrollTop, a.scrollLeft]); }
      }
    }
    kept.push([se, se.scrollTop, se.scrollLeft]);
    return () => { for (const [a, t, l] of kept) { a.scrollTop = t; a.scrollLeft = l; } };
  };
  const bring = (e) => e.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'instant' });
  /* Whether `a` and `b` are seen together when `a`, then `b`, is brought into view. */
  const together = (a, b) => {
    const back = keepScrolls(a, b);
    try {
      bring(a);
      const fromA = seenNow(a) && seenNow(b);
      back(); bring(b);
      const fromB = seenNow(a) && seenNow(b);
      return { fromA, fromB };
    } finally { back(); }
  };
  /* Under an open layer (a drawer: absolute or fixed, no control, not holding it) at its middle. */
  const underLayer = (e) => {
    const r = e.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
    if (r.width < 1 || r.height < 1 || x < 0 || y < 0 || x > innerWidth || y > innerHeight) { return false; }
    const t = document.elementFromPoint(x, y);
    if (!t || e.contains(t) || t.contains(e) || t.closest('.shep-i-cover')) { return false; }
    for (let p = t; p && p !== document.body; p = p.parentElement) {
      if (p.contains(e)) { return false; }
      if (/^(absolute|fixed)$/.test(getComputedStyle(p).position) && !p.matches(INTERACTIVE)) { return true; }
    }
    return false;
  };
  const hasWords = (e) => /[\p{L}\p{N}]/u.test(e.innerText || '');
  const describers = (c) => (c.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean)
    .map((id) => [id, document.getElementById(id)]);
  /* Words drawn on the page (a hidden help text, kept for a screen reader, is not drawn). */
  const drawnWords = (t) => !!t && drawn(t) && visible(t) && !t.closest('#shep-help-texts, .sr-only, .shep-vh')
    && hasWords(t);
  /* The controls drawn between `a` and `b` in reading order (document order), `a`'s own and
     `b`'s holders aside; [] when `b` does not follow `a`. */
  const controlsBetween = (a, b) => {
    const out = [], w = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT);
    w.currentNode = a;
    for (let n = w.nextNode(); n && n !== b; n = w.nextNode()) {
      if (a.contains(n) || n.contains(b)) { continue; }
      if (n.matches(INTERACTIVE) && visible(n) && !n.closest(SKIP)) { out.push(n); }
    }
    return out;
  };
  const follows = (a, b) => !!(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING) && !a.contains(b);
  const dimmedOf = (scope) => [...scope.querySelectorAll('button, [role=button]')].filter((b) =>
    (off(b) || b.getAttribute('aria-disabled') === 'true') && !b.closest(SKIP) && visible(b) && drawn(b)
    && !b.matches('.shep-i, .shep-copy, .shep-link, [role=tab]') && !underLayer(b)
    && b.getBoundingClientRect().width >= 2 && b.getBoundingClientRect().height >= 2);
  /* A dimmed control and its words, next in reading order: no control between them but one the
     same words describe, a ⓘ, its cover or a Copy. Words before it are not next to it
     (checkpoint A's question 1, the owner's (b) of 2026-12-09: D6's same-bar notice, drawn in
     the bar's facts slot before the controls it named, is retired): `relations` reads that as an
     ``adjacency`` line of its own. */
  const readOrder = (c, t) => {
    const others = (follows(c, t) ? controlsBetween(c, t) : controlsBetween(t, c)).filter((x) => x !== c
      && !x.matches('.shep-i, .shep-i-cover, .shep-copy')
      && !(x.getAttribute('aria-describedby') || '').split(/\s+/).includes(t.id));
    return others.length ? `${others.length} control${others.length > 1 ? 's' : ''} between them in reading order `
      + `(first: ${named(others[0])} "${clip(others[0].innerText || others[0].value || '', 24)}")` : null;
  };
  /* Where a phrase (``shep-why``) points: a notice drawn on the screen, the place it opens, or a
     help text with words; null when it points at nothing there. */
  const phraseTo = (p) => {
    const keys = (p.getAttribute('data-why-notice') || '').split(/\s+/).filter(Boolean);
    if (keys.length) {
      const drawnNotice = [...document.querySelectorAll('[data-notice], [data-notice-also]')].some((n) =>
        `${n.getAttribute('data-notice') || ''} ${n.getAttribute('data-notice-also') || ''}`.split(/\s+/)
          .some((k) => keys.includes(k)) && drawn(n));
      return drawnNotice ? 'notice' : (p.getAttribute('data-why-go') ? 'place' : null);
    }
    const help = describers(p).map(([, el]) => el).find((el) => el && /[\p{L}\p{N}]/u.test(el.textContent || ''));
    return help ? 'help' : null;
  };
  const relations = async () => {
    const { tab } = shownPage(), scope = tab || document.body;
    const out = { adjacency: [], reach: [], nextStep: [], sideways: [], sidewaysRegion: [], nestX: [], hintOrder: [],
                  targets: [], cueSides: [] };
    // adjacency
    for (const b of dimmedOf(scope)) {
      const what = `${named(b)} "${clip(b.innerText || b.getAttribute('aria-label') || '', 24)}"`;
      const ids = describers(b);
      const missing = ids.filter(([, el]) => !el).map(([id]) => id);
      const words = ids.map(([, el]) => el).filter(drawnWords);
      if (!ids.length) { out.adjacency.push(`${what} dimmed with no aria-describedby: nothing tied to it says why`); continue; }
      if (missing.length) { out.adjacency.push(`${what} names ${missing.join(', ')} in its aria-describedby, not in the page`); }
      if (!words.length) {
        out.adjacency.push(`${what} dimmed and no words its aria-describedby names are drawn (${ids.map(([id]) => id).join(', ')})`);
        continue;
      }
      const t = words.find((w) => !readOrder(b, w)) || words[0];
      const order = readOrder(b, t);
      if (order) { out.adjacency.push(`${what} and its words ${named(t)} "${clip(t.innerText, 30)}": ${order}`); }
      if (!follows(b, t)) {
        out.adjacency.push(`${what}: its words ${named(t)} "${clip(t.innerText, 30)}" come before it in reading order, not after the controls they explain`);
      }
      const seen = together(b, t);
      if (!seen.fromA || !seen.fromB) {
        out.adjacency.push(`${what} and its words ${named(t)} "${clip(t.innerText, 30)}" not seen together when `
          + `${!seen.fromA ? 'the control' : 'the words'} ${!seen.fromA && !seen.fromB ? 'or the other ' : ''}`
          + 'is brought into view');
      }
      const phrase = t.matches('button.shep-why') ? t : t.querySelector('button.shep-why');
      if (phrase && !phraseTo(phrase)) {
        out.adjacency.push(`${what}: its phrase "${clip(phrase.innerText, 30)}" points at no reason drawn, place or help text`);
      }
    }
    // hintOrder (LR1d): any control whose aria-describedby names drawn words (a dimmed one is
    // adjacency's) has them next in reading order, no other control between.
    for (const c of [...scope.querySelectorAll(INTERACTIVE)]) {
      if (c.closest(SKIP) || !visible(c) || !drawn(c) || off(c) || c.getAttribute('aria-disabled') === 'true'
          || c.matches('.shep-i, .shep-i-cover, button.shep-why') || underLayer(c)) { continue; }
      for (const t of describers(c).map(([, el]) => el).filter(drawnWords)) {
        if (t.contains(c)) { continue; }
        const order = readOrder(c, t);
        if (order) { out.hintOrder.push(`${named(c)} and its hint ${named(t)} "${clip(t.innerText, 30)}": ${order}`); }
      }
    }
    // targets (LR1d; WCAG 2.2 2.5.8, target size minimum): each enabled pointer target (a box in
    // its label is its label) at least 24 x 24 CSS px, or one of its exceptions: spacing (a
    // 24 px circle on its box's centre meets no other target, nor another small target's
    // circle), an equivalent control (another target of the same name that meets the size),
    // inline (a link in a line of words), the browser's own (a native control drawn as the
    // browser draws it, ``appearance`` not ``none``).
    const TARGETS = 'button, a[href], input:not([type=hidden]), select, textarea, summary, [role=button], [role=tab], '
      + '[role=radio], [role=checkbox], [role=switch], [role=link]';
    // Relations are read once, at the stop's top state, so a target its own region scrolls wholly
    // out of view (past the padding box of an ancestor that clips or scrolls it; the page's own
    // scroll is not one) stays a target, and a pair is measured where its geometry is real: both
    // drawn at the stop, or both moved by the same nearest box that scrolls or clips (`mover`),
    // so they keep their places to each other however it scrolls (two under one region's fold
    // meet once it brings them into view). A pair across a region's edge, one out of view and the
    // other moved by another box, is not measured: the out one's box there lies under what the
    // edge shows instead (the integration of LR2c/d/g, 2026-12-08: Test's "Register when the run
    // ends", below the Run region's edge at 1280 x 640, "met" the foot's Start phrase drawn where
    // its box lay; its recheck, RC-TS-1: that fix took every scrolled-out target out of the set,
    // so two meeting under one fold were measured at no stop).
    const scrolledOut = (e) => {
      const r = e.getBoundingClientRect();
      for (let a = e.parentElement; a && a !== document.body && a !== document.documentElement; a = a.parentElement) {
        const s = getComputedStyle(a);
        if (s.display === 'contents') { continue; }
        const q = padOf(a);
        if ((s.overflowY !== 'visible' && (r.bottom <= q.top || r.top >= q.bottom))
            || (s.overflowX !== 'visible' && (r.right <= q.left || r.left >= q.right))) { return true; }
        if (s.position === 'fixed') { break; }
      }
      return false;
    };
    // The box whose scroll moves `e` apart from what lies outside it: its nearest ancestor that
    // holds more than it shows in an axis it does not let overflow, or a fixed box; null for the
    // page's own scroll.
    const mover = (e) => {
      for (let a = e.parentElement; a && a !== document.body && a !== document.documentElement; a = a.parentElement) {
        const s = getComputedStyle(a);
        if (s.display === 'contents') { continue; }
        if ((s.overflowY !== 'visible' && a.scrollHeight > a.clientHeight + 1)
            || (s.overflowX !== 'visible' && a.scrollWidth > a.clientWidth + 1)
            || s.position === 'fixed') { return a; }
      }
      return null;
    };
    const tset = new Set();
    for (const t of scope.querySelectorAll(TARGETS)) {
      if (t.closest(SKIP) || !visible(t) || !drawn(t) || off(t) || underLayer(t)) { continue; }
      const lab = t.matches('input[type=checkbox], input[type=radio]') ? t.closest('label') : null;
      tset.add(lab || t);
    }
    const tlist = [...tset].filter((t) => !t.parentElement || ![...tset].some((o) => o !== t && o.contains(t)))
      .map((t) => ({ t, r: t.getBoundingClientRect(), out: scrolledOut(t), by: mover(t),
                     name: clip(t.getAttribute('aria-label') || t.innerText || t.value || '', 30) }))
      .filter(({ r }) => r.width >= 1 && r.height >= 1);
    const paired = (a, o) => (!a.out && !o.out) || a.by === o.by;
    const small = ({ r }) => r.width < 23.95 || r.height < 23.95;
    const centre = ({ r }) => [(r.left + r.right) / 2, (r.top + r.bottom) / 2];
    const toRect = ([x, y], r) => Math.hypot(Math.max(r.left - x, 0, x - r.right), Math.max(r.top - y, 0, y - r.bottom));
    for (const a of tlist.filter(small)) {
      const { t, r } = a;
      // Inline: a link-like target in a line of words (its size set by the line's height).
      if (t.matches('a, [role=link], summary, button.shep-link, button.shep-why, button.shep-nb-go')) {
        const blk = blockOf(t.parentElement || t);
        const words = textNodes(blk).filter((x) => !t.contains(x.node))
          .some((x) => x.rects.some((q) => q.top < r.bottom && q.bottom > r.top));
        if (words) { continue; }
      }
      if (t.matches('input, select') && getComputedStyle(t).appearance !== 'none') { continue; }
      if (a.name && tlist.some((o) => o !== a && !small(o) && o.name === a.name)) { continue; }
      // WCAG 2.5.8's spacing: its circle meets no other target's box, small or not (the review of
      // LR1: a small neighbour's box was never tested, only its circle), nor a small one's circle.
      const c = centre(a);
      const meets = tlist.find((o) => o !== a && paired(a, o) && (toRect(c, o.r) < 12
        || (small(o) && Math.hypot(c[0] - centre(o)[0], c[1] - centre(o)[1]) < 24)));
      if (meets) {
        out.targets.push(`${named(t)} "${a.name}" is ${Math.round(r.width)} x ${Math.round(r.height)} px, under 24 x 24, `
          + `and its 24 px circle meets ${named(meets.t)} "${meets.name}"`);
      }
    }
    // reach
    for (const d of scope.querySelectorAll('details:not([open])')) {
      if (d.closest(SKIP) || !drawn(d.parentElement || d)) { continue; }
      const body = [...d.childNodes].filter((n) => !(n.nodeType === 1 && n.tagName === 'SUMMARY'));
      const says = body.some((n) => /[\p{L}\p{N}]/u.test(n.textContent || ''));
      if (!says) { continue; }
      const outer = d.parentElement && d.parentElement.closest('details:not([open])');
      if (outer && scope.contains(outer)) {
        out.reach.push(`${named(d)} "${clip(d.textContent, 30)}" folded inside the folded ${named(outer)}: two activations away`);
        continue;
      }
      const s = [...d.children].find((c) => c.tagName === 'SUMMARY');
      if (!visible(d) && !(d.parentElement && visible(d.parentElement))) { continue; }
      if (!s || !drawn(s) || !visible(s) || !hasWords(s)) {
        out.reach.push(`${named(d)} "${clip(d.textContent, 30)}" folded with no toggle drawn`);
      }
    }
    for (const c of scope.querySelectorAll('[aria-expanded="false"][aria-controls]')) {
      if (c.closest(SKIP) || c.matches('.shep-i') || c.getAttribute('role') === 'combobox') { continue; }
      const part = document.getElementById(c.getAttribute('aria-controls'));
      if (!part || !/[\p{L}\p{N}]/u.test(part.textContent || '')) { continue; }
      if (!drawn(c) || !visible(c) || off(c)) {
        out.reach.push(`${named(part)} folded and its toggle ${named(c)} is ${off(c) ? 'dimmed' : 'not drawn'}`);
      }
    }
    // nextStep
    for (const b of scope.querySelectorAll('button.primary, [role=button].primary')) {
      if (off(b) || b.getAttribute('aria-disabled') === 'true' || b.closest(SKIP) || !visible(b) || !drawn(b)
          || underLayer(b)) { continue; }
      const lines = describers(b).map(([, el]) => el).filter(drawnWords);
      const holder = b.closest('.shep-grp') || b.closest('.shep-bar');
      if (holder) {
        lines.push(...[...holder.querySelectorAll('[role=status], [aria-live]')]
          .filter((x) => drawnWords(x) && !x.contains(b) && !b.contains(x)));
      }
      for (const t of [...new Set(lines)]) {
        const seen = together(b, t);
        if (!seen.fromA || !seen.fromB) {
          out.nextStep.push(`${named(b)} "${clip(b.innerText, 24)}" and its line ${named(t)} "${clip(t.innerText, 30)}" `
            + `not seen together when ${!seen.fromA ? 'the action' : 'the line'} is brought into view`);
        }
      }
    }
    // the sideways frame
    const frames = [...scope.querySelectorAll('*')].filter((g) => drawn(g) && visible(g)
      && !g.matches('textarea, select, input, [role=listbox]') && !g.closest('#shep-help-bubble, ul.option-list, [role=listbox]')
      && /(auto|scroll)/.test(getComputedStyle(g).overflowX) && g.scrollWidth > g.clientWidth + 1 && !underLayer(g));
    for (const g of frames) {
      const outer = frames.find((o) => o !== g && o.contains(g));
      if (outer) { out.nestX.push(`${named(g)} scrolls sideways inside ${named(outer)}, which scrolls sideways too`); }
      const t = g.querySelector('table');
      if (!t) {
        // Anything but a table or a picture scrolled sideways (LR1's pass condition: the Models
        // detail, 12 px under DejaVu Sans): the skill's §2 says forms and prose reflow instead. Its
        // cue (scroll-cue) and its keys and wheel (scroll-relation) are the gate's; that it
        // scrolls sideways at all is its shape, reported, never dropped (the old sideways-scroll
        // failed on it).
        if (!g.querySelector('svg, canvas, img, video, [role=img]')
            && (g.textContent.trim() || g.querySelector(FOCUS_STOP))) {
          out.sidewaysRegion.push(`${named(g)} scrolls ${Math.round(g.scrollWidth - g.clientWidth)} px sideways and `
            + 'holds no table or picture: forms and prose reflow instead (the skill\'s §2)');
        }
        continue;
      }
      // The skill's §2 terms, read at two scroll positions, its middle and its far end (the review
      // of LR1: only the far end was read, by a fixed 24 px of the name cell): the row's identity
      // known, a cue on each side where more lies, and a pinned column under half the frame. Each
      // read once the page has drawn the scroll (the recheck of LR1, R2-CUE-1: read in the same task
      // as the scroll, before the page's scroll listeners ran, a cue the page draws on scroll, as
      // the layout pass draws its region cues, was "no cue"): two frames after it, as a reader sees it.
      const back = keepScrolls(g);
      try {
        bring(g);
        await frame();
        // A row's identity: its own row header, else its own first cell; never a cell of a table
        // folded inside one of its later cells (the Results table's Details › holds a
        // ``th[scope=row]``, which ``querySelector`` found and called the row's name).
        const idOf = (r) => [...r.cells].find((c) => c.matches('th[scope=row]')) || r.cells[0];
        // The rows drawn in the frame and the window, each seen there (no header over it).
        const rowsNow = () => {
          const box = padOf(g), x = (Math.max(box.left, 0) + Math.min(box.right, innerWidth)) / 2;
          return [...t.rows].filter((r) => !r.closest('thead') && r.cells.length > 1 && visible(r) && drawn(r)
            && (() => {
              const q = r.getBoundingClientRect(), y = (q.top + q.bottom) / 2;
              if (!(q.bottom > box.top + 1 && q.top < box.bottom - 1 && y > 0 && y < innerHeight)) { return false; }
              const hit = document.elementFromPoint(x, y);
              return !!hit && r.contains(hit);
            })()).slice(0, 40);
        };
        // Known: the first line of its words lies whole inside the frame (what its own cell cuts
        // to an ellipsis aside), and at that line's middle what is drawn is its own cell (no
        // other sticky cell over it).
        const known = (r) => {
          const id = idOf(r), line = textNodes(id)[0];
          if (!line) { return true; }
          const q = line.rects[0], box = padOf(g);
          let L = q.left, R = q.right;
          for (let a = line.el; a; a = a.parentElement) {
            if (getComputedStyle(a).overflowX !== 'visible') { const p = padOf(a); L = Math.max(L, p.left); R = Math.min(R, p.right); }
            if (a === id) { break; }
          }
          const sL = Math.max(L, box.left), sR = Math.min(R, box.right);
          if (R - L < 1) { return true; }
          if (sR - sL < R - L - 1) { return false; }
          const top = document.elementFromPoint((sL + sR) / 2, (q.top + q.bottom) / 2);
          return !!top && id.contains(top);
        };
        // The rows judged: each whose identity is known at the frame's start. One that is not is
        // not a sideways loss: its line lies under the frame's own heads, which stay at the
        // region's top as it is read down (lane M's `heads`, Codex's (ii) of 2026-12-09: a part of
        // a row an ordinary scroll leaves under a sticky header is no defect; checkpoint B's run,
        // Models' Results at 1280 x 720, its first row's name under the heads at every position).
        const end = g.scrollWidth - g.clientWidth;
        g.scrollLeft = 0;
        await frame();
        const judged = new Set(rowsNow().filter(known));
        for (const [at, where] of [[Math.round(end / 2), 'its middle'], [end, 'its far end']]) {
          g.scrollLeft = at;
          await frame();
          const rows = rowsNow().filter((r) => judged.has(r)), lost = rows.filter((r) => !known(r));
          if (lost.length) {
            out.sideways.push(`${named(g)} scrolled to ${where} leaves ${lost.length} of ${rows.length} rows without `
              + `their identity in view (first: "${clip(idOf(lost[0]).innerText || '', 30)}")`);
          }
          if (where === 'its middle') {
            for (const side of ['left', 'right']) {
              if (!cueX(g, side)) {
                out.cueSides.push(`${named(g)} scrolled to its middle shows no cue on its ${side} side, where more `
                  + 'lies (the skill\'s §2: an edge cue on each side)');
              }
            }
          }
          const pin = rows.length ? idOf(rows[0]) : null;
          if (pin && getComputedStyle(pin).position === 'sticky' && where === 'its far end') {
            const pw = pin.getBoundingClientRect().width, fw = g.clientWidth;
            if (pw >= fw / 2) {
              out.sideways.push(`${named(g)}'s pinned column (${named(pin)}) takes ${Math.round(pw)} of its ${fw} px, `
                + 'half the frame or more');
            }
          }
        }
      } finally { back(); }
    }
    return out;
  };
  /* **The regions the walk scrolls by real keys, the wheel and Tab** (`SCROLL_WALK_JS`, LR1c):
     each box that scrolls in an axis now (its content past its padding box; a text area, a
     select, an open list and a listbox aside, as the skill's §2 says of native inputs), and the
     document where it scrolls (`docScrolls`), each with what the walk asks of it in turn:
     `scrollKeyPrep` puts the focus where the keyboard reaches it (the region itself, which the
     browser makes a focus stop when nothing in it is one, else its first control, a field last),
     `scrollPos` reads where it is, `wheelPoint` a point over it whose wheel scrolls it,
     `trapPrep` focuses its last control for a Tab, `trapRead` says whether focus left it, and
     `scrollBack` puts every scroll back and the focus away. */
  let walkRegions = [], walkKept = null, keyStart = null;
  const FOCUS_STOP = 'a[href], button, input, textarea, select, summary, [tabindex]';
  const stopsIn = (e) => [...e.querySelectorAll(FOCUS_STOP)].filter((c) => c.tabIndex >= 0 && !off(c)
    && drawn(c) && visible(c) && !c.closest('[inert], #shep-help-texts, #shep-help-bubble'));
  // Controls a key acts on (a field's caret, a choice's arrows) or whose focus opens something (a
  // ⓘ's or a phrase's bubble preview, which takes the wheel over it): never the keys' stop.
  const KEYS_ACT = 'input:not([type=button]):not([type=submit]), textarea, select, [role=combobox], [role=radio], '
    + '[role=tab], [role=slider], .shep-i, button.shep-why, [data-help]';
  const scrollRegions = () => {
    const se = document.scrollingElement, found = [];
    walkRegions = [];
    const all = [...document.body.querySelectorAll('*')].filter((e) => drawn(e) && visible(e)
      && !e.matches('textarea, select, input, [role=listbox]')
      && !e.closest('#shep-help-bubble, ul.option-list, #shep-help-texts, [role=listbox]'));
    for (const e of all) {
      for (const axis of ['y', 'x']) {
        const s = getComputedStyle(e);
        if (!/(auto|scroll)/.test(axis === 'y' ? s.overflowY : s.overflowX)) { continue; }
        if (axis === 'y' ? e.scrollHeight <= e.clientHeight + 1 : e.scrollWidth <= e.clientWidth + 1) { continue; }
        if (underLayer(e) || s.display === 'contents') { continue; }
        // A box that scrolls nothing a reader reads or uses (no words, no control, no picture: a
        // second scrollbar kept in step with a frame, as Compare's top bar is) is no region: what
        // it scrolls is reached in the frame it follows (LR1's pass condition).
        if (!e.textContent.trim() && !e.querySelector(`${FOCUS_STOP}, img, svg, canvas, video`)) { continue; }
        walkRegions.push([e, axis]);
        found.push({ i: walkRegions.length - 1, name: named(e), axis });
      }
    }
    if (docScrolls('y')) { walkRegions.push([se, 'y']); found.push({ i: walkRegions.length - 1, name: 'page', axis: 'y' }); }
    walkKept = keepScrolls(...walkRegions.map(([e]) => e));
    return found;
  };
  const scrollPos = (i) => { const [e, axis] = walkRegions[i];
    return { at: axis === 'y' ? e.scrollTop : e.scrollLeft,
             end: axis === 'y' ? e.scrollHeight - e.clientHeight : e.scrollWidth - e.clientWidth }; };
  const scrollKeyPrep = (i) => {
    const [e] = walkRegions[i], se = document.scrollingElement;
    if (document.activeElement && document.activeElement !== document.body) { document.activeElement.blur(); }
    if (e === se) {
      // The keyboard's start put on the page itself, outside every region (LR1's pass condition):
      // a click the walk made before (a step, a fold it toggled) leaves Chromium's start for keys in
      // the box it fell in, and PageDown with nothing focused then scrolls that box, the walk's own
      // history and not the page's. A reader's last click on the page itself does the same as this
      // focus: a box on the page's own first line, no part of any region, taken away by `scrollBack`.
      keyStart = keyStart || Object.assign(document.createElement('span'), { tabIndex: -1 });
      keyStart.style.cssText = 'position: absolute; left: 0; top: 0; width: 1px; height: 1px; opacity: 0; '
        + 'pointer-events: none';
      document.body.prepend(keyStart);
      keyStart.focus({ preventScroll: true });
      return { how: "the page's own start" };
    }
    const stops = stopsIn(e);
    if (!stops.length && e.getAttribute('tabindex') !== '-1') {
      e.focus({ preventScroll: true });
      if (document.activeElement === e) { return { how: 'the region itself' }; }
    }
    const order = [...stops.filter((c) => !c.matches(KEYS_ACT)), ...stops.filter((c) => c.matches(KEYS_ACT)
      && c.matches('input, textarea'))];
    for (const c of order) {
      c.focus({ preventScroll: true });
      if (document.activeElement === c) { return { how: `${named(c)}` }; }
    }
    // A region that is a focus stop of its own (its controls all act on keys or open a bubble).
    if (e.tabIndex >= 0 && e.hasAttribute('tabindex')) {
      e.focus({ preventScroll: true });
      if (document.activeElement === e) { return { how: 'the region itself' }; }
    }
    return { how: null };
  };
  const wheelPoint = (i) => {
    const [e, axis] = walkRegions[i];
    if (e === document.scrollingElement) { return null; }
    let v = viewPart(e, padOf(e)), brought = false;
    if (v.width < 2 || v.height < 2) {
      // Out of view, its boxes scrolled away from it (Compare brought into view leaves the Results
      // table above): a reader scrolls to it before turning the wheel over it (LR1's pass
      // condition). `scrollBack` puts every scroll back.
      bring(e);
      v = viewPart(e, padOf(e));
      brought = true;
    }
    if (v.width < 2 || v.height < 2) { return { covered: 'no part of it in view' }; }
    const over = (t) => { for (let a = t; a && a !== document.body; a = a.parentElement) {
      if (a === e) { return true; }
      const s = getComputedStyle(a);
      if (/(auto|scroll)/.test(axis === 'y' ? s.overflowY : s.overflowX)
          && (axis === 'y' ? a.scrollHeight > a.clientHeight + 1 : a.scrollWidth > a.clientWidth + 1)) { return false; }
    } return false; };
    for (const [fx, fy] of [[0.5, 0.5], [0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75], [0.5, 0.1], [0.5, 0.9]]) {
      const x = v.left + fx * v.width, y = v.top + fy * v.height;
      const t = document.elementsFromPoint(x, y)[0];
      if (t && over(t)) { return { x, y, over: named(t), brought }; }
    }
    const t = document.elementsFromPoint(v.left + v.width / 2, v.top + v.height / 2)[0];
    return { covered: t ? named(t) : 'nothing' };
  };
  const trapPrep = (i) => {
    const [e] = walkRegions[i];
    if (e === document.scrollingElement) { return null; }
    const stops = stopsIn(e).filter((c) => !c.matches('[role=radio], input[type=radio]'));
    // Every focus stop in it, one drawn unseen included (a styled box's own input).
    const all = [...e.querySelectorAll(FOCUS_STOP)].filter((c) => c.tabIndex >= 0 && !off(c) && drawn(c));
    const after = [...document.querySelectorAll(FOCUS_STOP)].some((c) => c.tabIndex >= 0 && !e.contains(c) && drawn(c)
      && visible(c) && follows(e, c));
    if (!stops.length || !after) { return null; }
    const last = stops[stops.length - 1];
    last.focus();
    return document.activeElement === last ? { name: named(last), stops: all.length } : null;
  };
  const trapRead = (i) => { const [e] = walkRegions[i], a = document.activeElement;
    return { left: !(a && a !== document.body && e.contains(a)), now: a && a !== document.body ? named(a) : 'nothing' }; };
  /* The boxes under a wheel's point (the top one drawn there and its ancestors) and where each is
     scrolled, before a turn; after it, `wheelTaken` names the one that moved (put back), the box
     a turn the region never saw went to (the review of LR1: Chromium latches a gesture to the
     first box under the pointer that can scroll, one with a pixel to give included). */
  let wheelChain = [], wheelMoved = [];
  const wheelSnap = (x, y) => {
    wheelChain = [];
    for (let a = document.elementFromPoint(x, y); a; a = a.parentElement) { wheelChain.push([a, a.scrollTop, a.scrollLeft]); }
    return wheelChain.length;
  };
  // Named, and put back with every other scroll (`scrollBack`) after the second turn: put back
  // at once, it took the second turn too.
  const wheelTaken = (i) => {
    const [region] = walkRegions[i] || [];
    for (const [a, t, l] of wheelChain) {
      if (a === region) { break; }
      const dy = a.scrollTop - t, dx = a.scrollLeft - l;
      if (Math.abs(dy) >= 0.5 || Math.abs(dx) >= 0.5) {
        wheelMoved.push([a, t, l]);
        return { name: named(a), by: Math.round(Math.abs(dy) || Math.abs(dx)),
                 room: Math.round(Math.max(a.scrollHeight - a.clientHeight, a.scrollWidth - a.clientWidth)) };
      }
    }
    return null;
  };
  const scrollBack = () => {
    for (const [a, t, l] of wheelMoved) { a.scrollTop = t; a.scrollLeft = l; }
    wheelMoved = [];
    if (document.activeElement && document.activeElement !== document.body) { document.activeElement.blur(); }
    if (keyStart && keyStart.isConnected) { keyStart.remove(); }
    if (walkKept) { walkKept(); }
  };
  /* **Unsafe output** (LR1d; the skill's §9b and §12, LR-S): an unexpected exception's text or a
     server path anywhere in the page's text, drawn or folded (a toast, the footer, a Details
     body): a Python traceback or one of its frames, a Python exception's class name as it
     prints (``ValueError:``, ``KeyError(``, ``FileNotFoundError: [Errno 2]``), and an absolute
     path under a folder of the service's own that the walk names (`walk_ui`'s
     ``server_paths``: its home, data and state, and the code's own folder), unless it is one
     the reader may view and set (``server_paths``' ``allowed``: the folders Settings shows). */
  const UNSAFE = [[/Traceback \(most recent call last\)/, 'a Python traceback'],
                  [/File "[^"]+", line \d+/, 'a traceback frame'],
                  [/\b[A-Z][A-Za-z]*(?:Error|Exception)\b(?=: |\(|:$| \[Errno)/, 'a Python exception\'s class name']];
  /* The page's text by block (the review of LR1: one text node at a time missed every path the
     renderers draw, `renderers.token_html` putting each part in its own span with a ``<wbr>``
     between, `literal_html` parting one at its hyphen): each block's own words joined in order
     (the text of its inline descendants, a nested block's left to that block), drawn or folded. */
  const blockTexts = () => {
    const by = new Map(), w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    for (let n = w.nextNode(); n; n = w.nextNode()) {
      const el = n.parentElement;
      if (!el || el.closest('script, style, noscript, template') || !n.data) { continue; }
      let b = el;
      while (b !== document.body && b.parentElement && /^(inline|contents)/.test(getComputedStyle(b).display)) { b = b.parentElement; }
      if (!by.has(b)) { by.set(b, []); }
      by.get(b).push(n.data);
    }
    return [...by].map(([el, parts]) => ({ el, t: parts.join('') })).filter((x) => x.t.trim());
  };
  const unsafe = () => {
    const out = [], P = window.__shepServerPaths || { server: [], allowed: [] };
    for (const { el, t } of blockTexts()) {
      if (out.length >= 12) { break; }
      for (const [re, what] of UNSAFE) {
        const m = re.exec(t);
        if (m) { out.push(`${named(el)} shows ${what}: "${clip(whole(t.slice(Math.max(0, m.index - 20), m.index + 60)), 80)}"`); }
      }
      // Settings shows and sets the service's folders (Data locations, its suggested folder).
      if (el.closest('#shep-tab-settings')) { continue; }
      for (const root of P.server || []) {
        for (let at = t.indexOf(root); at >= 0; at = t.indexOf(root, at + 1)) {
          const path = t.slice(at).split(/[\s"'<>`]/)[0].replace(/[.,:;)]+$/, '');
          if ((P.allowed || []).includes(path)) { continue; }
          out.push(`${named(el)} shows a server path: "${clip(path, 80)}"`);
          break;
        }
      }
    }
    return out;
  };
  /* **What a reader entered and chose** (LR1d; ``toggle-keeps``, ``reflow-keeps``): every field's
     value and every box's tick, by its place in the page, and what is selected (a row or an
     item marked current, selected or checked); a fold's own open state aside. `stateDiff` names
     what changed between two, the keys both hold (a part a fold draws is new, not changed). */
  // Each element's own key for the page's life (a part drawn anew is a new key, never another's).
  const keys = new WeakMap();
  let keyCount = 0;
  const keyOf = (e) => { if (!keys.has(e)) { keys.set(e, `${e.id ? '#' + e.id : named(e)}@${keyCount += 1}`); } return keys.get(e); };
  const formState = () => {
    const values = {}, sel = {};
    for (const e of document.querySelectorAll('input:not([type=hidden]), textarea, select')) {
      values[keyOf(e)] = e.type === 'checkbox' || e.type === 'radio' ? String(e.checked) : String(e.value);
    }
    for (const e of document.querySelectorAll('[aria-selected], [aria-current], [aria-checked]')) {
      if (e.matches('[role=tab]')) { continue; }
      const on = e.getAttribute('aria-selected') === 'true' || e.getAttribute('aria-checked') === 'true'
        || !['false', null].includes(e.getAttribute('aria-current'));
      sel[keyOf(e)] = String(on);
    }
    return { values, sel };
  };
  const stateDiff = (a, b) => {
    const out = [];
    for (const what of ['values', 'sel']) {
      for (const k of Object.keys(a[what])) {
        if (k in b[what] && a[what][k] !== b[what][k]) {
          out.push(`${what === 'sel' ? 'the selection of ' : ''}${k.split('@')[0]} from "${clip(a[what][k], 20)}" to "${clip(b[what][k], 20)}"`);
        }
      }
    }
    return out;
  };
  /* The folds and Details a reader can toggle in view (`TOGGLE_WALK_JS`): a disclosure's
     summary, Gradio's accordion, a control that unfolds a part (``aria-expanded`` with
     ``aria-controls``), seen at the stop, a ⓘ, a select and a phrase aside; at most `n`. */
  let walkToggles = [];
  const toggles = (n) => {
    const { tab } = shownPage(), scope = tab || document.body;
    walkToggles = [...scope.querySelectorAll('details > summary, button.label-wrap, button[aria-expanded][aria-controls]')]
      .filter((t) => !t.closest(SKIP) && !t.matches('.shep-i, [role=combobox], button.shep-why') && visible(t) && drawn(t)
        && !off(t) && !underLayer(t) && seenNow(t)).slice(0, n);
    return walkToggles.map((t, i) => ({ i, name: `${named(t)} "${clip(t.innerText, 24)}"` }));
  };
  const toggleAt = (i) => { const t = walkToggles[i];
    if (!t || !drawn(t)) { return null; }
    t.scrollIntoView({ block: 'nearest', behavior: 'instant' });
    const r = t.getBoundingClientRect(), v = viewPart(t, r);
    return v.width > 1 && v.height > 1 ? { x: (v.left + v.right) / 2, y: (v.top + v.bottom) / 2 } : null; };
  /* The focus stops drawn before a toggle's click (`toggleMark`): one the click draws and puts the
     focus on is what the toggle opened (a dialog's first control, the box a Change… shows in its own
     place, Data locations' rows), kept, as the dialog pattern and an edit in place ask. */
  let drawnBefore = null;
  const toggleMark = () => { drawnBefore = new WeakSet([...document.querySelectorAll(FOCUS_STOP)].filter((e) => drawn(e)));
    return true; };
  const toggleFocus = (i) => { const t = walkToggles[i], a = document.activeElement;
    const on = !!a && a !== document.body && a !== document.documentElement;
    // A toggle that opens a dialog of its own (its ``aria-controls`` a dialog, drawn) moves the focus
    // into that dialog, as the dialog pattern asks (Training's "Details ›" popovers): kept, not lost
    // (LR1's pass condition). Focus anywhere else, a disclosure's own part included, is lost.
    const dialog = t && (t.getAttribute('aria-controls') || '').split(/\s+/).filter(Boolean)
      .map((id) => document.getElementById(id))
      .find((d) => d && d.matches('[role=dialog], [role=alertdialog], dialog') && drawn(d));
    const inDialog = on && !!dialog && dialog.contains(a);
    const opened = on && !!drawnBefore && a.matches(FOCUS_STOP) && !drawnBefore.has(a);
    return { kept: !!t && on && (a === t || t.contains(a) || a.contains(t) || inDialog || opened),
             now: on ? named(a) : 'nothing', ...(inDialog ? { dialog: named(dialog) } : {}),
             ...(opened && !inDialog ? { opened: named(a) } : {}) }; };
  /* A reflow (LR1d, ``reflow-keeps``): `reflowPrep` puts the focus on a field in view (else a
     button), as a reader's would be, and keeps what was entered; `reflowRead` says whether the
     window's change kept the focus there and changed nothing entered or chosen. */
  let reflowEl = null;
  /* **Every box's scroll put back** after a check that moves them (LR1f): the toggle walk scrolls
     each toggle into view to click it (`toggleAt`) and the reflow check's focused field is kept in
     view through the resize; left so, the next stop measured a region the walk, not the page, had
     scrolled (Fine-tune's form 24 px down at 1280 x 720 after a fold toggled at 1366 x 768).
     `scrollsSave` notes every box's scroll; `scrollsRestore` puts each back, a box scrolled since
     back to its top. */
  let savedScrolls = null;
  const scrollsNow = () => { const m = new Map();
    for (const e of document.querySelectorAll('*')) { if (e.scrollTop || e.scrollLeft) { m.set(e, [e.scrollTop, e.scrollLeft]); } }
    return m; };
  const scrollsSave = () => { savedScrolls = scrollsNow(); return savedScrolls.size; };
  const scrollsRestore = () => {
    if (!savedScrolls) { return 0; }
    for (const [e] of scrollsNow()) { if (!savedScrolls.has(e)) { savedScrolls.set(e, [0, 0]); } }
    let moved = 0;
    for (const [e, [top, left]] of savedScrolls) {
      if (e.isConnected && (e.scrollTop !== top || e.scrollLeft !== left)) { e.scrollTop = top; e.scrollLeft = left; moved += 1; }
    }
    savedScrolls = null;
    return moved;
  };
  /* **Tab reaches every enabled control** (the review of LR1; the skill's §12, "focus lost: not
     reachable by Tab"; the PLAN's §5.2, "Tab reaching every enabled control"): `tabPrep` notes
     the controls a reader must reach (enabled, `off` read as the browser reads it, drawn, seen,
     under no open layer: a dimmed one, ``aria-disabled`` included, need not be), puts the focus on
     a stop of its own at the page's start (`sentinel`) and records every element focus lands on;
     the walk presses the real Tab (`TAB_WALK_JS`) once at a time, `tabStep` after each, **until the
     focus has gone round the page once** (the recheck of LR1, R2-TAB-1: a budget of the stops
     counted plus 12 ended one walk short of a control it reached alone, so the verdict hung on the
     walk's order): it is back on the start's stop, or on the first control it landed on (a dialog
     that keeps the focus inside it), or has left the document twice, or stays on one control (Tab
     taken by the page). A walk that never goes round within its bound is not measured, and says
     so (``cycled: false``), never "never reached". `tabEnd` names each control focus never landed
     on (a radio group is one stop, its checked radio taking the focus and the arrows the rest; a
     tablist one, roving focus; a control holding the stop focus landed on, a box round its own
     input, is reached by it), and **puts back what the real Tab left** (R2-TAB-1: a select's option
     list the real Tab opens stays drawn after Tab leaves it, in Gradio 6.30, and the stops after
     it were measured with it open): each list still drawn once the focus went round is named with
     what it lies over (``leftOpen``), then closed the way the focus walk's own focus closes it (its
     select focused and blurred by script), every scroll put back, and a list that still will not
     close is said (``stuck``: the stops after this one are measured with it open), never left to a
     silent wait. */
  let tabSeen = null, tabNote = null, tabStart = null, tabWant = [], tabTrail = null, tabBefore = new Set();
  /* **A control by what it is, not by its element** (the recheck of LR1: a page's answer to a focus
     draws a block anew, Training's run view as the Tab walk passed its Dataset select, and its
     "Details ›" read as never reached though Tab reached the one drawn in its place): where it is
     (`named`), its words and its place among its namesakes, read while it is drawn. */
  let tabWantKeys = new Map(), tabSeenKeys = new Set(), tabWantWhat = new Map();
  const keysNow = () => {
    const m = new Map(), seen = new Map();
    for (const e of document.body.querySelectorAll(INTERACTIVE)) {
      const base = `${named(e)}|${(e.textContent || e.value || e.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim().slice(0, 40)}`;
      const i = seen.get(base) || 0;
      seen.set(base, i + 1);
      m.set(e, `${base}|${i}`);
    }
    return m;
  };
  const tabGroup = (c) => {
    if (c.matches('input[type=radio]')) { return c.name ? `radio:${c.name}` : (c.closest('[role=radiogroup], fieldset') || c); }
    if (c.matches('[role=radio]')) { return c.closest('[role=radiogroup]') || c; }
    if (c.matches('[role=tab]')) { return c.closest('[role=tablist]') || c; }
    return c;
  };
  /* A focus stop of the walk's own at the body's start: the real Tab from it lands on the page's
     first stop, whatever an earlier stop of the walk left as the browser's starting point. */
  const sentinel = () => {
    const s = document.createElement('span');
    s.tabIndex = 0;
    s.setAttribute('aria-hidden', 'true');
    s.style.cssText = 'position:fixed;left:0;top:0;width:1px;height:1px;overflow:hidden';
    document.body.insertBefore(s, document.body.firstChild);
    s.focus({ preventScroll: true });
    return s;
  };
  /* **The walk's one Tab press before its focus walk starts from the page's start** (R2-TAB-1): the
     browser's sequential-focus starting point is wherever the stop before left it (its Tab walk's
     last control), so that press landed on a different control at each order of the stops.
     `homeFrom` puts the start's stop in place and focuses it; `homeDone` takes it away again. */
  let homeStop = null;
  const homeFrom = () => { homeStop = sentinel(); return true; };
  const homeDone = () => { if (homeStop) { homeStop.remove(); homeStop = null; }
    const a = document.activeElement; return a && a !== document.body ? named(a) : 'nothing'; };
  /* A select's option list drawn (Gradio's ``ul.option-list``), and the select it belongs to. */
  const listsDrawn = () => [...document.querySelectorAll('ul.option-list')].filter((u) => drawn(u) && rendered(u)
    && +getComputedStyle(u).opacity > 0.05);
  const listOwner = (u) => {
    const box = u.closest('[id]');
    const input = box ? document.querySelector(`[aria-controls="${CSS.escape(box.id)}"]`) : null;
    return input || (u.closest('.block') || u);
  };
  const tabPrep = () => {
    scrollsSave();
    tabWant = [...document.body.querySelectorAll(INTERACTIVE)].filter((c) => !c.closest(SKIP) && !off(c)
      && c.getAttribute('aria-disabled') !== 'true' && !c.matches('.shep-i-cover') && drawn(c) && visible(c)
      && rendered(c) && c.offsetWidth > 2 && c.offsetHeight > 2 && !underLayer(c));
    tabBefore = new Set(listsDrawn());
    const keys = keysNow();
    tabWantKeys = new Map(tabWant.map((c) => [c, keys.get(c)]));
    tabWantWhat = new Map(tabWant.map((c) => [c, `${named(c)} "${clip(c.innerText || c.value || c.getAttribute('aria-label') || '', 24)}"`]));
    tabSeenKeys = new Set();
    tabSeen = new Set();
    tabTrail = { first: null, cycled: false, exits: 0, last: null, still: 0, by: null };
    tabNote = (e) => {
      if (e.target === tabStart) { if (tabTrail.first) { tabTrail.cycled = true; tabTrail.by = 'start'; } return; }
      if (!tabTrail.first) { tabTrail.first = e.target; } else if (e.target === tabTrail.first && !tabTrail.cycled) {
        tabTrail.cycled = true; tabTrail.by = 'first stop again'; }
      tabSeen.add(e.target);
      const k = keysNow().get(e.target);
      if (k) { tabSeenKeys.add(k); }
    };
    document.addEventListener('focusin', tabNote, true);
    tabStart = sentinel();
    const stops = [...document.querySelectorAll('a[href], button, input, select, textarea, summary, [tabindex], [contenteditable]')]
      .filter((e) => e.tabIndex >= 0 && !off(e) && drawn(e)).length;
    // A bound on the presses, never the verdict's: twice the stops counted and some, so a walk
    // that goes round ends long before it.
    return { controls: tabWant.length, cap: Math.min(2 * stops + 24, 800) };
  };
  /* After each press: has the focus gone round? (Out of the document is the browser's own stop
     after the last control; a second time out, it went round whatever came first.) */
  const tabStep = () => {
    const a = document.activeElement, out = !a || a === document.body;
    if (out && tabTrail.last !== 'out') { tabTrail.exits += 1; }
    const now = out ? 'out' : a;
    tabTrail.still = now !== 'out' && now === tabTrail.last ? tabTrail.still + 1 : 0;
    tabTrail.last = now;
    if (!tabTrail.cycled && tabTrail.exits >= 2) { tabTrail.cycled = true; tabTrail.by = 'out of the page twice'; }
    if (!tabTrail.cycled && tabTrail.still >= 2) { tabTrail.cycled = true; tabTrail.by = `kept on ${named(a)}`; }
    return { done: tabTrail.cycled };
  };
  const tabReached = (c) => tabSeen.has(c) || [...tabSeen].some((e) => c.contains(e))
    || tabSeenKeys.has(tabWantKeys.get(c));
  /* Each control the walk set out to reach that focus never landed on, as it is now: drawn in its
     place by the page meanwhile (the same key), or taken away with none drawn in its place (left
     disconnected: said as removed, as one dimmed or hidden is, never dropped; the recheck after
     LR1's second round, N-TAB-REMOVED). */
  const tabMissing = () => {
    const now = new Map([...keysNow()].map(([e, k]) => [k, e]));
    const done = new Set(tabWant.filter((c) => tabReached(c)
      || (!c.isConnected && now.get(tabWantKeys.get(c)) && tabReached(now.get(tabWantKeys.get(c))))).map(tabGroup));
    return tabWant.filter((c) => !done.has(tabGroup(c)))
      .map((c) => (c.isConnected ? c : now.get(tabWantKeys.get(c)) || c));
  };
  /* What a list left open lies over: the controls under it, its own field's ⓘ included (each hit
     at its centre by the list; its own select aside), else the words. */
  const listOver = (u) => {
    const r = u.getBoundingClientRect(), own = listOwner(u);
    const under = [...document.body.querySelectorAll(INTERACTIVE)].filter((c) => !c.closest(SKIP) && c !== own
      && !c.contains(own) && !own.contains(c) && drawn(c) && visible(c)).filter((c) => {
        const q = c.getBoundingClientRect(), x = q.left + q.width / 2, y = q.top + q.height / 2;
        if (x < r.left || x > r.right || y < r.top || y > r.bottom) { return false; }
        const top = document.elementFromPoint(x, y);
        return !!top && u.closest('.options, [id]').contains(top);
      });
    return under.length ? `over ${under.length} control${under.length > 1 ? 's' : ''} (first: ${named(under[0])} `
      + `"${clip(under[0].getAttribute('aria-label') || under[0].innerText || under[0].value || '', 24)}")`
      : 'over the page\'s words, no control';
  };
  const tabEnd = async () => {
    const missing = tabMissing(), groups = new Set(), out = [], changed = [];
    for (const c of missing) {
      const g = tabGroup(c);
      if (groups.has(g)) { continue; }
      groups.add(g);
      // A control taken away is named as the walk found it, where it was and with its words then.
      const what = c.isConnected ? `${named(c)} "${clip(c.innerText || c.value || c.getAttribute('aria-label') || '', 24)}"`
        : tabWantWhat.get(c);
      // Enabled and drawn when the walk set out, dimmed, hidden or removed once the focus went round:
      // moving the focus changed the page (a select's blur re-reads its choice, `shell.picked`), so
      // Tab never met it as it was. Said as that, never as "never reached", nor left out.
      if (!c.isConnected) { changed.push(`${what} removed`); continue; }
      if (off(c) || c.getAttribute('aria-disabled') === 'true' || !drawn(c) || !visible(c)) {
        changed.push(`${what} ${drawn(c) && visible(c) ? 'dimmed' : 'hidden'}`);
        continue;
      }
      if (out.length < 12) {
        out.push(`${what}${c.tabIndex < 0 ? ' (tabindex -1)' : c.closest('[inert]') ? ' (inside an inert box)' : ''}`);
      }
    }
    document.removeEventListener('focusin', tabNote, true);
    const cycled = tabTrail.cycled, by = tabTrail.by;
    // The lists the real Tab left drawn, with the focus gone round to the start (none is the focus's).
    const leftOpen = listsDrawn().filter((u) => !tabBefore.has(u)).map((u) => `${named(listOwner(u).closest('.block[id]')
      || listOwner(u))}'s option list ${listOver(u)}`);
    if (document.activeElement && document.activeElement !== document.body) { document.activeElement.blur(); }
    if (tabStart) { tabStart.remove(); tabStart = null; }
    const reached = tabSeen.size;
    tabSeen = null;
    // Put back what it left: each list closed as a script's focus closes it, then waited for.
    for (const u of listsDrawn()) {
      const own = listOwner(u);
      if (own && own.focus) { own.focus({ preventScroll: true }); own.blur(); }
    }
    let stuck = [];
    for (let i = 0; i < 60; i++) {
      const bubble = document.getElementById('shep-help-bubble');
      stuck = listsDrawn();
      if (!stuck.length && (!bubble || bubble.hidden)) { break; }
      await frame();
    }
    if (document.activeElement && document.activeElement !== document.body) { document.activeElement.blur(); }
    scrollsRestore();
    return { controls: tabWant.length, reached, cycled, by, unreached: cycled ? out : [],
             more: cycled ? Math.max(0, groups.size - out.length - changed.length) : 0, changed: cycled ? changed : [], leftOpen,
             stuck: stuck.map((u) => `${named(listOwner(u).closest('.block[id]') || listOwner(u))}'s option list`) };
  };
  const reflowPrep = () => {
    const { tab } = shownPage(), scope = tab || document.body;
    const pick = (sel) => [...scope.querySelectorAll(sel)].find((e) => !e.closest(SKIP) && visible(e) && drawn(e)
      && !off(e) && !underLayer(e) && seenNow(e));
    reflowEl = pick('input[type=text]:not([role=combobox]), input:not([type]):not([role=combobox]), input[type=number], '
      + 'textarea') || pick('button:not(.shep-i):not(.shep-why):not([aria-expanded])');
    if (!reflowEl) { return null; }
    scrollsSave();
    reflowEl.focus({ preventScroll: true });
    return document.activeElement === reflowEl ? { focus: named(reflowEl), state: formState() } : null;
  };
  const reflowRead = (pre) => {
    const a = document.activeElement, out = { focus: pre.focus, kept: a === reflowEl,
      now: a && a !== document.body ? named(a) : 'nothing', changed: stateDiff(pre.state, formState()) };
    if (a && a !== document.body) { a.blur(); }
    scrollsRestore();
    reflowEl = null;
    return out;
  };
  /* **Toasts** (§6 of the PLAN; the skill's §9a; the owner's toast rule of 2026-12-09): the walk's
     checks are the focused control never entirely hidden under a toast (the focus walk's
     `focus-covered`; a toast over part of it, or over words, a heading, a row or a chart, is no
     finding) and no internal information in a toast's words (`unsafe`, which reads the page's
     text, the toasts' included). Closed by the keyboard, raised once and never taking the focus
     are read where a toast is raised on purpose (`tests/unit/test_webui_notify.py`), a walk's
     stops raising none of their own. */
  const toastFacts = () => null;
  /* What one window of the page shows: no sideways page scroll, its scroll
     regions, its text, its fields, its labels, its stage hint, its choices, and
     the layout rules' findings (`layout`). */
  /* **What the frame's rule reads** (`layout_problems`' ``floor``; LR1b, LR2g): whether two of
     the page's panels are drawn side by side (`sideBySide`), the arrangement the layout pass
     claims (``layout``, its root mark: a claim the rule holds the page to, side by side the frame
     never scrolls, never evidence that something passes), the app's frame as drawn against the
     window it is drawn in (``window``), how far the document scrolls each way, and the box fixed
     or sticky that covers most of the window (``stuck``: its name and the share of the window it
     covers, read from each drawn box's computed position). */
  const floorFacts = () => {
    const se = document.scrollingElement, app = document.querySelector('gradio-app');
    const r = app ? app.getBoundingClientRect() : { width: 0, height: 0 };
    let stuck = null;
    for (const e of document.body.querySelectorAll('*')) {
      const pos = getComputedStyle(e).position;
      if ((pos !== 'fixed' && pos !== 'sticky') || !drawn(e) || !visible(e)) { continue; }
      const b = e.getBoundingClientRect();
      const w = Math.max(0, Math.min(b.right, innerWidth) - Math.max(b.left, 0));
      const h = Math.max(0, Math.min(b.bottom, innerHeight) - Math.max(b.top, 0));
      const share = (w * h) / (innerWidth * innerHeight);
      if (share > 0 && (!stuck || share > stuck.share)) { stuck = { name: named(e), position: pos, share: Math.round(share * 1000) / 1000 }; }
    }
    return { side: sideBySide(), layout: document.documentElement.getAttribute('data-shep-layout'),
             frame: [Math.round(r.width), Math.round(r.height)], window: [innerWidth, innerHeight],
             scroll: [se.scrollWidth - se.clientWidth, se.scrollHeight - se.clientHeight], stuck };
  };
  const check = () => {
    const se = document.scrollingElement;
    return { overX: se.scrollWidth - se.clientWidth, regions: regions(), type: typeScale(), fields: fields(),
             labels: labels(), stage: stageHint(), choices: choices(), layout: layout(), floor: floorFacts(),
             unsafe: unsafe(), toasts: toastFacts() };
  };
  /* Each control drawn, focused as a keyboard focuses it (the caller pressed
     a key first, so a script's focus is :focus-visible): is anything but an
     overlay of another control over its centre, and is its focus cue (what
     its focus changes: outline, shadow, border or fill, its own or its
     select's box) at 3:1 against what is behind it? An `auto` outline is
     the browser's own ring, not a token: 0. What its focus changes is read
     from it unfocused: the caller's key press (or an earlier step) may have
     focused it already, and a look read while focused changes nothing (the
     T06 review: Training's Continue drawer's Close, its first control, read
     "none" though it draws a 3 px ring). Blurred, a script's focus stays
     :focus-visible (the keyboard's modality is kept). */
  const look = (e) => { const s = getComputedStyle(e);
    return { outline: s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) > 0
               ? [s.outlineStyle, s.outlineColor].join('|') : '',
             shadow: s.boxShadow, border: parseFloat(s.borderTopWidth) > 0 ? s.borderTopColor : '', fill: s.backgroundColor }; };
  const cue = (before, after, e) => {
    const bg = behind(e.parentElement), out = [];
    if (after.outline && after.outline !== before.outline) {
      const [style, colour] = after.outline.split('|');
      out.push(style === 'auto' ? 0 : ratio(colour, bg));
    }
    if (after.shadow !== before.shadow && after.shadow !== 'none') {
      const c = parse(after.shadow); if (c && c.a > 0.5) { out.push(ratio(c, bg)); }
    }
    if (after.border && after.border !== before.border) { out.push(ratio(after.border, bg)); }
    if (after.fill !== before.fill) { const c = parse(after.fill); if (c && c.a > 0.5) { out.push(ratio(c, bg)); } }
    return out;
  };
  const FOCUSABLE = 'a[href], button, input, textarea, select, summary, [tabindex]';
  const focusWalk = async (scope) => {
    const root = (scope && document.querySelector(scope)) || document;
    const controls = [...root.querySelectorAll(FOCUSABLE)].filter((c) => c.tabIndex >= 0 && !off(c)
      && drawn(c) && c.offsetWidth > 2 && c.offsetHeight > 2 && shown(c) && !c.closest('#shep-help-texts'));
    const covered = [], cues = [], sticky = [];
    const settled = (c, box) => Promise.all([...c.getAnimations(), ...(box === c ? [] : box.getAnimations())]
      .map((a) => a.finished.catch(() => null)));
    for (const c of controls) {
      const box = c.closest('.wrap:has(> .wrap-inner)') || c;
      if (c.contains(document.activeElement)) { document.activeElement.blur(); await settled(c, box); }
      const before = [look(c), look(box)];
      c.focus();
      if (document.activeElement !== c) { continue; }
      if (c.matches('.shep-i')) { await frame(); }        // its bubble placed
      // Its focus cue drawn to the end (Gradio's buttons move every property).
      await settled(c, box);
      const r = c.getBoundingClientRect(), what = named(c) + ' "' +
        (c.getAttribute('aria-label') || c.textContent || c.value || '').trim().slice(0, 24) + '"';
      if (r.bottom <= 0 || r.top >= innerHeight || r.right <= 0 || r.left >= innerWidth) {
        covered.push(what + ' out of view'); continue;
      }
      // A toast floats over the page on purpose (the owner's toast rule of 2026-12-09, PLAN §7): over
      // part of the focused control it is no finding; the control entirely hidden under toasts is
      // (WCAG 2.4.11, the shell steps the toasts aside then), read at the nine points below.
      const TOAST = '.toast-wrap';
      const top = document.elementsFromPoint(r.left + r.width / 2, r.top + r.height / 2).find((e) => !passing(e, c));
      if (top && !c.contains(top) && !top.contains(c) && !top.closest(TOAST)) { covered.push(what + ' under ' + named(top)); }
      // Anything sticky or fixed over any part of it in view (LR1d; the skill's §2), read at nine
      // points of that part: the box drawn there first, or a box it is in, is sticky or fixed
      // and does not hold the control.
      const v = viewPart(c, r);
      let toasted = 0;
      for (const [fx, fy] of [[0.1, 0.15], [0.5, 0.15], [0.9, 0.15], [0.1, 0.5], [0.5, 0.5], [0.9, 0.5], [0.1, 0.85], [0.5, 0.85], [0.9, 0.85]]) {
        if (v.width < 1 || v.height < 1) { break; }
        const t = document.elementsFromPoint(v.left + fx * v.width, v.top + fy * v.height).find((e) => !passing(e, c));
        if (!t || c.contains(t) || t.contains(c)) { continue; }
        if (t.closest(TOAST)) { toasted += 1; continue; }
        let k = t;
        while (k && k !== document.body && !(/^(sticky|fixed)$/.test(getComputedStyle(k).position) && !k.contains(c))) { k = k.parentElement; }
        if (k && k !== document.body) { sticky.push(`${what} under the ${getComputedStyle(k).position} ${named(k)}`); break; }
      }
      if (toasted === 9) { covered.push(what + ' entirely hidden under a toast'); }
      const ratios = [...cue(before[0], look(c), c), ...(box === c ? [] : cue(before[1], look(box), box))];
      if (!ratios.length || Math.max(...ratios) < 3) { cues.push(what + ' ' + (ratios.length ? Math.max(...ratios) : 'none')); }
    }
    if (document.activeElement && document.activeElement !== document.body) { document.activeElement.blur(); }
    // The overlays the walk opened close on their own (the bubble's hide, a list's fade).
    for (let i = 0; i < 60; i++) {
      const bubble = document.getElementById('shep-help-bubble');
      if ((!bubble || bubble.hidden) && !document.querySelector('ul.option-list')) { break; }
      await frame();
    }
    return { n: controls.length, covered, cues, sticky };
  };
  /* A repeated fact (the skill's §12, INT-AUDIT): each fingerprint drawn on
     the page shown (the shared digest value's 12 hex digits,
     `renderers.fingerprint_value`) and how many times its digits are in the
     page's visible text, a full 64-digit value or a plain mention included. */
  const repeats = () => {
    const { tab } = shownPage(), root = tab || document.body, text = root.innerText;
    const facts = new Set([...root.querySelectorAll('code.shep-fpv')].filter((e) => drawn(e) && shown(e))
      .map((e) => e.textContent.trim()).filter((t) => /^[0-9a-f]{12}$/.test(t)));
    return Object.fromEntries([...facts].map((f) => [f, text.split(f).length - 1]).filter(([, n]) => n > 0));
  };
  /* The top of each drawn element `sel` matches, rounded: values that should
     stand on one line (a row of result tiles) compared by their tops. */
  const tops = (sel) => [...document.querySelectorAll(sel)].filter(drawn)
    .map((e) => Math.round(e.getBoundingClientRect().top));
  /* An element's own text as drawn: how many lines it takes and where its
     last line ends (a field label's words against the control after it). */
  const textBox = (el) => {
    if (!el || !drawn(el)) { return null; }
    const range = document.createRange();
    range.selectNodeContents(el);
    const rects = [...range.getClientRects()].filter((r) => r.width > 0);
    if (!rects.length) { return null; }
    const lines = new Set(rects.map((r) => Math.round(r.top)));
    const last = rects.reduce((a, b) => (b.top > a.top + 1 || (Math.abs(b.top - a.top) <= 1 && b.right > a.right) ? b : a));
    return { lines: lines.size, right: Math.round(last.right), top: Math.round(rects[0].top) };
  };
  /* A block's words as drawn, the one way a walk's fact reader reads words:
     its innerText, trimmed, never the words of a Gradio status tracker that
     is not drawn. While an event that writes a block is in flight, Gradio
     keeps its tracker among the block's children even when the event hides
     its progress (the class `hide`, opacity 0, a 0 px box), and the
     tracker's timer ("0.2s") is in the block's innerText though nothing of
     it is seen (V-24). A tracker Gradio draws (a shown timer, a failed
     event's red "Error") is read like any other words (the review of
     6a14d6b, R3-2: every tracker was skipped, so a check of such a block
     passed on nothing). With an undrawn tracker inside, the words are those
     of the block's other children, each as drawn (one not drawn says
     nothing, as in innerText; one drawn as `display: contents` by its own). */
  const TRACKER = '[data-testid="status-tracker"]';
  const undrawn = (t) => {
    const box = t.getBoundingClientRect();
    return t.classList.contains('hide') || +getComputedStyle(t).opacity === 0
      || box.width < 1 || box.height < 1;
  };
  const words = (el) => {
    if (!el || (el.matches(TRACKER) && undrawn(el))) { return ''; }
    if (![...el.querySelectorAll(TRACKER)].some(undrawn)) { return el.innerText.trim(); }
    return [...el.childNodes].map((n) => {
      if (n.nodeType === Node.TEXT_NODE) { return n.data.trim(); }
      if (n.nodeType !== Node.ELEMENT_NODE) { return ''; }
      return drawn(n) || getComputedStyle(n).display === 'contents' ? words(n) : '';
    }).filter((t) => t).join('\n');
  };
  window.__shepLook = { parse, ratio, behind, shown, typeScale, fields, labels, pseudo, topAt,
                        shownPage, regions, stageHint, choices, check, focusWalk, repeats, tops, textBox,
                        words, layout, floorFacts, startOf, sameEdge, docScrolls, sideBySide, relations,
                        cueX, scrollRegions, scrollPos, scrollKeyPrep, wheelPoint, trapPrep, trapRead,
                        scrollBack, unsafe, formState, stateDiff, toggles, toggleAt, toggleMark, toggleFocus, reflowPrep,
                        reflowRead, scrollsSave, scrollsRestore, wheelSnap, wheelTaken, textFloor, tabPrep,
                        tabStep, tabEnd, homeFrom, homeDone };
})();
"""


def _d8_words() -> str:
    """D8's conditions in its own short words (`chips.D8_SHORT`, the header chip's), for
    `LOOK_JS`'s ``reason-repeat``: read from the chips' one table, never written here again."""
    from src.webui.components.chips import D8_SHORT

    return json.dumps(sorted(D8_SHORT.values()))


LOOK_JS = LOOK_JS.replace("__D8_WORDS__", _d8_words())


#: The representative windows (D08), all at or above the display floor
#: (`style.FLOOR_WIDTH` x `FLOOR_HEIGHT`, the owner's decision of 2026-11-23;
#: a window below it is drawn at its own size, LR2g, the layout walk's ``floor``):
#: the owner's, 1280 wide, short and wide, a laptop's (1366 x 768), a tall
#: one (stacked: no wider than tall), and the floor itself.
UI_SIZES = ((1850, 960), (1280, 900), (1920, 720), (1366, 768), (1440, 1600), (1280, 720))

#: PLAN_TEST_RESULTS §6's layout acceptance windows the representative ones
#: leave out (PTR-LAYOUT), at or above the floor: 1440 x 900, 1707 x 870 (a
#: 2560 x 1440 screen at 150 %), 1920 x 1080, 2560 x 1600 and 3840 x 2160
#: (zoom changes the CSS viewport; a high-DPI screen only the device pixels
#: per CSS pixel: `walk_ui`'s ``device_scale``). A 1080 x 1920 portrait
#: screen takes the stacked arrangement (`LAYOUT_SIZES` walks it); a 1920 x 1080
#: window at 200 % (960 x 540) is below the display floor, stacked at its own size.
PTR_SIZES = ((1440, 900), (1707, 870), (1920, 1080), (2560, 1600), (3840, 2160))

#: A request D8 refuses as forwarded by a proxy (`walk_ui`'s ``headers``): the
#: walk of a read-only viewer on a service in mode M1, on this machine.
READ_ONLY_HEADERS = {"X-Forwarded-For": "203.0.113.7"}

#: Every page, by the id its tab button carries (``shep-tab-<id>-button`` for
#: level 1, ``shep-page-<id>-button`` under Research).
UI_PAGES = ("clinical", "datasets", "training", "finetune", "test", "models", "settings")

#: **The scroll relation, by real keys, the wheel and Tab** (LR1c; the skill's §2 and §12,
#: "verified independently"): a Node function, ``scrollWalk(page)``, the walk (`UI_WALK_JS`) and a
#: rule's self-test run after a stop's screenshot. For each region that scrolls now
#: (`LOOK_JS`' ``scrollRegions``: the document where it scrolls, and each box in each axis it
#: scrolls in), with Playwright's cross-browser keyboard and mouse:
#:
#: - **keys**: the focus put where the keyboard reaches the region (`LOOK_JS`' ``scrollKeyPrep``:
#:   the region itself, a focus stop the browser makes of a scroller with none inside, else its
#:   first control, a field last; the document with nothing focused), then PageDown (ArrowRight
#:   sideways; PageUp or ArrowLeft at its end): ``moved``, ``still``, or ``no focus stop``;
#: - **wheel**: the wheel turned over a point whose wheel scrolls it (``wheelPoint``): ``moved``,
#:   ``still``, or ``covered`` with what lies over it;
#: - **trap**: Tab from its last control, where a control follows it in the document: null when
#:   focus left it, else what holds focus;
#:
#: each read once the region holds still for two frames (a smooth scroll ends), every scroll put
#: back and the focus taken away after each (``scrollBack``). What it returns is the stop's
#: ``scroll``; `layout_findings`' ``scroll-relation`` reads it.
SCROLL_WALK_JS = r"""
const scrollWalk = async (page) => {
  const L = (fn, ...a) => page.evaluate(([f, args]) => window.__shepLook[f](...args), [fn, a]);
  const frames = (n) => page.evaluate((k) => new Promise((done) => {
    let i = 0; const f = () => (++i >= k ? done() : requestAnimationFrame(f)); requestAnimationFrame(f); }), n);
  // Where region `i` comes to rest: the same for three frames in a row, read after six at least
  // (a wheel's or a key's scroll starts a frame or two after the event and may run smooth).
  const still = async (i) => {
    let last = null, same = 0, p = null;
    for (let k = 0; k < 60; k++) {
      await frames(1);
      p = await L('scrollPos', i);
      if (last !== null && Math.abs(p.at - last) < 0.5) { if (++same >= 3 && k >= 6) { return p; } } else { same = 0; }
      last = p.at;
    }
    return p;
  };
  // Every scroll put back and the focus taken away, then what the page does about it settled
  // (a region's layout pass measures again at its top) before the next probe.
  const back = async () => {
    await L('scrollBack');
    await page.waitForFunction(() => { const b = document.getElementById('shep-help-bubble');
      return !b || b.hidden || getComputedStyle(b).visibility === 'hidden'; }, null, { timeout: 3000 }).catch(() => {});
    await frames(6);
  };
  const regions = await L('scrollRegions');
  const out = [];
  for (const r of regions) {
    const seen = { name: r.name, axis: r.axis };
    const start = await L('scrollPos', r.i), atEnd = start.at >= start.end - 1;
    const prep = await L('scrollKeyPrep', r.i);
    seen.how = prep.how;
    if (prep.how === null) { seen.keys = 'no focus stop'; } else {
      await page.keyboard.press(r.axis === 'y' ? (atEnd ? 'PageUp' : 'PageDown') : (atEnd ? 'ArrowLeft' : 'ArrowRight'));
      const now = await still(r.i);
      seen.keys = Math.abs(now.at - start.at) > 1 ? 'moved' : 'still';
    }
    await back();
    const pt = await L('wheelPoint', r.i);
    if (pt && pt.covered) { seen.wheel = `covered (${pt.covered})`; } else if (pt) {
      const s0 = await L('scrollPos', r.i), d = s0.at >= s0.end - 1 ? -120 : 120;
      // The pointer brought over it first, a frame or two before the wheel (as a hand moves, then
      // turns the wheel): a wheel sent at once after a move from afar was lost at a first stop.
      await page.mouse.move(pt.x, pt.y, { steps: 4 });
      await frames(2);
      await L('wheelSnap', pt.x, pt.y);
      await page.mouse.wheel(r.axis === 'x' ? d : 0, r.axis === 'y' ? d : 0);
      let now = await still(r.i);
      seen.wheel = Math.abs(now.at - s0.at) > 1 ? 'moved' : 'still';
      if (seen.wheel === 'still') {
        // The box the turn went to instead (put back), then a second turn after the first
        // gesture has ended: Chromium latches a gesture to the first box under the pointer that
        // can scroll at all (one with a pixel or less to give takes the whole turn), and the next
        // gesture goes on to the region. A reader's first turn there is lost: `scroll_lines`
        // reports it (the review of LR1: it was kept as a raw fact no rule read).
        const taken = await L('wheelTaken', r.i);
        if (taken) { seen.wheelTakenBy = taken; }
        await page.waitForTimeout(400);
        await page.mouse.wheel(r.axis === 'x' ? d : 0, r.axis === 'y' ? d : 0);
        now = await still(r.i);
        if (Math.abs(now.at - s0.at) > 1) { seen.wheel = 'moved'; seen.wheelFirstLost = true; }
      }
      seen.wheelAt = { x: Math.round(pt.x), y: Math.round(pt.y), over: pt.over, from: s0.at, to: now.at, end: s0.end,
                       ...(pt.brought ? { brought: true } : {}) };
      await back();
    }
    // Tab from its last control, as many times as it holds focus stops (a stop the region draws
    // unseen, a styled box's own input, counts too): focus must leave it before they run out.
    const last = await L('trapPrep', r.i);
    if (last) {
      let got = null;
      for (let k = 0; k <= last.stops + 1; k++) {
        await page.keyboard.press('Tab');
        await frames(1);
        got = await L('trapRead', r.i);
        if (got.left) { break; }
      }
      seen.trap = got.left ? null : `Tab from its last control ${last.name} stays in it after ${last.stops + 2} presses (now ${got.now})`;
      await back();
    }
    out.push(seen);
  }
  await page.mouse.move(1, 1);
  await L('scrollBack');
  // The overlays a focus opened close on their own (the help bubble's hide).
  await page.waitForFunction(() => { const b = document.getElementById('shep-help-bubble');
    return (!b || b.hidden) && !document.querySelector('ul.option-list'); }, null, { timeout: 3000 }).catch(() => {});
  return out;
};
"""


#: **A fold or a Details toggle keeps what the reader entered, chose and focused** (LR1d; the
#: skill's §2 and §12, an operation that goes wrong): a Node function, ``toggleWalk(page, wait,
#: n)``, the walk runs after a stop's screenshot: each of the first `n` toggles seen in view
#: (`LOOK_JS`' ``toggles``) clicked where it is drawn with Playwright's mouse, the page's answer
#: awaited (`wait`), then clicked again; after each click every field's value and tick and what
#: is selected must be as before (``stateDiff``) and the focus on the toggle (``toggleFocus``).
#: What it returns is the stop's ``toggles``; `layout_findings`' ``toggle-keeps`` reads it.
TOGGLE_WALK_JS = r"""
const toggleWalk = async (page, wait, n) => {
  const L = (fn, ...a) => page.evaluate(([f, args]) => window.__shepLook[f](...args), [fn, a]);
  const found = await L('toggles', n || 3);
  // Every box's scroll noted, to be put back: `toggleAt` scrolls each toggle into view.
  await L('scrollsSave');
  const out = [];
  for (const t of found) {
    const before = await L('formState'), seen = { name: t.name, changed: [], focus: [] };
    for (const step of ['opened', 'closed again']) {
      const at = await L('toggleAt', t.i);
      if (!at) {
        seen.gone = step;
        if (step === 'closed again') {
          // A toggle that hides itself as it opens (a Change… whose box takes its place, Data
          // locations' rows) cannot be clicked again: the walk closes what it opened the reader's
          // other way, Escape, so no stop after this one is measured with it open (LR1's pass
          // condition: the next stop's reads saw the row the walk had left open). One Escape does
          // not close either is left open, and said (`toggle-keeps`).
          await page.keyboard.press('Escape');
          await wait();
          if (await L('toggleAt', t.i)) { seen.closedBy = 'Escape'; } else { seen.left = 'open'; }
        }
        break;
      }
      await L('toggleMark');
      await page.mouse.click(at.x, at.y);
      await wait();
      const now = await L('formState');
      const changed = await page.evaluate(([a, b]) => window.__shepLook.stateDiff(a, b), [before, now]);
      seen.changed.push(...changed.map((c) => `${step}: ${c}`));
      const f = await L('toggleFocus', t.i);
      if (!f.kept) { seen.focus.push(`${step}: the focus went to ${f.now}`); }
    }
    out.push(seen);
  }
  await page.evaluate(() => { const a = document.activeElement;
    if (a && a !== document.body) { a.blur(); } window.scrollTo(0, 0); });
  await L('scrollsRestore');
  return out;
};
"""


#: **Tab reaches every enabled control** (the review of LR1; the skill's §12, "focus lost: not
#: reachable by Tab"): a Node function, ``tabWalk(page)``, the walk runs after a stop's focus walk:
#: the real Tab pressed from the page's start (`LOOK_JS`' ``tabPrep``), one press at a time, until
#: the focus has gone round the page once (``tabStep``; the recheck of LR1, R2-TAB-1: a budget of
#: presses made the verdict hang on the walk's order), within a bound that only stops a page that
#: never goes round (then ``cycled`` is false: not measured, never "never reached"). ``tabEnd``
#: names the controls focus never landed on and the option lists the real Tab left drawn after it
#: left their select (``leftOpen``, Gradio 6.30's lists), closes those again so no stop after this
#: one is measured with them open, puts every scroll back, and names a list it could not close
#: (``stuck``). What it returns is the stop's ``focus.tab``; `ui_findings`' ``tab-reach`` and
#: ``left-open`` read it.
TAB_WALK_JS = r"""
const tabWalk = async (page) => {
  const prep = await page.evaluate(() => window.__shepLook.tabPrep());
  let pressed = 0;
  while (pressed < prep.cap) {
    await page.keyboard.press('Tab');
    pressed += 1;
    if ((await page.evaluate(() => window.__shepLook.tabStep())).done) { break; }
  }
  const got = await page.evaluate(() => window.__shepLook.tabEnd());
  return { ...got, pressed, cap: prep.cap };
};
"""


#: The walk (`walk_ui`): one browser, one page, the stops in order (a stop with
#: ``"focus": false`` records no focus walk: a layout measure's own walks). A stop
#: sets the window, opens its page if another is shown (a click, the tab
#: selected, the page's requests answered), waits until what the page draws
#: holds still for three frames and records the caller's `extra`; unless it
#: says ``"check": false`` it also records ``check()``, a screenshot (with a
#: directory for them) and ``focusWalk()`` (after one Tab press, so focus is
#: a keyboard's); a stop with ``options`` then opens each select drawn and
#: reads its options' words. A stop with ``open`` (``{"click": opener,
#: "shown": drawer, "close": its close}``, and ``"pick"``/``"picked"``: a
#: row to choose in it and what shows it was chosen) opens that drawer
#: before it measures, chooses that row, walks focus inside the drawer only
#: (the panels it covers are not its measure) and closes it again after (an
#: ``open`` with no ``close``, a row chosen on the page itself, stays). A
#: stop with ``diagnose`` (``{"hpo": terms, "top_k": n, "rows": n}``) runs a
#: diagnosis on Diagnosis first and waits for its rows to be drawn; the
#: result stays for the stops after it. A checked stop also records
#: ``repeats`` (each fingerprint drawn and how many times the page's text
#: says it, `repeat_problems`); ``tag`` names the stop and its screenshot apart.
#: A stop with ``act`` (a list of steps: ``{"click": selector}``, ``{"fill":
#: selector, "value": words}``, ``{"wait": selector}``, with ``"text"``: words
#: it must come to hold, or ``{"top": true}``: every region scrolled back to its
#: top, as the reader first sees it; ``{"reveal": selector}`` scrolls its region
#: to show that element) takes them in
#: order once its page is shown and settled, each
#: step's requests answered before the next, so a state reached by acting on
#: the page (a view switched to, a row chosen, a form opened and filled) is
#: measured as the reader sees it; what they leave stays for the
#: stops after it. The walk's browser sends `walk_ui`'s ``headers`` with every request
#: (`READ_ONLY_HEADERS`: a read-only viewer), at its ``device_scale``.
#: **What a walk does for its condition, and reads back** (LR1e; `conditions`, the PLAN's §5.1):
#: ``window.__shepCondition``, an init script beside `LOOK_JS`. ``apply(cond)`` at each stop, after its
#: steps and before it settles: the injected style kept last in the head (`conditions.SPACING_CSS`,
#: `DEJAVU_CSS`), every declared font size doubled by a sheet made from the page's own (``doubleType``:
#: each rule that sets one in px or by a custom property, its doubled value at its own priority, the
#: root at 200 % for rem),
#: and the Chinese stand-ins (``words``: one label, one phrase, one message of the page shown, each its
#: first worded text replaced by 0.55 CJK characters a letter, about the room a translation takes). ``read(cond)``: what the browser did, never what was asked (`conditions.condition_problems`):
#: the device scale and the viewport, the browser's default font size (``medium`` on a probe), the
#: family, size and spacings of the shown page's first sans text, the served Plex's faces and their
#: state, the injected style, the doubled type (a text's size with the sheet off and on), the runtime
#: footer's words (``shep-rt``) and the stretched names found in the page's text.
CONDITION_JS = r"""
(() => {
  const L = () => window.__shepLook;
  const drawn = (e) => !!e && e.getClientRects().length > 0 && getComputedStyle(e).visibility !== 'hidden';
  const MONO = 'code, pre, .shep-mono, .shep-fpv, .shep-full';
  const scope = () => (L().shownPage().tab || document.body);
  // The first drawn text of `root` with a word in it (two letters: never a status mark alone),
  // in the sans type where `sans` says so.
  const firstText = (root, sans) => {
    const wk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let n = wk.nextNode(); n; n = wk.nextNode()) {
      const p = n.parentElement;
      if (/\p{L}{2}/u.test(n.data) && p && drawn(p) && !(sans && p.closest(MONO))) { return n; }
    }
    return null;
  };
  const restyle = (css) => {
    let s = document.getElementById('shep-condition-style');
    if (!s) { s = document.createElement('style'); s.id = 'shep-condition-style'; }
    s.textContent = css;
    document.head.appendChild(s);
  };
  /* **Each declared size doubled once** (the review of LR1: a custom property in rem was doubled
     by its rule and again by the root's 200 %, 4x): the root's size is doubled (200 %), so what
     follows it (rem) or its parent (em, %) doubles through it; an absolute size (px, pt, a
     keyword) is doubled where it is declared, a custom property's by what it holds, read on an
     element its rule draws (custom properties' values are their own scope's). */
  const RELATIVE = /\d\s*(r?em|%|ex|ch|r?lh|cap|ic)\b|\b(larger|smaller|inherit)\b/;
  const ABSOLUTE = /\d\s*(px|pt|pc|in|cm|mm|q)\b|^\s*(xx-small|x-small|small|medium|large|x-large|xx-large|xxx-large)\s*$/i;
  const resolved = (v, el) => {
    const cs = getComputedStyle(el || document.documentElement);
    let out = v;
    for (let k = 0; k < 6 && /var\(/.test(out); k++) {
      out = out.replace(/var\(\s*(--[\w-]+)\s*(?:,\s*([^()]*))?\)/g, (m, name, fb) => cs.getPropertyValue(name).trim() || (fb || '').trim());
    }
    return out;
  };
  const doubles = (v, el) => { const w = /var\(/.test(v) ? resolved(v, el) : v; return !RELATIVE.test(w) && ABSOLUTE.test(w); };
  const drawnBy = (selector) => {
    try { return document.querySelector(selector.replace(/::?(before|after|placeholder|marker|selection|first-line|first-letter)\b/g, '')); }
    catch (e) { return null; }
  };
  const typeSheet = () => {
    const own = document.getElementById('shep-condition-type'), rules = [];
    const visit = (list) => {
      for (const r of list) {
        if (r.type === CSSRule.MEDIA_RULE && !matchMedia(r.conditionText).matches) { continue; }
        if (r.type === CSSRule.STYLE_RULE) {
          const v = r.style.getPropertyValue('font-size');
          if (v && doubles(v, drawnBy(r.selectorText))) {
            rules.push(`${r.selectorText} { font-size: calc(2 * (${v}))${r.style.getPropertyPriority('font-size') ? ' !important' : ''}; }`);
          }
        }
        if (r.cssRules) { visit(r.cssRules); }
      }
    };
    for (const sheet of document.styleSheets) {
      if (own && sheet.ownerNode === own) { continue; }
      try { visit(sheet.cssRules); } catch (e) { /* another origin's sheet: none is the page's */ }
    }
    rules.push('html:not(#shep-condition-none) { font-size: 200% !important; }');
    return rules;
  };
  const inline = new WeakMap();
  const doubleType = () => {
    let s = document.getElementById('shep-condition-type');
    if (!s) { s = document.createElement('style'); s.id = 'shep-condition-type'; }
    s.disabled = false;
    s.textContent = typeSheet().join('\n');
    document.head.appendChild(s);
    let styled = 0;
    for (const e of document.querySelectorAll('[style*="font-size"]')) {
      const v = e.style.getPropertyValue('font-size'), was = inline.get(e);
      if (!v || (was && was.to === v) || !doubles(v, e)) { continue; }
      const to = `calc(2 * (${v}))`;
      inline.set(e, { from: v, to });
      e.style.setProperty('font-size', to, e.style.getPropertyPriority('font-size'));
      styled += 1;
    }
    return styled;
  };
  const POOL = '训练运行名称需要先设置工作区文件夹然后选择数据集再开始模型结果比较导出导入检查状态';
  const zh = (n, end) => { let t = ''; while (t.length < n) { t += POOL; } return t.slice(0, Math.max(2, n)) + end; };
  const standIns = () => {
    const root = scope(), put = [];
    const pick = {
      label: (ok) => [...root.querySelectorAll('[data-testid="block-info"]')]
        .find((e) => ok(e) && drawn(e) && e.textContent.trim()),
      phrase: (ok) => {
        for (const c of root.querySelectorAll('button:disabled, [aria-disabled="true"]')) {
          for (const id of (c.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean)) {
            const w = document.getElementById(id);
            if (ok(w) && drawn(w) && w.textContent.trim()) { return w; }
          }
        }
        return [...root.querySelectorAll('.shep-why')].find((e) => ok(e) && drawn(e) && e.textContent.trim());
      },
      // A notice's or a reason's words, a status line, an empty state; else the page's first
      // sentence of a paragraph (a message every page has).
      message: (ok) => [...root.querySelectorAll('.shep-nb-text, .shep-reason, [role="status"], .shep-empty, '
                                                 + '.shep-bar-note')].find((e) => ok(e) && drawn(e) && e.textContent.trim())
        || [...root.querySelectorAll('p')].find((e) => ok(e) && drawn(e) && /(\p{L}.*){20}/su.test(e.textContent)),
    };
    // Three places apart: none inside another (a phrase can hold its notice's words).
    const taken = [], apart = (e) => !!e && !taken.some((t) => t.contains(e) || e.contains(t));
    for (const [role, find] of Object.entries(pick)) {
      const el = find(apart), n = el && firstText(el, false);
      if (!n) { continue; }
      taken.push(el);
      const from = n.data.trim();
      n.data = zh(Math.round(from.length * 0.55), role === 'message' ? '。' : '');
      put.push({ role, at: el.id ? '#' + el.id : el.tagName.toLowerCase() + '.' + String(el.className).split(/\s+/)[0],
                 from: from.slice(0, 60), to: n.data });
    }
    return put;
  };
  let words = [];
  const apply = (cond) => {
    if (!cond) { return; }
    if (cond.css) { restyle(cond.css); }
    if (cond.doubleType) { doubleType(); }
    if (cond.words) { words = standIns(); }
  };
  const read = (cond) => {
    const probe = document.createElement('div');
    probe.style.cssText = 'position:absolute;visibility:hidden;font-size:medium';
    document.body.appendChild(probe);
    const medium = getComputedStyle(probe).fontSize;
    probe.remove();
    const n = firstText(scope(), true), el = n && n.parentElement, cs = el && getComputedStyle(el);
    const out = { dpr: devicePixelRatio, inner: [innerWidth, innerHeight], medium,
                  text: cs && { at: el.id ? '#' + el.id : el.tagName.toLowerCase(), family: cs.fontFamily,
                                size: cs.fontSize, letter: cs.letterSpacing, word: cs.wordSpacing, line: cs.lineHeight },
                  plex: [...document.fonts].filter((f) => f.family.replace(/["']/g, '') === 'IBM Plex Sans')
                    .map((f) => `${f.weight} ${f.status}`),
                  style: !!document.getElementById('shep-condition-style'), words };
    const rt = document.querySelector('.shep-rt');
    out.footer = rt ? rt.textContent.replace(/\s+/g, ' ').trim() : null;
    const sheet = document.getElementById('shep-condition-type');
    if (cond && cond.doubleType && sheet && el) {
      // The sizes of several roles' text (the review of LR1: one element read could pass while
      // others were 4x): the page's first words, a field's label, a heading, a button, a table
      // cell, a reason or a notice, and a code token, each without the sheet and with it.
      const root = scope(), seen = new Set(), samples = [el];
      for (const sel of ['[data-testid="block-info"]', 'h1, h2, h3, h4', 'button', 'td, th', '.shep-reason, .shep-nb-text',
                         'code, .shep-mono']) {
        const t = [...root.querySelectorAll(sel)].find((e) => drawn(e) && /\p{L}{2}/u.test(e.textContent || ''));
        if (t) { samples.push(t); }
      }
      const at = (e) => (e.id ? '#' + e.id : e.tagName.toLowerCase() + (e.classList[0] ? '.' + e.classList[0] : ''));
      const sizes = (on) => { sheet.disabled = !on; return samples.map((e) => getComputedStyle(e).fontSize); };
      const before = sizes(false), after = sizes(true);
      out.doubled = { rules: sheet.textContent.split('\n').length, at: out.text.at, before: before[0], after: after[0],
                      roles: samples.map((e, i) => ({ at: at(e), before: before[i], after: after[i] }))
                        .filter((r) => !seen.has(r.at) && seen.add(r.at)) };
    }
    if (cond && cond.names && cond.names.length) {
      const all = document.body.textContent;
      out.names = Object.fromEntries(cond.names.map((x) => [x, all.includes(x)]));
    }
    return out;
  };
  window.__shepCondition = { apply, read };
})();
"""


UI_WALK_JS = r"""
// The engine (`WALK_BROWSER_ENV`): Playwright's Chromium unless the caller names Firefox (or
// WebKit); every verdict uses Playwright's cross-browser API and the page's DOM, no
// Chromium-only protocol call, so the same walk runs where that engine is installed.
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const fs = require('fs');
const QUEUE_JS = __QUEUE_JS__, LOOK_JS = __LOOK_JS__, EXTRA = __EXTRA_JS__, HEADERS = __HEADERS__,
      SCALE = __SCALE__, PATHS = __PATHS__, CONDITION_JS = __CONDITION_JS__, COND = __CONDITION__,
      TAB_LABELS = __TAB_LABELS__;
__SCROLL_WALK__
__TOGGLE_WALK__
__TAB_WALK__
(async () => {
  const stops = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
  const contextOptions = { viewport: { width: stops[0].size[0], height: stops[0].size[1] }, deviceScaleFactor: SCALE,
                    ...(HEADERS ? { extraHTTPHeaders: HEADERS } : {}) };
  // A stop's condition (LR1e, `conditions`): the device scale is the context's (a zoom step's
  // equivalent window); the browser's default font size is its profile's, so that walk runs in a
  // persistent context of its own: Chromium's full build in headless mode reads
  // ``webkit.webprefs.default_font_size`` from the profile's Preferences (its headless shell does
  // not), its singleton socket in a temporary folder short enough for a socket's path
  // (``COND.socketDir``); Firefox its ``font.size.*`` preferences.
  let browser = null, context;
  if (COND && COND.fontSize) {
    const name = process.env.SHEP_WALK_BROWSER || 'chromium';
    if (name === 'chromium') {
      fs.mkdirSync(`${COND.profile}/Default`, { recursive: true });
      fs.writeFileSync(`${COND.profile}/Default/Preferences`, JSON.stringify({ webkit: { webprefs: {
        default_font_size: COND.fontSize, default_fixed_font_size: Math.round(COND.fontSize * 13 / 16) } } }));
      context = await ENGINE.launchPersistentContext(COND.profile, { ...contextOptions, channel: 'chromium', headless: true,
                                                                     env: { ...process.env, TMPDIR: COND.socketDir } });
    } else {
      context = await ENGINE.launchPersistentContext(COND.profile, { ...contextOptions, firefoxUserPrefs: {
        'font.size.variable.x-western': COND.fontSize, 'font.size.monospace.x-western': Math.round(COND.fontSize * 13 / 16) } });
    }
  } else {
    browser = await ENGINE.launch();
    context = await browser.newContext(contextOptions);
  }
  // The engine and its version each stop names (the review of LR1: a Firefox stop and a
  // Chromium one were alike in the report).
  const launched = browser || context.browser();
  const ENGINE_SEEN = `${ENGINE.name()}${launched ? ' ' + launched.version() : ''}`;
  const page = context.pages()[0] || await context.newPage();
  await page.addInitScript(QUEUE_JS);
  await page.addInitScript(LOOK_JS);
  await page.addInitScript(CONDITION_JS);
  if (COND && COND.css) {
    await page.addInitScript((css) => { const put = () => { const s = document.createElement('style');
      s.id = 'shep-condition-style'; s.textContent = css; document.head.appendChild(s); };
      if (document.head) { put(); } else { document.addEventListener('DOMContentLoaded', put); } }, COND.css);
  }
  // The service's own folders, for `LOOK_JS`' unsafe output (`walk_ui`'s ``server_paths``).
  if (PATHS) { await page.addInitScript((p) => { window.__shepServerPaths = p; }, PATHS); }
  // None of the page's own requests asked or answered over a window of frames (`QUEUE_JS`'
  // `hold` and `held`: ten in a row, and as long as ten take at 60 a second): a page's opening
  // chain (`.then` after `.then`, each joined a moment after the one before is answered) is
  // idle for an instant between two of its events, and a stop measured there missed what its
  // last event drew (the L7 rules: Fine-tune's reason beside its disabled Start, drawn late in
  // the chain). The shell timers' polls, which tick whatever the page shows, are no part of it
  // (`QUEUE_JS`' `background`): a wait for no request at all never fitted between two ticks at
  // 5 frames a second (UI-SW-ER1).
  // A wait that runs out names where the walk was (`at`: the stop, its page and size, and the
  // step) and what the page still had unanswered (each listener by its fn_index, and whether a
  // timer asked it), so a walk that fails says which part of it failed, never only that it
  // timed out.
  let at = 'the page load';
  const idle = async () => {
    await page.evaluate(() => { if (window.__shepQueue) { window.__shepQueue.hold(); } });
    try {
      await page.waitForFunction(() => !!window.__shepQueue && window.__shepQueue.held(),
                                 null, { timeout: 60000, polling: 'raf' });
    } catch (e) {
      const q = await page.evaluate(() => { const Q = window.__shepQueue;
        const now = performance.now(), by = (x) => (x.background ? 'background' : 'own');
        return Q && { inflight: Q.inflight, fonts: document.fonts.status,
                      held: Q.window && { frames: Q.window.frames, ms: Math.round(now - Q.window.from) },
                      direct: Q.directs.map((d) => [d.fn_index, Math.round(now - d.t0), Q.took[d.fn_index] || [], by(d)]),
                      joins: Q.joins.filter((j) => j.event_id === null || !(j.event_id in Q.done))
                        .map((j) => [j.fn_index, j.event_id === null ? 'not joined' : 'not answered', by(j)]) }; })
        .catch(() => null);
      // And how the page runs then, over 3 s: its frames' gaps, how many of them had none of its
      // own requests unanswered, and how many elements it holds (a frame never drawn is a busy
      // main thread).
      const run = await page.evaluate(() => new Promise((done) => {
        // What changes in the page meanwhile, most changed first (a mark set over and over).
        const seen = {}, mo = new MutationObserver((records) => { for (const r of records) {
          const t = r.target.nodeType === 1 ? r.target : r.target.parentElement;
          const key = `${(t && (t.id || String(t.className).slice(0, 40))) || '?'}:${r.attributeName || r.type}`;
          seen[key] = (seen[key] || 0) + 1; } });
        mo.observe(document.documentElement, { subtree: true, attributes: true, childList: true, characterData: true });
        const gaps = []; let quiet = 0, last = performance.now(); const start = last;
        const f = (t) => { gaps.push(t - last); last = t;
          if (window.__shepQueue && window.__shepQueue.ownIdle()) { quiet += 1; }
          if (t - start < 3000) { requestAnimationFrame(f); } else {
            gaps.sort((a, b) => a - b); mo.disconnect();
            done({ frames: gaps.length, quiet, p50: Math.round(gaps[gaps.length >> 1]), max: Math.round(gaps[gaps.length - 1]),
                   elements: document.getElementsByTagName('*').length,
                   changed: Object.entries(seen).sort((a, b) => b[1] - a[1]).slice(0, 8) }); } };
        requestAnimationFrame(f); })).catch(() => null);
      throw new Error(`${e.message} at ${at}, unanswered: ${JSON.stringify(q)}, running: ${JSON.stringify(run)}`);
    }
  };
  // What the page draws holds still: the same at three frames in a row, read at every frame (a
  // reading every other frame saw a page that changes at every frame as still: the L8 LOOK5's
  // L8-1, Training's fold opening and closing with no input, passed every walk unseen). The
  // frames waited (``frames``), or -1 when it never held still in 120, with what kept changing
  // (`layout_problems`' ``settle``).
  const settle = () => page.evaluate(async () => {
    const sign = () => { const { panels } = window.__shepLook.shownPage(), se = document.scrollingElement;
      return [['arrangement', document.documentElement.getAttribute('data-shep-layout')],
              ['document width', se.scrollWidth], ['document height', se.scrollHeight],
              ...panels.map((p) => { const r = p.getBoundingClientRect();
                return [`#${p.id || p.className}`, [r.left, r.top, r.width, r.height].join(',')]; })]; };
    const key = (s) => s.map((p) => p.join('=')).join('|');
    let last = null, same = 0;
    const moved = new Set();
    for (let i = 0; i < 120; i++) {
      await new Promise((r) => requestAnimationFrame(r));
      const now = sign();
      same = last && key(now) === key(last) ? same + 1 : 0;
      if (same >= 2) { return { frames: i }; }
      if (last) { now.forEach((p, k) => { if (!last[k] || String(p[1]) !== String(last[k][1])) { moved.add(p[0]); } }); }
      last = now;
    }
    // The marks set over and over meanwhile, most set first (over one more second).
    const seen = {}, mo = new MutationObserver((records) => { for (const r of records) {
      const t = r.target.nodeType === 1 ? r.target : r.target.parentElement;
      const at = `${(t && (t.id ? '#' + t.id : String(t.className).slice(0, 40))) || '?'}:${r.attributeName || r.type}`;
      seen[at] = (seen[at] || 0) + 1; } });
    mo.observe(document.documentElement, { subtree: true, attributes: true, childList: true, characterData: true });
    await new Promise((r) => setTimeout(r, 1000));
    mo.disconnect();
    return { frames: -1, moved: [...moved],
             marks: Object.entries(seen).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([at, n]) => `${at} x${n}`) };
  });
  const button = (id) => (id === 'clinical' || id === 'settings' ? `#shep-tab-${id}-button` : `#shep-page-${id}-button`);
  // A stop's drawer (`stop.open`: its opener, the drawer and its close): opened
  // once the page is shown, its requests answered; closed again after the stop.
  const drawer = async (spec, open) => {
    // The opener is clicked where it is drawn once the page has settled at the
    // stop's size: a forced click right after a resize lands where the layout
    // pass is about to move it from (Diagnosis' card folds at 1280 x 600 and
    // its Details › moves), and that click missed its button.
    if (open) { await idle(); await settle(); }
    await page.click(open ? spec.click : spec.close, { force: true });
    await page.waitForSelector(spec.shown, { state: open ? 'visible' : 'hidden' });
    await idle();
    if (open && spec.pick) {
      await page.waitForSelector(spec.pick, { state: 'visible' });
      // The row is chosen as a reader chooses it, by a click at the middle of its part in view
      // (LR fix, 2026-12-09): Playwright's own click first scrolls its target whole into view
      // with its region's scroll padding, which a reader's click never does, and the stop was
      // measured in a scroll neither the reader nor the page made (Diagnosis' Change model
      // drawer at 1280 x 720: its run row's fold under the tree's sticky header). A row with no
      // part in view is clicked Playwright's way.
      const at = await page.$eval(spec.pick, (el) => {
        const r = el.getBoundingClientRect();
        let L = Math.max(r.left, 0), T = Math.max(r.top, 0), R = Math.min(r.right, innerWidth), B = Math.min(r.bottom, innerHeight);
        for (let a = el.parentElement; a && a !== document.body; a = a.parentElement) {
          const s = getComputedStyle(a);
          if (s.overflowX === 'visible' && s.overflowY === 'visible') { continue; }
          const q = a.getBoundingClientRect();
          L = Math.max(L, q.left + a.clientLeft); R = Math.min(R, q.left + a.clientLeft + a.clientWidth);
          T = Math.max(T, q.top + a.clientTop); B = Math.min(B, q.top + a.clientTop + a.clientHeight);
        }
        return R - L > 4 && B - T > 4 ? { x: (L + R) / 2, y: (T + B) / 2 } : null;
      });
      if (at) { await page.mouse.click(at.x, at.y); } else { await page.click(spec.pick); }
      await page.waitForSelector(spec.picked, { state: 'attached' });
      await idle();
      await page.evaluate(() => window.scrollTo(0, 0));
    }
  };
  // A tab is clicked where it is drawn once the page holds still at the stop's size, as a drawer's
  // opener is (LR2g: the header reflows with the window since no floor draws it 864 px wide, and a
  // forced click right after a resize from 320 x 180 to 462 x 240 landed where the layout pass was
  // about to move Settings from, so Settings was never opened).
  // **In the compact navigation** (the shell's LR2i: the header's full rows kept laid out but hidden
  // where it has no room for them), the page is opened as a reader opens it there: the control,
  // then its list's item, named as its tab is (`shell.LABELS`), which works the same tab button
  // (`shell.COMPACT_NAV`).
  const tabShown = (sel) => page.$eval(sel, (b) => b.getClientRects().length > 0
    && getComputedStyle(b).visibility === 'visible').catch(() => false);
  const open = async (id) => {
    await settle();
    if (!(await tabShown(button(id))) && !(await tabShown('#shep-tab-research-button'))
        && await tabShown('#shep-cnav-btn')) {
      if (!(await page.$(button(id) + '[aria-selected="true"]'))) {
        if (!(await page.$('#shep-cnav-btn[aria-expanded="true"]'))) { await page.click('#shep-cnav-btn'); }
        await page.locator('#shep-cnav-list').getByRole('button', { name: TAB_LABELS[id], exact: true }).click();
        await page.waitForSelector(button(id) + '[aria-selected="true"]', { state: 'attached' });
      }
      await idle();
      return;
    }
    if (!(id === 'clinical' || id === 'settings')
        && !(await page.$('#shep-tab-research-button[aria-selected="true"]'))) {
      await page.click('#shep-tab-research-button', { force: true });
      await page.waitForSelector('#shep-tab-research-button[aria-selected="true"]');
      await settle();
    }
    await page.click(button(id), { force: true });
    await page.waitForSelector(button(id) + '[aria-selected="true"]').catch(async (e) => {
      throw new Error(`${id} not opened: ` + JSON.stringify(await page.evaluate((s) => {
        const b = document.querySelector(s), r = b.getBoundingClientRect();
        return { at: [r.left, r.top, r.width, r.height], scrollY,
                 top: document.elementsFromPoint(r.left + r.width / 2, r.top + r.height / 2).slice(0, 3)
                   .map((x) => x.id || String(x.className).slice(0, 40)) }; }, button(id))) + ' ' + e.message);
    });
    await idle();
  };
  // A stop's diagnosis (`stop.diagnose`): its terms and Top-K entered, Run
  // Diagnosis asked once the page's own requests are answered, and its answer
  // drawn (the results' rows) before the stop measures.
  const diagnose = async (spec) => {
    await page.fill('#dx_hpo_terms textarea', spec.hpo);
    await page.fill('#dx_top_k input', String(spec.top_k));
    await idle();
    await page.waitForSelector('#shep-dx-run-btn:not([disabled])', { timeout: 60000 });
    await page.click('#shep-dx-run-btn', { force: true });
    await page.waitForFunction((n) => document.querySelectorAll('#shep-dx-results-body tbody tr[data-key]').length >= n,
                               spec.rows, { timeout: 120000 });
    await idle();
  };
  // A stop's steps (`stop.act`), taken once the page holds still at the stop's size: each
  // waits for its element to be drawn, acts, and waits for the page's own requests to be
  // answered (`idle`), so the next step sees what the one before it drew. A step that cannot
  // be taken names itself and the stop it was at.
  const act = async (steps) => {
    await idle(); await settle();
    for (const [n, step] of steps.entries()) {
      const was = at;
      at = `${was}, step ${n + 1} ${JSON.stringify(step)}`;
      if (step.reveal) {
        await page.waitForSelector(step.reveal, { state: 'visible', timeout: 30000 });
        await page.$eval(step.reveal, (e) => e.scrollIntoView({ block: 'nearest' }));
      } else if (step.click) {
        await page.waitForSelector(step.click, { state: 'visible', timeout: 30000 });
        await page.click(step.click, { force: true });
      } else if (step.fill) {
        await page.waitForSelector(step.fill, { state: 'visible', timeout: 30000 });
        await page.fill(step.fill, step.value);
      } else if (step.wait) {
        await page.waitForSelector(step.wait, { state: 'visible', timeout: 30000 });
      } else if (step.top) {
        await page.evaluate(() => { for (const e of document.querySelectorAll('*')) {
          if (e.scrollTop) { e.scrollTop = 0; } } });
      }
      if (step.text) {
        const sel = step.wait || step.click || step.fill;
        await page.waitForFunction(([s, t]) => { const e = document.querySelector(s);
          return !!e && new RegExp(t).test(e.textContent.replace(/\s+/g, ' ')); },
                                   [sel, step.text], { timeout: 30000, polling: 'raf' });
      }
      await idle();
      at = was;
    }
    await page.evaluate(() => window.scrollTo(0, 0));
  };
  const options = async () => {
    // Each select by a locator, found again at each act: a page's answer can
    // draw a select anew between two of them.
    const words = [], selects = page.locator('input[role="combobox"]');
    for (let i = 0, n = await selects.count(); i < n; i++) {
      const input = selects.nth(i);
      if (!(await input.isVisible()) || !(await input.isEnabled())) { continue; }
      const list = await input.getAttribute('aria-controls');
      await input.click({ force: true });
      const opened = await page.waitForSelector(`#${list} [role=option]`, { timeout: 5000 }).then(() => true, () => false);
      if (opened) {
        words.push(...await page.$$eval(`#${list} [role=option]`,
                                        (os) => os.map((o) => o.getAttribute('aria-label') || o.textContent.trim())));
      }
      await page.keyboard.press('Escape');
      await page.evaluate(() => document.activeElement && document.activeElement.blur());
      await page.waitForSelector(`#${list}`, { state: 'detached', timeout: 5000 }).catch(() => {});
      await idle();
    }
    return words;
  };
  await page.goto(process.argv[2], { waitUntil: 'load' });
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await idle();
  const shots = process.argv[4] || null;
  const out = [], taken = {};
  let shown = null, lastSize = null;
  for (const [i, stop] of stops.entries()) {
    const [w, h] = stop.size;
    at = `stop ${i + 1} of ${stops.length} (${stop.page} at ${w}x${h}${stop.open ? ', ' + stop.open.shown + ' open' : ''})`;
    // Where the walk is, as it goes: a walk stopped at its time limit names the stop it was at.
    process.stderr.write(`walk: ${at}\n`);
    // A reflow keeps what was entered and the focus (LR1d, ``reflow-keeps``): on the same page,
    // the focus put on a field in view before the window changes, read once the page settles.
    let pre = null, reflow = null;
    const resized = stop.page === shown && lastSize && (lastSize[0] !== w || lastSize[1] !== h);
    if (resized && stop.reflow !== false) {
      pre = await page.evaluate(() => window.__shepLook.reflowPrep());
    }
    await page.setViewportSize({ width: w, height: h });
    if (pre) {
      await idle(); await settle();
      reflow = { from: `${lastSize[0]}x${lastSize[1]}`, ...(await page.evaluate((p) => window.__shepLook.reflowRead(p), pre)) };
    }
    lastSize = [w, h];
    if (stop.page !== shown) { await open(stop.page); shown = stop.page; }
    await page.evaluate(() => window.scrollTo(0, 0));
    if (stop.act) { await act(stop.act); }
    if (stop.diagnose) { await diagnose(stop.diagnose); }
    if (stop.open) { await drawer(stop.open, true); }
    // **Each stop is measured with the pointer at rest and no help bubble open** (LR1's
    // WALK-POINTER-1, the planner of 2026-12-08): the pointer a tab's or a step's click left on a
    // ⓘ or a phrase opened its bubble over the controls around it (Test's Run bubble over "↻" at
    // 1280 x 640 at first use), and the stop was measured with the bubble masking what it covered
    // (the adjacency line of "↻"). The pointer goes to the window's top left corner (the brand: no
    // control, nothing that hovers), a bubble its hover or a focus opened closes on its own, and
    // one still drawn (pinned by a click) is closed by Escape, the bubble's own key, which goes no
    // further while the bubble is drawn.
    await page.mouse.move(1, 1);
    const closed = (ms) => page.waitForFunction(() => { const b = document.getElementById('shep-help-bubble');
      return !b || b.hidden || b.style.visibility === 'hidden'; }, null, { timeout: ms }).then(() => true, () => false);
    if (!(await closed(1500))) { await page.keyboard.press('Escape'); await closed(3000); }
    // The condition applied once the stop's steps are taken (an injected style kept last, the
    // doubled type, the Chinese stand-ins), and the served fonts loaded before it settles.
    if (COND) { await page.evaluate((c) => window.__shepCondition.apply(c), COND); }
    await page.evaluate(() => document.fonts.ready.then(() => true));
    const held = await settle();
    const seen = { size: `${w}x${h}`, page: stop.page, frames: held.frames, engine: ENGINE_SEEN };
    // A window's change the stop said not to measure (``reflow: false``) is not measured, and a rule
    // asked of it is an error (`layout_findings`, the recheck of LR1, R2-PROBE-1); no change, nothing to measure.
    if (reflow) { seen.reflow = reflow; } else if (resized && stop.reflow === false) { seen.reflow = null; }
    if (stop.tag) { seen.tag = stop.tag; }
    if (stop.condition) { seen.condition = stop.condition; }
    for (const key of ['window', 'zoom', 'produced']) { if (stop[key] !== undefined) { seen[key] = stop[key]; } }
    // What the browser did for the stop's condition (`conditions.condition_problems`).
    seen.read = await page.evaluate((c) => window.__shepCondition.read(c), COND);
    if (held.frames < 0) { seen.restless = { moved: held.moved, marks: held.marks }; }
    if (stop.open) { seen.open = stop.open.shown; }
    // A drawer opened with a row chosen (`stop.open.pick`): the chosen model whose facts it drew,
    // so a walk can show that its row-chosen stops ran with their choice (the sweep's L7, FX-2).
    if (stop.open && stop.open.pick) {
      seen.picked = await page.$eval(stop.open.picked, (el) => el.getAttribute('data-facts-key')
        || el.textContent.trim()).catch(() => '');
    }
    if (EXTRA) { seen.extra = await page.evaluate(EXTRA); }
    if (stop.check !== false) {
      seen.check = await page.evaluate(() => window.__shepLook.check());
      seen.repeats = await page.evaluate(() => window.__shepLook.repeats());
      // A stop's screenshot by its page, tag, drawer and size, in a folder of its state and condition
      // (``stop.shotDir``, `shot_dirs`: ``<state>/<condition>/``, where `review.base_shot` looks a
      // base's up: the recheck of LR1, R2-DOC-2, so a base run's shots folder is a base folder as it
      // is); a name the walk took before (the owner's window walked again at the end) gets its
      // count, so no shot is written over and each review entry names its own stop's (`review.record`).
      const base = `${stop.page}${stop.tag ? '_' + stop.tag : ''}${stop.open ? '_' + stop.open.shown.replace(/[^\w-]/g, '') : ''}_${w}x${h}`;
      const dir = shots && stop.shotDir;
      taken[`${dir}/${base}`] = (taken[`${dir}/${base}`] || 0) + 1;
      const name = taken[`${dir}/${base}`] > 1 ? `${base}_${taken[`${dir}/${base}`]}` : base;
      if (shots) {
        fs.mkdirSync(dir, { recursive: true });
        await page.screenshot({ path: `${dir}/${name}.png` }); seen.shot = `${dir}/${name}.png`;
      }
      if (stop.focus !== false) {
        // One Tab press from the page's start, so the focus walk's focus is a keyboard's, wherever the
        // stop before left the browser's starting point (R2-TAB-1).
        await page.evaluate(() => window.__shepLook.homeFrom());
        await page.keyboard.press('Tab');
        await page.evaluate(() => window.__shepLook.homeDone());
        seen.focus = await page.evaluate((scope) => window.__shepLook.focusWalk(scope), stop.open ? stop.open.shown : null);
        // Tab from the page's start reaches every enabled control, and leaves nothing open behind it
        // (`TAB_WALK_JS`).
        seen.focus.tab = await tabWalk(page);
        seen.focus.measured = true;
      } else {
        // Not measured (the review of LR1: a stop with no focus walk said nothing of focus, and its
        // empty lists read as a pass): a focus rule asked of it is an error (`ui_findings`).
        seen.focus = { n: 0, covered: [], cues: [], measured: false };
      }
      await page.evaluate(() => window.scrollTo(0, 0));
      // The relations (LR1c), after the screenshot: each brings parts into view and puts every
      // scroll back; the scroll relation by real keys, the wheel and Tab (`SCROLL_WALK_JS`).
      if (stop.relations !== false) {
        seen.relations = await page.evaluate(() => window.__shepLook.relations());
        seen.scroll = await scrollWalk(page);
        await page.evaluate(() => window.scrollTo(0, 0));
      } else {
        // Not measured: a rule asked of them at this stop is an error (`layout_findings`).
        seen.relations = null; seen.scroll = null;
      }
      // A fold or a Details toggle keeps input, selection and focus (LR1d, `TOGGLE_WALK_JS`).
      if (stop.toggles !== false) {
        seen.toggles = await toggleWalk(page, async () => { await idle(); await settle(); }, stop.toggles || 3);
      } else {
        seen.toggles = null;
      }
    }
    if (stop.options) { seen.options = await options(); }
    // A choice with no closer (a row chosen on a page, its details shown: Models) stays.
    if (stop.open && stop.open.close) { await drawer(stop.open, false); }
    out.push(seen);
  }
  console.log(JSON.stringify(out));
  await (browser || context).close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


#: **The browser a walk runs in** (`UI_WALK_JS`): ``chromium`` (Playwright's, here) unless this
#: variable names ``firefox`` (or ``webkit``). Firefox is not installed in the author's environment
#: ("Firefox: not run"); where Playwright's Firefox is (the review host, the owner's machine) the
#: walks run in it with, e.g.: ``SHEP_WALK_BROWSER=firefox python -m pytest -q -p no:cacheprovider
#: tests/unit/test_webui_shell.py tests/unit/test_webui_conditions.py``. The rule self-tests on
#: static pages in those two files (`run_node` scripts of their own) take the same engine (the
#: review of LR1: they launched Chromium whatever was named, so a Firefox run proved no rule's
#: broken and usable variants there); other files' page scripts stay Chromium's. Each stop names
#: the engine and its version it ran in (``engine``, carried into every review entry's stop).
WALK_BROWSER_ENV = "SHEP_WALK_BROWSER"


#: **A walk's time limit, derived from what it walks** (the L8 close, item 6: E1[configured]
#: needed 2,060 s alone against a fixed 1,500 s for every walk, 94 stops at 14 s each on
#: average, the drawer stops 4 to 22 s, measured): a start (the browser, the page and its first
#: answers) and a budget per stop, about twice the slowest stop measured. Each wait inside a
#: stop has its own bound (`UI_WALK_JS`: 60 s for the page's requests to be answered, naming the
#: stop and what was unanswered), so a hang fails at its stop, and the walk's limit only stops a
#: walk slow everywhere; it grows with the stops, so adding stops never needs a new limit.
WALK_START_SECONDS = 120
WALK_STOP_SECONDS = 45


def walk_limit(stops: list[dict[str, Any]]) -> int:
    """The time limit of a walk through `stops`, in seconds (`WALK_STOP_SECONDS` each)."""
    return WALK_START_SECONDS + WALK_STOP_SECONDS * len(stops)


def shot_dirs(stops: list[dict[str, Any]], shots: Path | None, state: str | None,
              condition: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """`stops` as `walk_ui` hands them to its script: with `shots`, each names the folder its
    screenshot goes in (``shotDir``: `review.stop_folder`, its state and condition, its own or the
    walk's), each folder made; the caller's stops unchanged."""
    from tests.fixtures.review import stop_folder

    if shots is None:
        return [dict(s) for s in stops]
    out = []
    for s in stops:
        folder = stop_folder(shots, state, s.get("condition") or (condition or {}).get("name"))
        folder.mkdir(parents=True, exist_ok=True)
        out.append({**s, "shotDir": str(folder)})
    return out


def walk_ui(page_url: str, tmp_path: Path, stops: list[dict[str, Any]], *,
            extra_js: str | None = None, shots: Path | None = None,
            timeout: int | None = None, headers: dict[str, str] | None = None,
            device_scale: float = 1, state: str | None = None,
            server_paths: dict[str, list[str]] | None = None,
            condition: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Walk the dashboard at `page_url` through `stops` (each ``{"size":
    [w, h], "page": id}``, with ``"check": false``, ``"options": true`` or
    ``"open": {...}`` where wanted; in order, `UI_WALK_JS`) and return what
    each stop recorded.
    `extra_js` is a function's source the page runs at each stop (its value is
    the stop's ``extra``); `shots`, a directory for a screenshot of each
    checked stop (``<state>/<condition>/<page>…_<w>x<h>.png``: the layout a base
    folder takes, `review.BASE_ENV`, so a base run's `shots` is one as it is); `headers`, sent with every
    request the walk's browser makes (`READ_ONLY_HEADERS`); `device_scale`,
    the device pixels per CSS pixel (2: a high-DPI screen); `timeout`, the
    walk's limit in seconds, by default its stops' (`walk_limit`); `state`, the
    world the page serves (`WALK_STATES`, ``configured``), named in each stop.
    **The review report** (`review`): each stop names the walk's own report
    (``report``, ``review.jsonl`` in `tmp_path`), the screenshot it took
    (``shot``), its `state` and its condition (``condition``, a stop's own or
    the baseline), so a review finding of its rules is written there with them
    (`review.record`; `review.walk_review` reads them back). `server_paths` (LR1d): the service's
    own folders (``server``) a page must never show, and those it may (``allowed``: the folders
    Settings shows and sets), for ``unsafe-output``; without them only an exception's text is
    looked for. `condition` (LR1e): what a standard test condition applies (`conditions.walk_options`:
    its device scale factor, the browser's default font size, an injected style, the doubled type,
    the Chinese stand-ins), each stop naming it with how it was produced (`conditions.stops`) and
    reading back what the browser did (``read``, `CONDITION_JS`; `conditions.condition_problems`)."""
    if condition is not None:
        device_scale = condition.get("deviceScale") or device_scale
        condition = dict(condition)
        if condition.get("fontSize"):
            # The text setting's own browser profile, and a folder for its singleton socket whose
            # path a socket can hold (about 100 bytes; the walk's own temporary folder may be longer).
            condition["profile"] = str(Path(tmp_path) / "profile")
            here = tempfile.gettempdir()
            condition["socketDir"] = here if len(here) <= 48 else "/tmp"
    from src.webui.shell import LABELS as TAB_LABELS  # the tabs' names: the compact list's items

    script = (UI_WALK_JS.replace("__SCROLL_WALK__", SCROLL_WALK_JS)
              .replace("__TOGGLE_WALK__", TOGGLE_WALK_JS)
              .replace("__TAB_WALK__", TAB_WALK_JS)
              .replace("__PATHS__", json.dumps(server_paths) if server_paths else "null")
              .replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
              .replace("__LOOK_JS__", json.dumps(LOOK_JS))
              .replace("__EXTRA_JS__", extra_js or "null")
              .replace("__HEADERS__", json.dumps(headers) if headers else "null")
              .replace("__SCALE__", json.dumps(device_scale))
              .replace("__CONDITION_JS__", json.dumps(CONDITION_JS))
              .replace("__CONDITION__", json.dumps(condition))
              .replace("__TAB_LABELS__", json.dumps(TAB_LABELS)))
    plan = tmp_path / "stops.json"
    plan.write_text(json.dumps(shot_dirs(stops, shots, state, condition)), encoding="utf-8")
    args = [page_url, str(plan)] + ([str(shots)] if shots else [])
    seen = run_node(script, tmp_path, *args, timeout=timeout or walk_limit(stops))
    for stop in seen:
        stop.setdefault("condition", (condition or {}).get("name") or "baseline")
        stop["report"] = str(Path(tmp_path) / "review.jsonl")
        if state is not None:
            stop["state"] = state
    return seen


#: **The stage hint each research page shows** (`shell.STAGES`, pinned here
#: in its words): Diagnosis and Settings show none.
STAGE_HINTS = {"datasets": "Stage: Prepare", "training": "Stage: Prepare", "finetune": "Stage: Prepare",
               "test": "Stage: Evaluate", "models": "Stage: Evaluate"}

#: The type scale (the WebUI skill §2): region title, body, keys; two weights.
TYPE_SIZES, TYPE_WEIGHTS = {"14", "15", "20"}, {"400", "600"}


#: **The shared UI measurement check's rules** (`ui_findings`), each in one of the skill's §12
#: classes (`review.RULES`): the gate's ``page-sideways``, ``region-nested``,
#: ``regions-per-area``, ``focus-covered``, ``focus-cue``, ``text-floor``, ``field-border``,
#: ``label-cut`` and ``stage-hint``; copy review's ``type-scale``, ``upper-case``,
#: ``label-styles`` and ``option-separators``.
UI_RULES = ("page-sideways", "region-nested", "regions-per-area", "focus-covered", "focus-cue",
            "text-floor", "type-scale", "upper-case", "field-border", "label-styles", "label-cut",
            "stage-hint", "option-separators", "focus-sticky", "tab-reach", "left-open")
#: **The rules a stop's focus walk measures** (its ``focus``: the focus walk and the real Tab). A stop
#: walked without it (``"focus": false``, `UI_WALK_JS` records ``measured: false``) cannot pass them:
#: asking one of it is an error, never a silent pass (the recheck of LR1, R2-PROBE-1); a walk with
#: such stops asks `UI_RULES_UNFOCUSED` of them, saying so.
FOCUS_RULES = ("focus-covered", "focus-cue", "focus-sticky", "tab-reach", "left-open")
UI_RULES_UNFOCUSED = tuple(r for r in UI_RULES if r not in FOCUS_RULES)


def focus_measured(stop: dict[str, Any]) -> bool:
    """Whether `stop` was walked with its focus walk (`UI_WALK_JS`' ``focus.measured``)."""
    return (stop.get("focus") or {}).get("measured", True) is not False


def ui_findings(seen: list[dict[str, Any]], rules: tuple[str, ...] = UI_RULES) -> list[dict[str, Any]]:
    """**What the shared UI measurement check finds in a walk** (`walk_ui`), every finding as
    an entry of its rule's class (`UI_RULES`, `review.finding`; its line ``"<size> <page>:
    <what>"``):

    - ``page-sideways``: the page scrolls sideways;
    - ``region-nested``, ``regions-per-area``: a scroll region inside another one (the page
      included), or two in one area (a panel, or an area a page marks inside one,
      ``shep-area``): one scroll region per area;
    - ``focus-covered``: a focused control out of view, or with anything but another control's
      own overlay or a toast over its centre (`document.elementsFromPoint`), or entirely hidden
      under toasts (the owner's toast rule of 2026-12-09: a toast over part of it is no finding);
    - ``focus-sticky`` (LR1d): anything sticky or fixed but a toast over any part of a focused
      control in view, read at nine points of it;
    - ``tab-reach`` (the review of LR1): an enabled control, drawn and under no layer, that the
      real Tab pressed from the page's start never reached once the focus went round the page
      (`TAB_WALK_JS`; a radio group and a tablist one stop each); a walk whose focus never went
      round within its bound is a finding that says it was not measured, never "never reached";
      a control drawn anew meanwhile is the one drawn in its place (the same place, words and
      rank), and one enabled when the walk set out and dimmed, hidden or taken away with none drawn
      in its place once it went round is said as that (moving the focus alone changed it); and a
      list the walk could not close again (``stuck``:
      the stops after it measured with it open) is one too;
    - ``left-open`` (the recheck of LR1, R2-TAB-1): a select's option list the real Tab opened and
      left drawn after the focus left the select, with what it lies over (Gradio 6.30's lists);

    The rules asked are `rules` (all, `UI_RULES`, by default). A rule of `FOCUS_RULES` asked of a
    stop walked without its focus walk raises (``ValueError``): no rule passes on data it never
    measured (a walk of such stops asks `UI_RULES_UNFOCUSED`).
    - ``text-floor``: text under the floor relative to the reader's setting (0.875 of the
      browser's default size: 14 px by default, `LOOK_JS`' ``textFloor``); ``type-scale`` (copy review): a size or weight outside
      the type scale; ``upper-case`` (copy review): text drawn upper case;
    - ``field-border``, ``focus-cue``: an enabled field's border, or a control's focus cue,
      under 3:1;
    - ``label-styles`` (copy review): field labels drawn in more than one style on a page;
      ``label-cut``: a label its field cuts (a box squeezed under its label's width);
    - ``stage-hint``: on a research page, no stage hint, or one whose words are not its
      page's stage (`STAGE_HINTS`), that runs out of the research pages' row, lies over a tab,
      is cut, sits inside the tablist, is drawn under 14 px or could be taken for a control; on
      Diagnosis or Settings, a stage hint drawn;
    - ``option-separators`` (copy review): a choice or a select's option with more than one
      " · "."""
    from tests.fixtures.review import finding

    out: list[dict[str, Any]] = []
    for stop in (s for s in seen if "check" in s):
        where = " ".join(p for p in (stop["size"], stop["page"], stop.get("tag")) if p)
        check = stop["check"]
        asked = [r for r in FOCUS_RULES if r in rules]
        if asked and not focus_measured(stop):
            raise ValueError(f"{where}: {asked} asked of a stop walked without its focus walk (``focus: false``): "
                             "no rule passes on data it never measured; ask UI_RULES_UNFOCUSED of it")

        def found(rule: str, what: str, where: str = where, stop: dict = stop) -> None:
            if rule in rules:
                out.append(finding(rule, what, where=where, line=f"{where}: {what}", stop=stop))

        if check["overX"] > 0:
            found("page-sideways", f"the page scrolls sideways by {check['overX']} px")
        areas: dict[str, list[str]] = {}
        for region in check["regions"]:
            areas.setdefault(region["area"], []).append(region["name"])
            if region["inside"]:
                found("region-nested", f"scroll region {region['name']} inside {region['inside']}")
        for area, names in areas.items():
            if len(names) > 1:
                found("regions-per-area", f"{len(names)} scroll regions in {area}: {names}")
        for what in stop["focus"]["covered"]:
            found("focus-covered", f"focused {what}")
        for what in stop["focus"]["cues"]:
            found("focus-cue", f"focus cue under 3:1: {what}")
        for what in stop["focus"].get("sticky", ()):
            found("focus-sticky", f"focused {what}")
        tab = stop["focus"].get("tab") or {}
        if tab and tab.get("cycled") is False:
            found("tab-reach", f"not measured: the focus never went round the page in {tab.get('pressed')} Tab presses "
                               "from its start (a page that never gives the focus back, or the walk's bound)")
        for what in tab.get("unreached", ()):
            found("tab-reach", f"{what} never reached by Tab (the focus went round the page in {tab.get('pressed')} "
                               "presses from its start)")
        if tab.get("more"):
            found("tab-reach", f"and {tab['more']} more controls never reached by Tab")
        for what in tab.get("changed", ()):
            found("tab-reach", f"{what} once the focus went round the page, enabled and drawn when the Tab walk set "
                               "out: moving the focus alone changed it, so Tab never met it as it was")
        for what in tab.get("stuck", ()):
            found("tab-reach", f"{what} stays drawn after the walk closed it as a script's focus does: "
                               "the stops after this one are measured with it open (a fault of the walk's state)")
        for what in tab.get("leftOpen", ()):
            found("left-open", f"{what}: the real Tab left it drawn after the focus left its select")
        type_ = check["type"]
        floor = type_.get("floor", 14)
        for text in type_["small"]:
            found("text-floor", f"text under {floor:g} px (0.875 of the reader's default size): {text}"
                  if floor != 14 else f"text under 14 px: {text}")
        for pair, facts in type_["pairs"].items():
            size, weight = pair.split("/")
            if size not in TYPE_SIZES or weight not in TYPE_WEIGHTS:
                found("type-scale", f"{pair} outside the type scale: {facts['ex']}")
        if type_["upper"]:
            found("upper-case", f"text drawn upper case: {type_['upper'][:4]}")
        for field in check["fields"]:
            if not field["disabled"] and field["ratio"] < 3:
                found("field-border", f"field border {field['ratio']}:1 ({field['id']})")
        styles = {tuple(label["style"]) for label in check["labels"]}
        if len(styles) > 1:
            found("label-styles", f"field labels in {len(styles)} styles: {sorted(styles)}")
        for label in check["labels"]:
            if label.get("cut"):
                found("label-cut", f"field label {label['text']!r} cut by its field")
        hint, want = check["stage"], STAGE_HINTS.get(stop["page"])
        if want is None and hint is not None:
            found("stage-hint", f"a stage hint drawn off the research pages: {hint}")
        elif want is not None and hint is None:
            found("stage-hint", "no stage hint drawn")
        elif hint is not None and (hint["words"] != want or not hint["inRow"] or hint["overTab"]
                                   or hint["cut"] or hint["inTablist"] or hint["size"] < floor - 0.01
                                   or hint["control"]):
            found("stage-hint", f"stage hint not plain text inside the row, off the tabs, saying {want!r}: {hint}")
        for words in (*check["choices"], *stop.get("options", ())):
            if words.count(" · ") > 1:
                found("option-separators", f"more than one ' · ' in {words!r}")
    return out


def ui_problems(seen: list[dict[str, Any]], rules: tuple[str, ...] = UI_RULES) -> list[str]:
    """**The shared UI measurement check's gate** (`ui_findings`, the `rules` asked): one line per
    gate finding, ``"<size> <page>: <what>"``, empty when every stop passes; its copy-review findings
    (the type scale, upper case, label styles, an option's separators) are written to the review
    report (`review.gate_lines`), never failing and never dropped."""
    from tests.fixtures.review import gate_lines

    return gate_lines(ui_findings(seen, rules))


#: **The marks the walk reads, and what for** (LR1b; LR-E2, the skill's §12 "verified
#: independently"): every ``data-*`` attribute `LOOK_JS`, `QUEUE_JS` and `UI_WALK_JS` read. The
#: components' own marks name what a thing is (a notice's key, the controls it is for, a tab's
#: page); the layout pass's one mark read, its arrangement, is a claim the walk holds the page to,
#: never evidence that anything passes. Nothing else the layout pass sets is read (its cue, fold,
#: narrow and fit marks, the fade's length): a test over the walk's source holds both lists.
WALK_MARKS = {
    "data-tab-id": "a tab's page: which page is shown, which tab to open",
    "data-testid": "Gradio's block label (block-info) and its status tracker",
    "data-notice": "a notice's key: a notice drawn twice, a region that draws its notice",
    "data-notice-also": "the other keys one notice says",
    "data-notice-rel": "a relation to a notice beside a dimmed control",
    "data-reason": "the header chip that carries D8's refusal",
    "data-facts-key": "the row a drawer's details drew (a stop's chosen row)",
    "data-key": "a Diagnosis result's row (the walk's diagnosis step waits for them)",
    "data-why-notice": "the notices a dimmed control's phrase points at (adjacency: a reason that is there)",
    "data-why-go": "the place a phrase opens where its notice is not drawn (adjacency)",
    "data-help": "a control whose focus opens a help bubble's preview: never the scroll walk's keys' stop",
    "data-shep-layout": "the arrangement the layout pass claims: side by side, the frame must never scroll "
                        "(the floor rule holds the claim, with the panels as drawn); settle counts its change",
}
#: **The components' parts the walk reads** (LR1b): the classes and ids that say what a part of
#: the page is, by role. None is a verdict of the layout pass.
WALK_PARTS = {
    "regions and areas": ("shep-page", "shep-page-", "shep-tab-", "shep-tab-research-button", "shep-tab-settings",
                          "shep-nav",
                          "shep-research-nav", "shep-panel", "shep-panel-hd", "shep-panel-right",
                          "shep-area", "shep-bar", "shep-grp", "shep-seg"),
    "reasons and notices": ("shep-reason", "shep-bar-note", "shep-why", "shep-nb", "shep-nb-mark", "shep-nb-text",
                            "shep-nb-next", "shep-nb-steps", "shep-nb-more", "shep-nb-go", "shep-empty"),
    "help and its bubble": ("shep-help-bubble", "shep-help-texts", "shep-help-text-", "shep-i",
                            "shep-i-cover", "shep-bubble"),
    "labels and controls": ("shep-kv", "shep-kv-field", "shep-k", "shep-rb-k", "shep-ft-k", "shep-dx-card-title",
                            "shep-dx-opt", "shep-copy", "shep-link"),
    "tokens and chips": ("shep-mono", "shep-fpv", "shep-full", "shep-mark", "shep-tag"),
    "the renderer's units (R9, LR1d)": ("shep-unit", "shep-fact", "shep-nowrap"),
    "words in their own role": ("shep-stage", "shep-vh"),
    "the walk's steps": ("shep-chips", "shep-chip", "shep-dx-results-body", "shep-dx-run-btn"),
    "the conditions (LR1e, `CONDITION_JS`)": ("shep-rt", "shep-condition-style", "shep-condition-type",
                                              "shep-condition-none"),
    "the compact navigation (LR2i): its control, its list and the stage beside it": (
        "shep-cnav", "shep-cnav-btn", "shep-cnav-list", "shep-cnav-bar", "shep-cnav-stage"),
}


#: **The layout rules** (the UI sweep of 2026-11-22; `LOOK_JS`'s ``layout``, each
#: relative to what is drawn): the key of each, as `layout_problems` names it, each in one of
#: the skill's §12 classes (`review.RULES`). ``tab-groups`` (the tabs' order and the tablist's
#: content, gate) also finds ``tab-lines`` (the tabs on more than one line, a separator at a
#: line's start: visual review), which can be asked alone.
LAYOUT_RULES = ("beside", "narrow-box", "overlap", "orphan", "centred", "split-group", "edge",
                "clipped", "empty-region", "help-on-page", "notice-repeat", "tab-groups", "tab-lines",
                "in-view", "scroll-cue", "wrap-end", "adjacency", "reason-place", "token-break", "sep-end",
                "chain-break", "row-top", "row-control-top", "row-height", "sideways-scroll", "sideways-region", "floor",
                "fade-cover", "reason-repeat", "pointer-words", "dimmed-words", "settle", "reach",
                "next-step", "scroll-relation", "sliver", "lead-punct", "punct-split", "target-size",
                "hint-order", "unsafe-output", "toggle-keeps", "reflow-keeps", "cue-contrast", "reflow-2d")
_LAYOUT_KEYS = {"beside": "beside", "narrow-box": "narrow", "overlap": "overlap", "orphan": "orphan",
                "centred": "centred", "split-group": "split", "edge": "edge", "clipped": "clipped",
                "empty-region": "empty", "help-on-page": "help", "scroll-cue": "cue",
                "wrap-end": "wrapEnd", "reason-place": "disabled", "token-break": "token",
                "sep-end": "sepEnd", "chain-break": "chain", "row-top": "rowTop",
                "row-control-top": "rowCtl", "row-height": "rowHeight", "fade-cover": "fadeCover",
                "pointer-words": "pointer", "dimmed-words": "dimmed", "sliver": "sliver",
                "lead-punct": "leadPunct", "punct-split": "punctSplit", "in-view": "inview",
                "cue-contrast": "cueContrast"}
#: **The relations** (LR1c; `LOOK_JS`' ``relations``, a stop's ``relations``), each a gate rule,
#: at every window: the key of each, as `layout_problems` names it.
_RELATION_KEYS = {"adjacency": "adjacency", "reach": "reach", "next-step": "nextStep",
                  "sideways-scroll": "sideways", "hint-order": "hintOrder", "target-size": "targets"}
#: **The reflow's width** (WCAG 1.4.10's: content reflows at 320 CSS px, a table or a picture
#: excepted): at a stop this wide or narrower, anything but a table or a picture scrolled
#: sideways is the gate's ``reflow-2d``; wider, its shape (``sideways-region``, visual review).
REFLOW_WIDTH = 320
#: The data each rule reads from a stop's probes (the review of LR1): a stop the walk measured
#: without them (``relations``, ``toggles`` turned off, or a window's change it said not to
#: measure, ``reflow: false``: `UI_WALK_JS` records them as ``None``) cannot pass a rule that reads
#: them, so asking for it there is an error, never a silent pass. ``scroll-cue`` reads the
#: relations' cue on each side of a sideways frame (``cueSides``) beside its layout's cue (the
#: recheck of LR1, R2-PROBE-1). The focus rules' guard is `ui_findings`' (`FOCUS_RULES`).
_PROBES = {"relations": ("adjacency", "reach", "next-step", "sideways-scroll", "sideways-region", "reflow-2d",
                         "hint-order", "target-size", "reason-place", "scroll-cue"),
           "scroll": ("scroll-relation",), "toggles": ("toggle-keeps",), "reflow": ("reflow-keeps",)}


def scroll_lines(stop: dict[str, Any]) -> list[str]:
    """**The scroll relation's findings at one stop** (LR1c; ``scroll-relation``): from the walk's
    real keys, wheel and Tab (`SCROLL_WALK_JS`, the stop's ``scroll``) a region the keyboard does
    not reach or scroll, one the wheel over it does not scroll (or that lies covered), and one Tab
    does not leave; and from `LOOK_JS`' ``relations`` a frame that scrolls sideways inside another
    of its axis. A text area, a select and an open list are no region of this relation (the skill's
    §2: a native input's own scroll)."""
    out = []
    for region in stop.get("scroll") or ():
        what = f"{region['name']} ({'sideways' if region['axis'] == 'x' else 'down'})"
        if region.get("keys") == "no focus stop":
            out.append(f"{what} is reached by no focus stop: the keyboard cannot scroll it")
        elif region.get("keys") == "still":
            out.append(f"{what} does not move under {'ArrowRight' if region['axis'] == 'x' else 'PageDown'} "
                       f"with {region.get('how')} focused")
        if region.get("wheel") == "still":
            out.append(f"{what} does not move under the wheel over it")
        elif str(region.get("wheel", "")).startswith("covered"):
            out.append(f"{what} lies {region['wheel']}: the wheel cannot reach it")
        if region.get("trap"):
            out.append(f"{what}: {region['trap']}")
        # A reader's first turn of the wheel over it lost to a box under the pointer (the review of
        # LR1: kept as a raw fact, ``wheelFirstLost``, that no rule read).
        if region.get("wheelFirstLost"):
            taken = region.get("wheelTakenBy")
            by = (f"taken by {taken['name']} (it scrolls {taken['by']} of its {taken['room']} px)" if taken
                  else "taken by no box the walk sees move")
            out.append(f"{what}: the wheel's first turn over it is {by}; only a second turn moves it")
    out += list((stop.get("relations") or {}).get("nestX", ()))
    return out


def floor_size() -> tuple[int, int]:
    """**The display floor** (`style.FLOOR_WIDTH` x `FLOOR_HEIGHT`, the owner's decision of
    2026-11-23), as a window size: the side-by-side arrangement's."""
    from src.webui.style import FLOOR_HEIGHT, FLOOR_WIDTH

    return FLOOR_WIDTH, FLOOR_HEIGHT


def layout_findings(seen: list[dict[str, Any]], rules: tuple[str, ...] = LAYOUT_RULES,
                    pages: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    """**What the layout rules find in a walk** (`walk_ui`; `LOOK_JS`'s ``layout``), every
    finding as an entry of its rule's class (`review.RULES`, `review.finding`; its line
    ``"<size> <page>: <rule>: <what>"``), for the `rules` asked (all, `LAYOUT_RULES`, by
    default) and the `pages` asked (every page walked by default). The gate's rules are
    narrow-box, overlap, clipped, empty-region, help-on-page, tab-groups, in-view, scroll-cue,
    adjacency, token-break, chain-break, sideways-scroll, floor, pointer-words, dimmed-words,
    settle, reach, next-step and scroll-relation; the others are visual review
    (`layout_problems` fails on the first and reports the others). **The relations** (LR1c,
    the stop's ``relations`` and ``scroll``, at every window):

    - ``adjacency`` (it replaces ``disabled-reason``'s verdict, which read a reason by where it
      stood): a dimmed button's ``aria-describedby`` names words that exist, are drawn and say
      something, next in reading order, seen with it when either is brought into view, a phrase
      pointing at a reason that is there;
    - ``reason-place`` (visual review; ``disabled-reason``'s old reading by place, UI-SW-ER3 C:
      a reason moved under its button is usable): a dimmed button whose reason is not in its
      group or bar, on its line or within its own height under it;
    - ``reach``: a folded fact more than one activation away, or with no toggle drawn;
    - ``next-step``: a primary action and its line not seen together when either is brought
      into view;
    - ``scroll-relation`` (`scroll_lines`): a region the keyboard or the wheel does not scroll,
      one Tab does not leave, or a sideways frame inside another;
    - ``sideways-scroll`` (the skill's §2 sideways frame, restated): a table in a frame that
      scrolls sideways whose rows lose their identity at its middle or its far end (a row's own
      header, else its own first cell, its first line whole in the frame and drawn on top; a row
      whose identity the frame's own heads cover at its start is not judged: Codex's (ii)), or
      whose pinned column takes half the frame or more (its cue is ``scroll-cue``'s, as drawn, on
      each side where more lies at its middle; its keys ``scroll-relation``'s);
    - ``reflow-2d`` (WCAG 1.4.10, the review of LR1): at `REFLOW_WIDTH` CSS px or less, anything
      but a table or a picture scrolled sideways; wider it is ``sideways-region``, visual review;
    - ``cue-contrast`` (visual review; BACKLOG 100 (b)'s question): a sideways frame's shade drawn
      under 3:1 against the frame at its darkest.

    A rule that reads a probe a stop was walked without (`_PROBES`: its ``relations``, ``scroll``
    or ``toggles`` turned off) is an error, never a silent pass.

    **LR1d's rules** (the PLAN's §7): ``hint-order``, any control's drawn hint not next to it in
    reading order; ``target-size``, a pointer target under 24 x 24 CSS px with none of WCAG
    2.5.8's exceptions; ``toggle-keeps``, a fold or Details toggle that changed what was entered
    or chosen or took the focus away (`TOGGLE_WALK_JS`); ``reflow-keeps``, a window's change that
    did so (the walk's stop on the same page at another size); ``sliver``, at a region's top
    state (checkpoint A's question 2, (a), 2026-12-09), a line its edge cuts with less than half
    of it shown and some of its ink above, under the fade, the edge cue or none; ``unsafe-output``, an exception's text or a server path in the page's text;
    ``punct-split``, a number parted at its own punctuation; and, visual review, ``lead-punct``,
    a line led by closing punctuation, named with its shared root where the markup shows it
    (BACKLOG 99: the renderer's unit ending before its comma, LR2a). The focus walk's
    ``focus-sticky`` is `ui_findings`'. §6's toast checks: a focused control entirely hidden
    under a toast is ``focus-covered`` (a toast over part of it is no finding, the owner's toast
    rule of 2026-12-09), its words ``unsafe-output`` (`LOOK_JS`' Toasts).

    The shape rules:

    - ``beside``: a text block drawn on two or more lines beside a field or button of its panel
      (or of its bar, outside every panel);
    - ``narrow-box``: a text box or select holding fewer than 10 of its own "0";
    - ``overlap``: two controls overlapping by more than 2 x 2 px (one an open drawer lies over
      aside); and words drawn over a control's part in view by more than 2 x 2 px, the shell's
      header included (the review of LR1: the brand over the area switch under doubled type);
    - ``orphan``: a choice group whose last line holds one option, its first more;
    - ``centred``: a control centred in a row over two and a half times its own height;
    - ``split-group``: the controls of one ``.shep-grp`` on more than one line (a ⓘ, a Copy and a
      "Details ›" link aside);
    - ``edge``: a heading, paragraph, notice, label or field 1 px to 2em off its panel
      heading's left edge;
    - ``clipped``: a control cut by an ancestor that hides overflow and does not scroll (a box of
      ``display: contents`` clips nothing);
    - ``empty-region``: a panel with nothing under its header;
    - ``help-on-page``: a help text drawn outside the bubble;
    - ``notice-repeat``: a notice key drawn more than once on one screen;
    - ``tab-groups``: anything but a tab in the tablist, a focus stop that is not a tab, or the
      tabs out of `RESEARCH_PAGES`' order; and, as ``tab-lines`` (visual review, also asked
      alone), the research tabs on more than one line or a separator drawn at a line's start;
    - ``in-view`` (at every window, below the floor's constants too: the review of LR1): a
      control or a text line of the page drawn past the window's bottom or right edge that neither
      the document's own scroll in that axis nor a scroll region in view reaches;
    - ``scroll-cue``: a scroll region whose drawn content runs past its edge with no cue: below
      it, no R-73 scroll cue (``shep-scroll-cue``'s mask, or R-CUE's edge cue where the edge
      falls in a gap) or a fade over no line of text it fades out (a gap, a box's border, a
      graphic's blank, a line whose foot lies in the fade's upper half, a line the edge cuts with
      less than half of it above the edge);
      sideways, no mask, inset shadow or shade: a table
      wider than its panel, its cells cut;
    - ``fade-cover`` (LR-S2 §3: the cue covers no text in use, control or focus): at a region's
      top state, its fade drawn over a control of its own scroll or a field's label or note. It
      replaces ``edge-heading`` (a region ending at a lone title, the owner's D4 of 2026-11-24),
      withdrawn for titles by checkpoint A's question 10, (b), 2026-12-09: a title may stand alone
      under the fade, the region running to its foot;
    - ``reason-repeat`` (R-WHY, the owner's D6 of 2026-11-24; it extends ``notice-repeat``, which
      it reports when both are asked): a cause's whole reason said more than once on one screen,
      a notice by its key, D8's refusal by the header chip (``data-reason="d8"``) and every block
      of the page holding the chip's condition in D8's short words (`chips.D8_SHORT`);
    - ``pointer-words`` (R-WHY): visible words that point at a reason drawn elsewhere: "see
      above", "see below", "the reason is with" or a parenthesised "(see <place>)";
    - ``dimmed-words`` (SW-C11; it extends ``disabled-reason``): a disabled button whose
      describing words (``aria-describedby``) or reason beside it say "disabled"; a phrase
      (``shep-why``) is a reason beside it (R-WHY's same-bar notice, read from ``data-for``, retired
      with ``readBefore`` by lane M: the owner's answer 1 (b) of 2026-12-09);
    - ``clipped`` also holds a text line cut by an ancestor that hides its overflow in that axis,
      a cut to an ellipsis included unless its whole words are its ``title``;
    - ``wrap-end``: a later line of a bar's groups that does not start on the bar's start edge;
    - ``reason-place`` (as ``disabled-reason`` read it before LR1c): a disabled button with no
      shared reason (``shep-reason``, a relation, its bar's ``shep-bar-note``) in its group or
      bar, on its line or within its own height under it, unless it is no primary action and its
      region draws the notice or a relation (words a page drew there in a form of its own are
      named: C11 says it one way on every page);
    - ``token-break``: a literal token whose line ends at a hyphen inside a word, or that breaks a
      word fitting its box on a line of its own;
    - ``sep-end``: a separator (" · ") ending a line, its next fact on the next line;
    - ``chain-break``: a fact of a " · " chain drawn over two lines though it fits its block on a
      line of its own (a key split from its value, two chips of one fact apart);
    - ``row-top``: two labelled fields side by side in one row whose labels do not share a top
      line (a quarter of the label's height apart or more);
    - ``row-control-top`` (R-ALIGN, the owner's A of 2026-11-24): the same pairs, each label on
      one line, whose first controls' tops are more than 2 px apart (a note drawn between one
      field's label and its control); a wrapped label is exempt and bottoms are never compared;
    - ``row-height``: a table row in a sideways scroll box whose height a cell out of the box's
      view sets (an empty band across the cells in view);
    - ``floor`` (the frame's rule, at every window: LR-S O3 and O5, LR2g; the display floor,
      `floor_size`, only says where side by side is tried): **no window is drawn larger than
      itself**, the app's frame no wider than its window and, side by side, no taller; the
      document never scrolls sideways (the 320 CSS px reflow included) and, side by side (two of
      the page's panels drawn side by side, or the arrangement the layout pass claims: a claim
      held, never taken as a pass), never at all (the frame never scrolls, a window under the
      floor's height included: one vertical layer per area); and nothing fixed or sticky covers
      more than half the window. The old branch below the floor (a window drawn as at the floor,
      the document scrolling) and the stacked floor are gone with the floors they held;
    - ``settle`` (the L8 LOOK5's L8-1: Training's fold opened and closed about 24 times a second
      at 1050 x 1100 with no input, and the walk measured it anyway): what the page draws (its
      arrangement, the document's size, its panels' boxes) never held still over three frames in
      the walk's 120, with what kept moving and the marks set most meanwhile."""
    from src.webui.shell import RESEARCH_PAGES
    from tests.fixtures.review import finding

    out: list[dict[str, Any]] = []
    measured = [s for s in seen if "check" in s and "layout" in s["check"]]
    for stop in measured:
        if pages is not None and stop["page"] not in pages:
            continue
        where = " ".join(p for p in (stop["size"], stop["page"], stop.get("tag"), stop.get("open")) if p)

        def found(rule: str, what: str, where: str = where, stop: dict = stop) -> None:
            out.append(finding(rule, what, where=where, stop=stop))

        layout = stop["check"]["layout"]
        for key, needs in _PROBES.items():
            asked = [r for r in needs if r in rules]
            if asked and key in stop and stop[key] is None:
                raise ValueError(f"{where}: {asked} asked of a stop walked without its {key!r} (the walk's "
                                 f"stop turned it off): no rule passes on data it never measured")
        relations = stop.get("relations") or {}
        for rule in rules:
            if rule in _LAYOUT_KEYS:
                for what in layout.get(_LAYOUT_KEYS[rule], ()):
                    found(rule, what)
            if rule in _RELATION_KEYS:
                for what in relations.get(_RELATION_KEYS[rule], ()):
                    found(rule, what)
        if "scroll-cue" in rules:
            for what in relations.get("cueSides", ()):
                found("scroll-cue", what)
        # Anything but a table or a picture scrolled sideways: at the reflow's width a gate finding
        # (WCAG 1.4.10, the skill's §2: forms and prose reflow), wider its shape (the review of LR1).
        narrow = int(stop["size"].split("x")[0]) <= REFLOW_WIDTH
        for what in relations.get("sidewaysRegion", ()):
            if narrow and "reflow-2d" in rules:
                found("reflow-2d", f"at {REFLOW_WIDTH} CSS px or less: {what}")
            elif not narrow and "sideways-region" in rules:
                found("sideways-region", what)
        if "scroll-relation" in rules:
            for what in scroll_lines(stop):
                found("scroll-relation", what)
        if "unsafe-output" in rules:
            for what in stop["check"].get("unsafe") or ():
                found("unsafe-output", what)
        if "toggle-keeps" in rules:
            for toggle in stop.get("toggles") or ():
                for what in (*toggle.get("changed", ()), *toggle.get("focus", ())):
                    found("toggle-keeps", f"{toggle['name']} {what}")
                if toggle.get("left") == "open":
                    found("toggle-keeps", f"{toggle['name']} hides itself as it opens and neither it nor Escape "
                                          "closes what it opened: the stops after this one see it open")
        reflow = stop.get("reflow")
        if "reflow-keeps" in rules and reflow:
            if not reflow.get("kept"):
                found("reflow-keeps", f"from {reflow['from']}, the focus on {reflow['focus']} went to {reflow['now']}")
            for what in reflow.get("changed", ()):
                found("reflow-keeps", f"from {reflow['from']}, {what}")
        # §6's toast checks: the focus walk's ``focus-covered`` (a focused control entirely hidden
        # under a toast) and ``unsafe-output``; the rest in test_webui_notify (`LOOK_JS`' Toasts).
        facts = stop["check"].get("floor")
        if "floor" in rules and facts is not None:
            side = facts.get("side") or facts.get("layout") == "side"
            window = facts.get("window") or [int(n) for n in stop["size"].split("x")]
            if facts["frame"][0] > window[0] + 1 or (side and facts["frame"][1] > window[1] + 1):
                found("floor", f"the frame is drawn {facts['frame'][0]} x {facts['frame'][1]} px in a "
                               f"{window[0]} x {window[1]} window: larger than its window")
            if facts["scroll"][0] > 0:
                found("floor", f"the document scrolls sideways by {facts['scroll'][0]} px")
            if side and facts["scroll"][1] > 0:
                found("floor", f"side by side, the document scrolls by {facts['scroll'][1]} px "
                               "(the frame scrolls)")
            stuck = facts.get("stuck")
            if stuck and stuck["share"] > 0.5:
                found("floor", f"{stuck['name']} ({stuck['position']}) covers {round(100 * stuck['share'])} % "
                               "of the window")
        if "settle" in rules and stop.get("frames", 0) < 0:
            restless = stop.get("restless", {})
            found("settle", "what the page draws never held still over three frames "
                            f"(moving: {restless.get('moved')}; set most: {restless.get('marks')})")
        if "reason-repeat" in rules:
            for key, times in layout.get("reasons", {}).items():
                if times > 1:
                    found("reason-repeat", f"{key} said {times} times")
        elif "notice-repeat" in rules:
            for key, times in layout.get("notices", {}).items():
                if times > 1:
                    found("notice-repeat", f"{key} drawn {times} times")
        tabs = layout.get("tabs")
        if tabs and "tab-groups" in rules:
            order = [page for line in tabs["lines"] for page in line]
            if order != list(RESEARCH_PAGES):
                found("tab-groups", f"tabs in the order {order}")
            for other in (*tabs["others"], *tabs["focusable"]):
                found("tab-groups", f"{other} in the tablist")
        if tabs and ("tab-groups" in rules or "tab-lines" in rules):
            if len(tabs["lines"]) > 1:
                found("tab-lines", f"the research tabs take {len(tabs['lines'])} lines {tabs['lines']}")
            for sep in tabs["seps"]:
                if sep["lineStart"]:
                    found("tab-lines", f"a separator before {sep['tab']} drawn at a line's start")
    return out


def layout_problems(seen: list[dict[str, Any]], rules: tuple[str, ...] = LAYOUT_RULES,
                    pages: tuple[str, ...] | None = None) -> list[str]:
    """**The layout rules' gate** (`layout_findings`, the skill's §12): one line per gate
    finding of the `rules` and `pages` asked, ``"<size> <page>: <rule>: <what>"``, empty when
    none; the visual-review findings among them are written to the review report
    (`review.gate_lines`: the walk's own and the run's), never failing and never dropped."""
    from tests.fixtures.review import gate_lines

    return gate_lines(layout_findings(seen, rules, pages))


#: **The states a walk can serve** (`state_settings`): ``first_use`` (no
#: workspaces folder, no results registry: every first start), ``empty`` (an
#: empty workspaces folder and an empty registry); a configured world is the
#: caller's own (the shared walk's `ui_walk`).
WALK_STATES = ("first_use", "empty")


def state_settings(state: str, root: Path) -> dict[str, str]:
    """The service's settings for a walk's `state` (`WALK_STATES`), its folders
    made under `root`: the launcher's local start (operator controls on for a
    request on this machine's loopback, `SHEPHERD_LOCAL_ENTRY`), the CPU, and
    for ``empty`` an empty workspaces folder and an empty registry.
    `served_page.served_service` gives the service a home, configuration,
    state and settings file of its own, so nothing of the account is read."""
    settings = {"SHEPHERD_LOCAL_ENTRY": "1", "SHEPHERD_BIND_HOST": "127.0.0.1",
                "SHEPHERD_DEVICE": "cpu"}
    if state == "first_use":
        return settings
    if state == "empty":
        for name in ("workspaces", "registry"):
            (root / name).mkdir(parents=True, exist_ok=True)
        return {**settings, "SHEPHERD_WORKSPACES_ROOT": str(root / "workspaces"),
                "SHEPHERD_REGISTRY": str(root / "registry")}
    raise ValueError(f"no walk state {state!r}")


#: The layout measure's windows (the owner's decisions of 2026-11-23 and R-ARR, D11 of
#: 2026-11-24): the owner's two windows (1850 x 960, 1550 x 830), a laptop (1366 x 768), the
#: display floor (1280 x 720), a large screen (2560 x 1440: nothing stretched past readability),
#: one window under the floor's height (1280 x 640, 150 % of 1920 x 960: side by side, drawn at
#: its own height, the frame not scrolling: LR2g), a window wider than tall that stacks (1100 x 1050: under
#: the side-by-side floor's width, never scrolled sideways) and its twin a little taller than
#: wide (1050 x 1100: the owner's other D11 example; the L8 LOOK5's L8-1, Training's fold opening
#: and closing there with no input, was in no walk), two portrait windows (a 1080p and a 1440p
#: screen turned upright, 1080 x 1920 and 1440 x 2560: the stacked arrangement), then the
#: owner's again (back from the short window and from stacked).
LAYOUT_SIZES = ((1850, 960), (1550, 830), (1366, 768), (1280, 720), (2560, 1440), (1280, 640),
                (1100, 1050), (1050, 1100), (1080, 1920), (1440, 2560), (1850, 960))


def layout_stops(pages: tuple[str, ...] = UI_PAGES, sizes: tuple[tuple[int, int], ...] = LAYOUT_SIZES,
                 *, focus: bool = False) -> list[dict[str, Any]]:
    """The stops of a layout measure: each page at each size, checked (the
    layout rules included), with no focus walk unless `focus`."""
    return [{"size": [w, h], "page": page, **({} if focus else {"focus": False})}
            for page in pages for w, h in sizes]


def walk_state(state: str, tmp_path: Path, stops: list[dict[str, Any]], *,
               shots: Path | None = None, extra_js: str | None = None,
               timeout: int | None = None, condition: dict[str, Any] | None = None,
               footer: int | None = None) -> list[dict[str, Any]]:
    """**Serve the dashboard in a walk state and walk it** (`WALK_STATES`,
    `state_settings`; `served_page.served_service`, `walk_ui`): what each stop
    recorded. A page's lane measures its own pages at first use with
    ``layout_problems(walk_state("first_use", tmp, layout_stops(("training",))))``.
    Its runtime footer is the stood-in one (`conditions.footer_report`): `footer` issues, by
    default the baseline's one (LR1e: never the host's own); `condition`, a standard test
    condition's walk options (`conditions.walk_options`)."""
    from tests.fixtures.conditions import BASELINE_FOOTER
    from tests.fixtures.served_page import served_service

    root = Path(tmp_path)
    settings = state_settings(state, root / "data")
    # The service's own folders (its home, data and state are all under `root`) and the code's;
    # the folders Settings shows it may show (LR1d's unsafe output).
    paths = {"server": [str(root.resolve()), str(Path(__file__).resolve().parents[2])],
             "allowed": [v for v in settings.values() if v.startswith("/")]}
    with served_service(root / "service", settings,
                        footer=BASELINE_FOOTER if footer is None else footer) as page:
        return walk_ui(page, root, stops, shots=shots, extra_js=extra_js, timeout=timeout, state=state,
                       server_paths=paths, condition=condition)


#: **What the shared model list's tree shows, read where the browser draws it**
#: (D04, `model_list._tree_html`; a page init script): ``window.__shepTree(root)``
#: gives its groups (each its runs and files drawn), its runs (words, whether
#: unfolded) and its files (key, words, selected),
#: each drawn or folded away by what the page shows (`hidden`, a box), the
#: count line beside it, and a selection the list says it does not show.
TREE_JS = r"""
(() => {
  window.__shepTree = (root) => {
    const el = document.querySelector(root);
    if (!el) { return null; }
    const shown = (t) => !t.hidden && t.getBoundingClientRect().height > 0;
    const text = (t) => (t ? t.innerText.replace(/\s+/g, ' ').trim() : null);
    const opened = (b) => !!b && b.getAttribute('aria-expanded') === 'true';
    return {
      groups: [...el.querySelectorAll('tbody[data-node]')].map((body) => ({
        node: body.getAttribute('data-node'),
        runs: [...body.querySelectorAll('tr.shep-tree-run')].filter(shown).length,
        files: [...body.querySelectorAll('tr[data-key]')].filter(shown).length,
      })),
      runs: [...el.querySelectorAll('tr.shep-tree-run')].map((tr) => ({
        node: tr.getAttribute('data-fold'), words: text(tr.querySelector('td')),
        shown: shown(tr), open: opened(tr.querySelector('button.shep-fold')),
      })),
      files: [...el.querySelectorAll('tr[data-key]')].map((tr) => ({
        key: tr.getAttribute('data-key'), words: text(tr.querySelector('td')),
        shown: shown(tr), selected: tr.getAttribute('aria-current') === 'true',
      })),
      outside: text(el.querySelector('.shep-list-outside')),
      fit: fit(el.querySelector('table.shep-mtree')),
    };
  };
  // Whether the tree fits its frame (its width against its wrapper's), and every
  // word a shown row splits over two lines (D8: a narrow frame never cuts a word).
  const fit = (table) => {
    if (!table) { return null; }
    const wrap = table.closest('.shep-tbl-wrap');
    const split = [];
    const walk = document.createTreeWalker(table, NodeFilter.SHOW_TEXT);
    for (let node = walk.nextNode(); node; node = walk.nextNode()) {
      for (const m of node.data.matchAll(/\S+/g)) {
        const range = document.createRange();
        range.setStart(node, m.index);
        range.setEnd(node, m.index + m[0].length);
        if (range.getClientRects().length > 1) { split.push(m[0]); }
      }
    }
    return { over: Math.round(table.getBoundingClientRect().width - wrap.clientWidth), split };
  };
})();
"""


def repeat_findings(seen: list[dict[str, Any]], allowed: dict[str, int] | None = None) -> list[dict[str, Any]]:
    """**A fact said more than once on one screen** (the WebUI skill's §1.2
    and §12; INT-AUDIT, B27-5), from a walk (`walk_ui`): each fingerprint a
    checked stop drew (``repeats``) said more times than once, or than
    `allowed` gives its page (a page whose second place has a reason the
    caller states), as a ``fingerprint-repeat`` entry (visual review: a repeat
    is delivered with its reason, the PLAN's §5.2), its line ``"<size> <page>:
    fingerprint <hex> said <n> times"``."""
    from tests.fixtures.review import finding

    allowed = allowed or {}
    out: list[dict[str, Any]] = []
    for stop in (s for s in seen if "repeats" in s):
        where = " ".join(p for p in (stop["size"], stop["page"], stop.get("tag"), stop.get("open")) if p)
        for fact, times in stop["repeats"].items():
            if times > allowed.get(stop["page"], 1):
                what = f"fingerprint {fact} said {times} times"
                out.append(finding("fingerprint-repeat", what, where=where, line=f"{where}: {what}", stop=stop))
    return out


def repeat_problems(seen: list[dict[str, Any]], allowed: dict[str, int] | None = None) -> list[str]:
    """**The repeat count's gate** (`repeat_findings`): none of its findings is the gate's (a
    repeated fact is visual review, delivered with its reason, the PLAN's §5.2), so it returns
    no line; each repeat is written to the review report (`review.gate_lines`), never dropped.
    A whole statement drawn twice where it misleads is the gate's, found by a relation of its
    own (LR1c)."""
    from tests.fixtures.review import gate_lines

    return gate_lines(repeat_findings(seen, allowed))


def _said(stderr: str) -> str:
    """A script's error output with a walk's progress lines (``walk: …``) down to the last."""
    lines = (stderr or "").splitlines()
    progress = [line for line in lines if line.startswith("walk: ")]
    rest = [line for line in lines if not line.startswith("walk: ")]
    return "\n".join(progress[-1:] + rest)


def run_node(script: str, tmp_path: Path, *args: str, timeout: int = 400) -> Any:
    """Run a Node script (Playwright resolvable, `node_with_playwright`; the
    caller skips without it) and return the JSON it prints."""
    found = node_with_playwright()
    assert found is not None, "Node with Playwright is not installed"
    node, env = found
    path = tmp_path / "page.cjs"
    path.write_text(script, encoding="utf-8")
    try:
        result = subprocess.run([node, str(path), *args], env=env, capture_output=True, text=True,
                                timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        # Stopped at its limit: where it was (a walk names each stop as it reaches it).
        said = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr or ""
        raise AssertionError(f"the script ran past its {timeout} s; {_said(said)}") from exc
    assert result.returncode == 0, _said(result.stderr)
    return json.loads(result.stdout)


__all__ = ["LAYOUT_RULES", "LAYOUT_SIZES", "LOOK_JS", "PTR_SIZES", "QUEUE_JS", "READ_ONLY_HEADERS",
           "STAGE_HINTS", "TREE_JS", "TYPE_SIZES", "TYPE_WEIGHTS", "UI_PAGES", "UI_RULES", "UI_SIZES",
           "UI_WALK_JS", "WALK_BROWSER_ENV", "WALK_MARKS", "WALK_PARTS", "WALK_START_SECONDS", "WALK_STATES", "WALK_STOP_SECONDS",
           "FOCUS_RULES", "UI_RULES_UNFOCUSED", "focus_measured",
           "floor_size", "layout_findings", "layout_problems", "layout_stops", "node_with_playwright",
           "repeat_findings", "repeat_problems", "run_node", "shot_dirs", "state_settings", "ui_findings", "ui_problems",
           "walk_limit", "walk_state", "walk_ui"]
