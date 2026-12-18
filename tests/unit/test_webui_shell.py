"""
The dashboard's shell (M5-2, UI-A): navigation, the page contract, the head.
============================================================================
`src/webui/shell.py`, `src/webui/app.py`. What these pin:

- **two navigation levels**: "Diagnosis (clinical)" first and selected,
  "Research (pre-clinical)", "⚙ Settings" aligned right; under Research,
  Datasets · Training · Fine-tune · Test · Models with Training selected; both levels wrap,
  never into an overflow menu; each page in its own tab with its elem_id;
- **the page contract**: each builder is called with the one context; Test
  and Models hold the one-line temporary body until their builders exist;
  a cross-link from any page, Diagnosis included, switches both levels
  (`go`); the shared timers are created outside ``gr.Tabs``; a research page
  refreshes when it is shown, and only it: its own tab, or Research while it
  is the page shown (`on_page_open`, the page tokens), once per opening even
  when both selects fire; ``ctx.location`` says
  which page is shown; every gated act is followed by the chips' read;
- **the browser title** follows the location;
- **the head**: the shell's and every page's style sheet (`PAGE_CSS`) go in as
  one ``<style>`` element, since Gradio 6.30 keeps only ``.contain``-prefixed
  selectors inside an ``@media`` rule of the mount's ``css``; the theme's text
  sizes are never under 14 px; the page is always light (Gradio's dark class is
  kept off); Gradio's footer is off; the segmented control's selected option
  is dark text on white;
- the access log keeps the no-queue event path quiet (the chips' timer);
- **one choice, one request** (UI-11): a select's choice is wired through
  `shell.picked` everywhere in the dashboard, and in a browser one pick of a
  Dropdown, by pointer or by keys, is one request and the page's own write of
  its value is none;
- **the shared UI measurement check** (D08, INT-AUDIT; `tests/fixtures/browser.py`):
  the service on the demo workspace, one browser through every page at the
  representative sizes and back (`ui_walk`): the layout decision at each, and
  the check's rules (no sideways page scroll, one scroll region per area,
  nothing over a focused control, text and type scale, borders and focus at
  3:1, the stage hint plain text inside the research pages' row and off its
  tabs, one " · " per option);
- **the stage hint** (the stage-hint package of 2026-11-21, N1-N7): one
  mapping of the research pages to their stage, the hint it feeds after the
  research tablist, the hint per page and along every path that changes the
  page (a click, keys, a cross-link, a reload) whatever job runs, none on
  Diagnosis or Settings, a hovered tab never read as selected, and the hint
  inside the row and off the tabs in a narrow window and with larger text.

Module: tests/unit/test_webui_shell.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")

from src.webui import shell  # noqa: E402


def _built(pages=None):
    from src.webui.app import PAGES

    with gr.Blocks() as demo:
        ctx = shell.build_shell(demo, pages or PAGES)
    return demo, ctx


@pytest.fixture(scope="module")
def built():
    return _built()


def _tabs(demo):
    return [b for b in demo.blocks.values() if isinstance(b, gr.Tab)]


def test_two_levels_in_order_with_their_defaults(built):
    demo, ctx = built
    assert ctx.nav.selected == shell.CLINICAL and ctx.research_nav.selected == shell.TRAINING
    assert ctx.nav.overflow_behavior == "wrap" and ctx.research_nav.overflow_behavior == "wrap"
    outer = [t for t in _tabs(demo) if t.elem_id and t.elem_id.startswith("shep-tab-")]
    assert [(t.label, t.id) for t in outer] == [
        ("Diagnosis (clinical)", "clinical"), ("Research (pre-clinical)", "research"),
        ("⚙ Settings", "settings")]
    assert [t.alignment for t in outer] == ["left", "left", "right"]
    inner = [t for t in _tabs(demo) if t.elem_id and t.elem_id.startswith("shep-page-")]
    assert [(t.label, t.id, t.elem_id) for t in inner] == [
        ("Datasets", "datasets", "shep-page-datasets"), ("Training", "training", "shep-page-training"),
        ("Fine-tune", "finetune", "shep-page-finetune"),
        ("Test", "test", "shep-page-test"), ("Models", "models", "shep-page-models")]
    assert shell.RESEARCH_TABLIST_LABEL == (
        "Research pages: Prepare (Datasets, Training, Fine-tune), Evaluate (Test, Models)")


def test_the_research_tabs_sit_inside_research(built):
    demo, ctx = built
    config = demo.get_config_file()
    research_tab = ctx.tabs[shell.RESEARCH]

    def find(node, wanted):
        if node["id"] == wanted:
            return node
        for child in node.get("children", []):
            hit = find(child, wanted)
            if hit:
                return hit
        return None

    research = find(config["layout"], research_tab._id)
    assert find(research, ctx.research_nav._id) is not None


def test_every_page_needs_its_builder_and_no_placeholder_is_left():
    """M5-3 review ARCH-6: every page is built (UI-D shipped Test and Models),
    so a missing builder is a KeyError when the shell is built, as Diagnosis'
    and Settings' are, never a "being built in M5" body shown silently."""
    from src.webui.app import PAGES

    for missing in (shell.TEST, shell.MODELS):
        with pytest.raises(KeyError):
            _built({k: v for k, v in PAGES.items() if k != missing})
    assert not hasattr(shell, "TEMPORARY_BODY")
    demo, _ctx = _built(dict(PAGES))
    assert not [b for b in demo.blocks.values()
                if isinstance(b, gr.Markdown) and "being built" in str(b.value)]


def test_every_builder_gets_the_one_context_and_can_cross_link():
    """Diagnosis is built first; it can still link to a research page, both
    levels at once."""
    seen = {}

    def builder(name):
        def build(ctx):
            seen[name] = ctx
            button = gr.Button(f"to models from {name}")
            button.click(lambda: ctx.go(shell.MODELS), None, ctx.nav_outputs)
        return build

    pages = {page: builder(page) for page in (shell.CLINICAL, shell.DATASETS, shell.TRAINING,
                                              shell.FINETUNE, shell.TEST, shell.MODELS,
                                              shell.SETTINGS)}
    demo, ctx = _built(pages)
    assert set(seen) == set(pages) and all(c is ctx for c in seen.values())
    assert ctx.nav_outputs == [ctx.nav, ctx.research_nav, ctx.research_page]
    outer, inner, shown = ctx.go(shell.MODELS)
    assert outer.selected == shell.RESEARCH and inner.selected == shell.MODELS
    assert shown == shell.MODELS          # Research's own refresh is then Models'
    outer, inner, shown = ctx.go(shell.SETTINGS)
    assert outer.selected == shell.SETTINGS and inner == gr.update() and shown == gr.update()
    assert len(ctx.no_nav()) == len(ctx.nav_outputs)
    with pytest.raises(ValueError):
        ctx.go("nowhere")
    links = [fn for fn in demo.fns.values() if fn.outputs == ctx.nav_outputs]
    # Each page's link, and the shell's own: a load opens the page kept (UI-14).
    assert len(links) == 7 + 1 and [fn.name for fn in links].count("_restore") == 1


def test_the_shared_timers_are_outside_the_tabs(built):
    demo, ctx = built
    layout = demo.get_config_file()["layout"]

    def ids(node):
        yield node["id"]
        for child in node.get("children", []):
            yield from ids(child)

    nav_node = next(n for n in _walk(layout) if n["id"] == ctx.nav._id)
    inside = set(ids(nav_node))
    assert ctx.timer_fast._id not in inside and ctx.timer_slow._id not in inside
    assert (ctx.timer_fast.value, ctx.timer_slow.value) == (shell.FAST_SECONDS, shell.SLOW_SECONDS)


def test_a_listener_that_shows_no_progress_has_no_progress_targets(built):
    """BACKLOG 88 (2026-12-01): Gradio 6.30's browser client writes, at an event's start
    and at each of its answers, the loading status of every component any listener has had
    as a progress target (its outputs unless it names others), and reads again the value
    of every component under one that is a container. The page load's `_restore` outputs
    the two navigation ``gr.Tabs``, which hold every page, and the timers' polls ran on
    every page, so once every page had been shown each event cost the browser about half
    a second and an act's answer waited behind the polls' (the shared walk's stall at
    Training's Continue drawer). A listener that shows no progress
    (``show_progress="hidden"``) names no progress target (``show_progress_on=[]``), so
    its events add none to the pass, and no listener's events make the browser visit the
    navigation; where a listener that shows progress shows it is the next test's."""
    demo, ctx = built
    deps = demo.get_config_file()["dependencies"]
    hidden = [d for d in deps if d["show_progress"] == "hidden"]
    assert len(hidden) > 100
    assert [d["id"] for d in hidden if d["show_progress_on"] != []] == []
    targets = {t for d in deps
               for t in (d["outputs"] if d["show_progress_on"] is None else d["show_progress_on"])}
    assert not targets & {ctx.nav._id, ctx.research_nav._id}
    # The shell's own polls and its restore are among them: they name no target.
    named = {demo.fns[d["id"]].name: d for d in hidden}
    assert named["_restore"]["show_progress_on"] == [] and named["read_chips"]["show_progress_on"] == []
    # Applied once more, it changes nothing.
    assert shell.no_hidden_progress_targets(demo) == 0


#: **The most progress targets Gradio's loading-status pass may visit** (BACKLOG 88, the
#: R12 review's T88-R1, 2026-12-01): the components that listeners showing their progress name
#: (`test_a_listener_that_shows_progress_names_the_one_component_where_it_shows`), 17 since
#: that review. Room for a few more acts, not for a listener's outputs again (160 at
#: ``83090f9``, 524 at ``88bbccd``, counted the same way).
PROGRESS_TARGETS_MOST = 24


def test_a_listener_that_shows_progress_names_the_one_component_where_it_shows(built):
    """BACKLOG 88 (the R12 review of ``83090f9``, T88-R1, 2026-12-01): with the hidden
    listeners naming no target, Gradio 6.30's loading-status pass still took 78-82 % of
    the browser's main thread once every page had been shown. At every event's start and
    at each of its answers, the client writes the loading status of every component in
    its record, each found by a search of the whole layout, and reads again the value of
    every component under one that is a container; a hidden listener's event, a timer's
    tick included, adds no output but still pays for the record. The record holds the
    progress targets of every listener that ran, and the listeners showing progress kept
    their outputs as their targets: up to 38 each (38 and 30 for Test's workspace and ↻,
    28 for Diagnosis' Run, 25 for Datasets' import form, 20 for Models' opening) and
    containers among them (Test's note form, Models' results segment, Diagnosis' change
    drawer and identity panel), 160 components in all. (It also holds the inputs of every
    listener whose event has completed, which Gradio keeps whatever the listener names:
    BACKLOG 88.)

    A listener (with a server function) that shows its progress names where
    (``show_progress_on``): one component, the act's own line, in view whenever the reader
    acts, or the region an act that runs for seconds fills (the shell's page contract; the
    R12 recheck's R3-N2 and R4-N1, 2026-12-01), never a container (Tabs, Tab, Column, Row,
    Group, Accordion and the like draw no progress, and each of their descendants is read
    again at every pass) or a State (drawn nowhere); one whose outputs are States only
    names none (``[]``). Their total stays under `PROGRESS_TARGETS_MOST`."""
    from gradio.blocks import BlockContext
    from gradio.components import Component

    demo, _ctx = built
    config = demo.get_config_file()
    deps = config["dependencies"]
    shown = [d for d in deps if d["backend_fn"] and d["show_progress"] != "hidden"]
    assert len(shown) >= 20

    def name(dep):
        fn = demo.fns[dep["id"]]
        return f"{fn.fn.__module__.rsplit('.', 1)[-1]}.{fn.name}"

    assert [name(d) for d in shown if d["show_progress_on"] is None] == []
    assert [(name(d), len(d["show_progress_on"])) for d in shown
            if len(d["show_progress_on"]) > 1] == []
    # None only where nothing it writes is drawn: every output a State (the R12 recheck's N2,
    # 2026-12-01; a listener that shows progress and names none shows it nowhere).
    assert [name(d) for d in shown if d["show_progress_on"] == []
            and not all(isinstance(demo.blocks[o], gr.State) for o in d["outputs"])] == []
    targets = {t for d in deps if d["backend_fn"]
               for t in (d["outputs"] if d["show_progress_on"] is None else d["show_progress_on"])}
    # A container: a layout block (Gradio 6.30's gr.HTML is a BlockContext too, but a
    # component that draws its own progress), or any block holding others in the layout.
    holds = {node["id"] for node in _walk(config["layout"]) if node.get("children")}

    def drawn_on_nothing(block):
        return (block._id in holds or isinstance(block, gr.State)
                or (isinstance(block, BlockContext) and not isinstance(block, Component)))

    assert sorted((type(demo.blocks[t]).__name__, getattr(demo.blocks[t], "elem_id", None))
                  for t in targets if drawn_on_nothing(demo.blocks[t])) == []
    assert 0 < len(targets) <= PROGRESS_TARGETS_MOST, len(targets)


def test_a_listener_that_shows_progress_shows_the_running_mark_where_it_shows(built):
    """BACKLOG 88 (the R12 recheck's N3, 2026-12-01): narrowed to one ``gr.HTML`` with
    ``show_progress="minimal"``, most acts showed no running mark at all: Gradio 6.30 draws
    neither a timer nor a spinner there, only the line dimmed, which reads as a disabled hint
    (a Test workspace pick, a Kind, the list's read, Models' opening, Preview, Import, Results'
    read, a Save beside its button). The skill's §6: running is the spinner and its word, where
    the answer will appear. Every listener that shows progress on a ``gr.HTML`` with
    ``"minimal"`` gives it `style.RUNNING_MARK` (`shell.progress_on`), whose rule draws them
    while Gradio marks it pending (the next test draws it); one with ``"full"`` (an act that
    runs for seconds and shows its elapsed time) never names a line that also draws it."""
    from src.webui.style import RUNNING_MARK

    demo, _ctx = built
    deps = demo.get_config_file()["dependencies"]
    shown = [(d, demo.blocks[d["show_progress_on"][0]]) for d in deps
             if d["backend_fn"] and d["show_progress"] != "hidden" and d["show_progress_on"]]

    def marked(block):
        return RUNNING_MARK in (block.elem_classes or [])

    def name(dep):
        fn = demo.fns[dep["id"]]
        return f"{fn.fn.__module__.rsplit('.', 1)[-1]}.{fn.name}"

    assert {d["show_progress"] for d, _block in shown} == {"minimal", "full"}
    assert [name(d) for d, block in shown if d["show_progress"] == "minimal"
            and isinstance(block, gr.HTML) and not marked(block)] == []
    assert [name(d) for d, block in shown if d["show_progress"] == "full" and marked(block)] == []
    assert len([d for d, block in shown if marked(block)]) >= 15


_RUNNING_MARK_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
(async () => {
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#t-go-text');
  // What a line draws: its pending mark (Gradio's), the word and the ring (the shared rule's
  // ::after and ::before), whether it is drawn at all, and its height.
  const look = (id) => page.evaluate((i) => {
    const el = document.getElementById(i), c = el.querySelector(':scope > .html-container');
    const ring = getComputedStyle(el, '::before'), word = getComputedStyle(el, '::after');
    return { pending: c.classList.contains('pending'), word: word.content, color: word.color,
             at: [word.position, word.left, word.top], ring: ring.content, spin: ring.animationName,
             ringColor: ring.borderTopColor, shown: getComputedStyle(el).display !== 'none',
             ground: word.backgroundColor, words: getComputedStyle(c).visibility,
             height: Math.round(el.getBoundingClientRect().height), text: c.innerText.trim() };
  }, id);
  const out = { idle: {}, running: {}, answered: {} };
  // Each act in turn (Gradio runs one listener at a time here): before, while it runs, after.
  for (const line of ['empty', 'text', 'form']) {
    out.idle[line] = await look('t-' + line);
    await page.click('#t-go-' + line);
    await page.waitForFunction((i) => !!document.querySelector('#' + i + ' > .html-container.pending'), 't-' + line, { timeout: 20000 });
    // Past Gradio's own 0.15 s transition on the line (its words fade, then are not drawn).
    await page.waitForTimeout(500);
    out.running[line] = await look('t-' + line);
    await page.waitForFunction(() => !document.querySelector('.html-container.pending'), null, { timeout: 30000 });
    await page.waitForTimeout(500);
    out.answered[line] = await look('t-' + line);
  }
  // The running state's colour (§6), as the page resolves it.
  out.status = await page.evaluate(() => { const p = document.createElement('span'); p.style.color = 'var(--shep-status-info)';
    document.body.appendChild(p); const c = getComputedStyle(p).color; p.remove(); return c; });
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_while_an_act_runs_its_line_draws_the_running_mark(tmp_path):
    """BACKLOG 88 (the R12 recheck's N3, 2026-12-01), the drawing: in Gradio 6.30 as the
    dashboard mounts it, a line wired with `shell.progress_on` draws, while its act runs,
    the running mark on its first line (the word Running in the running state's
    colour, the turning ring beside it) in the place of its own words, which are not drawn,
    and with no ground of its own (the R12 recheck's R3-N2: its panel-coloured plate hid the
    Models detail's edge cue under Export's note). An empty note a page hides while it says
    nothing is drawn for it, one line high: under a bar, and in the Datasets form (the
    recheck's R3-N1: hidden there by the form's rule, Kind showed no mark;
    `style.SAYS_NOTHING`). Before and after the act it draws nothing of it. At ``cd10f11``
    the same lines only dimmed; at ``f14799e`` the form's note was hidden while it ran and
    the mark drew the panel's ground over the words it covered."""
    import time

    from src.webui.app import mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")

    def slow(answer):
        def run():
            time.sleep(3)
            return answer
        return run

    with gr.Blocks() as demo:
        with gr.Row(elem_classes=["shep-bar"]):
            empty = shell.plain_html("", elem_id="t-empty", elem_classes=["shep-bar-note"])
        text = shell.plain_html("<p>Read 2026-12-01 10:00 UTC: 3 runs, 5 saved files.</p>",
                                elem_id="t-text")
        # The Datasets form as Import a version builds it: Kind's note, empty while the import
        # folder is set, directly in the form's column.
        with gr.Column(elem_id=shell.page_elem_id("datasets")):
            with gr.Column(elem_classes=["shep-ds-scroll", "shep-ds-form"]):
                form = shell.plain_html("", elem_id="t-form")
        save = gr.Button("Save", elem_id="t-go-empty")
        again = gr.Button("Read again", elem_id="t-go-text")
        kind = gr.Button("Kind", elem_id="t-go-form")
        save.click(slow("<p>Saved.</p>"), outputs=[empty], **shell.progress_on(empty))
        again.click(slow("<p>Read again: 3 runs.</p>"), outputs=[text], **shell.progress_on(text))
        kind.click(slow(""), outputs=[form], **shell.progress_on(form))
    with served(demo, **mount_options()) as base:
        seen = run_node(_RUNNING_MARK_JS, tmp_path, base[:-len("gradio_api")])
    for line in ("empty", "text", "form"):
        idle, running, answered = (seen[step][line] for step in ("idle", "running", "answered"))
        assert idle["word"] == "none" and idle["ring"] == "none" and not idle["pending"], idle
        assert running["pending"] and running["word"] == '"Running"', running
        assert running["ring"] == '""' and running["spin"] == "shep-spin", running
        assert running["shown"] and running["height"] >= 19, (line, running)
        assert answered["word"] == "none" and not answered["pending"], answered
    # No ground of its own: a region's edge cue under it stays drawn (R3-N2).
    assert [line for line in ("empty", "text", "form")
            if seen["running"][line]["ground"] != "rgba(0, 0, 0, 0)"] == [], seen["running"]
    # Over a line's words, in their place: the words kept, not drawn, the mark on their first
    # line; a line that says nothing is the mark's one line, in its flow.
    assert seen["running"]["text"]["at"] == ["absolute", "0px", "0px"], seen["running"]["text"]
    assert seen["running"]["text"]["words"] == "hidden", seen["running"]["text"]
    assert seen["answered"]["text"]["words"] == "visible", seen["answered"]["text"]
    assert seen["running"]["empty"]["at"][0] == seen["running"]["form"]["at"][0] == "static"
    # The word in the running state's colour (§6).
    assert seen["running"]["text"]["color"] == seen["status"] != "", seen
    # The empty notes, hidden while they say nothing, are drawn while their act runs, and
    # hidden again after an answer that says nothing.
    assert not seen["idle"]["empty"]["shown"] and not seen["idle"]["form"]["shown"]
    assert not seen["answered"]["form"]["shown"], seen["answered"]["form"]
    assert seen["answered"]["empty"]["text"] == "Saved." and seen["answered"]["text"]["text"] == (
        "Read again: 3 runs.")


_RUNNING_LINE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
(async () => {
  const browser = await ENGINE.launch();
  const out = {};
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#t-go-reading-a');
  await page.waitForTimeout(500);
  for (const k of ['a', 'b']) {
    // Each row's boxes, the line's, and its mark's (the ring and the word drawn in it: where the
    // line takes no room, toward its control's free side), the choices' words cut or whole.
    const look = (line, button, choice) => page.evaluate(([l, b, c]) => {
      const box = (e) => { const r = e.getBoundingClientRect(); return [Math.round(r.left), Math.round(r.top), Math.round(r.right), Math.round(r.bottom)]; };
      const el = document.getElementById(l), row = el.parentElement, word = getComputedStyle(el, '::after');
      const shown = getComputedStyle(el).display !== 'none', r = el.getBoundingClientRect();
      const wide = 12 + 6 + (parseFloat(word.width) || 0);
      const last = !el.nextElementSibling;
      const mark = !shown ? null : last ? box(el) : [Math.round(r.right - wide), Math.round(r.top), Math.round(r.right), Math.round(r.bottom)];
      const choices = [...document.querySelectorAll('#' + c + ' label')];
      return { shown, word: word.content, ground: word.backgroundColor, mark, row: box(row), button: box(document.getElementById(b)),
               choices: choices.map(box), labels: [...document.querySelectorAll('#' + c + ' [data-testid="block-info"]')].map(box),
               cut: choices.filter((x) => [...x.querySelectorAll('span')].some((sp) => sp.scrollWidth > sp.clientWidth + 1)).length };
    }, [line, button, choice]);
    const seen = { idle: {}, running: {} };
    for (const [line, button, choice] of [['t-reading', 't-go-reading', 't-scope'], ['t-exporting', 't-go-exporting', 't-format']]) {
      seen.idle[line] = await look(line + '-' + k, button + '-' + k, choice + '-' + k);
      await page.click('#' + button + '-' + k);
      await page.waitForFunction((i) => !!document.querySelector('#' + i + ' > .html-container.pending'), line + '-' + k, { timeout: 20000 });
      seen.running[line] = await look(line + '-' + k, button + '-' + k, choice + '-' + k);
      await page.waitForFunction(() => !document.querySelector('.html-container.pending'), null, { timeout: 30000 });
    }
    out[k] = seen;
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_running_line_beside_its_control_takes_no_room_and_stays_in_its_row(tmp_path):
    """BACKLOG 88 (the R12 recheck's R3-N2, 2026-12-01): an act whose answer lands where the
    reader may not see it (Results' tables under the Models detail's edge, Export's note under
    its row) shows its running mark on a line beside the control that starts it
    (`shell.running_line`), in view whenever the control is. The line takes no room in its row
    of fields, idle or running: before a control the row pushes to its end (↻ Read again) its
    mark is drawn back into the room before the control, clear of the choices beside it, never
    cutting their words ("This workspace" was cut to "This worksp…" at 1280 x 720 when the
    line took its room); last in a row of labelled fields (Export) its mark is at the row's top
    right, in the labels' line, clear of the labels and over no box (at 1366 x 768 the line
    took its room and wrapped under the row, at the detail's edge). No control moves when the
    act starts, the mark draws no ground, and idle the line is not drawn. At the Models detail's
    width at the display floor, and at a width where Export ends its choices' line."""
    import time

    from src.webui.app import mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")

    def slow():
        time.sleep(3)
        return gr.update()

    with gr.Blocks() as demo:
        # Models' Results rows as the segment builds them, at the Models detail's width at the
        # display floor (454 px: Export wraps under its choices) and at a width where Export ends
        # their line with less room after it than the mark takes (560 px).
        with gr.Column(elem_id=shell.page_elem_id("models")):
            with gr.Row():
                for k, wide in (("a", 454), ("b", 560)):
                    with gr.Column(scale=0, min_width=wide):
                        with gr.Row(elem_classes=["shep-rs-row", "shep-field-row"]):
                            gr.Radio(["This family", "This workspace"], value="This family",
                                     label="Scope", show_label=False, elem_id=f"t-scope-{k}",
                                     elem_classes=["shep-seg"], container=False)
                            reading = shell.running_line(f"t-reading-{k}")
                            again = gr.Button("↻ Read again", size="sm", elem_id=f"t-go-reading-{k}")
                        with gr.Row(elem_classes=["shep-rs-row", "shep-field-row"]):
                            gr.Radio(["All shown", "Selected"], value="All shown", label="Export")
                            gr.Radio(["CSV", "JSON"], value="CSV", label="Format",
                                     elem_id=f"t-format-{k}")
                            export = gr.Button("Export", size="sm", elem_id=f"t-go-exporting-{k}")
                            exporting = shell.running_line(f"t-exporting-{k}")
                    again.click(slow, outputs=[reading], **shell.progress_on(reading))
                    export.click(slow, outputs=[exporting], **shell.progress_on(exporting))
    with served(demo, **mount_options()) as base:
        seen = run_node(_RUNNING_LINE_JS, tmp_path, base[:-len("gradio_api")])
    # Both of Export's places were met: under its choices, and ending their line.
    wraps = {size: at["idle"]["t-exporting"]["button"][1] > max(c[1] for c in at["idle"]["t-exporting"]["choices"])
             for size, at in seen.items()}
    assert sorted(wraps.values()) == [False, True], (wraps, seen)
    for size, at in seen.items():
        for line in ("t-reading", "t-exporting"):
            idle, running = at["idle"][line], at["running"][line]
            assert not idle["shown"] and running["shown"], (size, line, idle, running)
            assert running["word"] == '"Running"' and running["ground"] == "rgba(0, 0, 0, 0)"
            # Nothing moves, nothing is cut, the mark inside its row's box.
            assert running["button"] == idle["button"] and running["choices"] == idle["choices"], (
                size, line, idle, running)
            assert running["row"] == idle["row"] and running["cut"] == 0, (size, line, running)
            left, top, right, bottom = running["mark"]
            row = running["row"]
            assert row[0] <= left and right <= row[2] and row[1] <= top and bottom <= row[3], (
                size, line, running)
        reading, exporting = at["running"]["t-reading"], at["running"]["t-exporting"]
        # Before ↻: on its line, right of the last choice, left of the button.
        assert max(c[2] for c in reading["choices"]) < reading["mark"][0], (size, reading)
        assert reading["mark"][2] <= reading["button"][0], (size, reading)
        assert reading["mark"][1] >= reading["button"][1] - 2 and reading["mark"][3] <= reading["button"][3] + 2
        # Export's: in the labels' line, right of the labels and over no choice's box.
        assert exporting["mark"][3] <= min(c[1] for c in exporting["choices"]), (size, exporting)
        assert max(lab[2] for lab in exporting["labels"]) < exporting["mark"][0], (size, exporting)


def test_a_listener_shows_its_running_mark_on_a_line_in_view_when_its_reader_acts(built):
    """BACKLOG 88 (the R12 recheck's R3-N2, 2026-12-01): the line a listener names for its
    running mark is in view whenever its reader acts (the page contract), never a region's
    content: a table or a list's rows the reader may have under the region's edge or scrolled
    away. At ``f14799e`` the model list's read named its rows (a region of its own, ``shep-area``:
    scrolled down, its mark at their top was out of view), and Results' opening, read and
    export named the tables and the export note, which lay under the Models detail's edge
    (at 1280 x 720 the tables below the fold; Export's mark cut by the edge). Now the list's read
    shows on its count line, in the list's head, and Results' acts each on a running line in
    the row of the control that starts them (↻ Read again, Export)."""
    from src.webui.style import RUNNING_MARK

    demo, _ctx = built
    config = demo.get_config_file()
    deps = config["dependencies"]

    def name(dep):
        fn = demo.fns[dep["id"]]
        return f"{fn.fn.__module__.rsplit('.', 1)[-1]}.{fn.name}"

    marked = {}
    for d in deps:
        if d["backend_fn"] and d["show_progress"] != "hidden" and d["show_progress_on"]:
            block = demo.blocks[d["show_progress_on"][0]]
            if RUNNING_MARK in (getattr(block, "elem_classes", None) or []):
                marked.setdefault(name(d), []).append(block)
    assert len(marked) >= 10, sorted(marked)
    # Never a region of its own.
    assert sorted(n for n, blocks in marked.items()
                  if any("shep-area" in (b.elem_classes or []) for b in blocks)) == []
    # The list's read (the Models page's opening shows where the list does): its count line.
    for n in ("model_list._refresh", "models_page._open"):
        assert {b.elem_id for b in marked[n]} <= {"shep-models-research-count",
                                                   "shep-models-clinical-count"}, (n, marked[n])
    # Results' acts: a running line in the row of the control that starts each.
    from src.webui.style import RUNNING_LINE

    parent = {}
    for node in _walk(config["layout"]):
        for child in node.get("children", []):
            parent[child["id"]] = node["id"]
    by_elem = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
    for n, control in (("results_segment._on_results_open", "shep-rs-again"),
                       ("results_segment._on_results_read", "shep-rs-again"),
                       ("results_segment._on_results_export", "shep-rs-export")):
        (line,) = marked[n]
        assert RUNNING_LINE in line.elem_classes, (n, line.elem_id)
        assert parent[line._id] == parent[by_elem[control]._id], (n, line.elem_id, control)


def _walk(node):
    yield node
    for child in node.get("children", []):
        yield from _walk(child)


def test_a_research_page_refreshes_only_when_it_is_the_page_shown(built):
    """Returning to Research refreshes the research page shown, never the
    other four (Models' refresh opens every checkpoint)."""
    demo, ctx = built
    tokens = [ctx.page_tokens[p] for p in shell.RESEARCH_PAGES]
    (research,) = [fn for fn in demo.fns.values()
                   if (ctx.tabs[shell.RESEARCH]._id, "select") in fn.targets]
    # Each writer is first given the page shown as it was sent and the time of
    # the last write (`_written`); its own inputs and outputs follow.
    sent, written_at = research.inputs[:2]
    assert research.inputs[2:] == [ctx.location, ctx.research_page, *tokens]
    # queued: Gradio 6.30 dispatches a State's .change only from a queued answer
    assert research.outputs == [ctx.location, *tokens, written_at]
    assert research.queue is not False
    location, *bumped, at = research.fn("datasets 9", 0.0, "clinical", "datasets", 0, 4, 0, 0, 0)
    assert location == "datasets" and at == 9.0 and bumped == [1, gr.update(), gr.update(),
                                                               gr.update(), gr.update()]
    # nothing chosen: Training
    location, *bumped, _ = research.fn("training 9", 0.0, "settings", None, 0, 4, 0, 0, 0)
    assert location == "training" and bumped == [gr.update(), 5, gr.update(), gr.update(),
                                                  gr.update()]
    location, *bumped, _ = research.fn("finetune 9", 0.0, "clinical", "finetune", 0, 0, 2, 0, 0)
    assert location == "finetune" and bumped[2] == 3
    for page in shell.RESEARCH_PAGES:
        (own,) = [fn for fn in demo.fns.values() if (ctx.tabs[page]._id, "select") in fn.targets]
        assert own.inputs == [sent, written_at, ctx.location, ctx.page_tokens[page]]
        assert own.outputs == [ctx.location, ctx.research_page, ctx.page_tokens[page], written_at]
        assert own.fn(f"{page} 9", 0.0, "clinical", 2) == (page, page, 3, 9.0)
        assert own.queue is not False
    # Datasets' refresh hangs on its token, not on any tab's select.
    from src.webui.components import datasets_page

    refresh = [fn for fn in demo.fns.values() if fn.name == "_refresh"
               and (ctx.page_tokens[shell.DATASETS]._id, "change") in fn.targets]
    assert len(refresh) == 1
    assert not [fn for fn in demo.fns.values() if fn.name == "_refresh"
                and any(t[1] == "select" for t in fn.targets)]
    assert datasets_page.create_datasets_page in demo_builders()


def test_a_research_page_refreshes_once_per_opening(built):
    """The first opening of Research, and a cross-link that switches both
    levels, fire Research's select and the inner tab's (Gradio mounts or
    switches it): whichever runs first refreshes the page and sets the
    location; the other finds the page shown and leaves its token. The two
    run one at a time, in order, so the second sees what the first set."""
    demo, ctx = built
    (research,) = [fn for fn in demo.fns.values()
                   if (ctx.tabs[shell.RESEARCH]._id, "select") in fn.targets]
    inner = {page: next(fn for fn in demo.fns.values()
                        if (ctx.tabs[page]._id, "select") in fn.targets)
             for page in shell.RESEARCH_PAGES}
    # first opening: Research's select, then Training's mount select
    location, *bumped, at = research.fn("training 5", 0.0, "clinical", "training", 0, 0, 0, 0, 0)
    assert location == "training" and bumped[1] == 1
    assert inner["training"].fn("training 6", at, location, 1) == (
        "training", "training", gr.update(), 6.0)
    # the other order: the inner select first, then Research's
    page, _, token, at = inner["models"].fn("models 5", 0.0, "clinical", 0)
    assert (page, token) == ("models", 1)
    assert research.fn("models 5", at, page, "models", 0, 0, 0, 0, 1) == (
        "models", gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), 5.0)
    # within Research, another page's tab still refreshes it
    assert inner["test"].fn("test 7", 6.0, "training", 4) == ("test", "test", 5, 7.0)
    # returning to Research from another page refreshes the page shown
    assert research.fn("test 8", 7.0, "settings", "test", 0, 0, 0, 5, 0)[4] == 6
    for fn in (research, *inner.values()):
        assert fn.concurrency_id == shell.OPEN_PAGE_CONCURRENCY and fn.concurrency_limit == 1


def demo_builders():
    from src.webui.app import PAGES

    return set(PAGES.values())


def test_the_location_follows_the_page_shown(built):
    """Every writer of the location (Diagnosis', Settings', Research's and
    each research tab's select) is queued in one group of one, each select
    sent once (UI-14, B46-mount: Diagnosis' and Settings' ran without the
    queue, so the select Diagnosis' tab fires when it mounts could write the
    location after a page opened later)."""
    demo, ctx = built
    for tab in (shell.CLINICAL, shell.SETTINGS):
        shown = [fn for fn in demo.fns.values() if (ctx.tabs[tab]._id, "select") in fn.targets
                 and fn.outputs[0] is ctx.location]
        assert len(shown) == 1 and shown[0].fn(f"{tab} 3.5", 0.0) == (tab, 3.5)
    writers = [fn for fn in demo.fns.values() if ctx.location in fn.outputs]
    assert len(writers) == 2 + 1 + len(shell.RESEARCH_PAGES)
    for fn in writers:
        assert fn.queue is not False and fn.concurrency_id == shell.OPEN_PAGE_CONCURRENCY
        assert fn.concurrency_limit == 1 and fn.trigger_mode == "multiple", fn.name
        # V-RB1-1: each is given the page shown as it was sent, and when.
        sent, written_at = fn.inputs[:2]
        assert fn.js == shell.SENT_JS and sent.visible is False
        assert fn.outputs[-1] is written_at and written_at is writers[0].inputs[1]


def test_the_brand_is_the_pages_one_level_one_heading():
    """Verification of fcc3dea (V-AUD-1, axe page-has-heading-one on every
    page): the shell's title was a div and the panels' titles h2, so no page
    had a level-1 heading. The brand is the one h1, drawn as before (no
    heading size or margin of its own); nothing else in the dashboard draws
    one. Fails on fcc3dea."""
    from pathlib import Path

    assert shell._brand_html() == f'<h1 class="shep-brand">{shell.BRAND}</h1>'
    webui = Path(shell.__file__).resolve().parent
    drawn = sorted(str(path.relative_to(webui)) for path in webui.rglob("*.py")
                   if "<h1" in path.read_text(encoding="utf-8"))
    assert drawn == ["shell.py"], drawn
    from src.webui.style import SHELL_CSS

    assert "#shep-brand h1.shep-brand { margin: 0; padding: 0;" in SHELL_CSS


def test_a_location_writer_writes_only_for_the_page_shown_as_it_was_sent(built):
    """Verification of fcc3dea (V-RB1-1): after a reload of Research ›
    Training, Diagnosis' tab sent the select it sends as it mounts after the
    restore had opened Training, so the session's location ended on Diagnosis
    while Training was shown, and every Training poll idled. Every writer now
    writes only when the page shown as it was sent is its own, and never over
    a write sent after it; with no head script it writes as asked. Fails on
    fcc3dea, whose writers take no such input."""
    demo, ctx = built
    clinical, research, models = (
        next(fn for fn in demo.fns.values()
             if (ctx.tabs[tab]._id, "select") in fn.targets and ctx.location in fn.outputs)
        for tab in (shell.CLINICAL, shell.RESEARCH, shell.MODELS))
    nothing = (gr.update(), gr.update())
    # Sent by the mount while Training is shown: nothing written.
    assert clinical.fn("training 3110.4", 2997.0) == nothing
    # Sent before a write applied already (it arrived after it): nothing.
    assert clinical.fn("clinical 1400.0", 2997.0) == nothing
    assert models.fn("models 10", 20.0, "clinical", 0) == (gr.update(),) * 4
    assert research.fn("clinical 30", 0.0, "clinical", "models", 0, 0, 0, 0, 0) == (
        gr.update(),) * 7
    # Its own page shown, sent after the last write: written, with its time.
    assert clinical.fn("clinical 3200", 2997.0) == ("clinical", 3200.0)
    # No head script: written as asked.
    assert clinical.fn("", 2997.0) == ("clinical", gr.update())
    assert "sent: sent" in shell.SHELL_HEAD and "performance.now()" in shell.SHELL_HEAD


def test_a_load_opens_the_page_this_tab_kept_and_nothing_else(built):
    """UI-14 (B32-UI8): the shell built level 1 with Diagnosis selected and
    kept no page, so every reload landed on Diagnosis. The page load hands
    the page the head script kept (`KEPT_PAGE`) to `_restore`, which opens a
    research page or Settings as a cross-link does and leaves Diagnosis,
    nothing kept or a value no page has."""
    demo, ctx = built
    (restore,) = [fn for fn in demo.fns.values() if fn.name == "_restore"]
    assert ("load" in {t[1] for t in restore.targets})
    assert restore.outputs == ctx.nav_outputs and "ShepShell.kept" in restore.js
    assert len(restore.inputs) == 1 and restore.inputs[0].visible is False
    nav, inner, page = restore.fn("models")
    assert (nav.selected, inner.selected, page) == ("research", "models", "models")
    assert restore.fn("settings")[0].selected == "settings"
    for kept in ("clinical", "", None, "nowhere", "<script>", ["models"]):
        assert restore.fn(kept) == ctx.no_nav(), kept
    # What is kept, and where: the page id only, for this browser tab.
    assert f"var KEPT = '{shell.KEPT_PAGE}'" in shell.SHELL_HEAD
    assert "sessionStorage" in shell.SHELL_HEAD and "localStorage" not in shell.SHELL_HEAD
    assert "restored: function" in shell.SHELL_HEAD


def test_on_page_open_runs_on_its_own_tab_for_a_first_level_page():
    seen = {}

    def clinical(ctx):
        box = gr.Textbox()
        ctx.on_page_open(shell.CLINICAL, {"fn": lambda: "x", "outputs": [box]})
        seen["ctx"] = ctx

    pages = {**{page: (lambda ctx: None) for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
             shell.CLINICAL: clinical}
    demo, ctx = _built(pages)
    assert [fn for fn in demo.fns.values() if (ctx.tabs[shell.CLINICAL]._id, "select") in fn.targets
            and fn.outputs != [ctx.location]]
    with pytest.raises(ValueError):
        ctx.on_page_open("nowhere", {"fn": lambda: None})


def test_every_gated_act_is_followed_by_the_chips_read(built):
    """Training Start, Continue…, Continue Training, Stop (asking and
    confirming), Check checkpoint and the parent list's Refresh, Fine-tune's
    base list and Start, Diagnosis' Change model… (it lists checkpoints),
    Settings Apply and Restart: each act's chain reads the chips again."""
    from src.webui.components.chips import read_chips

    demo, _ctx = built
    by_id = demo.fns

    def chain_reads_chips(fn):
        current = fn
        for _ in range(4):
            nxt = [d for d in by_id.values() if d.trigger_after == current._id]
            if not nxt:
                return False
            current = nxt[0]
            if current.fn is read_chips:
                return True
        return False

    names = {"_on_start", "_on_stop", "_on_resume", "_on_change_model",
             "_on_apply", "_on_restart", "_on_check_continue", "_on_stop_request",
             "_on_continue_open", "_on_finetune_bases", "_on_finetune_start",
             "_on_finetune_stop_request", "_on_finetune_stop"}
    acts = [fn for fn in by_id.values() if fn.name in names
            or getattr(getattr(fn.fn, "__wrapped__", None), "__name__", None) in names]
    found = {fn.name if fn.name in names else fn.fn.__wrapped__.__name__ for fn in acts}
    assert found == names
    for fn in acts:
        assert chain_reads_chips(fn), fn.name
    # the Continue drawer's parent list Refresh
    from src.webui.components import training_console as tc

    refreshes = [fn for fn in by_id.values() if fn.fn is tc._refresh_checkpoints]
    assert any(chain_reads_chips(fn) for fn in refreshes)


def test_the_title_follows_the_location():
    assert shell.TITLES == {
        "clinical": "Diagnosis · Clinical — SHEPHERD-Advanced",
        "settings": "Settings — SHEPHERD-Advanced",
        "datasets": "Datasets · Research — SHEPHERD-Advanced",
        "training": "Training · Research — SHEPHERD-Advanced",
        "finetune": "Fine-tune · Research — SHEPHERD-Advanced",
        "test": "Test · Research — SHEPHERD-Advanced",
        "models": "Models · Research — SHEPHERD-Advanced",
    }
    from src.webui.components.help import as_json_for_script

    assert as_json_for_script(shell.TITLES) in shell.SHELL_HEAD
    assert as_json_for_script(shell.RESEARCH_TABLIST_LABEL) in shell.SHELL_HEAD
    from src.webui.app import create_gradio_app
    assert create_gradio_app().title == shell.TITLES["clinical"]


def test_the_head_carries_the_style_sheets_and_both_scripts():
    from src.webui.app import PAGE_CSS, dashboard_head, mount_options
    from src.webui.components import datasets_page
    from src.webui.components.help import HELP_CSS, HELP_HEAD
    from src.webui.style import SHELL_CSS

    options = mount_options()
    head = options["head"]
    assert head.startswith("<style>") and SHELL_CSS in head and HELP_CSS in head
    assert HELP_HEAD in head and shell.SHELL_HEAD in head
    # Each page's own style sheet is registered beside its builder.
    assert datasets_page.PAGE_CSS in PAGE_CSS and datasets_page.PAGE_CSS in head
    assert head.index(datasets_page.PAGE_CSS) < head.index("</style>")
    extra = "#shep-page-test .x { font-size: 15px; }"
    assert extra in dashboard_head((*PAGE_CSS, extra))
    assert "#shep-ds-table" not in SHELL_CSS          # a page's rules live in its module
    # The one-screen rule reaches the page frame (keyed off the layout pass's
    # attribute on the root element): it is not left to `css`.
    from src.webui.style import SIDE, STACK
    assert SIDE + " {" in head and STACK + " {" in head
    assert "@media" not in options["css"].split("@font-face")[-1]
    assert "</style>" not in SHELL_CSS + HELP_CSS
    assert "IBM Plex Sans" in options["css"]


def test_no_text_size_is_under_14px():
    """The theme's text sizes are the type scale's, in rem (LR2h): 14 px and up at the
    browser's default 16 px, following the reader's setting."""
    from src.webui.app import TEXT_SIZE, _dashboard_theme

    sizes = [TEXT_SIZE.xxs, TEXT_SIZE.xs, TEXT_SIZE.sm, TEXT_SIZE.md, TEXT_SIZE.lg]
    assert all(s.endswith("rem") and float(s[:-3]) * 16 >= 14 for s in sizes)
    assert TEXT_SIZE.md == "0.9375rem"
    theme = _dashboard_theme()
    assert (theme.text_xxs, theme.text_xs, theme.text_sm, theme.text_md) == (
        "0.875rem", "0.875rem", "0.875rem", "0.9375rem")
    css_sizes = re.findall(r"font-size:\s*([0-9.]+)(px|rem)", shell.SHELL_HEAD)
    assert css_sizes == []           # the shell's script sets no size


def test_the_shell_css_never_shrinks_text_under_14px():
    from src.webui.app import DASHBOARD_CSS, DASHBOARD_HEAD

    for css in (DASHBOARD_CSS, DASHBOARD_HEAD):
        for value, unit in re.findall(r"font-size:\s*([0-9.]+)(px|rem|em)", css):
            px = float(value) * (16 if unit == "rem" else 1)
            assert unit != "em" and px >= 14, (value, unit)


def test_the_page_is_always_light_and_gradios_footer_is_off():
    """Gradio's dark mode (the system's setting, or ?__theme=dark) would leave
    its near-white prose on the dashboard's light page: the head script keeps
    its class off the body and asks for light in the address."""
    from src.webui.app import mount_options
    from src.webui.style import SHELL_CSS

    assert "classList.remove('dark')" in shell.SHELL_HEAD
    assert "attributeFilter: ['class']" in shell.SHELL_HEAD
    assert "searchParams.set('__theme', 'light')" in shell.SHELL_HEAD
    assert "color-scheme: light" in SHELL_CSS
    # No footer: its "Settings" duplicated the ⚙ Settings tab and offered Dark.
    assert mount_options()["footer_links"] == []


def test_the_segmented_controls_selected_option_is_dark_on_white():
    from src.webui.style import SHELL_CSS

    rule = next(line for line in SHELL_CSS.splitlines()
                if line.startswith(".shep-seg .wrap label.selected {"))
    assert "background: #fff" in rule and "color: var(--shep-text) !important" in rule


def test_the_no_queue_event_path_is_kept_out_of_the_access_log():
    from src.api.main import _QUIET_PREFIXES

    assert "/ui/gradio_api/run/" in _QUIET_PREFIXES


def test_a_page_can_be_built_alone_with_a_standalone_context():
    from src.webui.components.datasets_page import create_datasets_page

    with gr.Blocks() as demo:
        ctx = shell.standalone_context(demo)
        create_datasets_page(ctx)
    assert {"shep-ds-table", "shep-ds-details", "shep-ds-use"} <= {
        getattr(b, "elem_id", None) for b in demo.blocks.values()}


def test_plain_html_has_no_prose_css_and_no_default_click():
    """No prose CSS and no default click script: only the shared disclosure
    keeper, then the caller's own script."""
    from src.webui.components.renderers import KEEP_OPEN_JS

    with gr.Blocks():
        block = shell.plain_html("<b>x</b>", elem_id="x", elem_classes="extra")
        own = shell.plain_html("", js_on_load="var own = 1;")
    assert block.apply_default_css is False and block.js_on_load == KEEP_OPEN_JS
    assert own.js_on_load == KEEP_OPEN_JS + "var own = 1;"
    assert block.elem_classes == ["shep-html", "extra"]


def test_every_html_an_event_draws_keeps_its_disclosures_as_the_reader_left_them():
    """Every ``gr.HTML`` of the dashboard that an event draws (any listener's
    output: a poll's, a tick's, a render's or the reader's own act's) runs
    the shared keeper (`renderers.KEEP_OPEN_JS`) once, before its own script,
    so a ``details`` or an ``aria-expanded`` popover it holds stays as the
    reader left it when it is drawn again. What a region holds is its
    renderers' choice at run time, so every one is listed from the built app.
    On fcc3dea 128 of the 133 had none: only the regions a poll or a render
    draws again were wired (T08-flow-2), and those the reader's own acts draw
    again (the "Set by you" lines, the Continue drawer's preview, Models'
    details and records) closed a Details the reader had opened."""
    from src.webui.app import create_gradio_app
    from src.webui.components.renderers import KEEP_OPEN_JS

    demo = create_gradio_app()
    drawn = {block._id: block for fn in demo.fns.values() for block in fn.outputs
             if isinstance(block, gr.HTML)}
    names = {key: getattr(block, "elem_id", None) or f"#{key}" for key, block in drawn.items()}
    assert len(drawn) >= 130, len(drawn)
    unkept = sorted(names[key] for key, block in drawn.items()
                    if not (block.js_on_load or "").startswith(KEEP_OPEN_JS))
    assert unkept == [], unkept
    assert [names[key] for key, block in drawn.items()
            if block.js_on_load.count(KEEP_OPEN_JS) != 1] == []
    # Among them, regions only the reader's own acts draw again.
    assert {"shep-train-setby", "ft_setby", "continue_preview", "shep-mp-detail-top",
            "shep-mp-records"} <= set(names.values())


def _disclosures_named(markup: str) -> list:
    """What `renderers.KEEP_OPEN_JS` keys each disclosure of `markup` by: the
    ``data-keep`` of the disclosure itself or of its nearest element around
    it (``None`` where none names it), in order."""
    from html.parser import HTMLParser

    void = {"area", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}

    class Names(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.stack, self.found = [], []

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            named = attrs.get("data-keep")
            if named is None:
                named = next((n for _t, n in reversed(self.stack) if n is not None), None)
            if tag == "details" or ("aria-expanded" in attrs and "aria-controls" in attrs):
                self.found.append(named)
            if tag not in void:
                self.stack.append((tag, attrs.get("data-keep")))

        def handle_endtag(self, tag):
            while self.stack:
                if self.stack.pop()[0] == tag:
                    break

    parser = Names()
    parser.feed(markup)
    return parser.found


def test_a_region_that_can_show_another_thing_names_what_its_disclosures_are_of():
    """The review of 5033d29: the keeper runs on every drawn HTML (4c72a2d),
    and keys a disclosure by what its region names (`renderers.keep_as`), its
    words and its place; a region that names nothing is its one thing. The
    regions that show one of many named nothing, so a "Details ›" opened for
    one model was drawn open for the next one selected (the same for a
    record, a candidate's "More paths", a workspace's manifest, the Continue
    drawer's settings and a result's folds); before 4c72a2d they closed on
    every drawing. Each such region's renderer names the thing shown, so
    every disclosure it draws for one thing is named, drawn again for the
    same thing by the same names, and for another thing by none of them."""
    from src.webui.components import datasets_page as dsp
    from src.webui.components import diagnosis_panel as dp
    from src.webui.components import models_page as mp
    from src.webui.components import results_segment as rs
    from src.webui.components import training_console as tc

    def model(name):
        return {"sha256": name[0] * 64, "architecture": "gatv2", "run": f"run-{name}",
                "filename": f"{name}.pt"}

    def record(digit, sequence):
        return {"source": digit * 64, "cohort": {"label": "cohort", "role": "test"},
                "registration": {"sequence": sequence, "registered_at": "2026-11-17T00:00:00Z"}}

    def candidate(disease):
        paths = [["HP:1", f"G{n}", disease] for n in range(5)]
        return dp.details_outputs({"candidates": [{"rank": 1, "disease_id": disease,
                                                   "evidence_package": {"direct_paths": paths}}]},
                                  1, "paths")["details_html"]["value"]

    def workspace(name):
        rows = [{"name": n, "trainable": True, "facts": {"bound": [("Graph", "a" * 64)]}}
                for n in ("ws_a", "ws_b")]
        return dsp.details_html({"rows": rows}, name)

    def checked(run):
        preview = {"ok": True, "parent": f"gatv2/{run}/last.pt", "sha256": run[-1] * 64,
                   "inherited": {"learning_rate": 0.001}, "action": "continue 5 more epochs"}
        return tc._check_html(preview, tc.CONTINUE_FROM_LIST, listed=f"gatv2/{run}/last.pt")

    reference = "mims-harvard/SHEPHERD@e95433a disease run_*.sh script (lr 1e-5; README U3, U8)"
    row = {"protocol": "disease", "result": "ok", "data": {"kind": "supplied"},
           "exposure": {"r10": None}, "model": {"reference": reference}}
    regions = {
        "Models' selected checkpoint": (lambda: mp.identity_html(model("alpha"), None),
                                        lambda: mp.identity_html(model("beta"), None)),
        "Models' record": (lambda: mp.record_block_html(record("c", 1), None),
                           lambda: mp.record_block_html(record("d", 2), None)),
        "Diagnosis' selected candidate": (lambda: candidate("MONDO:1"),
                                          lambda: candidate("MONDO:2")),
        "Datasets' selected workspace": (lambda: workspace("ws_a"), lambda: workspace("ws_b")),
        "the Continue drawer's check": (lambda: checked("run-a"), lambda: checked("run-b")),
        "a result's row": (lambda: rs.protocol_table_html("disease", [row], names=["r1"]),
                           lambda: rs.protocol_table_html("disease", [row], names=["r2"])),
        "the results compared": (lambda: rs.compare_html([row], False, names=["r1"]),
                                 lambda: rs.compare_html([row], False, names=["r2"])),
    }
    for region, (one, other) in regions.items():
        named = _disclosures_named(one())
        assert named and None not in named, (region, named)
        assert _disclosures_named(one()) == named, region
        assert set(named).isdisjoint(_disclosures_named(other())), (region, named)


def test_the_dead_code_the_m5_review_found_stays_gone():
    """M5-3 review ARCH-6: a merge helper, a default workspace path, an
    unused import, the temporary body's style and the style of an element the
    dashboard no longer has, none of them referenced."""
    from src.webui import app, style
    from src.webui.components import help as help_module
    from src.webui.components import training_console

    assert not hasattr(help_module, "merge_help")
    assert not hasattr(training_console, "DEFAULT_WORKSPACE")
    assert "math" not in vars(training_console)
    assert "status_display" not in app.DASHBOARD_CSS
    assert "shep-temporary" not in style.SHELL_CSS


def test_no_text_names_the_deleted_amp_refusal_and_the_app_lists_its_pages():
    """K6 closing review: K6b deleted the AMP/HGT refusal, yet the help, shell
    and style texts still gave it as the runtime ``info=`` example, and the
    app's docstring listed the research pages without Fine-tune."""
    from src.webui import app, style
    from src.webui.components import help as help_module

    for text in (help_module.__doc__, shell.__doc__, style.SHELL_CSS,
                 Path(style.__file__).read_text(encoding="utf-8")):
        assert "HGT" not in text and "AMP radio" not in text
    for text in (help_module.__doc__, shell.__doc__, style.SHELL_CSS):
        assert "Reference cohort select" in " ".join(text.split())
    pages = " · ".join(shell.LABELS[page] for page in shell.RESEARCH_PAGES)
    assert pages == "Datasets · Training · Fine-tune · Test · Models"
    assert f"with {pages}," in " ".join(app.__doc__.split())


# --------------------------------------------------------------------------- M5-3 polish
def _rule(css, selector):
    """The declarations of the first rule whose selector list is `selector`."""
    start = css.index(selector + " {")
    return css[start + len(selector) + 2:css.index("}", start)]


def _last_rule(css, selector):
    """The declarations of the last rule whose selector list is `selector` (a
    later rule overrides an earlier one)."""
    start = css.rindex(selector + " {")
    return css[start + len(selector) + 2:css.index("}", start)]


def blocks(css, selector):
    """Every block of rules nested in `selector` (`style.SIDE`, ``STACK``,
    ``SIDE_SHORT``: the layout pass's one decision), each from the selector to
    the brace that closes it, joined."""
    found, at = [], 0
    while True:
        start = css.find(selector + " {", at)
        if start < 0:
            return "\n".join(found)
        depth, i = 0, start
        while True:
            depth += {"{": 1, "}": -1}.get(css[i], 0)
            if depth == 0 and css[i] == "}":
                break
            i += 1
        found.append(css[start:i + 1])
        at = i + 1


def side(css):
    """The side-by-side rules (`style.SIDE`'s blocks)."""
    from src.webui.style import SIDE

    return blocks(css, SIDE)


def stack(css):
    """The stacked rules (`style.STACK`'s blocks)."""
    from src.webui.style import STACK

    return blocks(css, STACK)


def test_a_select_value_cut_to_an_ellipsis_carries_its_whole_text_as_title():
    """M5-3: Training's dataset select, Test's workspace select and Models'
    cohort-version select cut their values with no title. One rule for every
    select: the value ends in an ellipsis, and the shell's head script gives a
    value that does not fit its whole text as its title (and takes it away
    when it fits), on each layout pass and when the pointer or focus arrives."""
    from src.webui.style import SHELL_CSS

    assert "text-overflow: ellipsis" in _rule(SHELL_CSS, '.gradio-container .wrap-inner input[role="combobox"]')
    head = shell.SHELL_HEAD
    assert "var TITLED = 'input[role=\"combobox\"], .shep-chip-text';" in head
    assert "box.scrollWidth > box.clientWidth + 1 ? text : ''" in head
    assert "el.removeAttribute('title')" in head
    for event in ("mouseover", "focusin", "input"):
        assert f"document.addEventListener('{event}', titleAt, true);" in head
    assert "layout(); titles();" in head


def test_an_accordion_arrow_turns_inside_a_square_box():
    """M5-3: the turned ▼ (taller than wide) spilled 3 px past the header."""
    from src.webui.style import SHELL_CSS

    rule = _rule(SHELL_CSS, ".gradio-container button.label-wrap > .icon")
    assert "width: 22px" in rule and "height: 22px" in rule and "flex: none" in rule


def test_a_segmented_control_keeps_one_row():
    """M5-3: the candidate details' "Paths 5" wrapped to a second row. The
    segments are grid columns up to their text, never narrower than a label's
    longest word; a label short of room wraps at its spaces and is never cut
    (LR3b, RV-B2: the browser regression is Models' detail segment at 320 wide,
    `test_order_and_compares_chooser_keep_their_words_whole_at_every_window_in_a_browser`)."""
    from src.webui.style import SHELL_CSS

    rule = _last_rule(SHELL_CSS, ".shep-seg .wrap")
    assert "display: inline-grid !important" in rule and "grid-auto-flow: column" in rule
    assert "grid-auto-columns: minmax(min-content, max-content)" in rule
    span = _last_rule(SHELL_CSS, ".shep-seg .wrap label span")
    assert "ellipsis" not in span and "white-space: normal" in span


_SEG_ROOM_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
(async () => {
  const [css, js] = [process.argv[2], process.argv[3]].map((p) => require('fs').readFileSync(p, 'utf8'));
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 960, height: 900 } })).newPage();
  // Gradio's radio markup: a fieldset block (its inline min-width, Gradio's own), its options'
  // wrap, a label per option.
  const seg = (id, whole, words) => `<fieldset class="block shep-seg${whole ? ' shep-seg-whole' : ''}" id="${id}" `
    + 'style="min-width: calc(min(160px, 100%))">'
    + '<div class="wrap">' + words.map((w, i) => `<label class="${i ? '' : 'selected'}"><input type="radio" name="${id}">`
    + `<span>${w}</span></label>`).join('') + '</div></fieldset>';
  const labels = { dx: ['Evidence', 'Explanation', 'Matching phenotypes', 'Paths 5'],
                   mp: ['Details', 'Recorded results · 1 (1 where measured)', 'Usage history'],
                   wh: ['Newest first', 'By family'] };
  let html = '';
  for (const [k, words] of Object.entries(labels)) {
    for (const w of [200, 288, 420, 900]) {
      html += `<div class="sr-box" style="width: ${w}px; margin: 8px 0">${seg(`${k}${w}`, k === 'wh', words)}</div>`;
    }
  }
  await page.setContent(`<!doctype html><html><head><style>${css}</style></head><body style="font: 15px/20px sans-serif">
    <div class="gradio-container">${html}</div><script>${js}</script></body></html>`);
  const frames = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  await page.evaluate(() => window.ShepShell.update()); await frames(); await frames();
  const out = await page.evaluate(() => [...document.querySelectorAll('.sr-box')].map((box) => {
    const f = box.querySelector('fieldset'), wrap = f.querySelector('.wrap'), b = box.getBoundingClientRect();
    const spans = [...wrap.querySelectorAll('label span')];
    const tops = new Set([...wrap.querySelectorAll('label')].map((l) => Math.round(l.getBoundingClientRect().top)));
    // How far the control or any of its labels reaches past its box (a grid's tracks overflow
    // their container, so the labels are read, not the wrap's own box alone).
    const right = Math.max(wrap.getBoundingClientRect().right,
                           ...[...wrap.querySelectorAll('label')].map((l) => l.getBoundingClientRect().right));
    return { id: f.id, room: Math.round(b.width), past: Math.round(right - b.right),
             cut: spans.filter((s) => s.scrollWidth > s.clientWidth + 1).map((s) => s.textContent),
             rows: tops.size, split: spans.some((s) => s.getClientRects().length > 1),
             narrow: f.hasAttribute('data-shep-narrow') };
  }));
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_every_segmented_control_stays_in_its_box_with_every_label_whole(tmp_path):
    """**A segmented control never runs past its box** (LR3b finish, review RV-M2): the shared
    segment rule (`test_a_segmented_control_keeps_one_row`) lets a label wrap at its spaces, never
    narrower than its longest word, so a control whose labels' longest words together are wider
    than its box (Diagnosis' candidate details, "Evidence · Explanation · Matching phenotypes ·
    Paths 5", in a 200 or 288 px box) ran 77 to 165 px past it. Every segment takes the shared
    narrow form where its narrowest row is wider than its box (the layout pass's mark, as a choice
    group's): one label a line, none cut, none past the box. Where its row fits it is one row, a
    label split at its spaces only where the row needs it; a segment whose labels stay whole
    (`style.SEG_WHOLE`) never splits one. Measured in a browser on a page of its own (Node and
    Playwright, skipped without)."""
    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    css_path, js_path = tmp_path / "page.css", tmp_path / "head.js"
    css_path.write_text(SHELL_CSS, encoding="utf-8")
    js_path.write_text(_page_shell_js(), encoding="utf-8")
    seen = run_node(_SEG_ROOM_JS, tmp_path, str(css_path), str(js_path))
    for seg in seen:
        assert seg["past"] <= 0 and not seg["cut"], seg
        # One row while the row holds the labels at their narrowest; one label a line otherwise.
        assert seg["rows"] == 1 or seg["narrow"], seg
        if seg["id"].startswith("wh"):
            assert not seg["split"], seg
    wide = [seg for seg in seen if seg["room"] == 900]
    assert all(seg["rows"] == 1 and not seg["narrow"] and not seg["split"] for seg in wide), wide


def test_a_panels_header_sticks_to_the_top_of_the_region_that_scrolls():
    """M5-3: the Test Result panel's title scrolled away with the report."""
    from src.webui.style import SHELL_CSS

    rule = _rule(side(SHELL_CSS), "  .shep-panel .shep-panel-hd")
    assert "position: sticky" in rule and "top: 0" in rule and "background: var(--shep-panel)" in rule
    # never stacked, where the page scrolls
    assert "position: sticky" not in stack(SHELL_CSS)


def test_the_wrapped_chips_sit_on_their_own_line_under_the_area_switch():
    """B5 (leftover b): wrapped, the chips, placed one header row down,
    covered the Research tab (measured with ``document.elementsFromPoint``).
    The header script measures where the chips' and Settings' own line
    starts (the right tab group's top) and the wrapped chips sit there. This
    pins that wiring; what the browser draws is
    `test_no_header_element_covers_a_tab_at_any_width`'s (at the display
    floor, with a GPU chip at its cap)."""
    from src.webui.style import SHELL_CSS

    head = shell.SHELL_HEAD
    assert "right.getBoundingClientRect().top - shell.getBoundingClientRect().top" in head
    assert "shell.style.setProperty('--shep-chips-top', line + 'px')" in head
    wrapped = SHELL_CSS[SHELL_CSS.index("#shep-shell.shep-nav-wrapped #shep-chips {"):]
    wrapped = wrapped[:wrapped.index("}")]
    assert "top: var(--shep-chips-top, var(--shep-row1-h));" in wrapped


#: **The header a reader measures is the one its chips' answer drew** (the full suite at 77602e6
#: read D10's 1100 x 1050 header as one line; alone it passed): the page draws the chips as the
#: placeholder, each ``pending`` (`chips.CHIPS_PLACEHOLDER`, "… not read yet", narrower than
#: any answer's words), and the page's first read answers them; the layout pass runs again on
#: that change (the head script's MutationObserver). At 1100 the placeholder's header needs
#: the window's whole width and stays on one line, the answer's wraps it; a loaded machine
#: answered after a reader that waited for the first layout pass alone had read. So a reader
#: of the header's layout waits for every chip answered (none ``pending``) before its frames.
_CHIPS_ANSWERED_JS = (
    "() => { const chips = [...document.querySelectorAll('#shep-chips .shep-chip')];"
    " return chips.length > 0 && chips.every((c) => c.dataset.state !== 'pending'); }")


#: Opens the dashboard with its GPU chip as wide as its cap (a long holder record: the lock's
#: command, pid and start end in the chip's titled ellipsis) and its chips answered
#: (`_CHIPS_ANSWERED_JS`), at 1850, 1366, the display floor's 1280 and 1024 below it (a resize
#: runs the header's layout, as a load does), and reports for each area tab what
#: ``document.elementsFromPoint`` finds on top at its centre and four inset corners: the tab
#: itself or something inside it, or what covers it; each header chip's edges and words; and
#: the frame's width.
_HEADER_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
(async () => {
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 } })).newPage();
  await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#shep-chips .shep-chips', { timeout: 60000 });
  await page.waitForFunction(__CHIPS_ANSWERED__, null, { timeout: 60000 });
  await page.addStyleTag({ content: '#shep-chips .shep-chip-gpu .shep-chip-text { width: 100vw; }' });
  const out = {};
  for (const width of [1850, 1366, 1280, 1024, 864, 800, 640, 320]) {
    await page.setViewportSize({ width, height: 800 });
    await page.waitForTimeout(800);
    out[width] = await page.evaluate(() => {
      // The area switch's tabs and Settings as drawn, or, where the header has no room for them,
      // the compact navigation's control that stands for them (LR2i): a part hidden is no part.
      const shown = (e) => !!e && e.getClientRects().length > 0 && getComputedStyle(e).visibility === 'visible';
      const ids = ['shep-tab-clinical-button', 'shep-tab-research-button',
                   'shep-tab-settings-button', 'shep-cnav-btn'];
      const tabs = {};
      for (const id of ids) {
        const el = document.getElementById(id);
        if (!shown(el)) { continue; }
        const r = el.getBoundingClientRect();
        const points = [[r.left + r.width / 2, r.top + r.height / 2], [r.left + 3, r.top + 3],
                        [r.right - 3, r.top + 3], [r.left + 3, r.bottom - 3],
                        [r.right - 3, r.bottom - 3]];
        tabs[id] = points.map(([x, y]) => {
          const top = document.elementsFromPoint(x, y)[0];
          return !top || el.contains(top) ? null
            : (top.id || String(top.className).slice(0, 60) || top.tagName);
        }).filter(Boolean);
      }
      const shellEl = document.getElementById('shep-shell');
      return { wrapped: shellEl.classList.contains('shep-nav-wrapped'),
               alone: shellEl.classList.contains('shep-chips-alone'),
               beside: shellEl.classList.contains('shep-brand-beside'),
               overX: document.scrollingElement.scrollWidth - document.scrollingElement.clientWidth,
               // The header's own right edge: its every drawn part (the brand, the area switch and
               // Settings, the chips), not the page under it, whose own content may need more
               // width than the window (Diagnosis at 320: its step, LR4; LR2G-CUT-1).
               headerRight: Math.max(...[...document.querySelectorAll(
                 '#shep-brand, #shep-brand *, #shep-nav > .tab-wrapper, #shep-nav > .tab-wrapper *, #shep-chips, #shep-chips *, '
                 + '#shep-cnav, #shep-cnav *')]
                 .filter((e) => shown(e) && !e.closest('[hidden]')
                   && !(getComputedStyle(e).position === 'absolute' && getComputedStyle(e).clip !== 'auto'))
                 .map((e) => e.getBoundingClientRect().right)),
               chips: document.querySelector('#shep-chips .shep-chips').childElementCount, tabs,
               // Each chip's box, and every pair of chips drawn over each other.
               edges: [...document.querySelectorAll('#shep-chips .shep-chip')].map((c) => {
                 const r = c.getBoundingClientRect(); return [r.left, r.right]; }),
               overChips: (() => { const cs = [...document.querySelectorAll('#shep-chips .shep-chip')].map((c) => c.getBoundingClientRect());
                 return cs.some((a, i) => cs.slice(i + 1).some((b) => Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1
                   && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1)); })(),
               // Each chip's words as drawn (its whole words, or its short words in the compact form,
               // LR2i): whole, or ended at the chip's own cap.
               chipWords: [...document.querySelectorAll('#shep-chips .shep-chip')].map((c) => {
                 const short = c.querySelector('.shep-chip-short');
                 const t = shown(short) ? short : c.querySelector('.shep-chip-text');
                 return { whole: !t || t.scrollWidth <= t.clientWidth + 1,
                          capped: !!t && t.clientWidth >= parseFloat(getComputedStyle(t).maxWidth) - 1 }; }),
               frame: document.querySelector('gradio-app').getBoundingClientRect().width };
    });
  }
  // The research tabs (the design review of LR2, DR-3): their lines, and each group separator
  // drawn (its ::before as the browser computes it) and whether it starts its line, read from
  // the tabs' own boxes; where each line starts against the row's own edge (the recheck,
  // RC-DR3-1); the gap between two groups on one line, and between two tabs of one group.
  await page.setViewportSize({ width: 1850, height: 800 });
  await page.click('#shep-tab-research-button');
  await page.waitForSelector('#shep-research-nav > .tab-wrapper > .tab-container > button[role="tab"]',
                             { state: 'visible', timeout: 30000 });
  out.research = {};
  for (const width of [1850, 640, 320]) {
    await page.setViewportSize({ width, height: 800 });
    await page.waitForTimeout(800);
    out.research[width] = await page.evaluate(() => {
      const row = document.querySelector('#shep-research-nav > .tab-wrapper > .tab-container');
      const btn = document.getElementById('shep-cnav-btn');
      const tabs = [...row.querySelectorAll(':scope > button[role="tab"]')]
        .filter((t) => t.getClientRects().length > 0 && getComputedStyle(t).visibility === 'visible');
      const edge = row.getBoundingClientRect().left + row.clientLeft + parseFloat(getComputedStyle(row).paddingLeft);
      const lines = [], seps = [], lineStarts = [], gaps = [], inGroup = [], clear = [];
      let lineTop = null;
      tabs.forEach((t, i) => {
        const r = t.getBoundingClientRect(), starts = lineTop === null || r.top >= lineTop + r.height / 2;
        if (starts) { lines.push([]); lineTop = r.top; lineStarts.push(Math.round((r.left - edge) * 10) / 10); }
        lines[lines.length - 1].push(t.textContent.trim());
        const before = getComputedStyle(t, '::before');
        if (before.content !== 'none' && before.display !== 'none' && parseFloat(before.width) > 0) {
          seps.push({ tab: t.textContent.trim(), starts });
        }
        if (i > 0 && !starts) {
          const prev = tabs[i - 1].getBoundingClientRect().right, gap = r.left - prev;
          if (['Training', 'Test'].includes(t.textContent.trim())) {
            gaps.push(gap);
            // The separator drawn in that gap: the room it leaves on each side, to the tab before
            // it and to its group's first tab (its box from its computed offset and width).
            if (before.content !== 'none' && before.display !== 'none' && parseFloat(before.width) > 0) {
              const x = r.left + t.clientLeft + parseFloat(before.left);
              clear.push([x - prev, r.left - (x + parseFloat(before.width))]);
            }
          }
          else if (['Fine-tune', 'Models'].includes(t.textContent.trim())) { inGroup.push(gap); }
        }
      });
      return { lines, seps, lineStarts, gaps, inGroup, clear,
               compact: !!btn && btn.getClientRects().length > 0 && getComputedStyle(btn).visibility === 'visible' };
    });
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
""".replace("__CHIPS_ANSWERED__", _CHIPS_ANSWERED_JS)


def test_no_header_element_covers_a_tab_at_any_width(tmp_path):
    """B5 review: the chips' line was pinned only as source text. In a real browser (Node and
    Playwright, skipped without), the dashboard mounted as the service mounts it
    (`app.mount_options`: its CSS and head script), its GPU chip as wide as its cap (a long holder
    record), at 1850 to 320 CSS px wide and 800 tall: at each width every part of the header that
    switches the area (the area switch's tabs and Settings, all three, or, where the header has no
    room for them, the compact navigation's control that stands for them, LR2i) is drawn and is what
    ``document.elementsFromPoint`` finds first at its centre and corners (nothing of the header
    over it); nothing of the header lies past the window (the page under it, Diagnosis, scrolls
    sideways at 320 by what its own inputs need: its step, LR4; LR2G-CUT-1); every chip is inside
    the frame, no chip drawn over another, and its words as drawn (its whole words, or its short
    words in the compact form) whole or ended at its own cap (the titled ellipsis). **The research
    tabs' groups** (the skill's §3; DR-3, RC-DR3-1, 2026-12-08), wherever the tabs are drawn: no
    group separator starts a line, every line starts on the row's edge, and a group stands apart
    from the one before it on its line by more than two tabs of one group do, its separator drawn
    inside the gap with at least a group's own gap clear on each side; at the owner's
    window the groups are drawn apart. Where the tabs are not drawn, the compact control is.

    (LR2i, 2026-12-08: the arrangement this test pinned, the header wrapped at 1280 and on one
    line at 1850, the brand beside the switch, the chips alone at 320 and on one line elsewhere,
    the research tabs on two lines at 320 and the separators counted, are the browser's to choose
    and visual review's to judge (LR-S2's test rule); what they protected is held above as
    relations.)"""
    import subprocess

    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import node_with_playwright
    from tests.fixtures.served_page import served

    found = node_with_playwright()
    if found is None:
        pytest.skip("Node with Playwright is not installed")
    node, env = found
    script = tmp_path / "header.cjs"
    script.write_text(_HEADER_JS, encoding="utf-8")
    with served(create_gradio_app(), **mount_options()) as base:
        page = base[:-len("gradio_api")]
        result = subprocess.run([node, str(script), page], env=env, capture_output=True,
                                text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    seen = json.loads(result.stdout)
    research = seen.pop("research")
    assert research["1850"]["lines"] and research["1850"]["gaps"] and research["1850"]["clear"], research["1850"]
    for width, tabs in research.items():
        if not tabs["lines"]:
            assert tabs["compact"], (width, "neither the research tabs nor the compact control drawn")
            continue
        assert not [sep for sep in tabs["seps"] if sep["starts"]], (width, tabs)
        assert max(tabs["lineStarts"]) - min(tabs["lineStarts"]) <= 1, (width, tabs)
        assert all(gap > max(tabs["inGroup"] or [0]) for gap in tabs["gaps"]), (width, tabs)
        # A separator drawn stands inside its gap, with at least a group's own gap clear on each
        # side, so the groups are set apart by more than the line itself (the review's N-TEST-1).
        assert all(min(sides) > 0 and min(sides) >= max(tabs["inGroup"] or [0]) for sides in tabs["clear"]), (width, tabs)
    for width, facts in seen.items():
        assert facts["chips"] > 0, width
        assert abs(facts["frame"] - int(width)) <= 1, (width, facts["frame"])
        assert facts["headerRight"] <= int(width) + 1, (width, facts["headerRight"], facts["overX"])
        # Every area's switch drawn (Diagnosis, Research and Settings), or the compact control that
        # stands for all of them (the review's N-TEST-1: one drawn part used to be enough).
        area = {"shep-tab-clinical-button", "shep-tab-research-button", "shep-tab-settings-button"}
        assert "shep-cnav-btn" in facts["tabs"] or area <= set(facts["tabs"]), (width, sorted(facts["tabs"]))
        for tab, covered in facts["tabs"].items():
            assert covered == [], (width, tab, covered)
        for left, right in facts["edges"]:
            assert 0 <= left and right <= facts["frame"], (width, facts["edges"])
        assert not facts["overChips"], (width, facts["edges"])
        for chip in facts["chipWords"]:
            assert chip["whole"] or chip["capped"], (width, chip)


#: The served dashboard at each window the test names: once its chips are answered
#: (`_CHIPS_ANSWERED_JS`) and the header's layout pass has run, the chips' states and where the
#: brand, each chip, the Settings tab and the header row's content box are, and how many
#: requests a hold held. **A hold** (the optional fourth argument, ``{"listeners": [fn ids],
#: "ms": n}``): every request of a listener that writes the chips (all ``queue=False``, so
#: each its own ``/run/predict``) answered no sooner than `ms` after the page's first one was
#: sent, so the chips' first answer comes that late.
_WRAPPED_HEADER_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
(async () => {
  const browser = await ENGINE.launch();
  const hold = process.argv[4] ? JSON.parse(process.argv[4]) : null;
  const out = {};
  for (const [w, h] of JSON.parse(process.argv[3])) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h } })).newPage();
    let held = 0, until = null;
    if (hold) {
      // A function, not a glob: the page's requests carry a query (?__theme=light), which a
      // glob ending in /run/predict does not match.
      await page.route((url) => url.pathname.endsWith('/run/predict'), async (route) => {
        let body = {};
        try { body = JSON.parse(route.request().postData() || '{}'); } catch (e) { body = {}; }
        if (hold.listeners.includes(body.fn_index)) {
          held += 1;
          if (until === null) { until = Date.now() + hold.ms; }
          await new Promise((r) => setTimeout(r, Math.max(0, until - Date.now())));
        }
        await route.continue().catch(() => {});
      });
    }
    await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('#shep-chips .shep-chips .shep-chip', { timeout: 60000 });
    await page.waitForFunction(__CHIPS_ANSWERED__, null, { timeout: 60000 });
    await page.waitForFunction(() => document.getElementById('shep-shell').style.getPropertyValue('--shep-chips-top'),
                               null, { timeout: 30000 });
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    out[`${w}x${h}`] = await page.evaluate(() => {
      const box = (el) => { const r = el.getBoundingClientRect();
        return { left: r.left, right: r.right, top: r.top, bottom: r.bottom }; };
      const row = document.querySelector('#shep-nav > .tab-wrapper > .tab-container');
      const s = getComputedStyle(row);
      return { wrapped: document.getElementById('shep-shell').classList.contains('shep-nav-wrapped'),
               states: [...document.querySelectorAll('#shep-chips .shep-chip')].map((c) => c.dataset.state),
               brand: box(document.querySelector('#shep-brand .shep-brand')),
               chips: [...document.querySelectorAll('#shep-chips .shep-chip')].map(box),
               settings: box(document.getElementById('shep-tab-settings-button')),
               area: box(document.getElementById('shep-tab-research-button')),
               end: row.getBoundingClientRect().right - parseFloat(s.paddingRight) - parseFloat(s.borderRightWidth) };
    });
    out[`${w}x${h}`].held = held;
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
""".replace("__CHIPS_ANSWERED__", _CHIPS_ANSWERED_JS)


def test_the_wrapped_headers_states_start_at_the_left_and_settings_ends_it(tmp_path):
    """D10 (the owner, 2026-11-24): two header lines are fine; on the wrapped second line the
    states start at the left, on the brand's edge, and Settings stays at the right. They sat
    together at the right (the chips from 488 px at 1080 wide), leaving the line's start empty
    under the brand. In the served dashboard, at a portrait window (1080 x 1920) and a
    landscape one that stacks (1100 x 1050), each read once its chips are answered
    (`_CHIPS_ANSWERED_JS`): the header wraps; the first chip's left is the
    brand's left and Settings' right the header row's content right (within a pixel); the chips
    and Settings share the second line, under the area switch, and never overlap."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    sizes = [[1080, 1920], [1100, 1050]]
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_WRAPPED_HEADER_JS, tmp_path, base[:-len("gradio_api")], json.dumps(sizes),
                        timeout=300)
    for size, facts in seen.items():
        assert facts["wrapped"] is True, (size, facts["states"])
        chips, settings = facts["chips"], facts["settings"]
        assert abs(chips[0]["left"] - facts["brand"]["left"]) <= 1, (size, chips[0], facts["brand"])
        assert abs(settings["right"] - facts["end"]) <= 1, (size, settings, facts["end"])
        for chip in chips:
            assert chip["top"] < settings["bottom"] and settings["top"] < chip["bottom"], (size, chip)
            assert chip["top"] >= facts["area"]["bottom"], (size, chip, facts["area"])
        assert chips[-1]["right"] < settings["left"], (size, chips[-1], settings)


def test_the_header_is_read_once_its_chips_are_answered(tmp_path):
    """D10's reader read 1100 x 1050 as one line once in the full suite (at 77602e6; alone it
    passed): it read after the page's first layout pass, with the chips still the placeholder
    (`chips.CHIPS_PLACEHOLDER`, both ``pending``), whose header fits that window; the chips'
    answer wraps it a frame after it comes, and a loaded machine's came later than the reader's
    two frames. With the chips' first answer held a few seconds (every listener that writes
    them, routed in the browser), the reader reads the header its chips' answer drew: no chip
    ``pending``, and wrapped."""
    from src.webui.app import create_gradio_app, mount_options
    from src.webui.components.chips import CHIPS_PLACEHOLDER
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    # The state the reader waits past is the placeholder's.
    assert CHIPS_PLACEHOLDER.count('data-state="pending"') == 2, CHIPS_PLACEHOLDER
    demo = create_gradio_app()
    (chips,) = [block for block in demo.blocks.values()
                if getattr(block, "elem_id", None) == "shep-chips"]
    listeners = sorted(fn._id for fn in demo.fns.values()
                       if any(out._id == chips._id for out in fn.outputs))
    hold = {"listeners": listeners, "ms": 3000}
    with served(demo, **mount_options()) as base:
        seen = run_node(_WRAPPED_HEADER_JS, tmp_path, base[:-len("gradio_api")],
                        json.dumps([[1100, 1050]]), json.dumps(hold), timeout=300)
    facts = seen["1100x1050"]
    assert facts["held"] > 0, "the hold held no request: the chips were answered unheld"
    assert "pending" not in facts["states"], (facts["states"], facts["wrapped"])
    assert facts["wrapped"] is True, facts


# --------------------------------------------------------------------------- a reload
def _where_page():
    """The shell with stand-in pages: Models holds a button that answers the
    session's location as the server holds it (what every page's poll reads),
    and Diagnosis' select writes it as late as a busy server would answer it
    (`slow`, in seconds, set by the test)."""
    slow = {"seconds": 0.0}

    def models(ctx):
        where = gr.Textbox(elem_id="where")
        ask = gr.Button("Where", elem_id="ask-where")
        asked = []

        def answer(location):
            asked.append(location)
            return f"{location} #{len(asked)}"

        ask.click(answer, inputs=[ctx.location], outputs=[where])

    pages = {**{page: (lambda ctx: None) for page in (*shell.RESEARCH_PAGES, shell.SETTINGS,
                                                       shell.CLINICAL)},
             shell.MODELS: models}
    with gr.Blocks() as demo:
        ctx = shell.build_shell(demo, pages)
    (shown,) = [fn for fn in demo.fns.values()
                if (ctx.tabs[shell.CLINICAL]._id, "select") in fn.targets]
    original = shown.fn

    def late(*args):
        import time

        time.sleep(slow["seconds"])
        return original(*args)

    late.__name__ = original.__name__
    shown.fn = late
    return demo, slow


#: Research › Models opened, then the page loaded again; then Settings and
#: Diagnosis. Each says which tabs are selected after the load, what the
#: session's location is on the server, and what this browser tab keeps.
_RELOAD_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const base = process.argv[2];
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 } })).newPage();
  await page.addInitScript(QUEUE_JS);
  const tab = (nav, id) => `#${nav} > .tab-wrapper [role="tab"][data-tab-id="${id}"]`;
  const chosen = (nav) => page.evaluate((n) => {
    const b = document.querySelector(`#${n} > .tab-wrapper [role="tab"][aria-selected="true"]`);
    return b ? b.getAttribute('data-tab-id') : null; }, nav);
  const idle = () => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.inflight === 0
                                          && window.__shepQueue.joins.every((j) => j.event_id !== null),
                                          null, { timeout: 20000 });
  // The server's answer to "Where", a new one each time (`location #n`).
  const where = async () => {
    const before = await page.inputValue('#where textarea');
    await page.click('#ask-where');
    await page.waitForFunction((b) => { const v = document.querySelector('#where textarea').value;
                                        return v !== '' && v !== b; }, before, { timeout: 20000 });
    return (await page.inputValue('#where textarea')).replace(/ #\d+$/, '');
  };
  // The stage hint's words as drawn once the shell's pass after the last change has run (null: none drawn).
  const hint = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => {
    const h = document.querySelector('#shep-research-nav > .tab-wrapper > .shep-stage');
    r(h && !h.hidden && h.getClientRects().length ? h.innerText.replace(/\s+/g, ' ').trim() : null); }))));
  const facts = async () => ({ outer: await chosen('shep-nav'), inner: await chosen('shep-research-nav'),
                               kept: await page.evaluate((k) => sessionStorage.getItem(k), '__KEPT__'),
                               title: await page.title(), hint: await hint() });
  const loaded = async (outer) => {
    await page.waitForSelector(tab('shep-nav', outer) + '[aria-selected="true"]', { timeout: 30000 });
    await page.waitForFunction(() => window.ShepShell !== undefined);
    await idle();
  };
  const out = {};
  await page.goto(base, { waitUntil: 'load' });
  await loaded('clinical');
  await page.click(tab('shep-nav', 'research'));
  await page.click(tab('shep-research-nav', 'models'));
  await page.waitForSelector(tab('shep-research-nav', 'models') + '[aria-selected="true"]');
  await idle();
  out.opened = { ...(await facts()), location: await where() };
  await page.reload({ waitUntil: 'load' });
  await loaded('research');
  await page.waitForSelector(tab('shep-research-nav', 'models') + '[aria-selected="true"]',
                             { timeout: 20000 });
  await idle();
  out.reloaded = { ...(await facts()), location: await where() };
  await page.click(tab('shep-nav', 'settings'));
  await idle();
  await page.reload({ waitUntil: 'load' });
  await loaded('settings');
  out.settings = await facts();
  await page.click(tab('shep-nav', 'clinical'));
  await idle();
  await page.reload({ waitUntil: 'load' });
  await loaded('clinical');
  out.clinical = await facts();
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_reload_comes_back_on_the_page_shown(tmp_path):
    """UI-14 (B32-UI8), in a real browser (Node and Playwright, skipped
    without), the shell mounted as the service mounts it: with Research ›
    Models open, a reload came back on Diagnosis. It comes back on Research ›
    Models now, with the session's location the server holds there too (what
    Models' poll reads), and the title; Settings and Diagnosis come back as
    themselves. This browser tab keeps the page id alone. The stage hint
    comes back with the page: "Stage: Evaluate" on Models after the reload,
    none on Settings or Diagnosis (the stage-hint package, N03)."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    demo, _slow = _where_page()
    script = (_RELOAD_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
              .replace("__KEPT__", shell.KEPT_PAGE))
    with served(demo, **mount_options()) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")])
    models = {"outer": "research", "inner": "models", "kept": "models",
              "title": shell.TITLES["models"], "location": "models", "hint": "Stage: Evaluate"}
    assert seen["opened"] == models, seen
    assert seen["reloaded"] == models, seen
    assert seen["settings"]["outer"] == "settings" and seen["settings"]["kept"] == "settings"
    assert seen["settings"]["title"] == shell.TITLES["settings"]
    assert seen["clinical"]["outer"] == "clinical" and seen["clinical"]["kept"] == "clinical"
    assert seen["settings"]["hint"] is None and seen["clinical"]["hint"] is None


def _script_names(js: str) -> list[str]:
    """The names a script declares at its one scope's top level (`var` and `function` at two
    spaces' indent), each `var` line's names read past its strings and brackets."""
    names = []
    for line in js.splitlines():
        if (m := re.match(r"^  var (.*)$", line)):
            decl = re.sub(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"", "''", m.group(1))
            while (bare := re.sub(r"\([^()]*\)|\[[^\[\]]*\]|\{[^{}]*\}", "", decl)) != decl:
                decl = bare
            names += [n.group(1) for part in decl.split(",")
                      if (n := re.match(r"\s*([A-Za-z_$][\w$]*)", part))]
        elif (m := re.match(r"^  function ([A-Za-z_$][\w$]*)", line)):
            names.append(m.group(1))
    return names


def test_the_shell_script_declares_each_of_its_names_once():
    """The shell's head script is one function scope, so a name declared twice is one variable:
    the compact list's scroll note (LR4, lane S, question 13) was a second ``var kept``, which
    set the page this tab showed (`KEPT_PAGE`, handed to the page load by ``ShepShell.kept``) to
    null, and a reload came back on Diagnosis (`test_a_reload_comes_back_on_the_page_shown`,
    checkpoint B's run). Each top-level name is declared once."""
    names = _script_names(shell._SHELL_JS)
    assert "kept" in names and "goTo" in names and len(names) > 150     # the parser reads them
    twice = sorted({n for n in names if names.count(n) > 1})
    assert twice == [], twice


# --------------------------------------------------------------------------- the stage hint
def _stage_page():
    """The shell with stand-in pages and two cross-links, each a page's own
    button that opens another as every cross-link does (`PageContext.go`):
    Models › "Open Training", Training › "Open Test"."""
    def link(target):
        def build(ctx):
            gr.Button(f"Open {shell.LABELS[target]}", elem_id=f"go-{target}").click(
                lambda: ctx.go(target), outputs=ctx.nav_outputs, show_progress="hidden")
        return build

    pages = {**{page: (lambda ctx: None) for page in (*shell.RESEARCH_PAGES, shell.SETTINGS,
                                                       shell.CLINICAL)},
             shell.MODELS: link(shell.TRAINING), shell.TRAINING: link(shell.TEST)}
    with gr.Blocks() as demo:
        shell.build_shell(demo, pages)
    return demo


#: The stage hint along every path that changes the page shown, at the owner's
#: window, while the job runner's stand-in says a training job runs: what the
#: two levels select, the hint's words as drawn (null when none is drawn) and
#: the GPU chip's words, after each act once the page's requests are answered
#: and the shell's next pass has run. Then each tab's look with the pointer on
#: Test beside the selected Models, the hint's look under the pointer, where
#: the keyboard goes after the last tab, and the hint taken out of the row (as
#: a redraw of Gradio's does). Then the row in four windows: the owner's, a
#: narrow one, the owner's at a browser zoom of 200 % (half the CSS pixels,
#: twice the device pixels) and a narrow one with larger and wider text (as a
#: browser's minimum font size and a text-spacing style sheet give: the text
#: alone, every box's own size kept). Then, on Training and on Models, the
#: row at the edge of its room: a window a few pixels narrower than the row
#: needs for the tabs and the hint side by side (as drawn: the tablist with
#: its right padding, the hint with its right margin), then a few wider.
_STAGE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const base = process.argv[2];
  const browser = await ENGINE.launch();
  const ready = async (page) => {
    await page.addInitScript(QUEUE_JS);
    await page.goto(base, { waitUntil: 'load' });
    await page.waitForSelector('#shep-tab-clinical-button[aria-selected="true"]', { timeout: 30000 });
    await page.waitForFunction(() => window.ShepShell !== undefined);
  };
  const idle = (page) => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.inflight === 0
                                              && window.__shepQueue.joins.every((j) => j.event_id !== null),
                                              null, { timeout: 20000 });
  const frame = (page) => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const tab = (nav, id) => `#${nav} > .tab-wrapper [role="tab"][data-tab-id="${id}"]`;
  const seen = async (page) => {
    await idle(page);
    await frame(page);
    return page.evaluate(() => {
      const chosen = (n) => { const b = document.querySelector(`#${n} > .tab-wrapper [role="tab"][aria-selected="true"]`);
                              return b ? b.getAttribute('data-tab-id') : null; };
      const h = document.querySelector('#shep-research-nav > .tab-wrapper > .shep-stage');
      const drawn = h && !h.hidden && h.getClientRects().length > 0;
      const gpu = document.querySelector('#shep-chips .shep-chip-gpu .shep-chip-text');
      return { outer: chosen('shep-nav'), inner: chosen('shep-research-nav'),
               hint: drawn ? h.innerText.replace(/\s+/g, ' ').trim() : null,
               hints: document.querySelectorAll('.shep-stage').length, gpu: gpu ? gpu.textContent : null,
               focused: document.activeElement ? document.activeElement.id : null };
    });
  };
  const out = { click: {}, keys: [], links: [] };
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 } })).newPage();
  await ready(page);
  await page.waitForSelector('#shep-chips .shep-chip-gpu[data-state="busy"]', { timeout: 30000 });
  out.clinical = await seen(page);
  await page.click(tab('shep-nav', 'research'));
  out.research = await seen(page);
  for (const id of ['datasets', 'training', 'finetune', 'test', 'models']) {
    await page.click(tab('shep-research-nav', id));
    out.click[id] = await seen(page);
  }
  // Keys: the focus on Fine-tune, Enter; Tab to Test, Space; Shift+Tab back, Enter.
  await page.focus(tab('shep-research-nav', 'finetune'));
  for (const key of ['Enter', 'Tab', 'Space', 'Shift+Tab', 'Enter']) {
    await page.keyboard.press(key);
    out.keys.push({ key, ...(await seen(page)) });
  }
  // Cross-links: from Models to Training, from Training to Test.
  await page.click(tab('shep-research-nav', 'models'));
  await seen(page);
  for (const id of ['training', 'test']) {
    await page.click(`#go-${id}`);
    out.links.push({ to: id, ...(await seen(page)) });
  }
  await page.click(tab('shep-nav', 'settings'));
  out.settings = await seen(page);
  await page.click(tab('shep-nav', 'research'));
  out.back = await seen(page);
  // A tab under the pointer beside the selected one: each tab's look.
  await page.click(tab('shep-research-nav', 'models'));
  await seen(page);
  const looks = () => page.evaluate(() => [...document.querySelectorAll('#shep-research-nav > .tab-wrapper [role="tab"]')]
    .map((t) => { const s = getComputedStyle(t);
      return { id: t.getAttribute('data-tab-id'), selected: t.getAttribute('aria-selected') === 'true',
               line: s.borderBottomColor, background: s.backgroundColor, color: s.color, weight: s.fontWeight }; }));
  await page.mouse.move(2, 950);
  out.rest = await looks();
  await page.hover(tab('shep-research-nav', 'test'));
  out.hovered = await looks();
  // The hint: no control's look under the pointer, no focus stop, no role.
  const hintLook = () => page.evaluate(() => { const h = document.querySelector('#shep-research-nav > .tab-wrapper > .shep-stage');
    if (!h) { return null; }
    const s = getComputedStyle(h);
    return { color: s.color, background: s.backgroundColor, border: s.borderBottomColor, cursor: s.cursor,
             decoration: s.textDecorationLine, tag: h.tagName, role: h.getAttribute('role'),
             tabindex: h.getAttribute('tabindex'), live: h.getAttribute('aria-live'), tabIndex: h.tabIndex,
             controls: h.querySelectorAll('a, button, input, [role], [tabindex]').length,
             parent: h.parentElement.className.includes('tab-wrapper'),
             after: h.previousElementSibling && h.previousElementSibling.getAttribute('role'),
             inTablist: !!h.closest('[role="tablist"]') }; });
  await page.mouse.move(2, 950);
  out.hintRest = await hintLook();
  if (out.hintRest) { await page.hover('#shep-research-nav > .tab-wrapper > .shep-stage'); }
  out.hintHover = await hintLook();
  await page.focus(tab('shep-research-nav', 'models'));
  await page.keyboard.press('Tab');
  out.afterLastTab = await page.evaluate(() => ({ id: document.activeElement.id, tag: document.activeElement.tagName,
    inHint: !!document.activeElement.closest('.shep-stage') }));
  // Gradio draws the row again: the hint is put back, with its words.
  await page.evaluate(() => { const h = document.querySelector('#shep-research-nav > .tab-wrapper > .shep-stage');
                              if (h) { h.remove(); } });
  out.redrawn = await seen(page);
  await page.close();
  // The row as drawn: its box and the end of its content, the hint, its
  // right margin, the tablist's right padding, the tabs; null with no hint.
  const rowFacts = () => {
    const box = (e) => { const r = e.getBoundingClientRect();
      return { left: r.left, top: r.top, right: r.right, bottom: r.bottom }; };
    const row = document.querySelector('#shep-research-nav > .tab-wrapper');
    const h = row && row.querySelector(':scope > .shep-stage');
    if (!h) { return null; }
    const r = box(h), rs = getComputedStyle(row);
    const list = row.querySelector('[role="tablist"]');
    const at = document.elementsFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2)[0];
    const tabs = [...row.querySelectorAll('[role="tab"]')].map(box);
    const f = { row: box(row), end: box(row).right - parseFloat(rs.paddingRight) - parseFloat(rs.borderRightWidth),
                hint: r, words: h.innerText.replace(/\s+/g, ' ').trim(),
                margin: parseFloat(getComputedStyle(h).marginRight),
                listPad: parseFloat(getComputedStyle(list).paddingRight), tabs,
                hit: !!at && h.contains(at), cut: h.scrollWidth > h.clientWidth + 1 || h.scrollHeight > h.clientHeight + 1,
                overX: document.scrollingElement.scrollWidth - document.scrollingElement.clientWidth,
                width: innerWidth };
    f.needed = Math.max(...tabs.map((t) => t.right)) + f.listPad + (r.right - r.left) + f.margin;
    return f;
  };
  // The row in four windows.
  out.windows = {};
  const LARGER = '#shep-research-nav > .tab-wrapper button[role="tab"], #shep-research-nav > .tab-wrapper > .shep-stage,'
    + ' #shep-research-nav > .tab-wrapper > .shep-stage > * { font-size: 24px !important; letter-spacing: 0.12em !important; }';
  for (const [name, w, h, dpr, css] of [['owner', 1850, 960, 1, ''], ['floor', 1280, 720, 1, ''],
                                        ['zoom200', 1280, 720, 2, ''], ['larger', 1280, 900, 1, LARGER]]) {
    const p = await (await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: dpr })).newPage();
    await ready(p);
    if (css) { await p.addStyleTag({ content: css }); }
    await p.click(tab('shep-nav', 'research'));
    out.windows[name] = {};
    for (const id of ['training', 'models']) {
      await p.click(tab('shep-research-nav', id));
      await seen(p);
      out.windows[name][id] = await p.evaluate(rowFacts);
    }
    await p.close();
  }
  // The edge of the row's room, on each page, at the display floor (no window under it narrows
  // the row): the row's own right padding grown until its content ends 6 px short of what the
  // tabs and the hint need side by side ('under'), then 6 px past it ('over').
  out.edges = {};
  const e = await (await browser.newContext({ viewport: { width: 1280, height: 720 } })).newPage();
  await ready(e);
  await e.click(tab('shep-nav', 'research'));
  const pad = (px) => e.evaluate((px) => document.querySelector('#shep-research-nav > .tab-wrapper')
    .style.setProperty('padding-right', px + 'px', 'important'), px);
  for (const id of ['training', 'models']) {
    await pad(0);
    await e.click(tab('shep-research-nav', id));
    await seen(e);
    out.edges[id] = {};
    for (const [side, by] of [['under', -6], ['over', 6]]) {
      let f = await e.evaluate(rowFacts), room = 0;
      for (let i = 0; f && i < 5 && Math.abs(f.end - f.needed - by) > 1; i += 1) {
        room = Math.max(0, Math.round(room + (f.end - f.needed - by)));
        await pad(room);
        await seen(e);
        f = await e.evaluate(rowFacts);
      }
      out.edges[id][side] = f;
    }
  }
  await e.close();
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def stage_hint_seen(tmp_path_factory):
    """`_STAGE_JS` once for this module (Node and Playwright, skipped
    without), on the shell mounted as the service mounts it with stand-in
    pages (`_stage_page`), while the job runner says a training job runs (the
    runner's stand-in: its `active_job`, which the GPU chip reads)."""
    from src.api.services.training_manager import training_manager
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    running = {"job_type": "training", "job_id": "stand-in", "status": "running", "pid": 12345,
               "start_time": "2026-11-21T09:00:00+00:00"}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(training_manager, "active_job", lambda: dict(running))
        with served(_stage_page(), **mount_options()) as base:
            return run_node(_STAGE_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)),
                            tmp_path_factory.mktemp("stage-hint"), base[:-len("gradio_api")])


@pytest.mark.parametrize("page, words", [
    ("datasets", "Stage: Prepare"), ("training", "Stage: Prepare"), ("finetune", "Stage: Prepare"),
    ("test", "Stage: Evaluate"), ("models", "Stage: Evaluate")])
def test_each_research_page_shows_its_stage_at_the_right_of_its_row(stage_hint_seen, page, words):
    """N01-N02 (the stage-hint package of 2026-11-21), in a real browser: the
    page's own tab clicked (the shell's switch), the row shows that page's
    stage, once: "Stage: Prepare" for Datasets, Training and Fine-tune,
    "Stage: Evaluate" for Test and Models. On 056b8b5 no hint was drawn (the
    two captions stood above the tabs instead)."""
    from tests.fixtures.browser import STAGE_HINTS

    seen = stage_hint_seen["click"][page]
    assert (seen["outer"], seen["inner"], seen["hint"], seen["hints"]) == ("research", page, words, 1), seen
    assert STAGE_HINTS[page] == words


def test_the_stage_hint_follows_keys_cross_links_and_returns_and_none_off_research(stage_hint_seen):
    """N03 and N05 (package rows N03, N05): the hint follows every path that
    changes the page shown, as the tab underline does: Research opened (its
    default, Training), the keyboard (Enter on Fine-tune, Tab to Test and
    Space, Shift+Tab back and Enter), a page's cross-link (Models › Training,
    Training › Test) and a return to Research from Settings (the page it
    showed). Diagnosis and Settings draw no hint. When the hint is taken out
    of the row, as a redraw of Gradio's takes it, the shell's next pass puts it
    back with its words. (After a reload: `test_a_reload_comes_back_on_the_page_shown`.)"""
    seen = stage_hint_seen
    assert (seen["clinical"]["outer"], seen["clinical"]["hint"]) == ("clinical", None)
    assert (seen["research"]["inner"], seen["research"]["hint"]) == ("training", "Stage: Prepare")
    keys = [(k["key"], k["focused"], k["inner"], k["hint"]) for k in seen["keys"]]
    assert keys == [
        ("Enter", "shep-page-finetune-button", "finetune", "Stage: Prepare"),
        ("Tab", "shep-page-test-button", "finetune", "Stage: Prepare"),
        ("Space", "shep-page-test-button", "test", "Stage: Evaluate"),
        ("Shift+Tab", "shep-page-finetune-button", "test", "Stage: Evaluate"),
        ("Enter", "shep-page-finetune-button", "finetune", "Stage: Prepare")], keys
    links = [(k["to"], k["outer"], k["inner"], k["hint"]) for k in seen["links"]]
    assert links == [("training", "research", "training", "Stage: Prepare"),
                     ("test", "research", "test", "Stage: Evaluate")], links
    assert (seen["settings"]["outer"], seen["settings"]["hint"]) == ("settings", None)
    assert (seen["back"]["inner"], seen["back"]["hint"]) == ("test", "Stage: Evaluate")
    redrawn = seen["redrawn"]
    assert (redrawn["inner"], redrawn["hint"], redrawn["hints"]) == ("models", "Stage: Evaluate", 1)


def test_the_stage_hint_says_the_page_shown_never_the_job_that_runs(stage_hint_seen):
    """N4 (package row N04): a training job runs the whole time (the GPU chip
    says so on every page, as it said before) and the hint says the stage of
    the page shown: Evaluate on Test and Models, Prepare on Training. The
    hint reads no job state and gates nothing (its script reads the selected
    tab alone: `test_one_stage_mapping_names_the_tablist_and_feeds_the_hint_and_the_captions_are_gone`)."""
    seen = stage_hint_seen
    shown = [seen["clinical"], seen["research"], *seen["click"].values(), *seen["keys"], *seen["links"],
             seen["settings"], seen["back"]]
    assert {s["gpu"] for s in shown} == {"GPU job: training (job runner)"}
    assert seen["click"]["test"]["hint"] == seen["click"]["models"]["hint"] == "Stage: Evaluate"
    assert seen["click"]["training"]["hint"] == "Stage: Prepare"


def test_a_tab_under_the_pointer_never_reads_as_selected_and_the_hint_is_no_control(stage_hint_seen):
    """N7 (package row N05, its hover half; the owner's screenshot of Fine-tune
    hovered beside Models selected showed two underlined tabs): with the
    pointer on Test beside the selected Models, Test has a fill it lacks at
    rest and keeps its rest line (no underline), weight and a colour that is
    not the selected one; Models alone has the accent line, the accent text and
    the strong weight. The hint (N2) is plain text after the tablist (a
    paragraph, outside the tablist, no role, focus stop, live region or
    control in it); under the pointer it looks as at rest with no pointer
    hand, and the keyboard goes from the last tab past it."""
    seen = stage_hint_seen
    rest = {t["id"]: t for t in seen["rest"]}
    hovered = {t["id"]: t for t in seen["hovered"]}
    assert [t["id"] for t in seen["hovered"] if t["selected"]] == ["models"]
    test, models = hovered["test"], hovered["models"]
    assert test["background"] != rest["test"]["background"]
    assert (test["line"], test["weight"]) == (rest["test"]["line"], rest["test"]["weight"])
    assert test["line"] != models["line"] and test["weight"] != models["weight"]
    assert test["color"] != models["color"]
    selected_look = {(t["line"], t["weight"]) for t in seen["hovered"] if t["selected"]}
    assert [t["id"] for t in seen["hovered"] if (t["line"], t["weight"]) in selected_look] == ["models"]
    hint = seen["hintRest"]
    assert hint is not None, "no stage hint drawn"
    assert (hint["tag"], hint["role"], hint["tabindex"], hint["live"], hint["tabIndex"], hint["controls"]) == (
        "P", None, None, None, -1, 0), hint
    assert hint["parent"] and hint["after"] == "tablist" and not hint["inTablist"], hint
    assert seen["hintHover"] == hint and hint["cursor"] != "pointer" and hint["decoration"] == "none"
    assert not seen["afterLastTab"]["inHint"], seen["afterLastTab"]


def _hint_placed_by_the_rows_room(facts):
    """N6 (package §六: the room as drawn decides, never a window size): the
    stage hint lies inside the research pages' row, over no tab, at the row's
    right (its own right margin from the end of the row's content), and it is
    on a line of its own exactly when the row has no room for the tabs and the
    hint side by side: when the tabs alone take more than one line, or when
    the tablist as drawn (its last tab and its right padding) and the hint
    (its width and its right margin) need more than the row's content. Else
    it is on the tabs' line, after the last tab. Within a pixel of the edge
    either is right (rounding). Returns whether it is on a line of its own."""
    hint, row, tabs = facts["hint"], facts["row"], facts["tabs"]
    assert (row["left"] - 0.5 <= hint["left"] and hint["right"] <= row["right"] + 0.5
            and row["top"] - 0.5 <= hint["top"] and hint["bottom"] <= row["bottom"] + 0.5), facts
    assert not any(hint["left"] < t["right"] - 0.5 and hint["right"] > t["left"] + 0.5
                   and hint["top"] < t["bottom"] - 0.5 and hint["bottom"] > t["top"] + 0.5 for t in tabs), facts
    assert abs(hint["right"] - (facts["end"] - facts["margin"])) <= 0.5, facts
    last = max(t["right"] for t in tabs)
    tabs_one_line = max(t["top"] for t in tabs) - min(t["top"] for t in tabs) < 0.5
    needed = last + facts["listPad"] + (hint["right"] - hint["left"]) + facts["margin"]
    own_line = hint["top"] >= max(t["bottom"] for t in tabs) - 0.5
    if not tabs_one_line or needed > facts["end"] + 1:
        assert own_line, ("no room on the tabs' line, yet the hint is on it", needed, facts)
    elif needed < facts["end"] - 1:
        assert not own_line, ("room on the tabs' line, yet the hint is on a line of its own", needed, facts)
        assert hint["left"] >= last - 0.5, facts                                   # after the tabs
        assert hint["top"] < min(t["bottom"] for t in tabs) and hint["bottom"] > max(t["top"] for t in tabs)
    return own_line


@pytest.mark.parametrize("window", ["owner", "floor", "zoom200", "larger"])
def test_the_stage_hint_stays_inside_the_row_and_off_the_tabs_in_every_window(stage_hint_seen, window):
    """N6 (package row N05, its layout half; package §六: relative geometry,
    no window size decides), on Training and on Models: at the owner's
    window, at the display floor (1280 x 720), on a 2560 x 1440 screen at
    200 % (1280 x 720 CSS px, 2 device pixels a px) and at the floor's width
    with larger, wider text (the text alone, every box its own size). The
    narrow windows it was walked at (420 and 640 px, 200 % of the owner's)
    are below the floor, drawn as at it. In each the hint says its page's
    stage, is the first thing drawn at its centre, is not cut, and the page
    does not scroll sideways;
    it lies inside the research pages' row, over no tab, at the row's right,
    on the tabs' line after them where the row has room for both as drawn and
    on a line of its own where it has not (`_hint_placed_by_the_rows_room`).
    The windows are inputs, never the pass condition: which line the hint
    takes is judged by the row's room in each, and both outcomes are walked at
    the edge of that room (`test_the_stage_hint_takes_a_line_of_its_own_exactly_when_the_row_has_no_room`)."""
    for page, words in (("training", "Stage: Prepare"), ("models", "Stage: Evaluate")):
        facts = stage_hint_seen["windows"][window][page]
        assert facts is not None, (window, page, "no stage hint drawn")
        assert facts["words"] == words, facts
        assert facts["hit"] and not facts["cut"] and facts["overX"] <= 0, facts
        _hint_placed_by_the_rows_room(facts)


def test_the_stage_hint_takes_a_line_of_its_own_exactly_when_the_row_has_no_room(stage_hint_seen):
    """N6 at the edge of the row's room (the external review of b0d5fba: the
    window test judged the line by a named window, and its own-line check left
    out the tablist's 16 px right padding, so in a band of window widths 16 px
    wide it would fail the product's correct wrap): on Training and on
    Models, with the window 6 px short of the row's room for the tabs and the
    hint side by side, the hint is on a line of its own; 6 px past it, on the
    tabs' line after them. Both at the row's right, inside it, over no tab,
    uncut, with no sideways page scroll. The edge is found from the row as
    drawn at the display floor, its room narrowed by its own padding (no
    window under the floor narrows the row), never from a window size."""
    for page, words in (("training", "Stage: Prepare"), ("models", "Stage: Evaluate")):
        edge = stage_hint_seen["edges"][page]
        for side, own in (("under", True), ("over", False)):
            facts = edge[side]
            assert facts is not None, (page, side, "no stage hint drawn")
            assert facts["words"] == words and facts["hit"] and not facts["cut"] and facts["overX"] <= 0, facts
            short = facts["needed"] - facts["end"]
            assert (short > 1) if own else (short < -1), (page, side, "the edge was not reached", facts)
            assert _hint_placed_by_the_rows_room(facts) is own, (page, side, facts)


#: Models opened while Diagnosis' mount-time select is still being answered
#: (the server answers it late), then the session's location asked once every
#: request has been answered.
_MOUNT_RACE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const base = process.argv[2];
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext()).newPage();
  await page.addInitScript(QUEUE_JS);
  const cfg = await (await fetch(base + 'config')).json();
  const shownIndex = cfg.dependencies.find((d) => d.api_name === '_shown_clinical').id;
  let sent = false, answered = false;
  const isShown = (req) => { try { return JSON.parse(req.postData() || '{}').fn_index === shownIndex; }
                             catch (e) { return false; } };
  page.on('request', (req) => { if (isShown(req)) { sent = true; } });
  page.on('requestfinished', (req) => {
    if (req.url().includes('/run/predict') && isShown(req)) { answered = true; } });
  const tab = (nav, id) => `#${nav} > .tab-wrapper [role="tab"][data-tab-id="${id}"]`;
  await page.goto(base, { waitUntil: 'load' });
  // Observable completion only: the select sent, then every request answered.
  for (let i = 0; !sent; i++) {
    if (i > 400) { throw new Error('Diagnosis never fired its mount-time select'); }
    await page.waitForTimeout(25);
  }
  await page.click(tab('shep-nav', 'research'));
  await page.click(tab('shep-research-nav', 'models'));
  await page.waitForSelector(tab('shep-research-nav', 'models') + '[aria-selected="true"]');
  for (let i = 0; ; i++) {
    if (i > 800) { throw new Error('the requests were never all answered'); }
    const queued = await page.evaluate((n) => window.__shepQueue.answered(n) > 0
                                        && window.__shepQueue.inflight === 0, shownIndex);
    if (answered || queued) {
      if (await page.evaluate(() => window.__shepQueue.inflight === 0)) { break; }
    }
    await page.waitForTimeout(25);
  }
  await page.click('#ask-where');
  await page.waitForFunction(() => document.querySelector('#where textarea').value !== '', null,
                             { timeout: 20000 });
  console.log(JSON.stringify({
    location: (await page.inputValue('#where textarea')).replace(/ #\d+$/, ''),
    queued: !answered }));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_diagnosis_mount_select_never_writes_over_a_page_opened_after_it(tmp_path):
    """UI-14 (B46-mount): about 1.5 s after the page loads, Diagnosis' tab
    fires its select as it mounts; it wrote the location without the queue,
    so when the server answered it after Research › Models had been opened,
    the location read Diagnosis while Models was shown and Models' poll did
    nothing. Here the server answers that select 1.5 s late (a busy server);
    the location the server holds after every answer is Models, since the
    select is queued with the other location writers, in the order sent."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    demo, slow = _where_page()
    slow["seconds"] = 1.5
    with served(demo, **mount_options()) as base:
        seen = run_node(_MOUNT_RACE_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")])
    assert seen == {"location": "models", "queued": True}, seen


#: Diagnosis' mount-time select held on its way to the server until Research ›
#: Models is opened and answered, then let go: what the server's location is
#: once every request is answered.
_MOUNT_LATE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const base = process.argv[2];
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext()).newPage();
  await page.addInitScript(QUEUE_JS);
  const cfg = await (await fetch(base + 'config')).json();
  const shownIndex = cfg.dependencies.find((d) => d.api_name === '_shown_clinical').id;
  let held = null;
  await page.route('**/queue/join**', (route) => {
    let body = {};
    try { body = JSON.parse(route.request().postData() || '{}'); } catch (e) { body = {}; }
    if (body.fn_index === shownIndex && held === null) { held = route; return; }
    route.continue();
  });
  const tab = (nav, id) => `#${nav} > .tab-wrapper [role="tab"][data-tab-id="${id}"]`;
  await page.goto(base, { waitUntil: 'load' });
  for (let i = 0; held === null; i++) {
    if (i > 400) { throw new Error('Diagnosis never sent its mount-time select'); }
    await page.waitForTimeout(25);
  }
  await page.click(tab('shep-nav', 'research'));
  await page.click(tab('shep-research-nav', 'models'));
  await page.waitForSelector(tab('shep-research-nav', 'models') + '[aria-selected="true"]');
  // Every request but the held one answered.
  await page.waitForFunction(() => window.__shepQueue.inflight === 1
                             && window.__shepQueue.direct === 0, null, { timeout: 20000 });
  await held.continue();
  await page.waitForFunction((n) => window.__shepQueue.answered(n) > 0
                             && window.__shepQueue.idle(), shownIndex, { timeout: 20000 });
  await page.click('#ask-where');
  await page.waitForFunction(() => document.querySelector('#where textarea').value !== '', null,
                             { timeout: 20000 });
  console.log(JSON.stringify({
    location: (await page.inputValue('#where textarea')).replace(/ #\d+$/, ''),
    shown: await page.evaluate(() => document.querySelector(
      '#shep-research-nav > .tab-wrapper [role="tab"][aria-selected="true"]').dataset.tabId) }));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_mount_time_select_that_arrives_late_never_moves_the_location(tmp_path):
    """Verification of fcc3dea (V-RB1-1), the arrival half: Diagnosis' select
    sent as its tab mounts, held on its way until Research › Models has been
    opened and answered, wrote "clinical" when it arrived, so Models' poll
    did nothing while Models was shown. It was sent before Models' writes,
    so it no longer writes over them (`_written`). Fails on fcc3dea."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    demo, _slow = _where_page()
    with served(demo, **mount_options()) as base:
        seen = run_node(_MOUNT_LATE_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")])
    assert seen == {"location": "models", "shown": "models"}, seen


# --------------------------------------------------------------------------- one choice, one request
def test_every_select_choice_in_the_dashboard_is_its_one_event_per_pick():
    """UI-11 (review G6): no listener of the dashboard takes a single-select
    Dropdown's ``input`` (Gradio 6.30 sends it twice for one pick and once
    for a focus that chose nothing) or its ``change`` or ``select`` as the
    operator's choice; every choice the ledger named is its pick
    (`shell.picked`). G2 (2026-12-08): a single select's blur runs one step in
    the browser alone (no function, so no request), counting the blur in the
    select's hidden pick number only when the shell's head script saw it end
    a pick (`shell.PICKS_HEAD`), and every choice listener is on that number's
    change; nothing else listens to a single select's blur. A multiselect and
    a Radio keep their input."""
    from src.webui.app import create_gradio_app

    demo = create_gradio_app()
    taken = {}
    for fn in demo.fns.values():
        for block_id, event in fn.targets:
            block = demo.blocks.get(block_id)
            if isinstance(block, gr.Dropdown):
                taken.setdefault(block.elem_id, set()).add((event, fn.name))
    single = {block.elem_id: block for block in demo.blocks.values()
              if isinstance(block, gr.Dropdown) and not block.multiselect}
    wrong = {elem: events for elem, events in taken.items()
             if elem in single and any(event == "input" for event, _name in events)}
    assert wrong == {}, wrong
    for elem in ("shep-test-workspace", "shep-test-version", "shep-test-model",
                 "shep-test-model-run", "shep-train-view-run", "shep-train-dataset", "shep-mp-task",
                 "shep-models-research-workspace", "shep-models-clinical-workspace"):
        select = single[elem]
        steps = [fn for fn in demo.fns.values() if (select._id, "blur") in fn.targets]
        assert len(steps) == 1 and steps[0].fn is None, (elem, taken[elem])
        (step,) = steps
        picks = select._shep_picks
        assert step.inputs == [picks] and step.outputs == [picks] and not picks.visible
        assert "ShepPicks.take" in step.js and f"#{elem} input[role=" in step.js
        chosen = [fn for fn in demo.fns.values() if (picks._id, "change") in fn.targets]
        assert chosen and all(fn.fn is not None for fn in chosen), elem
        assert shell.picked(select) == picks.change
    assert shell.PICKS_HEAD in shell.SHELL_HEAD
    chosen = next(b for b in demo.blocks.values()
                  if isinstance(b, gr.Dropdown) and b.multiselect)
    assert shell.picked(chosen) == chosen.input
    radio = next(b for b in demo.blocks.values() if isinstance(b, gr.Radio))
    assert shell.picked(radio) == radio.input


def _picks_page():
    """A Dropdown and a Radio, each choice wired through `shell.picked`, each
    answer counting its calls into the page; a button writes the Dropdown's
    value from the server."""
    calls = {"select": [], "radio": []}
    with gr.Blocks() as demo:
        select = gr.Dropdown(choices=[("Alpha", "a"), ("Beta", "b"), ("Gamma", "c")], value="a",
                             label="Pick", elem_id="pick", interactive=True)
        radio = gr.Radio(choices=[("One", "1"), ("Two", "2")], value="1", label="Radio",
                         elem_id="radio")
        seen = gr.Textbox(elem_id="seen")
        write = gr.Button("Write", elem_id="write")

        def count(name):
            def fn(value):
                calls[name].append(value)
                return f"{name} {len(calls[name])}"
            fn.__name__ = f"_{name}_picked"
            return fn

        shell.picked(select)(count("select"), inputs=[select], outputs=[seen])
        shell.picked(radio)(count("radio"), inputs=[radio], outputs=[seen])
        write.click(lambda: gr.update(value="a"), inputs=None, outputs=[select])
    return demo, calls


#: Each act on the select, two frames and every request of the select's
#: answered, then a Radio pick as the marker (its answer drawn, the counter's
#: words), then the requests the act sent counted (`QUEUE_JS`: counted when
#: asked; a request an act sends is asked in the act's own handling, before
#: the marker's).
_PICKS_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const base = process.argv[2];
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext()).newPage();
  await page.addInitScript(QUEUE_JS);
  await page.goto(base, { waitUntil: 'networkidle' });
  const cfg = await page.evaluate(async (b) => (await fetch(b + 'config')).json(), base);
  const fnOf = (name) => cfg.dependencies.find((d) => d.api_name === name).id;
  const ids = { select: fnOf('_select_picked'), radio: fnOf('_radio_picked') };
  const count = (id) => page.evaluate((i) => window.__shepQueue.count(i), id);
  const seen = (words) => page.waitForFunction((w) => document.querySelector('#seen textarea').value === w,
                                               words, { timeout: 20000 });
  const out = {};
  let radios = 0;
  const act = async (name, how) => {
    const before = await count(ids.select);
    await how();
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    await page.waitForFunction((i) => window.__shepQueue.inflight === 0
                               && window.__shepQueue.answered(i) === window.__shepQueue.count(i), ids.select);
    radios += 1;
    await page.click(`#radio label:has-text("${radios % 2 ? 'Two' : 'One'}")`);
    await seen(`radio ${radios}`);
    out[name] = [(await count(ids.select)) - before, await page.inputValue('#pick input')];
  };
  const option = (words) => page.click(`ul[role=listbox] li:has-text("${words}")`);
  await act('pointer', async () => { await page.click('#pick input'); await option('Beta'); });
  await act('pointer_same', async () => { await page.click('#pick input'); await option('Beta'); });
  await act('keys', async () => {
    await page.click('#pick input'); await page.keyboard.press('ArrowDown'); await page.keyboard.press('Enter'); });
  await act('keys_same', async () => { await page.click('#pick input'); await page.keyboard.press('Enter'); });
  await act('server_write', async () => {
    await page.click('#write');
    await page.waitForFunction(() => document.querySelector('#pick input').value === 'Alpha'); });
  await act('filter_enter', async () => {
    await page.click('#pick input'); await page.keyboard.press('Control+A'); await page.keyboard.type('Gam');
    await page.keyboard.press('Enter'); });
  await act('tab_away', async () => { await page.click('#pick input'); await page.keyboard.press('Tab'); });
  await act('filter_tab', async () => {
    await page.click('#pick input'); await page.keyboard.press('Control+A'); await page.keyboard.type('Alp');
    await page.keyboard.press('Tab'); });
  await act('escape_tab', async () => {
    await page.click('#pick input'); await page.keyboard.press('Escape'); await page.keyboard.press('Tab'); });
  await act('click_away', async () => { await page.click('#pick input'); await page.mouse.click(4, 4); });
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_one_pick_of_a_select_is_one_request_and_the_pages_write_is_none(tmp_path):
    """UI-11 and G2 in Gradio 6.30's own page with the shell's pick script
    (`shell.PICKS_HEAD`; Node and Playwright, skipped without): every pick
    sends its listener once, by pointer (an option clicked; ``input`` sent
    the click's twice) or by keys (an option reached with the arrow key, the
    one a typed filter put first, each taken with Enter), and so does the
    value already chosen, chosen again either way; a focus that chose
    nothing sends none (Tab, a typed filter left with Tab, Escape then Tab, a
    click elsewhere: each sent one on f660010, the blur being the choice);
    the server's write of its value sends none (``change`` would); a Radio's
    pick sends its listener once (the marker after each act)."""
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    demo, calls = _picks_page()
    with served(demo, head=shell.PICKS_HEAD) as base:
        seen = run_node(_PICKS_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")])
    assert seen == {"pointer": [1, "Beta"], "pointer_same": [1, "Beta"], "keys": [1, "Gamma"],
                    "keys_same": [1, "Gamma"], "server_write": [0, "Alpha"], "filter_enter": [1, "Gamma"],
                    "tab_away": [0, "Gamma"], "filter_tab": [0, "Gamma"], "escape_tab": [0, "Gamma"],
                    "click_away": [0, "Gamma"]}, seen
    assert calls == {"select": ["b", "b", "c", "c", "c"], "radio": ["2", "1"] * 5}


# --------------------------------------------------------------------------- D01 and the shared tokens (T04)
def test_one_stage_mapping_names_the_tablist_and_feeds_the_hint_and_the_captions_are_gone():
    """N1-N3 (the stage-hint package of 2026-11-21): Prepare and Evaluate were
    captions above the research tabs, kept twice (the tablist's hand-written
    name and the style sheet's generated content on the Datasets and Test
    tabs), with a divider, a group gap and a wrap measure of their own
    (``researchLayout``, ``shep-rnav-wrapped``). One mapping (`shell.STAGES`)
    now gives each research page its stage: the tablist's name is derived
    from it, word for word as before, and the head script's hint reads it.
    The captions, the divider, the wrap measure and their tokens are gone,
    the style sheet names no stage, and the area switch (level 1) is named
    "Area", so "Stage" names one thing on the screen."""
    from src.webui.components.help import as_json_for_script
    from src.webui.style import SHELL_CSS

    assert shell.STAGES == {"datasets": "Prepare", "training": "Prepare", "finetune": "Prepare",
                            "test": "Evaluate", "models": "Evaluate"}
    assert set(shell.STAGES) == set(shell.RESEARCH_PAGES)
    assert shell.RESEARCH_TABLIST_LABEL == (
        "Research pages: Prepare (Datasets, Training, Fine-tune), Evaluate (Test, Models)")
    head = shell.SHELL_HEAD
    assert f"var STAGES = {as_json_for_script(shell.STAGES)}, STAGE_WORD = \"Stage\";" in head
    assert "title(); labels(); stage(); layout(); titles();" in head
    assert "var TABLIST_LABELS = {'shep-nav': 'Area'," in head
    # The hint's words by textContent, never markup; after the tablist, never in it.
    stage = head[head.index("function stage()"):head.index("// Row 1 holds")]
    assert "innerHTML" not in stage and "textContent" in stage
    assert "#shep-research-nav > .tab-wrapper" in stage and "row.appendChild(hint)" in stage
    assert "setAttribute('role'" not in stage and "tabindex" not in stage.lower()
    assert not re.search(r"job|gpu|chip", stage, re.I)                 # N4: no job state read
    for gone in ("Prepare", "Evaluate", "--shep-caption-h", "--shep-group-gap", "--shep-group-caption",
                 "shep-rnav-wrapped", "#shep-page-test-button", "#shep-page-datasets-button",
                 "--shep-tab-hover-line"):
        assert gone not in SHELL_CSS, gone
    for gone in ("researchLayout", "shep-rnav-wrapped", "--shep-group-gap", "'Stage'"):
        assert gone not in head, gone
    # The row wraps by itself: no window-size rule decides where the hint goes.
    hint = _rule(SHELL_CSS, "#shep-research-nav > .tab-wrapper > .shep-stage")
    assert "margin: 0 16px 0 auto" in hint and "cursor: default" in hint
    assert "flex-wrap: wrap" in _rule(SHELL_CSS, "#shep-research-nav > .tab-wrapper")
    assert "min-width: 0" in _rule(SHELL_CSS, "#shep-research-nav > .tab-wrapper > .tab-container")


#: The dashboard as the service mounts it, at 1850 x 960 then 420 x 900 and
#: back: the research row's geometry, stage hint and cues, level 1's selected
#: look against a form's chosen radio, the accordion's chevron, the header
#: chips, and on every page the type scale and every field's border, as
#: drawn (`tests/fixtures/browser.py`, LOOK_JS). It waits for the page's own
#: events to be answered (QUEUE_JS), never for a fixed time.
_SHELL_LOOK_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__, LOOK_JS = __LOOK_JS__;
(async () => {
  const base = process.argv[2];
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 } })).newPage();
  await page.addInitScript(QUEUE_JS);
  await page.addInitScript(LOOK_JS);
  const idle = () => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.inflight === 0
                                          && window.__shepQueue.joins.every((j) => j.event_id !== null),
                                          null, { timeout: 30000 });
  const open = async (id) => {
    if (id === 'clinical' || id === 'settings') {
      await page.click(`#shep-tab-${id}-button`);
      await page.waitForSelector(`#shep-tab-${id}-button[aria-selected="true"]`);
    } else {
      if (!(await page.$('#shep-tab-research-button[aria-selected="true"]'))) {
        await page.click('#shep-tab-research-button');
      }
      await page.click(`#shep-page-${id}-button`);
      await page.waitForSelector(`#shep-page-${id}-button[aria-selected="true"]`);
    }
    await idle();
  };
  const rect = (sel) => page.evaluate((s) => { const r = document.querySelector(s).getBoundingClientRect();
    return { left: r.left, top: r.top, right: r.right, bottom: r.bottom, height: r.height }; }, sel);
  const css = (sel, props, pseudo) => page.evaluate(([s, p, ps]) => {
    const el = document.querySelector(s); if (!el) { return null; }
    const c = getComputedStyle(el, ps || null), o = {};
    for (const k of p) { o[k] = c.getPropertyValue(k); }
    return o; }, [sel, props, pseudo || null]);
  const row = async () => {
    const tabs = {};
    for (const id of ['datasets', 'training', 'finetune', 'test', 'models']) {
      tabs[id] = await rect(`#shep-page-${id}-button`);
    }
    return page.evaluate((tabs) => {
      const shell = document.getElementById('shep-shell');
      const wrap = document.querySelector('#shep-research-nav > .tab-wrapper');
      const box = (e) => { const r = e.getBoundingClientRect();
        return { left: r.left, top: r.top, right: r.right, bottom: r.bottom, height: r.height }; };
      const hint = wrap.querySelector(':scope > .shep-stage');
      const ws = getComputedStyle(wrap);
      return { tabs, row: box(wrap), hint: hint && box(hint), margin: hint && parseFloat(getComputedStyle(hint).marginRight),
               end: box(wrap).right - parseFloat(ws.paddingRight) - parseFloat(ws.borderRightWidth),
               listPad: parseFloat(getComputedStyle(wrap.querySelector('[role="tablist"]')).paddingRight),
               tabFont: parseFloat(getComputedStyle(document.getElementById('shep-page-training-button')).fontSize),
               generated: [...wrap.querySelectorAll('[role="tab"]')].flatMap((t) => ['::before', '::after'].map((p) =>
                 getComputedStyle(t, p).content)).filter((c) => !['none', 'normal', '""'].includes(c)),
               headerAndTabs: wrap.getBoundingClientRect().bottom - shell.getBoundingClientRect().top,
               row1: document.querySelector('#shep-nav > .tab-wrapper').getBoundingClientRect().height,
               hScroll: document.documentElement.scrollWidth > document.documentElement.clientWidth };
    }, tabs);
  };
  const out = {};
  await page.goto(base, { waitUntil: 'load' });
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await idle();
  out.chips = await page.evaluate(() => [...document.querySelectorAll('#shep-chips .shep-chip')].map((c) => {
    const s = getComputedStyle(c), d = getComputedStyle(c.querySelector('.shep-dot') || c);
    return { state: c.getAttribute('data-state'), background: s.backgroundColor, border: s.borderTopColor,
             dot: d.backgroundColor, ring: d.borderTopColor }; }));
  await open('settings');
  await page.mouse.move(2, 950);
  out.settingsSelected = await css('#shep-tab-settings-button', ['background-color', 'color', 'font-weight']);
  await open('training');
  await page.mouse.move(2, 950);
  out.wide = await row();
  const TAB = ['background-color', 'color', 'font-weight', 'border-bottom-color', 'border-bottom-width'];
  out.level1 = await css('#shep-tab-research-button', ['background-color', 'color', 'font-weight']);
  out.radio = await css('#device label.selected', ['background-color', 'color', 'border-top-color']);
  out.radioRest = await css('#device label:not(.selected)', ['background-color', 'color']);
  out.rest = await css('#shep-page-test-button', TAB);
  out.selected = await css('#shep-page-training-button', TAB);
  await page.hover('#shep-page-test-button');
  out.hover = await css('#shep-page-test-button', TAB);
  await page.mouse.move(2, 950);
  await page.focus('#shep-page-training-button');
  await page.keyboard.press('Shift');                    // keyboard focus: :focus-visible
  out.focus = await page.evaluate(() => { const s = getComputedStyle(document.activeElement);
    return { id: document.activeElement.id, outline: s.outlineStyle + ' ' + s.outlineWidth + ' ' + s.outlineColor }; });
  await page.click('#shep-page-training-button');
  await idle();
  const chevron = () => page.evaluate(() => {
    const b = [...document.querySelectorAll('#shep-page-training button.label-wrap')]
      .find((x) => x.offsetParent);
    return { open: b.classList.contains('open'), transform: getComputedStyle(b.querySelector('.icon')).transform };
  });
  out.closed = await chevron();
  await page.locator('#shep-page-training button.label-wrap:visible').first().click();
  await page.waitForFunction(() => [...document.querySelectorAll('#shep-page-training button.label-wrap')]
    .some((x) => x.offsetParent && x.classList.contains('open')));
  out.opened = await page.evaluate(async () => {
    const icon = [...document.querySelectorAll('#shep-page-training button.label-wrap.open')][0]
      .querySelector('.icon');
    await Promise.all(icon.getAnimations().map((a) => a.finished));   // its turn, finished
    return { open: true, transform: getComputedStyle(icon).transform }; });
  const frame = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  await page.setViewportSize({ width: 1280, height: 720 });
  await frame();
  out.narrow = await row();
  await page.setViewportSize({ width: 1850, height: 960 });
  await frame();
  out.back = await row();
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""

#: What a read-only viewer's Settings and header draw (no deployment mode):
#: the look at 1850 x 960; then at 1850 x 960 and the display floor's 1280 x 720, Runtime
#: settings' accordions open (the external review of 6a2d52e measured the
#: reason 734 px from the buttons so), where D8's reason and the fields'
#: line are, and each locked action brought into view as a reader brings it
#: (`scrollIntoView` nearest): how far above the reason it is and whether
#: both are wholly on screen (inside the window and every box that clips).
_READ_ONLY_LOOK_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__, LOOK_JS = __LOOK_JS__;
(async () => {
  const browser = await ENGINE.launch();
  const out = { sizes: {} };
  for (const [w, h] of [[1850, 960], [1280, 720]]) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h } })).newPage();
    await page.addInitScript(QUEUE_JS);
    await page.addInitScript(LOOK_JS);
    await page.goto(process.argv[2], { waitUntil: 'load' });
    await page.waitForSelector('#shep-chips .shep-chip-readonly', { timeout: 60000 });
    await page.click('#shep-tab-settings-button');
    await page.waitForSelector('#allocator_preset input:disabled', { timeout: 30000 });
    // The page's open answered: D8's reason drawn for this request.
    await page.waitForSelector('#runtime_access_reason .shep-reason', { state: 'visible', timeout: 30000 });
    await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 30000 });
    if (w === 1850) {
      out.look = await page.evaluate(() => {
        const s = (sel) => { const c = getComputedStyle(document.querySelector(sel));
          return { background: c.backgroundColor, border: c.borderTopColor, color: c.color }; };
        return { chip: s('#shep-chips .shep-chip-readonly'),
                 fields: window.__shepLook.fields(document.getElementById('shep-tab-settings')),
                 select: s('#allocator_preset .wrap:has(> .wrap-inner)'), value: s('#allocator_preset input'),
                 box: s('#torch_compile input[type=checkbox]'), label: s('#torch_compile label') };
      });
    }
    for (const acc of await page.$$('#shep-settings button.label-wrap:not(.open)')) { await acc.click(); }
    await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 30000 });
    out.sizes[w + 'x' + h] = await page.evaluate(async () => {
      const frame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      // The accordions opened: their transitions finished, so nothing moves while it is read.
      await Promise.all(document.getAnimations().map((a) => a.finished));
      await frame();
      const T = (e) => (e.innerText || '').replace(/\s+/g, ' ').trim();
      const box = (e) => { const r = e.getBoundingClientRect();
        return { top: r.top, bottom: r.bottom, left: r.left, right: r.right }; };
      const clip = (e) => { let x = { left: 0, top: 0, right: innerWidth, bottom: innerHeight };
        for (let a = e.parentElement; a; a = a.parentElement) { const s = getComputedStyle(a);
          if (/(auto|scroll|hidden|clip)/.test(s.overflowY + s.overflowX)) { const p = box(a);
            x = { left: Math.max(x.left, p.left), top: Math.max(x.top, p.top),
                  right: Math.min(x.right, p.right), bottom: Math.min(x.bottom, p.bottom) }; } }
        return x; };
      const whole = (e) => { const q = box(e), x = clip(e);
        return q.left >= x.left - 1 && q.top >= x.top - 1 && q.right <= x.right + 1 && q.bottom <= x.bottom + 1; };
      const reason = document.querySelector('#runtime_access_reason .shep-reason');
      const fields = document.querySelector('#runtime_fields_lock .shep-reason');
      const actions = {};
      for (const id of ['runtime_apply', 'runtime_restart', 'runtime_stop']) {
        const b = document.getElementById(id);
        b.scrollIntoView({ block: 'nearest' });
        await frame();
        actions[id] = { text: T(b), disabled: b.disabled, above: box(reason).top - box(b).bottom,
                        whole: whole(b), reasonWhole: whole(reason), at: box(b), clip: clip(b) };
      }
      const panel = document.getElementById('shep-settings');
      return { reason: T(reason), inFooter: !!document.querySelector('#shep-settings-ft #runtime_access_reason'),
               fields: fields && T(fields), fieldsAt: fields && box(fields),
               facts: box(document.getElementById('runtime_facts')),
               allocator: box(document.getElementById('allocator_preset')), actions,
               said: (panel.innerText.match(/Operator controls only/g) || []).length };
    });
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def _rgb(hex_colour):
    return "rgb({}, {}, {})".format(*(int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)))


def test_the_research_navigation_and_shared_tokens_as_drawn(tmp_path, monkeypatch):
    """D01 and UI-10 in a real browser (Node and Playwright, skipped without),
    the dashboard mounted as the service mounts it, for an operator:

    - **the research row** (the stage-hint package, N1 and N6; it was D01 /
      R-22+R-37's captions over the tabs): at 1850 x 960 no caption tier and
      no generated text on a tab (less room above the tabs than a line of
      their text), the research tabs 32 px, the stage hint inside the row at
      its right, and at 420 px too, on the tabs' line where the row has room
      for both and on a line of its own where it has not
      (`_hint_placed_by_the_rows_room`: the room as drawn decides, never the
      window); back at 1850 as at first;
    - **cues** (N7): a tab under the pointer has a fill it lacks at rest and
      no line under it (its bottom border as at rest), so the selected tab
      alone has the accent line, the accent text and the strong weight;
      keyboard focus a 2 px ring in the focus token;
    - **R-20**: level 1's selected item (Research, and Settings) is the accent
      fill with white text; a form's chosen radio (Training's Device) is not;
    - **R-31**: a closed accordion's chevron points right, an open one down;
    - **R-21**: a normal header chip is plain text, its mark in a status token.
    The type scale (R-17), one field-label style per page (R-16) and every
    field's border at 3:1 (R-8), on every page at every representative size,
    are the shared check's (`test_every_page_at_every_size_passes_the_ui_measurement_check`)."""
    from src.webui import style
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import LOOK_JS, QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    script = (_SHELL_LOOK_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
              .replace("__LOOK_JS__", json.dumps(LOOK_JS)))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")])
    tokens = dict(re.findall(r"(--shep-[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})", style.SHELL_CSS))

    wide = seen["wide"]
    tabs = wide["tabs"].values()
    assert {round(t["height"]) for t in tabs} == {32}
    assert wide["generated"] == [] and not wide["hScroll"]
    assert min(t["top"] for t in tabs) - wide["row"]["top"] < wide["tabFont"]          # no caption tier
    assert wide["headerAndTabs"] - wide["row1"] <= wide["row"]["bottom"] - wide["row"]["top"] + 0.5
    narrow = seen["narrow"]
    assert not narrow["hScroll"] and narrow["generated"] == []
    for row in (wide, narrow, seen["back"]):  # the hint inside the row at its right, its line by the row's room
        assert row["hint"] is not None, ("no stage hint drawn", row)
        _hint_placed_by_the_rows_room({**row, "tabs": list(row["tabs"].values())})
    def drawn_as(row):                       # the row and its hint, against the row's own box
        hint, box = row["hint"], row["row"]
        return (row["headerAndTabs"], hint["top"] - box["top"], hint["left"] - box["left"],
                hint["right"] - box["right"], box["bottom"] - box["top"])
    assert drawn_as(seen["back"]) == drawn_as(wide)

    rest, hover, selected = seen["rest"], seen["hover"], seen["selected"]
    assert hover["background-color"] != rest["background-color"]
    assert hover["border-bottom-color"] == rest["border-bottom-color"]                 # no line under it
    assert hover["font-weight"] == rest["font-weight"] != selected["font-weight"]
    assert hover["color"] != selected["color"]
    assert selected["border-bottom-color"] == _rgb(tokens["--shep-accent"])
    assert selected["color"] == _rgb(tokens["--shep-accent-text"]) and selected["font-weight"] == "600"
    assert seen["focus"]["id"] == "shep-page-training-button"
    assert seen["focus"]["outline"] == f"solid 2px {_rgb(tokens['--shep-accent-600'])}"

    accent = _rgb(tokens["--shep-accent"])
    for level1 in (seen["level1"], seen["settingsSelected"]):
        assert level1["background-color"] == accent and level1["color"] == "rgb(255, 255, 255)"
    assert seen["radio"]["background-color"] != accent
    assert seen["radio"]["color"] != "rgb(255, 255, 255)"
    assert seen["radio"]["border-top-color"] == accent           # chosen: its border and dot

    assert seen["closed"]["transform"] == "matrix(0, -1, 1, 0, 0, 0)" and not seen["closed"]["open"]
    assert seen["opened"]["transform"] == "none"

    normal = [c for c in seen["chips"] if c["state"] in ("on", "none")]
    assert normal, seen["chips"]
    for chip in normal:
        assert chip["background"] == "rgba(0, 0, 0, 0)" and chip["border"] == "rgba(0, 0, 0, 0)"
    on = next(c for c in seen["chips"] if c["state"] == "on")
    assert on["dot"] == _rgb(tokens["--shep-green-800"])


def test_a_read_only_viewer_sees_disabled_fields_and_the_read_only_lozenge(tmp_path, monkeypatch):
    """NEW-settings-datasets-footer-3 and R-21, in a real browser for a request
    D8 refuses (no deployment mode): Settings' allocator select and
    torch.compile checkbox are drawn off (the disabled fill, border and grey
    words, the select's value at 4.5:1 on it), not like the enabled ones an
    operator sees; the header's read-only chip is the amber lozenge.

    Where Runtime settings says why (the external review of 6a2d52e): the
    "Operator controls only: …" reason is said once in the panel, after the
    actions it turns off, by the one gated-button rule: the actions' row's
    line just under Apply Settings, Restart Backend and Stop service, each
    within 120 px above it and both wholly on screen when the action is
    brought into view, at 1850 x 960 and the display floor's 1280 x 720 with
    the accordions open (after them, not above them: checkpoint A's question
    1, the owner's (b) of 2026-12-09, a reason shared by several controls is
    said once after them; checkpoint B's read-only walk);
    no line next to the fields points at it (the owner's D6 of 2026-11-24). Fails on 6a2d52e:
    the reason was that body line, 734 px above the buttons at 1850 x 960."""
    from src.webui import style
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import LOOK_JS, QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import DEPLOYMENT_MODE
    from tests.fixtures.served_page import served
    from tests.unit.test_webui_button_contrast import contrast

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    monkeypatch.delenv(DEPLOYMENT_MODE, raising=False)
    script = (_READ_ONLY_LOOK_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
              .replace("__LOOK_JS__", json.dumps(LOOK_JS)))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")])
    tokens = dict(re.findall(r"(--shep-[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})", style.SHELL_CSS))
    off, line, words = (tokens["--shep-grey-50"], tokens["--shep-grey-200"], tokens["--shep-grey-600"])
    look = seen["look"]
    assert look["select"]["background"] == _rgb(off) and look["select"]["border"] == _rgb(line)
    assert look["value"]["color"] == _rgb(words) and contrast(words, off) >= 4.5
    assert look["box"]["background"] == _rgb(off) and look["box"]["border"] == _rgb(line)
    assert look["label"]["color"] == _rgb(words)
    assert look["chip"]["background"] == _rgb(tokens["--shep-amber-50"])
    assert look["chip"]["color"] == _rgb(tokens["--shep-amber-800"])
    assert any(f["disabled"] for f in look["fields"])
    # R-WHY: who can act, the d8 phrase (the D8 chip it opens says the condition, once).
    reason = ["🔒", *"Operator controls only".split()]
    for size, at in seen["sizes"].items():
        assert at["reason"].split() == reason and at["inFooter"] and at["said"] == 1, (size, at)
        for name, action in at["actions"].items():
            assert action["text"].startswith("🔒 ") and action["disabled"], (size, name, action)
            assert 0 <= action["above"] <= 120, (size, name, action)
            assert action["whole"] and action["reasonWhole"], (size, name, action)
        # Next to the fields: no line pointing at the reason (D6).
        assert at["fields"] is None, (size, at)


#: Settings' scroll region (its level-1 tab item, side by side) with the
#: evidence folders box placed partly under the region's foot, as a walk or a
#: reader's scrolling can leave it, then focused as a keyboard focuses it:
#: where the box is and what is over its centre, at each overlap.
_PARTLY_HIDDEN_FOCUS_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 1366, height: 768 } })).newPage();
  await page.addInitScript(QUEUE_JS);
  await page.goto(process.argv[2], { waitUntil: 'load' });
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await page.click('#shep-tab-settings-button');
  const box = '#dl_box_training_evidence_dirs textarea';
  await page.waitForSelector(box + ':enabled', { timeout: 30000 });
  await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 30000 });
  await page.keyboard.press('Tab');
  const seen = [];
  for (const overlap of [6, 10, 20, 30]) {
    seen.push(await page.evaluate(async ([sel, overlap]) => {
      const frame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const ta = document.querySelector(sel);
      let region = ta.parentElement;
      while (region && !(/(auto|scroll)/.test(getComputedStyle(region).overflowY)
                         && region.scrollHeight > region.clientHeight + 1)) { region = region.parentElement; }
      if (document.activeElement) { document.activeElement.blur(); }
      const foot = region.getBoundingClientRect().bottom;
      region.scrollTop += ta.getBoundingClientRect().top - (foot - overlap);
      await frame();
      const placed = foot - ta.getBoundingClientRect().top;
      ta.focus();
      await frame();
      const r = ta.getBoundingClientRect();
      const top = document.elementsFromPoint(r.left + r.width / 2, r.top + r.height / 2)[0];
      return { overlap, placed, region: region.id || region.className, foot, top: r.top, bottom: r.bottom,
               page: !!region.closest('#shep-tab-settings') && region !== document.scrollingElement,
               focused: document.activeElement === ta,
               over: top === ta || ta.contains(top) ? 'itself' : (top.closest('[id]') || {}).id };
    }, [box, overlap]));
  }
  console.log(JSON.stringify(seen));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_box_partly_under_a_pages_region_foot_is_focused_whole_into_view(tmp_path, monkeypatch):
    """The shared walk's open problem on Settings at 1366 x 620 (T06-D; walked at 1366 x 768
    since the display floor, 620 being under it): side by
    side, Settings scrolls in its level-1 tab item, and a text box partly under
    that region's foot was focused by bringing its first line just into view,
    its centre left under the runtime line below ("focused
    #dl_box_training_evidence_dirs textarea under #runtime_footer"): the
    caret's room under what a scroll region brings into view (R-25) was set on
    the page and on the panels, not on a page's own region. In a real
    browser, for an operator, the evidence folders box placed 6 to 30 px
    into the region's foot and focused is wholly inside the region, nothing
    over its centre. On the code before (5137694) it stays at 561-619 px,
    under the runtime line at 588. Since the sweep's L7 (SW-LK1) each
    Settings panel scrolls inside its own body, so the box's nearest scroll
    region is its panel's body, a region of the page, not the page's tab
    item."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import DEPLOYMENT_MODE
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    monkeypatch.setenv(DEPLOYMENT_MODE, "M1")
    script = _PARTLY_HIDDEN_FOCUS_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")])
    for s in seen:
        assert s["page"] and abs(s["placed"] - s["overlap"]) < 1, s
        assert s["focused"] and s["over"] == "itself", s
        assert s["bottom"] <= s["foot"] + 0.5, s


# --------------------------------------------------------------------------- D02 and D03 (T04)
def test_one_layout_decision_keys_every_style_sheet_and_no_window_size_gate_is_left():
    """D02 (FL-UI-02): side by side against stacked was decided by
    ``(min-width: 1400px) and (min-height: 760px)``, written in 13 media
    queries and 2 ``matchMedia`` calls over 8 modules, so 1280 x 900 and
    1920 x 700 stacked and 1440 x 1600 (portrait) did not. The shell's layout
    pass now makes one decision (R-ARR, the owner's D11 of 2026-11-24: a
    window wider than tall and at least the display floor's width, then
    whether the page's panels fit by their own ``--shep-panel-min``; else
    stacked) and writes it on the root element; every style sheet and the two scripts read that attribute. No
    media query or ``matchMedia`` on the window's size decides it any more
    (the media queries left are content breakpoints and reduced motion).
    What the browser does with it is
    `test_one_layout_decision_at_every_size_and_back`'s."""
    from src.webui.app import dashboard_head
    from src.webui.components import models_page
    from src.webui.style import LAYOUT_ATTR, SHORT_BELOW

    head = dashboard_head()
    for css in (head, models_page.SCROLL_JS):
        assert not re.search(r"@media[^{]*(min-width: 1400px|max-width: 1399px|min-height: 760px|"
                             r"max-height: 759px|max-height: 819px|max-height: 899px)", css), css[:60]
        assert "matchMedia" not in css
    assert "document.documentElement.getAttribute('data-shep-layout')" in models_page.SCROLL_JS
    js = shell.SHELL_HEAD
    assert f"var LAYOUT = '{LAYOUT_ATTR}'" in js and f"SHORT_BELOW = {SHORT_BELOW}" in js
    assert "return {side: w > h && w >= FLOOR_W && sideFits(shownTab()), w: w, h: h};" in js
    assert "want = a.side ? 'side' : 'stack';" in js
    assert "root.toggleAttribute(SHORT, a.h < SHORT_BELOW)" in js
    # Each panel's minimum read in px whatever unit its page writes (M4, the UI sweep of
    # 2026-11-22): the property is registered as a length, and where a browser has no @property
    # a rem or em value is converted by the font size (`lengthPx`), never by a probe.
    assert "lengthPx(kids[j], '--shep-panel-min')" in js and "getPropertyValue(prop)" in js
    assert "@property --shep-panel-min { syntax: '<length>'; inherits: false; initial-value: 0px; }" in head
    for page_css in (head,):
        assert side(page_css) and stack(page_css)
    # Every page with panels side by side says what its panels need.
    from src.webui import app

    for css in app.PAGE_CSS[:6]:
        assert "--shep-panel-min:" in css or "--shep-mp-list-min:" in css, css[:80]
    # Nor does a module still describe the gate, or the sticky card R-25
    # removed (the T04 review: Diagnosis', Models' and the charts' docstrings
    # still named 1400 x 760, and the load confirmation's comment 820 px).
    stale = re.compile(r"1400 [×x] 760|wide at 1400|below 820 px|sticky at its bottom")
    for path in sorted(Path(shell.__file__).parent.rglob("*.py")):
        assert not stale.search(path.read_text(encoding="utf-8")), path


def test_no_minimum_size_draws_the_page_larger_than_its_window():
    """**No minimum size draws the page larger than its window** (LR-S O3, O5; LR2g). The display
    floor (`style.FLOOR_WIDTH` x `FLOOR_HEIGHT`, the owner's decision of 2026-11-23) only says
    where a window wider than tall tries side by side (R-ARR, the owner's D11 of 2026-11-24:
    at the display floor's width or more, where the page fits; ``area()``, the only place the
    layout pass reads the window's size, beside the scrollbar's room `sideFits` counts back). It
    is never a draw floor: every mark is decided on the window's own inner size, the frame keeps
    no ``min-width`` of a floor's (the stacked floor `STACK_FLOOR_WIDTH`, 864 px, and the width
    the pass wrote for the frame, ``FLOOR_VAR``, are gone), and side by side the frame is the
    window's height, never a floor's (``max(100vh, 720px)`` drew a 640 px window 720 px tall, the
    document scrolling around the areas' regions: LR1's R1). No page names the floor, and no
    media query on the window's size decides anything. What the browser draws at 320 CSS px and
    under the floor's height is `test_the_shell_reflows_at_320_and_draws_a_short_window_at_its_own_height`'s."""
    from src.webui import style
    from src.webui.app import dashboard_head
    from src.webui.style import FLOOR_WIDTH, SHELL_CSS

    js = shell.SHELL_HEAD
    assert f"var FLOOR_W = {FLOOR_WIDTH};" in js
    assert not hasattr(style, "STACK_FLOOR_WIDTH") and not hasattr(style, "FLOOR_VAR")
    assert "FLOOR_H" not in js and "STACK_FLOOR" not in js and "--shep-floor-w" not in js + SHELL_CSS
    # Side by side is tried only by a window wider than tall at the display floor's width or more,
    # where the page fits; the area every mark is decided on is the window's own.
    assert "var w = window.innerWidth, h = window.innerHeight;" in js
    assert "return {side: w > h && w >= FLOOR_W && sideFits(shownTab()), w: w, h: h};" in js
    assert "Math.max(w, FLOOR_W)" not in js and "Math.max(h, FLOOR_H)" not in js
    # The window's size is read in area() and, for the scrollbar's room, in sideFits only; its
    # height also by the toasts' place over the footer (`viewBottom`, LR2b: a fixed overlay's
    # place, which marks no layout).
    assert js.count("window.innerWidth") == 2 and js.count("window.innerHeight") == 2, js.count("window.inner")
    assert "function viewBottom() { return window.innerHeight; }" in js
    assert "var root = document.documentElement, a = area(), want = a.side ? 'side' : 'stack';" in js
    assert "gradio-app { min-width" not in SHELL_CSS
    frame = side(SHELL_CSS)
    assert "& { height: 100%; overflow: auto; }" in frame and "& body { height: 100%; overflow: visible; }" in frame
    assert "& gradio-app { height: 100vh;" in frame and ".gradio-container { height: 100vh;" in frame
    assert "max(100vh" not in SHELL_CSS
    # Stacked, the frame and a shared panel cut nothing a page draws wider than the window (the
    # review of lane G, LR2G-CUT-1): Gradio's ``.gradio-container`` hides its overflow, and so
    # does ``.shep-panel`` for its corners; the document scrolls sideways around such a page.
    stacked = stack(SHELL_CSS)
    assert ".gradio-container { overflow: visible !important; }" in stacked
    assert ".shep-panel { overflow: visible; }" in stacked
    head = dashboard_head()
    assert not re.search(r"@media[^{]*(width|height)", head), re.findall(r"@media[^{]*", head)
    assert not re.search(r"@media[^{]*orientation", head), re.findall(r"@media[^{]*", head)
    # No page names the floors' numbers as a window: the constants are the one place they are written.
    for path in sorted(Path(shell.__file__).parent.rglob("*.py")):
        if path.name in ("style.py",):
            continue
        assert not re.search(r"\b(FLOOR_W|FLOOR_H|STACK_FLOOR_W)\b\s*=\s*\d", path.read_text(encoding="utf-8")), path


#: What the layout pass decided at a stop of the shared walk (`ui_walk`), on
#: the page shown: the decision and the short flag, what the decision measured
#: (the panels' own minimum widths with their gaps, against the room), how the
#: panels sit, the page's own scroll both ways, and Training's run bar.
_LAYOUT_FACTS_JS = r"""() => {
  const { shownPage, words } = window.__shepLook;
  const { box, panels: kids } = shownPage();
  const panels = kids.map((k) => ({ min: parseFloat(getComputedStyle(k).getPropertyValue('--shep-panel-min')) || 0,
                                    top: Math.round(k.getBoundingClientRect().top), w: k.getBoundingClientRect().width }))
    .filter((p) => p.min > 0);
  const gap = box ? parseFloat(getComputedStyle(box).columnGap) || 0 : 0;
  const se = document.scrollingElement;
  const bar = document.getElementById('shep-train-runbar');
  let runbar = null;
  if (bar && bar.getClientRects().length) {
    // The run bar's items as drawn: one not drawn (Stop while no job runs, R-39; Continue… and
    // Stop while the drawer is open) has no box, and no line.
    const items = ['shep-train-dataset', 'shep-train-chip', 'run_name', 'shep-train-start',
                   'shep-train-continue', 'shep-train-stop', 'shep-train-pill']
      .map((i) => document.getElementById(i).getBoundingClientRect())
      .filter((r) => r.width > 0 && r.height > 0);
    // On one line: one horizontal band crosses every item (the lowest top above the highest
    // bottom), whatever each item's own height.
    runbar = { h: Math.round(bar.getBoundingClientRect().height), items: items.length,
               oneLine: items.length > 0 && Math.max(...items.map((r) => r.top)) < Math.min(...items.map((r) => r.bottom)) };
  }
  // A box's top and bottom as drawn, or null when it is not drawn.
  const at = (e) => { if (!e) { return null; } const r = e.getBoundingClientRect();
    return r.width > 0 && r.height > 0 ? [Math.round(r.top), Math.round(r.bottom)] : null; };
  // Training's Continue drawer, open: its body, step 3's row (Check checkpoint and its prompt),
  // and what the run bar draws of its actions and says beside them (R-48, R-49,
  // NEW-training-finetune-2), the reason read by the walk's `words` (never Gradio's status
  // tracker in its block, which showed a queued event's elapsed time, "1.5s", under load).
  let drawer = null;
  const dr = document.getElementById('shep-train-drawer');
  if (dr && dr.getClientRects().length) {
    drawer = { body: at(document.getElementById('shep-train-drawer-bd')),
               check: at(document.getElementById('shep-train-check')),
               prompt: at(document.getElementById('shep-train-check-prompt')),
               actions: ['shep-train-start', 'shep-train-continue', 'shep-train-stop']
                 .filter((i) => at(document.getElementById(i))),
               reason: words(document.getElementById('shep-train-why')),
               closers: [...dr.querySelectorAll('button')].filter((b) => at(b)
                 && /^(close|cancel)$/i.test((b.getAttribute('aria-label') || b.textContent).trim())).length };
  }
  // Fine-tune's form with nothing expanded: what its body leaves to scroll, and the Device,
  // Run name and "More settings" header against the body's bottom and the footer row's top
  // (B27-1, NEW-training-finetune-5); its job panel's Stop (NEW-training-finetune-7).
  let finetune = null;
  const fb = document.getElementById('ft_form_bd');
  if (fb && fb.getClientRects().length) {
    finetune = { scroll: fb.scrollHeight - fb.clientHeight, bottom: at(fb)[1],
                 footer: at(document.getElementById('ft_start_ft'))[0],
                 device: at(document.getElementById('ft_device')),
                 runName: at(document.getElementById('ft_run_name')),
                 more: at(document.querySelector('#ft_more > button')),
                 stop: at(document.getElementById('ft_stop')) };
  }
  return { layout: document.documentElement.getAttribute('data-shep-layout'),
           short: document.documentElement.hasAttribute('data-shep-short'),
           need: panels.reduce((a, p) => a + p.min, 0) + Math.max(0, panels.length - 1) * gap,
           width: box ? box.getBoundingClientRect().width + innerWidth - document.documentElement.clientWidth : 0,
           tops: panels.map((p) => p.top), narrowest: Math.min(...panels.map((p) => p.w - p.min), 0),
           overX: se.scrollWidth - se.clientWidth, overY: se.scrollHeight - innerHeight, runbar,
           drawer, finetune };
}"""

#: The walk's windows on each page, at or above the display floor (`style.FLOOR_WIDTH` x
#: `FLOOR_HEIGHT`, the owner's decision of 2026-11-23): the shared check's representative sizes
#: (`UI_SIZES`), checked, a large screen laid out only, 1536 x 760 (short, the owner's laptop),
#: checked too, one window below the floor (laid out only: drawn as at the floor, the document
#: scrolling down; 1280 x 640, R-ARR: a window wider than tall that tries side by side), and the
#: owner's again.
_WALK_SIZES = ((1850, 960, True), (1280, 900, True), (1920, 720, True), (1440, 1600, True),
               (2560, 1440, False), (1536, 760, True), (1366, 768, True), (1280, 720, True),
               (1280, 640, False), (1850, 960, False))

#: The Diagnosis load drawer, opened at a stop of the walk (`browser.UI_WALK_JS`), a
#: row of its list chosen (the served model's, unfolded and located), so its
#: details show beside the list (UI-07: two regions, each its own scroll).
_CHANGE_DRAWER = {"click": "#shep-dx-change-btn", "shown": "#shep-dx-change",
                  "close": "#shep-dx-change-close button",
                  "pick": "#shep-models-clinical-rows tr[data-key]:not([hidden])",
                  "picked": "#shep-models-clinical-facts [data-facts-key]"}
#: Training's Continue drawer, opened at a stop of the walk; its one closer is
#: the × in its header (R-49).
_CONTINUE_DRAWER = {"click": "#shep-train-continue", "shown": "#shep-train-drawer",
                    "close": "#shep-train-drawer-close"}
#: The drawers the layout walks open (`_layout_walk_stops`), as a reader first sees each: the
#: Diagnosis Load drawer (no row chosen), and where a run and a registry let them open
#: (configured), Training's Continue drawer, and Datasets' Evaluation data view (by its view
#: switch, left shown) and then its import form in the details' place, closed by its Close
#: (the Datasets round: the import moved there from Test's drawer, N01).
_LOAD_DRAWER = {"click": "#shep-dx-change-btn", "shown": "#shep-dx-change",
                "close": "#shep-dx-change-close button"}
_EVAL_VIEW = {"click": "#shep-ds-view label:has(input[value='evaluation'])",
              "shown": "#shep-ds-ev-main"}
_IMPORT_FORM = {"click": "#shep-ds-ev-open", "shown": "#shep-ds-ev-form",
                "close": "#shep-ds-ev-close"}
#: The windows a drawer is opened at in a layout walk: the owner's, a laptop, the display floor,
#: one window below it (drawn as at the floor: its marks compared with the floor's; the layout
#: sizes' 1280 x 640, R-ARR) and the two portrait windows (stacked: the owner's decision of
#: 2026-11-23 on portrait windows).
_DRAWER_SIZES = ((1850, 960), (1366, 768), (1280, 720), (1280, 640), (1080, 1920), (1440, 2560))


#: The windows the configured walk opens the Load drawer at with a row chosen (its Model Facts
#: beside the list), last, so the drawer's other stops see no choice: the owner's and the floor.
_PICKED_SIZES = ((1850, 960), (1280, 720))
#: Models with a row chosen (its details beside the list; the sweep's L7 check, C2: no rule had
#: measured it, and its title broke inside the date at 1550, 1366 and 1280): the row stays chosen
#: (no closer), so these stops come last, at the owner's windows, a laptop and the floor.
_MODELS_PICK = {"click": "#shep-models-research-rows tr[data-key]:not([hidden])",
                "shown": "#shep-mp-detail h2[data-key]"}
_MODELS_PICK_SIZES = ((1850, 960), (1550, 830), (1366, 768), (1280, 720))


def _layout_walk_stops(configured: bool):
    """**A state's layout walk**: every page at `browser.LAYOUT_SIZES` (`layout_stops`), then
    its drawers open at `_DRAWER_SIZES` (the Load drawer in every state; Continue and import
    where `configured`), each stop's layout rules recorded, no focus walk. Configured, the
    Load drawer is opened last with a row chosen (`_CHANGE_DRAWER`, at `_PICKED_SIZES`): its
    chosen model's facts start on the drawer's edge (they sat 13 px in, in boxes of their own,
    at 390 x 844)."""
    from tests.fixtures.browser import LAYOUT_SIZES, UI_PAGES, layout_stops

    drawers = [("clinical", _LOAD_DRAWER)] + ([("training", _CONTINUE_DRAWER),
                                              ("datasets", _EVAL_VIEW), ("datasets", _IMPORT_FORM)]
                                             if configured else [])
    picked = ([{"size": [w, h], "page": "clinical", "open": _CHANGE_DRAWER, "focus": False}
               for w, h in _PICKED_SIZES] + [{"size": [w, h], "page": "models", "open": _MODELS_PICK,
                                              "focus": False} for w, h in _MODELS_PICK_SIZES]
              if configured else [])
    return layout_stops(UI_PAGES, LAYOUT_SIZES) + [
        {"size": [w, h], "page": page, "open": drawer, "focus": False}
        for w, h in _DRAWER_SIZES for page, drawer in drawers] + picked

#: A static page for the shared focus walk itself (`browser.LOOK_JS`'s
#: `focusWalk`): two buttons that draw a 3 px ring on keyboard focus, with no
#: transition, the first the walk's first Tab press lands on, and one that
#: draws no cue; the walk run after that one Tab press, as `UI_WALK_JS` runs it.
_FOCUS_WALK_PAGE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const LOOK_JS = __LOOK_JS__;
(async () => {
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  await page.setContent(`<!doctype html><html><head><style>
    body { background: #fff; }
    button { outline: none; border: 1px solid #767676; background: #fff; width: 120px; height: 32px; }
    button.ring:focus-visible { outline: 3px solid rgb(67, 74, 88); }
  </style></head><body><button class="ring" id="first">First</button>
    <button class="ring" id="second">Second</button><button id="bare">No cue</button></body></html>`);
  await page.addScriptTag({ content: LOOK_JS });
  await page.keyboard.press('Tab');
  const tabbed = await page.evaluate(() => document.activeElement.id);
  const seen = await page.evaluate(() => window.__shepLook.focusWalk(null));
  const after = await page.evaluate(() => document.activeElement === document.body);
  console.log(JSON.stringify({ tabbed, seen, after }));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_focus_walk_reads_a_controls_cue_from_it_unfocused(tmp_path):
    """The T06 review: the shared walk presses Tab once and then walks every
    control, reading each one's look before focusing it; the control that Tab
    had focused (Training's Continue drawer's Close, its first control) was
    read while focused, so its 3 px ring changed nothing and read "none"
    (`ui_problems`: "focus cue under 3:1: #shep-train-drawer-close "Close"
    none"), failing the check on a cue the page draws. Each control's cue is
    what its focus changes from it unfocused: the first ring measures as the
    second does, and a control with no cue still reads "none"."""
    from tests.fixtures.browser import LOOK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    seen = run_node(_FOCUS_WALK_PAGE_JS.replace("__LOOK_JS__", json.dumps(LOOK_JS)), tmp_path,
                    timeout=120)
    assert seen["tabbed"] == "first", seen
    assert seen["seen"]["n"] == 3 and seen["seen"]["covered"] == [], seen
    assert seen["seen"]["cues"] == ['#bare "No cue" none'], seen
    assert seen["after"], seen                     # focus left as the walk found the page


def _walk_stops():
    from tests.fixtures.browser import UI_PAGES

    stops = [{"size": [w, h], "page": page, "check": checked}
             for page in UI_PAGES for w, h, checked in _WALK_SIZES]
    for stop in stops[len(_WALK_SIZES) - 1::len(_WALK_SIZES)]:
        stop["options"] = True                   # each page's selects, once, at its last stop
    # The Diagnosis load drawer open, its head a field row (D03): side by side
    # from 1280 px its workspace select was squeezed to 26 px, its label cut
    # to "W" (the T04 review); and in a short window and at the floor; and at
    # the owner's window, its list and details side by side (UI-07).
    stops += [{"size": [w, h], "page": "clinical", "open": _CHANGE_DRAWER}
              for w, h in ((1850, 960), (1280, 900), (1366, 768), (1280, 720))]
    # Training's Continue drawer open, at the owner's window (step 3 in view
    # without scrolling: NEW-training-finetune-2) and stacked (no wider than tall).
    stops += [{"size": [w, h], "page": "training", "open": _CONTINUE_DRAWER}
              for w, h in ((1850, 960), (1440, 1600))]
    # A page opened at a size, not only resized to it: at 1280 x 900 Datasets
    # (its own minimum is wider) between two pages that fit.
    stops += [{"size": [1280, 900], "page": page, "check": False}
              for page in ("training", "datasets", "finetune")]
    return stops


@pytest.fixture(scope="module")
def ui_world(tmp_path_factory, _suite_gpu_lock):
    """The configured service, once for this module: in a process of its own
    (`served_page.served_service`, mode M1, an operator) on the demo
    workspace with a base and a disease child trained on it where the server
    lists them (`trained_children.train_children`, 1 epoch each on the CPU),
    the disease child served (the Diagnosis card as an operator sees it).
    Yields its page and its folder; the walks of this state (`ui_walk`,
    `ui_walk_configured`) share it."""
    from tests.fixtures.browser import node_with_playwright
    from tests.fixtures.registered_cohort import write_demo_workspace
    from tests.fixtures.served_page import served_service
    from tests.fixtures.trained_children import train_children

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    root = tmp_path_factory.mktemp("ui-walk")
    demo = write_demo_workspace(root / "workspaces" / "demo")
    served = train_children(demo, ("disease",))["disease"]
    (root / "registry").mkdir()
    settings = {"SHEPHERD_WORKSPACES_ROOT": str(root / "workspaces"),
                "SHEPHERD_REGISTRY": str(root / "registry"), "SHEPHERD_DEPLOYMENT_MODE": "M1",
                "SHEPHERD_DEVICE": "cpu", "SHEPHERD_KG_PATH": str(demo / "kg.json"),
                "SHEPHERD_CHECKPOINT_PATH": str(served), "SHEPHERD_DATA_DIR": str(demo)}
    with served_service(root / "service", settings) as page:
        yield {"page": page, "root": root}


@pytest.fixture(scope="module")
def ui_walk(ui_world):
    """The shared UI measurement walk on the configured service (`ui_world`):
    one browser through `_walk_stops` (`browser.walk_ui`), the layout facts at
    every stop, the shared check and a screenshot at the checked ones (under
    the module's ``ui-walk*/shots``)."""
    from tests.fixtures.browser import walk_ui

    root = ui_world["root"]
    (root / "shots").mkdir()
    return walk_ui(ui_world["page"], root, _walk_stops(), extra_js=_LAYOUT_FACTS_JS,
                   shots=root / "shots", state="configured")


@pytest.fixture(scope="module")
def ui_walk_configured(ui_world):
    """**The configured walk at the layout sizes** (the sweep's integration, its
    decision 4): every page of the configured service (`ui_world`) at
    `browser.LAYOUT_SIZES` and its drawers open (`_layout_walk_stops`), the
    layout rules recorded at each stop (no focus walk), screenshots under the
    module's ``ui-walk*/layout/shots``."""
    from tests.fixtures.browser import walk_ui

    root = ui_world["root"] / "layout"
    (root / "shots").mkdir(parents=True)
    return walk_ui(ui_world["page"], root, _layout_walk_stops(True), shots=root / "shots", state="configured")


@pytest.fixture(scope="module")
def ui_walk_read_only(ui_world):
    """**The read-only walk at the layout sizes** (the sweep's L7 check, C5: the read-only
    viewer was in no layout walk, and the walk's own rules found 13 findings there): every
    page of the configured service (`ui_world`) at `browser.LAYOUT_SIZES` as a request D8
    refuses sees it (`browser.READ_ONLY_HEADERS`: a forwarded request), the layout rules
    recorded at each stop, no drawer (Load is an operator control), screenshots under the
    module's ``ui-walk*/read-only/shots``."""
    from tests.fixtures.browser import LAYOUT_SIZES, READ_ONLY_HEADERS, UI_PAGES, layout_stops, walk_ui

    root = ui_world["root"] / "read-only"
    (root / "shots").mkdir(parents=True)
    return walk_ui(ui_world["page"], root, layout_stops(UI_PAGES, LAYOUT_SIZES), shots=root / "shots",
                   headers=READ_ONLY_HEADERS, state="read_only")


#: **Where a model tree's own scroll left its located row, and what its sticky header covers**
#: (each tree drawn whose header sticks to a region that scrolls down; the review of the LR fix,
#: 2026-12-09): each control of a row behind the header; how much of the located row (the list's
#: ``data-locate``, D04) lies out of the region's view between the header's edge and the region's
#: foot; each line of a row's words the header's edge cuts. The same read at every scroll position
#: the region has that shows some of the located row (put back after), so a test can tell the
#: page's position from the best one the region allows.
_TREE_HEAD_JS = r"""() => [...document.querySelectorAll('table.shep-mtree')].filter((t) => t.getClientRects().length)
  .map((t) => {
    let reg = null;
    for (let a = t.parentElement; a && a !== document.body; a = a.parentElement) {
      const cs = getComputedStyle(a);
      if (/^(visible|clip)$/.test(cs.overflowX) && /^(visible|clip)$/.test(cs.overflowY)) { continue; }
      reg = /(auto|scroll)/.test(cs.overflowY) ? a : null;
      break;
    }
    const th = t.tHead && t.tHead.querySelector('th'), ts = th && getComputedStyle(th);
    const wrap = t.closest('[data-locate]'), key = wrap && wrap.getAttribute('data-locate');
    const row = key && [...t.querySelectorAll('tr[data-key]')].find((r) => r.getAttribute('data-key') === key);
    const max = reg ? reg.scrollHeight - reg.clientHeight : 0;
    if (!reg || max <= 0 || !ts || ts.position !== 'sticky' || !row || !row.getClientRects().length) {
      return { key, scrolls: false };
    }
    const top = reg.getBoundingClientRect().top + reg.clientTop, foot = top + reg.clientHeight;
    const edge = top + (parseFloat(ts.top) || 0) + th.getBoundingClientRect().height;
    const words = (e) => e.textContent.replace(/\s+/g, ' ').trim().slice(0, 40);
    const read = () => {
      const b = row.getBoundingClientRect(), under = [];
      for (const tr of t.querySelectorAll(':scope > tbody > tr')) {
        const r = tr.getBoundingClientRect();
        if (!r.height || r.bottom <= top || r.top >= edge) { continue; }
        for (const c of tr.querySelectorAll('button, a[href], input, select, textarea, summary')) {
          const q = c.getBoundingClientRect();
          if (q.height && q.bottom > top + 0.5 && q.top < edge - 0.5) { under.push(`${c.className} "${c.getAttribute('aria-label') || words(c)}"`); }
        }
      }
      const shown = Math.max(0, Math.min(b.bottom, foot) - Math.max(b.top, edge));
      return { hidden: Math.round(Math.max(0, b.height - shown - 0.5)), shown: Math.round(shown), under };
    };
    const at = reg.scrollTop, here = read();
    const cost = (m) => [m.under.length, m.hidden];
    const less = (x, y) => { const i = x.findIndex((v, k) => v !== y[k]); return i >= 0 && x[i] < y[i]; };
    let best = null;
    for (let p = 0; p <= max; p++) {
      reg.scrollTop = p;
      const m = read(), c = cost(m);
      if (m.shown > 0 && (!best || less(c, best.cost))) { best = { at: p, cost: c }; }
    }
    reg.scrollTop = at;
    const rows = [...t.querySelectorAll('tr[data-key]')].filter((r) => r.getClientRects().length);
    return { key, scrolls: true, chosen: row.classList.contains('shep-on'), last: row === rows[rows.length - 1],
             at, max, ...here, cost: cost(here), best };
  })"""


def test_nothing_sticky_covers_a_model_trees_control_where_the_page_leaves_it(ui_world, tmp_path):
    """**Checkpoint A's full run, the configured walk, and the fix's review** (2026-12-09): at
    1280 x 720 Diagnosis' Change model drawer opened with its tree scrolled by the list's own
    `locate`, the model in use brought up to the region's foot room and its run's row, its name
    and fold toggle, behind the tree's sticky header ("words "Model" (th) drawn over
    button.shep-fold"). The first fix took the scroll back to the run row's top, and the model in
    use left the region's view: the list is drawn before the drawer's region takes its height
    (taller at 1280 x 640 and 1366 x 620), and the row was placed once. The shared tree draws
    Models' list too. At the walk's drawer stops (1280 x 720 and 1280 x 640, and a row chosen as a
    reader clicks it), a short window, Models with the walk's row chosen and, in a window short
    enough to cut Models' last row at its region's foot, that row chosen by a reader's click on its
    part in view (the tree then scrolls to show it): in every tree whose region
    scrolls, no position the region has covers fewer controls with the header, nor then shows
    more of the located row (whole wherever a position keeps it whole with no control covered);
    some of the located row is in view; at a stop where a position covers no control, the walk's
    overlap rule finds nothing. A line of words the header's edge cuts is an ordinary scroll's
    and no cost (checkpoint A's answers, Codex's point (ii), 2026-12-09: the page no longer moves
    the region so that no line is cut)."""
    from tests.fixtures.browser import layout_problems, walk_ui

    foot_pick = {"click": "#shep-models-research-search-lbl", "shown": "#shep-models-research-search",
                 "pick": "#shep-models-research-rows tr[data-key]:not([hidden]) >> nth=-1",
                 "picked": "#shep-mp-detail h2[data-key]"}
    stops = [s for s in _layout_walk_stops(True) if s.get("open") and s["page"] in ("clinical", "models")
             and list(s["size"]) in ([1280, 720], [1280, 640])]
    stops += [{"size": [1366, 620], "page": "clinical", "open": _LOAD_DRAWER, "focus": False},
              {"size": [1280, 580], "page": "models", "open": foot_pick, "focus": False}]
    seen = walk_ui(ui_world["page"], tmp_path, stops, extra_js=_TREE_HEAD_JS, state="configured")
    placed = {s["page"] for s in seen for tree in s["extra"] if tree["scrolls"]}
    assert placed == {"clinical", "models"}, [(s["size"], s["page"], s["extra"]) for s in seen]
    for s in seen:
        where = (s["size"], s["page"], s.get("open"), s.get("picked"))
        for tree in s["extra"]:
            if tree["scrolls"]:
                assert tree["cost"] == tree["best"]["cost"], (where, tree)
                assert tree["shown"] > 0, (where, tree)
        if s.get("open") == foot_pick["shown"]:
            assert any(t["scrolls"] and t["chosen"] and t["last"] for t in s["extra"]), (where, s["extra"])
        if all(t["best"]["cost"][0] == 0 for t in s["extra"] if t["scrolls"]):
            assert layout_problems([s], ("overlap",)) == [], where


def test_one_layout_decision_at_every_size_and_back(ui_walk):
    """D02 (FL-UI-02, PTR-LAYOUT in part) in a real browser (Node and
    Playwright, skipped without), the service on the demo workspace, for an
    operator, every page through the walk's windows and back (the shared
    walk, `ui_walk`), all at or above the display floor (`style.FLOOR_WIDTH`
    x `FLOOR_HEIGHT`, the owner's decision of 2026-11-23) but one:

    - no wider than tall (1440 x 1600): every page stacked, its panels one
      under the other;
    - wider (R-ARR, the owner's D11 of 2026-11-24): side by side exactly when
      the window is at least the display floor's width and the page's panels
      fit by their own minimum widths, else stacked; a short window (under
      ``style.SHORT_BELOW``) only denser, ``data-shep-short``; side by side,
      the panels on one line and none narrower than its minimum, and the page
      itself never scrolls;
    - never a horizontal page scroll;
    - under the floor's height (1280 x 640; LR-S O3, O5, LR2g): drawn at its
      own size, side by side and short as the floor (1280 x 720) is, and the
      page itself never scrolls (each area's region takes what is left);
    - back at 1850 x 960, the same as the first time; there the Training run
      bar is one row (R-38).
    Nothing covering a focused control, at every size, is the shared check's
    (`test_every_page_at_every_size_passes_the_ui_measurement_check`)."""
    from tests.fixtures.browser import floor_size

    fw, fh = floor_size()
    floors = {s["page"]: s["extra"] for s in ui_walk if s["size"] == f"{fw}x{fh}" and not s.get("open")}
    for s in ui_walk:
        where, facts = (s["size"], s["page"]), s["extra"]
        w, h = (int(n) for n in s["size"].split("x"))
        assert facts["short"] == (h < 900), (where, facts)
        want = "side" if w > h and w >= fw and facts["need"] <= facts["width"] + 0.5 else "stack"
        assert facts["layout"] == want, (where, facts)
        if h < fh and w >= fw:
            floor = floors[s["page"]]
            assert (facts["layout"], facts["short"]) == (floor["layout"], floor["short"]), (where, facts, floor)
        assert facts["overX"] == 0, (where, facts)
        if want == "side":
            assert facts["need"] <= facts["width"] + 0.5, (where, facts)
            assert len(set(facts["tops"])) <= 1 and facts["narrowest"] >= -0.5, (where, facts)
            assert facts["overY"] <= 0, (where, facts)
        elif len(facts["tops"]) > 1:
            assert facts["tops"] == sorted(facts["tops"]) and len(set(facts["tops"])) == len(facts["tops"]), (where, facts)
    wide = [s for s in ui_walk if s["size"] == "1850x960" and not s.get("open")]
    # The layout's facts, not a page's own (`drawer`, `finetune`: their test's).
    layout = lambda facts: {k: v for k, v in facts.items() if k not in ("drawer", "finetune")}  # noqa: E731
    for page in {s["page"] for s in wide}:
        first, *_, last = [layout(s["extra"]) for s in wide if s["page"] == page]
        assert first == last, (page, first, last)
    # Opened at a size, not only resized to it: each page decided by its own panels as drawn.
    assert [s["page"] for s in ui_walk[-3:]] == ["training", "datasets", "finetune"]
    for s in ui_walk[-3:]:
        facts = s["extra"]
        assert facts["layout"] == ("stack" if facts["need"] > facts["width"] + 0.5 else "side"), s
    # R-38: at the owner's window the Training run bar is one row (it was two, 119 px): every
    # item drawn (Dataset, its chip, Run name, Start, Continue…, the pill) on one line.
    (training, *_) = [s for s in wide if s["page"] == "training"]
    assert training["extra"]["runbar"]["items"] >= 5 and training["extra"]["runbar"]["oneLine"], training


def test_every_page_at_every_size_passes_the_ui_measurement_check(ui_walk):
    """D08 (INT-AUDIT): the shared UI measurement check (`browser.check`,
    `browser.focusWalk`, `browser.ui_problems`) on every page at every
    representative window (`browser.UI_SIZES`, at or above the display
    floor: 1850 x 960, 1280 x 900, 1920 x 720, a 1366 x 768 laptop,
    1440 x 1600, the floor's 1280 x 720; and 1536 x 760), and with the
    Diagnosis load drawer open at 1850 x 960, 1280 x 900, 1366 x 768 and
    1280 x 720, a
    row of it chosen (its focus walk inside the drawer), the service on the
    demo workspace for an operator (`ui_walk`):

    - no horizontal page scroll; one scroll region per area (none inside
      another, the page included; never two in one panel, or in one area a
      page marks in it: the drawer's list and its details, each its own);
    - every control drawn, focused as a keyboard focuses it, in view with
      nothing over it (another control's own overlay, a help bubble or an
      open list it leaves behind, aside), its focus cue at 3:1;
    - no text under 14 px, only the type scale's sizes and weights, nothing
      upper case; every enabled field's border at 3:1; one field-label style
      per page, and no label cut by its own field;
    - on a research page the stage hint in its page's words (`STAGE_HINTS`),
      inside the research pages' row, over no tab, not cut, outside the
      tablist, at 14 px or more and nothing a control would be (the
      stage-hint package, N2, N5, N6); on Diagnosis and Settings none;
    - no choice or select option with more than one " · ".
    Since LR1a the type scale's sizes and weights, upper case, the label styles and an option's
    separators are copy review (LR-S O1): written to the review report, never failing; the 14 px
    floor, the contrasts, the cut label and the rest above stay the gate's.
    It failed before T04's measure part on the browser's own focus ring (the
    accent buttons' a faint grey) on every page and on Diagnosis' Top-K and
    Explanations ⓘ, which their own bubble covered (since the Options grid,
    b405973); on c1e57c6 it also fails on the captions on the tabs' line, the
    type scale and the field borders. On eafa8a2 it fails on the drawer's
    Workspace label (its select squeezed to 26 px at 1280 x 900, 71 px at
    390 x 844), on Models' list scrolling around its rows' own region
    (1366 x 620, 1280 x 600) and on Training's focused plot with its centre
    under the resources line (1280 x 600)."""
    from tests.fixtures.browser import UI_PAGES, UI_SIZES, ui_problems

    checked = [s for s in ui_walk if "check" in s]
    assert {(s["page"], s["size"]) for s in checked} >= {
        (page, f"{w}x{h}") for page in UI_PAGES for w, h in UI_SIZES}
    assert ui_problems(ui_walk) == []
    # What the check looked at, so that an empty list means something.
    for s in checked:
        assert s["focus"]["n"] >= (5 if s.get("open") else 10), (s["page"], s["size"], s["focus"])
        research = s["page"] not in ("clinical", "settings")
        assert (s["check"]["stage"] is not None) == research, (s["page"], s["size"])
    options = {s["page"]: s["options"] for s in ui_walk if "options" in s}
    assert all(options[page] for page in ("training", "finetune", "test", "models", "settings")), options
    drawer = [s for s in checked if s.get("open") == "#shep-dx-change"]
    assert {s["size"] for s in drawer} == {"1850x960", "1280x900", "1366x768", "1280x720"}
    for s in drawer:                                  # its head's select measured
        assert "Workspace" in {label["text"] for label in s["check"]["labels"]}, s
    labels = {s["page"]: {label["text"] for label in s["check"]["labels"]}
              for s in checked if s["size"] == "1850x960" and not s.get("open")}
    assert labels["clinical"] >= {"Model in use", "Options", "HPO terms"}
    assert labels["training"] >= {"Dataset", "Run name", "Epochs"}


def test_the_continue_drawer_and_the_fine_tune_form_fit_the_owners_window(ui_walk):
    """The shared walk's facts (`_LAYOUT_FACTS_JS`) for Training's Continue
    drawer, opened at 1850 x 960 and stacked at 1440 x 1600, and Fine-tune's
    form with nothing expanded at 1850 x 960:

    - R-49: with the drawer open the run bar draws none of its actions
      (Start, Continue…, Stop) and says no reason (it kept a disabled Start
      beside "Start disabled: close Continue… to start a new run."); the
      drawer has one closer (its × and its footer's Cancel did the same);
    - NEW-training-finetune-2: at 1850 x 960 step 3's Check checkpoint and
      its prompt are inside the drawer's body as it opens (its row was cut
      at the body's bottom edge, the prompt under it, while the start was
      enabled);
    - B27-1 and NEW-training-finetune-5: Fine-tune's form leaves nothing to
      scroll, and its Device, Run name and "More settings" header are inside
      its body, above the footer row (the body scrolled 183 px; Device and
      Run name at 925-1017 under a body ending at 846, the header cut);
    - NEW-training-finetune-7: with no Fine-tune job its Stop is not drawn
      (a disabled Stop with no reason)."""
    opened = {s["size"]: s["extra"]["drawer"] for s in ui_walk
              if s.get("open") == "#shep-train-drawer"}
    assert set(opened) == {"1850x960", "1440x1600"}
    for size, drawer in opened.items():
        assert drawer["actions"] == [] and drawer["reason"] == "", (size, drawer)
        assert drawer["closers"] == 1, (size, drawer)
    wide = opened["1850x960"]
    top, bottom = wide["body"]
    for part in ("check", "prompt"):
        assert wide[part] and top <= wide[part][0] and wide[part][1] <= bottom, (part, wide)
    forms = [s["extra"]["finetune"] for s in ui_walk
             if s["page"] == "finetune" and s["size"] == "1850x960"]
    assert forms
    for form in forms:
        assert form["scroll"] <= 0, form
        for part in ("device", "runName", "more"):
            assert form[part] and form[part][1] <= form["bottom"] <= form["footer"], (part, form)
        assert form["stop"] is None, form


# --------------------------------------------------------------------------- PTR-LAYOUT and INT-AUDIT (T06-D)
#: Pages whose one fingerprint is said twice on purpose, with the reason, in
#: the shared walk's repeat count (`browser.repeat_problems`): Datasets'
#: selected workspace (its table row and its details beside it: B51-h,
#: recorded, not changed here); Models' model in use (its row and the Load
#: box's "in use for diagnosis" line, the page the shared model list's lane
#: changes). Every other screen says each fingerprint once.
_SAID_TWICE = {"datasets": 2, "models": 2}

#: Diagnosis' largest Top-K (20) on the long-named workspace
#: (`registered_cohort.write_long_named_workspace`: 25 diseases, 20 of them
#: with names of 120 to 190 characters).
_LONG_DIAGNOSIS = {"hpo": "HP:0001250\nHP:0001263", "top_k": 20, "rows": 20}

#: What the acceptance walk reads at each stop besides the shared check: the
#: header's first chip (D8's), the layout decision, Diagnosis' results as
#: drawn (whether the table has a box, its rows, those with a long name, and
#: its width against its box's), the card's Change model… as drawn (its
#: words, whether it is disabled, and the reason beside it if one is drawn),
#: and whether the card is folded (`style.FOLDED_ATTR`, OPS-FIX-N1).
#: Every text is read by the walk's `words` (`browser.LOOK_JS`), never Gradio's
#: status tracker (V-24).
_ACCEPTANCE_FACTS_JS = r"""() => {
  const { words } = window.__shepLook;
  const chip = document.querySelector('#shep-chips .shep-chip');
  const table = document.querySelector('#shep-dx-results-body table');
  const rows = table ? [...table.querySelectorAll('tbody tr[data-key]')] : [];
  const change = document.querySelector('#shep-dx-change-btn');
  const why = document.querySelector('#shep-dx-change-why');
  const card = document.querySelector('#shep-dx-card');
  const drawn = (e) => !!e && e.getClientRects().length > 0;
  return { chip: chip ? words(chip) : null,
           layout: document.documentElement.getAttribute('data-shep-layout'),
           shown: drawn(table),
           rows: rows.length, long: rows.filter((r) => /, type \d+/.test(words(r))).length,
           table: table ? [table.scrollWidth, table.parentElement.clientWidth] : null,
           change: drawn(change) ? { text: words(change), off: change.disabled,
                                     why: drawn(why) ? words(why) : '' } : null,
           folded: drawn(card) && card.hasAttribute('__FOLDED__') };
}""".replace("__FOLDED__", shell.FOLDED_ATTR)


def _acceptance_stops():
    """Every page at PLAN_TEST_RESULTS §6's sizes the representative windows
    leave out (`browser.PTR_SIZES`), then Diagnosis answered with its largest
    Top-K at the owner's window, the acceptance sizes, a laptop, the display
    floor and a tall window, stacked (the diagnosis asked at the first of
    them)."""
    from tests.fixtures.browser import PTR_SIZES, UI_PAGES

    stops = [{"size": [w, h], "page": page} for page in UI_PAGES for w, h in PTR_SIZES]
    answered = [{"size": [w, h], "page": "clinical", "tag": "results"}
                for w, h in ((1850, 960), *PTR_SIZES, (1366, 768), (1280, 720), (1440, 1600))]
    answered[0]["diagnose"] = _LONG_DIAGNOSIS
    return stops + answered


#: The read-only viewer's windows: on a high-DPI screen (2 device pixels per
#: CSS pixel) the owner's window and the acceptance sizes a high-DPI screen
#: gives at or above the display floor (a 3840 x 2160 one at 200 % is
#: 1920 x 1080); at 1 the two largest, whose screens are their CSS size.
_READ_ONLY_HIGH_DPI = ((1850, 960), (1920, 1080), (1280, 720), (1440, 900), (1707, 870))
_READ_ONLY_LARGE = ((2560, 1600), (3840, 2160))


def _read_only_stops(sizes):
    """Every page, for a viewer D8 refuses, at `sizes`; then Diagnosis
    answered with its largest Top-K on the long names at each of them (the
    diagnosis asked at the first): the diagnose route asks for no operator,
    and such a viewer's Diagnosis is drawn apart (Change model locked, its
    reason beside it)."""
    from tests.fixtures.browser import UI_PAGES

    stops = [{"size": [w, h], "page": page, "tag": "readonly"} for page in UI_PAGES for w, h in sizes]
    answered = [{"size": [w, h], "page": "clinical", "tag": "results"} for w, h in sizes]
    answered[0]["diagnose"] = _LONG_DIAGNOSIS
    return stops + answered


def _answered_problems(answered, *, refused=False):
    """What is wrong with Diagnosis' answered stops (`_ACCEPTANCE_FACTS_JS`):
    each draws the results table with the 20 results, 16 or more with a long
    name, and side by side the table is no wider than its box. Change model…
    is drawn by the gated-button rule: for a viewer D8 refuses (`refused`),
    disabled with the lock and "Operator controls only: …" beside it; for an
    operator, usable, with no lock and no reason."""
    from src.webui.components.chips import LOCK, OPERATOR_ONLY

    problems = []
    for s in answered:
        facts = s["extra"]
        if not facts["shown"] or facts["rows"] != 20 or facts["long"] < 16:
            problems.append((s["size"], "rows", facts))
        if facts["layout"] == "side" and facts["table"][0] > facts["table"][1] + 1:
            problems.append((s["size"], "table wider than its box", facts))
        change = facts["change"] or {}
        # The reason is the shared reason line: its lock in a column of its own, so the words
        # read as a line after it (the sweep's L7 check, C5); compared as words.
        locked = (change.get("off") is True and change.get("text", "").startswith(LOCK)
                  and " ".join(change.get("why", "").split()).startswith(f"{LOCK} {OPERATOR_ONLY}"))
        unlocked = (change.get("off") is False and not change.get("text", LOCK).startswith(LOCK)
                    and change.get("why") == "")
        if not (locked if refused else unlocked):
            problems.append((s["size"], "Change model", change))
    return problems


@pytest.fixture(scope="module")
def acceptance_walk(tmp_path_factory, _suite_gpu_lock):
    """PLAN_TEST_RESULTS §6's layout acceptance, the parts the shared walk
    (`ui_walk`) leaves out (PTR-LAYOUT, INT-AUDIT), on the same check: the
    service (mode M1) on the long-named workspace, a base and its disease
    child trained on it and the child served; one browser as an operator
    through `_acceptance_stops` (Diagnosis answered with 20 long-named
    candidates), and one as a read-only viewer, every request forwarded
    (`browser.READ_ONLY_HEADERS`: D8 refuses it, the page as such a viewer
    sees it), through `_read_only_stops` (every page, then Diagnosis answered
    with the same 20 long-named candidates) at `_READ_ONLY_HIGH_DPI` on a
    high-DPI screen (2 device pixels per CSS pixel) and at `_READ_ONLY_LARGE`.
    Screenshots only when ``SHEPHERD_UI_SHOTS`` names a folder (its ``shots``
    and ``shots-read-only``): they are evidence for a person, no assertion
    reads them, and a 3840 x 2160 page's capture beside the full suite's
    other browsers has crashed Chromium's renderer mid-walk."""
    import os

    from tests.fixtures.browser import READ_ONLY_HEADERS, node_with_playwright, walk_ui
    from tests.fixtures.registered_cohort import write_long_named_workspace
    from tests.fixtures.served_page import served_service
    from tests.fixtures.trained_children import train_children

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    root = tmp_path_factory.mktemp("acceptance-walk")
    demo = write_long_named_workspace(root / "workspaces" / "demo")
    served = train_children(demo, ("disease",))["disease"]
    for name in ("registry", "operator", "read-only", "read-only-large"):
        (root / name).mkdir()
    keep = os.environ.get("SHEPHERD_UI_SHOTS")
    shots = Path(keep) / "shots" if keep else None
    shots_read_only = Path(keep) / "shots-read-only" if keep else None
    for folder in (shots, shots_read_only):
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)
    settings = {"SHEPHERD_WORKSPACES_ROOT": str(root / "workspaces"),
                "SHEPHERD_REGISTRY": str(root / "registry"), "SHEPHERD_DEPLOYMENT_MODE": "M1",
                "SHEPHERD_DEVICE": "cpu", "SHEPHERD_KG_PATH": str(demo / "kg.json"),
                "SHEPHERD_CHECKPOINT_PATH": str(served), "SHEPHERD_DATA_DIR": str(demo)}
    with served_service(root / "service", settings) as page:
        operator = walk_ui(page, root / "operator", _acceptance_stops(),
                           extra_js=_ACCEPTANCE_FACTS_JS, shots=shots)
        read_only = walk_ui(page, root / "read-only", _read_only_stops(_READ_ONLY_HIGH_DPI),
                            extra_js=_ACCEPTANCE_FACTS_JS, shots=shots_read_only,
                            headers=READ_ONLY_HEADERS, device_scale=2)
        read_only += walk_ui(page, root / "read-only-large", _read_only_stops(_READ_ONLY_LARGE),
                             extra_js=_ACCEPTANCE_FACTS_JS, shots=shots_read_only,
                             headers=READ_ONLY_HEADERS)
    return {"operator": operator, "read_only": read_only}


def test_the_acceptance_sizes_and_twenty_long_named_results_pass_the_ui_measurement_check(
        acceptance_walk):
    """PTR-LAYOUT: every page at 1440 x 900, 1707 x 870, 1920 x 1080,
    2560 x 1600 and 3840 x 2160 (the acceptance sizes at or above the
    display floor; 1080 x 1920 and 960 x 540 are below it, drawn as at the
    floor), and Diagnosis with its largest Top-K answered (20 candidates, 16
    of them with a long name) at those, at 1850 x 960, 1366 x 768, the
    floor's 1280 x 720 and 1440 x 1600 (stacked), pass the shared check (`browser.ui_problems`: no sideways page scroll, one
    scroll region per area, every control focused in view with nothing over
    it, the type scale, borders and focus cues). Side by side the results
    table is no wider than its box: a long name's 46-character token widened
    it to 723 px in a 562 px box at 1440 x 900 (699 at 1707 x 870, 520 at
    1366 x 620), Phenotypes and Evidence out of view in its sideways scroll,
    whose bar was under the twentieth row; stacked, a table wider than its
    panel scrolls sideways in its own box (the layout rule). Change model…
    is usable, with no lock and no reason (a read-only viewer's is locked:
    `test_a_read_only_viewers_walk_passes_the_ui_measurement_check`)."""
    from tests.fixtures.browser import PTR_SIZES, UI_PAGES, ui_problems

    seen = acceptance_walk["operator"]
    assert {(s["page"], s["size"]) for s in seen if "check" in s} >= {
        (page, f"{w}x{h}") for page in UI_PAGES for w, h in PTR_SIZES}
    assert ui_problems(seen) == []
    answered = [s for s in seen if s.get("tag") == "results"]
    assert len(answered) == 4 + len(PTR_SIZES)
    assert _answered_problems(answered) == []


def test_a_read_only_viewers_walk_passes_the_ui_measurement_check(acceptance_walk):
    """INT-AUDIT and PTR-LAYOUT: the shared walk as a viewer D8 refuses
    (every request forwarded by a proxy, on a service in mode M1): every page
    at the owner's window and every acceptance size at or above the display
    floor, the smaller on a high-DPI screen, passes the shared check, the D8 chip says
    read-only and why, and the walk focused the controls such a viewer can
    use (the disabled ones are not focusable). Diagnosis answered with 20
    long-named results passes it too at each of those sizes, its results
    table no wider than its box side by side, Change model… locked with its
    reason beside it: such a viewer can diagnose (the diagnose route asks for
    no operator), and their page differs from an operator's by that lock."""
    from tests.fixtures.browser import UI_PAGES, ui_problems

    seen = acceptance_walk["read_only"]
    sizes = (*_READ_ONLY_HIGH_DPI, *_READ_ONLY_LARGE)
    assert {(s["page"], s["size"]) for s in seen if "check" in s} == {
        (page, f"{w}x{h}") for page in UI_PAGES for w, h in sizes}
    assert ui_problems(seen) == []
    for s in seen:
        assert s["extra"]["chip"].startswith("Read-only: forwarded by a proxy"), (s["page"], s["extra"])
        assert s["focus"]["n"] >= 3, (s["page"], s["size"], s["focus"])
    answered = [s for s in seen if s.get("tag") == "results"]
    assert sorted(s["size"] for s in answered) == sorted(f"{w}x{h}" for w, h in sizes)
    assert _answered_problems(answered, refused=True) == []


#: The acceptance walk's reader (`_ACCEPTANCE_FACTS_JS`) on Diagnosis while the
#: card's poll is in flight (V-24), for an operator and then a read-only viewer
#: (`browser.READ_ONLY_HEADERS`), at 1280 x 720: the page served and its card
#: read, then every request a ``queue=False`` listener sends (the card's 5 s
#: poll) held until the page has been read, and the page read once Gradio's
#: status tracker in Change model's reason block shows its timer: the reader's
#: facts, the block's whole ``innerText`` and the reason the page drew in it.
_HELD_POLL_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__, LOOK_JS = __LOOK_JS__, FACTS = __FACTS_JS__, VIEWERS = __VIEWERS__;
(async () => {
  const browser = await ENGINE.launch();
  const out = {};
  for (const [viewer, headers] of Object.entries(VIEWERS)) {
    const context = await browser.newContext({ viewport: { width: 1280, height: 720 },
                                               ...(headers ? { extraHTTPHeaders: headers } : {}) });
    const page = await context.newPage();
    await page.addInitScript(QUEUE_JS);
    await page.addInitScript(LOOK_JS);
    await page.goto(process.argv[2], { waitUntil: 'load' });
    // The card read: Change model… usable, or locked with its reason beside it.
    await page.waitForSelector('#shep-dx-change-btn:not([disabled]), #shep-dx-change-why .shep-reason',
                               { timeout: 60000 });
    await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
    let release = null;
    const released = new Promise((resolve) => { release = resolve; });
    await page.route('**/run/predict', async (route) => { await released; await route.continue().catch(() => {}); });
    await page.waitForFunction(() => {
      const tracker = document.querySelector('#shep-dx-change-why [data-testid="status-tracker"]');
      return !!tracker && /\d\.\ds/.test(tracker.textContent); }, null, { timeout: 30000 });
    const facts = await page.evaluate(FACTS);
    const block = await page.evaluate(() => {
      const why = document.getElementById('shep-dx-change-why'), own = why.querySelector('.shep-reason');
      return { text: why.innerText.trim(), own: own ? own.innerText.trim() : '' }; });
    release();
    await page.unroute('**/run/predict');
    await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
    out[viewer] = { facts, block };
    await context.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_walks_reader_never_reads_gradios_status_tracker_as_a_blocks_words(tmp_path, monkeypatch):
    """V-24: the acceptance walk once read Change model's reason as "0.2s" at
    1280 x 720. While the card's 5 s poll (``queue=False``, its progress
    hidden) is in flight, Gradio keeps its status tracker in each block the
    poll writes, hidden (opacity 0, a 0 px box) but rendered, and the
    tracker's timer is in the block's ``innerText``. With the poll held in
    flight and the timer in the reason's block (`_HELD_POLL_JS`; the panel,
    its wiring and the shell real, the served status and the card's facts
    stand-ins), the walk's reader reads the reason the page drew, by the
    walk's one ``words`` (`browser.LOOK_JS`): none for an operator, the
    lock's words alone for a read-only viewer, never the timer.

    A tracker Gradio draws is no such case (the review of 6a14d6b, R3-2): the
    reader skipped every tracker, so a shown timer or a failed event's red
    "Error" in a block read as nothing, and a check of that block passed. Read
    on a page of its own (`_DRAWN_TRACKER_JS`), a drawn tracker's words are
    read like any other: the timer beside a block's own words, the timer
    alone, and "Error". Fails on 6a14d6b ("Own words", "", "")."""
    from src.webui.app import mount_options
    from src.webui.components import diagnosis_panel as dp
    from src.webui.components.chips import LOCK, OPERATOR_ONLY
    from tests.fixtures.browser import (
        LOOK_JS,
        QUEUE_JS,
        READ_ONLY_HEADERS,
        node_with_playwright,
        run_node,
    )
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served
    from tests.unit.test_diagnosis_panel import _status_serving, _task_identity

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    status = _status_serving(_task_identity("disease_task"))
    monkeypatch.setattr(dp.card, "read_status_within", lambda *a, **k: (status, None))
    monkeypatch.setattr(dp.card, "served_facts", lambda s, *, operator, **k: {
        "key": dp.card.served_key(s), "operator": operator, "workspaces": [], "serving": None,
        "item": None, "item_problem": None, "recorded": None, "trained": None, "cohorts": None})
    with gr.Blocks() as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
        # Since BACKLOG 88 (2026-12-01) the shell's hidden listeners name no progress target
        # (`shell.no_hidden_progress_targets`), so the app keeps no such hidden tracker in a
        # block; Gradio still does for a hidden listener with targets, as every one had before.
        # The poll gets Gradio's default targets (its outputs) back, so the reader still meets
        # one (this test timed out waiting for it from `83090f9`).
        (poll,) = [fn for fn in demo.fns.values() if fn.name == "_card_poll"]
        assert poll.show_progress == "hidden" and poll.show_progress_on == []
        poll.show_progress_on = None
    script = (_HELD_POLL_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
              .replace("__LOOK_JS__", json.dumps(LOOK_JS))
              .replace("__FACTS_JS__", _ACCEPTANCE_FACTS_JS)
              .replace("__VIEWERS__", json.dumps({"operator": None, "read_only": READ_ONLY_HEADERS})))
    with served(demo, **mount_options()) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")])
    for viewer, read in seen.items():
        # Gradio's timer is in the block's innerText while the poll is held.
        assert re.search(r"\d\.\ds", read["block"]["text"]), (viewer, read)
    operator, read_only = seen["operator"], seen["read_only"]
    assert operator["block"]["own"] == "", operator
    assert operator["facts"]["change"] == {"text": "Change model…", "off": False, "why": ""}, operator
    change = read_only["facts"]["change"]
    # The shared reason line (the sweep's L7 check, C5): the lock in a column of its own, its
    # words a line after it; compared as words.
    assert " ".join(read_only["block"]["own"].split()).startswith(f"{LOCK} {OPERATOR_ONLY}"), read_only
    assert change["off"] is True and change["text"] == f"{LOCK} Change model…", read_only
    assert change["why"] == read_only["block"]["own"], read_only
    # A tracker Gradio draws is read like any other words (the review of
    # 6a14d6b, R3-2): `_DRAWN_TRACKER_JS` on a page of its own.
    with gr.Blocks() as drawn:
        own = gr.HTML("<p>Own words</p>", elem_id="shep-t-own")
        only = gr.HTML("", elem_id="shep-t-only")
        gr.Button("Go", elem_id="shep-t-go").click(
            lambda: ("<p>Own words</p>", ""), None, [own, only], show_progress="full", queue=False)
        failed = gr.HTML("", elem_id="shep-t-err")

        def fail():
            raise gr.Error("The reason could not be read")

        gr.Button("Fail", elem_id="shep-t-fail").click(fail, None, [failed], show_progress="full")
    script = (_DRAWN_TRACKER_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
              .replace("__LOOK_JS__", json.dumps(LOOK_JS)))
    with served(drawn) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")])
    for block, read in seen.items():
        # Drawn: not hidden, opaque, with a box, its words in view.
        assert read["tracker"]["hide"] is False and read["tracker"]["opacity"] == "1", (block, read)
        assert min(read["tracker"]["box"]) > 0, (block, read)
    assert re.search(r"\d\.\ds", seen["own"]["words"]) and "Own words" in seen["own"]["words"], seen
    assert re.search(r"\d\.\ds", seen["only"]["words"]), seen
    assert "Error" in seen["err"]["words"], seen


#: A drawn status tracker, read by the walk's ``words`` (the review of
#: 6a14d6b, R3-2): at 1280 x 720, a block whose own words stay beside the
#: tracker of an event in flight (``show_progress="full"``, its request held),
#: a block whose only drawn words are that tracker's timer, then a block whose
#: event failed, Gradio's red "Error" in its tracker. Each block's tracker (its
#: ``hide`` class, opacity, box) and what ``words`` reads of the block.
_DRAWN_TRACKER_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__, LOOK_JS = __LOOK_JS__;
(async () => {
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 1280, height: 720 } })).newPage();
  await page.addInitScript(QUEUE_JS);
  await page.addInitScript(LOOK_JS);
  await page.goto(process.argv[2], { waitUntil: 'load' });
  await page.waitForSelector('#shep-t-go');
  await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
  const shownWith = (ids, pattern) => page.waitForFunction(([ids, pattern]) => ids.every((id) => {
    const t = document.querySelector(`#${id} [data-testid="status-tracker"]`);
    return !!t && !t.classList.contains('hide') && getComputedStyle(t).opacity === '1'
      && new RegExp(pattern).test(t.textContent); }), [ids, pattern], { timeout: 30000 });
  const read = (id) => page.evaluate((id) => {
    const el = document.getElementById(id), t = el.querySelector('[data-testid="status-tracker"]');
    const box = t.getBoundingClientRect();
    return { words: window.__shepLook.words(el), text: el.innerText.trim(),
             tracker: { hide: t.classList.contains('hide'), opacity: getComputedStyle(t).opacity,
                        box: [Math.round(box.width), Math.round(box.height)] } };
  }, id);
  const out = {};
  let release = null;
  const released = new Promise((resolve) => { release = resolve; });
  await page.route('**/run/predict', async (route) => { await released; await route.continue().catch(() => {}); });
  await page.click('#shep-t-go');
  await shownWith(['shep-t-own', 'shep-t-only'], '\\d\\.\\ds');
  out.own = await read('shep-t-own');
  out.only = await read('shep-t-only');
  release();
  await page.unroute('**/run/predict');
  await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
  await page.click('#shep-t-fail');
  await shownWith(['shep-t-err'], 'Error');
  out.err = await read('shep-t-err');
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_each_fingerprint_is_said_once_on_a_screen(ui_walk):
    """INT-AUDIT's repeat count (the skill's §1.2 and §12, B27-5), on the
    shared walk (`ui_walk`): on every page at every size each fingerprint
    drawn is said once in the page's visible text, except where
    `_SAID_TWICE` gives the second place's reason. The Diagnosis load drawer
    is counted apart: its dataset fingerprint is said by its workspace line
    and by each row on this base (B27-5; the shared model list's lane says
    it once). Since LR1a a repeat is visual review (the PLAN's §5.2): each is
    written to the review report with its stop and screenshot, never failing
    (`repeat_problems` has no gate line)."""
    from tests.fixtures.browser import repeat_problems

    counted = [s for s in ui_walk if "repeats" in s and s.get("open") != "#shep-dx-change"]
    assert {s["page"] for s in counted if s["repeats"]} >= {
        "clinical", "datasets", "training", "finetune", "test", "models"}
    assert repeat_problems(counted, _SAID_TWICE) == []


def test_each_fingerprint_is_said_once_with_twenty_results_and_for_a_read_only_viewer(
        acceptance_walk):
    """The same repeat count on the acceptance walk: Diagnosis answered (the
    result's own identity said against the model in use where they differ,
    not again where they are the same: the result's model fingerprint and the
    card's once), every page at the acceptance sizes, and every page a
    read-only viewer sees. Where the card is folded (OPS-FIX-N1, option b: a
    short window, 1366 x 620 and the read-only 1280 x 720 here) its
    fingerprint is in its Details, one click away, and the result says
    "Produced by the model in use": the screen draws no fingerprint, and the
    count is kept by the stops where the card is whole
    (`test_diagnosis_panel`'s short-window test opens Details to the
    fingerprint)."""
    from tests.fixtures.browser import repeat_problems

    seen = acceptance_walk["operator"] + acceptance_walk["read_only"]
    answered = [s for s in seen if s.get("tag") == "results"]
    whole = [s for s in answered if not s["extra"]["folded"]]
    assert whole and all(s["repeats"] for s in whole)
    assert any(s["extra"]["folded"] for s in answered)
    assert repeat_problems(seen, _SAID_TWICE) == []


#: The four field rows' boxes and actions as drawn (D03): Fine-tune's base
#: picker and Test's Run, at 1850 x 960 and at 1440 x 900 (where Fine-tune's
#: two selects wrap, Checkpoint under Run). Both are the one Run → Checkpoint row
#: since LR4 (P1, `model_list.pair_row`): Test's Checkpoint select is read too, its
#: ↻ on the last box's line (checkpoint B's run read Run alone, and found ↻ 91 px
#: under it, beside Checkpoint).
_ROWS_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 } })).newPage();
  await page.addInitScript(QUEUE_JS);
  const idle = () => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.inflight === 0
                                          && window.__shepQueue.joins.every((j) => j.event_id !== null),
                                          null, { timeout: 30000 });
  await page.goto(process.argv[2], { waitUntil: 'load' });
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await idle();
  await page.click('#shep-tab-research-button'); await idle();
  const out = {};
  for (const [w, h] of [[1850, 960], [1440, 900]]) {
    await page.setViewportSize({ width: w, height: h });
    for (const [name, fields, button] of [['finetune', ['ft_run', 'ft_checkpoint'], 'ft_refresh'],
                                          ['test', ['shep-test-model-run', 'shep-test-model'], 'shep-test-model-reload']]) {
      await page.click(`#shep-page-${name}-button`); await idle();
      await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
      out[`${name}@${w}`] = await page.evaluate(([fields, button]) => {
        const r = (e) => { const b = e.getBoundingClientRect(); return [+b.top.toFixed(1), +b.bottom.toFixed(1), +b.left.toFixed(1)]; };
        return { boxes: fields.map((f) => r(document.querySelector(`#${f} .wrap:has(> .wrap-inner)`))),
                 button: r(document.getElementById(button)) };
      }, [fields, button]);
    }
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_field_rows_action_is_its_boxes_height_and_stands_on_their_line(tmp_path, monkeypatch):
    """D03 (FL-UI-03): Gradio draws a select as a padded block, its box the
    block's last line; the rows lined their small action button up with the
    block's outer bottom (Fine-tune's Refresh 15 px under the boxes' centre,
    Test's ↻ patched by 4 px and still 12 px off). The shared field row
    (`style.py`'s ``.shep-field-row``, two tokens) makes the action the box's
    height on the box's line, an icon-only one a square of it; with the
    selects wrapped the button stays beside the last box. Fine-tune's form
    is two columns at 1850 x 960 (B27-1), its base's selects wrapped in the
    left one, and one column at 1440 x 900, the selects side by side.
    Measured in a browser (Node and Playwright, skipped without)."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    script = _ROWS_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")])
    for where, row in seen.items():
        last = max(row["boxes"], key=lambda b: b[0])
        assert abs(row["button"][0] - last[0]) <= 1 and abs(row["button"][1] - last[1]) <= 1, (where, row)
        assert row["button"][2] > max(b[2] for b in row["boxes"] if b[0] == last[0]), (where, row)
    assert seen["finetune@1440"]["boxes"][0][0] == seen["finetune@1440"]["boxes"][1][0]
    assert seen["finetune@1850"]["boxes"][1][0] > seen["finetune@1850"]["boxes"][0][1]   # wrapped
    test = seen["test@1850"]["button"]
    assert abs((test[1] - test[0]) - (seen["test@1850"]["boxes"][0][1] - seen["test@1850"]["boxes"][0][0])) <= 1


def test_the_field_rows_share_one_class_and_two_tokens(built):
    """D03: the four rows of a select and an action (Fine-tune's base picker,
    Training's Continue drawer, Test's Run, the Diagnosis load drawer's head)
    carry the one field-row class; their own alignment patches are gone; a
    dense form's blocks (the shared `shep-form-dense`: Training's parameters
    and its drawer, Fine-tune's form) set the row's padding token with their
    padding (one value, never two that drift). Fine-tune's base picker and
    Test's Run are the one Run → Checkpoint row since LR4 (P1,
    `model_list.pair_row`): its two selects and its reload in one field row;
    Diagnosis' Task segment keeps the aside class beside a whole-label one
    (P2). Both are read from the built page, not from their source's
    words."""
    from src.webui.components import finetune_page, model_list, test_page, training_console
    from src.webui.style import SHELL_CSS

    assert "--shep-field-box-h: 41px; --shep-field-pad-b: 10px;" in SHELL_CSS
    button = _rule(SHELL_CSS, ".shep-field-row > button")
    # A box as tall as the fields' at least, growing with its words (LR2h; the review of LR2b,
    # R2-TR-3: a fixed height left a larger text standing out of it).
    assert "min-height: var(--shep-field-box-h) !important" in button
    assert "height: auto !important" in button
    assert "margin: 0 0 var(--shep-field-pad-b) !important" in button
    demo, _ctx = built
    by_id = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}

    def row_of(block):          # the nearest gr.Row (Gradio puts a field in a Form of its own)
        block = block.parent
        while not isinstance(block, gr.Row):
            block = block.parent
        return block

    # Fine-tune's base picker and Test's Run: the one Run → Checkpoint row (LR4, P1's as-built
    # note: `model_list.pair_row`), its selects and reload in that one field row.
    for run, checkpoint, reload in (("ft_run", "ft_checkpoint", "ft_refresh"),
                                    ("shep-test-model-run", "shep-test-model", "shep-test-model-reload")):
        pair = row_of(by_id[run])
        assert row_of(by_id[checkpoint]) is pair and row_of(by_id[reload]) is pair, run
        assert {"shep-field-row", model_list.PAIR_ROW} <= set(pair.elem_classes or []), run
    assert '"shep-train-parent-row", "shep-field-row"' in Path(training_console.__file__).read_text()
    assert '["shep-field-row"] if chosen.layout == "drawer"' in Path(model_list.__file__).read_text()
    # The Diagnosis Load drawer's head: its Task segment stands in the shared
    # list's field row as an aside (its classes read from the built page).
    task = by_id["shep-dx-change-task"]
    assert {"shep-seg", "shep-field-aside"} <= set(task.elem_classes or [])
    assert "shep-field-row" in (row_of(task).elem_classes or [])
    assert "margin-bottom: 4px" not in test_page.PAGE_CSS
    assert "#ft_refresh {" not in finetune_page.PAGE_CSS
    assert "#shep-train-refresh {" not in training_console.PAGE_CSS
    assert ".shep-form-dense { --shep-field-pad-b: 4px; }" in SHELL_CSS
    assert (".shep-form-dense .block.padded { padding-top: var(--shep-field-pad-b) !important; "
            "padding-bottom: var(--shep-field-pad-b) !important; }") in SHELL_CSS
    assert "--shep-field-pad-b: 4px;" not in training_console.PAGE_CSS     # no copy of its own


def test_every_button_link_and_disclosure_takes_the_focus_tokens_ring():
    """D08 (R-52): the shared check found Gradio's buttons (the accent Run,
    Start and Apply among them), every accordion's head and the Diagnosis
    card's link buttons drawing the browser's own ring on keyboard focus
    (``outline: auto``: no token, a faint grey on the accent buttons), on
    every page at every size. One rule at no specificity gives every button,
    link and disclosure the focus token's 2 px ring, so a control with a ring
    of its own (a tab, a table row, the ⓘ) keeps it; the pages' own summary
    rings, a second colour of the same cue, are gone. As drawn:
    `test_every_page_at_every_size_passes_the_ui_measurement_check`."""
    from src.webui.components import models_page, test_page
    from src.webui.style import SHELL_CSS

    assert (":where(button, a[href], summary):focus-visible { outline: 2px solid var(--shep-focus-ring); "
            "outline-offset: 2px; }") in SHELL_CSS
    assert ".shep-link:focus-visible" not in SHELL_CSS and ".shep-more > summary:focus-visible" not in SHELL_CSS
    for css in (models_page.PAGE_CSS, test_page.PAGE_CSS):
        assert "summary:focus-visible" not in css


#: The shared scroll cue and Compare's frame on a page of their own (the
#: shell's style sheet and head script, and the Models page's style sheet):
#: a region with more below says so until its end; a Compare taller and wider
#: than the detail's body scrolls sideways in the one shared frame, which adds
#: no vertical region (LR3b).
_CUE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
(async () => {
  const [css, js] = [process.argv[2], process.argv[3]].map((p) => require('fs').readFileSync(p, 'utf8'));
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 1200, height: 900 } })).newPage();
  const rows = Array.from({ length: 300 }, (_, i) => `<tr><th scope="row">Field ${i}</th><td>${i}</td><td>${i}</td></tr>`).join('');
  const lines = Array.from({ length: 60 }, (_, i) => `<p style="margin: 0">Line ${i} of a region taller than its box.</p>`).join('');
  await page.setContent(`<!doctype html><html><head><style>${css}</style></head><body>
    <div id="cue" style="height: 200px; overflow: auto;">${lines}</div>
    <div id="gap" style="height: 200px; overflow: auto;"><p style="margin: 0">A first line, then blank.</p><div style="height: 900px"></div></div>
    <div id="gapgr" class="block hide-container __GR_HIDE__" style="height: 200px; overflow: auto !important;"><p style="margin: 0">A first line, then blank.</p><div style="height: 900px"></div></div>
    <div id="graze" style="height: 200px; overflow: auto; font-size: 15px; line-height: 22.5px">${Array.from({ length: 8 }, (_, i) => `<p style="margin: 0">Line ${i} of the settings.</p>`).join('')}
      <div style="height: 40px"></div><label><input type="checkbox"> Compile the model</label><div style="height: 300px"></div></div>
    <div id="near" style="height: 198px; overflow: auto; font-size: 15px; line-height: 20px">${Array.from({ length: 12 }, (_, i) => `<p style="margin: 0 0 9px">Key ${i} · its value</p>`).join('')}</div>
    <div id="srgap" style="height: 200px; overflow: auto; font-size: 15px; line-height: 22.5px">${Array.from({ length: 6 }, (_, i) => `<p style="margin: 0">Line ${i} of the folders.</p>`).join('')}
      <div style="height: 50px"></div><div style="position: relative; height: 40px"><span class="sr-only" style="position: absolute; top: 0; left: 0; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap">Import folder: folder path</span>
      <input type="text" style="display: block; height: 36px; margin-top: 4px"></div><div style="height: 300px"></div></div>
    <div id="cuex" style="width: 200px; overflow-x: auto; overflow-y: hidden;"><div style="width: 900px; height: 20px"></div></div>
    <div id="fits" style="height: 200px; overflow: auto;"><div style="height: 100px"></div></div>
    <div id="shep-page-models"><div id="shep-mp-detail" style="height: 600px; display: flex; flex-direction: column;">
      <div id="shep-mp-detail-bd" style="flex: 1 1 auto; min-height: 0; overflow: auto; padding: 12px 16px;">
        <div class="shep-tbl-wrap shep-rs-wrap"><table class="shep-tbl shep-rs-cmp" style="min-width: 1600px"><thead><tr><th>Field</th><th>A</th><th>B</th></tr></thead><tbody>${rows}</tbody></table></div>
      </div></div></div>
    <script>${js}</script></body></html>`);
  // A layout pass, as the page's own changes start one in the dashboard.
  await page.evaluate(() => window.ShepShell.update());
  await page.waitForFunction(() => document.getElementById('cue').hasAttribute('data-shep-more'), null, { timeout: 5000 }).catch(() => {});
  const cue = () => page.evaluate(() => { const e = document.getElementById('cue');
    return { more: e.hasAttribute('data-shep-more'), mask: getComputedStyle(e).maskImage !== 'none' }; });
  const out = { top: await cue() };
  // R-CUE: where the edge falls in a gap a fade may not reach, the edge cue, never a fade over blank.
  const gapOf = (id) => page.evaluate((id) => { const e = document.getElementById(id), s = getComputedStyle(e);
    return { more: e.hasAttribute('data-shep-more'), mask: s.maskImage !== 'none',
             edge: e.hasAttribute('data-shep-more-edge') && /inset/.test(s.boxShadow) }; }, id);
  out.gap = await gapOf('gap');
  out.gapgr = await gapOf('gapgr');
  out.graze = await gapOf('graze');
  out.near = await gapOf('near');
  out.srgap = await gapOf('srgap');
  out.sideways = await page.evaluate(() => { const e = document.getElementById('cuex');
    return { more: e.hasAttribute('data-shep-more-x'), mask: getComputedStyle(e).maskImage !== 'none' }; });
  out.fits = await page.evaluate(() => { const e = document.getElementById('fits');
    return { more: e.hasAttribute('data-shep-more') || e.hasAttribute('data-shep-more-x'),
             mask: getComputedStyle(e).maskImage !== 'none' }; });
  await page.evaluate(() => { const e = document.getElementById('cue'); e.scrollTop = e.scrollHeight; });
  await page.waitForFunction(() => !document.getElementById('cue').hasAttribute('data-shep-more'), null, { timeout: 5000 }).catch(() => {});
  out.end = await cue();
  for (const layout of ['side', 'stack']) {
    out[layout] = await page.evaluate((layout) => {
      document.documentElement.setAttribute('data-shep-layout', layout);
      const detail = document.getElementById('shep-mp-detail'), body = document.getElementById('shep-mp-detail-bd');
      if (layout === 'stack') {   // stacked, the detail flows in the page, which scrolls
        detail.style.height = 'auto'; body.style.overflow = 'visible';
      }
      window.ShepShell.update();
      const wrap = body.querySelector('.shep-rs-wrap'), ws = getComputedStyle(wrap);
      const b = body.getBoundingClientRect(), r = wrap.getBoundingClientRect();
      return { wrapH: Math.round(r.height), bodyH: Math.round(b.height),
               sideways: wrap.scrollWidth > wrap.clientWidth + 1,
               // A vertical region of its own: its overflow scrolls down and more lies below.
               down: /auto|scroll/.test(ws.overflowY) && wrap.scrollHeight > wrap.clientHeight + 1,
               form: wrap.getAttribute('data-shep-tbl'), cue: wrap.hasAttribute('data-shep-more-x'),
               stop: wrap.tabIndex >= 0 || !!wrap.querySelector('summary, button, [tabindex]') };
    }, layout);
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def _page_shell_js():
    """The shell's head script (`shell._SHELL_JS`) for a test page of its own: no pages, no
    stages, the display floor's numbers; every other placeholder filled as `shell.SHELL_HEAD`
    fills it, from the same constants (LR1b: the copy filled 13 of them, so the fade's length
    variable, ``__FADE_VAR__``, the fit, fold, narrow and roomy marks and the kept page were the
    placeholders' own words in every test page, and the fade the pass set was never applied).
    A placeholder left unfilled is an error, never a page that runs on a wrong name
    (`test_the_test_pages_shell_script_fills_every_placeholder`)."""
    from src.webui import style
    from src.webui.components.help import DESCRIBED_BY_JS, as_json_for_script

    script = (shell._SHELL_JS.replace("__TITLES__", "{}").replace("__RESEARCH_LABEL__", '""')
              .replace("__STAGES__", "{}").replace("__STAGE_WORD__", '""')
              .replace("__NAV__", as_json_for_script(shell.COMPACT_NAV))
              .replace("__LAYOUT__", style.LAYOUT_ATTR).replace("__SHORT__", style.SHORT_ATTR)
              .replace("__SHORT_BELOW__", "900").replace("__GO__", "{}")
              .replace("__FLOOR_W__", "1280")
              .replace("__DEFAULT__", shell.DEFAULT_RESEARCH_PAGE).replace("__KEPT__", shell.KEPT_PAGE)
              .replace("__FIT__", style.FIT).replace("__FIT_WIDE__", style.FIT_WIDE)
              .replace("__NARROW__", style.NARROW_ATTR).replace("__SEG_WHOLE__", style.SEG_WHOLE)
              .replace("__ROOMY__", style.ROOMY_ATTR).replace("__FIT_LEAST__", style.FIT_LEAST)
              .replace("__FIT_WANT__", style.FIT_WANT)
              .replace("__FOLD__", style.FOLD).replace("__FOLD_ROOM__", style.FOLD_ROOM)
              .replace("__FOLD_FLOOR__", style.FOLD_FLOOR).replace("__FOLDED__", style.FOLDED_ATTR)
              .replace("__FADE_VAR__", style.FADE_VAR)
              .replace("__DESCRIBED_BY__", DESCRIBED_BY_JS)
              .replace("__TOASTS__", style.TOASTS_ATTR).replace("__TOAST_TOP__", style.TOAST_TOP_VAR)
              .replace("__TOAST_BOTTOM__", style.TOAST_BOTTOM_VAR))
    left = sorted(set(re.findall(r"__[A-Z][A-Z_]*__", script)))
    assert not left, f"the test page's shell script leaves placeholders unfilled: {left}"
    return script


def test_the_test_pages_shell_script_fills_every_placeholder():
    """LR1b: the shell's head script on a test page of its own (`_page_shell_js`) fills every
    placeholder `shell._SHELL_JS` holds, each with the value the dashboard's head
    (`shell.SHELL_HEAD`) gives it where that value is not the test page's own; before, 14 were
    left as their placeholders' words (``__FADE_VAR__`` among them, so the fade length the cue
    pass set went to no property at all). The product's head fills them all too."""
    from src.webui.style import FADE_VAR, FOLDED_ATTR

    placeholders = set(re.findall(r"__[A-Z][A-Z_]*__", shell._SHELL_JS))
    assert {"__FADE_VAR__", "__FIT__", "__FOLD__", "__KEPT__"} <= placeholders
    script = _page_shell_js()
    assert not re.findall(r"__[A-Z][A-Z_]*__", script)
    assert not re.findall(r"__[A-Z][A-Z_]*__", shell.SHELL_HEAD)
    assert f"var FADE_VAR = '{FADE_VAR}'" in script and f"FOLDED = '{FOLDED_ATTR}'" in script


def test_a_scroll_cue_while_more_is_below_and_compares_sideways_bar_in_reach(tmp_path):
    """R-73: Test's Result body scrolled with no cue (overlay scrollbars draw
    nothing at rest). Every region that scrolls fades its last lines while
    more is below and draws them whole at its end, and fades its right edge
    while more lies past it (the head script keeps ``data-shep-more`` and
    ``data-shep-more-x``); a region that holds its content draws no cue. No
    page opts in (the sweep's L7: Settings, Fine-tune's form, Training's charts
    and the Diagnosis fields scrolled with no cue because their pages had not).
    R-CUE (the owner's D4 of 2026-11-24): the fade lies over lines of text; a region whose edge
    falls in a gap no fade may reach (``#gap``) draws the one edge cue instead, never a fade over
    the blank, and so does one whose last line ends in the upper half of the fade that would reach
    it (``#graze``, LOOK5 of the L8 sweep, L8-2 and L8-4: Settings' Runtime settings and Test's Run
    at 1280 x 720 ended 22 px under a whole title with a 32 px fade over the blank, whole controls
    under it), while one whose edge falls just under a line keeps the fade over it (``#near``), and
    words kept for a screen reader are no line a fade may reach (``#srgap``: Data locations at
    1280 x 720, a text box's hidden label over the edge, a fade over the boxes' tops); a
    ``gr.HTML`` block's region (``#gapgr``: Gradio's own container rule, read from its
    style sheet, clears every block's shadow) draws it too (the L8 close: the Diagnosis Load
    drawer's facts never drew it).
    Compare taller and wider than the detail's body (LR3b, rewritten from B72-C3's bounded box,
    which nested a second vertical region in the detail's): it scrolls sideways in the one shared
    frame, in its "x" form, which adds no vertical region (the detail's body scrolls it down),
    with its sideways cue and a focus stop, side by side and stacked. Both measured in a browser
    on a page of their own (Node and Playwright, skipped without)."""
    from src.webui.components import models_page, test_page
    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    assert "shep-scroll-cue" not in Path(test_page.__file__).read_text()
    css_path, js_path = tmp_path / "page.css", tmp_path / "head.js"
    # A gr.HTML block's container rule, as Gradio's own style sheet writes it (its scoped class).
    assets = Path(gr.__file__).parent / "templates" / "frontend" / "assets"
    found = [m for css in sorted(assets.glob("*.css")) for m in re.finditer(
        r"\.hide-container\.(svelte-\w+):not\(\.fullscreen\)\{[^}]*box-shadow:none[^}]*\}",
        css.read_text(encoding="utf-8"))]
    assert found, "Gradio's .hide-container rule is not in its style sheet"
    hide = found[0].group(1)
    css_path.write_text(SHELL_CSS + models_page.PAGE_CSS + found[0].group(0), encoding="utf-8")
    js_path.write_text(_page_shell_js(), encoding="utf-8")
    seen = run_node(_CUE_JS.replace("__GR_HIDE__", hide), tmp_path, str(css_path), str(js_path))
    assert seen["top"] == {"more": True, "mask": True}, seen
    assert seen["gap"] == {"more": True, "mask": False, "edge": True}, seen
    assert seen["gapgr"] == {"more": True, "mask": False, "edge": True}, seen
    # LOOK5 of the L8 sweep (L8-2, L8-4): the edge 22 px under the last line, whole controls under
    # it: a fade within reach would only graze that line's foot, so the edge cue; the edge 5 px
    # under a line of a list: the fade draws that line out, and stays.
    assert seen["graze"] == {"more": True, "mask": False, "edge": True}, seen
    assert seen["near"] == {"more": True, "mask": True, "edge": False}, seen
    # A text box's label kept for a screen reader straddling the edge is no line to fade (Data
    # locations at 1280 x 720 faded the boxes' tops under it): the edge falls in a gap.
    assert seen["srgap"] == {"more": True, "mask": False, "edge": True}, seen
    assert seen["end"] == {"more": False, "mask": False}, seen
    assert seen["sideways"] == {"more": True, "mask": True}, seen
    assert seen["fits"] == {"more": False, "mask": False}, seen
    for layout in ("side", "stack"):
        box = seen[layout]
        assert box["sideways"] and box["form"] == "x" and not box["down"], (layout, box)
        assert box["cue"] and box["stop"], (layout, box)
    # Side by side the detail's body is the one region that scrolls the table down.
    assert seen["side"]["wrapH"] > seen["side"]["bodyH"], seen


#: R-CUE's lone title (the L8 close): panels of a fixed height, each a scroll region over a
#: footer, whose edge falls under a title with every control it heads under the edge: a field's
#: label (``lt-label``), a heading over two buttons (``lt-head``), a heading over a field
#: (``lt-nested``); a field's box that starts in the gap the edge falls in, 22 px under the last
#: line, its words under the edge (``lt-gapbox``); a region of its own fixed height
#: (``lt-fixed``), whose height is not its column's to give; and a field's empty input more than
#: half above an edge that falls in the gap under its label, that box going under the edge
#: whole, under a label alone (``lt-boxlabel``) and under a label under a heading
#: (``lt-boxhead``): UI-SW-ER2, its label (and the heading) going under with it.
_LONE_TITLE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
(async () => {
  const [css, js, look] = [process.argv[2], process.argv[3], process.argv[4]].map((p) => require('fs').readFileSync(p, 'utf8'));
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 1200, height: 1640 } })).newPage();
  const lines = (n) => Array.from({ length: n }, (_, i) => `<p class="lt-line" style="margin: 0; line-height: 20px">Line ${i} of the form.</p>`).join('');
  const panel = (id, left, top, body, footer = true) => `
    <div class="lt-panel" id="${id}-panel" style="position: absolute; left: ${left}px; top: ${top}px; width: 520px; height: 300px; display: flex; flex-direction: column; background: #fff">
      <div class="lt-bd" id="${id}" style="${footer ? 'flex: 1 1 auto; min-height: 0' : 'flex: 0 0 auto; height: 239px'}; overflow: auto; padding: 0 16px">${body}</div>
      <div class="lt-ft" id="${id}-ft" style="flex: 0 0 auto; height: 60px; border-top: 1px solid #ccc"><button type="button">Start</button></div></div>`;
  const field = (label) => `<div class="block" style="margin-top: 16px; background: #fff"><span data-testid="block-info" class="lt-title" style="display: block; margin-bottom: 10px; line-height: 20px">${label}</span><input type="text" style="display: block; height: 36px"></div>`;
  // A field whose label sits 4 px over its empty 44 px input (Gradio's text field's room).
  const boxed = (label) => `<div class="block" style="margin-top: 16px; background: #fff"><span data-testid="block-info" class="lt-title" style="display: block; margin-bottom: 4px; line-height: 20px">${label}</span><input type="text" style="display: block; box-sizing: border-box; height: 44px"></div>`;
  await page.setContent(`<!doctype html><html><head><style>${css}</style></head><body style="font: 15px/20px sans-serif">
    ${panel('lt-label', 20, 20, lines(10) + field('Device') + lines(10))}
    ${panel('lt-head', 600, 20, lines(9) + '<h3 class="lt-title" style="margin: 20px 0 0; line-height: 24px">Import folder</h3><div style="margin-top: 16px"><button type="button">Change…</button> <button type="button">Check</button></div>' + lines(10))}
    ${panel('lt-nested', 20, 360, lines(8) + '<h3 style="margin: 20px 0 0; line-height: 24px">Run</h3>' + field('Run name') + lines(10))}
    ${panel('lt-fixed', 600, 360, lines(10) + field('Seed') + lines(10), false)}
    ${panel('lt-boxtop', 20, 680, lines(9) + '<h3 style="margin: 20px 0 0; line-height: 24px">Options</h3><input type="number" value="10" style="display: block; margin-top: 3px; box-sizing: border-box; height: 34px; padding: 4px 8px; border: 1px solid #999">' + lines(10))}
    ${panel('lt-gapbox', 600, 680, lines(11) + '<div style="height: 7px"></div><div class="block" style="background: #fff; padding-top: 14px"><label class="lt-title" style="display: block; line-height: 20px"><input type="checkbox"> Deterministic execution</label></div>' + lines(10))}
    ${panel('lt-boxlabel', 20, 1000, lines(8) + boxed('Patient ID') + lines(10))}
    ${panel('lt-boxhead', 600, 1000, lines(6) + '<h3 style="margin: 20px 0 0; line-height: 24px">Run</h3>' + boxed('Run name') + lines(10))}
    ${panel('lt-text', 20, 1320, lines(10) + '<h3 style="margin: 12px 0 0; line-height: 24px">Preview</h3>' + lines(10))}
    <script>${js}</script></body></html>`);
  const frames = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const pass = async () => { await page.evaluate(() => window.ShepShell.update()); await frames(); await frames(); };
  await pass();
  const read = (id) => page.evaluate((id) => {
    const el = document.getElementById(id), r = el.getBoundingClientRect(), s = getComputedStyle(el);
    const edge = r.top + el.clientTop + el.clientHeight;
    const title = [...el.querySelectorAll('.lt-title, h3')].pop();
    const titles = [...el.querySelectorAll('.lt-title, h3, .block')].filter((t) => t.getBoundingClientRect().top < edge + 60);
    const before = [...el.querySelectorAll('.lt-line')].filter((p) => p.getBoundingClientRect().top < title.getBoundingClientRect().top).pop();
    const panel = document.getElementById(id + '-panel').getBoundingClientRect(), ft = document.getElementById(id + '-ft').getBoundingClientRect();
    return { more: el.hasAttribute('data-shep-more'), edgeCue: el.hasAttribute('data-shep-more-edge') && /inset/.test(s.boxShadow),
             mask: s.maskImage !== 'none', height: el.clientHeight, margin: s.marginBottom,
             cut: el.getAttribute('data-shep-more-cut'), ft: ft.top, bottom: r.bottom, scrollTop: el.scrollTop,
             titlesUnder: titles.every((t) => t.getBoundingClientRect().top >= edge - 0.5),
             titleAbove: titles.some((t) => t.getBoundingClientRect().top < edge - 0.5),
             // The fade's reach over the edge, and what of a control or a field's label lies in it.
             fade: parseFloat(el.style.getPropertyValue('--shep-more-fade')) || 0,
             inFade: [...el.querySelectorAll('button, input, [data-testid="block-info"]')].filter((c) => {
               const q = c.getBoundingClientRect(), f = parseFloat(el.style.getPropertyValue('--shep-more-fade')) || 0;
               return s.maskImage !== 'none' && f > 0 && q.bottom > edge - f + 0.5 && q.top < edge - 0.5; }).length,
             // A control the edge cuts, and a ground across the edge (it would hide the edge cue).
             boxesUnder: [...el.querySelectorAll('input, button')].filter((b) => { const q = b.getBoundingClientRect();
               return q.top < edge - 0.5 && q.bottom > edge + 0.5; }).length,
             grounds: [...el.querySelectorAll('*')].filter((b) => { const q = b.getBoundingClientRect();
               return q.top < edge - 0.5 && q.bottom > edge + 0.5 && !/rgba\(0, 0, 0, 0\)|transparent/.test(getComputedStyle(b).backgroundColor); }).length,
             lineAbove: before.getBoundingClientRect().bottom <= edge + 0.5,
             footDocked: Math.abs(ft.bottom - panel.bottom) <= 1 };
  }, id);
  const ids = ['lt-label', 'lt-head', 'lt-nested', 'lt-fixed', 'lt-boxtop', 'lt-gapbox', 'lt-boxlabel', 'lt-boxhead'], out = {};
  for (const id of ids) { out[id] = await read(id); }
  // Scrolled, the region gives its cut back (H01): taller by it, its footer where it was; back at
  // its top, its cut again.
  for (const id of ids) {
    await page.evaluate((id) => { document.getElementById(id).scrollTop = 25; }, id);
    await pass();
    out[id].scrolled = await read(id);
    await page.evaluate((id) => { document.getElementById(id).scrollTop = 0; }, id);
    await pass();
    out[id].back = await read(id);
  }
  await page.addScriptTag({ content: look });
  out.layout = await page.evaluate(() => { const l = window.__shepLook.check().layout; return { fadeCover: l.fadeCover, cue: l.cue }; });
  out.textHead = await page.evaluate(() => { const el = document.getElementById('lt-text'), r = el.getBoundingClientRect();
    const edge = r.top + el.clientTop + el.clientHeight, h = el.querySelector('h3').getBoundingClientRect();
    const next = el.querySelector('h3').nextElementSibling.getBoundingClientRect();
    const ft = document.getElementById('lt-text-ft').getBoundingClientRect();
    return { more: el.hasAttribute('data-shep-more'), headInView: h.top < edge - h.height / 2,
             lastInView: next.top > edge - next.height / 2, cut: el.getAttribute('data-shep-more-cut'),
             mask: getComputedStyle(el).maskImage !== 'none', toFoot: Math.abs(r.bottom - ft.top) <= 0.5 }; });
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_lone_title_may_stand_at_a_regions_edge_and_the_region_runs_to_its_foot(tmp_path):
    """**A title may stand alone at a region's edge** (checkpoint A's question 10, the owner's answer
    (b) of 2026-12-09, withdrawing D4 of 2026-11-24 for titles: "a region runs to its foot and the
    fade says more lies below; no large blank is kept so that every title shows whole"; LR-S2 §3:
    the cue still covers no control, label, note or the focus). Where a region's last line in view
    is a title with every control it heads under the edge (a field's label, ``lt-label``; a heading
    over two buttons, ``lt-head``; a heading and a field's label, ``lt-nested``; a heading over
    words alone, ``lt-text``), the region keeps its whole height to its footer at its top state
    (no cut: until 9106553 it ended in the gap above the title, a blank 20 to 44 px under its edge
    cue), the title stands in view, its cue is drawn (the fade, or the edge cue), and no control and
    no field's label lies in the fade. What the cue may not cover or cut still goes under the edge
    whole, the cut given back on scroll (H01) and taken again at the top: a field whose value line
    shows under half (``lt-boxtop``), a box that starts in the gap the edge falls in
    (``lt-gapbox``), a field's empty input more than half above an edge in the gap under its label
    (``lt-boxlabel``, ``lt-boxhead``: UI-SW-ER2's input, its label now left standing over the edge
    cue). The walk finds no cue drawn over a control or a field's label (``fade-cover``) and no
    region with more and no cue (``scroll-cue``). Measured in a browser on a page of its own (Node
    and Playwright, skipped without)."""
    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import LOOK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    css_path, js_path, look_path = tmp_path / "page.css", tmp_path / "head.js", tmp_path / "look.js"
    css_path.write_text(SHELL_CSS, encoding="utf-8")
    js_path.write_text(_page_shell_js(), encoding="utf-8")
    look_path.write_text(LOOK_JS, encoding="utf-8")
    seen = run_node(_LONE_TITLE_JS, tmp_path, str(css_path), str(js_path), str(look_path))
    for region in ("lt-label", "lt-head", "lt-nested"):
        got = seen[region]
        # The region runs to its foot: no room given up, its footer under it, the title in view.
        assert got["more"] and got["cut"] is None and got["margin"] == "0px", (region, got)
        assert abs(got["bottom"] - got["ft"]) <= 0.5 and got["footDocked"], (region, got)
        assert got["titleAbove"] and got["lineAbove"], (region, got)
        # Its cue is drawn, and neither a control nor a field's label lies in its fade.
        assert got["edgeCue"] or got["mask"], (region, got)
        assert got["inFade"] == 0 and got["boxesUnder"] == 0, (region, got)
        # No ground across the edge hides the edge cue (a field's box, its label over the edge).
        assert not got["edgeCue"] or got["grounds"] == 0, (region, got)
    for region in ("lt-boxtop", "lt-gapbox", "lt-boxlabel", "lt-boxhead"):
        got = seen[region]
        # The box goes under the edge whole (no box left cut by it), over the edge cue.
        assert got["more"] and got["cut"] and got["boxesUnder"] == 0, (region, got)
        assert got["edgeCue"] and not got["mask"] and got["footDocked"] and got["grounds"] == 0, (region, got)
        # Scrolled (H01): the cut given back, the region taller by exactly its cut and ending on its
        # footer, which has not moved; back at its top, the cut and the height it had.
        cut, scrolled, back = int(got["cut"]), got["scrolled"], got["back"]
        assert scrolled["scrollTop"] > 1 and scrolled["cut"] is None, (region, got)
        assert scrolled["height"] == got["height"] + cut and scrolled["margin"] == "0px", (region, got)
        assert scrolled["ft"] == got["ft"] and abs(scrolled["bottom"] - got["ft"]) <= 0.5, (region, got)
        assert back["scrollTop"] == 0 and back["cut"] == got["cut"], (region, got)
        assert back["height"] == got["height"] and back["ft"] == got["ft"], (region, got)
    # A field's label left by its input stands over the edge cue (UI-SW-ER2's case, (b)).
    assert seen["lt-boxlabel"]["titleAbove"] and seen["lt-boxhead"]["titleAbove"], seen
    for region in ("lt-label", "lt-head", "lt-nested", "lt-boxtop", "lt-gapbox", "lt-boxlabel", "lt-boxhead"):
        assert not [f for f in seen["layout"]["fadeCover"] + seen["layout"]["cue"] if f"#{region} " in f], seen["layout"]
    # A heading over words alone (Evaluation data's preview; DR-12's facts group): the region runs to
    # its foot, the heading in view under its cue, its words under the edge.
    text = seen["textHead"]
    assert text["more"] and text["headInView"], text
    assert not [f for f in seen["layout"]["fadeCover"] + seen["layout"]["cue"] if "#lt-text " in f], seen["layout"]
    fixed = seen["lt-fixed"]
    assert fixed["margin"] == "0px" and fixed["titleAbove"] and fixed["cut"] is None, fixed
    assert fixed["scrolled"]["height"] == fixed["height"] == fixed["back"]["height"], fixed


#: **A region's scroll cue is its own edge, and its cut is given back as it scrolls** (LR-S2 §3, the
#: owner's second supplement of 2026-12-08: no row of height is reserved for a cue, no chevron is
#: required, the cue reflects the real state and covers no text in use, no control and no focus;
#: LR2j), on a page of its own with the shell's style sheet and head script: stand-in panels (a
#: region over a docked footer, as `_LONE_TITLE_JS`'s), each region keeping the shared room under
#: what it brings into view (``scroll-padding-bottom: var(--shep-caret-room)``, the rule every
#: region in a panel has, `style.SHELL_CSS`). Regions whose edge cuts a field's empty box more than
#: half above it (``cu-big``: a heading and a label over it, which stand since checkpoint A's
#: question 10, (b)), whose edge cuts a field's label (``cu-small``, ``cu-focus``, ``cu-resize``), with content only 2 px past the region's whole
#: height (``cu-edge2``), with their edge in their text (``cu-fade``: H01's DR-9 case, no cut at
#: all), that fit (``cu-fits``), with a disclosure that opens and closes (``cu-toggle``), with a
#: button to scroll by keys (``cu-keys``), and whose content is emptied (``cu-empty``) or whose panel
#: grows (``cu-grow``). What the page draws in the room a cut gives up is read from its pixels (a
#: screenshot decoded by the page's own image decoder). Each act is the reader's: a wheel, a
#: script's scroll, a Tab press onto a field under the edge, the keys (Page Down, End), a scroll to
#: the end, a resize while scrolled, a toggle, a content swap, a panel grown, a scroll back to the
#: top by way of 1 px. Then a region under the browser's own text setting at 32 px (Chromium's
#: full build reads it from the profile, as LR1e's walk does; ``cu-text``, its type in rem as the
#: app's): the Tab through its controls.
_CUE_EDGE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const fs = require('fs');
(async () => {
  const [css, js, profile, sock] = [fs.readFileSync(process.argv[2], 'utf8'), fs.readFileSync(process.argv[3], 'utf8'), process.argv[4], process.argv[5]];
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 1700, height: 1780 } })).newPage();
  const lines = (n) => Array.from({ length: n }, (_, i) => `<p class="lt-line" style="margin: 0; line-height: 20px">Line ${i} of the form.</p>`).join('');
  const panel = (id, left, top, body, height = 300) => `
    <div class="lt-panel" id="${id}-panel" style="position: absolute; left: ${left}px; top: ${top}px; width: 520px; height: ${height}px; display: flex; flex-direction: column; background: #fff">
      <div class="lt-bd" id="${id}" style="flex: 1 1 auto; min-height: 0; overflow: auto; padding: 0 16px; scroll-padding-bottom: var(--shep-caret-room)">${body}</div>
      <div class="lt-ft" id="${id}-ft" style="flex: 0 0 auto; height: 60px; border-top: 1px solid #ccc"><button type="button">Start</button></div></div>`;
  const field = (label) => `<div class="block" style="margin-top: 16px; background: #fff"><span data-testid="block-info" style="display: block; margin-bottom: 10px; line-height: 20px">${label}</span><input type="text" style="display: block; height: 36px"></div>`;
  const boxed = (label) => `<div class="block" style="margin-top: 16px; background: #fff"><span data-testid="block-info" style="display: block; margin-bottom: 4px; line-height: 20px">${label}</span><input type="text" style="display: block; box-sizing: border-box; height: 44px"></div>`;
  const heavy = lines(6) + '<h3 style="margin: 20px 0 0; line-height: 24px">Run</h3>' + boxed('Run name') + lines(10);
  await page.setContent(`<!doctype html><html><head><style>${css}</style></head><body style="margin: 0; font: 15px/20px sans-serif; background: #f3f4f7">
    ${panel('cu-big', 20, 20, heavy)}
    ${panel('cu-small', 560, 20, lines(10) + '<div style="height: 10px"></div>' + field('Device') + lines(10))}
    ${panel('cu-fits', 1100, 20, lines(5))}
    ${panel('cu-edge2', 20, 360, lines(11) + '<div style="height: 10px"></div><div class="block" style="height: 11px; background: #fff"></div>')}
    <button type="button" id="cu-before" style="position: absolute; left: 560px; top: 330px">Before</button>
    ${panel('cu-focus', 560, 360, lines(10) + '<div style="height: 10px"></div>' + field('Device') + lines(10))}
    ${panel('cu-resize', 1100, 360, lines(10) + '<div style="height: 10px"></div>' + field('Device') + lines(10))}
    ${panel('cu-twin', 20, 720, lines(10) + '<div style="height: 10px"></div>' + field('Device') + lines(10), 340)}
    ${panel('cu-empty', 560, 720, heavy)}
    ${panel('cu-grow', 1100, 720, heavy)}
    ${panel('cu-fade', 20, 1080, lines(30))}
    ${panel('cu-toggle', 560, 1080, lines(4) + '<details id="cu-more"><summary>More</summary>' + lines(30) + '</details>')}
    ${panel('cu-keys', 1100, 1080, '<button type="button" id="cu-key">Top</button>' + lines(30))}
    ${panel('cu-ctl', 20, 1440, lines(10) + '<button type="button" style="display: block; height: 24px">Reset</button>' + lines(10))}
    ${panel('cu-cutb', 560, 1440, lines(11) + '<button type="button" style="display: block; height: 30px">What each does</button>' + lines(10))}
    ${panel('cu-note', 1100, 1440, lines(8) + '<div style="height: 10px"></div><fieldset class="block" style="margin: 0; padding: 0; border: 0"><span data-testid="block-info" style="display: block; line-height: 20px">Device</span><div style="line-height: 20px"><label><input type="radio" name="cu-dev" checked> auto</label> <label><input type="radio" name="cu-dev"> cpu</label></div><div class="info-text" style="line-height: 20px">No device here: auto is refused.<br>Choose cpu.</div></fieldset>' + lines(10))}
    <script>${js}</script></body></html>`);
  const nodes = () => page.evaluate(() => document.getElementsByTagName('*').length);
  const before = await nodes();
  const frames = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const pass = async () => { await page.evaluate(() => window.ShepShell.update()); await frames(); await frames(); };
  await pass();
  // The region as drawn: its cut, its cue (more below, the fade's length its mask uses, the edge
  // cue), its box, the footer under it, and the layers of the box it lies in.
  const read = (id) => page.evaluate((id) => {
    const el = document.getElementById(id), host = el.parentElement, r = el.getBoundingClientRect(), s = getComputedStyle(el);
    const ft = document.getElementById(id + '-ft').getBoundingClientRect();
    return { cut: el.getAttribute('data-shep-more-cut'), more: el.hasAttribute('data-shep-more'), edge: el.hasAttribute('data-shep-more-edge'),
             fade: parseFloat(el.style.getPropertyValue('--shep-more-fade')) || 0,
             mask: s.webkitMaskImage && s.webkitMaskImage !== 'none', shadow: /inset/.test(s.boxShadow),
             hostImage: getComputedStyle(host).backgroundImage, height: el.clientHeight, margin: s.marginBottom,
             scrollTop: el.scrollTop, max: el.scrollHeight - el.clientHeight, left: r.left, right: r.right,
             bottom: r.bottom, ft: ft.top, scrollbar: s.scrollbarWidth,
             docked: Math.abs(ft.bottom - document.getElementById(id + '-panel').getBoundingClientRect().bottom) <= 1 };
  }, id);
  // The ink drawn in a box of the page (pixels darker than 200 in every channel): how many.
  const ink = async (x0, y0, x1, y1) => {
    if (y1 - y0 < 1) { return { n: 0 }; }
    const png = (await page.screenshot({ clip: { x: x0, y: y0, width: x1 - x0, height: y1 - y0 } })).toString('base64');
    return page.evaluate(async (png) => {
      const img = new Image(); img.src = 'data:image/png;base64,' + png; await img.decode();
      const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
      const g = c.getContext('2d'); g.drawImage(img, 0, 0);
      const d = g.getImageData(0, 0, c.width, c.height).data;
      let n = 0;
      for (let i = 0; i < d.length; i += 4) { if (d[i] < 200 && d[i + 1] < 200 && d[i + 2] < 200) { n += 1; } }
      return { n };
    }, png);
  };
  // The room a cut gives up: under the region's edge, its cut tall and the region's width.
  const band = async (id) => { const s = await read(id); return ink(s.left, s.bottom, s.right, s.bottom + (parseFloat(s.cut) || 0)); };
  const scroll = async (id, top) => { await page.evaluate(([id, top]) => { document.getElementById(id).scrollTop = top; }, [id, top]); await frames(); await frames(); };
  const toggles = async (id, act) => {
    await page.evaluate((id) => { window.__toggles = 0;
      window.__mo = new MutationObserver((rs) => { window.__toggles += rs.length; });
      window.__mo.observe(document.getElementById(id), { attributes: true, attributeFilter: ['data-shep-more-cut'] }); }, id);
    await act();
    await page.evaluate(() => new Promise((done) => { let k = 0; const f = () => { k += 1; if (k < 20) { requestAnimationFrame(f); } else { done(); } }; requestAnimationFrame(f); }));
    return page.evaluate(() => { window.__mo.disconnect(); return window.__toggles; });
  };
  // The focused control against its region's cue: its box (a text box's first line) whole in the
  // region's view and wholly above where the cue starts (the fade's length, or the edge cue's
  // shadow), and what the browser hits at its middle.
  const focusRead = (id) => page.evaluate((id) => {
    const el = document.getElementById(id), a = document.activeElement, r = el.getBoundingClientRect();
    const top = r.top + el.clientTop, edge = top + el.clientHeight, q = a.getBoundingClientRect();
    const fade = parseFloat(el.style.getPropertyValue('--shep-more-fade')) || 0;
    // The cue's reach read from the page (Q-TEST-2 of LR2j's review): the fade's length the pass
    // set, or the edge cue's inset shadow's offset.
    const shadow = (el) => Math.max(0, ...getComputedStyle(el).boxShadow.split(/,(?![^(]*\))/).filter((p) => /inset/.test(p))
      .map((p) => Math.abs(parseFloat((p.replace(/rgba?\([^)]*\)/, '').match(/-?[\d.]+px/g) || [])[1]) || 0)));
    const cue = !el.hasAttribute('data-shep-more') ? edge : el.hasAttribute('data-shep-more-edge') ? edge - shadow(el) : edge - fade;
    const hit = document.elementFromPoint(q.left + q.width / 2, q.top + q.height / 2);
    return { inRegion: el.contains(a) && a !== document.body, tag: a.tagName, top: q.top, bottom: q.bottom, view: [top, edge], cue,
             hit: hit === a || a.contains(hit) };
  }, id);
  // What a region's cue would cover at its state (LR-S2 §3): each control (a button, a field) and
  // each line of a field's own words (its label, its note) in its view, those its fade reaches
  // into (the fade is a mask over its content; the edge cue is drawn under it) and those its edge
  // cuts.
  const coverRead = (id) => page.evaluate((id) => {
    const el = document.getElementById(id), r = el.getBoundingClientRect(), top = r.top + el.clientTop, edge = top + el.clientHeight;
    const fade = el.hasAttribute('data-shep-more') && !el.hasAttribute('data-shep-more-edge')
      ? parseFloat(el.style.getPropertyValue('--shep-more-fade')) || 0 : 0;
    const boxes = [];
    for (const e of el.querySelectorAll('button, input, [data-testid="block-info"], .info-text')) {
      if (e.matches('button, input')) { boxes.push({ what: e.textContent || e.type, q: e.getBoundingClientRect() }); continue; }
      const range = document.createRange();
      range.selectNodeContents(e);
      for (const q of range.getClientRects()) { boxes.push({ what: e.textContent, q }); }
    }
    const seen = boxes.filter(({ q }) => q.width >= 1 && q.height >= 1 && q.bottom > top + 0.5 && q.top < edge - 0.5);
    return { covered: seen.filter(({ q }) => fade && q.bottom > edge - fade + 0.5).map((b) => b.what),
             cut: seen.filter(({ q }) => q.bottom > edge + 0.5).map((b) => b.what) };
  }, id);
  const out = {};
  // cu-ctl, cu-cutb, cu-note: at their top, scrolled, at their end.
  for (const [name, id] of [['ctl', 'cu-ctl'], ['cutb', 'cu-cutb'], ['note', 'cu-note']]) {
    out[name] = { top: await read(id), cover: await coverRead(id) };
    await scroll(id, 30);
    out[name].scrolled = await read(id);
    await scroll(id, 100000);
    out[name].end = await read(id);
    await scroll(id, 0);
  }
  // cu-big: at its top, a wheel, back; a script's scroll, back; to its end, back; back by way of 1 px.
  out.big = { top: await read('cu-big'), ink: await band('cu-big') };
  const big = out.big.top;
  await page.mouse.move((big.left + big.right) / 2, big.bottom - 100);
  await page.mouse.wheel(0, 60);
  await page.waitForFunction(() => document.getElementById('cu-big').scrollTop > 1);
  await frames(); await frames();
  out.big.wheel = await read('cu-big');
  await page.mouse.wheel(0, -1000);
  await page.waitForFunction(() => document.getElementById('cu-big').scrollTop === 0);
  await frames(); await frames();
  out.big.wheelBack = await read('cu-big');
  out.big.wheelBackInk = await band('cu-big');
  await scroll('cu-big', 30);
  out.big.script = await read('cu-big');
  await scroll('cu-big', 0);
  out.big.scriptBack = await read('cu-big');
  out.big.endToggles = await toggles('cu-big', () => page.evaluate(() => { const e = document.getElementById('cu-big'); e.scrollTop = e.scrollHeight; }));
  out.big.end = await read('cu-big');
  await scroll('cu-big', 0);
  out.big.endBack = await read('cu-big');
  await scroll('cu-big', 40);
  out.big.oneToggles = await toggles('cu-big', async () => {
    await scroll('cu-big', 1);
    out.big.one = await read('cu-big');
    await page.evaluate(() => { document.getElementById('cu-big').scrollTop = 0; });
  });
  out.big.zero = await read('cu-big');
  // cu-small: a cut of a few px; scrolled, given back all the same.
  out.small = { top: await read('cu-small'), ink: await band('cu-small') };
  await scroll('cu-small', 30);
  out.small.scrolled = await read('cu-small');
  await scroll('cu-small', 0);
  out.fits = await read('cu-fits');
  // cu-fade: its edge in its text; scrolled, and at its end.
  out.fade = { top: await read('cu-fade') };
  await scroll('cu-fade', 40);
  out.fade.scrolled = await read('cu-fade');
  await scroll('cu-fade', 100000);
  out.fade.end = await read('cu-fade');
  await scroll('cu-fade', 0);
  // cu-edge2: scrolled to its end, the release takes the view up to 2 px, never to the top.
  out.edge2 = { top: await read('cu-edge2') };
  out.edge2.toggles = await toggles('cu-edge2', () => page.evaluate(() => { const e = document.getElementById('cu-edge2'); e.scrollTop = e.scrollHeight; }));
  out.edge2.end = await read('cu-edge2');
  await scroll('cu-edge2', 0);
  out.edge2.back = await read('cu-edge2');
  // cu-focus: a Tab press onto its field under the edge.
  out.focus = { top: await read('cu-focus') };
  await page.focus('#cu-before');
  await page.keyboard.press('Tab');
  await frames(); await frames();
  out.focus.focused = await read('cu-focus');
  out.focus.field = await focusRead('cu-focus');
  await page.evaluate(() => document.activeElement.blur());
  await scroll('cu-focus', 0);
  // cu-keys: its button focused, Page Down, then End: the keys reach what lies past its edge.
  await page.focus('#cu-key');
  await frames();
  out.keys = { top: await read('cu-keys') };
  await page.keyboard.press('PageDown');
  await page.waitForTimeout(400); await frames();
  out.keys.down = await read('cu-keys');
  await page.keyboard.press('End');
  await page.waitForTimeout(400); await frames();
  out.keys.end = await read('cu-keys');
  await page.evaluate(() => document.activeElement.blur());
  // cu-toggle: shut it fits; opened, more lies below; shut again, nothing.
  out.toggle = { shut: await read('cu-toggle') };
  await page.evaluate(() => { document.getElementById('cu-more').open = true; });
  await frames(); await frames(); await frames();
  out.toggle.open = await read('cu-toggle');
  await page.evaluate(() => { document.getElementById('cu-more').open = false; });
  await frames(); await frames(); await frames();
  out.toggle.shutAgain = await read('cu-toggle');
  // cu-resize: scrolled, then its panel taller (cu-twin's from the start); back at the top.
  out.resize = { top: await read('cu-resize'), twin: await read('cu-twin') };
  await scroll('cu-resize', 30);
  await page.evaluate(() => { document.getElementById('cu-resize-panel').style.height = '340px'; });
  await pass();
  out.resize.scrolled = await read('cu-resize');
  await scroll('cu-resize', 0);
  out.resize.back = await read('cu-resize');
  out.nodes = [before, await nodes()];
  // cu-empty: its content gone; cu-grow: its panel tall enough to hold it all.
  out.empty = { top: await read('cu-empty') };
  await page.evaluate((html) => { document.getElementById('cu-empty').innerHTML = html; }, lines(3));
  await pass();
  out.empty.after = await read('cu-empty');
  out.grow = { top: await read('cu-grow') };
  await page.evaluate(() => { document.getElementById('cu-grow-panel').style.height = '560px'; });
  await pass();
  out.grow.after = await read('cu-grow');
  await browser.close();
  // The browser's own text setting at 32 px: a region typed in rem as the app is (body size,
  // Gradio's line height 1.5), the Tab through the controls in it.
  fs.mkdirSync(`${profile}/Default`, { recursive: true });
  fs.writeFileSync(`${profile}/Default/Preferences`, JSON.stringify({ webkit: { webprefs: { default_font_size: 32, default_fixed_font_size: 26 } } }));
  const big2 = await ENGINE.launchPersistentContext(profile, { viewport: { width: 1700, height: 1000 }, channel: 'chromium', headless: true,
                                                              env: { ...process.env, TMPDIR: sock } });
  const p2 = big2.pages()[0] || await big2.newPage();
  const words = (n) => Array.from({ length: n }, (_, i) => `<p style="margin: 0">Line ${i} of the form.</p>`).join('');
  // Rows as Data locations draws them: a two-line text box with its two buttons beside it.
  const buttons = Array.from({ length: 3 }, (_, i) => `<div style="display: flex; gap: 8px; align-items: flex-start; margin: 8px 0"><textarea rows="2" placeholder="One folder path on the server" style="font: inherit; flex: 1 1 auto; min-width: 0"></textarea><button type="button" style="font: inherit; padding: 0.4rem 1rem">Check ${i}</button><button type="button" style="font: inherit; padding: 0.4rem 1rem">Save ${i}</button></div>`).join('');
  const tpanel = (id, top, body) => `
    <div class="lt-panel" id="${id}-panel" style="position: absolute; left: 20px; top: ${top}px; width: 700px; height: 21rem; display: flex; flex-direction: column; background: #fff">
      <div class="lt-bd" id="${id}" style="flex: 1 1 auto; min-height: 0; overflow: auto; padding: 0 16px; font-size: var(--shep-body-size); line-height: 1.5; scroll-padding-bottom: var(--shep-caret-room)">${body}</div>
      <div class="lt-ft" id="${id}-ft" style="flex: 0 0 auto; height: 60px; border-top: 1px solid #ccc"><button type="button">Start</button></div></div>`;
  await p2.setContent(`<!doctype html><html><head><style>${css}</style></head><body style="margin: 0; background: #f3f4f7">
    <button type="button" id="cu-before2" style="position: absolute; left: 20px; top: 0">Before</button>
    ${tpanel('cu-text', 60, words(8) + buttons + words(20))}
    <script>${js}</script></body></html>`);
  const f2 = () => p2.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  await p2.evaluate(() => window.ShepShell.update()); await f2(); await f2();
  out.text = { root: await p2.evaluate(() => getComputedStyle(document.documentElement).fontSize), focus: [] };
  await p2.focus('#cu-before2');
  for (let k = 0; k < 9; k++) {
    await p2.keyboard.press('Tab');
    await p2.waitForTimeout(150); await f2(); await f2();
    out.text.focus.push(await p2.evaluate(() => {
      const el = document.getElementById('cu-text'), a = document.activeElement, r = el.getBoundingClientRect();
      const top = r.top + el.clientTop, edge = top + el.clientHeight, q = a.getBoundingClientRect();
      const fade = parseFloat(el.style.getPropertyValue('--shep-more-fade')) || 0;
      const shadow = (el) => Math.max(0, ...getComputedStyle(el).boxShadow.split(/,(?![^(]*\))/).filter((p) => /inset/.test(p))
      .map((p) => Math.abs(parseFloat((p.replace(/rgba?\([^)]*\)/, '').match(/-?[\d.]+px/g) || [])[1]) || 0)));
      const cue = !el.hasAttribute('data-shep-more') ? edge : el.hasAttribute('data-shep-more-edge') ? edge - shadow(el) : edge - fade;
      const s = getComputedStyle(a), line = parseFloat(s.lineHeight) || 1.5 * parseFloat(s.fontSize);
      const bottom = a.tagName === 'TEXTAREA' ? q.top + parseFloat(s.borderTopWidth) + parseFloat(s.paddingTop) + line : q.bottom;
      return { inRegion: el.contains(a), words: a.textContent || a.placeholder, top: q.top, bottom, view: [top, edge], cue, fade, more: el.hasAttribute('data-shep-more') };
    }));
  }
  await big2.close();
  console.log(JSON.stringify(out));
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_regions_cue_is_its_own_edge_and_its_cut_is_given_back_as_it_scrolls(tmp_path):
    """**The scroll cue without a reserved row** (LR-S2 §3, 2026-12-08; LR2j, which retired H01's
    chevron and the least band that held it), on a page of its own (`_CUE_EDGE_JS`; Node and
    Playwright, skipped without). The relations, never a symbol:

    - **No row of the cue's own.** A region whose edge falls in its text (``cu-fade``, H01's DR-9
      case) takes no cut: at its top it is as tall as when scrolled, ending on its footer. Where a
      content rule cuts (a lone title, a field box starting in the gap), the room given up holds
      nothing of the cue: no ink in it, no layer on the box it lies in, no node added to the page;
      the cue is the region's own layer (its fade, or the edge cue's inset shadow).
    - **The cue follows the real state.** More below: a cue at the region's foot (a fade, or the
      edge cue); at its end, after a toggle that shuts what overflowed, with its content emptied or
      its panel grown to hold it all: none.
    - **What lies past the edge is reachable** by the wheel, a script's scroll, the keys (Page Down
      and End from a control in it) and Tab, and the field the Tab focuses lies whole in view,
      wholly above where the cue starts, the browser hitting it at its middle; under the browser's
      own 32 px text setting too (``cu-text``: rows as Data locations draws them, a two-line text
      box with two buttons beside it; each control the Tab reaches, its first line or its box,
      above its cue).
    - **The cut is the top state only, kept from H01** (what the chevron's test protected): scrolled
      by a wheel, a script, a key or the focus, the region gives its cut back in the same pass,
      taller by exactly its cut, the footer unmoved; back at its top, its cut again; by way of 1 px
      the cut there is the one at its top, set once; scrolled to its end, one release taking the
      view up by the cut, and where the content runs only 2 px past the region's whole height the
      view stops at 2 px, never at the top; a resize while scrolled leaves no cut, and back at the
      top the cut is the one its new size gives.
    - The region's own scrollbar is never hidden (``scrollbar-width`` stays ``auto``); a scrollbar
      shown proves nothing, so no relation rests on it.
    - **At its top the cue covers no control and no field's own words** (LR-S2 §3; Q-COVER-1 of
      LR2j's review): a button wholly over the line the edge cuts but inside the fade's reach
      (``cu-ctl``), a button the edge cuts (``cu-cutb``) and a field's two-line note whose second
      line the edge cuts (``cu-note``, pilot 1's Device refusal): no control and no line of a
      field's label or note in view lies under the fade, and none is cut by the region's edge;
      scrolled, the region gives its cut back, and at its end it draws no cue.

    Fails at ``df0c96d``: H01's chevron drawn in the room ``cu-big``'s cut gave up (ink there, and
    layers on the box it lies in). The 32 px text part holds at ``df0c96d`` too (its rows end in the
    edge cue there); the focus under the fade that a fixed 32 px room left at that text size is
    reproduced on the real app, by
    `test_a_control_the_focus_brings_into_a_region_is_never_under_its_cue_at_the_doubled_text`.
    Fails at ``d3a9968`` on ``cu-ctl``, ``cu-cutb`` and ``cu-note``: the fade drawn over the button,
    over the cut button and over the note's two lines."""
    import tempfile

    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    css_path, js_path = tmp_path / "page.css", tmp_path / "head.js"
    css_path.write_text(SHELL_CSS, encoding="utf-8")
    js_path.write_text(_page_shell_js(), encoding="utf-8")
    here = tempfile.gettempdir()
    seen = run_node(_CUE_EDGE_JS, tmp_path, str(css_path), str(js_path), str(tmp_path / "profile"),
                    here if len(here) <= 48 else "/tmp")

    def cue_drawn(s, at):
        # More below: the region's own cue at its foot, a fade its mask draws or the edge cue's
        # inset shadow, and never a layer on the box it lies in.
        assert s["more"] and (s["mask"] and s["fade"] > 0) != (s["edge"] and s["shadow"]), at
        assert s["hostImage"] == "none" and s["scrollbar"] != "none", at

    def no_cue(s, at):
        assert not s["more"] and not s["edge"] and s["fade"] == 0 and not s["mask"], at
        assert s["hostImage"] == "none", at

    def released(s, top, at):
        assert s["scrollTop"] > 1 and s["cut"] is None and s["margin"] == "0px", at
        assert s["height"] == top["height"] + int(top["cut"]), at
        assert s["ft"] == top["ft"] and abs(s["bottom"] - top["ft"]) <= 0.5 and s["hostImage"] == "none", at

    big = seen["big"]
    top = big["top"]
    assert int(top["cut"]) > 0 and top["docked"], top
    cue_drawn(top, ("big at its top", top))
    # The room the cut gave up holds nothing of the cue, at its top and back at it.
    assert big["ink"]["n"] == 0 and big["wheelBackInk"]["n"] == 0, big
    released(big["wheel"], top, ("big after a wheel", big["wheel"]))
    released(big["script"], top, ("big after a script's scroll", big["script"]))
    for s, at in ((big["wheel"], "wheel"), (big["script"], "script")):
        cue_drawn(s, (at, s))
    for back, at in ((big["wheelBack"], "wheel"), (big["scriptBack"], "script"), (big["endBack"], "end")):
        assert back["scrollTop"] == 0 and back["cut"] == top["cut"] and back["height"] == top["height"], (at, back)
        cue_drawn(back, (at, back))
    end = big["end"]
    released(end, top, ("big at its end", end))
    assert big["endToggles"] == 1 and end["scrollTop"] == end["max"] == top["max"] - int(top["cut"]), big
    no_cue(end, ("big at its end", end))
    one = big["one"]
    assert one["scrollTop"] == 1 and one["cut"] == top["cut"] and big["oneToggles"] == 1, big
    assert big["zero"]["scrollTop"] == 0 and big["zero"]["cut"] == top["cut"], big

    small = seen["small"]
    assert int(small["top"]["cut"]) > 0 and small["ink"]["n"] == 0, small
    cue_drawn(small["top"], ("small", small))
    released(small["scrolled"], small["top"], ("small scrolled", small))
    no_cue(seen["fits"], ("fits", seen["fits"]))
    assert seen["fits"]["cut"] is None and seen["fits"]["margin"] == "0px", seen["fits"]

    # Its edge in its text: no cut, so no room given up; as tall at its top as scrolled.
    fade = seen["fade"]
    assert fade["top"]["cut"] is None and fade["top"]["margin"] == "0px" and fade["top"]["fade"] > 0, fade
    cue_drawn(fade["top"], ("fade at its top", fade))
    assert fade["scrolled"]["height"] == fade["top"]["height"] and abs(fade["top"]["bottom"] - fade["top"]["ft"]) <= 0.5, fade
    cue_drawn(fade["scrolled"], ("fade scrolled", fade))
    assert fade["end"]["scrollTop"] == fade["end"]["max"] > 0, fade
    no_cue(fade["end"], ("fade at its end", fade))

    edge2 = seen["edge2"]
    assert int(edge2["top"]["cut"]) > 0 and edge2["top"]["max"] - int(edge2["top"]["cut"]) == 2, edge2
    released(edge2["end"], edge2["top"], ("edge2 at its end", edge2))
    assert edge2["toggles"] == 1 and edge2["end"]["scrollTop"] == 2 == edge2["end"]["max"], edge2
    assert edge2["back"]["cut"] == edge2["top"]["cut"] and edge2["back"]["scrollTop"] == 0, edge2

    focus = seen["focus"]
    assert int(focus["top"]["cut"]) > 0, focus
    released(focus["focused"], focus["top"], ("focus", focus))
    field = focus["field"]
    assert field["inRegion"] and field["tag"] == "INPUT" and field["hit"], field
    assert field["view"][0] - 0.5 <= field["top"] and field["bottom"] <= field["cue"] + 0.5, field

    keys = seen["keys"]
    assert keys["top"]["scrollTop"] == 0 and keys["top"]["more"], keys
    assert keys["down"]["scrollTop"] > 0, keys
    assert keys["end"]["scrollTop"] == keys["end"]["max"] > keys["down"]["scrollTop"], keys
    no_cue(keys["end"], ("keys at its end", keys))

    toggle = seen["toggle"]
    no_cue(toggle["shut"], ("toggle shut", toggle))
    cue_drawn(toggle["open"], ("toggle open", toggle))
    no_cue(toggle["shutAgain"], ("toggle shut again", toggle))

    resize = seen["resize"]
    assert int(resize["top"]["cut"]) > 0 and resize["twin"]["cut"] not in (None, resize["top"]["cut"]), resize
    scrolled = resize["scrolled"]
    assert scrolled["scrollTop"] > 1 and scrolled["cut"] is None and scrolled["margin"] == "0px", resize
    assert scrolled["docked"] and abs(scrolled["bottom"] - scrolled["ft"]) <= 0.5, resize
    back = resize["back"]
    assert back["scrollTop"] == 0 and back["cut"] == resize["twin"]["cut"] and back["height"] == resize["twin"]["height"], resize

    for name in ("empty", "grow"):
        case = seen[name]
        cue_drawn(case["top"], (name, case))
        after = case["after"]
        assert after["cut"] is None and after["margin"] == "0px", (name, case)
        no_cue(after, (name, case))
    assert seen["nodes"][0] == seen["nodes"][1], seen["nodes"]

    # At its top the cue covers no control and no field's own words, and the edge cuts none of
    # them; scrolled, the cut is given back; at its end, no cue.
    for name in ("ctl", "cutb", "note"):
        case = seen[name]
        cue_drawn(case["top"], (name, case))
        assert case["cover"] == {"covered": [], "cut": []}, (name, case)
        if case["top"]["cut"]:
            released(case["scrolled"], case["top"], (name, "scrolled", case))
        no_cue(case["end"], (name, "at its end", case))

    # The browser's own 32 px text: each button the Tab reached lies whole in view and above its cue.
    text = seen["text"]
    assert text["root"] == "32px", text
    reached = [f for f in text["focus"] if f["inRegion"]]
    assert len(reached) == 9 and any(f["more"] for f in reached), text
    for f in reached:
        assert f["view"][0] - 0.5 <= f["top"] and f["bottom"] <= f["cue"] + 0.5, (f, text)


#: A page of its own for the cut measured on the foot as the pass leaves it: ten panels, 2 px apart
#: in height (every place a 20 px line can meet the edge), each a region of lines over a foot that is
#: a row of a button and its words (``shep-beside``): one line beside the button while the page rests,
#: then two (a reason does when a phrase arrives beside the next control), so the pass (`besides`)
#: gives them the row's next line and the foot grows.
_CUT_AFTER_BESIDE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const fs = require('fs');
(async () => {
  const [css, js] = [fs.readFileSync(process.argv[2], 'utf8'), fs.readFileSync(process.argv[3], 'utf8')];
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 1700, height: 1100 } })).newPage();
  const lines = Array.from({ length: 40 }, (_, i) => `<p style="margin: 0; line-height: 20px">Line ${i} of the detail.</p>`).join('');
  const panel = (i) => `
    <div id="cb-${i}-panel" style="position: absolute; left: ${20 + (i % 3) * 560}px; top: ${20 + Math.floor(i / 3) * 260}px; width: 520px; height: ${200 + 2 * i}px; display: flex; flex-direction: column; background: #fff">
      <div id="cb-${i}" style="flex: 1 1 auto; min-height: 0; overflow: auto; padding: 0 16px">${lines}</div>
      <div id="cb-${i}-ft" class="shep-beside-row" style="display: flex; flex: 0 0 auto; padding: 6px 16px; border-top: 1px solid #ccc">
        <button type="button" style="height: 37px">Load</button>
        <div class="shep-beside" style="line-height: 20px">No usable GPU here</div></div></div>`;
  await page.setContent(`<!doctype html><html><head><style>${css}</style></head><body style="margin: 0; font: 15px/20px sans-serif; background: #f3f4f7">
    ${Array.from({ length: 10 }, (_, i) => panel(i)).join('')}<script>${js}</script></body></html>`);
  const frames = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  // The page laid out and at rest (each region watched since), then the words grow to two lines,
  // as a reason does when a phrase arrives beside the next control: the page's own change, one pass.
  await page.evaluate(() => window.ShepShell.update());
  for (let k = 0; k < 6; k++) { await frames(); }
  const before = await page.evaluate(() => [...document.querySelectorAll('.shep-beside')].map((w) => w.hasAttribute('data-shep-own-line')));
  await page.evaluate(() => { for (const w of document.querySelectorAll('.shep-beside')) { w.innerHTML = 'No usable GPU here,<br>so this model is not loaded'; } });
  for (let k = 0; k < 6; k++) { await frames(); }
  const out = await page.evaluate(() => Array.from({ length: 10 }, (_, i) => {
    const el = document.getElementById('cb-' + i), r = el.getBoundingClientRect();
    const edge = r.top + el.clientTop + el.clientHeight, words = document.querySelector('#cb-' + i + '-ft .shep-beside');
    const button = document.querySelector('#cb-' + i + '-ft button').getBoundingClientRect(), w = words.getBoundingClientRect();
    // The text line boxes the edge cuts, each with how much of it shows over the edge.
    const cut = [], walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), range = document.createRange();
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      if (!n.data.trim()) { continue; }
      range.selectNodeContents(n);
      for (const q of range.getClientRects()) {
        if (q.top < edge - 0.5 && q.bottom > edge + 0.5) { cut.push([n.data.trim(), edge - q.top, q.height]); }
      }
    }
    return { i, scrollTop: el.scrollTop, cutAttr: el.getAttribute('data-shep-more-cut'), own: words.hasAttribute('data-shep-own-line'),
             under: w.top >= button.bottom - 0.5, cut };
  }));
  console.log(JSON.stringify({ before, out }));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_regions_cut_is_measured_on_its_foot_as_the_pass_leaves_it(tmp_path):
    """**A cut measured on the foot as drawn** (checkpoint A's browser regression, 2026-12-08): the
    pass (`layout`) gives the words beside a foot's control the row's next line (`besides`) and
    measures each region's cut (`cues`); measured first, the cut was the one for the foot before
    its words moved, the foot grew under the region, and nothing in that pass looked at the region
    again, so its edge cut a line showing a sliver of it until some other change laid the page out
    (Models' detail at 1850 x 960 with no transfer folder: Load's reason on its own line, the
    detail's warning line 4 of its 18 px over the edge, in the Models package walk). On a page of
    its own (`_CUT_AFTER_BESIDE_JS`; Node and Playwright, skipped without), the page at rest, then the
    words beside each foot's button grown to two lines and nothing else: in each of ten panels (every
    place a line can meet the edge) the words took their own line under the button, and no line the
    region's edge cuts shows less than half of itself.
    Fails at ``936208f`` (the cut measured before the words moved)."""
    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    css_path, js_path = tmp_path / "page.css", tmp_path / "head.js"
    css_path.write_text(SHELL_CSS, encoding="utf-8")
    js_path.write_text(_page_shell_js(), encoding="utf-8")
    seen = run_node(_CUT_AFTER_BESIDE_JS, tmp_path, str(css_path), str(js_path))
    assert seen["before"] == [False] * 10 and len(seen["out"]) == 10, seen
    for case in seen["out"]:
        assert case["scrollTop"] == 0 and case["own"] and case["under"], case
        assert all(shown >= height / 2 - 0.5 for _, shown, height in case["cut"]), case


#: A page of its own for a bar's group whose words stand beside its control on two lines: action
#: feet as Datasets' Workspaces side draws its own (a ``shep-panel-ft shep-bar`` of two groups, an
#: action and its words, then another action), at bar widths from where the group's line holds its
#: words beside the action on two lines to where it holds them on one. Each foot is laid out by the
#: pass (`ShepShell.layOut`) six times over, with nothing else changed between passes.
_GROUP_WORDS_PASSES_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const fs = require('fs');
(async () => {
  const [css, js] = [fs.readFileSync(process.argv[2], 'utf8'), fs.readFileSync(process.argv[3], 'utf8')];
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 1200, height: 900 } })).newPage();
  // Each foot's words: a sentence longer than its measure (16em, as a panel's paragraph is capped),
  // which stands beside the action on two lines wherever the group's line holds the measure, and,
  // in the last foot, a short one that stands beside it on one.
  const long = 'Choose a workspace that holds a built version first', short = 'Not built yet';
  const widths = [360, 440, 480, 520, 560, 600, 640, 720, 900, 900];
  const foot = (w, i) => `
    <div id="gp-${i}" class="shep-panel-ft shep-bar" style="width: ${w}px; margin: 0 0 24px 20px; background: #fff">
      <div class="shep-grp" style="display: flex"><button type="button" class="lg">Use for training ›</button>
        <div class="shep-beside"><p class="shep-reason" style="max-width: 16em">${i === widths.length - 1 ? short : long}</p></div></div>
      <div class="shep-grp" style="display: flex"><button type="button" class="lg">Export…</button></div></div>`;
  // Each group a flex row, as Gradio draws a ``gr.Row``.
  await page.setContent(`<!doctype html><html><head><style>${css}</style></head><body style="margin: 0; font: 15px/20px sans-serif; background: #f3f4f7">
    ${widths.map(foot).join('')}<script>${js}</script></body></html>`);
  const read = () => page.evaluate((n) => Array.from({ length: n }, (_, i) => {
    const grp = document.querySelector('#gp-' + i + ' > .shep-grp'), words = grp.querySelector('.shep-beside');
    const b = grp.querySelector('button').getBoundingClientRect(), w = words.getBoundingClientRect();
    return { narrow: grp.hasAttribute('data-shep-narrow'), own: words.hasAttribute('data-shep-own-line'),
             under: w.top >= b.bottom - 0.5, height: Math.round(document.getElementById('gp-' + i).getBoundingClientRect().height) };
  }), widths.length);
  // Before any pass: the words beside the action, and on how many lines (the case each width is).
  const lines = await page.evaluate((n) => Array.from({ length: n }, (_, i) => {
    const p = document.querySelector('#gp-' + i + ' .shep-reason'), r = document.createRange();
    r.selectNodeContents(p); const tops = new Set([...r.getClientRects()].map((q) => Math.round(q.top)));
    const b = document.querySelector('#gp-' + i + ' button').getBoundingClientRect(), w = p.getBoundingClientRect();
    return { beside: w.top < b.bottom - 1 && w.bottom > b.top + 1, lines: tops.size };
  }), widths.length);
  const passes = [];
  for (let k = 0; k < 6; k++) { await page.evaluate(() => window.ShepShell.layOut()); passes.push(await read()); }
  console.log(JSON.stringify({ widths, lines, passes }));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_bar_groups_words_on_two_lines_take_their_own_line_once_and_hold_still(tmp_path):
    """**One layout, pass after pass** (checkpoint A's browser regression, 2026-12-08): a bar's group
    is marked stacked by the pass where its items wrap (`fits`), and the words beside a control take
    their row's next line where they stand beside it on two lines (`besides`); the group was judged
    with its words' own line on, so a group whose words stood beside its action on two lines was
    marked stacked for the line the words were given, `besides` then found the words under the
    action and took the line back, and each pass undid the last: Datasets' Workspaces side foot (Use
    for training and its words) never held still at 1100 x 1050, 1050 x 1100, 1080 x 1920 and
    1440 x 2560 (the Datasets walk's ``settle`` lines, partial-workspaces and partial-served). On a
    page of its own (`_GROUP_WORDS_PASSES_JS`; Node and Playwright, skipped without), at every bar
    width the pass gives the same marks and the same foot on each of six passes; where the words
    stood beside the action on two lines they are on their own line under it, the group not stacked
    (it fits its line); where one line held them, nothing is marked.
    Fails at ``3baab1a`` (the marks alternate from the second pass on)."""
    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    css_path, js_path = tmp_path / "page.css", tmp_path / "head.js"
    css_path.write_text(SHELL_CSS, encoding="utf-8")
    js_path.write_text(_page_shell_js(), encoding="utf-8")
    seen = run_node(_GROUP_WORDS_PASSES_JS, tmp_path, str(css_path), str(js_path))
    lines, passes = seen["lines"], seen["passes"]
    # The page holds both cases: words beside the action on two lines, and on one.
    assert any(c["beside"] and c["lines"] >= 2 for c in lines), lines
    assert any(c["beside"] and c["lines"] == 1 for c in lines), lines
    for i, width in enumerate(seen["widths"]):
        each = [p[i] for p in passes]
        assert all(p == each[0] for p in each), (width, lines[i], each)
        if lines[i]["beside"] and lines[i]["lines"] >= 2:
            assert each[0]["own"] and each[0]["under"] and not each[0]["narrow"], (width, each[0])
        elif lines[i]["beside"]:
            assert not each[0]["own"] and not each[0]["narrow"], (width, each[0])


def test_the_scroll_cue_lives_on_the_region_and_its_scrollbar_is_never_hidden():
    """LR-S2 §3 (2026-12-08; LR2j) in the style sheet: every rule drawn for a region's scroll cue
    (a selector naming one of the pass's cue marks, ``data-shep-more…``) draws on the region itself,
    its mask or an inset shadow, never a background image, a pseudo-element or an outset shadow
    that would lie outside it or reserve room beside it; no rule of the shared sheet hides a
    scrollbar (where more lies, the region's own scrollbar may show where the system draws one,
    LR-S2's clearer cue; that it is set proves nothing, so this is the only check made of it); and
    the room the shared rule keeps under what a region brings into view grows with the reader's
    text (its size in the body size, never px: under the browser's 32 px text a fixed 32 px left
    a focused control under a fade of about 68 px, the stand-in's regression). Fails at
    ``df0c96d`` on ``--shep-caret-room: 32px`` alone: H01's chevron was painted by the shell's
    script into the host's inline style, which no rule of the sheet shows, so the stand-in and the
    real-app tests are the ones that catch a chevron painted so; this one catches the caret room in
    px, a cue a sheet rule draws outside the region, and a hidden scrollbar (Q-DOC-2 of the
    review)."""
    from src.webui.style import SHELL_CSS

    flat = re.sub(r"/\*.*?\*/", "", SHELL_CSS, flags=re.S)
    rules = re.findall(r"([^{}]+)\{([^{}]*)\}", flat)
    drawn = [(sel.strip(), body) for sel, body in rules if "data-shep-more" in sel]
    assert drawn
    for sel, body in drawn:
        assert "::" not in sel, sel
        props = {k.strip(): v.strip() for k, v in re.findall(r"([-a-z]+)\s*:\s*([^;]+)", body)}
        for name, value in props.items():
            # A ground cleared so the cue shows through (a field's box across the edge, question 10)
            # draws nothing; any other background would be drawn by the cue.
            cleared = name == "background-color" and value.startswith("transparent")
            assert (cleared or not name.startswith("background")) and name not in ("content", "outline", "margin", "padding"), (sel, name)
            if name == "box-shadow":
                assert all(part.strip().startswith("inset") for part in re.split(r",(?![^(]*\))", value.replace("!important", ""))), (sel, value)
    assert not re.search(r"scrollbar-width\s*:\s*none", flat)
    assert not re.search(r"::-webkit-scrollbar[^{]*\{[^}]*display\s*:\s*none", flat)
    room = dict(re.findall(r"(--shep-caret-room)\s*:\s*([^;]+);", flat))["--shep-caret-room"]
    assert "px" not in re.sub(r"var\([^)]*\)", "", room) and "var(--shep-body-size)" in room, room


def test_the_training_parameters_start_as_the_readers_choice_and_their_own_fold_wins_when_stacked(built):
    """R-60: at 960 x 960 (stacked) the full Parameters panel pushed the run
    view's first plot below the fold (page scroll 1386 px). Stacked, the
    parameters then started folded under their title, "Show" opening them (its
    ``aria-expanded``, which the style sheet reads); side by side the body is
    always shown and the toggle is not. Measured on the demo workspace at
    960 x 960: the first plot at y 607-867, the page not scrolled.
    The owner's D9 of 2026-11-25: stacked, the body is built shown ("Hide",
    ``aria-expanded="true"``) and only the reader folds it. The owner's revision
    of the same day: how it starts is each reader's choice in ⚙ Settings ›
    Display (`display`, read in the head before anything is painted): the
    header's script sets the button from it as it loads (Shown shown, Folded and
    Automatic folded), and under Automatic the fold by the room decides after
    the page's first answers (``ANSWERED_JS``, the page open's last step; the
    shell's ``ShepShell.layOut`` for its measure), the run view held invisible
    in its place until then (`PLACED_ATTR`, at most `HOLD_MOST_MS`). The
    reader's click (Enter and Space on the button) wins: nothing decides again
    once they used it. The style sheet folds the body on the button's
    ``aria-expanded`` stacked only, and on the choice alone while the header is
    not drawn; it hides the button side by side (the browser tests are
    `test_training_page.py`'s)."""
    from src.webui.components import display
    from src.webui.components import training_console as tc

    demo, _ctx = built
    head = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "shep-train-params-hd")
    assert ('<button type="button" class="shep-link shep-train-fold" aria-expanded="true" '
            'aria-controls="shep-train-params-bd">Hide</button>') in head.value
    assert tc.FOLD_JS in head.js_on_load
    assert re.findall(r"addEventListener\('([\w-]+)'", tc.FOLD_JS) == [
        "pointerdown", "keydown", "click", display.PARAMS_EVENT, "resize"]
    assert "show(b, choice() === 'shown')" in tc.FOLD_JS
    assert "show(b, b.getAttribute('aria-expanded') !== 'true');" in tc.FOLD_JS
    assert "if (pressed || !b) { return; }" in tc.FOLD_JS
    assert f"setTimeout(atMost, {tc.HOLD_MOST_MS})" in tc.FOLD_JS and "function atMost()" in tc.FOLD_JS
    assert tc.ANSWERED_ATTR in tc.ANSWERED_JS and "window.ShepShell.layOut()" in tc.FOLD_JS
    assert "layOut: layout," in shell.SHELL_HEAD
    stacked = stack(tc.PAGE_CSS)
    assert ('#shep-train-params:has(.shep-train-fold[aria-expanded="false"]) > #shep-train-params-bd '
            "{ display: none !important; }") in stacked
    assert (f'&:is([{display.PARAMS_ATTR}="folded"], [{display.PARAMS_ATTR}="auto"]) {tc._PAGE} '
            "#shep-train-params:not(:has(.shep-train-fold)) > #shep-train-params-bd "
            "{ display: none !important; }") in stacked
    assert (f'&[{display.PARAMS_ATTR}="auto"] {tc._PAGE} #shep-train-page:not([{tc.PLACED_ATTR}]) '
            "#shep-train-runview { visibility: hidden; }") in stacked
    assert ".shep-train-fold { display: none; }" in side(tc.PAGE_CSS)
    assert display.PARAMS_ATTR not in side(tc.PAGE_CSS)


# --------------------------------------------------------------------------- the tab groups and the go link
def test_the_tab_groups_flatten_to_the_research_pages_and_their_style_is_generated():
    """The owner's decision of 2026-11-22: "Datasets │ Training Fine-tune │
    Test Models", a grouping drawn by position, never a stage (`STAGES` and
    the tablist's name are unchanged) and never a node of the tablist: each
    later group's first tab keeps a gap (`TAB_GROUP_GAP`) in whose middle an
    empty ``::before`` draws the separator, through the documented
    ``<elem_id>-button`` ids only; no role, tab stop or text is added. Drawn
    only while the tabs sit on one line (the skill's §3): with no draw floor
    (LR2g) the row wraps at 320 CSS px, and a row the layout pass marked
    wrapped (``data-shep-tabs-wrapped``, its ``tabLines``) draws no separator,
    so no line starts with one; the gap stays (the design review of LR2, DR-3;
    in a browser: `test_no_header_element_covers_a_tab_at_any_width`). A
    line the pass finds led by a group's first tab has its tabs marked
    (``data-shep-tab-pull``) and drawn moved back by the gap, a transform, so
    it starts on the row's edge and nothing wraps elsewhere (the recheck's
    RC-DR3-1)."""
    from src.webui.app import dashboard_head

    assert tuple(page for group in shell.TAB_GROUPS for page in group) == shell.RESEARCH_PAGES
    assert shell.TAB_GROUPS == (("datasets",), ("training", "finetune"), ("test", "models"))
    css = shell.TAB_GROUP_CSS
    assert css in dashboard_head()
    for first in ("training", "test"):
        tab = f"#shep-research-nav > .tab-wrapper > .tab-container > #shep-page-{first}-button"
        assert f"{tab} {{ position: relative; margin-inline-start: var(--shep-tabgroup-gap) !important; }}" in css
        sep = _rule(css, f"{tab}::before")
        assert 'content: ""' in sep and "pointer-events: none" in sep and "width: 1px" in sep
    assert "#shep-page-datasets-button" not in css and "#shep-page-finetune-button" not in css
    pull = ("#shep-research-nav > .tab-wrapper > .tab-container[data-shep-tabs-wrapped] > "
            "button[data-shep-tab-pull]")
    assert _rule(css, pull).strip() == "transform: translateX(calc(var(--shep-tabgroup-gap) * -1));", css
    assert "TAB_PULL = 'data-shep-tab-pull'" in shell.SHELL_HEAD
    assert not re.search(r"role|tabindex|content: \"[^\"]", css)
    for first in ("training", "test"):
        wrapped = (f"#shep-research-nav > .tab-wrapper > .tab-container[data-shep-tabs-wrapped] > "
                   f"#shep-page-{first}-button::before")
        assert _rule(css, wrapped).strip() == "display: none;", css
    assert css.count("display: none") == 2 and "var TABS_WRAPPED = 'data-shep-tabs-wrapped'" in shell.SHELL_HEAD
    assert "tabLines();" in shell.SHELL_HEAD[shell.SHELL_HEAD.index("function layout()"):]


def test_words_beside_a_control_take_their_own_line_when_they_would_take_two_lines():
    """The display floor's walk at 2560 x 1440 (the owner's decision of 2026-11-23): Training's
    "Set by you: nothing. The run takes the reference values…" stood beside Reset to reference
    on two lines (the ``beside`` rule): its box's basis was its words' one line, but a panel's
    prose is capped at the measure, so in the wide row the measure and the button fitted side
    by side and the sentence wrapped there. The shell's layout pass now marks words of a
    ``shep-beside-row`` that stand beside a control on two lines or more
    (``data-shep-own-line``), measured with the mark off (put back before anything is painted),
    and they take the row's next line. What the browser draws is the layout walk's
    (`test_every_page_of_every_state_has_no_layout_finding` at 2560 x 1440). Models' foot is
    such a row since LR3b (its grid's cell of words, ``shep-beside-cell``, and its own measure
    went with the grid); its walk is
    `test_webui_models_export.py::test_every_models_package_state_has_no_layout_finding`."""
    from src.webui.style import SHELL_CSS

    head = shell.SHELL_HEAD
    besides = head[head.index("function besides()"):head.index("function layout()")]
    off, measure, back = (besides.index("box.removeAttribute(OWN_LINE)"), besides.index("lines(box) > 1"),
                          besides.index("box.setAttribute(OWN_LINE, '')"))
    assert off < measure < back
    # Every container's words, never one row class's (LR2c).
    assert "document.querySelectorAll('.shep-beside')" in besides
    assert "own = beside && lines(box) > 1;" in besides
    assert "    besides();" in head[head.index("function layout()"):]
    assert (".shep-beside-row > .shep-beside[data-shep-own-line],\n"
            ":is(.row, .shep-bar, .shep-grp, .shep-panel-ft) > .shep-beside[data-shep-own-line] "
            "{ flex-basis: 100% !important; }") in SHELL_CSS


#: **LR2c's harness: the shared bar, groups, foot and words under §5.1's conditions** (the PLAN's
#: LR2c; the skill's §2 "When room runs out"). A page of its own built from the shared style sheet
#: (`help.HELP_CSS`, `style.SHELL_CSS`), the shell's head script (`_page_shell_js`) and the walk's
#: own measures (`LOOK_JS`), with Gradio's row, column and button stood in, and every phrase drawn
#: by the product's renderer (`renderers.reason_phrase`): two panels side by side while they fit
#: (sized in rem, the harness's own); in the main one a bar with a search group ("Search", its box,
#: Clear) and an end group of three actions, the primary first, the last longer than its line at
#: 320 px; a phrase under its control from the row's start and over a field label's ⓘ (T1 and T4's
#: meeting: Load's and Start's phrases, 20 px tall, met a ⓘ); a foot with two dimmed controls,
#: each one's words right after it (A7's rule: the shared row, its words its last item), then Reset
#: and a sentence longer than its measure after it; and in the aside a button alone in its row,
#: longer than its line at 320 px, and a foot alike (Use for training › with a phrase longer than
#: its line under 200 % text, Export…). Each stop is one §5.1 condition
#: against the baseline (1280 x 720), named with how it was produced: the reflow at 320 CSS px
#: (an equivalent window, 1280 x 720 at 400 %) and 200 % text (the browser's default font size,
#: Chromium's profile preference); the sans text is DejaVu Sans at every stop (an injected style,
#: `conditions.DEJAVU_CSS`: the page serves no Plex). The baseline's window then narrows to 320 with
#: a search typed and selected and Continue… focused, to read what the reflow keeps.
_GIVE_WAY_JS = r"""
const fs = require('fs'), path = require('path');
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const [css, js, look] = [process.argv[2], process.argv[3], process.argv[4]].map((p) => fs.readFileSync(p, 'utf8'));
const P = JSON.parse(fs.readFileSync(process.argv[5], 'utf8')), shots = process.argv[6], tmp = process.argv[7];
// Gradio 6.30's row, column, block and button, stood in (their own style sheets are scoped).
const GR = `
  body { margin: 0; background: #fff; }
  .gradio-container { font-size: var(--shep-body-size); line-height: 1.3; color: #1f2430; }
  .gradio-container .row { display: flex; flex-flow: row wrap; gap: 16px; }
  .gradio-container .column { display: flex; flex-direction: column; gap: 16px; min-width: 0; }
  .gradio-container button { font: inherit; line-height: 1.3; border: 1px solid #c9cdd4; border-radius: 6px; background: #fff; }
  .gradio-container button.lg { padding: 8px 16px; min-width: min(160px, 100%); }
  .gradio-container button.primary { background: #3451b2; color: #fff; }
  .gradio-container .block { min-width: 0; }
  .gradio-container input[type=text] { font: inherit; padding: 6px 8px; border: 1px solid #9aa0aa; border-radius: 6px; width: 100%; box-sizing: border-box; }
  #gw-page { padding: 16px; align-items: flex-start; }
  #gw-page > #gw-main { flex: 2 1 22rem; }
  #gw-page > #gw-side { flex: 1 1 14rem; }
  .gw-t1 { display: flex; flex-direction: column; align-items: flex-start; gap: 2px; }
  .gw-t1 > p { margin: 0; }
`;
const block = (id, html, cls = '') => `<div class="block ${cls}" id="${id}"><div class="html-container"><div class="prose">${html}</div></div></div>`;
const BODY = `<div class="gradio-container"><main class="contain">
 <div id="shep-help-texts" class="shep-help-texts">${P.helps}</div>
 <div class="row" id="gw-page">
  <div class="column shep-panel" id="gw-main">
   <div class="shep-panel-hd"><h2>Models</h2></div>
   <div class="column shep-panel-bd" id="gw-body">
    <div class="row shep-bar" id="gw-bar">
     <div class="row shep-grp shep-search-row shep-grp-grow" id="gw-search">
      ${block('gw-search-lbl', '<span class="shep-search-lbl">Search</span>')}
      <div class="block shep-w-search" id="gw-search-box"><label><span class="shep-vh">Search the models</span><input type="text" id="gw-search-in" placeholder="Name, task or fingerprint"></label></div>
      <button class="lg secondary" id="gw-clear">Clear</button>
     </div>
     <div class="row shep-grp shep-grp-end" id="gw-acts">
      <button class="lg primary" id="gw-start">▸ Start training</button>
      <button class="lg secondary" id="gw-cont">Continue…</button>
      <button class="lg secondary" id="gw-export">Export with its workspace and its test results…</button>
     </div>
    </div>
    <div class="row" id="gw-load-row"><button class="lg secondary" id="gw-load" disabled>Load this model</button></div>
    <div class="gw-t1" id="gw-t1">
     <p>${P.load}</p>
     <p><button type="button" class="shep-i" id="gw-t1-help" aria-label="Help: Validation (Trainer)">i</button></p>
     <p>Validation (Trainer)</p>
    </div>
   </div>
   <div class="row shep-panel-ft" id="gw-foot">
    <button class="lg secondary" id="gw-new" disabled>New workspace…</button>
    ${block('gw-new-note', P.new, 'shep-beside')}
    <button class="lg secondary" id="gw-import" disabled>Import package…</button>
    ${block('gw-import-note', P.imp, 'shep-beside')}
    <button class="lg secondary" id="gw-reset">Reset to reference</button>
    ${block('gw-set-note', `<p>${P.set}</p>`, 'shep-beside')}
   </div>
  </div>
  <div class="column shep-panel" id="gw-side">
   <div class="shep-panel-hd"><h2>Details</h2></div>
   <div class="column shep-panel-bd"><p>The workspace chosen, its versions and roles.</p>
    <div class="row" id="gw-long-row"><button class="lg secondary" id="gw-long">${P.long}</button></div></div>
   <div class="row shep-panel-ft" id="gw-side-foot">
    <button class="lg primary" id="gw-use" disabled>Use for training ›</button>
    ${block('gw-use-note', P.use, 'shep-beside')}
    <button class="lg secondary" id="gw-export2" disabled>Export…</button>
    ${block('gw-export2-note', P.exp, 'shep-beside')}
   </div>
  </div>
 </div>
</main></div>`;
const STOPS = [
  { name: 'baseline', size: '1280x720', w: 1280, h: 720, scale: 1, produced: 'served as is' },
  { name: 'reflow-320', size: '320x180', w: 320, h: 180, scale: 4, produced: 'equivalent window' },
  { name: 'text-200', size: '1280x720', w: 1280, h: 720, scale: 1, font: 32, produced: 'browser text setting' },
];
// What the walk reads at a stop (`LOOK_JS`), and the boxes the declared forms are read from.
const READ = async () => {
  const c = window.__shepLook.check(), rel = await window.__shepLook.relations();
  const box = (e) => { const r = e.getBoundingClientRect(); return { l: r.left, t: r.top, r: r.right, b: r.bottom, w: r.width, h: r.height }; };
  const inner = (e) => { const r = e.getBoundingClientRect(), s = getComputedStyle(e);
    return { l: r.left + parseFloat(s.borderLeftWidth) + parseFloat(s.paddingLeft),
             r: r.right - parseFloat(s.borderRightWidth) - parseFloat(s.paddingRight) }; };
  const lines = (e) => { const range = document.createRange(); range.selectNodeContents(e);
    const tops = [...range.getClientRects()].filter((q) => q.width > 0.5).map((q) => Math.round(q.top));
    return new Set(tops).size; };
  // Its words on one line, read in place (its own style for the read alone, put back at once).
  const one = (e) => { const kept = e.getAttribute('style');
    e.setAttribute('style', (kept ? kept + ';' : '') + 'white-space:nowrap !important;width:max-content !important;max-width:none !important');
    const w = e.getBoundingClientRect().width;
    if (kept === null) { e.removeAttribute('style'); } else { e.setAttribute('style', kept); }
    return w; };
  const group = (id) => [...document.getElementById(id).children].map((k) => ({ id: k.id, ...box(k),
    // A box's floor: its width role's basis, which its minimum also is (`style.py`'s ``shep-w-search``).
    min: parseFloat(getComputedStyle(k).flexBasis) || 0, gap: parseFloat(getComputedStyle(k.parentElement).columnGap) || 0 }));
  // Where its words end: the right edge of their own boxes (never past its box or its row).
  const ends = (e) => { const range = document.createRange(); range.selectNodeContents(e);
    return Math.max(...[...range.getClientRects()].filter((q) => q.width > 0.5).map((q) => q.right)); };
  const said = (id) => { const e = document.getElementById(id); return { ...box(e), lines: lines(e), one: one(e), ends: ends(e),
    row: inner(e.closest('.row')), control: box(document.getElementById(e.getAttribute('data-for'))) }; };
  const buttons = {};
  for (const b of document.querySelectorAll('.gradio-container button.lg')) {
    buttons[b.id] = { ...box(b), lines: lines(b), one: one(b), ends: ends(b), row: inner(b.parentElement) };
  }
  const set = document.getElementById('gw-set-note');
  return { overX: c.overX, layout: c.layout, relations: rel, medium: parseFloat(getComputedStyle(document.documentElement).fontSize),
           bar: inner(document.getElementById('gw-bar')), search: group('gw-search'), acts: group('gw-acts'),
           marks: { search: document.getElementById('gw-search').hasAttribute('data-shep-narrow'),
                    acts: document.getElementById('gw-acts').hasAttribute('data-shep-narrow') },
           phrases: Object.fromEntries(['shep-why-gw-new', 'shep-why-gw-import', 'shep-why-gw-use', 'shep-why-gw-export2']
             .map((id) => [id, said(id)])), buttons,
           sentence: { ...box(set), lines: lines(set), ends: ends(set), row: inner(set.parentElement),
                       control: box(document.getElementById('gw-reset')), own: set.hasAttribute('data-shep-own-line') } };
};
(async () => {
  const out = {};
  for (const stop of STOPS) {
    let browser = null, ctx;
    const opts = { viewport: { width: stop.w, height: stop.h }, deviceScaleFactor: stop.scale };
    if (stop.font) {
      // The browser's own default font size (LR1e's method: its full build reads the profile's
      // Preferences in headless mode), its singleton socket in a short temporary folder.
      const profile = fs.mkdtempSync(path.join(tmp, 'profile-'));
      fs.mkdirSync(path.join(profile, 'Default'));
      fs.writeFileSync(path.join(profile, 'Default', 'Preferences'), JSON.stringify({ webkit: { webprefs: {
        default_font_size: stop.font, default_fixed_font_size: Math.round(stop.font * 13 / 16) } } }));
      ctx = await ENGINE.launchPersistentContext(profile, { ...opts, channel: 'chromium', headless: true,
                                                            env: { ...process.env, TMPDIR: '/tmp' } });
    } else {
      browser = await ENGINE.launch();
      ctx = await browser.newContext(opts);
    }
    const page = ctx.pages()[0] || await ctx.newPage();
    await page.setContent(`<!doctype html><html><head><style>${css}</style><style>${GR}</style><style>${P.dejavu}</style></head>`
      + `<body>${BODY}<script>${js}</script></body></html>`);
    // A change of the page's nodes, as the dashboard's own make: each phrase's tie is drawn.
    await page.evaluate(() => { const i = document.createElement('i'); document.body.appendChild(i); i.remove(); });
    const pass = async () => { await page.evaluate(() => window.ShepShell.update());
      await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))); };
    await pass(); await pass();
    await page.addScriptTag({ content: look });
    out[stop.name] = { size: stop.size, produced: stop.produced, ...(await page.evaluate(READ)) };
    if (shots) { await page.screenshot({ path: path.join(shots, `${stop.name}.png`), fullPage: true }); }
    if (stop.name === 'baseline') {
      // The reflow keeps what the reader typed and chose, and the focus (LR-D2): a search typed and
      // selected, Continue… focused, the window narrowed to the reflow's width.
      await page.fill('#gw-search-in', 'disease run');
      await page.evaluate(() => { const i = document.getElementById('gw-search-in'); i.setSelectionRange(2, 7); });
      await page.focus('#gw-cont');
      await page.setViewportSize({ width: 320, height: 180 });
      await pass(); await pass();
      out.reflow = await page.evaluate(() => { const i = document.getElementById('gw-search-in');
        return { focus: document.activeElement.id, value: i.value, selection: [i.selectionStart, i.selectionEnd],
                 narrow: document.getElementById('gw-acts').hasAttribute('data-shep-narrow') }; });
    }
    await ctx.close();
    if (browser) { await browser.close(); }
  }
  console.log(JSON.stringify(out));
})().catch((e) => { console.error(e); process.exit(1); });
"""


def _give_way_parts():
    """The harness's phrases, drawn by the product's renderer (`renderers.reason_phrase`), the
    help text the no-GPU phrase opens, and the DejaVu condition's style (`conditions.DEJAVU_CSS`)."""
    from src.webui.components import renderers as r
    from tests.fixtures.conditions import DEJAVU_CSS

    reason = r.REASONS["no_gpu"]
    return {"new": r.reason_phrase("sources_dir", control="gw-new"),
            "imp": r.reason_phrase("transfer_dir", control="gw-import"),
            "use": r.reason_phrase("workspaces_root_unusable", control="gw-use"),
            "exp": r.reason_phrase("transfer_dir", control="gw-export2"),
            "load": r.reason_phrase("no_gpu", control="gw-load"),
            "set": "Set by you: nothing. The run takes the reference values of its recipe, each one shown in its own field.",
            "long": "Copy this workspace to the transfer folder…",
            "helps": f'<div id="{reason.ref}">No GPU this server can use is visible: training runs on the CPU.</div>',
            "dejavu": DEJAVU_CSS}


@pytest.fixture(scope="module")
def give_way_seen(tmp_path_factory):
    """`_GIVE_WAY_JS`' three stops and the reflow, once for the module (Node and Playwright,
    skipped without); its screenshots in the temporary folder's ``shots``."""
    from src.webui.components.help import HELP_CSS
    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import LOOK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    tmp = tmp_path_factory.mktemp("give-way")
    shots = tmp / "shots"
    shots.mkdir()
    files = {"css": HELP_CSS + SHELL_CSS, "js": _page_shell_js(), "look": LOOK_JS,
             "parts": json.dumps(_give_way_parts())}
    for name, text in files.items():
        (tmp / name).write_text(text, encoding="utf-8")
    return run_node(_GIVE_WAY_JS, tmp, *(str(tmp / n) for n in files), str(shots), str(tmp), timeout=300)


def test_a_group_and_the_words_beside_a_control_give_way_whole_under_the_standard_conditions(give_way_seen):
    """**LR2c, the overflow strategy** (the PLAN's §7 LR2c and §3.2 R1 and R5; LR-D2, LR-E3; the
    skill's §2 "When room runs out" and "Bars wrap groups whole"), read by the LR1 gate's own rules
    on `_GIVE_WAY_JS`' page at §5.1's conditions (the baseline, the reflow at 320 CSS px, 200 %
    text; DejaVu Sans):

    - **the gate holds**: no page sideways scroll (``page-sideways``), nothing cut by its panel
      (``clipped``) or drawn past the window where nothing scrolls to it (``in-view``), nothing over
      another (``overlap``), every dimmed control's words next to it in reading order and seen with
      it (``adjacency``) and on its line or within its height under it (``reason-place``, the
      visual class's reading by place, held here because this page draws nothing else), every
      pointer target at WCAG 2.5.8's size or spaced (``target-size``). At ``f660010`` the reflow cut the actions, Clear, the search box and every foot's phrases
      (buttons and groups ``nowrap``, R1; the phrase ``nowrap``, R5), 200 % text cut "Export with
      its workspace…", and the baseline's phrase (19 px tall) met the ⓘ over it (T1, T4);
    - **words drop whole under their group** (by the browser's own wrap): each phrase stands on its
      control's line or on a line of its own under it, from its row's start; **it wraps at its
      spaces only where no line of its own holds it**, and **so does a button**;
    - **a group alone wider than its line stacks inside itself** (the pass's mark, as a choice
      group's): the actions one a line in reading order, the primary first; "Search" above its
      box with Clear on the box's line; while the line holds a group, it is one line;
    - **the reflow keeps** the search typed, its selection and the focus (LR-D2: no input,
      selection or focus lost to a change of room).

    Fails at ``f660010`` (the gate's lines above); its screenshots are the test's temporary
    ``give-way*/shots``."""
    from tests.fixtures.browser import layout_findings

    seen = give_way_seen
    gate = ("clipped", "in-view", "overlap", "adjacency", "reason-place", "target-size")
    lines = []
    for name in ("baseline", "reflow-320", "text-200"):
        stop = seen[name]
        where = f"{name} {stop['size']} ({stop['produced']})"
        if stop["overX"] > 0:
            lines.append(f"{where}: page-sideways: the page scrolls sideways by {stop['overX']} px")
        walked = {"size": stop["size"], "page": "harness", "tag": name,
                  "check": {"layout": stop["layout"]}, "relations": stop["relations"]}
        lines += [f"{where}: {f['line']}" for f in layout_findings([walked], rules=gate)]
    assert not lines, "\n".join(lines)
    assert seen["text-200"]["medium"] == 32 and seen["baseline"]["medium"] == 16, seen["text-200"]["medium"]
    # The page holds what the rules below are read on (so a font or size change that loses one says
    # so): a group button and a button alone in a row whose words are longer than their line at
    # 320 px, a phrase longer than its line under 200 % text, the sentence after Reset longer than
    # its measure, and the actions' group wrapped under 200 % text.
    longer = lambda b: b["one"] > b["row"]["r"] - b["row"]["l"] + 0.5  # noqa: E731
    assert longer(seen["reflow-320"]["buttons"]["gw-export"]) and longer(seen["reflow-320"]["buttons"]["gw-long"])
    assert longer(seen["text-200"]["phrases"]["shep-why-gw-use"]), seen["text-200"]["phrases"]["shep-why-gw-use"]
    assert seen["baseline"]["sentence"]["lines"] > 1, seen["baseline"]["sentence"]
    for name in ("baseline", "reflow-320", "text-200"):
        stop = seen[name]
        for pid, p in stop["phrases"].items():
            c = p["control"]
            beside = p["t"] < c["b"] - 1 and p["b"] > c["t"] + 1
            # Its control's line, or a line of its own under it from its row's start.
            assert beside or (p["t"] >= c["b"] - 1 and abs(p["l"] - p["row"]["l"]) <= 1), (name, pid, p)
            # Wrapped only where no line of its own holds it; never drawn past its box or its row.
            assert p["lines"] == 1 or p["one"] > p["row"]["r"] - p["row"]["l"] + 0.5, (name, pid, p)
            assert p["ends"] <= p["r"] + 0.5 and p["r"] <= p["row"]["r"] + 0.5, (name, pid, p)
        for bid, b in stop["buttons"].items():
            assert b["lines"] == 1 or b["one"] > b["row"]["r"] - b["row"]["l"] + 0.5, (name, bid, b)
            assert b["ends"] <= b["r"] + 0.5 and b["r"] <= b["row"]["r"] + 0.5, (name, bid, b)
        # Words beside a control only while they are one line: a sentence longer than the measure
        # that caps it, after Reset in a panel's foot, beside it only on one line, else on a line of
        # its own under it from the row's start (`besides()` over every container's words).
        q = stop["sentence"]
        c = q["control"]
        beside = q["t"] < c["b"] - 1 and q["b"] > c["t"] + 1
        assert ((beside and q["lines"] == 1)
                or (not beside and q["t"] >= c["b"] - 1 and abs(q["l"] - q["row"]["l"]) <= 1)), (name, q)
        # A group the pass marked takes the declared stacked form wherever it is marked: one action a
        # line, from the group's start, in reading order (flex-wrap alone put two on a line).
        if stop["marks"]["acts"]:
            acts = stop["acts"]
            assert [k["id"] for k in acts] == ["gw-start", "gw-cont", "gw-export"]
            assert all(b["t"] >= a["b"] - 0.5 and abs(b["l"] - acts[0]["l"]) <= 0.5
                       for a, b in zip(acts, acts[1:], strict=False)), (name, acts)
    wide = seen["baseline"]
    assert not wide["marks"]["acts"] and not wide["marks"]["search"], wide["marks"]
    assert len({round(k["t"]) for k in wide["acts"]}) == 1, wide["acts"]
    narrow = seen["reflow-320"]
    assert narrow["marks"]["acts"] and narrow["marks"]["search"], narrow["marks"]
    assert seen["text-200"]["marks"]["acts"], seen["text-200"]["marks"]
    label, box, clear = narrow["search"]
    assert box["t"] >= label["b"] - 0.5 and abs(box["l"] - label["l"]) <= 0.5, narrow["search"]
    # Clear on the box's line, or, where that line cannot hold the box at its floor and Clear, under
    # it from its start (a box is never squeezed under its floor: the skill's §2).
    line = narrow["bar"]["r"] - narrow["bar"]["l"]
    beside = clear["t"] < box["b"] - 1 and clear["b"] > box["t"] + 1 and clear["l"] >= box["r"] - 0.5
    assert beside or (box["min"] + clear["gap"] + clear["w"] > line + 0.5
                      and clear["t"] >= box["b"] - 0.5 and abs(clear["l"] - box["l"]) <= 0.5), narrow["search"]
    assert seen["reflow"] == {"focus": "gw-cont", "value": "disease run", "selection": [2, 7], "narrow": True}, seen["reflow"]


#: **LR2d's harness: the shared cut, the unit, the table frame and the toggle** (the PLAN's §7
#: LR2d; LR-D3, R13, R20, R21; the skill's §2 R-CUE, scroll regions and the sideways frame, §8). A
#: page of its own built from the shared style sheet (`help.HELP_CSS`, `style.SHELL_CSS`), the
#: shell's head script (`_page_shell_js`) and the walk's own measures (`LOOK_JS`, the scroll walk
#: `SCROLL_WALK_JS`), with Gradio's row, column, block and button stood in and the words drawn by
#: the product's renderers (`renderers.summary_list`, `renderers.phrase_line`), at the display
#: floor (1280 x 720), side by side:
#:
#: - **the cut** (BACKLOG 101's kind): three panels, each a header over a body that scrolls (its
#:   column's to give); a spacer at the top of the first two bodies grows a pixel at a stop
#:   (``0`` to ``SWEEP - 1``; the second's three, from where its checkbox lies a little over the
#:   edge), so every line of prose and of a summary list, a checkbox with its state line tied by
#:   ``aria-describedby`` (the import form's results box), and a dimmed button with its reason
#:   phrase under it (``data-for``) pass the body's edge; the third body holds a closed Details
#:   that opens after the last stop, by a click, with no other change;
#: - **the table frame**: in a main body a table that fits its width (rows a reader focuses), a
#:   Results-like table wider than its frame (an identity column narrower than half the frame),
#:   and one whose identity column is wider than half the frame; in the aside, a table declared
#:   its area's one region (``shep-tbl-region``), wider and taller than the aside.
#:
#: What each stop's reads hold is printed as JSON; the walk's rules judge it in the test.
_LR2D_JS = r"""
const fs = require('fs'), path = require('path');
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const [css, js, look] = [process.argv[2], process.argv[3], process.argv[4]].map((p) => fs.readFileSync(p, 'utf8'));
const P = JSON.parse(fs.readFileSync(process.argv[5], 'utf8')), shots = process.argv[6];
const GR = `
  body { margin: 0; background: #fff; }
  .gradio-container { font-size: var(--shep-body-size); line-height: 1.45; color: #1f2430; }
  .gradio-container .row { display: flex; flex-flow: row wrap; gap: 16px; }
  .gradio-container .column { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
  .gradio-container button { font: inherit; line-height: 1.3; border: 1px solid #c9cdd4; border-radius: 6px; background: #fff; }
  .gradio-container button.lg { padding: 8px 16px; }
  .gradio-container .block { min-width: 0; }
  .lr-page { height: 100vh; box-sizing: border-box; padding: 16px; flex-wrap: nowrap !important; align-items: stretch; }
  .lr-page > .shep-panel { flex: 1 1 0; min-height: 0; border: 1px solid #d0d4da; border-radius: 8px; }
  .lr-page > .shep-panel.lr-wide { flex: 2 1 0; }
  .lr-page .shep-panel-hd { flex: none; padding: 8px 16px; }
  .lr-page .shep-panel-hd h2 { margin: 0; font-size: var(--shep-title-size); }
  .lr-page .shep-panel-bd { flex: 1 1 0; min-height: 0; overflow: auto; padding: 0 16px; }
  .lr-page .shep-panel-bd p { margin: 0; }
  .lr-ft { flex: none; padding: 8px 16px; border-top: 1px solid #d0d4da; }
  .lr-sp { flex: none; }
`;
const prose = (n, k) => Array.from({ length: n }, (_, i) => `<p>${k} line ${i}: the words a reader reads on, wrapped at the measure where they run long enough to take a second line in a narrow body.</p>`).join('');
// A gr.HTML block, as Gradio draws one in a column: the table frames are never the column's own
// flex items.
const html = (inner) => `<div class="block"><div class="html-container"><div class="prose">${inner}</div></div></div>`;
const CUT = `<div class="gradio-container"><main class="contain"><div id="shep-help-texts" class="shep-help-texts">${P.helps}</div>
<div class="row lr-page" id="lr-cut">
 <div class="column shep-panel" id="lc-a"><div class="shep-panel-hd"><h2>Facts</h2></div>
  <div class="column shep-panel-bd" id="lc-a-bd"><div class="lr-sp" id="lc-a-sp"></div>
   ${prose(3, 'Prose')}${P.facts}<p class="shep-sub">A note under the facts, in the key size, on one line.</p>${P.facts}${prose(14, 'After')}
  </div><div class="lr-ft">Foot</div></div>
 <div class="column shep-panel" id="lc-b"><div class="shep-panel-hd"><h2>Import</h2></div>
  <div class="column shep-panel-bd" id="lc-b-bd"><div class="lr-sp" id="lc-b-sp"></div>
   ${prose(4, 'Before')}
   <div class="block" id="lc-box"><label><input type="checkbox" id="lc-box-in" aria-describedby="lc-box-note"> Include its test results and test data</label></div>
   <div id="lc-box-note"><p class="shep-sub">They stay on this server.</p><p class="shep-sub">4 test results, measured on 2 data versions: 18 MB</p></div>
   ${prose(1, 'Between')}
   <div class="row" id="lc-load-row"><button class="lg secondary" id="lc-load" disabled>Load this model</button></div>
   ${P.phrase}
   ${prose(14, 'After')}
  </div><div class="lr-ft">Foot</div></div>
 <div class="column shep-panel" id="lc-c"><div class="shep-panel-hd"><h2>More</h2></div>
  <div class="column shep-panel-bd" id="lc-c-bd">${prose(2, 'Short')}
   <details id="lc-det"><summary>Details ›</summary>${prose(30, 'Folded')}</details>
  </div><div class="lr-ft">Foot</div></div>
</div></main></div>`;
const cell = (t) => `<td>${t}</td>`;
const rowsOf = (n, cols, id) => Array.from({ length: n }, (_, i) => `<tr><td>${id(i)}</td>${
  Array.from({ length: cols }, (_, j) => cell(`${(0.4 + i / 100 + j / 1000).toFixed(4)} measured value`)).join('')}</tr>`).join('');
const head = (cols, first) => `<thead><tr><th scope="col">${first}</th>${Array.from({ length: cols }, (_, j) => `<th scope="col">Metric number ${j}</th>`).join('')}</tr></thead>`;
const TABLES = `<div class="gradio-container"><main class="contain"><div class="row lr-page" id="lr-tbl">
 <div class="column shep-panel lr-wide" id="tb-main"><div class="shep-panel-hd"><h2>Results</h2></div>
  <div class="column shep-panel-bd" id="tb-bd">
   ${prose(2, 'Lead')}
   ${html(`<div class="shep-tbl-wrap" id="tb-fit"><table class="shep-tbl" aria-label="Runs">
    <thead><tr><th scope="col">Run</th><th scope="col">Task</th><th scope="col">Saved</th></tr></thead>
    <tbody>${Array.from({ length: 24 }, (_, i) => `<tr data-key="f${i}" tabindex="0"><td>run ${i}</td><td>Disease</td><td>2026-10-${10 + (i % 18)} 12:00 UTC</td></tr>`).join('')}</tbody></table></div>`)}
   ${prose(2, 'Between')}
   ${html(`<div class="shep-tbl-wrap" id="tb-wide"><table class="shep-tbl" aria-label="Results">${head(9, 'Result')}
    <tbody>${rowsOf(5, 9, (i) => `2026-10-1${i} 12:00 UTC · eb1fc4${i}`)}</tbody></table></div>`)}
   ${html(`<div class="shep-tbl-wrap" id="tb-wide2"><table class="shep-tbl" aria-label="Long names">${head(6, 'Result')}
    <tbody>${rowsOf(3, 6, (i) => `<span style="white-space: nowrap">a-result-named-at-such-length-that-its-column-takes-most-of-the-frame-${i}</span>`)}</tbody></table></div>`)}
   ${prose(6, 'After')}
  </div></div>
 <div class="column shep-panel" id="tb-side"><div class="shep-panel-hd"><h2>Compare</h2></div>
  <div class="shep-tbl-wrap shep-tbl-region" id="tb-own"><table class="shep-tbl" aria-label="Compare">${head(7, 'Field')}
   <tbody>${Array.from({ length: 40 }, (_, i) => `<tr><th scope="row">Field ${i}</th>${Array.from({ length: 7 }, (_, j) => cell(`value ${i}.${j}`)).join('')}</tr>`).join('')}</tbody></table></div>
 </div>
</div></main></div>`;
// A sideways frame with no focus stop of its own between two buttons, in a window it is wider than
// until the window widens (its cells kept on one line, so the widths hold in any font).
const nowrapRows = (n, cols, id) => Array.from({ length: n }, (_, i) => `<tr><td>${id(i)}</td>${
  Array.from({ length: cols }, (_, j) => `<td style="white-space: nowrap">${(0.4 + j / 100).toFixed(4)} value</td>`).join('')}</tr>`).join('');
const FOCUS = `<div class="gradio-container"><main class="contain"><div class="row" style="padding: 16px">
 <div class="column shep-panel" id="fs-panel" style="flex: 1 1 0">
  <button class="lg secondary" id="fs-before">Before</button>
  ${html(`<div class="shep-tbl-wrap" id="fs-frame"><table class="shep-tbl" aria-label="Results">${head(12, 'Result')}
   <tbody>${nowrapRows(4, 12, (i) => `run ${i}`)}</tbody></table></div>`)}
  <button class="lg secondary" id="fs-after">After</button>
 </div></div></main></div>`;
// A frame its page draws overflow: visible (the Models tree, Datasets' table, Diagnosis' drawer tree
// until their pages move, LR3b and LR4) in a panel body that scrolls both ways, its table wider.
const VISIBLE = `<style>#vs-bd .shep-tbl-wrap { overflow: visible; }</style>
<div class="gradio-container"><main class="contain"><div class="row lr-page" id="lr-vis">
 <div class="column shep-panel" id="vs-panel"><div class="shep-panel-hd"><h2>Models</h2></div>
  <div class="column shep-panel-bd" id="vs-bd">
   ${html(`<div class="shep-tbl-wrap" id="vs-frame"><table class="shep-tbl" aria-label="Models">${head(16, 'Model')}
    <tbody>${nowrapRows(60, 16, (i) => `model ${i}`)}</tbody></table></div>`)}
  </div></div>
</div></main></div>`;
const SWEEP = 48;
const frames = (page, n = 2) => page.evaluate((k) => new Promise((done) => { let i = 0;
  const f = () => (++i >= k ? done() : requestAnimationFrame(f)); requestAnimationFrame(f); }), n);
const pass = async (page) => { await page.evaluate(() => window.ShepShell.update()); await frames(page); };
// What one stop's walk reads: the layout and the relations (`LOOK_JS`), and the regions.
const READ = async () => { const c = window.__shepLook.check(); return { overX: c.overX, layout: c.layout, regions: c.regions,
  relations: await window.__shepLook.relations() }; };
// The unit, read by its own geometry (never a mark the pass sets): the box seen in its body (half
// of it inside the body's box and the window, its own at its middle), and its state line's first
// line seen there (half of it inside).
const UNIT = () => {
  const body = document.getElementById('lc-b-bd'), r = body.getBoundingClientRect();
  const view = { t: r.top + body.clientTop, b: Math.min(r.top + body.clientTop + body.clientHeight, innerHeight) };
  const box = document.getElementById('lc-box-in').getBoundingClientRect();
  const note = document.querySelector('#lc-box-note p'), range = document.createRange();
  range.selectNodeContents(note.firstChild);
  const f = range.getClientRects()[0];
  const seen = (q) => Math.min(q.bottom, view.b) - Math.max(q.top, view.t) >= q.height / 2;
  const hit = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
  return { box: seen(box) && !!hit && hit.closest('#lc-box') !== null, note: seen(f) };
};
(async () => {
  const browser = await ENGINE.launch();
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 720 } });
  const page = await ctx.newPage();
  const doc = (body) => `<!doctype html><html><head><style>${css}</style><style>${GR}</style></head><body>${body}<script>${js}</script></body></html>`;
  const out = { cut: [], units: [], brought: [] };
  await page.setContent(doc(CUT));
  // A change of the page's nodes, as the dashboard's own make: the reason phrase's tie is drawn.
  await page.evaluate(() => { const i = document.createElement('i'); document.body.appendChild(i); i.remove(); });
  await pass(page); await pass(page);
  await page.addScriptTag({ content: look });
  // The second body's spacer starts where the results box lies a little over its edge, read from
  // the page as drawn (whatever the font), and grows three pixels a stop, so the box and its state
  // line pass the edge.
  const from = await page.evaluate(() => { const b = document.getElementById('lc-b-bd'), box = document.getElementById('lc-box');
    return Math.max(0, Math.round(b.getBoundingClientRect().top + b.clientHeight - box.getBoundingClientRect().top - 90)); });
  for (let s = 0; s < SWEEP; s++) {
    await page.evaluate(([s, from]) => { document.getElementById('lc-a-sp').style.height = s + 'px';
      document.getElementById('lc-b-sp').style.height = (from + 3 * s) + 'px';
      for (const id of ['lc-a-bd', 'lc-b-bd', 'lc-c-bd']) { document.getElementById(id).scrollTop = 0; } }, [s, from]);
    await pass(page); await pass(page);
    const seen = await page.evaluate(READ);
    out.cut.push({ size: '1280x720', page: 'harness', tag: `cut-${s}`, check: { layout: seen.layout }, relations: seen.relations,
                   regions: seen.regions, overX: seen.overX });
    const unit = await page.evaluate(UNIT);
    out.units.push({ s, ...unit });
    if (shots && (s === 0 || s === 20)) { await page.screenshot({ path: path.join(shots, `cut-${s}.png`) }); }
    // Either one of the unit brought into view by the browser's own scroll brings the other.
    for (const which of ['lc-box-in', 'lc-box-note']) {
      await page.evaluate((id) => { document.getElementById('lc-b-bd').scrollTop = 0; }, which);
      await pass(page);
      await page.evaluate((id) => document.getElementById(id).scrollIntoView({ block: 'nearest' }), which);
      await frames(page, 3);
      out.brought.push({ s, which, ...(await page.evaluate(UNIT)) });
    }
  }
  // The Details opened by a click, nothing else changed: the body's cue follows.
  for (const id of ['lc-a-bd', 'lc-b-bd', 'lc-c-bd']) { await page.evaluate((id) => { document.getElementById(id).scrollTop = 0; }, id); }
  await pass(page);
  await page.click('#lc-det > summary');
  await frames(page, 4);
  const toggled = await page.evaluate(READ);
  out.toggled = { size: '1280x720', page: 'harness', tag: 'toggled', check: { layout: toggled.layout }, relations: toggled.relations };
  out.opened = await page.evaluate(() => document.getElementById('lc-det').open);
  if (shots) { await page.screenshot({ path: path.join(shots, 'toggled.png') }); }

  // The tables on a page of their own (a fresh document: nothing of the first page's script).
  await page.close();
  const tp = await ctx.newPage();
  await tp.setContent(doc(TABLES));
  await pass(tp); await pass(tp);
  await tp.addScriptTag({ content: look });
  const seen = await tp.evaluate(READ);
  const scroll = await scrollWalk(tp);
  out.tables = { size: '1280x720', page: 'harness', tag: 'tables', check: { layout: seen.layout }, relations: seen.relations,
                 regions: seen.regions, overX: seen.overX, scroll };
  out.frames = await tp.evaluate(() => {
    const read = (id) => { const w = document.getElementById(id), s = getComputedStyle(w), t = w.querySelector('table');
      const ths = [...t.tHead.rows[0].cells].map((c) => getComputedStyle(c).position);
      const row = t.tBodies[0].rows[0], first = row.cells[0];
      return { overflowX: s.overflowX, overflowY: s.overflowY, tall: w.scrollHeight - w.clientHeight, tab: w.tabIndex,
               wide: t.getBoundingClientRect().width > w.clientWidth + 1, head: ths, first: getComputedStyle(first).position,
               firstW: first.getBoundingClientRect().width, frameW: w.clientWidth,
               margin: parseFloat(getComputedStyle(row).scrollMarginTop) || 0, headH: t.tHead.offsetHeight }; };
    return { fit: read('tb-fit'), wide: read('tb-wide'), wide2: read('tb-wide2'), own: read('tb-own') };
  });
  // The fit table's header sticks to its area's region: the region scrolled so the table's top is
  // above the region's top, its header at the region's top and drawn there (its own at its middle).
  out.stuck = await tp.evaluate(async () => {
    const res = {};
    for (const [region, wrap] of [['tb-bd', 'tb-fit'], ['tb-own', 'tb-own']]) {
      const g = document.getElementById(region), w = document.getElementById(wrap);
      g.scrollTop = region === wrap ? 200 : w.offsetTop - g.offsetTop + 120;
      await new Promise((d) => requestAnimationFrame(() => requestAnimationFrame(d)));
      const th = w.querySelector('thead th'), q = th.getBoundingClientRect(), r = g.getBoundingClientRect();
      const hit = document.elementFromPoint(q.left + q.width / 2, q.top + q.height / 2);
      res[wrap] = { at: Math.round(q.top - (r.top + g.clientTop)), drawn: !!hit && th.contains(hit), scrolled: g.scrollTop };
      g.scrollTop = 0;
    }
    return res;
  });
  await tp.evaluate(() => { const w = document.getElementById('tb-wide'); w.scrollIntoView({ block: 'center' });
    w.scrollLeft = (w.scrollWidth - w.clientWidth) / 2; });
  await frames(tp, 3);
  if (shots) { await tp.screenshot({ path: path.join(shots, 'tables-middle.png') }); }
  await tp.close();

  // **The frame's own stop keeps the focus as its table comes to fit** (LR-D2: a reflow never loses
  // the focus): reached by Tab at 700 px, the window widened to 1850 px; the stop stays while the
  // frame holds the focus and is given back once Tab moves the focus on (the pass's own focusout:
  // nothing else lays the page out then).
  const fp = await ctx.newPage();
  await fp.setViewportSize({ width: 700, height: 720 });
  await fp.setContent(doc(FOCUS));
  await pass(fp); await pass(fp);
  const held = () => fp.evaluate(() => { const w = document.getElementById('fs-frame'), a = document.activeElement;
    return { form: w.getAttribute('data-shep-tbl'), tab: w.getAttribute('tabindex'), role: w.getAttribute('role'),
             active: a ? a.id || a.tagName : null }; });
  out.focus = { narrow: await held() };
  await fp.focus('#fs-before');
  await fp.keyboard.press('Tab');
  out.focus.tabbed = await held();
  await fp.setViewportSize({ width: 1850, height: 720 });
  await pass(fp); await pass(fp);
  out.focus.widened = await held();
  await fp.keyboard.press('Tab');
  await frames(fp, 4);
  out.focus.left = await held();
  await fp.close();

  // **A frame its page draws overflow: visible takes no sideways form**: its panel body scrolls it,
  // its header stays sticky there, and the pass adds no stop or pin to a frame that scrolls nothing.
  const vp = await ctx.newPage();
  await vp.setContent(doc(VISIBLE));
  await pass(vp); await pass(vp);
  out.visible = await vp.evaluate(async () => {
    const w = document.getElementById('vs-frame'), g = document.getElementById('vs-bd'), t = w.querySelector('table');
    const th = t.tHead.rows[0].cells[1];
    const res = { wide: t.getBoundingClientRect().width > w.clientWidth + 1, form: w.getAttribute('data-shep-tbl'),
                  tab: w.getAttribute('tabindex'), role: w.getAttribute('role'), pin: w.hasAttribute('data-shep-tbl-pin'),
                  head: getComputedStyle(th).position };
    g.scrollTop = 300;
    await new Promise((d) => requestAnimationFrame(() => requestAnimationFrame(d)));
    const q = th.getBoundingClientRect(), r = g.getBoundingClientRect();
    const hit = document.elementFromPoint(q.left + q.width / 2, q.top + q.height / 2);
    return { ...res, at: Math.round(q.top - (r.top + g.clientTop)), drawn: !!hit && th.contains(hit), scrolled: g.scrollTop };
  });
  if (shots) { await vp.screenshot({ path: path.join(shots, 'visible-scrolled.png') }); }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def _lr2d_parts():
    """The harness's words by the product's renderers: a summary list of nine facts and a dimmed
    button's phrase as its own line (`renderers.phrase_line`, tied by ``data-for``)."""
    from src.webui.components import renderers as r

    facts = r.summary_list([(f"Fact {i}", r.e(f"value {i}, said in the page's words")) for i in range(9)])
    reason = r.REASONS["no_gpu"]
    return {"facts": facts, "phrase": r.phrase_line("no_gpu", control="lc-load"),
            "helps": f'<div id="{reason.ref}">No GPU this server can use is visible: training runs on the CPU.</div>'}


@pytest.fixture(scope="module")
def lr2d_seen(tmp_path_factory):
    """`_LR2D_JS`' stops once for the module (Node and Playwright, skipped without); its
    screenshots in the temporary folder's ``shots``."""
    from src.webui.components.help import HELP_CSS
    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import LOOK_JS, SCROLL_WALK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    tmp = tmp_path_factory.mktemp("lr2d")
    shots = tmp / "shots"
    shots.mkdir()
    files = {"css": HELP_CSS + SHELL_CSS, "js": _page_shell_js(), "look": LOOK_JS,
             "parts": json.dumps(_lr2d_parts())}
    for name, text in files.items():
        (tmp / name).write_text(text, encoding="utf-8")
    return run_node(SCROLL_WALK_JS + _LR2D_JS, tmp, *(str(tmp / n) for n in files), str(shots), timeout=500)


def _region_lines(stop, areas):
    """The UI check's two region rules (``region-nested``, ``regions-per-area``), as `ui_problems`
    words them, over the walk's own region list (`LOOK_JS`' ``regions``) with each region's area
    named by the harness (its panel)."""
    out, per = [], {}
    for region in stop["regions"]:
        if region["inside"]:
            out.append(f"region-nested: scroll region {region['name']} inside {region['inside']}")
        per.setdefault(areas.get(region["name"], region["name"]), []).append(region["name"])
    out += [f"regions-per-area: {len(names)} scroll regions in {area}: {names}"
            for area, names in per.items() if len(names) > 1]
    return out


def test_a_regions_edge_never_leaves_a_sliver_keeps_a_unit_together_and_frames_its_tables(lr2d_seen):
    """**LR2d, scroll and cue** (the PLAN's §7 LR2d; §3.2 R3, R13, R20, R21; LR-D3; the skill's §2
    R-CUE, one vertical region per area and the sideways frame, §8), read by the LR1 gate's own
    rules on `_LR2D_JS`' page at the display floor:

    - **no sliver of a line under either cue** (``sliver``, ``scroll-cue``; BACKLOG 101, L1 to L4,
      C3): at every offset of a line the edge of a body that scrolls cuts no line it shows by
      less than half, under the fade or the edge cue, and no fade lies over no line;
    - **a control and its state line are one unit** (BACKLOG 101; Codex's recheck of 36c4f4d,
      item 1): wherever the results box is seen in its body, its state line's first line is seen
      too; brought into view by the browser's own scroll, either one brings the other; a dimmed
      button and its phrase are seen together when either is brought into view (``adjacency``);
    - **a Details opened lays the cue out again**: opened by a click with nothing else changed,
      the body it grew draws its cue (``scroll-cue``);
    - **one table frame in two forms** (R20, R21): a table that fits lies in its area's region,
      its frame scrolling neither way and its header sticky to that region, the header's room the
      rows' scroll margin; a table wider than its frame scrolls sideways in a frame with no height
      cap and a header that is not sticky, a focus stop, its rows keeping their identity at its
      middle and far end and a cue on each side where more lies (``sideways-scroll``,
      ``scroll-cue``; X1, X2), its identity column pinned only while under half the frame; a frame
      declared its area's one region scrolls both ways with its header sticky in it; no region in
      another, one vertical region per area, every region reached by its keys and the wheel
      (``region-nested``, ``regions-per-area``, ``scroll-relation``).

    Fails at ``f660010`` (the sliver and cue lines, the unit parted, no cue after the toggle, the
    fit table's header gone with its frame, the Results-like rows' names lost and no left cue);
    its screenshots are the test's temporary ``lr2d*/shots``."""
    from tests.fixtures.browser import layout_findings

    seen = lr2d_seen
    lines = []
    cut_rules = ("sliver", "scroll-cue", "adjacency")
    for stop in seen["cut"]:
        lines += [f"{stop['tag']}: {f['line']}" for f in layout_findings([stop], rules=cut_rules)]
    for unit in seen["units"]:
        if unit["box"] and not unit["note"]:
            lines.append(f"cut-{unit['s']}: the results box is seen in its body and its state line is not")
    for unit in seen["brought"]:
        if not (unit["box"] and unit["note"]):
            lines.append(f"cut-{unit['s']}: {unit['which']} brought into view, the box seen {unit['box']}, "
                         f"its state line seen {unit['note']}")
    assert seen["opened"] is True
    lines += [f"toggled: {f['line']}" for f in layout_findings([seen["toggled"]], rules=("scroll-cue", "sliver"))]
    tables = seen["tables"]
    table_rules = ("sliver", "scroll-cue", "sideways-scroll", "scroll-relation", "in-view", "clipped")
    for f in layout_findings([tables], rules=table_rules):
        # The identity column wider than half its frame is not pinned (the skill's §2 term), so
        # its rows lose their names sideways: that table's own shape, held below, never a frame's.
        if "#tb-wide2" in f["line"] and "without their identity" in f["line"]:
            continue
        lines.append(f"tables: {f['line']}")
    lines += [f"tables: {what}" for what in _region_lines(tables, {"#tb-bd": "main", "#tb-own": "side"})]
    frames, stuck = seen["frames"], seen["stuck"]
    fit, wide, wide2, own = frames["fit"], frames["wide"], frames["wide2"], frames["own"]
    if fit["overflowY"] in ("auto", "scroll") or fit["overflowX"] in ("auto", "scroll"):
        lines.append(f"the fitting table's frame scrolls ({fit['overflowX']}, {fit['overflowY']})")
    if not (abs(stuck["tb-fit"]["at"]) <= 1 and stuck["tb-fit"]["drawn"]):
        lines.append(f"the fitting table's header does not stick to its area's region: {stuck['tb-fit']}")
    if abs(fit["margin"] - fit["headH"]) > 1:
        lines.append(f"a row's scroll margin is not its sticky header's room: {fit}")
    if not wide["wide"] or wide["tall"] > 1 or wide["overflowY"] in ("auto", "scroll"):
        lines.append(f"the wide table's frame is not a sideways frame with no height cap: {wide}")
    if any(p == "sticky" for p in wide["head"][1:]) or wide["tab"] < 0:
        lines.append(f"the wide table's header is sticky in its frame, or the frame is no focus stop: {wide}")
    if wide["first"] != "sticky" or wide["firstW"] >= wide["frameW"] / 2:
        lines.append(f"the wide table's identity column, under half its frame, is not pinned: {wide}")
    if wide2["first"] == "sticky" or wide2["firstW"] < wide2["frameW"] / 2:
        lines.append(f"an identity column of half the frame or more is pinned: {wide2}")
    if own["overflowY"] not in ("auto", "scroll") or not (abs(stuck["tb-own"]["at"]) <= 1 and stuck["tb-own"]["drawn"]):
        lines.append(f"the frame declared its area's region does not scroll with its header in it: {own} {stuck['tb-own']}")
    focus = seen["focus"]
    if focus["narrow"]["form"] != "x" or focus["narrow"]["tab"] != "0" or focus["tabbed"]["active"] != "fs-frame":
        lines.append(f"the sideways frame with no stop of its own is not one Tab reaches: {focus}")
    if focus["widened"]["form"] != "fit" or focus["widened"]["active"] != "fs-frame" or focus["widened"]["tab"] != "0":
        lines.append(f"the frame that came to fit while it held the focus lost the focus or its stop: {focus['widened']}")
    if focus["left"]["active"] != "fs-after" or focus["left"]["tab"] is not None or focus["left"]["role"] is not None:
        lines.append(f"the stop of a frame that fits is not given back once the focus left it: {focus['left']}")
    vis = seen["visible"]
    if not vis["wide"] or vis["form"] in ("x", "region") or vis["tab"] is not None or vis["role"] is not None or vis["pin"]:
        lines.append(f"a frame its page draws overflow: visible took a sideways form, a stop or a pin: {vis}")
    if vis["head"] != "sticky" or not (vis["scrolled"] > 0 and abs(vis["at"]) <= 1 and vis["drawn"]):
        lines.append(f"a frame its page draws overflow: visible lost its header from its region: {vis}")
    assert not lines, "\n".join(lines)


def test_the_fit_pass_measures_each_box_with_its_own_mark_off():
    """M3 and M6 (the UI sweep): a box the pass marks narrow (a wide table
    whose optional columns the mark hides, a choice group the mark stacks)
    is measured with that mark taken off and put back before anything is
    painted, so what it measures never depends on what it set; a choice group
    is a fieldset block that is not a segmented control, its options on one
    line for the measure alone; a bar's group (LR2c) is read as the browser
    wrapped its controls with its mark off, its words after them
    (``shep-beside``) not counted (LR4, P2's as-built note: a phrase under its
    actions is the declared form, never a stack; the owner's answer 1 (b))."""
    head = shell.SHELL_HEAD
    fits = head[head.index("function fits()"):head.index("var FOLD = ")]
    assert fits.count("removeAttribute(NARROW)") == 3 and fits.count("setAttribute(NARROW, '')") == 3
    for block in fits.split("var groups")[0], fits.split("var groups")[1].split("var bars")[0]:
        off, measure, back = (block.index("removeAttribute(NARROW)"), block.index("measured("),
                              block.index("setAttribute(NARROW, '')"))
        assert off < measure < back
    # Every fieldset block, a segment among them; a segment whose labels split at their spaces
    # measured at its labels' longest words (LR3b finish, RV-M2).
    assert "var CHOICE = 'fieldset.block';" in head
    assert "var SEG_SPLITS = '.shep-seg:not(.shep-seg-whole)';" in head
    assert "measured(options, group.matches(SEG_SPLITS) ? SEG_LEAST : ON_ONE_LINE, width)" in fits
    # LR2c: a bar's group whose items the browser wrapped, read with its mark off, then marked.
    assert "var GROUP = '.shep-bar > .shep-grp:not(.shep-grp-wrap)';" in head
    groups = fits[fits.index("var bars = document.querySelectorAll(GROUP);"):]
    off, measure, back = (groups.index("grp.removeAttribute(NARROW)"),
                          groups.index("rowsOf(grp, '.shep-beside') > 1"),
                          groups.index("grp.setAttribute(NARROW, '')"))
    assert off < measure < back
    assert "':scope > .wrap:has(> label)'" in fits
    from src.webui.style import SHELL_CSS

    assert "fieldset.block[data-shep-narrow]:not(.shep-seg) > .wrap:has(> label)" in SHELL_CSS
    assert "[data-shep-narrow] :is(th, td, col).shep-col-opt { display: none !important; }" in SHELL_CSS


def test_a_notices_link_opens_only_a_listed_place():
    """The notice's next step (`renderers.notice_block`'s ``data-shep-go``):
    the head script opens a page only from `GO_TARGETS` (Settings, focusing
    only its Data locations panel; the research pages, no focus), never a
    value from the page itself."""
    assert shell.GO_TARGETS == {"settings": ("shep-dl",), **{p: () for p in shell.RESEARCH_PAGES}}
    head = shell.SHELL_HEAD
    go = head[head.index("var GO = "):head.index("window.ShepShell = {")]
    assert "var GO = {\"settings\": [\"shep-dl\"], \"datasets\": []" in go
    assert "if (!Object.prototype.hasOwnProperty.call(GO, page)) { return; }" in go
    assert "if (GO[page].indexOf(focusId) < 0) { focusId = ''; }" in go
    assert "innerHTML" not in go and "eval(" not in go and "location.href" not in go
    assert "head.focus({preventScroll: true})" in go


def _groups_page():
    """The shell with stand-in pages: Datasets draws a notice (`notice_block`,
    its link to Settings › Data locations) and two links the script must not
    follow as asked (a place it does not list; an element it does not list);
    Settings draws a stand-in Data locations panel with its heading and a
    link to a research page (Models)."""
    from src.config import server_settings as ss
    from src.webui.components import renderers as r
    from src.webui.components import workspaces as w

    notice = r.notice_block(w.setting_notice(ss.workspaces_root({})))
    stray = ('<button type="button" id="go-evil" data-shep-go="evil">Elsewhere</button>'
             '<button type="button" id="go-unlisted" data-shep-go="settings" '
             'data-shep-focus="shep-settings">Settings, unlisted focus</button>')

    def datasets(ctx):
        shell.plain_html(notice + stray, elem_id="groups-notice")

    def settings(ctx):
        with gr.Column(elem_id="shep-dl", elem_classes=["shep-panel"]):
            shell.plain_html('<div class="shep-panel-hd"><h2>Data locations</h2></div>'
                             '<button type="button" id="go-models" data-shep-go="models">'
                             'Models</button>')
            gr.Textbox(label="Workspaces folder", elem_id="stand-in-field")
            with gr.Column(elem_id="groups-col"):
                gr.CheckboxGroup(["Disease", "Gene"], label="Tasks", elem_id="groups-col-choice")
            with gr.Row(elem_id="groups-row"):
                gr.Textbox(label="Epochs", elem_id="groups-row-a")
                gr.Textbox(label="Seed", elem_id="groups-row-b")
                gr.Radio(["Trained", "Frozen"], label="Graph backbone", elem_id="groups-row-choice")

    pages = {**{page: (lambda ctx: None) for page in (*shell.RESEARCH_PAGES, shell.SETTINGS,
                                                       shell.CLINICAL)},
             shell.DATASETS: datasets, shell.SETTINGS: settings}
    with gr.Blocks() as demo:
        shell.build_shell(demo, pages)
    return demo


_GROUPS_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const base = process.argv[2];
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 1850, height: 960 } });
  await page.addInitScript(QUEUE_JS);
  await page.goto(base, { waitUntil: 'load' });
  await page.waitForSelector('#shep-tab-clinical-button[aria-selected="true"]', { timeout: 30000 });
  await page.waitForFunction(() => window.ShepShell !== undefined);
  const frame = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  await page.click('#shep-tab-research-button');
  await page.click('#shep-page-datasets-button');
  await page.waitForSelector('#groups-notice .shep-nb');
  const row = () => page.evaluate(() => {
    const list = document.querySelector('#shep-research-nav > .tab-wrapper > .tab-container');
    const tabs = [...list.children], x0 = list.getBoundingClientRect().left, y0 = list.getBoundingClientRect().top;
    const btn = document.getElementById('shep-cnav-btn');
    return { kids: tabs.map((t) => [t.tagName, t.getAttribute('role'), t.getAttribute('data-tab-id')]),
             compact: !!btn && btn.getClientRects().length > 0 && getComputedStyle(btn).visibility === 'visible',
             tabs: tabs.map((t) => { const r = t.getBoundingClientRect(), s = getComputedStyle(t, '::before');
               const drawn = s.content !== 'none' && s.content !== 'normal' && s.display !== 'none';
               return { id: t.getAttribute('data-tab-id'), left: r.left - x0, right: r.right - x0, top: Math.round(r.top - y0),
                        sep: drawn ? { x: r.left - x0 + parseFloat(s.left), content: s.content, top: parseFloat(s.top),
                                       bottom: parseFloat(s.bottom), width: parseFloat(s.width) } : null }; }) };
  });
  const out = {};
  for (const [name, w, h] of [['wide', 1850, 960], ['floor', 1280, 720], ['below', 1024, 640], ['back', 1850, 960]]) {
    await page.setViewportSize({ width: w, height: h });
    await frame(); await frame();
    out[name] = await row();
  }
  // The keyboard: from Datasets' tab, Tab moves tab to tab, past no separator.
  await page.focus('#shep-page-datasets-button');
  const keys = [];
  for (let i = 0; i < 4; i++) {
    await page.keyboard.press('Tab');
    keys.push(await page.evaluate(() => document.activeElement.getAttribute('data-tab-id')));
  }
  await page.click('#shep-page-datasets-button');
  await page.waitForSelector('#groups-notice .shep-nb');
  // A link to a place the script does not list does nothing.
  await page.click('#go-evil');
  await frame(); await frame();
  out.evil = await page.evaluate(() => document.querySelector('#shep-nav > .tab-wrapper [role="tab"][aria-selected="true"]').getAttribute('data-tab-id'));
  // The notice's link: Settings opens and Data locations' heading takes the focus.
  await page.click('#groups-notice .shep-nb-go');
  await page.waitForSelector('#shep-tab-settings-button[aria-selected="true"]');
  await page.waitForFunction(() => document.activeElement && document.activeElement.tagName === 'H2', null, { timeout: 10000 });
  out.landed = await page.evaluate(() => ({ text: document.activeElement.textContent.trim(),
    inDl: !!document.activeElement.closest('#shep-dl'), tabindex: document.activeElement.getAttribute('tabindex'),
    title: document.title }));
  // Fields in a panel: a choice group in a column keeps the column's width on its edge; a form's
  // row keeps a gap between its fields' boxes, its own choice group at its one-line width; no
  // form shows a ground of its own.
  out.fields = await page.evaluate(() => {
    const box = (sel) => { const r = document.querySelector(sel).getBoundingClientRect(); return { left: r.left, right: r.right, width: r.width }; };
    const input = (sel) => box(sel + ' :is(input, textarea)');
    return { col: box('#groups-col'), colChoice: box('#groups-col-choice'),
             a: input('#groups-row-a'), b: input('#groups-row-b'), rowChoice: box('#groups-row-choice'),
             options: box('#groups-row-choice > .wrap'),
             grounds: [...document.querySelectorAll('#shep-dl .form')].map((f) => getComputedStyle(f).backgroundColor) };
  });
  // A link to a research page from Settings: the research area opens on that page.
  await page.click('#go-models');
  await page.waitForSelector('#shep-tab-research-button[aria-selected="true"]', { timeout: 10000 });
  await page.waitForSelector('#shep-page-models-button[aria-selected="true"]', { timeout: 10000 });
  out.research = await page.evaluate(() => document.querySelector('#shep-nav > .tab-wrapper [role="tab"][aria-selected="true"]').getAttribute('data-tab-id'));
  // An element the script does not list for the page: the page opens, the focus stays.
  await page.click('#shep-page-datasets-button');
  await page.waitForSelector('#groups-notice .shep-nb');
  await page.click('#go-unlisted');
  await page.waitForSelector('#shep-tab-settings-button[aria-selected="true"]');
  await frame(); await frame();
  out.unlisted = await page.evaluate(() => document.activeElement.id);
  out.keys = keys;
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_tab_groups_and_a_notices_link_in_a_browser(tmp_path):
    """The tab groups and the notice's link as drawn (Node and Playwright,
    skipped without), the shell mounted as the service mounts it:

    - at the owner's window the tabs are on one line, a separator drawn in
      the gap before Training and before Test (between the tabs, never over
      one, empty, 1 px), none before Datasets or the second tab of a group;
    - at the display floor (1280 x 720) the same, one line, both
      separators drawn; below it (1024 x 640) the row is drawn as at the
      floor, every tab and separator where the floor draws it in the row
      (positions read from the tablist's own edge: this stand-in page is no
      full-width mount, so Gradio centres its column), or, where the header
      has no room for its full form, the compact navigation stands for the
      tabs (LR2i, 2026-12-08: this short window's full header needs a third
      line); back at the owner's window, as before;
    - the tablist holds the five tabs only, in `RESEARCH_PAGES`' order; the
      keyboard's Tab moves from tab to tab, meeting no separator;
    - the notice's link opens Settings and moves the focus to the Data
      locations heading; a link to a research page from Settings opens the
      research area on that page (its outer tab was looked up by a page's
      id, so nothing opened); a link to a place the script does not list
      does nothing, and an element it does not list for the page gets no
      focus;
    - fields in a panel (style.py's M3 and M5): a choice group in a column
      keeps the column's width on its edge (Gradio centred it at its
      one-line width, a form's grey ground beside it); in a row the fields'
      boxes keep a gap (they touched once a block lost its side padding) and
      the row's choice group its one-line width; no form draws a ground."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    with served(_groups_page(), **mount_options()) as base:
        seen = run_node(_GROUPS_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")])
    wide = seen["wide"]
    assert wide["kids"] == [["BUTTON", "tab", page] for page in shell.RESEARCH_PAGES], wide
    assert len({t["top"] for t in wide["tabs"]}) == 1, wide
    drawn = {t["id"]: t["sep"] for t in wide["tabs"] if t["sep"]}
    assert set(drawn) == {"training", "test"}, wide
    by = {t["id"]: t for t in wide["tabs"]}
    for first, before in (("training", "datasets"), ("test", "finetune")):
        sep = drawn[first]
        assert sep["content"] == '""' and sep["width"] == 1, sep
        assert by[before]["right"] < sep["x"] < by[first]["left"], (sep, by[before], by[first])
    floor = seen["floor"]
    assert not wide["compact"] and not floor["compact"], (wide["compact"], floor["compact"])
    assert len({t["top"] for t in floor["tabs"]}) == 1, floor
    assert {t["id"] for t in floor["tabs"] if t["sep"]} == {"training", "test"}, floor
    # Below the floor (a short 1024 x 640, whose full header would need a third line): the tabs
    # drawn as at the floor, or the compact navigation standing for them (LR2i).
    below = seen["below"]
    assert below["compact"] or below == floor, below
    assert seen["back"] == wide
    assert seen["keys"] == ["training", "finetune", "test", "models"], seen["keys"]
    assert seen["evil"] == "research"
    assert seen["landed"] == {"text": "Data locations", "inDl": True, "tabindex": "-1",
                              "title": shell.TITLES["settings"]}, seen["landed"]
    assert seen["research"] == "research"
    assert seen["unlisted"] != "shep-settings"
    fields = seen["fields"]
    col, choice = fields["col"], fields["colChoice"]
    assert abs(choice["left"] - col["left"]) < 1, fields
    assert abs(choice["width"] - col["width"]) < 1, fields
    assert fields["b"]["left"] - fields["a"]["right"] >= 15.5, fields
    assert fields["rowChoice"]["left"] - fields["b"]["right"] >= 15.5, fields
    assert fields["rowChoice"]["width"] < 2 * fields["options"]["width"], fields
    assert fields["grounds"] and set(fields["grounds"]) == {"rgba(0, 0, 0, 0)"}, fields


# --------------------------------------------------------------------------- the first-use and empty walks
#: The header's facts at a stop of a state walk: whether the chips and Settings went onto a
#: second line, and the GPU chip's words.
_HEADER_FACTS_JS = r"""() => {
  const box = (s) => { const e = document.querySelector(s);
    return e && e.getClientRects().length ? e.getBoundingClientRect() : null; };
  // Training's run view: its resources line and the panel's content bottom (its padding box).
  const view = document.getElementById('shep-train-runview'), res = box('#shep-train-runview > #resource_display');
  const foot = view && res ? view.getBoundingClientRect().bottom - (parseFloat(getComputedStyle(view).borderBottomWidth) || 0)
                              - (parseFloat(getComputedStyle(view).paddingBottom) || 0) : null;
  // Training's run bar: the middle of the job state's words and of Start, the facts slot's
  // cause's words, and the phrase beside the actions.
  const words = (s) => { const e = document.querySelector(s); if (!e || !e.getClientRects().length) { return null; }
    const r = document.createRange(); r.selectNodeContents(e);
    const q = [...r.getClientRects()].filter((x) => x.width > 1 && x.height > 1);
    return q.length ? { top: q[0].top, bottom: q[0].bottom, mid: (q[0].top + q[0].bottom) / 2, left: q[0].left } : null; };
  const start = box('#shep-train-start');
  return { wrapped: document.getElementById('shep-shell').classList.contains('shep-nav-wrapped'),
           gpu: ((document.querySelector('#shep-chips .shep-chip-gpu .shep-chip-text') || {}).textContent || '').trim(),
           runview: res && foot !== null && view.scrollHeight <= view.clientHeight + 1
             ? { resBottom: res.bottom, foot } : null,
           runbar: start ? { start: { top: start.top, bottom: start.bottom, mid: (start.top + start.bottom) / 2,
                                      left: start.left },
                             state: words('#shep-train-pill .shep-st-w'), mark: words('#shep-train-pill'),
                             why: words('#shep-train-why'),
                             facts: words('#shep-train-chip .shep-nb-text') } : null };
}"""
@pytest.fixture(scope="module")
def ui_walk_first_use(tmp_path_factory):
    """**The first-use walk** (the UI sweep of 2026-11-22): the service as a
    first start serves it (no workspaces folder, no results registry, the
    launcher's local start: `browser.state_settings("first_use")`), every
    page at `browser.LAYOUT_SIZES` and the Load drawer open (`_layout_walk_stops`), the
    layout rules recorded at each stop (no focus walk), screenshots under the module's
    ``ui-walk-first-use*/shots``."""
    from tests.fixtures.browser import node_with_playwright, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    root = tmp_path_factory.mktemp("ui-walk-first-use")
    (root / "shots").mkdir()
    return walk_state("first_use", root, _layout_walk_stops(False), shots=root / "shots",
                      extra_js=_HEADER_FACTS_JS)


@pytest.fixture(scope="module")
def ui_walk_empty(tmp_path_factory):
    """**The empty-folder walk**: an empty workspaces folder and an empty
    registry (`browser.state_settings("empty")`), every page at
    `browser.LAYOUT_SIZES` and the Load drawer open (`_layout_walk_stops`)."""
    from tests.fixtures.browser import node_with_playwright, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    root = tmp_path_factory.mktemp("ui-walk-empty")
    (root / "shots").mkdir()
    return walk_state("empty", root, _layout_walk_stops(False),
                      shots=root / "shots", extra_js=_HEADER_FACTS_JS)


def _state_walk_holds_the_shells_rules(seen, gpu_words):
    from tests.fixtures.browser import UI_PAGES, floor_size, layout_problems
    from tests.fixtures.review import finding, record

    assert {s["page"] for s in seen} == set(UI_PAGES)
    for s in seen:
        assert s["extra"]["gpu"] == gpu_words, s["extra"]
        # One header line wherever the window is at least as wide as the display floor. A
        # window narrower than that has its chips and Settings on the header's second line, the
        # header's own wrap (and at 320 CSS px its brand on a line of its own, LR2g). One line is a preference
        # of shape (the PLAN's §5.2, LR1f): a header that wraps is reported, with its stop's
        # screenshot, never failed; nothing drawn over its controls, words included, is the gate's
        # (``overlap``, which judges the header since the review of LR1: under doubled type the
        # brand was drawn over the area switch and no rule saw it), and so is each chip whole
        # (``chain-break``, read from the chips' markup).
        if int(s["size"].split("x")[0]) >= floor_size()[0] and s["extra"]["wrapped"]:
            record([finding("shape-pin", "the header is not on one line at or above the display floor's width",
                            where=f"{s['page']} {s['size']}", stop=s)])
        assert "layout" in s["check"] and s["check"]["layout"]["tabs"] is not None \
            or s["page"] in ("clinical", "settings"), (s["page"], s["size"])
    assert layout_problems(seen, rules=("tab-groups", "help-on-page", "notice-repeat")) == []


def test_at_first_use_trainings_resources_line_ends_its_run_view(ui_walk_first_use):
    """The independent check of the UI sweep (C10): at 1280 x 720 at first use
    (no run to draw) the run view's charts row shrank to its empty message in
    a run view too short for one row of plots, so the resources line stood
    mid-panel over 190 px of blank; at 1366 x 768 it was at the panel's foot.
    Wherever the run view does not scroll, its resources line is its last row,
    on the panel's content bottom, at every layout size."""
    from tests.fixtures.review import finding, record

    stops = [s for s in ui_walk_first_use
             if s["page"] == "training" and not s.get("open") and s["extra"].get("runview")]
    assert {s["size"] for s in stops} >= {"1850x960", "1366x768", "1280x720"}, stops
    for stop in stops:
        facts = stop["extra"]["runview"]
        # Never under the panel's content bottom (a line cut there is the gate's); on it within
        # 1 px is a shape, reported where it floats above it (the PLAN's §5.2, LR1f).
        assert facts["resBottom"] <= facts["foot"] + 1, (stop["size"], facts)
        if facts["foot"] - facts["resBottom"] > 1:
            record([finding("shape-pin", f"the resources line ends {facts['foot'] - facts['resBottom']:.1f} px "
                            "above the run view's foot", where=f"training {stop['size']}", stop=stop)])


def test_at_first_use_the_job_state_stands_on_the_run_bars_line(ui_walk_first_use):
    """LOOK2 (SW-LK5, partly): at 1850 x 960 at first use the job state ("○ Idle · …") shared
    the line of Start and its relation but stood about 5 px higher, top-aligned with the
    40 px buttons. Since L8 §2 (the owner's C and SW-LK5 of 2026-11-24) the run bar is two
    groups: the cause is said once in the facts slot under Dataset, and the actions it dims
    have its phrase after them (checkpoint A's question 1, the owner's (b) of 2026-12-09); the
    job state stands under them, on their left edge (§2.2: the state slot "sits under the
    actions, on their left edge"). **Read as the reader meets it** (checkpoint A's answers,
    Codex's point (i), accepted by the owner on 2026-12-09: a misalignment of about 1 px is no
    defect by its number; this test held the words' middles within 1 px and failed at 1.125 px,
    LR fix 2, `619eb43`/`f6df33a` staying as harmless): the state reads under the actions (its
    first line box lies past Start's box but for less than half a line) and from their edge
    (its mark's start within half a line of Start's); and wherever its first line and the
    facts' first line share a line at all, they read as one line, their line boxes overlapping
    by more than half the shorter one, never a line half off the other. The words are the
    mark's words (``.shep-st-w``), not its shape, whose glyph box is the font's own."""
    stops = [s for s in ui_walk_first_use if s["page"] == "training" and not s.get("open")]
    shared = 0
    for stop in stops:
        bar = stop["extra"]["runbar"]
        assert bar and bar["state"] and bar["facts"] and bar["why"], (stop["size"], bar)
        start, state, facts = bar["start"], bar["state"], bar["facts"]
        half = (state["bottom"] - state["top"]) / 2
        assert state["top"] >= start["bottom"] - half, (stop["size"], bar)
        assert abs(bar["mark"]["left"] - start["left"]) < half, (stop["size"], bar)
        overlap = min(state["bottom"], facts["bottom"]) - max(state["top"], facts["top"])
        if overlap <= 0:
            continue                                  # the state on a line of its own
        shared += 1
        least = min(state["bottom"] - state["top"], facts["bottom"] - facts["top"])
        assert overlap > least / 2, (stop["size"], bar)
    assert shared, [s["size"] for s in stops]


def test_at_first_use_the_header_and_tab_groups_hold_on_every_page_and_size(ui_walk_first_use):
    """B-11 and the owner's tab groups, at first use (no workspaces folder, no
    registry; the state of the owner's six screenshots): the GPU chip says
    "GPU jobs: not set up" and the header is one line at every layout size
    drawn at least as wide as the display floor (it wrapped at 1280 on "GPU
    jobs: refused, no workspaces folder"; below the display floor it is drawn
    as at the floor; a portrait window narrower than the display floor puts its
    chips and Settings on a second line); the research tabs sit on
    one line in their order, a separator is never drawn at a line's start,
    nothing but a tab is in the tablist; no help
    text is drawn on the page and no notice twice on a screen. The page
    rules (`browser.layout_problems`: beside, narrow-box, orphan, edge, …)
    are held at zero by `test_every_page_of_every_state_has_no_layout_finding`."""
    _state_walk_holds_the_shells_rules(ui_walk_first_use, "GPU jobs: not set up")


def test_with_an_empty_workspaces_folder_the_header_and_tab_groups_hold(ui_walk_empty):
    """The same shell rules with an empty workspaces folder and an empty
    registry: the GPU lock is set up, so the chip says "GPU jobs: none"."""
    _state_walk_holds_the_shells_rules(ui_walk_empty, "GPU jobs: none")


# --------------------------------------------------------------------------- the shared pieces as drawn
def _pieces_page():
    """The shell with one stand-in research page (Datasets) drawing the shared pieces the sweep's
    lanes reported on (each in its own element, measured by `_PIECES_JS`): a relation led by a
    mark in a box wider than its words, and one its page places at the line's end; a bar with an
    empty note and a note that says something, and a search row in a bar; a panel's header in a
    column too short for it; a row of fields and a grid of fields (their fields in Gradio's one
    form), a choice group with an ⓘ in a field row; a wrapped name in the shared tree; and a wide
    table in a fit box above a tall page."""
    from src.config import server_settings as ss
    from src.webui.components import renderers as r
    from src.webui.components import workspaces as w
    from src.webui.style import CELL_ROOMY, CELL_WHOLE, FIT, FIT_WIDE

    notice = w.setting_notice(ss.workspaces_root({}))
    # One identity line (Test's and Models', `renderers.dataset_identity_html`) in boxes of
    # every width from 160 to 552 px, so some line ends at each of its separators.
    ident = r.dataset_identity_html(
        {"name": "demo", "dataset_fingerprint": "3f563f74bb04" + "0" * 52, "trainable": True,
         "dataset_record": {"binding": "verified", "origin": "synthetic", "sha256": None,
                            "problem": None},
         "build": {"state": "recorded", "built_at": "2026-11-22T12:10:00Z"},
         "declared_releases": (), "train_samples": 20, "val_samples": 5}, name=False)
    seps = "".join(f'<div class="pc-sepbox" style="width: {w}px">{ident}</div>'
                   for w in range(160, 560, 8))
    prose = "Words of a column that wraps, as a model's name and start do in its own column. " * 2
    cells = "".join(f'<td class="shep-nowrap">a cell that never breaks {i:02d}</td>' for i in range(12))
    tree = ('<table class="shep-tbl shep-mtree" id="pc-tree"><tbody><tr><td><div class="shep-tree-name">'
            '<button type="button" class="shep-fold" aria-expanded="true">▾</button>'
            '<span class="shep-tree-label">a run named at length so that it wraps over three lines</span>'
            '</div></td></tr></tbody></table>')

    def datasets(ctx):
        with gr.Column(elem_id="pc-panel", elem_classes=["shep-panel"]):
            shell.plain_html('<div class="shep-panel-hd"><h2>Shared pieces</h2></div>')
            # R-WHY: a dimmed button with a phrase keyed to the D8 chip, one keyed to a
            # notice, and that notice drawn on the screen.
            shell.plain_html(r.notice_block(notice), elem_id="pc-why-notice")
            # R-DETAILS: a notice whose lead line has room for its "Details ›".
            shell.plain_html(r.notice_block({**notice, "action": ""}), elem_id="pc-details-notice")
            gr.Button("Start", interactive=False, elem_id="pc-why-btn")
            shell.plain_html(r.phrase_line("d8", control="pc-why-btn", lock=True), elem_id="pc-why-d8")
            shell.plain_html(r.phrase_line(notice, control="pc-why-btn2"), elem_id="pc-why-ws")
            # R-WHY beside the field help (the L8 S1 check, S1C-1 and S1C-2): a dimmed field with
            # its note (``info=``) and its ⓘ, named by a phrase; and a phrase drawn before the
            # button it explains, in one row.
            gr.Textbox(label="Run", info="The run whose saves are listed.", interactive=False,
                       elem_id="pc-why-field")
            ctx.help.field("pc-why-field", "Run", "Which run the saves come from.")
            shell.plain_html(r.phrase_line("d8", control="pc-why-field", lock=True), elem_id="pc-why-field-d8")
            with gr.Row(elem_id="pc-why-row"):
                shell.plain_html(r.phrase_line("d8", control="pc-why-row-btn", lock=True), elem_id="pc-why-row-d8")
                gr.Button("Register", interactive=False, elem_id="pc-why-row-btn", scale=0, min_width=0)
            shell.plain_html(r.phrase_line(notice, control="pc-rel-btn"), elem_id="pc-rel")
            shell.plain_html(r.phrase_line(notice, control="pc-rel-end-btn").replace(
                'class="shep-reason', 'style="justify-content: end; max-width: none" class="shep-reason', 1),
                elem_id="pc-rel-end")
            with gr.Row(elem_id="pc-bar", elem_classes=["shep-bar"]):
                with gr.Row(elem_id="pc-search", elem_classes=["shep-search-row", "shep-grp", "shep-grp-grow"]):
                    shell.plain_html('<span class="shep-search-lbl">Search</span>', elem_id="pc-search-lbl")
                    gr.Textbox(show_label=False, container=False, elem_id="pc-search-box", lines=1, max_lines=1)
                    gr.Button("Clear", size="sm", scale=0, min_width=0, elem_id="pc-search-clear")
                shell.plain_html("", elem_id="pc-note-empty", elem_classes=["shep-bar-note"])
                shell.plain_html("<p>A note that says something.</p>", elem_id="pc-note-said",
                                 elem_classes=["shep-bar-note"])
            with gr.Column(elem_id="pc-squeeze"):
                with gr.Row(elem_id="pc-squeeze-hd", elem_classes=["shep-panel-hd"]):
                    shell.plain_html("<h2>A header whose title runs over two or three lines in a narrow "
                                     "column</h2>", elem_id="pc-squeeze-title")
                shell.plain_html('<div style="height: 600px">A tall body.</div>', elem_id="pc-squeeze-bd")
            with gr.Row(elem_id="pc-fields", elem_classes=["shep-fields"]):
                for name in ("Epochs", "Seed", "Learning rate"):
                    gr.Textbox(label=name, elem_id=f"pc-fields-{name[:2].lower()}")
            with gr.Row(elem_id="pc-grid", elem_classes=["shep-field-grid"]):
                for name in ("Warmup", "Decay", "Patience", "Clip"):
                    gr.Textbox(label=name, elem_id=f"pc-grid-{name.lower()}")
            with gr.Row(elem_id="pc-frow", elem_classes=["shep-field-row"]):
                gr.Textbox(label="Name", elem_id="pc-frow-name")
                gr.Radio(["Trained", "Frozen"], label="Graph backbone", elem_id="pc-frow-choice")
            ctx.help.field("pc-frow-choice", "Graph backbone", "What the base's graph layers do here.")
            # A row of fields whose choice group has a line under its label (Gradio's ``info=``),
            # a line wider than its options and than the row's room beside its neighbour.
            with gr.Row(elem_id="pc-irow", elem_classes=["shep-fields"]):
                gr.Textbox(label="Run name", elem_id="pc-irow-name")
                gr.Radio(["Auto", "CPU"], label="Device", elem_id="pc-irow-choice",
                         info="Where the run computes: the one graphics card this machine has, or "
                              "its processor when no card is free")
            # Two bars whose end group the bar wraps onto a line of its own, and holds on one line.
            for bar, wide in (("pc-endbar", 560), ("pc-endbar-one", 120)):
                with gr.Row(elem_id=bar, elem_classes=["shep-bar"]):
                    with gr.Row(elem_classes=["shep-grp"]):
                        shell.plain_html(f'<div style="width: {wide}px">Facts of the run</div>',
                                         elem_id=f"{bar}-facts")
                    with gr.Row(elem_id=f"{bar}-end", elem_classes=["shep-grp", "shep-grp-end"]):
                        gr.Button("Start", scale=0, min_width=0)
                        gr.Button("Stop", scale=0, min_width=0)
            shell.plain_html(tree, elem_id="pc-tree-box")
            shell.plain_html(f'<div id="pc-c12">{seps}<div style="width: 320px"><table class="shep-tbl" '
                             f'id="pc-whole"><tbody><tr><td class="{CELL_WHOLE}">Record not readable</td>'
                             f'<td>{prose}</td></tr></tbody></table></div></div>', elem_id="pc-c12-box")
            # Two fit boxes with a cell whose words read as one while the room allows
            # (`style.CELL_ROOMY`) beside a column of prose, both sized by `_PIECES_JS` from the
            # measured table: one with the room for the wide form with those words whole (and
            # too little for the table's widest, where unmarked they would wrap), one that holds
            # the table only with those words wrapped.
            roomy = (f'<table class="shep-tbl {FIT_WIDE}"><tbody><tr><td class="shep-nowrap">a cell '
                     f'that never breaks</td><td class="shep-num"><span class="shep-muted {CELL_ROOMY}">'
                     f'recorded epoch 9</span></td><td>a note in plain words that wraps as prose '
                     f'does wherever its column is narrow</td></tr></tbody></table>')
            shell.plain_html(f'<div class="shep-tbl-wrap {FIT}" id="pc-roomy-a">{roomy}</div>'
                             f'<div class="shep-tbl-wrap {FIT}" id="pc-roomy-b">{roomy}</div>',
                             elem_id="pc-roomy-box")
            shell.plain_html(f'<div class="shep-tbl-wrap {FIT}" id="pc-fit"><table class="shep-tbl {FIT_WIDE}">'
                             f'<tbody><tr>{cells}</tr></tbody></table></div>'
                             '<div style="height: 2400px"></div>', elem_id="pc-fit-box")

    def placement(ctx):
        # R-HELP (a bubble covers no control): a phrase keyed to the D8 chip (a tall bubble), the
        # button it explains under it, room on both sides of them, a column of controls on the
        # right side and none on the left.
        side = "".join(f'<button type="button" id="pc-place-c{i}">Control {i}</button>' for i in range(8))
        shell.plain_html(
            '<div id="pc-place-row" style="display: flex; align-items: flex-start; gap: 24px; '
            'padding: 48px 0 640px">'
            '<div id="pc-place-free" style="width: 420px; height: 520px"></div>'
            f'<div id="pc-place-mid" style="width: 220px">{r.phrase_line("d8", control="pc-place-btn", lock=True)}'
            '<button type="button" id="pc-place-btn" disabled>Start</button></div>'
            f'<div id="pc-place-side" style="display: flex; flex-direction: column; gap: 12px">{side}</div>'
            '</div>', elem_id="pc-place")

    def actions(ctx):
        # R-WIDTH's button rule: a narrow panel whose footer holds one action, the same with two
        # actions, and a wide panel whose fields stand side by side, its footer one action.
        with gr.Row(elem_id="pc-span-row"):
            with gr.Column(elem_id="pc-span-a", elem_classes=["shep-panel"], min_width=0):
                gr.Textbox(label="Name", elem_id="pc-span-a-field")
                with gr.Row(elem_classes=["shep-panel-ft"], elem_id="pc-span-a-ft"):
                    gr.Button("Save", elem_id="pc-span-a-btn")
            with gr.Column(elem_id="pc-span-b", elem_classes=["shep-panel"], min_width=0):
                gr.Textbox(label="Name", elem_id="pc-span-b-field")
                with gr.Row(elem_classes=["shep-panel-ft"], elem_id="pc-span-b-ft"):
                    gr.Button("Check", elem_id="pc-span-b-check")
                    gr.Button("Save", elem_id="pc-span-b-btn")
            # One action beside a field in its row, and one action beside its words in a footer.
            with gr.Column(elem_id="pc-span-d", elem_classes=["shep-panel"], min_width=0):
                gr.Textbox(label="Name", elem_id="pc-span-d-name")
                with gr.Row(elem_id="pc-span-d-ft"):
                    gr.Dropdown(["cpu"], value="cpu", label="Device", elem_id="pc-span-d-field")
                    gr.Button("Refresh", elem_id="pc-span-d-btn")
            with gr.Column(elem_id="pc-span-e", elem_classes=["shep-panel"], min_width=0):
                gr.Textbox(label="Name", elem_id="pc-span-e-field")
                with gr.Row(elem_classes=["shep-panel-ft"], elem_id="pc-span-e-ft"):
                    gr.Button("Load", elem_id="pc-span-e-btn")
                    gr.HTML("<span>Not loaded yet</span>", elem_id="pc-span-e-words")
            # One action and its reason slot (`shep-beside`), not drawn while it is empty:
            # Fine-tune's Start bar (its `.shep-ft-start-why` column).
            with gr.Column(elem_id="pc-span-f", elem_classes=["shep-panel"], min_width=0):
                gr.Textbox(label="Name", elem_id="pc-span-f-field")
                with gr.Row(elem_classes=["shep-bar"], elem_id="pc-span-f-ft"):
                    gr.Button("Start", elem_id="pc-span-f-btn")
                    with gr.Column(elem_classes=["shep-beside"], elem_id="pc-span-f-slot", min_width=0):
                        gr.HTML("", elem_id="pc-span-f-why")
            # Two actions in a row, the first in a column of its own with a cover laid over it
            # (Diagnosis' Run Diagnosis and Clear; the L8 close, CK8-3).
            with gr.Column(elem_id="pc-span-g", elem_classes=["shep-panel"], min_width=0):
                gr.Textbox(label="Name", elem_id="pc-span-g-field")
                with gr.Row(elem_id="pc-span-g-ft"):
                    with gr.Column(elem_id="pc-span-g-wrap", min_width=0, scale=1):
                        gr.Button("Run", variant="primary", size="lg", elem_id="pc-span-g-btn")
                        gr.HTML("<span></span>", elem_id="pc-span-g-cover")
                    gr.Button("Clear", size="lg", elem_id="pc-span-g-clear", scale=0, min_width=0)
        # An icon-only action beside a field (a field row's square, ``shep-icon-btn``).
        with gr.Row(elem_classes=["shep-field-row"], elem_id="pc-span-icon-row"):
            gr.Dropdown(["a"], value="a", label="Run", elem_id="pc-span-icon-field")
            gr.Button("↻", elem_classes=["shep-icon-btn"], elem_id="pc-span-icon")
        with gr.Column(elem_id="pc-span-c", elem_classes=["shep-panel"], min_width=0):
            with gr.Row():
                gr.Textbox(label="First", elem_id="pc-span-c-f1")
                gr.Textbox(label="Second", elem_id="pc-span-c-f2")
            with gr.Row(elem_classes=["shep-panel-ft"], elem_id="pc-span-c-ft"):
                gr.Button("Start", elem_id="pc-span-c-btn")

    pages = {**{page: (lambda ctx: None) for page in (*shell.RESEARCH_PAGES, shell.SETTINGS,
                                                       shell.CLINICAL)},
             shell.DATASETS: datasets, shell.TRAINING: placement, shell.FINETUNE: actions}
    with gr.Blocks() as demo:
        ctx = shell.build_shell(demo, pages)
        shell.help_texts(ctx.help)
    return demo


#: The stand-in page's facts as drawn (`_pieces_page`), at 1280 x 1280 (at the display floor's
#: width and no wider than tall, so stacked: the page itself scrolls) with the panel held to 640 px, the squeezed column to 240 px with its body a scroll region, and the field row's and
#: grid's floors set (16rem, 12rem).
_PIECES_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 1280 } });
  await page.addInitScript(QUEUE_JS);
  await page.goto(process.argv[2], { waitUntil: 'load' });
  await page.waitForFunction(() => window.ShepShell !== undefined, null, { timeout: 30000 });
  await page.click('#shep-tab-research-button');
  await page.click('#shep-page-datasets-button');
  await page.waitForSelector('#pc-panel');
  await page.addStyleTag({ content: `
    #pc-panel { max-width: 640px !important; }
    #pc-squeeze { height: 240px !important; max-height: 240px !important; flex: none !important; width: 260px !important; }
    #pc-squeeze-bd { flex: 1 1 auto !important; min-height: 0 !important; overflow: auto !important; }
    #pc-fields { --shep-field-min: 16rem; }
    #pc-grid { --shep-field-min: 12rem; }
    #pc-tree-box { width: 180px; }` });
  const frames = (n) => page.evaluate((n) => new Promise((r) => { const f = (k) => k ? requestAnimationFrame(() => f(k - 1)) : r(); f(n); }), n);
  await page.waitForSelector('#pc-frow-choice .shep-i');
  await page.waitForSelector('#pc-fit[data-shep-narrow]');
  await frames(4);
  const out = await page.evaluate(() => {
    const q = (s) => document.querySelector(s);
    const box = (e) => e.getBoundingClientRect();
    const ink = (e) => { const r = document.createRange(); r.selectNodeContents(e);
      return [...r.getClientRects()].filter((x) => x.width > 0); };
    const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
    const rel = (id) => { const p = q(`#${id} .shep-reason`), mark = ink(p.querySelector('.shep-nb-mark'))[0],
      words = ink(p.querySelector('.shep-nb-text'));
      return { gap: words[0].left - mark.right, colGap: parseFloat(getComputedStyle(p).columnGap),
               wordsRight: Math.max(...words.map((x) => x.right)), boxRight: box(p).right,
               boxLeft: box(p).left, markLeft: mark.left }; };
    const mid = (e) => { const r = box(e); return (r.top + r.bottom) / 2; };
    const title = q('#pc-frow-choice [data-testid="block-info"]'), info = q('#pc-frow-choice .shep-i');
    const lines = ink(q('#pc-tree .shep-tree-label')), fold = box(q('#pc-tree .shep-fold'));
    const hd = q('#pc-squeeze-hd');
    return {
      rel: rel('pc-rel'), relEnd: rel('pc-rel-end'),
      notes: { empty: getComputedStyle(q('#pc-note-empty')).display, said: getComputedStyle(q('#pc-note-said')).display },
      search: { box: mid(q('#pc-search-box input, #pc-search-box textarea')), label: mid(q('#pc-search-lbl .shep-search-lbl')),
                clear: mid(q('#pc-search-clear')) },
      header: { client: hd.clientHeight, scroll: hd.scrollHeight, title: box(q('#pc-squeeze-title')).height,
                height: box(hd).height },
      fields: { floor: 16 * rem, boxes: [...document.querySelectorAll('#pc-fields .block:has(input, textarea)')]
        .map((e) => ({ width: box(e).width, top: Math.round(box(e).top), left: Math.round(box(e).left) })),
        row: box(q('#pc-fields')).width },
      grid: { floor: 12 * rem, boxes: [...document.querySelectorAll('#pc-grid .block:has(input, textarea)')]
        .map((e) => ({ width: box(e).width, left: Math.round(box(e).left) })), row: box(q('#pc-grid')).width },
      choice: { title: box(title), info: box(info) },
      // The row of fields with a choice group's info line: each label's top, each field's top,
      // the info line's lines and box, and its group's and options' boxes.
      irow: (() => {
        const name = q('#pc-irow-name'), group = q('#pc-irow-choice'), note = q('#pc-irow-choice .info-text');
        const label = (e) => box(e.querySelector('[data-testid="block-info"], label > span, legend')).top;
        return { labels: [label(name), label(group)], tops: [box(name).top, box(group).top],
                 noteLines: new Set(ink(note).map((x) => Math.round(x.top))).size,
                 note: box(note), group: box(group), options: box(q('#pc-irow-choice .wrap')) };
      })(),
      // Each bar: its first group's and its end group's boxes and the bar's content edges.
      ends: Object.fromEntries(['pc-endbar', 'pc-endbar-one'].map((id) => {
        const bar = q(`#${id}`), first = bar.firstElementChild, end = q(`#${id}-end`), cs = getComputedStyle(bar);
        return [id, { first: box(first), end: box(end), right: box(bar).right - parseFloat(cs.paddingRight)
                                                                  - parseFloat(cs.borderRightWidth) }];
      })),
      c12: (() => {
        // Each separator's "·" as drawn: where its line starts (its box's left) and whether the
        // fact after it starts the next line; the whole cell's and the prose cell's lines.
        const tops = (e) => new Set(ink(e).map((x) => Math.round(x.top))).size;
        const seps = [];
        for (const b of document.querySelectorAll('#pc-c12 .pc-sepbox')) {
          for (const sep of b.querySelectorAll('.shep-sep')) {
            const t = sep.firstChild, at = t.data.indexOf('·'), rg = document.createRange();
            rg.setStart(t, at); rg.setEnd(t, at + 1);
            const dot = rg.getBoundingClientRect(), next = sep.nextElementSibling;
            const after = next ? ink(next)[0] : null;
            seps.push({ width: box(b).width, fromStart: dot.left - box(b).left,
                        endsLine: !!after && after.top > dot.bottom - 1,
                        drawn: getComputedStyle(sep).visibility !== 'hidden' });
          }
        }
        const cells = [...document.querySelectorAll('#pc-whole td')];
        return { seps, whole: tops(cells[0]), prose: tops(cells[1]) };
      })(),
      tree: { lines: lines.length, first: { top: lines[0].top, bottom: lines[0].bottom },
              fold: { top: fold.top, bottom: fold.bottom } },
    };
  });
  // The roomy boxes, sized from the measured table (K6, never a fixed width): the first as wide
  // as the table at its narrowest with the roomy words whole (a copy in a box marked roomy, as
  // the layout pass measures it), the second as wide as it at its narrowest with them wrapped
  // (a copy in a box not marked), each measured apart beside the boxes; then, at the first
  // one's width, how many lines those words take in a copy of its box not marked roomy (they
  // wrap there: the mark is what keeps them on one line); then a resize so the layout pass
  // measures the boxes.
  out.roomyBox = await page.evaluate(() => {
    const a = document.getElementById('pc-roomy-a'), b = document.getElementById('pc-roomy-b');
    const s = getComputedStyle(a), edges = parseFloat(s.borderLeftWidth) + parseFloat(s.borderRightWidth);
    const copy = (marked, width) => {
      const c = a.cloneNode(true);
      c.removeAttribute('id'); c.removeAttribute('__NARROW__'); c.removeAttribute('__ROOMY__');
      if (marked) { c.setAttribute('__ROOMY__', ''); }
      c.style.cssText = 'position: absolute; visibility: hidden; left: 0; top: 0; width: ' + width;
      a.parentElement.appendChild(c);
      return c;
    };
    const narrowest = (marked) => { const c = copy(marked, 'auto'), t = c.querySelector('table');
      t.style.width = 'min-content'; const w = t.getBoundingClientRect().width; c.remove(); return w; };
    const whole = narrowest(true), wrapped = narrowest(false);
    const widthA = whole + edges + 2, widthB = wrapped + edges + 2;
    a.style.width = widthA + 'px'; b.style.width = widthB + 'px';
    const c = copy(false, widthA + 'px'), r = document.createRange();
    r.selectNodeContents(c.querySelector('.__CELL_ROOMY__'));
    const unmarked = new Set([...r.getClientRects()].filter((q) => q.width > 0).map((q) => Math.round(q.top))).size;
    c.remove();
    return { whole, wrapped, widthA, widthB, unmarked };
  });
  await page.setViewportSize({ width: 1279, height: 1280 }); await frames(2);
  await page.setViewportSize({ width: 1280, height: 1280 }); await frames(4);
  // R-DETAILS: the notice's "Details ›" on its lead's last line (the line's last row of words,
  // the next step's link), and, opened, its rows under the line on the words' edge.
  await page.setViewportSize({ width: 1280, height: 1280 }); await frames(2);
  const details = async () => page.evaluate(() => {
    const n = document.querySelector('#pc-details-notice .shep-nb'), sum = n.querySelector('.shep-nb-more > summary');
    const words = n.querySelector('.shep-nb-line .shep-nb-text'), lead = document.createRange();
    lead.setStart(words, 0); lead.setEndBefore(n.querySelector('.shep-nb-more'));
    const rows = [...lead.getClientRects()].filter((x) => x.width > 0), last = rows[rows.length - 1];
    const s = sum.getBoundingClientRect();
    const kv = n.querySelector('.shep-nb-kv'), k = kv ? kv.getBoundingClientRect() : null;
    const r = document.createRange(); r.selectNodeContents(words.querySelector('.shep-st-w'));
    return { sum: [s.left, s.top, s.right, s.bottom], last: [last.left, last.top, last.right, last.bottom],
             wordsLeft: r.getClientRects()[0].left, kv: k && k.height ? [k.left, k.top, k.right, k.bottom] : null };
  });
  out.details = { closed: await details() };
  await page.click('#pc-details-notice .shep-nb-more > summary'); await frames(2);
  out.details.open = await details();
  await page.click('#pc-details-notice .shep-nb-more > summary'); await frames(2);
  // R-WHY: the dimmed button is described by its phrase; the phrase keyed to the D8 chip opens
  // the one bubble with the chip's text as it is now; the one keyed to a notice focuses its link.
  await page.setViewportSize({ width: 1280, height: 1280 }); await frames(2);
  out.why = { described: await page.evaluate(() => {
    const b = document.getElementById('pc-why-btn'), btn = b.matches('button') ? b : b.querySelector('button');
    const p = document.querySelector('#pc-why-d8 button.shep-why');
    return { describedby: btn.getAttribute('aria-describedby'), phrase: p.id, focusable: p.tabIndex >= 0 && !p.disabled,
             tag: p.tagName };
  }) };
  await page.click('#pc-why-d8 button.shep-why');
  await page.waitForSelector('#shep-help-bubble:not([hidden])');
  out.why.chip = await page.evaluate(() => {
    const flat = (t) => (t || '').replace(/\s+/g, '');
    const bubble = document.getElementById('shep-help-bubble'), p = document.querySelector('#pc-why-d8 button.shep-why');
    return { bubble: flat(bubble.querySelector('.shep-bubble-bd').textContent),
             chip: flat(document.querySelector('#shep-chips #shep-chip-d8-why').textContent),
             title: bubble.querySelector('.shep-bubble-title').textContent, expanded: p.getAttribute('aria-expanded'),
             bubbles: document.querySelectorAll('.shep-bubble').length };
  });
  await page.keyboard.press('Escape'); await frames(2);
  // A dimmed field's description: its note, its help text and its phrase; with the phrase gone,
  // only the phrase's id goes. A phrase drawn before the button it explains: its bubble leaves
  // that button and the phrase uncovered.
  const fieldBy = () => page.evaluate(() => {
    const f = document.querySelector('#pc-why-field textarea, #pc-why-field input');
    return (f.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean);
  });
  out.why.field = { ids: await fieldBy(),
                    phrase: await page.evaluate(() => document.querySelector('#pc-why-field-d8 button.shep-why').id) };
  await page.click('#pc-why-row-d8 button.shep-why');
  await page.waitForSelector('#shep-help-bubble:not([hidden])'); await frames(2);
  out.why.row = await page.evaluate(() => {
    const q = (e) => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
    return { bubble: q(document.getElementById('shep-help-bubble')), control: q(document.getElementById('pc-why-row-btn')),
             phrase: q(document.querySelector('#pc-why-row-d8 button.shep-why')) };
  });
  await page.keyboard.press('Escape'); await frames(2);
  await page.evaluate(() => document.querySelector('#pc-why-field-d8 button.shep-why').remove()); await frames(4);
  out.why.field.after = await fieldBy();
  // The notice keyed by the phrase is drawn out of view first (the L8 S1 check, S1C-10): a gap
  // taller than the window between the notice and the phrase, the phrase scrolled to the
  // window's foot, so activating the phrase must bring the notice into view as well as focus it.
  const noticeSeen = () => page.evaluate(() => {
    const a = document.activeElement, n = document.querySelector('#pc-why-notice .shep-nb'), r = n.getBoundingClientRect();
    return { go: !!a && a.matches('button.shep-nb-go') && n.contains(a),
             inView: r.top >= 0 && r.bottom <= document.documentElement.clientHeight };
  });
  await page.evaluate(() => {
    const gap = document.createElement('div');
    gap.id = 'pc-why-gap'; gap.style.height = `${2 * document.documentElement.clientHeight}px`;
    document.getElementById('pc-why-ws').before(gap);
    document.querySelector('#pc-why-ws button.shep-why').scrollIntoView({ block: 'end' });
  }); await frames(2);
  const whyBefore = await noticeSeen();
  await page.click('#pc-why-ws button.shep-why'); await frames(4);
  out.why.notice = { before: whyBefore.inView, ...(await noticeSeen()) };
  await page.evaluate(() => document.getElementById('pc-why-gap').remove()); await frames(2);
  out.roomy = await page.evaluate(() => Object.fromEntries(['pc-roomy-a', 'pc-roomy-b'].map((id) => {
    const b = document.getElementById(id), span = b.querySelector('.__CELL_ROOMY__');
    const r = document.createRange(); r.selectNodeContents(span);
    return [id, { roomy: b.hasAttribute('__ROOMY__'), narrow: b.hasAttribute('__NARROW__'),
                  lines: new Set([...r.getClientRects()].filter((q) => q.width > 0).map((q) => Math.round(q.top))).size,
                  sideways: b.scrollWidth - b.clientWidth }];
  })));
  // The fit box scrolled sideways and the page scrolled to its end, then anything drawn: the
  // layout pass runs and measures the box, and neither scroll moves.
  await page.evaluate(() => { const fit = document.getElementById('pc-fit'); fit.scrollLeft = 120;
    window.scrollTo(0, document.scrollingElement.scrollHeight); });
  await frames(2);
  out.scroll = { before: await page.evaluate(() => ({ fit: document.getElementById('pc-fit').scrollLeft, page: window.scrollY,
                                                      wide: document.getElementById('pc-fit').scrollWidth > document.getElementById('pc-fit').clientWidth })) };
  await page.evaluate(() => document.body.appendChild(document.createElement('div')));
  await frames(4);
  out.scroll.after = await page.evaluate(() => ({ fit: document.getElementById('pc-fit').scrollLeft, page: window.scrollY }));
  // R-HELP: the tall bubble of a phrase with controls on one side and none on the other, both
  // sides in the window: where it opens, and every control it lies over. A window 840 px tall,
  // so the phrase's bubble (its chip's answer, within the bubble's budget since the L8 close,
  // and 44 px shorter since its "Esc to close" row went to the head, about 300 px) is tall in it.
  await page.setViewportSize({ width: 1280, height: 840 }); await frames(2);
  await page.click('#shep-page-training-button');
  await page.waitForSelector('#pc-place-row button.shep-why');
  await page.evaluate(() => { window.scrollTo(0, 0); document.getElementById('pc-place-row').scrollIntoView({ block: 'start' }); });
  await frames(4);
  await page.click('#pc-place-row button.shep-why');
  await page.waitForSelector('#shep-help-bubble:not([hidden])'); await frames(4);
  out.place = await page.evaluate(() => {
    const q = (e) => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
    const bubble = document.getElementById('shep-help-bubble'), b = q(bubble);
    const over = (r) => r[0] < b[2] && b[0] < r[2] && r[1] < b[3] && b[1] < r[3];
    const controls = [...document.querySelectorAll('button, input:not([type=hidden]), select, textarea, [role=radio], [role=checkbox]')]
      .filter((c) => !bubble.contains(c) && c.getClientRects().length && getComputedStyle(c).visibility !== 'hidden');
    return { bubble: b, height: b[3] - b[1], window: [document.documentElement.clientWidth, document.documentElement.clientHeight],
             phrase: q(document.querySelector('#pc-place-row button.shep-why')), control: q(document.getElementById('pc-place-btn')),
             side: q(document.getElementById('pc-place-side')), free: q(document.getElementById('pc-place-free')),
             covers: controls.filter((c) => over(q(c))).map((c) => c.id || c.className || c.tagName) };
  });
  await page.keyboard.press('Escape'); await frames(2);
  // R-HELP's slide (the L8 close): the same phrase near the window's right edge, its bubble's
  // height measured above, a control in each of the two alignments beside it and one above and
  // below it; the page itself hidden, so only this scene's controls count.
  await page.setViewportSize({ width: 1280, height: 1280 }); await frames(2);
  out.slide = await page.evaluate(async (h) => {
    const frames = (n) => new Promise((r) => { const f = (k) => k ? requestAnimationFrame(() => f(k - 1)) : r(); f(n); });
    document.querySelector('gradio-app').style.visibility = 'hidden';
    const vw = document.documentElement.clientWidth, cy = 640, w = 320;
    const scene = document.createElement('div'); scene.id = 'pc-slide'; document.body.appendChild(scene);
    const put = (html, css) => { const d = document.createElement('div'); d.innerHTML = html;
      d.style.cssText = `position: fixed; visibility: visible; ${css}`; scene.appendChild(d); return d; };
    const phrase = document.querySelector('#pc-place-row button.shep-why').cloneNode(true);
    phrase.removeAttribute('id'); phrase.setAttribute('data-for', 'pc-slide-btn');
    const line = put('', `left: ${vw - 200}px; top: ${cy - 12}px; width: 180px`);
    line.appendChild(phrase);
    line.insertAdjacentHTML('beforeend', '<button type="button" id="pc-slide-btn" disabled>Start</button>');
    await frames(2);
    const g = line.getBoundingClientRect(), left = g.left - 10 - w + 40;
    put('<button type="button" id="pc-slide-a">A</button>', `left: ${left}px; top: ${cy + h / 2 + 40}px`);
    put('<button type="button" id="pc-slide-b">B</button>', `left: ${left}px; top: ${cy - h / 2 - 70}px`);
    put(`<button type="button" id="pc-slide-c" style="width: ${g.width}px">C</button>`, `left: ${g.left}px; top: ${g.top - 60}px`);
    put(`<button type="button" id="pc-slide-d" style="width: ${g.width}px">D</button>`, `left: ${g.left}px; top: ${g.bottom + 40}px`);
    await frames(2);
    phrase.click(); await frames(8);
    const q = (e) => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
    const bubble = document.getElementById('shep-help-bubble'), b = q(bubble);
    // A cover as the placement counts one (help.py's controlBoxes): a control's box less a pixel
    // at each edge, so a place that only meets its edge is none. The slide steps put the chosen
    // place's edge anywhere in the step above A, the last pixel included.
    const over = (r) => r[0] + 1 < b[2] && b[0] < r[2] - 1 && r[1] + 1 < b[3] && b[1] < r[3] - 1;
    const out = { bubble: b, phrase: q(phrase), line: q(line), shown: !bubble.hidden,
                  covers: [...scene.querySelectorAll('button')].filter((c) => c !== phrase && over(q(c))).map((c) => c.id) };
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })); await frames(2);
    scene.remove(); document.querySelector('gradio-app').style.visibility = '';
    return out;
  }, out.place.height);
  await frames(2);
  // R-HELP's shorter place (the L8 close, CK8-1): the same phrase at the window's left edge, a
  // control down the window on its right (past a bubble's width), one above it and one under it lower than the bubble's
  // head, lead and two lines but higher than its whole height: no place of its whole height is
  // clear, a shorter one under the phrase is.
  out.cap = await page.evaluate(async (h) => {
    const frames = (n) => new Promise((r) => { const f = (k) => k ? requestAnimationFrame(() => f(k - 1)) : r(); f(n); });
    document.querySelector('gradio-app').style.visibility = 'hidden';
    const vh = document.documentElement.clientHeight, cy = 300;
    const scene = document.createElement('div'); scene.id = 'pc-cap'; document.body.appendChild(scene);
    const put = (html, css) => { const d = document.createElement('div'); d.innerHTML = html;
      d.style.cssText = `position: fixed; visibility: visible; ${css}`; scene.appendChild(d); return d; };
    const phrase = document.querySelector('#pc-place-row button.shep-why').cloneNode(true);
    phrase.removeAttribute('id'); phrase.setAttribute('data-for', 'pc-cap-btn');
    const line = put('', `left: 16px; top: ${cy - 12}px; width: 180px`);
    line.appendChild(phrase);
    line.insertAdjacentHTML('beforeend', '<button type="button" id="pc-cap-btn" disabled>Start</button>');
    await frames(2);
    const g = line.getBoundingClientRect();
    put(`<button type="button" id="pc-cap-r" style="width: 40px; height: ${vh - 16}px">R</button>`, `left: ${g.left + 400}px; top: 8px`);
    put(`<button type="button" id="pc-cap-a" style="width: ${g.width}px">A</button>`, `left: ${g.left}px; top: ${g.top - 60}px`);
    put('<button type="button" id="pc-cap-b" style="width: 320px">B</button>', `left: ${g.left}px; top: ${g.bottom + 10 + 0.8 * h}px`);
    await frames(2);
    phrase.click(); await frames(8);
    const q = (e) => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
    const bubble = document.getElementById('shep-help-bubble'), b = q(bubble), bd = bubble.querySelector('.shep-bubble-bd');
    const over = (r) => r[0] < b[2] && b[0] < r[2] && r[1] < b[3] && b[1] < r[3];
    const out = { bubble: b, height: b[3] - b[1], whole: h, line: q(line), shown: !bubble.hidden,
                  covers: [...scene.querySelectorAll('button')].filter((c) => c !== phrase && over(q(c))).map((c) => c.id),
                  text: q(bd), lead: q(bd.firstElementChild), cue: bd.hasAttribute('data-shep-more'),
                  stop: bd.hasAttribute('tabindex') || bd.getAttribute('role') === 'region' };
    // Scrolled to its end, its last part (the Ref line) is read whole and the cue is gone.
    bd.scrollTop = bd.scrollHeight; await frames(4);
    out.end = { text: q(bd), last: q(bd.lastElementChild), cue: bd.hasAttribute('data-shep-more'), top: bd.scrollTop };
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })); await frames(2);
    scene.remove(); document.querySelector('gradio-app').style.visibility = '';
    return out;
  }, out.place.height);
  await frames(2);
  // R-HELP's narrower place (the L8 close's final check, F4): the same phrase at the window's left
  // edge, a control down the window on its right 250 px past it (closer than a whole bubble's
  // width, farther than the least), one above it and one under it: no place of the bubble's
  // width is clear at any height, a narrower one beside the phrase is.
  out.narrow = await page.evaluate(async () => {
    const frames = (n) => new Promise((r) => { const f = (k) => k ? requestAnimationFrame(() => f(k - 1)) : r(); f(n); });
    document.querySelector('gradio-app').style.visibility = 'hidden';
    const vh = document.documentElement.clientHeight, cy = 300;
    const scene = document.createElement('div'); scene.id = 'pc-narrow'; document.body.appendChild(scene);
    const put = (html, css) => { const d = document.createElement('div'); d.innerHTML = html;
      d.style.cssText = `position: fixed; visibility: visible; ${css}`; scene.appendChild(d); return d; };
    const phrase = document.querySelector('#pc-place-row button.shep-why').cloneNode(true);
    phrase.removeAttribute('id'); phrase.setAttribute('data-for', 'pc-narrow-btn');
    const line = put('', `left: 16px; top: ${cy - 12}px; width: 180px`);
    line.appendChild(phrase);
    line.insertAdjacentHTML('beforeend', '<button type="button" id="pc-narrow-btn" disabled>Start</button>');
    await frames(2);
    const g = line.getBoundingClientRect();
    put(`<button type="button" id="pc-narrow-r" style="width: 40px; height: ${vh - 16}px">R</button>`, `left: ${g.right + 250}px; top: 8px`);
    put(`<button type="button" id="pc-narrow-a" style="width: ${g.width}px">A</button>`, `left: ${g.left}px; top: ${g.top - 60}px`);
    put(`<button type="button" id="pc-narrow-b" style="width: ${g.width}px">B</button>`, `left: ${g.left}px; top: ${g.bottom + 18}px`);
    await frames(2);
    phrase.click(); await frames(8);
    const q = (e) => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
    const bubble = document.getElementById('shep-help-bubble'), b = q(bubble), bd = bubble.querySelector('.shep-bubble-bd');
    const over = (r) => r[0] + 1 < b[2] && b[0] < r[2] - 1 && r[1] + 1 < b[3] && b[1] < r[3] - 1;
    const out = { bubble: b, width: b[2] - b[0], line: q(line), shown: !bubble.hidden,
                  covers: [...scene.querySelectorAll('button')].filter((c) => c !== phrase && over(q(c))).map((c) => c.id),
                  text: q(bd), lead: q(bd.firstElementChild) };
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })); await frames(2);
    // Opened again where a whole-width place is clear, it takes its whole width.
    scene.querySelector('#pc-narrow-r').parentElement.remove(); await frames(2);
    phrase.click(); await frames(8);
    out.again = { width: bubble.getBoundingClientRect().width };
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })); await frames(2);
    scene.remove(); document.querySelector('gradio-app').style.visibility = '';
    return out;
  });
  await frames(2);
  // R-WIDTH's button rule: each footer's actions, their widths and their words' widths, and the
  // footer's content box.
  await page.click('#shep-page-finetune-button');
  await page.waitForSelector('#pc-span-c-btn');
  await page.addStyleTag({ content: `
    #pc-span-a, #pc-span-b, #pc-span-d, #pc-span-e, #pc-span-f { flex: none !important; width: 300px !important; }
    #pc-span-f-slot:not(:has(.shep-reason)) { display: none !important; }
    #pc-span-c { flex: none !important; width: 900px !important; }
    #pc-span-g { flex: none !important; width: 500px !important; }
    #pc-span-g-wrap { position: relative; }
    #pc-span-g-cover { position: absolute !important; inset: 0; pointer-events: none; }` });
  await page.setViewportSize({ width: 1279, height: 1280 }); await frames(2);
  await page.setViewportSize({ width: 1280, height: 1280 }); await frames(4);
  const spanOf = () => page.evaluate(() => Object.fromEntries(['a', 'b', 'c', 'd', 'e', 'f', 'g'].map((k) => {
    const ft = document.getElementById(`pc-span-${k}-ft`), s = getComputedStyle(ft), r = ft.getBoundingClientRect();
    const room = [r.left + ft.clientLeft + parseFloat(s.paddingLeft), r.right - ft.clientLeft - parseFloat(s.paddingRight)];
    const buttons = [...ft.querySelectorAll('button')].map((b) => {
      const c = b.cloneNode(true); c.removeAttribute('id');
      c.style.cssText = 'position: absolute; visibility: hidden; width: max-content; min-width: 0; flex: none';
      document.body.appendChild(c); const words = c.getBoundingClientRect().width; c.remove();
      const q = b.getBoundingClientRect();
      return { id: b.id, left: q.left, right: q.right, width: q.width, words };
    });
    return [k, { span: ft.hasAttribute('data-shep-span'), room, buttons, gap: parseFloat(s.columnGap) || 0 }];
  })));
  out.span = await spanOf();
  // Its reason drawn in the slot beside the one action (`f`): the bar measured again.
  await page.evaluate(() => { const w = document.getElementById('pc-span-f-why');
    const at = w.querySelector('.html-container > *') || w.querySelector('.html-container') || w;
    at.innerHTML = '<span class="shep-reason">Needs a dataset</span>'; });
  await frames(4);
  out.span.fDrawn = (await spanOf()).f;
  out.span.icon = await page.evaluate(() => {
    const q = document.getElementById('pc-span-icon').getBoundingClientRect();
    return { width: q.width, height: q.height };
  });
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def pieces_seen(tmp_path_factory):
    """`_PIECES_JS` on `_pieces_page`, served as the service mounts it, once for the module."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    from src.webui.style import CELL_ROOMY, NARROW_ATTR, ROOMY_ATTR

    with served(_pieces_page(), **mount_options()) as base:
        return run_node(_PIECES_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
                        .replace("__CELL_ROOMY__", CELL_ROOMY).replace("__ROOMY__", ROOMY_ATTR)
                        .replace("__NARROW__", NARROW_ATTR),
                        tmp_path_factory.mktemp("pieces"), base[:-len("gradio_api")])


def test_a_notices_details_sits_on_its_lead_line_and_opens_under_it(pieces_seen):
    """R-DETAILS (the owner's C of 2026-11-24): a one-line notice drew its "Details ›" alone on
    a line under it. Where the lead's last line has room, its summary now lies in that line box,
    after the words, and its rows open under the line, on the words' edge."""
    closed, opened = pieces_seen["details"]["closed"], pieces_seen["details"]["open"]
    s, last = closed["sum"], closed["last"]
    mid = (s[1] + s[3]) / 2
    assert last[1] <= mid <= last[3] and s[0] >= last[2], closed
    assert closed["kv"] is None, closed
    kv = opened["kv"]
    assert kv is not None and kv[1] >= opened["last"][3] - 1, opened
    assert abs(kv[0] - opened["wordsLeft"]) <= 1, opened


def test_a_dimmed_controls_phrase_opens_or_locates_its_one_reason(pieces_seen):
    """R-WHY (the owner's D6 of 2026-11-24): "see above" pointed at a reason that may have
    scrolled away or sit in another region, and the full reason was repeated beside each
    button. A phrase keyed to the D8 chip opens the one help bubble at the phrase with the
    chip's hidden text as it is now (no copy, no second tooltip; the part of it that answers the
    phrase, `chips.D8_WHY_ID`, the L8 close's C9); one keyed to a notice brings
    the notice into view and moves the focus to its link; the dimmed button is described by
    its phrase (``aria-describedby``, set by the shell's head script from ``data-for``)."""
    why = pieces_seen["why"]
    assert why["described"]["describedby"] == why["described"]["phrase"], why
    assert why["described"]["tag"] == "BUTTON" and why["described"]["focusable"], why
    chip = why["chip"]
    assert chip["bubble"] and chip["bubble"] == chip["chip"], chip
    assert chip["title"] == "Operator controls" and chip["expanded"] == "true", chip
    assert chip["bubbles"] == 1, chip
    # The notice was out of view when its phrase was activated: it came into view, its link
    # focused.
    assert why["notice"] == {"before": False, "go": True, "inView": True}, why


def test_a_dimmed_fields_description_keeps_its_note_its_help_and_its_phrase(pieces_seen):
    """The L8 S1 check (S1C-2): two head scripts wrote a dimmed field's ``aria-describedby``, the
    field help's (its note and its help text) and the shell's (R-WHY's phrase), and each replaced
    the whole attribute, so the last to run dropped the other's ids (Test's Run select and
    Fine-tune's Run kept only their help text, or only their phrase). Each now adds and takes
    back only its own ids (`help.DESCRIBED_BY_JS`): the field is described by its note, its help
    text and its phrase, and with the phrase gone its note and its help text stay."""
    field = pieces_seen["why"]["field"]
    note, text = "shep-info-pc-why-field", "shep-help-text-pc-why-field"
    assert {note, text, field["phrase"]} <= set(field["ids"]), field
    assert field["ids"].index(note) < field["ids"].index(text), field
    assert field["phrase"] not in field["after"] and {note, text} <= set(field["after"]), field


def test_a_phrases_bubble_leaves_the_control_it_explains_and_the_phrase_uncovered(pieces_seen):
    """The L8 S1 check (S1C-1): a phrase keyed to the D8 chip opens the one help bubble, which
    kept uncovered only the phrase's own line, so the tall bubble fell on the button the phrase
    explains (Test's Start test and Register, Models' Reload). The controls a phrase names
    (``data-for``) are kept uncovered with its line, as a field is for its ⓘ (R-HELP)."""
    row = pieces_seen["why"]["row"]

    def overlap(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    assert not overlap(row["bubble"], row["control"]), row
    assert not overlap(row["bubble"], row["phrase"]), row


def test_a_tall_bubble_opens_on_the_side_that_covers_no_control(pieces_seen):
    """R-HELP (the owner's C9 of 2026-11-24: a bubble covers no control; the L8 S1 fix pass: 20
    of 24 read-only phrase bubbles still lay over a nearby field or button). The one placement
    tries beside, then above, then below, and took the first side that fitted the window and
    kept the field (here the phrase and the button it explains) clear, though it lay over other
    controls. Among the sides it tries it now prefers one that covers no drawn control: a tall
    bubble beside a phrase with a column of controls on its right and none on its left opens
    on the left, beside the phrase, and lies over no control (its field still clear)."""
    place = pieces_seen["place"]

    def overlap(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    bubble = place["bubble"]
    assert place["height"] > place["window"][1] / 3, place          # a tall bubble
    assert bubble[0] >= 0 and bubble[2] <= place["window"][0], place
    assert place["covers"] == [], place
    assert not overlap(bubble, place["side"]), place
    assert not overlap(bubble, place["phrase"]) and not overlap(bubble, place["control"]), place
    assert bubble[2] <= place["phrase"][0], place                    # beside it, on the free side


def test_a_bubble_slides_along_its_side_to_a_place_that_covers_no_control(pieces_seen):
    """R-HELP (the owner's C9 of 2026-11-24; the L8 close): with the D8 phrase's bubble in its
    budget, 8 of 28 read-only phrase bubbles still lay over a control, because each side was
    tried only aligned from the phrase or ending at it, and in a 720 px window both alignments
    of every side met a control while a place between them was clear. A phrase near the
    window's right edge, a control in each alignment on its left and one above and one below
    it: the bubble slides along its left side to the place between, beside the phrase, over no
    control (the phrase and the control it explains still clear). A cover is read as the
    placement counts one, a control's box less a pixel at each edge: with the bubble 44 px
    shorter (its "Esc to close" row gone, 2026-11-25) the chosen step's bottom met A's top by
    0.55 px, an edge the placement rightly counts as no cover."""
    slide = pieces_seen["slide"]

    def overlap(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    assert slide["shown"] and slide["covers"] == [], slide
    assert slide["bubble"][2] <= slide["line"][0], slide             # beside it, on its left
    assert not overlap(slide["bubble"], slide["line"]), slide


def test_a_bubble_no_place_of_whose_height_is_clear_opens_shorter_where_it_covers_no_control(pieces_seen):
    """R-HELP (the owner's C9 of 2026-11-24: "covers no control, readable, the full reference
    reachable"; the L8 close, CK8-1): a read-only phrase's answer, about 300 px tall, still lay
    over a control in 17 of 56 openings from 1850 x 960 to 1280 x 720 (Fine-tune's whole Device
    field at 1550 x 830), because where every place of its whole height met a control the
    placement took the one over the fewest. A phrase at the window's left edge, a control along
    its right, one above it and one under it closer than the bubble's height: the bubble opens
    under the phrase, shorter than its whole height, over no control, its lead read whole and
    its text under the scroll cue; scrolled to its end, its last line (the Ref line) is read whole
    and the cue is gone. Its text takes the shell's cue (LR4, lane S) but is no focus stop of
    the page (lane P1's region stop, for a page's region): at the merge of the two, the walk's Tab
    ended in a bubble's text under a panel (checkpoint B's run)."""
    cap = pieces_seen["cap"]

    def overlap(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    assert cap["shown"] and cap["covers"] == [], cap
    assert not overlap(cap["bubble"], cap["line"]) and cap["bubble"][1] >= cap["line"][3], cap   # under it
    assert cap["height"] < cap["whole"], cap                                       # shorter than whole
    assert cap["lead"][3] <= cap["text"][3] and cap["cue"], cap                     # its lead whole, the cue
    assert not cap["stop"], cap                                                    # no region stop
    end = cap["end"]
    assert end["top"] > 0 and end["last"][3] <= end["text"][3] + 1 and not end["cue"], cap


def test_a_bubble_no_place_of_whose_width_is_clear_opens_narrower_where_it_covers_no_control(pieces_seen):
    """R-HELP (the owner's C9 of 2026-11-24: "covers no control, readable, the full reference
    reachable"; the L8 close's final check, F4): configured at 1850 x 960 the pinned Training
    "Dataset" bubble lay over the run bar's fingerprint facts, the Batch size field and the
    Viewing select, because beside a field in a dense bar every place of its width met a control
    at any height down to its least, and the placement then took the place over the fewest. A
    phrase at the window's left edge, a control down the window 250 px past it on its right, one
    above it and one under it: the bubble opens beside the phrase, narrower than its whole width
    (220 px at the least), over no control, its lead read whole; with that control gone it
    opens at its whole width again."""
    narrow = pieces_seen["narrow"]

    def overlap(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    assert narrow["shown"] and narrow["covers"] == [], narrow
    assert not overlap(narrow["bubble"], narrow["line"]) and narrow["bubble"][0] >= narrow["line"][2], narrow
    assert 220 - 0.5 <= narrow["width"] < narrow["again"]["width"] - 0.5, narrow
    assert narrow["lead"][3] <= narrow["text"][3], narrow                          # its lead whole


def test_a_button_spans_only_the_one_action_area_no_wider_than_its_fields(pieces_seen):
    """R-WIDTH's button rule (the owner's D12 of 2026-11-24: "whether a button is full width
    depends on its action area"; the L8 S1 check, S1C-4: never built): Gradio grows a button with
    its row and stretches it in a column, so a footer's actions took its whole width whatever it
    held. A button is its words' width, full width only as the single action of an area no wider
    than its fields (the layout pass's mark, ``data-shep-span``): a narrow panel's one action
    spans its footer; two actions in the same footer, or one action under a wide row of fields,
    keep their words' width, and so does one action beside a field or beside its words on its
    line (the L8 S2 survey: Fine-tune's Refresh beside Device, Models' Load beside its state), and
    one action beside a reason slot (``shep-beside``), drawn or empty: Fine-tune's Start spanned
    its bar while its reason slot was empty (the L8 close; S2's open item 6), and kept its words'
    width only by a page copy of the button rule. Two actions in a row, the first in a column of
    its own under a cover, stand together (the L8 close, CK8-3: Diagnosis' column grew, and Run
    Diagnosis stood a 230 px hole away from Clear)."""
    span = pieces_seen["span"]
    one, two, wide, field, words = (span[k] for k in "abcde")
    assert [len(box["buttons"]) for box in (one, two, wide, field, words)] == [1, 2, 1, 1, 1], span
    # Two actions, one action under a wide row of fields, or one action beside a field or its
    # words: each its words' width.
    for button in two["buttons"] + wide["buttons"] + field["buttons"] + words["buttons"]:
        assert button["width"] <= button["words"] + 1, span
    # One action in a footer no wider than the panel's field: it spans the footer.
    (button,) = one["buttons"]
    assert abs(button["left"] - one["room"][0]) <= 1 and abs(button["right"] - one["room"][1]) <= 1, one
    assert one["span"] and not any(box["span"] for box in (two, wide, field, words)), span
    # One action with a reason slot beside it (Fine-tune's Start; the L8 close): never spanned,
    # its words' width with the slot empty and with its reason drawn, one width in both.
    empty, drawn = span["f"], span["fDrawn"]
    assert not empty["span"] and not drawn["span"], span
    (before,), (after,) = empty["buttons"], drawn["buttons"]
    assert before["width"] <= before["words"] + 1 and abs(before["width"] - after["width"]) <= 1, (empty, drawn)
    # Two actions in a row, the first in a column of its own under a cover (Diagnosis' Run
    # Diagnosis and Clear; the L8 close, CK8-3): each its words' width, side by side, no more
    # than the row's gap between them (its column grew, and a 230 px hole stood between them).
    pair = span["g"]
    assert len(pair["buttons"]) == 2 and not pair["span"], pair
    first, second = pair["buttons"]
    assert all(b["width"] <= b["words"] + 1 for b in pair["buttons"]), pair
    assert 0 <= second["left"] - first["right"] <= pair["gap"] + 1, pair
    # A role's own size stays (the rule is the least specific): an icon-only button beside a
    # field is a square (Test's Run ↻ became a narrow sliver under the first rule).
    icon = span["icon"]
    assert abs(icon["width"] - icon["height"]) <= 1, icon


def test_a_counts_words_read_as_one_only_while_the_table_has_the_room(pieces_seen):
    """The sweep's L7 check (D13): the Models tree's "recorded epoch 9" stood on two lines in
    every older run's row at 1850 x 960 while the Model column had room; bound always, the tree
    dropped its Epochs, Files and Fingerprint at 1550 x 830 and 1080 x 1920. A cell of class
    `style.CELL_ROOMY` reads as one line while its fit box holds the wide form with it whole
    (the layout pass's second measure, `style.ROOMY_ATTR`); in a box that holds the wide form
    only with those words wrapped, they wrap and the wide form stays, nothing sideways."""
    roomy, box = pieces_seen["roomy"], pieces_seen["roomyBox"]
    wide, tight = roomy["pc-roomy-a"], roomy["pc-roomy-b"]
    # K6 (the owner, 2026-11-24: tests must catch the old problem): the boxes come from the
    # measured table, not a fixed width. The first is wider than the table's narrowest with the
    # words wrapped and too narrow for them whole unmarked (they take two lines there), so only
    # the roomy mark keeps them on one line: without the layout pass's second measure they wrap.
    assert box["wrapped"] < box["whole"] and box["unmarked"] > 1, box
    assert wide["roomy"] and not wide["narrow"] and wide["lines"] == 1, roomy
    assert not tight["roomy"] and not tight["narrow"] and tight["lines"] > 1, roomy
    assert wide["sideways"] <= 0 and tight["sideways"] <= 0, roomy


def test_a_separator_never_starts_a_line_and_a_whole_cell_keeps_its_line(pieces_seen):
    """C12 (the L6 check): Test's identity line wrapped with its separator at
    the next line's start ("· synthetic …", 1550 px), and the Models table
    broke "Fine-tune, full" and "Record not readable" while its Model column
    had room. A separator is joined to the fact before it (`renderers.SEP`:
    a no-break space, then "· "), so in a box of any width a line ends at it
    and never starts with it; a cell whose value reads as one
    (`style.CELL_WHOLE`) keeps its line while a column of prose beside it
    wraps. The sweep's L7 (SW-LK2, SW-LK7: Fine-tune's facts line ended in
    a dangling " · "): a separator the line breaks after is not drawn (the
    shell's layout pass marks it, its box kept), so no drawn separator ends
    a line either."""
    facts = pieces_seen["c12"]
    ends = [x for x in facts["seps"] if x["endsLine"]]
    assert ends, facts["seps"]                                 # some line breaks after one
    assert not [x for x in ends if x["drawn"]], ends           # and draws no separator there
    assert [x for x in facts["seps"] if not x["endsLine"] and x["drawn"]], facts["seps"]
    starts = [x for x in facts["seps"] if x["fromStart"] < 1]
    assert not starts, starts
    assert facts["whole"] == 1 and facts["prose"] > 1, facts


def test_a_relations_words_start_beside_its_mark_and_its_page_still_places_it(pieces_seen):
    """S1 of the sweep's integration (the lanes' L2 R-a, L3 R1, L5 R2): a relation led by a mark
    (`renderers.phrase_line`) in a box wider than its words starts its words one column gap after
    its mark (the mark's ``auto`` column took the room the words left: 74 px on Fine-tune, 209 px
    on Test), and a page that places it at its line's end (``justify-content``) still does."""
    rel, end = pieces_seen["rel"], pieces_seen["relEnd"]
    assert rel["gap"] <= rel["colGap"] + 1, rel
    assert abs(rel["markLeft"] - rel["boxLeft"]) <= 1, rel
    assert end["gap"] <= end["colGap"] + 1 and abs(end["wordsRight"] - end["boxRight"]) <= 1, end


def test_an_empty_bar_note_takes_no_room_and_a_note_that_says_something_is_drawn(pieces_seen):
    """S2 (L1 R1): a bar's note (``shep-bar-note``, a ``gr.HTML``, which always draws its
    container and the element in it) is hidden while it says nothing and drawn once it does;
    the shared rule tested the container, so no empty note was ever hidden."""
    assert pieces_seen["notes"] == {"empty": "none", "said": "block"}, pieces_seen["notes"]


def test_a_panels_header_keeps_its_words_in_a_column_too_short_for_it(pieces_seen):
    """S3 (L1 R3): a panel's header (``shep-panel-hd``, a row in a column) never shrinks under
    its words when the column is too short for its body (a drawer's header was squeezed to its
    48 px floor at 1366 x 768, its two lines of title under the body)."""
    hd = pieces_seen["header"]
    assert hd["scroll"] <= hd["client"] + 1 and hd["height"] >= hd["title"], hd


def test_a_search_rows_label_and_clear_stand_on_the_boxs_middle_line_in_a_bar(pieces_seen):
    """S5 (L4 b): in a bar, whose groups stand on one bottom line, a search row's "Search" and
    Clear stay on its box's middle line (they sank to its bottom; Models set it by its id)."""
    s = pieces_seen["search"]
    assert abs(s["label"] - s["box"]) <= 1.5 and abs(s["clear"] - s["box"]) <= 1.5, s


def test_a_row_of_fields_and_a_grid_of_fields_reach_the_fields_in_gradios_form(pieces_seen):
    """S7 (L2 R-b): Gradio draws a row's adjacent fields in one ``.form``; the shared row of
    fields (``shep-fields``) and grid of fields (``shep-field-grid``) reach them there: each
    field at least its floor (``--shep-field-min``), a row wrapping whole fields where one line
    cannot hold them at their floors (they stood on one line in equal shares under it), a grid's
    fields in columns of one width (the form stood in the grid's first column, one field a
    line)."""
    f, g = pieces_seen["fields"], pieces_seen["grid"]
    assert len(f["boxes"]) == 3 and all(b["width"] >= f["floor"] - 0.5 for b in f["boxes"]), f
    assert len({b["top"] for b in f["boxes"]}) > 1, f                      # wrapped, whole fields
    assert len(g["boxes"]) == 4 and all(b["width"] >= g["floor"] - 0.5 for b in g["boxes"]), g
    assert len({b["left"] for b in g["boxes"]}) > 1, g
    assert max(b["width"] for b in g["boxes"]) - min(b["width"] for b in g["boxes"]) <= 1, g


def test_a_choice_groups_title_and_its_help_stay_on_one_line_in_a_field_row(pieces_seen):
    """S8 (L2 R-c): in a field row (``shep-field-row``), a choice group's title and the ⓘ after it
    (its own children) stand on one line (the row drew each field as a column, so the ⓘ took a
    line of its own under the title)."""
    c = pieces_seen["choice"]
    assert c["info"]["top"] < c["title"]["bottom"] and c["info"]["bottom"] > c["title"]["top"], c
    assert c["info"]["left"] >= c["title"]["right"] - 1, c


def test_a_choice_groups_info_line_wraps_in_its_row_and_the_rows_labels_share_a_top(pieces_seen):
    """The sweep's L7 (SW-LK2): Fine-tune's Device group was as wide as its info line (Gradio's
    ``info=``) on one line, wider than its options, and pushed Run name off its row; in a row
    of fields (``shep-fields``), aligned by their bottoms, a field with such a line lifted its
    label above its neighbour's. A choice group's info line wraps inside the group and never
    sets its width, so a neighbour that fits beside its options stays on its line, and the
    row's labels share one top line."""
    i = pieces_seen["irow"]
    assert abs(i["tops"][0] - i["tops"][1]) <= 1, i                      # one line of fields
    assert abs(i["labels"][0] - i["labels"][1]) <= 1, i                  # labels on one top line
    assert i["noteLines"] > 1 and i["note"]["right"] <= i["group"]["right"] + 1, i


def test_an_end_group_the_bar_wraps_alone_starts_its_line_and_one_that_fits_ends_it(pieces_seen):
    """The sweep's L7 (SW-LK5): Training's actions, the bar's end group (``shep-grp-end``), wrapped
    onto a line of their own stood at its end, 643 px in from the bar's edge at 1550 x 830, the
    line's start empty. An end group alone on its line starts it, on the bar's edge (as its first
    group does); one the line holds beside the other groups still ends the line."""
    alone, one = pieces_seen["ends"]["pc-endbar"], pieces_seen["ends"]["pc-endbar-one"]
    assert alone["end"]["top"] >= alone["first"]["bottom"] - 1, alone               # wrapped
    assert abs(alone["end"]["left"] - alone["first"]["left"]) <= 1, alone           # starts it
    assert one["end"]["top"] < one["first"]["bottom"], one                          # one line
    assert abs(one["end"]["right"] - one["right"]) <= 1, one                        # ends it


def test_a_wrapped_names_fold_toggle_stands_on_its_first_line(pieces_seen):
    """S4 (L4 a): in the shared tree (``shep-mtree``) the fold toggle of a name that wraps stands
    on its first line (it was centred on the middle of three or four lines), and the first line
    lies within the toggle's height."""
    t = pieces_seen["tree"]
    assert t["lines"] >= 2, t
    assert t["fold"]["top"] <= t["first"]["top"] + 1 and t["first"]["bottom"] <= t["fold"]["bottom"] + 1, t


def test_the_layout_pass_keeps_a_fit_boxs_sideways_scroll_and_the_pages_scroll(pieces_seen):
    """S9 (L5 R1): the layout pass measures a fit box's table out of flow at its narrowest; it
    holds the scroll of the box's ancestors across the measure and puts it back, so a table
    scrolled sideways stays where it was and a page scrolled to its end does not move when
    anything is drawn (the box went back to 0 on every pass, the page jumped, and the shared
    focus check found Datasets' focused "In use" ⓘ out of view at 390 x 844)."""
    before, after = pieces_seen["scroll"]["before"], pieces_seen["scroll"]["after"]
    assert before["wide"] and before["fit"] > 0 and before["page"] > 0, before
    assert after == {"fit": before["fit"], "page": before["page"]}, (before, after)


#: A static page for the layout rules themselves (`browser.LOOK_JS`'s ``layout``): one page shown
#: as the shell shows one (its tab selected, its panels), with a panel and, outside it, a bar
#: (Training's run bar is no panel) whose long words stand beside its button; in the panel a
#: group whose "Details ›" link wraps under its box, a button in a box drawn as no box (``display:
#: contents``) that hides its overflow, a drawer (absolute, over the panel) whose button lies over
#: a control of the panel, and one button drawn over another.
_LAYOUT_RULES_PAGE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const LOOK_JS = __LOOK_JS__;
(async () => {
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 1200, height: 800 } });
  const words = 'Words that explain the button beside them at length, more than a hundred characters, '
    + 'as a long refusal once stood beside Start in the run bar.';
  await page.setContent(`<!doctype html><html><head><style>
    body { margin: 0; font: 15px sans-serif; background: #fff; }
    button, input { font: inherit; height: 32px; }
    .shep-panel { position: relative; width: 900px; height: 420px; border: 1px solid #ccc; }
    .shep-bar { display: flex; align-items: flex-start; gap: 16px; width: 900px; margin-top: 16px; }
    #g1 { display: flex; flex-wrap: wrap; width: 260px; gap: 4px; }
    #g1 input { width: 220px; }
    #dc { display: contents; overflow: hidden; }
    #under { position: absolute; left: 520px; top: 200px; width: 160px; }
    #drawer { position: absolute; z-index: 5; top: 60px; left: 480px; width: 400px; height: 340px; background: #fff; }
    #in-drawer { position: absolute; left: 60px; top: 136px; width: 160px; }
    #o2 { position: absolute; left: 40px; top: 4px; }
    .c-row { display: flex; height: 105px; margin-top: 16px; }
    .c-row button { height: 40px; }
    .c-grid { display: grid; grid-template-rows: 60px 40px 60px; margin-top: 16px; }
    .c-grid1 { display: grid; height: 105px; align-items: center; margin-top: 16px; }
    .c-grid button, .c-grid1 button { height: 40px; }
  </style></head><body>
    <div id="shep-nav"><div class="tab-wrapper"><button role="tab" aria-selected="true" data-tab-id="x">X</button></div></div>
    <div id="shep-tab-x"><div class="shep-page">
      <div class="shep-panel" id="p1">
        <div class="shep-panel-hd"><h2>A panel</h2></div>
        <div class="shep-grp" id="g1"><input type="text" id="g1-in"><button type="button" class="shep-link" id="g1-link">Details ›</button></div>
        <div id="dc"><button type="button" id="dc-btn">In a box drawn as no box</button></div>
        <button type="button" id="under">Under the drawer</button>
        <div id="drawer"><button type="button" id="in-drawer">The drawer's</button></div>
        <div style="position: relative; margin-top: 16px"><button type="button" id="o1">The first button</button><button type="button" id="o2">Over it</button></div>
      </div>
      <div class="shep-bar" id="bar"><button type="button" id="bar-btn">Start</button><p id="bar-text">${words}</p></div>
      <div class="shep-bar" id="bar2"><button type="button" id="bar2-btn">Start</button><p id="bar2-text" style="width: 12em">Start disabled: GPU jobs need a workspaces folder.</p></div>
      <div class="shep-bar" id="bar3"><button type="button" id="bar3-btn">Start</button><p id="bar3-text">Start disabled: no folder.</p></div>
      <div class="c-row" style="align-items: center"><button type="button" id="c-mid">Start</button></div>
      <div class="c-row" style="align-items: flex-start"><button type="button" id="c-top">Start</button></div>
      <div class="c-grid"><div>Above</div><button type="button" id="c-grid-mid">Start</button><div>Under</div></div>
      <div class="c-grid1"><button type="button" id="c-grid-one">Start</button></div>
    </div></div></body></html>`);
  await page.addScriptTag({ content: LOOK_JS });
  const layout = await page.evaluate(() => window.__shepLook.check().layout);
  console.log(JSON.stringify(layout));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_layout_rules_read_a_bar_a_link_a_box_of_no_box_and_an_open_drawer(tmp_path):
    """S10 of the sweep's integration (the lanes' L1 4 and 5, L5 3, L3 R5): the layout rules
    (`browser.LOOK_JS`'s ``layout``), on a static page shown as the shell shows one:

    - ``beside`` reads a bar outside every panel as a region of its own (Training's run bar: its
      long words beside Start were never measured);
    - ``split-group`` does not count a group's "Details ›" link (``shep-link``) as one of its
      controls, as it does not count a ⓘ or a Copy;
    - ``clipped`` passes over a box drawn as no box (``display: contents``), which clips nothing
      (Gradio's hidden overflow on Diagnosis' Top-K block was read as a cut);
    - ``overlap`` does not count a control an open drawer lies over (the Test page's import
      drawer: 13 pairs, each a panel control under the drawer), and still counts a button drawn
      over another;
    - ``beside`` reads words drawn on two lines beside a button however few they are (the
      independent check, C4: it counted 100 characters, so a 51-character reason on two lines
      beside Start passed), and passes a one-line relation;
    - ``centred`` finds a button centred in a row about two and a half times its height (Fine-tune's
      Start, 40 px, in its 105 px row at 1280, which the rule's earlier form found: three times
      the button's height let it pass) and passes the same button on the row's top; of a grid,
      a row is its row track (the sweep's L7: Models' foot stacks Load and its reason in tracks of
      their own at 390 px, Load near the foot's middle): a button in the middle track of three
      passes, one centred in a grid of one tall track is found."""
    from tests.fixtures.browser import LOOK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    found = run_node(_LAYOUT_RULES_PAGE_JS.replace("__LOOK_JS__", json.dumps(LOOK_JS)), tmp_path,
                     timeout=120)
    assert [b for b in found["beside"] if "#bar-text" in b and "#bar-btn" in b], found["beside"]
    assert not [s for s in found["split"] if "#g1" in s], found["split"]
    assert not [c for c in found["clipped"] if "#dc-btn" in c], found["clipped"]
    assert not [o for o in found["overlap"] if "#under" in o], found["overlap"]
    assert [o for o in found["overlap"] if "#o1" in o and "#o2" in o], found["overlap"]
    assert [b for b in found["beside"] if "#bar2-text" in b and "#bar2-btn" in b], found["beside"]
    assert not [b for b in found["beside"] if "#bar3-text" in b], found["beside"]
    assert [c for c in found["centred"] if "#c-mid" in c], found["centred"]
    assert not [c for c in found["centred"] if "#c-top" in c], found["centred"]
    assert not [c for c in found["centred"] if "#c-grid-mid" in c], found["centred"]
    assert [c for c in found["centred"] if "#c-grid-one" in c], found["centred"]


#: A static page for the ``edge`` rule (`browser.LOOK_JS`' ``layout``), shown as the shell shows
#: one: under a panel's title, texts in a row 14 px in from the title's edge (as Diagnosis'
#: "Operator controls only" stood under its right-hand buttons), each placed its own way, four
#: of them a line 880 px wide placed at the end of the row's 886 (its words 20 px off the
#: title's edge, inside the rule's 2em, so only how it is placed sets it apart); a text whose
#: words a child's margin moves 14 px in while its box starts on the edge; two that say
#: they are placed at their end and still start on a left edge: a line aligned right in a box
#: shrink-wrapped round its words, and two such lines aligned right in one box; and a line led
#: by a spinner caught turned by 45 degrees, on the edge and 14 px in; and, in a second panel (the
#: rule names six findings a panel), a notice's line (its status mark centred in a column of its
#: own, as the shared notice style sets it) on the edge, its shape drawn narrower than its column
#: (8 px: as a fallback font draws ○ 9 px wide in the 15 px column, on any host), and one 14 px in;
#: and, in a third, two notices whose column is on the edge and no column of the design's: one that
#: draws nothing (Running's mark has no shape: `renderers._marked` writes only the space of no
#: width, and the line's grid still stretches the column to 1em, its words 21 px in) and one set
#: 3em wide (``--shep-nb-mark-w``, its shape centred well off the edge).
_EDGE_RULE_PAGE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const LOOK_JS = __LOOK_JS__;
(async () => {
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 1200, height: 800 } });
  await page.setContent(`<!doctype html><html><head><style>
    body { margin: 0; font: 15px sans-serif; background: #fff; }
    h2 { font-size: 20px; margin: 0 0 8px; }
    p { margin: 4px 0 0; }
    .shep-panel { width: 900px; padding: 16px; border: 1px solid #ccc; }
    .row { padding-left: 14px; }
    .line { display: inline-block; flex: none; width: 880px; text-align: left; }
    .tag { display: inline-flex; padding: 0 8px; border: 1px solid #ccc; border-radius: 999px; background: #fff; }
    .spin { display: inline-block; width: 12px; height: 12px; border: 2px solid #99f; border-radius: 50%; transform: rotate(45deg); }
    .shep-nb-line { display: grid; grid-template-columns: var(--shep-nb-mark-w, 1em) minmax(0, 1fr); column-gap: 6px; align-items: baseline; margin: 0; }
    .shep-nb-mark { text-align: center; }
    .shep-st-sp { font-size: 0; }
    .narrow-shape { font-size: 8px; }
  </style></head><body>
    <div id="shep-nav"><div class="tab-wrapper"><button role="tab" aria-selected="true" data-tab-id="x">X</button></div></div>
    <div id="shep-tab-x"><div class="shep-page"><div class="shep-panel" id="p1">
      <div class="shep-panel-hd"><h2 id="title">A panel</h2></div>
      <div class="row"><p id="edge-left">Words that start off the title's edge.</p></div>
      <p id="edge-child"><span style="margin-left: 14px">Words a child's margin moves in.</span></p>
      <p id="edge-tag"><span class="tag">Not loaded</span> at 10:42</p>
      <p id="edge-icon"><svg width="12" height="12" viewBox="0 0 12 12"><rect x="6" width="6" height="12"/></svg> Locked</p>
      <p id="edge-spin"><span class="spin" aria-hidden="true"></span> Sending</p>
      <p id="edge-spin-in"><span class="spin" aria-hidden="true" style="margin-left: 14px"></span> Sending</p>
      <div class="row"><p id="edge-right" style="text-align: right"><span class="line">Aligned right</span></p></div>
      <div class="row"><p id="edge-flex" style="display: flex; justify-content: flex-end"><span class="line">Packed at the end</span></p></div>
      <div class="row"><p id="edge-fill-end" style="display: flex; justify-content: flex-end"><span style="flex: 1 1 auto">Packed at the end, its item filling the row</span></p></div>
      <div class="row"><p id="edge-auto" style="display: flex"><span class="line" style="margin-left: auto">Pushed by an auto margin</span></p></div>
      <div class="row" style="display: flex"><p id="edge-own" class="line" style="margin-left: auto">Pushed by its own auto margin</p></div>
      <div class="row" style="display: flex; flex-direction: column; align-items: flex-start; text-align: right"><p id="edge-shrink">Aligned right, its box no wider</p></div>
      <div class="row"><p id="edge-wrap" style="text-align: right"><span class="line">Aligned right</span> <span class="line">and on two lines</span></p></div>
      <div class="row"><p class="shep-reason" id="edge-phrase" style="display: flex; justify-content: end; text-align: right; margin: 2px 0 0 auto"><span aria-hidden="true">&#128274;</span><span><button type="button" class="shep-why">Operator controls only</button></span></p></div>
    </div><div class="shep-panel" id="p2">
      <div class="shep-panel-hd"><h2 id="title2">Another panel</h2></div>
      <div class="shep-nb" id="edge-notice"><p class="shep-nb-line"><span class="shep-nb-mark narrow-shape" aria-hidden="true">&#9675;<span>&nbsp;</span></span><span class="shep-nb-text">A notice, its shape narrower than its column</span></p></div>
      <div class="shep-nb" id="edge-notice-in" style="margin-left: 14px"><p class="shep-nb-line"><span class="shep-nb-mark" aria-hidden="true">&#9675;<span>&nbsp;</span></span><span class="shep-nb-text">A notice 14 px in</span></p></div>
    </div><div class="shep-panel" id="p3">
      <div class="shep-panel-hd"><h2 id="title3">A third panel</h2></div>
      <div class="shep-nb shep-nb-running" id="edge-notice-empty"><p class="shep-nb-line"><span class="shep-nb-mark shep-st-info" aria-hidden="true"><span class="shep-st-sp">&nbsp;</span></span><span class="shep-nb-text">A running job, its mark drawing nothing</span></p></div>
      <div class="shep-nb" id="edge-notice-wide" style="--shep-nb-mark-w: 3em"><p class="shep-nb-line"><span class="shep-nb-mark" aria-hidden="true">&#9675;<span class="shep-st-sp">&nbsp;</span></span><span class="shep-nb-text">A notice whose mark column is 3em</span></p></div>
    </div></div></div></body></html>`);
  await page.addScriptTag({ content: LOOK_JS });
  const layout = await page.evaluate(() => window.__shepLook.check().layout);
  // Where the two flex rows packed at their end draw (the engine's own serialization of their
  // ``justify-content`` with them): their item's box, the start of their words, their content box.
  layout.where = await page.evaluate(() => {
    const out = {};
    for (const id of ['edge-flex', 'edge-fill-end']) {
      const e = document.getElementById(id), s = getComputedStyle(e), r = e.getBoundingClientRect();
      const item = e.firstElementChild.getBoundingClientRect(), rects = [];
      const walk = document.createTreeWalker(e, NodeFilter.SHOW_TEXT);
      for (let n = walk.nextNode(); n; n = walk.nextNode()) {
        const g = document.createRange(); g.selectNodeContents(n);
        rects.push(...Array.from(g.getClientRects()).filter((x) => x.width > 0));
      }
      out[id] = { justify: s.justifyContent, words: Math.round(Math.min(...rects.map((x) => x.left))),
                  itemRight: Math.round(item.right),
                  left: Math.round(r.left + parseFloat(s.paddingLeft) + parseFloat(s.borderLeftWidth)),
                  right: Math.round(r.right - parseFloat(s.paddingRight) - parseFloat(s.borderRightWidth)) };
    }
    return out;
  });
  console.log(JSON.stringify(layout));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_edge_rule_reads_where_a_texts_words_start_and_passes_one_placed_at_its_end(tmp_path):
    """UI-SW-ER3 C (the external review of ffb1483): the ``edge`` rule measured a text by its
    box, so Diagnosis' read-only "Operator controls only", aligned right under the buttons it
    explains (R-WHY's phrase beside the dimmed controls, the owner's D6; ``text-align: right``,
    ``justify-content: end``), was read by its paragraph's left edge, 14 px off the title's,
    and the read-only walk failed on it. The rule now reads a text where its drawn words start
    (their client rects) and passes a line whose placement at its end moved its words, as the
    text itself says: aligned right, packed at the end of a flex row, or pushed by an auto
    margin (a child's, or its own). A text placed at its start whose words stand 14 px off the
    title's edge is still found, in a box 14 px in, and with its box on the edge and its words
    moved in by a child's margin (which the box's measure never saw). A text starts where it
    draws: at a tag drawn in it (its border; the first walk with words alone found Diagnosis'
    "○ Not loaded" tag 9 px off, its words inside the tag's padding) and at an icon's box.

    The review of that change: a text that says it is placed at its end was passed even where
    that moved nothing (a box shrink-wrapped round its one line draws its words at the box's
    left edge) and where it wraps (the text brief allows ``right`` and ``center`` on one-line
    text only, and a wrapped line starts near its box's left edge), so a real misalignment
    there went unseen. Both are found again, where their words start.

    A status mark in a column of its own (a notice's line) starts at its column: its shape is
    centred there, so where the shape's advance starts depends on the font drawing it (the Codex
    review of 88bbccd: a notice on its title's edge read "+3 px off" on a host whose fallback
    font draws ○ 9 px wide), while a notice whose column is off the edge is still found.

    The review of that change (R12T-1): it read every mark column by its box, whatever the column
    draws and however wide it is, so a column that draws nothing (Running's mark has no shape;
    the grid still stretches it to 1em) passed with its words 21 px in, and so did a column wider
    than the design's 1em with its shape drawn well off the edge. A column is read as the column
    only when it is the design's (at most 1em of its line) and draws a shape; otherwise by what
    it draws, as before: both are found."""
    from tests.fixtures.browser import LOOK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    found = run_node(_EDGE_RULE_PAGE_JS.replace("__LOOK_JS__", json.dumps(LOOK_JS)), tmp_path,
                     timeout=120)
    assert [e for e in found["edge"] if e.startswith("#edge-left +14 px off #title")], found["edge"]
    assert [e for e in found["edge"] if e.startswith("#edge-child +14 px off #title")], found["edge"]
    for placed in ("#edge-right", "#edge-flex", "#edge-auto", "#edge-own", "#edge-phrase"):
        assert not [e for e in found["edge"] if placed in e], (placed, found["edge"])
    # Placed at its end, and yet on a left edge: one line in a box no wider than its words, and
    # lines that wrap (each 6 px in from the box's edge, as the lines above).
    assert [e for e in found["edge"] if e.startswith("#edge-shrink +14 px off #title")], found["edge"]
    assert [e for e in found["edge"] if e.startswith("#edge-wrap +20 px off #title")], found["edge"]
    # A flex row packed at its end, by either serialization of its ``justify-content`` (Chromium
    # 158 reads ``flex-end`` back as ``flow-end``; 323aeb8a, Codex's answer 5 on checkpoint B,
    # 2026-12-15): passed where the packing moved its words, as drawn (its item ends at the row's
    # end, its words start right of the row's start), and found where it moved nothing (its item
    # fills the row, its words on the row's start, 14 px off the title's edge).
    where = found["where"]
    flex, full = where["edge-flex"], where["edge-fill-end"]
    assert flex["justify"] in ("flex-end", "flow-end") and full["justify"] == flex["justify"], where
    assert abs(flex["itemRight"] - flex["right"]) <= 1 and flex["words"] - flex["left"] >= 2, where
    assert abs(full["words"] - full["left"]) <= 1, where
    assert [e for e in found["edge"] if e.startswith("#edge-fill-end +14 px off #title")], found["edge"]
    # What a text draws starts at a tag drawn in it (its border, its words 9 px in: Diagnosis'
    # "○ Not loaded" at first use) and at an icon (its box, whatever its drawing leaves blank).
    for drawn in ("#edge-tag", "#edge-icon"):
        assert not [e for e in found["edge"] if drawn in e], (drawn, found["edge"])
    # A turning mark starts where its box is laid out, never at the box round its turned corners
    # (2026-11-29, the Datasets round's GUI fix stage: a sending line's spinner, on the panel's
    # edge, read 2 px off it at some frames and failed the walk); one laid out 14 px in is found.
    assert not [e for e in found["edge"] if e.startswith("#edge-spin ")], found["edge"]
    assert [e for e in found["edge"] if e.startswith("#edge-spin-in +14 px off #title")], found["edge"]
    # A status mark in a column of its own starts where its column does, never where the font
    # drawing its shape starts it inside the column (the Codex review of 88bbccd: the Datasets
    # notice, its column on the title's edge, read "+3 px off" it on a host whose fallback font
    # draws ○ 9 px wide in the 15 px column); a notice whose column is 14 px in is found.
    assert not [e for e in found["edge"] if e.startswith("#edge-notice ")], found["edge"]
    assert [e for e in found["edge"] if e.startswith("#edge-notice-in +14 px off #title2")], found["edge"]
    # The column is the design's only when it is at most 1em of its line and draws a shape (the
    # review of the first fix, R12T-1): one that draws nothing is read by its words, after the 15 px
    # column and its 6 px gap; one set 3em wide by its shape, centred well off the edge (how far in
    # depends on the font drawing it).
    assert [e for e in found["edge"] if e.startswith("#edge-notice-empty +21 px off #title3")], found["edge"]
    assert [e for e in found["edge"]
            if re.fullmatch(r"#edge-notice-wide \+\d+ px off #title3", e)], found["edge"]


#: A static page for the rules the after screenshots asked for (the sweep's L7; `browser.LOOK_JS`'s
#: ``layout``, `seeAll`): one page shown as the shell shows one, in panels placed side by side, each
#: rule's bad case beside its good one (each named in the test).
_LAYOUT_L7_PAGE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const LOOK_JS = __LOOK_JS__;
(async () => {
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
  const lines = [1, 2, 3, 4, 5, 6].map((i) => `<p>Line ${i} of a region taller than its box.</p>`).join('');
  const wide = '<table style="width: 420px; table-layout: fixed"><tr><td>Name</td><td>Fingerprint</td>'
    + '<td>Not admitted: Gene, Patients-like-me ›</td></tr></table>';
  const long = 'serving reads this workspace · in your Training run bar, said in more words than one line holds';
  await page.setContent(`<!doctype html><html data-shep-layout="side"><head><style>
    html { overflow: hidden; }
    body { margin: 0; font: 15px sans-serif; background: #fff; }
    p { margin: 0; }
    button, input { font: inherit; height: 32px; }
    .shep-panel { position: absolute; width: 440px; border: 1px solid #ccc; }
    .shep-scroll-cue[data-shep-more] { -webkit-mask-image: linear-gradient(to bottom, #000 calc(100% - 28px), transparent);
      mask-image: linear-gradient(to bottom, #000 calc(100% - 28px), transparent); }
    .rg { overflow: auto; height: 44px; margin-bottom: 6px; }
    .sw { overflow-x: auto; overflow-y: hidden; width: 200px; }
    .shep-bar { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 8px; width: 400px; margin-bottom: 8px; }
    .shep-grp { display: flex; gap: 4px; }
    .rt { display: flex; gap: 16px; margin-bottom: 8px; }
    .rt .block { width: 180px; }
    .mono { font: 14px monospace; margin-bottom: 6px; }
    .mono code { font: inherit; }
  </style></head><body>
    <div id="shep-nav"><div class="tab-wrapper"><button role="tab" aria-selected="true" data-tab-id="x">X</button></div></div>
    <div id="shep-tab-x"><div class="shep-page">
      <div class="shep-panel" id="p1" style="left: 0; top: 40px; height: 440px">
        <div class="rg" id="cue-bad">${lines}</div>
        <div class="rg shep-scroll-cue" data-shep-more id="cue-good">${lines}</div>
        <div class="rg" id="cue-pad" style="padding-bottom: 80px"><p>One short line, then room.</p></div>
        <div class="rg" id="cue-nobox"><div style="display: contents; overflow: hidden">${lines}</div></div>
        <div class="rg shep-scroll-cue" data-shep-more id="cue-gap" style="height: 60px"><p>A first line, then a gap.</p>
          <div style="height: 70px"></div><p>The next field, under the edge past the gap.</p></div>
        <div class="rg" id="cue-inner"><div style="overflow: auto">${lines}</div></div>
        <div class="sw" id="side-bad">${wide}</div>
        <div class="sw" id="side-good" style="box-shadow: inset -12px 0 10px -10px rgba(20, 24, 40, .5)">${wide}</div>
        <div class="sw" id="side-masked" style="-webkit-mask-image: linear-gradient(to right, #000 80%, transparent); mask-image: linear-gradient(to right, #000 80%, transparent)">${wide}</div>
        <div class="sw" id="side-fits"><table style="width: 150px"><tr><td>Name</td></tr></table></div>
        <div id="clip-bad" style="width: 120px; overflow: hidden; white-space: nowrap">A long sentence that runs past its box</div>
        <span id="clip-ell" title="A long value cut to an ellipsis, whole here"
          style="display: inline-block; width: 120px; overflow: hidden; white-space: nowrap; text-overflow: ellipsis">A long value cut to an ellipsis, whole here</span>
        <span id="clip-ell-bad"
          style="display: inline-block; width: 120px; overflow: hidden; white-space: nowrap; text-overflow: ellipsis">Another value cut, with no title</span>
        <span id="clip-sr" style="position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap">Copy the value</span>
      </div>
      <div class="shep-panel" id="p2" style="left: 460px; top: 40px; height: 440px">
        <div class="shep-bar" id="bar-end"><div class="shep-grp" style="width: 300px"><input type="text" style="width: 290px"></div>
          <div class="shep-grp" style="width: 200px; margin-left: auto"><button type="button">Start</button></div></div>
        <div class="shep-bar" id="bar-start"><div class="shep-grp" style="width: 300px"><input type="text" style="width: 290px"></div>
          <div class="shep-grp" style="width: 200px"><button type="button">Start</button></div></div>
        <div class="rt" id="rt-bad" style="align-items: flex-end">
          <div class="block" id="rt-bad-a"><span data-testid="block-info">Device</span><div>No CUDA device here.</div><input type="text"></div>
          <div class="block" id="rt-bad-b"><span data-testid="block-info">Run name</span><input type="text"></div></div>
        <div class="rt" id="rt-good" style="align-items: flex-start">
          <div class="block" id="rt-good-a"><span data-testid="block-info">Device</span><div>No CUDA device here.</div><input type="text"></div>
          <div class="block" id="rt-good-b"><span data-testid="block-info">Run name</span><input type="text"></div></div>
        <div class="shep-bar" id="bar-note"><div class="shep-grp"><button type="button" class="primary" id="dis-bar" disabled>Start</button></div>
          <div class="shep-bar-note" style="flex-basis: 100%"><p>Start disabled: no dataset is listed yet.</p></div></div>
        <div style="display: flex; gap: 16px">
          <div class="shep-area"><button type="button" id="area-btn">Show older runs</button></div>
          <div class="shep-area"><p id="area-words" style="width: 160px">Not a certified medical device; decision support for a clinician.</p></div></div>
      </div>
      <div class="shep-panel" id="p3" style="left: 920px; top: 40px; height: 440px">
        <p class="mono" style="width: 20ch"><code id="tok-flag"><span style="white-space: nowrap">run.py --generate</span><wbr><span style="white-space: nowrap">-samples</span></code></p>
        <p class="mono" style="width: 14ch; overflow-wrap: anywhere"><code id="tok-hyphen">/tmp/abc-0/-home-user-aaaa-bbbb-cccc</code></p>
        <p class="mono" style="width: 12ch"><code id="tok-path"><span style="white-space: nowrap">/very_long</span><wbr><span style="white-space: nowrap">/path_to</span><wbr><span style="white-space: nowrap">/a_file.py</span></code></p>
        <p class="mono" style="width: 30ch"><code id="tok-fp">3f563f74bb04</code></p>
        <p class="mono" id="sep-bad" style="width: 14ch; font-size: 15px">alpha&nbsp;· beta&nbsp;· gamma delta</p>
        <p class="mono" id="sep-good" style="width: 40ch; font-size: 15px">alpha&nbsp;· beta&nbsp;· gamma delta</p>
        <p class="mono" id="chain-bad" style="width: 26ch; font-size: 15px"><span class="shep-fact">trained on demo</span>&nbsp;· <span class="shep-fact">dataset fingerprint</span></p>
        <p class="mono" id="chain-long" style="width: 12ch; font-size: 15px"><span class="shep-fact">a</span>&nbsp;· <span class="shep-fact">a fact much longer than its box</span></p>
        <p style="width: 9ch; font-size: 14px"><span class="shep-mark" id="chip-two" style="white-space: normal">serving reads this workspace</span> <span class="shep-mark" id="chip-one">in use</span></p>
      </div>
      <div class="shep-panel" id="p4" style="left: 0; top: 500px; height: 260px">
        <button type="button" class="primary" id="dis-bad" disabled>Register this report</button>
        <div style="height: 24px"></div>
        <button type="button" id="dis-reason" disabled>Import a new version</button>
        <p class="shep-reason" style="margin-top: 4px">Import disabled: no results registry is set.</p>
        <button type="button" class="primary" id="dis-under" disabled style="position: absolute; left: 260px; top: 120px">Commit</button>
        <div id="layer" style="position: absolute; left: 240px; top: 100px; width: 180px; height: 70px; background: #fff; z-index: 3"></div>
        <div style="position: absolute; left: 16px; top: 200px"><button type="button" class="primary" id="dis-own" disabled>Use for training</button>
          <span class="shep-note" style="margin-left: 12px">No workspace is listed to use yet.</span></div>
      </div>
      <div class="shep-panel" id="p5" style="left: 460px; top: 500px; height: 180px">
        <div data-notice="workspaces_root">No workspaces folder is set.</div>
        <div style="height: 60px"></div>
        <button type="button" id="dis-sec" disabled>Refresh</button>
        <button type="button" class="primary" id="dis-prim" disabled style="margin-left: 120px">Load this model</button>
      </div>
      <div class="shep-panel" id="p8" style="left: 0; top: 770px; height: 120px; display: flex; gap: 16px">
        <div class="rg" data-shep-more id="cue-graze" style="height: 64px; width: 200px; -webkit-mask-image: linear-gradient(to bottom, #000 calc(100% - 32px), transparent); mask-image: linear-gradient(to bottom, #000 calc(100% - 32px), transparent)">
          <p style="line-height: 20px">Runtime settings.</p><p style="line-height: 20px">What each allocator does</p>
          <div style="height: 40px"></div><label><input type="checkbox"> Compile the model</label> <button type="button">About</button></div>
        <div class="rg shep-scroll-cue" data-shep-more id="cue-near" style="height: 82px; width: 200px">
          ${[1, 2, 3, 4, 5].map((i) => `<p style="line-height: 20px; margin-bottom: 9px">Key ${i}: its value</p>`).join('')}</div>
      </div>
      <div class="shep-panel" id="p9" style="left: 920px; top: 700px; height: 90px; display: flex; gap: 16px">
        ${[['sliver', 58], ['half', 50]].map(([k, at]) => `<div class="rg" data-shep-more id="cue-${k}" style="height: 64px; width: 200px; -webkit-mask-image: linear-gradient(to bottom, #000 calc(100% - 28px), transparent); mask-image: linear-gradient(to bottom, #000 calc(100% - 28px), transparent)">
          <p style="margin: 0; line-height: 20px">Import folder</p><div style="height: ${at - 20}px"></div>
          <p style="margin: 0; line-height: 19px">Create suggested folder</p><p style="margin: 0; line-height: 19px">Training evidence folders</p></div>`).join('')}
      </div>
      <div class="shep-panel" id="p10" style="left: 920px; top: 800px; height: 90px; display: flex; gap: 16px">
        <div class="rg" id="cue-edge-drawn" style="height: 64px; width: 200px; box-shadow: inset 0 -1px 0 #ccd, inset 0 -16px 12px -12px rgba(20, 24, 40, .16)">
          <p style="margin: 0; line-height: 20px">Import folder</p><div style="height: 60px"></div><p style="margin: 0">Create suggested folder</p></div>
        <div class="rg" data-shep-more data-shep-more-edge id="cue-edge-mark" style="height: 64px; width: 200px">
          <p style="margin: 0; line-height: 20px">Import folder</p><div style="height: 60px"></div><p style="margin: 0">Create suggested folder</p></div>
      </div>
      <div class="shep-panel" id="p7" style="left: 460px; top: 700px; height: 180px">
        <div class="rg shep-scroll-cue" data-shep-more id="cue-boxonly" style="height: 70px"><p>A first line.</p>
          <input type="text" style="display: block; height: 36px"><div style="height: 40px"></div><p>The next field.</p></div>
        <div class="rg shep-scroll-cue" data-shep-more id="cue-lonehead" style="height: 60px"><p>A first line.</p>
          <div style="height: 16px"></div><div class="block"><span data-testid="block-info" style="display: block; margin-bottom: 10px">Split seed</span>
          <input type="text" style="display: block; height: 36px"></div></div>
        <div class="rg shep-scroll-cue" data-shep-more id="cue-headtop" style="height: 60px"><p style="margin: 0; line-height: 20px">A first line.</p>
          <h3 style="margin: 4px 0; line-height: 20px; font-size: 15px">Options</h3>
          <input type="number" value="10" style="display: block; box-sizing: border-box; height: 34px; padding: 4px 8px; border: 1px solid #999"></div>
      </div>
      <div class="shep-panel" id="p6" style="left: 920px; top: 500px; height: 180px">
        <div class="sw" id="rh-bad"><table style="width: 520px; table-layout: fixed"><colgroup><col style="width: 150px"><col style="width: 150px"><col style="width: 220px"></colgroup>
          <tr id="rh-bad-row"><td>demo</td><td>3f56</td><td>${long}</td></tr></table></div>
        <div class="sw" id="rh-good"><table style="width: 520px; table-layout: fixed"><colgroup><col style="width: 150px"><col style="width: 150px"><col style="width: 220px"></colgroup>
          <tr id="rh-good-row"><td>demo</td><td>3f56</td><td>in use</td></tr></table></div>
        <div class="rg shep-scroll-cue" data-shep-more id="iv-region">${lines}<div style="height: 1200px"></div><button type="button" id="iv-in">Apply</button></div>
        <button type="button" id="iv-out" style="position: absolute; left: 16px; top: 1000px">Apply Settings</button>
        <div style="display: contents; overflow: auto"><button type="button" id="iv-nobox" style="position: absolute; left: 200px; top: 1000px">Restart</button></div>
        <button type="button" id="iv-right" style="position: absolute; left: 560px; top: 1000px">Stop</button>
        <div id="iv-xframe" style="position: absolute; left: 16px; top: 1060px; width: 300px; overflow-x: auto"><table style="border-collapse: collapse"><tr><td style="padding-left: 1100px; white-space: nowrap">Far cell</td></tr></table></div>
        <div id="iv-xclip" style="position: absolute; left: 16px; top: 1120px; width: 300px; overflow: hidden"><table style="border-collapse: collapse"><tr><td style="padding-left: 1100px; white-space: nowrap">Clipped cell</td></tr></table></div>
      </div>
    </div></div></body></html>`);
  await page.addScriptTag({ content: LOOK_JS });
  const layout = await page.evaluate(() => window.__shepLook.check().layout);
  // LR1b: the layout pass's claim alone (the root marked stacked) while the document still cannot
  // scroll: what lies under the window is out of reach all the same.
  layout.claimedInview = await page.evaluate(() => {
    document.documentElement.setAttribute('data-shep-layout', 'stack');
    return window.__shepLook.check().layout.inview;
  });
  // The same page stacked (the shell's layout rule): it flows and the document scrolls down to
  // what lies under the window, never sideways.
  layout.stackedInview = await page.evaluate(() => {
    document.documentElement.style.overflow = 'visible';
    return window.__shepLook.check().layout.inview;
  });
  // The review of LR1: the reflow's 320 x 180, a window under the floor's constants, the page drawn
  // wider than it. The document scrolls sideways (the gate's page-sideways says so, once) and not
  // down: what lies past the right edge is that scroll's to reach, what lies under the window is
  // out of reach; with the document scrolling in neither axis, what lies past its right edge is
  // out of reach too.
  await page.setViewportSize({ width: 320, height: 180 });
  layout.reflowInview = await page.evaluate(() => {
    const h = document.documentElement.style; h.overflow = ''; h.overflowX = 'auto'; h.overflowY = 'hidden';
    return window.__shepLook.check().layout.inview;
  });
  // As narrow and tall enough to hold the page: only what lies past the right edge can be out.
  await page.setViewportSize({ width: 320, height: 2000 });
  layout.reflowSideways = await page.evaluate(() => window.__shepLook.check().layout.inview);
  layout.reflowClipped = await page.evaluate(() => {
    const h = document.documentElement.style; h.overflowX = 'hidden'; h.overflowY = 'hidden';
    return window.__shepLook.check().layout.inview;
  });
  await page.evaluate(() => { document.documentElement.style.overflow = 'visible'; });
  await page.setViewportSize({ width: 1400, height: 900 });
  // The floor rule's facts (LR1b): the panels as drawn against the arrangement the root claims,
  // side by side under a stacked claim, then one under the other under a side-by-side claim.
  layout.floorFacts = await page.evaluate(() => {
    const L = window.__shepLook, out = { drawnSide: L.floorFacts() };
    for (const p of document.querySelectorAll('.shep-panel')) { p.style.position = 'static'; }
    document.documentElement.setAttribute('data-shep-layout', 'side');
    out.drawnStacked = L.floorFacts();
    return out;
  });
  console.log(JSON.stringify(layout));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def l7_rules_seen(tmp_path_factory):
    """The layout rules' findings on `_LAYOUT_L7_PAGE_JS`, once for the module."""
    from tests.fixtures.browser import LOOK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    return run_node(_LAYOUT_L7_PAGE_JS.replace("__LOOK_JS__", json.dumps(LOOK_JS)),
                    tmp_path_factory.mktemp("l7-rules"), timeout=120)


def _hits(found, key, element):
    return [line for line in found[key] if element in line]


def test_the_in_view_and_scroll_cue_rules_find_a_page_cut_at_its_foot(l7_rules_seen):
    """SW-LK1, SW-LK2, SW-LK5 and SW-LK8 (the L6 after screenshots): Settings' Data locations,
    Fine-tune's form, Training's charts and Diagnosis' inputs ran past their scroll region's foot
    with no cue, and the walk found nothing. ``in-view`` finds a control drawn past the window
    that no scroll region in view holds (and passes one a region in view holds); ``scroll-cue``
    finds a region whose words run past its foot with no cue (and passes the R-73 cue's mask and a
    region whose overflow is only its padding), and a box whose table runs past its right edge with
    no sideways cue (and passes one with an inset shadow at that edge; LR3b retired Compare's words
    cue before its frame, the walk's one exemption for it). A box drawn as no box
    (``display: contents``, Gradio's blocks around Diagnosis' Top-K) hides and scrolls nothing:
    words in one are judged, not taken as hidden for a screen reader or held by a region. Since
    R-CUE (the owner's D4 of 2026-11-24) a fade is a cue only over a line of text (``#cue-boxonly``:
    over a box's lower border and a gap, it was seen), and a region whose last line in view is a
    field's label under its fade at its top state is found (``#cue-lonehead``, ``fade-cover``; it
    replaced ``edge-heading`` with checkpoint A's question 10, (b), 2026-12-09), and so is one
    whose fade lies over a field's box (``#cue-headtop``), the heading over it no finding. A fade whose top only grazes the last line's foot,
    that line whole in the fade's upper half and the blank under it faded, is no cue
    (``#cue-graze``; LOOK5 of the L8 sweep, L8-2 and L8-4: Settings' Runtime settings and Test's
    Run at 1280 x 720 hid whole controls under such a fade, and E1 passed), while a fade that
    draws its last line out is (``#cue-near``). Nor is a fade over a line the edge cuts that
    shows less than half of itself above the edge (``#cue-sliver``; the L8 close's final check,
    F3: first-use Data locations at 1366 x 768 faded the top 6 px of "Create suggested folder"),
    while one over a line half above it is (``#cue-half``)."""
    found = l7_rules_seen
    assert _hits(found, "inview", "#iv-out") and _hits(found, "inview", "#iv-nobox"), found["inview"]
    assert not _hits(found, "inview", "#iv-in"), found["inview"]
    # LR1b: whether the document reaches what lies under the window is the browser's (the
    # document's own scroll), never the layout pass's claim: the root marked stacked while the
    # document cannot scroll leaves it out of reach (the old rule took the mark's word and passed).
    claimed = found["claimedInview"]
    assert _hits({"s": claimed}, "s", "#iv-out") and _hits({"s": claimed}, "s", "#iv-nobox"), claimed
    # Stacked (the owner's decision of 2026-11-23 on portrait windows) the page flows and the
    # document scrolls down to what lies under the window, so that is in view. What lies past its
    # right edge is the document's sideways scroll's to reach (the review of LR1; that the page
    # scrolls sideways at all is the gate's ``page-sideways``, said once for the page), unless a
    # box that hides its overflow cuts it on the way (``#iv-xclip``, below).
    stacked = found["stackedInview"]
    assert not _hits({"s": stacked}, "s", "#iv-out") and not _hits({"s": stacked}, "s", "#iv-nobox"), stacked
    assert not _hits({"s": stacked}, "s", "#iv-right"), stacked
    # A sideways frame under the window (LR1's pass condition: the Results table stacked under it)
    # is reached by the document's scroll and then its own: not out of view once the document
    # scrolls, out of reach while it cannot; a box that clips without scrolling never reaches it.
    assert not _hits({"s": stacked}, "s", "#iv-xframe"), stacked
    assert [h for h in _hits({"s": stacked}, "s", "#iv-xclip") if "right of the window" in h], stacked
    assert _hits({"s": claimed}, "s", "#iv-xframe"), claimed
    assert _hits(found, "cue", "#cue-bad holds") and _hits(found, "cue", "#cue-nobox holds"), found["cue"]
    assert not _hits(found, "cue", "#cue-good") and not _hits(found, "cue", "#cue-pad"), found["cue"]
    assert _hits(found, "cue", "#side-bad holds"), found["cue"]
    assert not _hits(found, "cue", "#side-good"), found["cue"]
    assert not _hits(found, "cue", "#iv-region"), found["cue"]
    # The sweep's L7 check, C1: a cue is seen only where its fade lies over something drawn
    # (Diagnosis' fields at 1550 x 830 faded the gap under Patient ID; Options and Top-K hid under
    # it); C4: a box whose overflow style scrolls but whose content fits it cuts nothing, so the
    # lines its region cuts are that region's (Fine-tune's Device radios were judged by their
    # own block's, which never scrolls).
    assert _hits(found, "cue", "#cue-gap fades its last 28 px over no line of text"), found["cue"]
    assert _hits(found, "cue", "#cue-inner holds"), found["cue"]
    # R-CUE (the owner's D4 of 2026-11-24): a fade over a box's lower border and the gap under it
    # is no cue (a control's border no longer counts, only a line of text or a field's value
    # line). LR-S2 §3, with checkpoint A's question 10, (b), 2026-12-09: a title may stand alone
    # under the fade (D4 withdrawn for titles), but at a region's top state the fade covers no
    # control and no field's label or note (``fade-cover``, which replaced ``edge-heading``): the
    # fade over the label "Split seed" is found, and so is the one over Options' Top-K box (the
    # heading over it is no finding); a fade over lines of words alone is none.
    assert _hits(found, "cue", "#cue-boxonly fades its last 28 px over no line of text"), found["cue"]
    assert _hits(found, "fadeCover", '#cue-lonehead fades its last 28 px at its top over a field\'s words it may '
                 'not cover: "Split seed"'), found["fadeCover"]
    assert not _hits(found, "cue", "#cue-lonehead"), found["cue"]
    assert _hits(found, "fadeCover", "#cue-headtop fades its last 28 px at its top over a control"), found["fadeCover"]
    assert not [f for f in found["fadeCover"] if "Options" in f], found["fadeCover"]
    for words_only in ("#cue-good", "#cue-near", "#cue-half"):
        assert not _hits(found, "fadeCover", words_only), found["fadeCover"]
    # LOOK5 of the L8 sweep (L8-2, L8-4): a fade whose top only grazes the last line's foot (that
    # line whole, in the fade's upper half) fades blank, its controls under the edge unseen; a
    # fade that draws its last line out (its foot in the fade's lower half) is a cue.
    assert _hits(found, "cue", "#cue-graze fades its last 32 px over no line of text it fades out"), found["cue"]
    assert not _hits(found, "cue", "#cue-near"), found["cue"]
    # The L8 close's final check (F3): a fade over a line the edge cuts with only its top 6 px
    # above it (in the fade's faintest part) draws no words out, the region read as ended
    # (first-use Data locations at 1366 x 768); with half of it above the edge it is read.
    assert _hits(found, "cue", '#cue-sliver fades its last 28 px over no line of text it fades out (its last '
                 'line, "Create suggested folder", shows '), found["cue"]
    assert not _hits(found, "cue", "#cue-half"), found["cue"]
    # LR1b: R-CUE's edge cue as drawn, never by the layout pass's mark: an inset shadow drawn at
    # the region's foot is a cue with no mark (``#cue-edge-drawn``; the old rule asked for the mark
    # and found it), and the mark with nothing drawn is no cue (``#cue-edge-mark``).
    assert not _hits(found, "cue", "#cue-edge-drawn"), found["cue"]
    assert _hits(found, "cue", "#cue-edge-mark holds"), found["cue"]
    # The review of LR1, at the reflow's 320 x 180: what lies past the right edge is the document's
    # sideways scroll's to reach, what lies under the window, where the document does not scroll
    # down, is found; with no sideways scroll either, what lies past the right edge is found too.
    reflow, sideways, clipped = found["reflowInview"], found["reflowSideways"], found["reflowClipped"]
    assert [x for x in reflow if "under the window" in x], reflow
    assert [x for x in sideways if "right of the window" in x] == \
        [x for x in sideways if "right of the window" in x and "#iv-xclip" in x], sideways
    assert [x for x in clipped if "right of the window" in x and "#iv-xclip" not in x], clipped


def test_the_clipped_rule_finds_words_a_box_cuts(l7_rules_seen):
    """SW-LK3 and SW-LK4: words cut by a box that hides its overflow were never measured (only
    controls were). ``clipped`` finds a text cut by its box and an ellipsis with no title, and
    passes an ellipsis whose whole words are its title and a screen reader's hidden words."""
    found = l7_rules_seen
    assert [c for c in found["clipped"] if "cut by #clip-bad" in c], found["clipped"]
    assert [c for c in found["clipped"] if "cut by #clip-ell-bad" in c], found["clipped"]
    assert not [c for c in found["clipped"] if "cut by #clip-ell " in c or "#clip-sr" in c], found["clipped"]


def test_the_wrap_end_rule_finds_a_group_pushed_to_the_end_of_its_line(l7_rules_seen):
    """SW-LK5: Training's run bar wrapped its action group to a second line at the line's end,
    the start of that line empty. ``wrap-end`` finds a bar's later line that does not start on
    the bar's start edge, and passes a bar whose wrapped group starts it."""
    found = l7_rules_seen
    assert _hits(found, "wrapEnd", "#bar-end line 2"), found["wrapEnd"]
    assert not _hits(found, "wrapEnd", "#bar-start"), found["wrapEnd"]


def test_the_disabled_reason_rule_finds_a_disabled_button_with_nothing_said(l7_rules_seen):
    """SW-LK6: Test's Register this report and Models' Load this model were disabled with no
    visible reason. Since LR1c this reading by place is ``reason-place``, visual review (a reason
    moved under its button is usable, UI-SW-ER3 C); the gate is ``adjacency``, read by data
    (`test_the_relations_find_what_a_reader_cannot_do_and_pass_a_usable_arrangement`). It finds a
    disabled button with nothing said in its group or
    under it, one whose words beside it are a page's own form rather than the shared reason line
    (C11), and a region's primary action whose region has only the notice; it passes a button with
    its reason line under it, one whose bar's note says why, a secondary button in a region that
    draws the notice, and a button an open layer (a drawer) covers."""
    found = l7_rules_seen
    assert [d for d in _hits(found, "disabled", "#dis-bad") if "nothing said" in d], found["disabled"]
    assert _hits(found, "disabled", "#dis-prim"), found["disabled"]
    assert [d for d in _hits(found, "disabled", "#dis-own") if "own form" in d], found["disabled"]
    for quiet in ("#dis-reason", "#dis-sec", "#dis-under", "#dis-bar"):
        assert not _hits(found, "disabled", quiet), (quiet, found["disabled"])


def test_the_token_separator_and_chain_rules_find_what_reads_broken(l7_rules_seen):
    """SW-LK7 and SW-LK2: Datasets' build command broke inside its flag ("--generate" /
    "-samples"), Settings' path broke after its hyphens, Fine-tune's facts line ended at a
    separator, and Diagnosis split "dataset / fingerprint". ``token-break`` finds a word of a
    token broken though it fits its box and a line ending at a hyphen inside a word, and passes a
    path longer than its box that breaks before its separators and a fingerprint on one line;
    ``sep-end`` finds a line ending at " · " and passes the chain on one line; ``chain-break``
    finds a fact of a chain broken though it fits a line of its own and passes a fact longer than
    its box, and a chip (a mark or a tag: one unit in its border) drawn over two lines inside its
    border (the sweep's L7 check, D5), passing one on a line. Since LR1d (R9) a fact is the unit
    the renderer marks (`renderers.chain_html`'s ``shep-fact``, here drawn inline, as no style
    keeps it whole), never the words between two separators."""
    found = l7_rules_seen
    assert _hits(found, "token", "#tok-flag"), found["token"]
    assert [t for t in _hits(found, "token", "#tok-hyphen") if "hyphen" in t], found["token"]
    assert not _hits(found, "token", "#tok-path") and not _hits(found, "token", "#tok-fp"), found["token"]
    assert _hits(found, "sepEnd", "#sep-bad"), found["sepEnd"]
    assert not _hits(found, "sepEnd", "#sep-good"), found["sepEnd"]
    assert [c for c in _hits(found, "chain", "#chain-bad") if "dataset fingerprint" in c], found["chain"]
    assert not _hits(found, "chain", "#chain-long"), found["chain"]
    assert [c for c in _hits(found, "chain", "#chip-two") if "inside its border" in c], found["chain"]
    assert not _hits(found, "chain", "#chip-one"), found["chain"]


def test_the_row_rules_find_labels_off_one_line_and_a_row_a_hidden_cell_sets(l7_rules_seen):
    """SW-LK2 and SW-LK3: Fine-tune's Run name label stood 23 px under Device's in one row of
    fields, and the Datasets table's selected row at 390 px was 2.5 times the other's height, set
    by a cell scrolled out of view. ``row-top`` finds two labelled fields side by side whose labels
    do not share a top line and passes the same row on its top line; ``row-height`` finds the row
    a cell out of view sets and passes one whose cells in view set it. ``beside`` passes the words
    of one area a page marks (``shep-area``) beside the button of another (a list and its chosen
    item's details)."""
    found = l7_rules_seen
    assert _hits(found, "rowTop", "#rt-bad-a"), found["rowTop"]
    assert not _hits(found, "rowTop", "#rt-good-a"), found["rowTop"]
    assert _hits(found, "rowHeight", "#rh-bad-row"), found["rowHeight"]
    assert not _hits(found, "rowHeight", "#rh-good-row"), found["rowHeight"]
    assert not [b for b in found["beside"] if "#area-words" in b], found["beside"]


#: A static page for R-ALIGN (`browser.LOOK_JS`'s ``rowCtl``): fields drawn as Gradio 6.30 draws
#: them (a text box's label holding its title, its ``info=`` line and its box; a radio group's
#: fieldset holding its title, its line and its options; a title with a line under it,
#: ``has-info``, with less room under it than a plain one), each beside a plain field in a row of
#: fields, measured as drawn and again with the shell's style sheet (`style.SHELL_CSS`).
_ROW_CONTROL_PAGE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const LOOK_JS = __LOOK_JS__, SHELL_CSS = __SHELL_CSS__;
(async () => {
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
  const plain = (id) => `<div class="block" id="${id}"><label class="container"><span data-testid="block-info">Run name</span>`
    + '<div class="input-container"><input type="text"></div></label></div>';
  await page.setContent(`<!doctype html><html data-shep-layout="side"><head><style>
    :root { --spacing-xs: 4px; --spacing-lg: 8px; }
    body { margin: 0; font: 15px sans-serif; background: #fff; }
    label.container { display: block; }
    span[data-testid="block-info"] { display: inline-block; font-size: 14px; line-height: 19.6px; }
    span[data-testid="block-info"]:not(.has-info) { margin-bottom: var(--spacing-lg); }
    span[data-testid="block-info"].has-info { margin-bottom: var(--spacing-xs); }
    .info-text { font-size: 14px; line-height: 19.6px; margin-bottom: 6px; }
    input[type=text] { font: inherit; height: 35px; box-sizing: border-box; width: 100%; }
    .wrap { display: flex; gap: 8px; } .wrap > label { display: flex; align-items: center; height: 32px; }
    fieldset { border: 0; margin: 0; padding: 0; min-width: 0; }
    .row { display: flex; gap: 16px; margin-bottom: 16px; } .row > .block { width: 220px; }
    .shep-panel { position: absolute; left: 0; top: 40px; width: 900px; }
  </style></head><body>
    <div id="shep-nav"><div class="tab-wrapper"><button role="tab" aria-selected="true" data-tab-id="x">X</button></div></div>
    <div id="shep-tab-x" class="gradio-container"><div class="shep-page"><div class="shep-panel" id="p1">
      <div class="row" id="r-text">
        <div class="block" id="f-note"><label class="container"><span data-testid="block-info" class="has-info">Patient ID</span>
          <div class="info-text">Optional. Left blank, the server names it.</div>
          <div class="input-container"><input type="text"></div></label></div>
        ${plain('f-plain')}</div>
      <div class="row" id="r-radio">
        <fieldset class="block" id="f-radio"><span data-testid="block-info" class="has-info">Device</span>
          <div class="info-text">No CUDA device here: auto and cuda are refused.</div>
          <div class="wrap"><label><input type="radio" name="d">auto</label><label><input type="radio" name="d">cpu</label></div></fieldset>
        ${plain('f-plain2')}</div>
      <div class="row" id="r-wrap">
        <div class="block" id="f-wrapped" style="width: 90px"><label class="container"><span data-testid="block-info" class="has-info">Gradient accumulation steps</span>
          <div class="info-text">Batches per step.</div>
          <div class="input-container"><input type="text"></div></label></div>
        ${plain('f-plain3')}</div>
      <div class="row" id="r-after">
        <div class="block" id="f-after"><label class="container"><span data-testid="block-info">Split seed</span>
          <div class="input-container"><input type="text"></div></label>
          <div class="info-text">Read from the dataset's split manifest.</div></div>
        ${plain('f-plain4')}</div>
    </div></div></div></body></html>`);
  await page.addScriptTag({ content: LOOK_JS });
  const before = await page.evaluate(() => window.__shepLook.check().layout);
  await page.addStyleTag({ content: SHELL_CSS });
  const after = await page.evaluate(() => window.__shepLook.check().layout);
  // The note, read by a screen reader as before: the page's order is not changed.
  const order = await page.evaluate(() => [...document.querySelector('#f-note label').children].map((e) => e.className || e.tagName));
  console.log(JSON.stringify({ before, after, order }));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_row_rules_find_a_note_between_a_label_and_its_control(tmp_path):
    """R-ALIGN (the owner's A of 2026-11-24; the audit's A1: Fine-tune's Device, its note between
    its label and its radios, beside Run name, its control 16 to 35 px under Run name's box):
    ``row-control-top`` finds two labelled fields side by side whose first controls' tops are more
    than 2 px apart, a text box's note and a radio group's note between label and control, and
    passes a wrapped label (a width matter) and a note after its control (ragged bottoms are never
    compared). With the shell's one rule (`style.SHELL_CSS`: a field's note follows its control)
    the same fields pass, their labels still on one top line, and the page's order is unchanged
    (the note keeps its ``aria-describedby`` place)."""
    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import LOOK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    seen = run_node(_ROW_CONTROL_PAGE_JS.replace("__LOOK_JS__", json.dumps(LOOK_JS))
                    .replace("__SHELL_CSS__", json.dumps(SHELL_CSS)), tmp_path, timeout=120)
    before, after = seen["before"], seen["after"]
    assert _hits(before, "rowCtl", "#f-note") and _hits(before, "rowCtl", "#f-radio"), before["rowCtl"]
    assert not _hits(before, "rowCtl", "#f-wrapped") and not _hits(before, "rowCtl", "#f-after"), before["rowCtl"]
    assert after["rowCtl"] == [], after["rowCtl"]
    assert after["rowTop"] == [], after["rowTop"]
    assert seen["order"][1:] == ["info-text", "input-container"], seen["order"]


#: Gradio's own fields served with the dashboard's head (`app.mount_options`: every style sheet,
#: `style.SHELL_CSS` among them), each measured where the browser draws it: a field's note (its
#: ``info=``, `.info-text`) against its field's box (the `.block`, which hides what runs past
#: it), under its control, and in a row of fields its control's top against its neighbour's.
_NOTE_IN_FIELD_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const [,, url, sizes] = process.argv;
(async () => {
  const browser = await ENGINE.launch();
  const out = {};
  for (const [w, h] of JSON.parse(sizes)) {
    const page = await browser.newPage({ viewport: { width: w, height: h } });
    await page.goto(url, { waitUntil: 'load' });
    await page.waitForSelector('#nt-role .info-text', { timeout: 60000 });
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(300);
    out[`${w}x${h}`] = await page.evaluate(() => {
      const control = (block) => {
        const box = block.querySelector('.info-text') ? block.querySelector('.info-text').parentElement
          : block.querySelector('[data-testid="block-info"]').parentElement;
        const kid = [...box.children].find((c) => !c.matches('.info-text, [data-testid="block-info"], button.shep-i'));
        return kid.getBoundingClientRect();
      };
      const fields = {};
      for (const block of document.querySelectorAll('[id^="nt-"].block')) {
        const b = block.getBoundingClientRect(), c = control(block), note = block.querySelector('.info-text');
        const n = note ? note.getBoundingClientRect() : null;
        fields[block.id] = { block: [b.top, b.bottom], control: [c.top, c.bottom],
                             note: n && [n.top, n.bottom], inForm: block.parentElement.classList.contains('form') };
      }
      return fields;
    });
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_selects_note_is_drawn_whole_inside_its_field(tmp_path):
    """R-ALIGN's note rule (`style.SHELL_CSS`: the box that holds a field's label, note and
    control drawn as a table, the note its caption), in Gradio's own fields: a select's note was
    cut by its field (the Datasets round, 2026-11-29: Datasets' Role select beside Lost terms
    134 px tall with 177 px drawn, its two-line note shown by 6 px; Diagnosis' Reference cohort
    note by 2 px of 20). Gradio sets a select's box to ``height: 100%``; drawn as a table, that
    height went to the table itself wherever its field's height was fixed (a row of fields
    stretches each to the tallest), and the caption was laid out under the whole field. Each
    note is now inside its field's box, under its control, and the row's two controls start on
    one top, at the owner's window and the display floor; a text box's note, which never had
    the percentage height, stays as it was."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    two_lines = ("Its declared purpose, for example mygene2 or research_selection, typed or "
                 "chosen from the roles the registry's other versions take.")
    with gr.Blocks() as demo:
        with gr.Row():
            gr.Dropdown(label="Role", choices=["mygene2", "research_selection"], value=None,
                        allow_custom_value=True, info=two_lines, elem_id="nt-role")
            gr.Dropdown(label="Lost terms", choices=[("keep case", "keep")], value="keep",
                        elem_id="nt-policy")
        with gr.Column():
            gr.Dropdown(label="Case file", choices=["cases.json"], value=None,
                        info="From the server’s import folder.", elem_id="nt-source")
            gr.Textbox(label="Version label", info="A new label.", elem_id="nt-label")
    with served(demo, **mount_options()) as base:
        seen = run_node(_NOTE_IN_FIELD_JS, tmp_path, base[:-len("gradio_api")],
                        json.dumps([[1850, 960], [1280, 720]]), timeout=180)
    for size, fields in seen.items():
        assert fields["nt-role"]["inForm"] and fields["nt-source"]["inForm"], (size, fields)
        for name in ("nt-role", "nt-source", "nt-label"):
            field = fields[name]
            (_top, bottom), (_ctl_top, ctl_bottom), (note_top, note_bottom) = (
                field["block"], field["control"], field["note"])
            assert note_bottom <= bottom + 0.5, (size, name, "the note runs past its field", field)
            assert note_top >= ctl_bottom - 0.5, (size, name, "the note is not under its control",
                                                  field)
        role, policy = fields["nt-role"]["control"][0], fields["nt-policy"]["control"][0]
        assert abs(role - policy) <= 2, (size, "the controls of one row start on two tops", fields)


#: A static page for R-WHY's walk rules (`browser.LOOK_JS`: ``reasons``, ``pointer``, ``dimmed``):
#: a header D8 chip refusing a forwarded request, then one page in panels, each rule's bad case
#: beside its good one (each named in its test).
_REASON_RULES_PAGE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const LOOK_JS = __LOOK_JS__;
(async () => {
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
  await page.setContent(`<!doctype html><html data-shep-layout="side"><head><style>
    body { margin: 0; font: 15px sans-serif; background: #fff; }
    p { margin: 0 0 8px; } button { font: inherit; height: 32px; }
    .shep-panel { position: absolute; width: 440px; border: 1px solid #ccc; padding: 8px; }
    .shep-bar, .shep-grp { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 8px; }
    .shep-chip-text { font-size: 14px; }
  </style></head><body>
    <div id="shep-chips"><span class="shep-chip shep-chip-d8 shep-chip-readonly" data-state="readonly" data-reason="d8">
      <span class="shep-chip-text" title="Read-only: forwarded by a proxy">Read-only: forwarded by a proxy</span>
      <span id="shep-chip-d8-text" hidden>For this request: the request was forwarded by a proxy.</span></span></div>
    <div id="shep-nav"><div class="tab-wrapper"><button role="tab" aria-selected="true" data-tab-id="x">X</button></div></div>
    <div id="shep-tab-x"><div class="shep-page">
      <div class="shep-panel" id="p1" style="left: 0; top: 40px; height: 300px">
        <div data-notice="workspaces_root" id="nt-one">No workspaces folder is set. Choose one in Settings.</div>
        <div data-notice="workspaces_root" id="nt-two">No workspaces folder is set. Choose one in Settings.</div>
        <p id="d8-again">🔒 Operator controls only: forwarded by a proxy. Folder paths are shown to operator controls only.</p>
        <p id="ptr-above">○ Start disabled (see above).</p>
        <p id="ptr-with">Read-only for this request: the reason is with the actions below.</p>
        <p id="ptr-plain">The plots above show the latest run.</p>
        <p id="ptr-paren">○ Start test: no checkpoint to test (see Run).</p>
        <p id="ptr-seen">Kept (seen once on this server).</p>
      </div>
      <div class="shep-panel" id="p2" style="left: 470px; top: 40px; height: 300px">
        <div class="shep-grp"><button type="button" class="primary" id="dim-line" disabled>Start</button>
          <p class="shep-reason">○ Start disabled: no dataset is listed yet.</p></div>
        <div class="shep-grp"><button type="button" id="dim-desc" disabled aria-describedby="dim-desc-why">Load</button>
          <button type="button" class="shep-why" data-why="d8" id="dim-desc-phrase">Operator controls only</button>
          <span id="dim-desc-why" hidden>Load disabled while a job runs.</span></div>
        <div class="shep-grp"><button type="button" class="primary" id="dim-phrase" disabled aria-describedby="dim-phrase-why">Check</button>
          <button type="button" class="shep-why" data-why="d8" id="dim-phrase-why">Operator controls only</button></div>
        <div class="shep-bar" id="bar-same"><div class="shep-nb" data-notice="registry" data-for="dim-same" id="nb-same">○ No results registry is set. Choose one in Settings.</div>
          <div class="shep-grp"><button type="button" class="primary" id="dim-same" disabled aria-describedby="nb-same">Register</button></div></div>
        <div class="shep-bar" id="bar-other"><div class="shep-nb" data-notice="intake_dir" data-for="someone-else">○ No import folder is set.</div>
          <div class="shep-grp" style="margin-top: 60px"><button type="button" class="primary" id="dim-other" disabled>Import</button></div></div>
      </div>
    </div></div></body></html>`);
  await page.addScriptTag({ content: LOOK_JS });
  console.log(JSON.stringify(await page.evaluate(() => window.__shepLook.check().layout)));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def reason_rules_seen(tmp_path_factory):
    """The layout rules' findings on `_REASON_RULES_PAGE_JS`, once for the module."""
    from tests.fixtures.browser import LOOK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    return run_node(_REASON_RULES_PAGE_JS.replace("__LOOK_JS__", json.dumps(LOOK_JS)),
                    tmp_path_factory.mktemp("reason-rules"), timeout=120)


def test_the_reason_repeat_rule_finds_a_causes_reason_said_twice_on_one_screen(reason_rules_seen):
    """R-WHY (the owner's D6 of 2026-11-24): the full reason of a cause is said once per screen.
    ``reason-repeat`` extends ``notice-repeat``: a notice drawn twice is found by its key, and
    D8's refusal is found where the header chip that carries it (``data-reason="d8"``) and a
    block of the page both say its condition in D8's short words (read-only Settings said
    "forwarded by a proxy" three times: the chip, the notice and the runtime foot). A notice drawn
    once (``registry``) passes. Asked with ``notice-repeat``, a notice is said once, by
    ``reason-repeat``. Both are visual review (LR1a; LR-S O2): found and reported, never the
    gate's."""
    from tests.fixtures.browser import layout_findings
    from tests.fixtures.review import VISUAL, review_lines

    found = reason_rules_seen
    assert found["reasons"].get("workspaces_root") == 2 and found["reasons"].get("d8") == 2, found["reasons"]
    assert found["reasons"].get("registry") == 1, found["reasons"]
    stop = [{"size": "1850x960", "page": "settings", "check": {"layout": found}}]
    both = layout_findings(stop, rules=("notice-repeat", "reason-repeat"))
    assert {f["class"] for f in both} == {VISUAL}, both
    assert sorted(review_lines(both)) == [
        "1850x960 settings: reason-repeat: d8 said 2 times",
        "1850x960 settings: reason-repeat: workspaces_root said 2 times"]
    assert review_lines(layout_findings(stop, rules=("notice-repeat",))) == [
        "1850x960 settings: notice-repeat: workspaces_root drawn 2 times"]


def test_the_pointer_words_rule_finds_words_that_point_at_a_reason_elsewhere(reason_rules_seen):
    """R-WHY: the place a pointer names may have scrolled away or be in another region, so no
    visible words say "see above", "see below", "the reason is with" or a parenthesised
    "(see <place>)" (Training's run view said "(see above)" at first use, read-only Settings'
    Runtime "the reason is with the actions below", Test's Start "no checkpoint to test (see
    Run)": the L8 S1 check, S1C-9). Words that only use "above", or "seen" in parentheses, pass."""
    found = reason_rules_seen
    assert _hits(found, "pointer", "#ptr-above") and _hits(found, "pointer", "#ptr-with"), found["pointer"]
    assert _hits(found, "pointer", "#ptr-paren"), found["pointer"]
    assert not _hits(found, "pointer", "#ptr-plain") and not _hits(found, "pointer", "#ptr-seen"), found["pointer"]
    assert len(found["pointer"]) == 3, found["pointer"]


def test_the_dimmed_words_rule_finds_disabled_said_beside_or_describing_a_dimmed_button(reason_rules_seen):
    """SW-C11 (the owner's D6 of 2026-11-24): the dimmed look says a control cannot be used; the
    words say what it needs. ``dimmed-words`` extends ``disabled-reason``: a disabled button whose
    reason beside it (``#dim-line``) or whose describing words (``aria-describedby``,
    ``#dim-desc``) say "disabled" is found; one beside its R-WHY phrase (``#dim-phrase``) passes,
    and the phrase is a reason beside it for ``disabled-reason`` too. R-WHY's same-bar rule (the
    cause's own notice in the same bar, before the button, naming it by ``data-for``, its
    reason) is retired: checkpoint A's question 1, the owner's (b) of 2026-12-09, words before a
    control are not next to it (lane M took the walk's reading out). So ``#dim-same`` is found by
    ``disabled-reason``, as ``#dim-other`` (a notice in the bar naming another control) is; its
    describing notice says no "disabled", so ``dimmed-words`` passes it."""
    found = reason_rules_seen
    assert _hits(found, "dimmed", "#dim-line") and _hits(found, "dimmed", "#dim-desc"), found["dimmed"]
    assert not _hits(found, "dimmed", "#dim-phrase") and not _hits(found, "dimmed", "#dim-same"), found["dimmed"]
    assert not _hits(found, "disabled", "#dim-phrase") and _hits(found, "disabled", "#dim-same"), found["disabled"]
    assert _hits(found, "disabled", "#dim-other"), found["disabled"]


def test_the_layout_problems_hold_in_view_at_every_window_and_tab_groups_whole(monkeypatch, tmp_path):
    """``in-view`` is held at every window, not only at the owner's two: a laptop's 1366 x 768
    and the floor's 1280 x 720 are found as the owner's are, and so is every window under the
    floor's constants, 1280 x 640, the zoom steps' equivalent windows and the 320 x 180 reflow
    (the review of LR1: they were dropped on the reasoning that the document scrolls there, while
    the walk reports what lies under the window only where the document does not scroll to it,
    `LOOK_JS`' ``docScrolls``). ``tab-groups`` (the gate's: the tabs' order and the
    tablist's content) also finds, as ``tab-lines`` (visual review, LR1a; the PLAN's §5.2: tabs
    on one line are a preference of shape), the research tabs on more than one line and a
    separator drawn at a line's start: reported, never failing."""
    from tests.fixtures.browser import floor_size, layout_findings, layout_problems
    from tests.fixtures.review import REPORT_ENV, review_lines

    monkeypatch.setenv(REPORT_ENV, str(tmp_path / "review.jsonl"))       # made-up stops' findings

    def stop(size, inview=(), lines=None):
        layout = {"inview": list(inview), "tabs": None if lines is None else
                  {"lines": lines, "seps": [], "others": [], "focusable": []}}
        return {"size": size, "page": "settings", "check": {"layout": layout}}

    sw = 864                                    # the retired stacked floor's width, as a window

    fw, fh = floor_size()
    cut = ["#x \"Apply\" drawn 40 px under the window"]
    # A window no wider than tall is held at or above the stacked arrangement's floor (the
    # owner's decision of 2026-11-23 on portrait windows), not the side-by-side floor's width;
    # so is a window wider than tall under the side-by-side floor's width (R-ARR, D11 of
    # 2026-11-24: it stacks, at its own size, with no height floor).
    held = [f"{w}x{h}" for w, h in ((1850, 960), (1550, 830), (1366, 768), (fw, fh), (2560, 1440),
                                    (1080, 1920), (1440, 2560), (sw, sw), (1100, 1050), (1024, 640),
                                    (fw - 1, fh))]
    below = [f"{fw}x{fh - 1}", f"{fw}x640", f"{sw - 1}x{2 * sw}", "800x600", "853x480", "640x360", "320x180"]
    found = layout_problems([stop(size, cut) for size in held + below], rules=("in-view",))
    assert found == [f"{size} settings: in-view: {cut[0]}" for size in held + below], found
    # A stop whose walk found nothing past the window passes at every window alike.
    assert layout_problems([stop(size) for size in held + below], rules=("in-view",)) == []
    one = layout_problems([stop(f"{fw}x{fh}", lines=[["datasets", "training", "finetune", "test", "models"]])],
                          rules=("tab-groups",))
    assert one == [], one
    wrapped = [stop(f"{fw}x{fh}", lines=[["datasets", "training", "finetune", "test"], ["models"]])]
    assert layout_problems(wrapped, rules=("tab-groups",)) == []
    split = review_lines(layout_findings(wrapped, rules=("tab-groups",)))
    assert len(split) == 1 and "tab-lines: the research tabs take 2 lines" in split[0], split
    assert review_lines(layout_findings(wrapped, rules=("tab-lines",))) == split
    seps = {"lines": [["datasets", "training", "finetune", "test", "models"]],
            "seps": [{"tab": "test", "lineStart": True}], "others": [], "focusable": []}
    sep = [{"size": f"{fw}x{fh}", "page": "settings", "check": {"layout": {"tabs": seps}}}]
    assert layout_problems(sep, rules=("tab-groups",)) == []
    drawn = review_lines(layout_findings(sep, rules=("tab-groups",)))
    assert drawn == [f"{fw}x{fh} settings: tab-lines: a separator before test drawn at a line's start"], drawn
    # The gate's part: the tabs out of order, or anything but a tab in the tablist, fails.
    mixed = {"lines": [["training", "datasets", "finetune", "test", "models"]], "seps": [],
             "others": ["#x span.shep-stage"], "focusable": []}
    bad = layout_problems([{"size": f"{fw}x{fh}", "page": "settings", "check": {"layout": {"tabs": mixed}}}],
                          rules=("tab-groups",))
    assert [b.split(": ", 2)[2] for b in bad] == [
        "tabs in the order ['training', 'datasets', 'finetune', 'test', 'models']",
        "#x span.shep-stage in the tablist"], bad


def test_the_floor_rule_holds_every_window_at_its_own_size():
    """``floor``, the frame's rule (`browser.layout_problems`), rewritten by LR2g for LR-S O3 and O5
    (the PLAN's §5.2): **no window is drawn larger than itself**. At every window, under the
    display floor's height and at the 320 CSS px reflow included, it finds a frame drawn wider than
    its window (or, side by side, taller), a document that scrolls sideways, side by side one that
    scrolls at all (the frame scrolls: two vertical layers in one place), and anything fixed or
    sticky that covers more than half the window. A stacked page scrolls down. Its old branch below
    the floor, which required a window under it to be drawn as at the floor with the document
    scrolling (``browser.effective_size``, ``at_floor``), is gone with the floors: what it required
    is now a finding (the base's 1280 x 640, drawn 720 px tall, its document scrolling by 80 px;
    the reflow drawn 864 px wide at the stacked floor and scrolled sideways by 544 px)."""
    from tests.fixtures.browser import floor_size, layout_problems

    fw, fh = floor_size()

    def stop(size, *, layout="side", frame=None, scroll=(0, 0), stuck=None):
        w, h = (int(n) for n in size.split("x"))
        facts = {"layout": layout, "frame": list(frame or (w, h)), "window": [w, h], "scroll": list(scroll),
                 "stuck": stuck}
        return {"size": size, "page": "models", "check": {"layout": {}, "floor": facts}}

    floor = f"{fw}x{fh}"
    good = [stop(floor), stop("1850x960"), stop(f"{fw}x640"),
            stop("1440x1600", layout="stack", frame=(1440, 3000), scroll=(0, 1400)),
            stop("1100x1050", layout="stack", frame=(1100, 2000), scroll=(0, 950)),
            stop("800x600", layout="stack", frame=(800, 2000), scroll=(0, 1400)),
            stop("320x180", layout="stack", frame=(320, 1500), scroll=(0, 1320),
                 stuck={"name": "#shep-x .toast-wrap", "position": "fixed", "share": 0.2})]
    assert layout_problems(good, rules=("floor",)) == []
    found = layout_problems([stop(floor, scroll=(12, 30)), stop("1850x960", scroll=(0, 4)),
                             stop(f"{fw}x640", frame=(fw, fh), scroll=(0, 80)),
                             stop("1080x1920", layout="stack", frame=(1080, 3000), scroll=(16, 1080)),
                             stop("320x180", layout="stack", frame=(864, 1500), scroll=(544, 1320)),
                             stop("320x180", layout="stack", frame=(320, 1500), scroll=(0, 1320),
                                  stuck={"name": "#hd", "position": "sticky", "share": 0.62})],
                            rules=("floor",))
    assert found == [f"{floor} models: floor: the document scrolls sideways by 12 px",
                     f"{floor} models: floor: side by side, the document scrolls by 30 px (the frame scrolls)",
                     "1850x960 models: floor: side by side, the document scrolls by 4 px (the frame scrolls)",
                     f"{fw}x640 models: floor: the frame is drawn {fw} x {fh} px in a {fw} x 640 window: "
                     "larger than its window",
                     f"{fw}x640 models: floor: side by side, the document scrolls by 80 px (the frame scrolls)",
                     "1080x1920 models: floor: the document scrolls sideways by 16 px",
                     "320x180 models: floor: the frame is drawn 864 x 1500 px in a 320 x 180 window: "
                     "larger than its window",
                     "320x180 models: floor: the document scrolls sideways by 544 px",
                     "320x180 models: floor: #hd (sticky) covers 62 % of the window"], found


def test_the_floor_rule_reads_side_by_side_as_drawn_and_holds_the_claim(l7_rules_seen, monkeypatch, tmp_path):
    """LR1b (LR-E2): ``floor``'s at-floor branch, "side by side, the frame never scrolls", reads
    side by side from the panels as drawn (`LOOK_JS`' ``sideBySide``), and holds the layout pass's
    claim (its root mark) besides, never as a pass: panels drawn side by side under a stacked claim
    whose document scrolls fail (the old rule read the mark alone and passed); panels one under the
    other whose document scrolls pass where nothing claims side by side, and fail where the pass
    claims it (a claim held)."""
    from tests.fixtures.browser import floor_size, layout_problems
    from tests.fixtures.review import REPORT_ENV

    monkeypatch.setenv(REPORT_ENV, str(tmp_path / "review.jsonl"))
    facts = l7_rules_seen["floorFacts"]
    drawn_side, drawn_stacked = facts["drawnSide"], facts["drawnStacked"]
    assert drawn_side["side"] is True and drawn_side["layout"] == "stack", drawn_side
    assert drawn_stacked["side"] is False and drawn_stacked["layout"] == "side", drawn_stacked
    fw, fh = floor_size()

    def at_floor(floor):
        return [{"size": f"{fw}x{fh}", "page": "x", "check": {"layout": {}, "floor": floor}}]

    scrolls = {"scroll": [0, 120]}
    broken = layout_problems(at_floor({**drawn_side, **scrolls}), rules=("floor",))
    assert broken == [f"{fw}x{fh} x: floor: side by side, the document scrolls by 120 px (the frame scrolls)"], broken
    assert layout_problems(at_floor({**drawn_stacked, **scrolls, "layout": "stack"}), rules=("floor",)) == []
    assert len(layout_problems(at_floor({**drawn_stacked, **scrolls}), rules=("floor",))) == 1


def test_the_sideways_rule_is_the_frames_relation_at_every_window():
    """``sideways-scroll``, restated by LR1c as the skill's §2 sideways frame: no longer "a region
    scrolls sideways at all" (the owner's decision of 2026-11-23 found the shell's automatic mask
    hid a table wider than its frame; a frame with its cue, keyboard and the row's identity is now
    the design's, LR-D3), but the frame's conditions, read from the browser in `LOOK_JS`'
    ``relations`` (`test_the_relations_find_what_a_reader_cannot_do_and_pass_a_usable_arrangement`).
    It holds at every window, under the floor too: a table that loses its rows' identity is so at
    any size."""
    from tests.fixtures.browser import layout_problems

    sw = 864                                    # the retired stacked floor's width, as a window
    stops = [{"size": size, "page": "x", "check": {"layout": {}},
              "relations": {"sideways": ["#t loses its rows' identity"]}}
             for size in ("1280x720", "1280x640", f"{sw - 1}x{2 * sw}")]
    assert layout_problems(stops, rules=("sideways-scroll",)) == [
        f"{s['size']} x: sideways-scroll: #t loses its rows' identity" for s in stops]


#: **A static page for the relations** (LR1c; `browser.LOOK_JS`' ``relations``, the walk's
#: `SCROLL_WALK_JS`), shown as the shell shows one: each relation's broken arrangements beside a
#: usable one, named in the test. Its panels: dimmed buttons and their words (adjacency), folded
#: facts (reach), primary actions and their lines (next step), scroll regions (the keyboard, the
#: wheel, Tab, a sideways frame inside another) and sideways frames (their cue as drawn, the row's
#: identity at the far end).
_RELATIONS_PAGE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const LOOK_JS = __LOOK_JS__;
__SCROLL_WALK__
(async () => {
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  const lines = (n, w = 'Line') => Array.from({ length: n }, (_, i) => `<p>${w} ${i + 1} of a region taller than its box.</p>`).join('');
  const rows = (n) => Array.from({ length: n }, (_, i) => `<tr><td class="id">model-${i + 1}</td><td>0.${i}1</td><td>0.${i}2</td><td>0.${i}3</td><td>0.${i}4</td></tr>`).join('');
  await page.setContent(`<!doctype html><html><head><style>
    html { overflow: hidden; }
    body { margin: 0; font: 15px sans-serif; background: #fff; }
    p { margin: 0 0 4px; }
    button { font: inherit; height: 28px; }
    .shep-panel { position: absolute; width: 330px; border: 1px solid #ccc; padding: 4px; }
    .rg { overflow: auto; height: 90px; border: 1px solid #eee; margin-bottom: 6px; }
    .fr { overflow-x: auto; width: 220px; margin-bottom: 6px; }
    .fr table { width: 640px; border-collapse: collapse; table-layout: fixed; }
    .fr td.id { width: 80px; }
    .fr td { padding: 2px 8px; white-space: nowrap; }
    .sticky td.id { position: sticky; left: 0; background: #fff; }
    .masked { -webkit-mask-image: linear-gradient(to right, #000 80%, transparent); mask-image: linear-gradient(to right, #000 80%, transparent); }
    .vmask { -webkit-mask-image: linear-gradient(to bottom, #000 80%, transparent); mask-image: linear-gradient(to bottom, #000 80%, transparent); }
    .xmask { -webkit-mask-image: linear-gradient(90deg, #000 80%, transparent); mask-image: linear-gradient(90deg, #000 80%, transparent); }
    .shade { background: linear-gradient(to left, #fff 14px, transparent) right / 28px 100% no-repeat local,
      linear-gradient(to left, rgba(20, 24, 40, .12), transparent) right / 14px 100% no-repeat scroll, #fff; }
  </style></head><body>
    <div id="shep-nav"><div class="tab-wrapper"><button role="tab" aria-selected="true" data-tab-id="x">X</button></div></div>
    <div id="shep-tab-x"><div class="shep-page">
      <div class="shep-panel" id="pa" style="left: 0; top: 40px; height: 560px">
        <div class="shep-grp"><button type="button" id="ag-btn" disabled aria-describedby="ag-why">Start</button>
          <button type="button" class="shep-why" id="ag-why" data-why-notice="nb1">Needs a workspaces folder</button></div>
        <div><button type="button" id="au-btn" disabled aria-describedby="au-why">Import</button>
          <p style="height: 70px">A note about the import that takes room under the button.</p>
          <p class="shep-reason" id="au-why">Choose a dataset to import it.</p></div>
        <div><button type="button" id="an-btn" disabled>Register</button></div>
        <div><button type="button" id="ah-btn" disabled aria-describedby="ah-why">Export</button><p id="ah-why" style="display: none">Needs a package.</p></div>
        <div><p class="shep-reason" id="ab-why">Choose a run first.</p><button type="button" id="ab-btn" disabled aria-describedby="ab-why">Compare</button></div>
        <div><p class="shep-reason" id="ab2-why">Choose two runs first.</p><button type="button" id="ab2-x">Clear</button><button type="button" id="ab2-btn" disabled aria-describedby="ab2-why">Diff</button></div>
        <div><button type="button" id="aw-btn" disabled aria-describedby="aw-why">Delete</button><button type="button" id="aw-other">Rename</button>
          <p class="shep-reason" id="aw-why">Choose a file to delete it.</p></div>
        <div><button type="button" id="am-btn" disabled aria-describedby="nope">Load</button></div>
        <div class="rg" id="af-rg"><button type="button" id="af-btn" disabled aria-describedby="af-why">Stop</button>
          <div style="height: 300px"></div><p class="shep-reason" id="af-why">Nothing is running to stop.</p></div>
        <div><button type="button" id="ap-btn" disabled aria-describedby="ap-why">Apply</button>
          <button type="button" class="shep-why" id="ap-why" data-why-notice="nowhere">Needs a setting</button></div>
      </div>
      <div class="shep-panel" id="pb" style="left: 350px; top: 40px; height: 300px">
        <div class="shep-nb" data-notice="nb1">No workspaces folder is set.</div>
        <details id="r-one"><summary>Details ›</summary><p>Its code is E42.</p></details>
        <details id="r-outer"><summary>More ›</summary><details id="r-two"><summary>Even more ›</summary><p>Its version is 3.1.</p></details></details>
        <details id="r-nosum"><summary style="display: none">Hidden toggle</summary><p>The cause is a lock.</p></details>
        <button type="button" id="r-toggle" aria-expanded="false" aria-controls="r-part" disabled>Show the steps</button>
        <div id="r-part" hidden><p>Step one: set the folder.</p></div>
        <button type="button" id="r-toggle-ok" aria-expanded="false" aria-controls="r-part-ok">Show the facts</button>
        <div id="r-part-ok" hidden><p>Fact one: it ran.</p></div>
      </div>
      <div class="shep-panel" id="pc" style="left: 350px; top: 360px; height: 240px">
        <div class="shep-grp"><button type="button" class="primary" id="ns-good">Start</button><span role="status" id="ns-good-line">Ready to start</span></div>
        <div class="rg" id="ns-rg" style="height: 120px"><button type="button" class="primary" id="ns-far" aria-describedby="ns-far-line">Run</button>
          <div style="height: 400px"></div><p id="ns-far-line">Runs a diagnosis on the CPU.</p></div>
      </div>
      <div class="shep-panel" id="pd" style="left: 700px; top: 40px; height: 600px">
        <div class="rg" id="sc-good"><button type="button">One</button>${lines(5)}<button type="button" id="sc-good-last">Two</button></div>
        <div class="rg" id="sc-text">${lines(6)}</div>
        <div class="rg" id="sc-nokeys" tabindex="-1">${lines(6)}</div>
        <div class="rg" id="sc-trap"><button type="button" id="trap-a">First</button>${lines(5)}<button type="button" id="trap-b">Last</button></div>
        <div class="rg" id="sc-still"><button type="button">Held</button>${lines(6)}</div>
        <div style="position: relative">
          <div class="rg" id="sc-covered">${lines(6)}</div>
          <div style="position: relative; z-index: 2; margin-top: -96px; height: 96px; background: #fff">A box drawn over the region</div>
        </div>
        <div class="rg" id="sc-latch"><div id="sc-latch-inner" style="overflow: auto; height: 60px"><div style="height: 61px">A box with a pixel to give</div></div>${lines(6)}</div>
        <textarea rows="2" id="sc-native">${'a native text area\n'.repeat(8)}</textarea>
        <div class="fr" id="sc-outer-x"><div class="fr" id="sc-inner-x" style="width: 300px"><table><tr><td class="id">wide</td><td>${'x'.repeat(60)}</td></tr></table></div></div>
        <button type="button" id="after-all">After the regions</button>
      </div>
      <div class="shep-panel" id="pe" style="left: 1050px; top: 40px; height: 600px">
        <div class="fr sticky masked" id="sw-sticky"><table>${rows(3)}</table></div>
        <div class="fr masked" id="sw-lost"><table>${rows(3)}</table></div>
        <div class="fr shade sticky" id="sw-shade"><table>${rows(3)}</table></div>
        <div class="fr sticky" id="sw-nocue"><table>${rows(3)}</table></div>
        <div class="fr" id="sc-proxy" style="height: 14px"><div style="width: 640px; height: 1px"></div></div>
        <div class="rg" id="sc-holder"><div style="height: 200px">${lines(1, 'Above')}</div>
          <div class="fr sticky masked" id="sc-far-x"><table>${rows(2)}</table></div></div>
        <div class="fr sticky vmask" id="sw-vmask"><table>${rows(3)}</table></div>
        <div class="rg xmask" id="sc-xmask">${lines(6)}</div>
        <div class="fr masked" id="sw-prose"><p style="white-space: nowrap">${'A line of prose wider than its frame. '.repeat(3)}</p></div>
        <div class="fr masked" id="sw-pic"><svg width="640" height="20"><rect width="640" height="20" fill="#ddd"/></svg></div>
      </div>
    </div></div></body></html>`);
  await page.addScriptTag({ content: LOOK_JS });
  await page.evaluate(() => {
    // A region that keeps focus inside it (Tab from its last control back to its first), and
    // one that eats the keyboard's and the wheel's scroll.
    document.getElementById('trap-b').addEventListener('keydown', (e) => {
      if (e.key === 'Tab' && !e.shiftKey) { e.preventDefault(); document.getElementById('trap-a').focus(); } });
    const held = document.getElementById('sc-still');
    held.addEventListener('keydown', (e) => { if (['PageDown', 'ArrowDown', ' '].includes(e.key)) { e.preventDefault(); } });
    held.addEventListener('wheel', (e) => e.preventDefault(), { passive: false });
  });
  const out = await page.evaluate(async () => ({ layout: window.__shepLook.check().layout,
                                                 relations: await window.__shepLook.relations() }));
  out.scroll = await scrollWalk(page);
  // Every scroll put back as it was, and nothing left focused.
  out.after = await page.evaluate(() => ({ active: document.activeElement === document.body,
    moved: [...document.querySelectorAll('.rg, .fr')].filter((e) => e.scrollTop || e.scrollLeft).map((e) => e.id) }));
  // The review of LR1's sideways frames, on a page of their own: the row's identity read from its
  // own cells, whole, at the frame's middle and far end; a pinned column under half the frame; a
  // cue on each side at the middle; a shade seen and its contrast.
  const q = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  const cells = (n, w = 128) => Array.from({ length: n }, (_, i) => `<td style="width: ${w}px">0.${i}1</td>`).join('');
  const table = (rows, cls = '') => `<table class="${cls}">${rows.join('')}</table>`;
  const named = (k, extra = '') => Array.from({ length: 3 }, (_, i) =>
    `<tr><td class="id">${k}${i + 1}</td>${cells(3)}${extra}</tr>`);
  await q.setContent(`<!doctype html><html><head><style>
    html { overflow: hidden; }
    body { margin: 0; font: 15px sans-serif; background: #fff; }
    .shep-panel { position: absolute; width: 380px; border: 1px solid #ccc; padding: 4px; }
    .fr { overflow-x: auto; width: 300px; margin-bottom: 10px; background: #fff; }
    .fr table { border-collapse: collapse; }
    .fr td, .fr th { padding: 2px 8px; white-space: nowrap; }
    .sticky td.id { position: sticky; left: 0; background: #fff; }
    .both { box-shadow: inset 10px 0 8px -8px rgba(20, 24, 40, .5), inset -10px 0 8px -8px rgba(20, 24, 40, .5); }
    .weak { background: linear-gradient(to left, #fff 14px, transparent) right / 28px 100% no-repeat local,
      linear-gradient(to left, rgba(20, 24, 40, .12), transparent) right / 14px 100% no-repeat scroll, #fff; }
    .dark { background: linear-gradient(to left, #fff 14px, transparent) right / 28px 100% no-repeat local,
      linear-gradient(to left, rgba(20, 24, 40, .6), transparent) right / 14px 100% no-repeat scroll, #fff; }
    .opaque td { background: #fff; }
    .fr table.wide { width: 560px; }
    .js.more-r { box-shadow: inset -10px 0 8px -8px rgba(20, 24, 40, .6); }
    .js.more-l { box-shadow: inset 10px 0 8px -8px rgba(20, 24, 40, .6); }
    .js.more-l.more-r { box-shadow: inset 10px 0 8px -8px rgba(20, 24, 40, .6), inset -10px 0 8px -8px rgba(20, 24, 40, .6); }
    .heads th { position: relative; top: 24px; z-index: 2; background: #fff; padding: 2px 8px; height: 20px; }
    .heads th:first-child { position: sticky; left: 0; z-index: 3; transform: translateY(24px); top: auto; }
    .heads td { height: 60px; vertical-align: top; }
  </style></head><body>
    <div id="shep-nav"><div class="tab-wrapper"><button role="tab" aria-selected="true" data-tab-id="z">Z</button></div></div>
    <div id="shep-tab-z"><div class="shep-page"><div class="shep-panel" style="left: 0; top: 40px; height: 900px">
      <div class="fr" id="sw-nested">${table(Array.from({ length: 3 }, (_, i) => `<tr><td class="name">run-${i + 1}</td>${cells(3)}`
        + `<td><details open><summary>Details ›</summary><table><tr><th scope="row">Training</th><td>evidence</td></tr></table></details></td></tr>`))}</div>
      <div class="fr" id="sw-tail">${table(Array.from({ length: 3 }, (_, i) =>
        `<tr><td class="name" style="width: 252px">alpha-disease-run-2026120${i}-name</td><td>a measured score of 0.0${i}</td></tr>`))}</div>
      <div class="fr sticky" id="sw-widepin">${table(Array.from({ length: 3 }, (_, i) =>
        `<tr><td class="id" style="min-width: 200px">model-${i + 1}</td>${cells(3)}</tr>`))}</div>
      <div class="fr sticky both" id="sw-both">${table(named('m-'), 'wide')}</div>
      <div class="fr sticky dark" id="sw-darkshade">${table(named('d-'), 'wide')}</div>
      <div class="fr sticky weak" id="sw-weakshade">${table(named('w-'), 'wide')}</div>
      <div class="fr sticky weak opaque" id="sw-hidshade">${table(named('h-'), 'wide')}</div>
      <div style="width: 90px; overflow: hidden; white-space: nowrap"><button type="button" id="sn-btn" disabled aria-describedby="sn-why">Go</button> <span id="sn-why">Needs a dataset to be chosen first</span></div>
      <div style="white-space: nowrap"><button type="button" id="sn-ok" disabled aria-describedby="sn-ok-why">Go</button> <span id="sn-ok-why">Needs a dataset to be chosen first</span></div>
    </div><div class="shep-panel" style="left: 420px; top: 40px; height: 400px">
      <div class="fr sticky js" id="sw-jscue">${table(named('j-'), 'wide')}</div>
      <div class="fr sticky js" id="sw-jsone">${table(named('k-'), 'wide')}</div>
      <div class="fr sticky both heads" id="sw-heads"><table class="wide"><thead><tr><th>Result</th><th>a</th><th>b</th><th>c</th></tr></thead>${named('r-').join('')}</table></div>
    </div></div></div></body></html>`);
  // The recheck of LR1 (R2-CUE-1): two frames whose cue the page draws on scroll, as the layout pass
  // draws its region cues (a scroll listener marking the side where more lies): on each side
  // (``#sw-jscue``), and on its right only (``#sw-jsone``).
  await q.evaluate(() => {
    for (const [id, both] of [['sw-jscue', true], ['sw-jsone', false]]) {
      const g = document.getElementById(id);
      const mark = () => { const end = g.scrollWidth - g.clientWidth;
        if (both) { g.classList.toggle('more-l', g.scrollLeft > 1); }
        g.classList.toggle('more-r', g.scrollLeft < end - 1); };
      g.addEventListener('scroll', mark);
      mark();
    }
  });
  await q.addScriptTag({ content: LOOK_JS });
  out.second = await q.evaluate(async () => { const c = window.__shepLook.check().layout;
    return { cue: c.cue, cueContrast: c.cueContrast, relations: await window.__shepLook.relations() }; });
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def relations_seen(tmp_path_factory):
    """`_RELATIONS_PAGE_JS`' relations, its walk's scroll and its layout, once for the module."""
    from tests.fixtures.browser import LOOK_JS, SCROLL_WALK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    script = (_RELATIONS_PAGE_JS.replace("__SCROLL_WALK__", SCROLL_WALK_JS)
              .replace("__LOOK_JS__", json.dumps(LOOK_JS)))
    return run_node(script, tmp_path_factory.mktemp("relations"), timeout=180)


def test_the_relations_find_what_a_reader_cannot_do_and_pass_a_usable_arrangement(relations_seen):
    """LR1c (the PLAN's §7; the skill's §2 and §12): the relations, each a gate rule read from the
    browser, each with a broken arrangement that fails and a usable one that passes:

    - **adjacency**: a dimmed button whose phrase stands beside it (``#ag-btn``) passes, and so
      do one whose reason was moved under it past a note (``#au-btn``: UI-SW-ER3 C's shape,
      usable; its place is ``reason-place``, visual review); found: words just before it
      (``#ab-btn``: D6's same-bar notice, not next to it by the owner's answer of 2026-12-09), no
      ``aria-describedby`` (``#an-btn``), words not drawn (``#ah-btn``), another control between
      them after it (``#aw-btn``) or before it (``#ab2-btn``), an id not in the page
      (``#am-btn``), words never seen
      with it in its region (``#af-btn``), a phrase pointing at no reason (``#ap-btn``);
    - **reach**: one closed disclosure passes (``#r-one``); a disclosure inside a closed one
      (``#r-two``), one with no toggle drawn (``#r-nosum``) and a part whose toggle is dimmed
      (``#r-toggle``) are found;
    - **next step**: a primary action and its status line in one group pass (``#ns-good``); one
      whose line lies 400 px down its region is found (``#ns-far``);
    - **the scroll relation** (real keys, wheel and Tab): a region with controls and one of text
      alone (the browser's own focus stop) pass; one the keyboard cannot reach (``tabindex=-1``),
      one that eats both scrolls, one Tab cannot leave and one covered are found, and a native
      text area is no region; a sideways frame inside another is found; a box that scrolls nothing
      to read or use (a scrollbar kept in step with a frame) is no region, and a frame out of view
      in its region is brought into view before the wheel turns (both false failures LR1's pass
      condition found on Compare);
    - **the sideways frame**: a frame whose first column sticks keeps its rows' identity
      (``#sw-sticky``, ``#sw-shade``); one that loses it is found (``#sw-lost``); a frame's
      sideways cue is read as drawn: a mask and the Results table's shade pass, none is found, and
      a mask counts on the side it fades only (a downward fade is no sideways cue, a sideways fade
      no cue for what lies below); prose scrolled sideways is reported as its shape
      (``sideways-region``, visual review), a picture's frame is not.

    Every scroll is put back and nothing is left focused."""
    from tests.fixtures.browser import layout_findings
    from tests.fixtures.review import GATE, VISUAL

    seen = relations_seen
    rel, layout, scroll = seen["relations"], seen["layout"], {r["name"]: r for r in seen["scroll"]}

    def hits(key, element):
        return [line for line in rel[key] if element in line]

    for good in ("#ag-btn", "#au-btn"):
        assert not hits("adjacency", good), (good, rel["adjacency"])
    # Words just before their control (D6's same-bar notice) are not next to it: checkpoint A's
    # question 1, the owner's (b) of 2026-12-09.
    assert [a for a in hits("adjacency", "#ab-btn") if "come before it" in a], rel["adjacency"]
    assert [a for a in hits("adjacency", "#ab2-btn") if "between them" in a], rel["adjacency"]
    assert [a for a in hits("adjacency", "#an-btn") if "no aria-describedby" in a], rel["adjacency"]
    assert [a for a in hits("adjacency", "#ah-btn") if "no words" in a], rel["adjacency"]
    assert [a for a in hits("adjacency", "#aw-btn") if "between them" in a], rel["adjacency"]
    assert [a for a in hits("adjacency", "#am-btn") if "not in the page" in a], rel["adjacency"]
    assert [a for a in hits("adjacency", "#af-btn") if "not seen together" in a], rel["adjacency"]
    assert [a for a in hits("adjacency", "#ap-btn") if "points at no reason" in a], rel["adjacency"]
    assert not hits("reach", "#r-one") and not hits("reach", "#r-toggle-ok"), rel["reach"]
    assert [r for r in hits("reach", "#r-two") if "two activations" in r], rel["reach"]
    assert [r for r in hits("reach", "#r-nosum") if "no toggle" in r], rel["reach"]
    assert [r for r in hits("reach", "#r-toggle") if "dimmed" in r], rel["reach"]
    assert not hits("nextStep", "#ns-good"), rel["nextStep"]
    assert hits("nextStep", "#ns-far"), rel["nextStep"]
    for good in ("#sc-good", "#sc-text"):
        assert scroll[good]["keys"] == "moved" and scroll[good]["wheel"] == "moved", scroll[good]
    assert scroll["#sc-good"].get("trap") is None, scroll["#sc-good"]
    assert scroll["#sc-text"]["how"] == "the region itself", scroll["#sc-text"]
    assert scroll["#sc-nokeys"]["keys"] == "no focus stop", scroll["#sc-nokeys"]
    assert scroll["#sc-still"]["keys"] == "still" and scroll["#sc-still"]["wheel"] == "still", scroll["#sc-still"]
    assert "stays in it" in (scroll["#sc-trap"].get("trap") or ""), scroll["#sc-trap"]
    assert scroll["#sc-covered"]["wheel"].startswith("covered"), scroll["#sc-covered"]
    assert "#sc-native" not in scroll and not [n for n in scroll if "textarea" in n], list(scroll)
    # The review of LR1: a reader's first turn of the wheel taken by a box under the pointer with a
    # pixel to give (the Models export aside's Ancestors block) is found and names that box; the
    # second turn moves the region (it is reached), and a region whose first turn moves it is not.
    latch = scroll["#sc-latch"]
    assert latch["wheel"] == "moved" and latch.get("wheelFirstLost"), latch
    assert "#sc-latch-inner" in latch["wheelTakenBy"]["name"] and latch["wheelTakenBy"]["by"] == 1, latch
    assert not scroll["#sc-good"].get("wheelFirstLost"), scroll["#sc-good"]
    from tests.fixtures.browser import scroll_lines

    lines = scroll_lines({"scroll": [latch, scroll["#sc-good"]]})
    assert [x for x in lines if "#sc-latch" in x and "first turn" in x and "#sc-latch-inner" in x], lines
    assert not [x for x in lines if "#sc-good" in x], lines
    assert [n for n in rel["nestX"] if "#sc-inner-x" in n and "#sc-outer-x" in n], rel["nestX"]
    # LR1's pass condition: a box that scrolls nothing to read or use (a second scrollbar kept in
    # step with a frame, Compare's top bar) is no region; a frame out of view in its region is
    # brought into view before the wheel, as a reader scrolls to it (the Results table above
    # Compare), and a covered region is still found (above).
    assert "#sc-proxy" not in scroll, list(scroll)
    # A mask is a cue on the side it fades only (LR1's pass condition: the Models detail scrolled
    # 12 px sideways under its downward fade alone and passed): a frame with a downward fade has no
    # sideways cue, a region with a sideways fade (``90deg``) no cue for what lies below.
    assert [c for c in layout["cue"] if "#sw-vmask" in c and "sideways cue" in c], layout["cue"]
    assert [c for c in layout["cue"] if "#sc-xmask" in c and "under its edge with no scroll cue" in c], layout["cue"]
    # Prose scrolled sideways (LR1's pass condition, the skill's §2: it reflows instead) is reported
    # as its shape; a table frame and a picture are not; the old sideways-scroll failed on it, and
    # LR1c's restatement had left it out of every list.
    assert hits("sidewaysRegion", "#sw-prose") and not hits("sidewaysRegion", "#sw-pic"), rel["sidewaysRegion"]
    assert not [w for w in rel["sidewaysRegion"] if "#sw-sticky" in w or "#sw-lost" in w], rel["sidewaysRegion"]
    far = scroll["#sc-far-x"]
    assert far["keys"] == "moved" and far["wheel"] == "moved" and far["wheelAt"].get("brought"), far
    assert not hits("sideways", "#sw-sticky") and not hits("sideways", "#sw-shade"), rel["sideways"]
    assert hits("sideways", "#sw-lost"), rel["sideways"]
    cues = [c for c in layout["cue"] if "sideways cue" in c]
    assert [c for c in cues if "#sw-nocue" in c], cues
    for cued in ("#sw-sticky", "#sw-lost", "#sw-shade"):
        assert not [c for c in cues if cued in c], (cued, cues)
    assert seen["after"] == {"active": True, "moved": []}, seen["after"]
    # Their classes: every relation a gate rule, the place of a moved reason visual review.
    stop = {"size": "1400x1000", "page": "x", "check": {"layout": layout}, "relations": rel,
            "scroll": seen["scroll"]}
    found = layout_findings([stop], rules=("adjacency", "reach", "next-step", "scroll-relation",
                                           "sideways-scroll", "reason-place", "sideways-region"))
    by = {(f["rule"], f["class"]) for f in found}
    assert {("adjacency", GATE), ("reach", GATE), ("next-step", GATE), ("scroll-relation", GATE),
            ("sideways-scroll", GATE)} <= by, by
    assert [f for f in found if f["rule"] == "reason-place" and "#au-btn" in f["text"]
            and f["class"] == VISUAL], [f["text"] for f in found if f["rule"] == "reason-place"]
    assert [f for f in found if f["rule"] == "sideways-region" and "#sw-prose" in f["text"]
            and f["class"] == VISUAL], [f["text"] for f in found if f["rule"] == "sideways-region"]
    assert not [f for f in found if f["class"] == GATE and ("#ag-btn" in f["text"] or "#au-btn" in f["text"])], \
        [f["line"] for f in found if f["class"] == GATE]


def test_the_sideways_frame_is_judged_by_all_its_terms_and_its_cue_as_seen(relations_seen):
    """The review of LR1, the skill's §2 sideways frame by each of its terms, from the browser:

    - the row's identity is its own row header, else its own first cell (``#sw-nested``: a
      ``th[scope=row]`` of a table folded into a later cell was taken for it, and the Results
      table passed while its name column scrolled out), and it is known only with its first line
      whole in the frame at its middle and its far end (``#sw-tail``: 24 px of a name whose runs
      differ in their tails passed);
    - a pinned column takes less than half the frame (``#sw-widepin`` is found);
    - an edge cue on each side where more lies, at the frame's middle (``#sw-weakshade``, a shade on
      its right only, is found on its left; ``#sw-both``, an inset shadow on each side, passes);
    - a shade is a cue where it is seen (``#sw-hidshade``: cells painted over it, no cue), and its
      contrast is reported under 3:1 (``cue-contrast``, visual review: ``#sw-weakshade`` at its
      Results table's 0.12 alpha; ``#sw-darkshade`` passes); the first page's ``#sw-shade`` too.

    ``#sw-both`` is usable by every term and gives no finding, and so is ``#sw-heads``, whose heads,
    moved down over its first row as lane M's stay at their region's top, cover that row's name at
    every position: a part of a row under a sticky header is an ordinary scroll's (Codex's (ii)),
    not a sideways loss (checkpoint B's run: Models' Results at 1280 x 720). A dimmed control's words are seen
    with it only with half their line in view (``#sn-btn``'s, cut to a few letters, are not;
    ``#sn-ok``'s are).

    A cue the page draws on scroll (the recheck of LR1, R2-CUE-1: the layout pass draws its region
    cues from a scroll listener, and the walk read the frame in the same task as its scroll, before
    any listener ran): a frame whose listener marks each side where more lies gives no line
    (``#sw-jscue``), one whose listener marks its right side only is found on its left (``#sw-jsone``)."""
    from tests.fixtures.browser import layout_findings
    from tests.fixtures.review import GATE, VISUAL

    second = relations_seen["second"]
    rel, cue, contrast = second["relations"], second["cue"], second["cueContrast"]

    def hits(found, element):
        return [line for line in found if element in line]

    assert [w for w in hits(rel["sideways"], "#sw-nested") if "identity" in w], rel["sideways"]
    assert [w for w in hits(rel["sideways"], "#sw-tail") if "identity" in w], rel["sideways"]
    assert [w for w in hits(rel["sideways"], "#sw-widepin") if "pinned column" in w], rel["sideways"]
    assert not [w for w in hits(rel["sideways"], "#sw-widepin") if "identity" in w], rel["sideways"]
    assert [c for c in hits(rel["cueSides"], "#sw-weakshade") if "left side" in c], rel["cueSides"]
    assert not [c for c in hits(rel["cueSides"], "#sw-weakshade") if "right side" in c], rel["cueSides"]
    assert [c for c in hits(cue, "#sw-hidshade") if "no sideways cue" in c], cue
    assert not hits(cue, "#sw-weakshade") and not hits(cue, "#sw-darkshade"), cue
    assert hits(contrast, "#sw-weakshade") and not hits(contrast, "#sw-darkshade"), contrast
    assert hits(relations_seen["layout"]["cueContrast"], "#sw-shade"), relations_seen["layout"]["cueContrast"]
    for found in (rel["sideways"], rel["cueSides"], cue, contrast, rel["sidewaysRegion"]):
        assert not hits(found, "#sw-both"), found
        assert not hits(found, "#sw-jscue"), found
        assert not hits(found, "#sw-heads"), found
    assert [c for c in hits(rel["cueSides"], "#sw-jsone") if "left side" in c], rel["cueSides"]
    assert not [c for c in hits(rel["cueSides"], "#sw-jsone") if "right side" in c], rel["cueSides"]
    # Seen means half its line in view (the review of LR1: 4 px of its width counted as seen): a reason
    # whose line its box cuts to a few letters is not seen with its button; one drawn whole is.
    assert [a for a in hits(rel["adjacency"], "#sn-btn") if "not seen together" in a], rel["adjacency"]
    assert not hits(rel["adjacency"], "#sn-ok"), rel["adjacency"]
    stop = {"size": "1400x1000", "page": "z", "check": {"layout": {"cue": cue, "cueContrast": contrast}},
            "relations": rel}
    by = {(f["rule"], f["class"]) for f in layout_findings([stop], rules=("sideways-scroll", "scroll-cue", "cue-contrast"))}
    assert {("sideways-scroll", GATE), ("scroll-cue", GATE), ("cue-contrast", VISUAL)} <= by, by


#: **The page's own scroll by the keyboard** (LR1's pass condition; `SCROLL_WALK_JS`): a document
#: taller than the window holding a region, walked after a real click inside that region (as the
#: walk's fold toggles and steps click); once as it is, and once with the page eating PageDown.
_PAGE_KEYS_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const LOOK_JS = __LOOK_JS__;
__SCROLL_WALK__
(async () => {
  const browser = await ENGINE.launch();
  const out = {};
  for (const eaten of [false, true]) {
    const page = await browser.newPage({ viewport: { width: 900, height: 500 } });
    const lines = (n) => Array.from({ length: n }, (_, i) => `<p>Line ${i + 1} of a region taller than its box.</p>`).join('');
    await page.setContent(`<!doctype html><html><head><style>
      body { margin: 0; font: 15px sans-serif; background: #fff; }
      p { margin: 0 0 4px; }
      #inner { overflow: auto; height: 150px; width: 400px; border: 1px solid #ccc; margin: 40px 0 0 20px; }
    </style></head><body><div id="shep-tab-x"><div class="shep-page">
      <div id="inner"><button type="button" id="in-btn">Fold</button>${lines(12)}</div>
      <div style="height: 900px">${lines(2)}</div>
    </div></div></body></html>`);
    await page.addScriptTag({ content: LOOK_JS });
    if (eaten) {
      await page.evaluate(() => document.addEventListener('keydown', (e) => {
        if (e.key === 'PageDown' || e.key === 'PageUp') { e.preventDefault(); } }));
    }
    // A real click inside the region (Chromium then scrolls that box under PageDown with nothing
    // focused), the focus then taken away, as the walk leaves a stop it toggled a fold at.
    const at = await page.evaluate(() => { const r = document.querySelector('#inner p').getBoundingClientRect();
      return [r.left + 20, r.top + 6]; });
    await page.mouse.click(at[0], at[1]);
    await page.evaluate(() => { if (document.activeElement) { document.activeElement.blur(); } });
    const scroll = await scrollWalk(page);
    const after = await page.evaluate(() => ({ doc: document.scrollingElement.scrollTop,
      inner: document.getElementById('inner').scrollTop, active: document.activeElement === document.body,
      extra: [...document.body.children].filter((e) => e.tagName === 'SPAN').length }));
    out[eaten ? 'eaten' : 'usable'] = { scroll, after };
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_page_is_scrolled_by_its_own_keys_whatever_the_walk_clicked_before(tmp_path):
    """LR1's pass condition (the skill's §2: each region keyboard operable; LR1c's scroll relation):
    the walk found "page (down) does not move under PageDown with the page, nothing focused" on
    Training, Datasets and Models at 1280 x 640, where the page scrolls: an earlier stop's fold
    toggle had clicked inside ``#shep-train-params-bd``, and Chromium then scrolls the box the last
    click fell in under PageDown with nothing focused, the walk's own history and not the page's.
    The page's probe now puts the keyboard's start on the page itself (a focus on its own first
    line, outside every region), as a reader's click on the page does: after a click inside a region
    the page moves (usable); a page that eats PageDown is still found; the probe leaves nothing
    behind, every scroll put back and nothing focused."""
    from tests.fixtures.browser import LOOK_JS, SCROLL_WALK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    script = (_PAGE_KEYS_JS.replace("__SCROLL_WALK__", SCROLL_WALK_JS)
              .replace("__LOOK_JS__", json.dumps(LOOK_JS)))
    seen = run_node(script, tmp_path, timeout=180)
    for case, keys in (("usable", "moved"), ("eaten", "still")):
        page = {r["name"]: r for r in seen[case]["scroll"]}["page"]
        assert page["keys"] == keys and page["how"] == "the page's own start", (case, page)
        assert seen[case]["after"] == {"doc": 0, "inner": 0, "active": True, "extra": 0}, (case, seen[case]["after"])


#: **A static page for LR1d's gate rules** (the PLAN's §7; `browser.LOOK_JS`), shown as the shell
#: shows one: each rule's broken arrangement beside a usable one, named in the test. Its last two
#: parts are acted on by the Node script: the folds (`TOGGLE_WALK_JS`) and a window's change (the
#: reflow, as `UI_WALK_JS` runs it between two stops of a page).
_LR1D_PAGE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const LOOK_JS = __LOOK_JS__, RENDERED = __RENDERED__;
__TOGGLE_WALK__
__TAB_WALK__
(async () => {
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  await page.setContent(`<!doctype html><html><head><style>
    html { overflow: hidden; }
    body { margin: 0; font: 15px sans-serif; background: #fff; }
    p { margin: 0 0 4px; }
    button, input { font: inherit; }
    .shep-panel { position: absolute; width: 330px; border: 1px solid #ccc; padding: 4px; }
    .rg { overflow: auto; height: 64px; width: 300px; margin-bottom: 8px; }
    .rg p { margin: 0; line-height: 18px; }
    .fade { -webkit-mask-image: linear-gradient(to bottom, #000 calc(100% - 28px), transparent); mask-image: linear-gradient(to bottom, #000 calc(100% - 28px), transparent); }
    .edge { box-shadow: inset 0 -1px 0 #ccd, inset 0 -16px 12px -12px rgba(20, 24, 40, .16); }
    .ib { display: inline-block; }
    .shep-unit.broken { display: inline; }
    .shep-unit { display: inline-block; }
    .shep-nowrap { white-space: nowrap; }
    .tiny { width: 16px; height: 16px; padding: 0; border: 1px solid #666; }
  </style></head><body>
    <div id="shep-nav"><div class="tab-wrapper"><button role="tab" aria-selected="true" data-tab-id="x">X</button></div></div>
    <div id="shep-tab-x"><div class="shep-page">
      <div class="shep-panel" id="pa" style="left: 0; top: 40px; height: 420px">
        <input type="text" id="rf-input" value="kept" style="width: 200px; height: 28px">
        <div><input type="text" id="ho-good" aria-describedby="ho-good-hint" style="height: 28px"><p id="ho-good-hint">Words that say what it takes.</p></div>
        <div><input type="text" id="ho-bad" aria-describedby="ho-bad-hint" style="height: 28px"><button type="button" id="ho-between" style="height: 28px">Clear</button>
          <p id="ho-bad-hint">A hint after another control.</p></div>
        <div style="margin-top: 8px"><button type="button" class="tiny" id="ts-small" aria-label="Copy"></button><button type="button" class="tiny" id="ts-next" aria-label="Paste" style="margin-left: 2px"></button></div>
        <div style="margin-top: 24px"><button type="button" class="tiny" id="ts-spaced" aria-label="Refresh"></button></div>
        <p style="margin-top: 24px">Read <a href="#x" id="ts-inline" style="font-size: 14px">the guide</a> before you start.</p>
        <div style="margin-top: 24px"><button type="button" class="tiny" id="ts-equiv" aria-label="Close"></button>
          <button type="button" id="ts-equiv-big" aria-label="Close" style="margin-left: 8px; height: 32px">Close</button></div>
        <button type="button" id="ts-big" style="margin-top: 24px; height: 32px">Start</button>
      </div>
      <div class="shep-panel" id="pb" style="left: 350px; top: 40px; height: 420px">
        <div class="rg edge" id="sl-edge"><p>First line of words</p><p>Second line of words</p><div style="height: 23px"></div><p>Third line, a sliver</p><p>More</p></div>
        <div class="rg fade" id="sl-fade"><p>First line of words</p><p>Second line of words</p><div style="height: 23px"></div><p>Third line, a sliver</p><p>More</p></div>
        <div class="rg edge" id="sl-half"><p>First line of words</p><p>Second line of words</p><div style="height: 19px"></div><p>Third line, half</p><p>More</p></div>
        <div class="rg edge" id="sl-none"><p>First line of words</p><p>Second line of words</p><div style="height: 30px"></div><p>Under the edge whole</p></div>
        <div class="rg edge" id="sl-scrolled"><div style="height: 20px"></div><p>First line of words</p><p>Second line of words</p><div style="height: 23px"></div><p>Third line, scrolled to</p><p>More</p></div>
        <script>document.getElementById('sl-scrolled').scrollTop = 20;</script>
      </div>
      <div class="shep-panel" id="pc" style="left: 700px; top: 40px; height: 420px">
        <p id="u-broken-p" style="width: 180px">Run <span class="shep-unit broken" id="u-broken">GATv2 2026-11-29 09:10</span> ended</p>
        <p id="u-whole-p" style="width: 180px">Run <span class="shep-unit" id="u-whole">GATv2 2026-11-29 09:10</span> ended</p>
        <p id="u-tail-p" style="width: 230px">disease-tuned<span>&nbsp;· </span><span class="shep-nowrap" id="u-tail">GATv2 2026-11-29 09:10</span>, stay here. <button type="button" class="shep-link">Details ›</button></p>
        <p id="lp-unit-p" style="text-wrap: balance">disease-tuned <span class="shep-unit" id="lp-unit">GATv2 2026-11-30 14:20</span>, recorded epoch 6</p>
        <p id="lp-good-p">disease-tuned <span class="shep-unit" id="lp-good">GATv2 2026-11-30 14:20,</span> recorded epoch 6</p>
        <p id="lp-split-p">rows <span class="ib" id="lp-split">1</span>,234 in all</p>
      </div>
      <div class="shep-panel" id="pd" style="left: 1050px; top: 40px; height: 420px">
        <p id="us-trace">Traceback (most recent call last): File "/srv/app/x.py", line 3</p>
        <details id="us-det"><summary>Details ›</summary><p id="us-exc">ValueError: the value is bad</p></details>
        <p id="us-path">Saved to /fake/service/home/data/run-1/report.json.</p>
        <p id="us-allowed">Workspaces folder: /fake/service/home/workspaces</p>
        <p id="us-word">Error: the file is missing. Choose another file.</p>
        <details id="tg-good"><summary>Good fold</summary><p>Inside.</p></details>
        <details id="tg-bad"><summary>Fold that clears a field</summary><p>Inside.</p></details>
        <button type="button" id="tg-blur" aria-expanded="false" aria-controls="tg-part">Show the part</button>
        <div id="tg-part" hidden><p>The part.</p></div>
        <div style="position: relative"><button type="button" id="tg-dlg" aria-expanded="false" aria-controls="tg-dlg-pop">Details ›</button>
          <div id="tg-dlg-pop" role="dialog" aria-label="Details" hidden style="position: absolute; left: 0; top: 30px; background: #fff; border: 1px solid #ccc; z-index: 3">
            <button type="button" id="tg-dlg-x">×</button><p>The details.</p></div></div>
        <div style="position: relative"><button type="button" id="tg-away" aria-expanded="false" aria-controls="tg-away-pop">More ›</button>
          <div id="tg-away-pop" role="dialog" aria-label="More" hidden style="position: absolute; left: 0; top: 30px; background: #fff; border: 1px solid #ccc; z-index: 3">
            <p>More words.</p></div></div>
        <span class="tg-chg"><span id="tg-edit-key" hidden>Change to</span><button type="button" id="tg-edit" aria-expanded="false" aria-controls="tg-edit-key">Change…</button><input id="tg-edit-box" aria-label="New folder" hidden></span>
        <span class="tg-chg"><span id="tg-stuck-key" hidden>Open for good</span><button type="button" id="tg-stuck" aria-expanded="false" aria-controls="tg-stuck-key">Open…</button><input id="tg-stuck-box" aria-label="Kept open" hidden></span>
        <button type="button" id="sk-ok" style="margin-top: 16px">Not under the bar</button>
      </div>
      <button type="button" id="sk-btn" style="position: absolute; left: 20px; top: 960px; height: 32px">Under the bar</button>
      <div id="sk-bar" style="position: fixed; left: 0; right: 0; bottom: 0; height: 28px; background: #eee">A fixed bar</div>
    </div></div></body></html>`);
  await page.addScriptTag({ content: LOOK_JS });
  await page.evaluate(() => {
    // The service's own folder, and one the reader may see (`walk_ui`'s ``server_paths``).
    window.__shepServerPaths = { server: ['/fake/service'], allowed: ['/fake/service/home/workspaces'] };
    // The broken variants that act: a fold that clears a field, a toggle that throws the focus
    // away, and a window's change that does both.
    const f = document.getElementById('rf-input');
    document.getElementById('tg-bad').addEventListener('toggle', () => { f.value = ''; });
    document.getElementById('tg-blur').addEventListener('click', (e) => {
      const b = e.currentTarget, open = b.getAttribute('aria-expanded') === 'true';
      b.setAttribute('aria-expanded', String(!open)); document.getElementById('tg-part').hidden = open; b.blur(); });
    // Two openers that hide themselves as they open, their box in their place, the focus in it (Data
    // locations' Change…): one Escape closes again (usable), one nothing closes (left open).
    for (const id of ['tg-edit', 'tg-stuck']) {
      const b = document.getElementById(id), box = document.getElementById(`${id}-box`), key = document.getElementById(`${id}-key`);
      const set = (open) => { b.hidden = open; box.hidden = !open; key.hidden = !open;
        b.setAttribute('aria-expanded', String(open)); (open ? box : b).focus(); };
      b.addEventListener('click', () => set(true));
      if (id === 'tg-edit') { box.addEventListener('keydown', (e) => { if (e.key === 'Escape') { set(false); } }); }
    }
    // Two "Details ›" openers of a dialog (the dialog pattern, as Training's popovers): one moves
    // the focus into its own dialog when it opens (usable), one sends it outside it (lost).
    for (const [id, to] of [['tg-dlg', 'tg-dlg-x'], ['tg-away', 'sk-ok']]) {
      document.getElementById(id).addEventListener('click', (e) => {
        const b = e.currentTarget, open = b.getAttribute('aria-expanded') === 'true';
        b.setAttribute('aria-expanded', String(!open));
        document.getElementById(b.getAttribute('aria-controls')).hidden = open;
        if (!open) { document.getElementById(to).focus(); } });
    }
    // The punctuation cases' widths, from what is drawn: the unit's own line ends before its comma.
    const fit = (p, u, extra) => { p.style.width = Math.ceil(u.getBoundingClientRect().right - p.getBoundingClientRect().left + extra) + 'px'; };
    fit(document.getElementById('lp-unit-p'), document.getElementById('lp-unit'), 2);
    fit(document.getElementById('lp-good-p'), document.getElementById('lp-good'), 2);
    fit(document.getElementById('lp-split-p'), document.getElementById('lp-split'), 2);
  });
  const out = await page.evaluate(async () => { const c = window.__shepLook.check();
    return { layout: c.layout, unsafe: c.unsafe, relations: await window.__shepLook.relations() }; });
  await page.keyboard.press('Tab');
  out.focus = await page.evaluate(() => window.__shepLook.focusWalk());
  out.toggles = await toggleWalk(page, () => page.waitForTimeout(50), 10);
  // What the toggle walk left: each self-hiding opener drawn again and closed, or still open.
  out.afterToggles = await page.evaluate(() => Object.fromEntries(['tg-edit', 'tg-stuck'].map((id) => [id, {
    expanded: document.getElementById(id).getAttribute('aria-expanded'),
    boxShown: !document.getElementById(`${id}-box`).hidden }])));
  const window_ = async (listen) => {
    if (listen) {
      await page.evaluate(() => window.addEventListener('resize', () => {
        const f = document.getElementById('rf-input'); f.value = 'changed'; f.blur(); }, { once: true }));
    }
    const pre = await page.evaluate(() => window.__shepLook.reflowPrep());
    await page.setViewportSize({ width: listen ? 1300 : 1350, height: 1000 });
    await page.waitForTimeout(100);
    return page.evaluate((p) => window.__shepLook.reflowRead(p), pre);
  };
  await page.evaluate(() => { document.getElementById('rf-input').value = 'kept'; });
  out.reflowKept = await window_(false);
  out.reflowLost = await window_(true);
  // The review of LR1's variants, on a page of their own (none moves the first page's geometry):
  // WCAG 2.5.8's spacing against a small target's box; a server path as the renderers draw it
  // (`token_html`, `literal_html`) under a hyphenated root, and an allowed folder drawn the same
  // way; a lock mark at a clip's end; words drawn over a control; a select cut in half by its box;
  // controls the real Tab never reaches.
  const q = await browser.newPage({ viewport: { width: 1000, height: 800 } });
  await q.setContent(`<!doctype html><html><head><style>
    html { overflow: hidden; }
    body { margin: 0; font: 15px sans-serif; background: #fff; }
    p { margin: 0 0 4px; }
    button, input { font: inherit; }
    .shep-panel { position: absolute; width: 460px; border: 1px solid #ccc; padding: 4px; }
    .tiny { width: 16px; height: 16px; padding: 0; border: 1px solid #666; }
    .shep-tok span { white-space: nowrap; }
    .ov-hd { position: relative; height: 40px; border-bottom: 1px solid #ccc; }
    .ov-chips { position: absolute; top: 0; left: 60px; height: 40px; display: flex; align-items: center; z-index: 4; }
    .ov-chips button { height: 28px; }
    .ov-brand { position: absolute; top: 0; left: 16px; height: 40px; display: flex; align-items: center; z-index: 4; pointer-events: none; }
    .ov-brand span { white-space: nowrap; font-size: 20px; font-weight: 600; }
  </style></head><body>
    <div id="shep-nav"><div class="tab-wrapper" role="tablist"><button role="tab" aria-selected="true" data-tab-id="y">Y</button><button role="tab" aria-selected="false" tabindex="-1">Z</button></div></div>
    <div id="shep-tab-y"><div class="shep-page">
      <div class="shep-panel" id="qa" style="left: 0; top: 50px; height: 700px">
        <div style="display: flex; align-items: center"><button type="button" class="tiny" id="ts2-icon" aria-label="Info"></button><button type="button" id="ts2-long" style="margin-left: 2px; width: 100px; height: 20px; padding: 0; border: 1px solid #666">Show more</button></div>
        <div style="display: flex; align-items: center; margin-top: 16px"><button type="button" class="tiny" id="ts2-clear" aria-label="Help"></button><button type="button" id="ts2-far" style="margin-left: 16px; width: 100px; height: 20px; padding: 0; border: 1px solid #666">Show all</button></div>
        <div style="margin-top: 16px"><div style="height: 40px; overflow-y: auto"><div style="height: 48px"></div><button type="button" class="tiny" id="ts2-hidden" aria-label="Register"></button></div><button type="button" class="tiny" id="ts2-foot" aria-label="Start"></button></div>
        <div style="margin-top: 16px; height: 40px; overflow-y: auto"><div style="height: 48px"></div><div style="display: flex; gap: 4px"><button type="button" class="tiny" id="ts2-fold-a" aria-label="Previous"></button><button type="button" class="tiny" id="ts2-fold-b" aria-label="Next"></button></div></div>
        <p id="us2-token" style="margin-top: 16px">Saved to ${RENDERED.token}.</p>
        <p id="us2-literal">${RENDERED.literal}</p>
        <p id="us2-allowed">Workspaces folder: ${RENDERED.allowed}</p>
        <p id="sg-small" style="font-size: 12px">aaaaaaaaaaaaaaaaaaaaaaaaaaaaa\u{1F512} locked</p>
        <div style="position: relative; height: 40px; margin-top: 8px"><button type="button" id="ov-btn" style="height: 32px; width: 180px">Diagnosis (clinical)</button>
          <span id="ov-words" style="position: absolute; left: 40px; top: 6px; white-space: nowrap; pointer-events: none; font-weight: 600">SHEPHERD-Advanced</span></div>
        <div style="display: flex; gap: 12px; margin-top: 8px; align-items: center"><span id="ov-beside">Words beside</span><button type="button" id="ov-ok" style="height: 32px">Start</button></div>
        <details id="ov-fold"><summary>Advanced ›</summary><dl><dt>Set by</dt><dd>not set</dd></dl></details><button type="button" id="ov-under" style="height: 32px">Check</button>
        <div style="display: flex; width: 200px; align-items: center"><span id="ov-ell" style="overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0">Operator controls: on (this machine)</span><button type="button" id="ov-ell-i" aria-label="Help" style="flex: none; width: 24px; height: 24px; padding: 0">i</button></div>
        <div id="cl2-box" style="width: 120px; overflow: hidden; margin-top: 8px"><input role="combobox" id="cl2-combo" value="disease-tuned GATv2" style="width: 240px; height: 32px; text-overflow: ellipsis"></div>
        <div id="cl2-fit" style="width: 260px; overflow: hidden; margin-top: 8px"><input role="combobox" id="cl2-ok" value="disease-tuned GATv2" style="width: 240px; height: 32px; text-overflow: ellipsis"></div>
        <div style="margin-top: 8px"><button type="button" id="kb-neg" tabindex="-1" style="height: 32px">Start (tabindex -1)</button></div>
        <div inert style="margin-top: 8px"><button type="button" id="kb-inert" style="height: 32px">Export (inert)</button></div>
        <div role="button" id="kb-div" style="margin-top: 8px; padding: 6px; border: 1px solid #666; width: 200px">A button with no focus stop</div>
        <div role="radiogroup" style="margin-top: 8px"><label><input type="radio" name="kb-r" value="a" checked> One</label>
          <label><input type="radio" name="kb-r" value="b"> Two</label></div>
        <button type="button" id="kb-ok" style="margin-top: 8px; height: 32px">Reached</button>
      </div>
      <div class="shep-panel" id="qb" style="left: 480px; top: 50px; height: 600px">
        <fieldset disabled style="margin: 0 0 8px; padding: 4px"><legend>Locked</legend><button type="button" id="kb-fs" style="height: 32px">Export (in a disabled fieldset)</button></fieldset>
        <p id="ov-wrap" style="width: 300px; line-height: 1.5">Read <a href="#w1" id="ov-link">the measurement guide for this model and its runs</a> before you go on to the next step here.</p>
        <p id="ov-wrap-tight" style="width: 300px; line-height: 1">Read <a href="#w2" id="ov-link-tight">the measurement guide for this model and its runs</a> before you go on to the next step here.</p>
        <div style="position: relative; width: 300px; margin-top: 8px"><p id="ov-wrap-bad" style="line-height: 1.5; margin: 0">Read <a href="#w3" id="ov-link-bad">the measurement guide for this model and its runs</a> before you go on.</p>
          <span id="ov-over" style="position: absolute; left: 2px; top: 25px; white-space: nowrap; pointer-events: none; font-weight: 600">OVER</span></div>
        <p id="ov-under-drawer" style="margin-top: 16px">Words of the page that an open drawer is drawn over.</p>
        <div style="margin-top: 64px">
          <div class="ov-hd" id="ov-hd-a"><div class="ov-chips" id="ov-chips-a"><button type="button" id="ov-chip-a">GPU jobs: none</button></div>
            <div class="ov-brand"><span id="ov-brand-a">SHEPHERD-Advanced</span></div></div>
          <div class="ov-hd" id="ov-hd-d"><div class="ov-brand"><span id="ov-brand-d">SHEPHERD-Advanced</span></div>
            <div class="ov-chips" id="ov-chips-d"><button type="button" id="ov-chip-d">GPU jobs: none</button></div></div>
          <div class="ov-hd" id="ov-hd-p"><button type="button" id="ov-switch-p" style="margin-left: 16px">Diagnosis (clinical)</button>
            <div class="ov-chips" id="ov-chips-p"><button type="button" id="ov-chip-p">GPU jobs: none</button></div></div>
          <div class="ov-hd" id="ov-hd-l"><div id="ov-layer" style="position: absolute; left: 40px; top: 2px; width: 280px; height: 36px; background: #fff; border: 1px solid #888; z-index: 5">
              <button type="button" id="ov-layer-btn" style="height: 28px; width: 240px; margin: 3px">A drawer's control</button></div>
            <span id="ov-over-layer" style="position: absolute; left: 60px; top: 10px; z-index: 6; white-space: nowrap; pointer-events: none; font-weight: 600">OVER THE DRAWER</span></div>
        </div>
      </div>
      <div id="ov-drawer" style="position: fixed; left: 480px; top: 560px; width: 300px; height: 80px; background: #fff; border: 1px solid #888; z-index: 5">
        <button type="button" id="ov-drawer-btn" style="height: 32px; width: 260px">A drawer's control</button></div>
    </div></div></body></html>`);
  await q.addScriptTag({ content: LOOK_JS });
  await q.evaluate((paths) => { window.__shepServerPaths = paths; }, RENDERED.paths);
  // The open drawer drawn over the page's words (as the Load drawer over Diagnosis' empty state).
  await q.evaluate(() => { const r = document.getElementById('ov-under-drawer').getBoundingClientRect(),
    d = document.getElementById('ov-drawer'); d.style.left = `${r.left}px`; d.style.top = `${r.top - 30}px`; });
  out.second = await q.evaluate(async () => { const c = window.__shepLook.check();
    return { layout: c.layout, unsafe: c.unsafe, type: c.type, relations: await window.__shepLook.relations(),
             drawerOverWords: (() => { const w = document.getElementById('ov-under-drawer').getBoundingClientRect(),
               d = document.getElementById('ov-drawer-btn').getBoundingClientRect();
               return Math.min(w.bottom, d.bottom) - Math.max(w.top, d.top) > 2 && Math.min(w.right, d.right) - Math.max(w.left, d.left) > 2; })(),
             // Each header variant's pair meets, and which is drawn on top where they meet (read with
             // the words taking the pointer, as a reader sees them).
             meets: Object.fromEntries([['ov-brand-a', 'ov-chip-a'], ['ov-brand-d', 'ov-chip-d'], ['ov-switch-p', 'ov-chip-p'],
               ['ov-over-layer', 'ov-layer-btn']].map(([w, c]) => {
               const p = document.getElementById(w).getBoundingClientRect(), q = document.getElementById(c).getBoundingClientRect();
               const x = (Math.max(p.left, q.left) + Math.min(p.right, q.right)) / 2, y = (Math.max(p.top, q.top) + Math.min(p.bottom, q.bottom)) / 2;
               const e = document.getElementById(w), had = e.style.pointerEvents;
               e.style.pointerEvents = 'auto';
               const top = document.elementFromPoint(x, y);
               e.style.pointerEvents = had;
               return [w, { w: Math.round(Math.min(p.right, q.right) - Math.max(p.left, q.left)),
                            h: Math.round(Math.min(p.bottom, q.bottom) - Math.max(p.top, q.top)), top: top ? top.id : null }]; })),
             wraps: Object.fromEntries(['ov-link', 'ov-link-tight', 'ov-link-bad'].map((id) => {
               const r = [...document.getElementById(id).getClientRects()], p = document.getElementById(id).parentElement.getBoundingClientRect();
               return [id, { lines: r.length, secondAtStart: r.length > 1 && Math.abs(r[1].left - p.left) < 1 }]; })) }; });
  out.second.tab = await tabWalk(q);
  // The recheck of LR1 (R2-TAB-1), the real Tab walk on pages of their own: selects drawn as
  // Gradio 6.30 draws them (an input, its ``ul.option-list`` opened on focus): one that closes its
  // list on any blur (``#cb-good``), one that keeps it drawn when the real Tab leaves it, over the
  // button under it (``#cb-bad``, Gradio's), walked twice; the browser's starting point left in the
  // page's middle, then a Tab from the page's start; a list that never closes (``#cb-stuck``); and a
  // page whose focus never goes round (each last button adds another after it).
  const selects = `
    .block { position: relative; margin: 6px 0; }
    .options { position: absolute; left: 0; top: 100%; z-index: 5; background: #fff; border: 1px solid #888; width: 220px; }
    .option-list { margin: 0; padding: 4px; list-style: none; }
    button, input { font: inherit; height: 32px; }`;
  const select = (id) => `<div class="block" id="${id}"><span>Run</span> <input role="combobox" id="${id}-in" aria-controls="${id}-list" value="base">`
    + `<div class="options" id="${id}-list" hidden><ul class="option-list" role="listbox"><li role="option">base</li><li role="option">child</li></ul></div></div>`;
  const wire = (page, kinds) => page.evaluate((k) => {
    for (const [id, kind] of k) {
      const input = document.getElementById(`${id}-in`), list = document.getElementById(`${id}-list`);
      let tabbing = false;
      input.addEventListener('focus', () => { list.hidden = false; });
      input.addEventListener('keydown', (e) => { if (e.key === 'Tab') { tabbing = true; } });
      input.addEventListener('blur', () => { if (kind === 'closes' || (kind === 'tab-keeps' && !tabbing)) { list.hidden = true; } tabbing = false; });
    }
  }, kinds);
  const tw = await browser.newPage({ viewport: { width: 900, height: 600 } });
  await tw.setContent(`<!doctype html><html><head><style>body { margin: 8px; font: 15px sans-serif; background: #fff; } ${selects}</style></head><body>
    <button type="button" id="tw-first">First</button>
    ${select('cb-bad')}<button type="button" id="cb-under">Under the list</button>
    ${select('cb-good')}<button type="button" id="tw-mid">Middle</button> <button type="button" id="tw-after">After</button>
    </body></html>`);
  await tw.addScriptTag({ content: LOOK_JS });
  await wire(tw, [['cb-bad', 'tab-keeps'], ['cb-good', 'closes']]);
  const listsShown = (page) => page.evaluate(() => [...document.querySelectorAll('.options')].filter((u) => !u.hidden).map((u) => u.id));
  out.tw = { first: await tabWalk(tw) };
  out.tw.afterFirst = await listsShown(tw);
  out.tw.second = await tabWalk(tw);
  out.tw.afterSecond = await listsShown(tw);
  await tw.evaluate(() => { const b = document.getElementById('tw-mid'); b.focus(); b.blur(); });
  await tw.keyboard.press('Tab');
  out.tw.noHome = await tw.evaluate(() => document.activeElement.id);
  await tw.evaluate(() => { const b = document.getElementById('tw-mid'); b.focus(); b.blur(); });
  await tw.evaluate(() => window.__shepLook.homeFrom());
  await tw.keyboard.press('Tab');
  out.tw.home = await tw.evaluate(() => window.__shepLook.homeDone());
  out.tw.spans = await tw.evaluate(() => document.querySelectorAll('body > span').length);
  // A page's answer to a focus: the select's blur draws a block anew and dims a button after it.
  const rd = await browser.newPage({ viewport: { width: 900, height: 600 } });
  await rd.setContent(`<!doctype html><html><head><style>body { margin: 8px; font: 15px sans-serif; background: #fff; } ${selects}</style></head><body>
    <button type="button" id="rd-first">First</button>${select('cb-rd')}
    <div id="rd-view"><button type="button" class="rd-det">Details ›</button></div><button type="button" id="rd-go">Go</button>
    <button type="button" id="rd-gone">Gone</button>
    </body></html>`);
  await rd.addScriptTag({ content: LOOK_JS });
  await wire(rd, [['cb-rd', 'closes']]);
  await rd.evaluate(() => document.getElementById('cb-rd-in').addEventListener('blur', () => {
    document.getElementById('rd-view').innerHTML = '<button type="button" class="rd-det">Details ›</button>';
    document.getElementById('rd-go').disabled = true;
    const gone = document.getElementById('rd-gone');
    if (gone) { gone.remove(); } }));
  out.rd = await tabWalk(rd);
  const st = await browser.newPage({ viewport: { width: 900, height: 600 } });
  await st.setContent(`<!doctype html><html><head><style>body { margin: 8px; font: 15px sans-serif; background: #fff; } ${selects}</style></head><body>
    ${select('cb-stuck')}<button type="button" id="st-after">After</button></body></html>`);
  await st.addScriptTag({ content: LOOK_JS });
  await wire(st, [['cb-stuck', 'never']]);
  out.st = await tabWalk(st);
  const gr = await browser.newPage({ viewport: { width: 900, height: 600 } });
  await gr.setContent(`<!doctype html><html><body style="font: 15px sans-serif"><div id="grow"><button type="button" class="grow">One</button></div></body></html>`);
  await gr.addScriptTag({ content: LOOK_JS });
  await gr.evaluate(() => document.addEventListener('focusin', (e) => {
    if (e.target.classList.contains('grow') && !e.target.nextElementSibling) {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'grow'; b.textContent = 'More'; e.target.after(b); } }));
  out.gr = await tabWalk(gr);
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def lr1d_seen(tmp_path_factory):
    """`_LR1D_PAGE_JS`' findings, once for the module."""
    from tests.fixtures.browser import LOOK_JS, TAB_WALK_JS, TOGGLE_WALK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    from src.webui.components.renderers import literal_html, token_html

    # A server root as `walk_state` names one (a test's own folder, hyphens and all), a path under
    # it as the renderers draw it, and a folder under it the reader may see (the review of LR1).
    root = "/tmp/pytest-of-root/pytest-12/test_every_page0"
    job, allowed = f"{root}/service/state/jobs/job-7.json", f"{root}/workspaces"
    rendered = {"token": token_html(job), "literal": literal_html(f"Saved to {job}."), "allowed": token_html(allowed),
                "paths": {"server": [root], "allowed": [allowed]}}
    script = (_LR1D_PAGE_JS.replace("__TOGGLE_WALK__", TOGGLE_WALK_JS).replace("__TAB_WALK__", TAB_WALK_JS)
              .replace("__RENDERED__", json.dumps(rendered)).replace("__LOOK_JS__", json.dumps(LOOK_JS)))
    return run_node(script, tmp_path_factory.mktemp("lr1d"), timeout=240)


def test_lr1ds_gate_rules_find_what_is_broken_and_pass_what_is_usable(lr1d_seen):
    """LR1d (the PLAN's §7): each new gate rule with a broken arrangement that fails and a usable
    one that passes, read from the browser:

    - ``hint-order``: a field's hint right after it passes (``#ho-good``); one with another control
      between them is found (``#ho-bad``);
    - ``target-size`` (WCAG 2.2 2.5.8): a 16 px button whose 24 px circle meets its neighbour is
      found (``#ts-small``); one spaced clear (``#ts-spaced``), a link in a sentence
      (``#ts-inline``), one with a full-size twin of the same name (``#ts-equiv``) and a 32 px
      one pass;
    - ``sliver`` (BACKLOG 101): a line whose top 5 of its 18 px show over the edge, its ink with
      them, is found under the edge cue (``#sl-edge``: the exemption the cue had is gone) and
      under the fade (``#sl-fade``); a line half above the edge (``#sl-half``) and one under the
      edge whole (``#sl-none``) pass, and so does the same sliver in a region scrolled down
      (``#sl-scrolled``: the rule reads a region's top state only, checkpoint A's question 2, (a),
      2026-12-09);
    - ``chain-break`` read from the renderer's units (R9): a unit drawn inline, broken though it
      fits a line (``#u-broken``), is found; one kept whole passes (``#u-whole``), and so does a
      sentence's tail after a separator wrapping (``#u-tail``: BACKLOG 100 (a), no longer read as
      a run's fact);
    - ``lead-punct`` (visual review) finds a line led by the comma after a unit, naming the unit and
      the block's ``text-wrap: balance`` (``#lp-unit``: BACKLOG 99's shape), and not one whose
      comma closes its unit (``#lp-good``); ``punct-split`` (the gate's) finds "1" / ",234";
    - ``unsafe-output``: a traceback, an exception's class in a folded Details and a server path
      are found; a folder the reader may see (``allowed``) and the plain word "Error:" are not;
    - ``focus-sticky``: a focused button under a fixed bar is found, one clear of it is not;
    - ``toggle-keeps``: a fold that clears a field and a toggle that throws the focus away are
      found; a plain fold passes; a dialog's opener that moves the focus into its own dialog
      passes (the dialog pattern: Training's "Details ›" popovers, a false failure LR1's pass
      condition found), one that sends it outside its dialog is found;
    - ``reflow-keeps``: a window's change that keeps the field and its focus passes; one that
      changes the field and blurs it is found."""
    from tests.fixtures.browser import layout_findings, ui_findings
    from tests.fixtures.review import GATE, VISUAL

    seen = lr1d_seen
    rel, layout = seen["relations"], seen["layout"]

    def hits(found, element):
        return [line for line in found if element in line]

    assert hits(rel["hintOrder"], "#ho-bad") and not hits(rel["hintOrder"], "#ho-good"), rel["hintOrder"]
    assert hits(rel["targets"], "#ts-small"), rel["targets"]
    for ok in ("#ts-spaced", "#ts-inline", "#ts-equiv ", "#ts-big", "#ts-equiv-big"):
        assert not [t for t in rel["targets"] if t.startswith(ok)], (ok, rel["targets"])
    assert [s for s in hits(layout["sliver"], "#sl-edge") if "the edge cue" in s], layout["sliver"]
    assert [s for s in hits(layout["sliver"], "#sl-fade") if "the fade" in s], layout["sliver"]
    assert not hits(layout["sliver"], "#sl-half") and not hits(layout["sliver"], "#sl-none"), layout["sliver"]
    assert not hits(layout["sliver"], "#sl-scrolled"), layout["sliver"]
    assert hits(layout["chain"], "#u-broken"), layout["chain"]
    assert not hits(layout["chain"], "#u-whole") and not hits(layout["chain"], "#u-tail"), layout["chain"]
    lead = hits(layout["leadPunct"], "#lp-unit-p")
    assert lead and "#lp-unit" in lead[0] and "BACKLOG 99" in lead[0] and "balance" in lead[0], layout["leadPunct"]
    assert not hits(layout["leadPunct"], "#lp-good-p"), layout["leadPunct"]
    assert hits(layout["punctSplit"], "#lp-split-p"), (layout["punctSplit"], layout["leadPunct"])
    unsafe = seen["unsafe"]
    assert hits(unsafe, "#us-trace") and hits(unsafe, "#us-exc") and hits(unsafe, "#us-path"), unsafe
    assert not hits(unsafe, "#us-allowed") and not hits(unsafe, "#us-word"), unsafe
    sticky = seen["focus"]["sticky"]
    assert hits(sticky, "#sk-btn") and not hits(sticky, "#sk-ok"), sticky
    toggles = {t["name"].split(" ")[0]: t for t in seen["toggles"]}
    bad = [t for name, t in toggles.items() if "#tg-bad" in name]
    assert bad and [c for c in bad[0]["changed"] if "#rf-input" in c], seen["toggles"]
    blur = [t for name, t in toggles.items() if "#tg-blur" in name]
    assert blur and blur[0]["focus"], seen["toggles"]
    # The dialog pattern (LR1's pass condition): focus moved into the opener's own dialog is kept;
    # sent outside it, it is lost.
    dialog = [t for name, t in toggles.items() if "#tg-dlg" in name]
    assert dialog and not dialog[0]["changed"] and not dialog[0]["focus"], seen["toggles"]
    away = [t for name, t in toggles.items() if "#tg-away" in name]
    assert away and [f for f in away[0]["focus"] if "opened" in f and "#sk-ok" in f], seen["toggles"]
    good = [t for name, t in toggles.items() if "#tg-good" in name]
    assert good and not good[0]["changed"] and not good[0]["focus"], seen["toggles"]
    # An opener that hides itself as it opens (Data locations' Change…; LR1's pass condition): the
    # focus in the box it shows is kept, and the walk closes it again by Escape, so no stop after it
    # sees it open; one that Escape does not close is left open and said (toggle-keeps).
    edit = [t for name, t in toggles.items() if "#tg-edit" in name]
    assert edit and edit[0].get("closedBy") == "Escape" and not edit[0]["focus"], seen["toggles"]
    assert seen["afterToggles"]["tg-edit"] == {"expanded": "false", "boxShown": False}, seen["afterToggles"]
    stuck = [t for name, t in toggles.items() if "#tg-stuck" in name]
    assert stuck and stuck[0].get("left") == "open" and not stuck[0]["focus"], seen["toggles"]
    assert seen["afterToggles"]["tg-stuck"] == {"expanded": "true", "boxShown": True}, seen["afterToggles"]
    assert seen["reflowKept"]["kept"] and not seen["reflowKept"]["changed"], seen["reflowKept"]
    assert not seen["reflowLost"]["kept"] and seen["reflowLost"]["changed"], seen["reflowLost"]
    # Their classes: every one the gate's but the closing punctuation's shape (visual review).
    stop = {"size": "1400x1000", "page": "x", "check": {"layout": layout, "unsafe": unsafe},
            "relations": rel, "toggles": seen["toggles"], "reflow": {**seen["reflowLost"], "from": "1350x1000"},
            "focus": seen["focus"], "scroll": []}
    found = layout_findings([stop])
    keeps = [f["text"] for f in found if f["rule"] == "toggle-keeps"]
    assert [t for t in keeps if "#tg-stuck" in t and "neither it nor Escape" in t], keeps
    assert not [t for t in keeps if "#tg-edit" in t], keeps
    by = {(f["rule"], f["class"]) for f in found}
    for rule in ("hint-order", "target-size", "sliver", "chain-break", "punct-split", "unsafe-output",
                 "toggle-keeps", "reflow-keeps"):
        assert (rule, GATE) in by, (rule, by)
    assert ("lead-punct", VISUAL) in by, by
    stop["check"].update(overX=0, regions=[], type={"pairs": {}, "upper": [], "small": []}, fields=[],
                         labels=[], stage=None, choices=[])
    assert [f for f in ui_findings([stop]) if f["rule"] == "focus-sticky" and f["class"] == GATE], \
        ui_findings([stop])


def test_the_reviews_gate_rules_find_what_is_broken_and_pass_what_is_usable(lr1d_seen):
    """The review of LR1, each rule with a broken arrangement that fails and a usable one that
    passes, on `_LR1D_PAGE_JS`' second page:

    - ``target-size`` (WCAG 2.5.8's spacing): a 16 px button whose 24 px circle reaches 2 px into a
      small long target's box is found (``#ts2-icon``: only the two circles were compared, their
      centres 60 px apart); one 16 px clear of its neighbour passes (``#ts2-clear``); a target its
      region scrolls wholly out of view is none where its box lies, and the foot's target drawn
      there passes (``#ts2-hidden`` under ``#ts2-foot``: the integration of LR2c/d/g, Test's
      "Register when the run ends" below the Run region's edge read as meeting the Start phrase);
      and two that meet each other under one region's fold are found, read at the top state as
      they lie (``#ts2-fold-a`` and ``#ts2-fold-b``: the recheck of the integration, RC-TS-1, where
      the integration's rule had taken both out of the set);
    - ``unsafe-output``: a server path under a hyphenated root drawn as the renderers draw it, by
      `renderers.token_html` (``#us2-token``) and in a sentence by `literal_html` (``#us2-literal``),
      is found (one text node at a time never held the root whole); an allowed folder drawn by
      `token_html` passes (``#us2-allowed``);
    - a lock mark at the 30th character of a finding's words is cut whole, never half a pair (the
      text-floor's ``#sg-small``: a lone surrogate made `review.record` raise);
    - ``overlap``: words drawn over a control are found (``#ov-words`` over ``#ov-btn``, the brand
      over the area switch under doubled type), words beside one are not (``#ov-beside``), nor a
      closed disclosure's body laid out over the control after it (``#ov-under``), nor words
      their own box cuts to an ellipsis before a control (``#ov-ell``);
    - ``clipped``: a select's box cut in half by its box is found whatever its own ellipsis
      (``#cl2-combo``); one its box holds passes (``#cl2-ok``);
    - ``tab-reach``: an enabled control the real Tab from the page's start never reaches is found:
      ``tabindex=-1`` (``#kb-neg``), inside an ``inert`` box (``#kb-inert``), a ``role=button``
      with no focus stop (``#kb-div``); a radio group reached by its checked radio, a tablist by
      its selected tab and a plain button pass, and so does a button in a disabled ``fieldset``
      (``#kb-fs``, the recheck of LR1, R2-TAB-2: its own ``disabled`` is false, yet the browser holds
      it disabled and Tab skips it, so it was "never reached").

    And words over a control are judged against each box the control is drawn in (the recheck of
    LR1, R2-OVL-1): a link running from one line onto the next (``#ov-link``; ``#ov-link-tight`` at
    ``line-height: 1``) is not drawn over the words before it on its first line or after it on its
    last, which its bounding box, the union of its two boxes, held; words drawn over its second
    line's box are found (``#ov-over`` over ``#ov-link-bad``); and the page's words an open drawer is
    drawn over lie under its control, not over it (``#ov-under-drawer`` under ``#ov-drawer-btn``: the
    Diagnosis Load drawer's select and links read as covered by the page's words under it).

    Only a layer meant to cover what lies under it so exempts (the recheck after LR1's second round,
    N-OVL-LAYER: any absolute box was a layer, and a hit test that passed through words taking no
    pointer decided the order): in a header drawn as the shell's, brand words that take no pointer
    and a chip in an absolutely placed box that draws no surface meet, and are found whichever is
    drawn on top (``#ov-brand-a`` over ``#ov-chip-a``; ``#ov-chip-d`` over ``#ov-brand-d``, the
    product's order); a control in such a box over another control is found (``#ov-chip-p`` over
    ``#ov-switch-p``); and words taking no pointer drawn over a drawer's control are found
    (``#ov-over-layer`` over ``#ov-layer-btn``), while the drawer drawn over the page's words stays
    exempt (``#ov-under-drawer``)."""
    from tests.fixtures.browser import layout_findings, ui_findings
    from tests.fixtures.review import GATE

    second = lr1d_seen["second"]
    rel, layout, unsafe, tab = second["relations"], second["layout"], second["unsafe"], second["tab"]

    def hits(found, element):
        return [line for line in found if element in line]

    assert [t for t in rel["targets"] if t.startswith("#ts2-icon")], rel["targets"]
    assert not [t for t in rel["targets"] if t.startswith("#ts2-clear")], rel["targets"]
    assert not [t for t in rel["targets"] if t.startswith(("#ts2-hidden", "#ts2-foot"))], rel["targets"]
    assert [t for t in rel["targets"] if t.startswith("#ts2-fold-a") and t.endswith('#ts2-fold-b "Next"')], \
        rel["targets"]
    assert [t for t in rel["targets"] if t.startswith("#ts2-fold-b") and t.endswith('#ts2-fold-a "Previous"')], \
        rel["targets"]
    assert hits(unsafe, "#us2-token") and hits(unsafe, "#us2-literal"), unsafe
    assert [u for u in hits(unsafe, "#us2-token") if "job-7.json" in u], unsafe
    assert not hits(unsafe, "#us2-allowed"), unsafe
    small = [t for t in second["type"]["small"] if "aaaa" in t]
    assert small and small[0].endswith("\U0001F512"), second["type"]["small"]

    assert not any("\ud800" <= ch <= "\udfff" for ch in json.dumps(second, ensure_ascii=False))
    assert [o for o in layout["overlap"] if "#ov-words" in o and "#ov-btn" in o], layout["overlap"]
    assert not hits(layout["overlap"], "#ov-beside") and not hits(layout["overlap"], "#ov-ok"), layout["overlap"]
    # A closed disclosure's body is not drawn, though a geometry query lays it out over what follows
    # (Settings' folded "Advanced: source ›" over its row's Check at first use, a false finding).
    assert not hits(layout["overlap"], "#ov-under"), layout["overlap"]
    # Words cut to an ellipsis by their own box are not drawn under the control after them (a
    # header chip's words before its ⓘ under doubled type, a false finding).
    assert not hits(layout["overlap"], "#ov-ell"), layout["overlap"]
    assert hits(layout["clipped"], "#cl2-combo") and not hits(layout["clipped"], "#cl2-ok"), layout["clipped"]
    unreached = tab["unreached"]
    for broken in ("#kb-neg", "#kb-inert", "#kb-div"):
        assert hits(unreached, broken), (broken, tab)
    assert hits(unreached, "#kb-neg")[0].endswith("(tabindex -1)") and "inert" in hits(unreached, "#kb-inert")[0]
    # Nothing else: the second radio of a group whose checked one Tab reached, the tablist's other
    # tab (roving focus), a button in a disabled fieldset, and every plain control pass.
    assert not hits(unreached, "#kb-fs"), tab
    assert len(unreached) == 3 and not tab["more"] and tab["cycled"], tab
    # Words over a wrapping link: each link runs onto a second line, its second box at the line's start.
    assert all(w["lines"] >= 2 and w["secondAtStart"] for w in second["wraps"].values()), second["wraps"]
    ids = [set(re.findall(r"#[\w-]+", o)) for o in layout["overlap"]]
    # The page's words under an open drawer are under its control, not over it (the Load drawer).
    assert second["drawerOverWords"], second
    assert not [o for o in ids if o & {"#ov-under-drawer", "#ov-drawer-btn"}], layout["overlap"]
    assert not [o for o in ids if o & {"#ov-link", "#ov-link-tight", "#ov-wrap", "#ov-wrap-tight"}], layout["overlap"]
    bad = [o for o in ids if "#ov-link-bad" in o]
    assert bad and all(o == {"#ov-link-bad", "#ov-over"} for o in bad), layout["overlap"]
    # A positioned box that draws no surface is no layer: each pair meets, drawn in the order named.
    meets = second["meets"]
    assert all(m["w"] > 2 and m["h"] > 2 for m in meets.values()), meets
    assert meets["ov-brand-a"]["top"] == "ov-brand-a" and meets["ov-brand-d"]["top"] == "ov-chip-d", meets
    assert meets["ov-switch-p"]["top"] == "ov-chip-p" and meets["ov-over-layer"]["top"] == "ov-over-layer", meets
    for pair in ({"#ov-brand-a", "#ov-chip-a"}, {"#ov-brand-d", "#ov-chip-d"}, {"#ov-switch-p", "#ov-chip-p"},
                 {"#ov-over-layer", "#ov-layer-btn"}):
        assert [o for o in ids if pair <= o], (pair, layout["overlap"])
    # Their classes: each the gate's, tab-reach the shared UI check's.
    stop = {"size": "1000x800", "page": "y", "check": {"layout": layout, "unsafe": unsafe, "overX": 0, "regions": [],
            "type": second["type"], "fields": [], "labels": [], "stage": None, "choices": []},
            "relations": rel, "scroll": [], "toggles": [], "focus": {"n": 0, "covered": [], "cues": [], "tab": tab}}
    by = {(f["rule"], f["class"]) for f in layout_findings([stop]) + ui_findings([stop])}
    for rule in ("target-size", "unsafe-output", "overlap", "clipped", "tab-reach"):
        assert (rule, GATE) in by, (rule, by)


#: Each stop's help bubble and the pointer as the walk measures it (`walk_ui`'s ``extra``).
_AT_REST_JS = r"""() => { const b = document.getElementById('shep-help-bubble');
  return { bubble: !!b && !b.hidden && b.style.visibility !== 'hidden',
           hovered: [...document.querySelectorAll(':hover')].map((e) => e.id || e.className).filter(Boolean).slice(-1)[0] || null }; }"""


def test_each_stop_is_measured_with_the_pointer_at_rest_and_no_help_bubble_open(tmp_path):
    """LR1's WALK-POINTER-1 (the planner of 2026-12-08): a stop was measured wherever the last
    click left the pointer, so a ⓘ or a phrase under it had its bubble open over the controls
    around it, and a gate line under the bubble went unseen (Test's "↻" adjacency at 1280 x 640 at
    first use, masked by the Run bubble). A stop whose step pins a chip's bubble by a click (the
    walk waits for it drawn) is measured with the pointer at the window's corner and the bubble
    closed, and the next stop too. Without the walk's rest step this stop's ``extra`` reads the
    bubble open (shown by a variant of the walk, LR1_FINDINGS)."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import node_with_playwright, walk_ui
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    pin = [{"click": "#shep-chips button.shep-i"}, {"wait": "#shep-help-bubble:not([hidden])"}]
    stops = [{"size": [1850, 960], "page": "training", "act": pin, "focus": False, "relations": False,
              "toggles": False},
             {"size": [1280, 640], "page": "test", "act": pin, "focus": False, "relations": False,
              "toggles": False}]
    with served(create_gradio_app(), **mount_options()) as base:
        seen = walk_ui(base[:-len("gradio_api")], tmp_path, stops, extra_js=_AT_REST_JS)
    for stop in seen:
        assert stop["extra"]["bubble"] is False, stop["extra"]
        assert "shep-i" not in str(stop["extra"]["hovered"]), stop["extra"]


#: Each key-value list of `_kv_page`: its width, and each row's key and value boxes; and each
#: shared report's relations (``rel``): the room its wide row's value gives, the inner list, how
#: far it scrolls sideways, and per row its key and value boxes, its status shape's box and each
#: word of its status by the line boxes the browser drew it in (a word broken across lines has
#: more than one).
_KV_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
(async () => {
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 1280, height: 900 } })).newPage();
  await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#kv-wide dl.shep-kv', { timeout: 60000 });
  await page.evaluate(() => document.fonts.ready.then(() => true));
  console.log(JSON.stringify(await page.evaluate(() => {
    const q = (e) => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
    const kv = Object.fromEntries([...document.querySelectorAll('[id^="kv-"]')].map((box) => {
      const dl = box.querySelector('dl.shep-kv');
      const rows = [];
      for (const dt of dl.querySelectorAll(':scope > dt')) { rows.push({ k: q(dt), v: q(dt.nextElementSibling) }); }
      return [box.id, { list: q(dl), rows }];
    }));
    const rel = Object.fromEntries([...document.querySelectorAll('[id^="rel-"]')].map((box) => {
      const list = box.querySelector('dl.shep-kv-rel'), cell = list.parentElement, cs = getComputedStyle(cell);
      const rows = [];
      for (const dt of list.querySelectorAll(':scope > dt')) {
        const dd = dt.nextElementSibling, shape = dd.querySelector('.shep-st-shape');
        const said = dd.querySelector('.shep-st-w'), words = [];
        if (said) {
          const node = said.firstChild;
          let at = 0;
          for (const word of node.textContent.split(' ')) {
            const range = document.createRange();
            range.setStart(node, at);
            range.setEnd(node, at + word.length);
            words.push({ word, lines: [...range.getClientRects()].filter((r) => r.width > 0)
              .map((r) => [r.left, r.top, r.right, r.bottom]) });
            at += word.length + 1;
          }
        }
        rows.push({ key: dt.textContent, k: q(dt), v: q(dd), shape: shape ? q(shape) : null, words });
      }
      return [box.id, { room: cell.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight),
                        list: q(list), sideways: list.scrollWidth - list.clientWidth, rows }];
    }));
    return { kv, rel };
  })));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def _kv_page():
    """The shared key-value list (`renderers.summary_list`) as the export aside, Import package…
    and the Continue drawer draw it, in boxes as wide as a panel's at 320 CSS px (288) and at the
    owner's window (720, and 351: Settings › Data locations' "In effect" list at 1550 × 830, the
    narrowest list there): the plain list (the package panel's ``shep-pk-kv`` is it since LR3c
    deleted the panel's own key column) and Datasets' own 11em key column. And the shared report
    Test › Reports and Models › Recorded results draw (`renderers.record_html`, a generated split's
    kept disease report as the one reader reads it, `record_views.result_view`), whose Relations
    is a list of its own in its wide row's value (`relations_html`): in a box as wide as either
    page's report at the owner's window (720: the GB10 trial's of 2026-12-17), a middle width
    where the list keeps its keys beside their states (420) and a panel's at 320 CSS px (288)."""
    import gradio as gr

    from src.api.services.record_views import result_view
    from src.evaluation.sidecar import build_record
    from src.webui.components import renderers as r
    from tests.unit.test_ledger_by_data_kind import generated_report

    rows = [("Transfer folder", r.e("Not on a drive: the package stays on this server's own disk.")),
            ("What it adds here", r.e("Same dataset as fixture-2026-11: its models are added there.")),
            ("Exported (UTC)", r.bound_html("2026-12-08 07:27"))]
    boxes = "".join(
        f'<div id="kv-{name}" class="{cls}" style="width: {width}px">{r.summary_list(rows, classes=kv)}</div>'
        for name, width, cls, kv in (("narrow", 288, "", ""), ("wide", 720, "", ""), ("owner-wide", 351, "", ""),
                                     ("ds", 288, "shep-ds-bd", "")))
    record = build_record(generated_report(), "f" * 64)
    view = result_view(dict(record)).model_dump(mode="json")
    report = r.record_html(view, {name: record["metrics"][name] for name in view["metrics"]},
                           registration=r.e("registered as record 1"))
    boxes += "".join(f'<div id="rel-{name}" style="width: {width}px">{report}</div>'
                     for name, width in (("owner", 720), ("middle", 420), ("narrow", 288)))
    with gr.Blocks() as demo:
        gr.HTML(f'<style>.shep-ds-bd > .shep-kv {{ grid-template-columns: 11em minmax(0, 1fr); }}</style>{boxes}')
    return demo


def test_a_key_value_lists_values_keep_their_room_and_stay_with_their_keys(tmp_path):
    """The design review of LR2, DR-4 (2026-12-08), as relations (LR-S2's test rule: no arrangement
    direction pinned). With no draw floor (LR2g), a stacked page at 320 CSS px drew the shared
    key-value list with its 8 to 12em key column, so each value got 90 to 130 px beside its key and
    broke into one or two words a line ("Not on a / drive: the / package / stays on …"), and a date
    ran past its panel. In boxes as wide as a panel at 320 CSS px (288), at the owner's window (720)
    and as Settings › Data locations' narrowest list at 1550 x 830 (351), the plain list (the
    package panel's since LR3c deleted its own 10em key column) and Datasets' 11em one: each value
    keeps at least its key's room (the content is never squeezed narrower than its label: the
    defect's values were), lies inside its list, and stays with its key (starting on the key's line
    to its right, or on the next line under it on the list's edge), each row under the one before.
    Whether a key stands beside or above its value is the layout's own choice
    (`style.KV_STACK_BELOW`), never asserted here. Served with the dashboard's style sheets
    (`mount_options`). Fails with the list's own container rule taken out (the defect: at 288 px
    the values beside an 8 to 11em key).

    The same list as a wide row's value (UI-A, the GB10 trial of 2026-12-17 on 232fa6be: Test ›
    Reports' and Models › Recorded results' Relations read a word a line, "Verified" a few
    letters a line, its dot alone on a line above it, with the panel's width empty beside them):
    the shared report's Relations list takes its row's whole room (the trial's took 14 of 720 px:
    the wide value is a flex box, and the list, its own size container, gave it the size of an
    empty list); each status word is drawn whole on one line (one line box per word), its shape on
    the line of its first word, before it; each state stays with its relation's name as above,
    inside the list, which never scrolls sideways. Fails on 768e217f at every width (the list
    14 px wide, "Verified" in several line boxes); with the list given its row alone, at the
    middle width (a relation's name up to 32em beside a state column of no floor broke
    "Verified" by letters)."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    with served(_kv_page(), **mount_options()) as base:
        seen = run_node(_KV_JS, tmp_path, base[:-len("gradio_api")])
    (tmp_path / "seen.json").write_text(json.dumps(seen), encoding="utf-8")

    def with_its_key(row, left, at):
        # The value stays with its key: on its line to its right, or right under it on the edge.
        k, v = row["k"], row["v"]
        beside = v[0] >= k[2] - 0.5 and abs(v[1] - k[1]) <= 2
        under = 0 <= v[1] - k[3] + 0.5 <= (k[3] - k[1]) and abs(v[0] - left) <= 0.5 and abs(k[0] - left) <= 0.5
        assert beside or under, ("a value parted from its key", at)

    kv, rel = seen["kv"], seen["rel"]
    assert set(kv) == {"kv-narrow", "kv-wide", "kv-owner-wide", "kv-ds"}, kv
    for name, facts in kv.items():
        left, _top, right, _bottom = facts["list"]
        assert len(facts["rows"]) == 3, (name, facts)
        below = None
        for row in facts["rows"]:
            k, v = row["k"], row["v"]
            at = (name, row, facts["list"])
            # The value keeps at least its key's room, inside its list.
            assert v[2] - v[0] >= (k[2] - k[0]) - 0.5, ("a value squeezed narrower than its key", at)
            assert v[0] >= left - 0.5 and v[2] <= right + 0.5, ("a value outside its list", at)
            with_its_key(row, left, at)
            # Each row under the one before.
            if below is not None:
                assert k[1] >= below - 0.5, ("a row over the one before", at)
            below = max(k[3], v[3])
    assert set(rel) == {"rel-owner", "rel-middle", "rel-narrow"}, rel
    for name, facts in rel.items():
        left, _top, right, _bottom = facts["list"]
        # The list takes its wide row's whole room, and never scrolls sideways in it.
        assert right - left >= facts["room"] - 0.5, ("relations narrower than their row", name, facts)
        assert facts["sideways"] <= 0, ("relations scrolled sideways", name, facts)
        assert [row["key"] for row in facts["rows"]] == [
            "Graph files match the workspace manifest (R1)",
            "Generated split's samples match the workspace manifest (R2)",
            "Model trained on this graph (R3)", "Dataset record bound to this graph (R5)",
            "Data version bound to this graph"], (name, facts)
        below = None
        for row in facts["rows"]:
            k, v, shape, words = row["k"], row["v"], row["shape"], row["words"]
            at = (name, row, facts["list"])
            assert k[0] >= left - 0.5 and k[2] <= right + 0.5, ("a relation's name outside its list", at)
            assert v[0] >= left - 0.5 and v[2] <= right + 0.5, ("a state outside its list", at)
            with_its_key(row, left, at)
            # Each word of the state whole on one line; the shape on its first word's line, before it.
            assert [w["word"] for w in words] in (["Verified"], ["Not", "applicable"]), at
            for word in words:
                assert len(word["lines"]) == 1, ("a status word broken across lines", word, at)
            first = words[0]["lines"][0]
            assert min(shape[3], first[3]) - max(shape[1], first[1]) > 0, ("a shape off its word's line", at)
            assert shape[2] <= first[0] + 0.5, ("a shape after its word", at)
            if below is not None:
                assert k[1] >= below - 0.5, ("a row over the one before", at)
            below = max(k[3], v[3])


def test_the_tab_walk_goes_round_once_puts_back_what_it_left_and_says_what_it_could_not_measure(lr1d_seen):
    """The recheck of LR1 (R2-TAB-1): the real Tab walk ran after each stop's focus walk and left
    behind what changed the stops after it (a Gradio 6.30 select keeps its option list drawn when
    the real Tab leaves it, so the shared walk's later Fine-tune and Settings stops found a ⓘ "under"
    a list no stop of theirs had opened), and it ended after the stops counted plus 12 presses, so a
    control it reached alone was "never reached" in the shared walk. Now, on `_LR1D_PAGE_JS`' pages:

    - the walk presses Tab until the focus has gone round the page once (``cycled``), and a list the
      real Tab left drawn after its select is a finding of the stop where it happened (``left-open``,
      ``#cb-bad``'s, over the button under it), never one of a later stop; a select that closes its
      list on blur gives none (``#cb-good``);
    - it puts back what it left: no list is drawn after it, and a second walk of the same page gives
      the same verdict (the broken order dependence);
    - the walk's one Tab press before its focus walk lands on the page's first stop (``homeFrom``)
      whatever the stop before left as the browser's starting point (a control focused and blurred
      in the page's middle sends a plain Tab on to the control after it);
    - a control the page draws anew as the walk goes (a select's blur redraws a block, as Training's
      run view is redrawn when Tab passes its Dataset select) is the one drawn in its place, reached
      (``#rd-view``'s "Details ›"; it read "never reached"), and one dimmed by the walk's focus alone
      is said as that, never as "never reached" (``#rd-go``), and so is one the focus alone took away
      with none drawn in its place (``#rd-gone``: the recheck after LR1's second round, N-TAB-REMOVED,
      it was dropped, and said nothing);
    - a list that will not close again is said (``stuck``: the stops after it measured with it open,
      ``#cb-stuck``), never left to a silent wait;
    - a page whose focus never goes round within the walk's bound is not measured, and says so, never
      "never reached" (each last button adds another after it)."""
    from tests.fixtures.browser import ui_findings
    from tests.fixtures.review import GATE

    tw = lr1d_seen["tw"]
    first, second = tw["first"], tw["second"]
    assert first["cycled"] and first["unreached"] == [] and not first["stuck"], first
    assert len(first["leftOpen"]) == 1 and first["leftOpen"][0].startswith("#cb-bad's option list over 1 control"), first
    assert "#cb-under" in first["leftOpen"][0], first
    assert tw["afterFirst"] == [] and tw["afterSecond"] == [], tw
    keys = ("cycled", "reached", "unreached", "leftOpen", "stuck", "controls")
    assert {k: second[k] for k in keys} == {k: first[k] for k in keys}, (first, second)
    assert tw["noHome"] == "tw-after" and tw["home"] == "#tw-first" and tw["spans"] == 0, tw
    redrawn = lr1d_seen["rd"]
    assert redrawn["cycled"] and redrawn["unreached"] == [] and not redrawn["more"], redrawn
    assert redrawn["changed"] == ['#rd-go "Go" dimmed', '#rd-gone "Gone" removed'], redrawn
    stuck = lr1d_seen["st"]
    assert [x for x in stuck["leftOpen"] if x.startswith("#cb-stuck")] and stuck["stuck"] == ["#cb-stuck's option list"], stuck
    grow = lr1d_seen["gr"]
    assert grow["cycled"] is False and grow["unreached"] == [] and grow["pressed"] == grow["cap"], grow

    def stop(tab):
        return {"size": "900x600", "page": "y", "check": {"overX": 0, "regions": [], "fields": [], "labels": [],
                                                          "stage": None, "choices": [],
                                                          "type": {"pairs": {}, "upper": [], "small": []}},
                "focus": {"n": 1, "covered": [], "cues": [], "measured": True, "tab": tab}}

    found = {(f["rule"], f["class"], f["text"]) for f in ui_findings([stop(first), stop(stuck), stop(grow), stop(redrawn)])}
    assert [t for r, c, t in found if r == "left-open" and c == GATE and t.startswith("#cb-bad's")], found
    assert [t for r, c, t in found if r == "tab-reach" and c == GATE and "#cb-stuck" in t
            and "measured with it open" in t], found
    assert [t for r, c, t in found if r == "tab-reach" and t.startswith("not measured")], found
    for changed in ('#rd-go "Go" dimmed', '#rd-gone "Gone" removed'):
        assert [t for r, c, t in found if r == "tab-reach" and c == GATE and t.startswith(changed)
                and "moving the focus alone changed it" in t], (changed, found)
    assert not [t for r, c, t in found if "never reached" in t], found


def test_a_rule_asked_of_a_probe_the_stop_turned_off_is_an_error_never_a_pass():
    """The recheck of LR1 (R2-PROBE-1): a stop walked without its focus walk said ``measured: false``
    and nothing read it, so ``focus-covered``, ``focus-cue``, ``focus-sticky`` and ``tab-reach`` passed
    on every such stop; ``scroll-cue`` read the relations' cue on each side with no guard, and
    ``reflow-keeps`` a window's change the stop said not to measure. Each is now an error when asked
    of such a stop: the focus rules by `ui_findings` (a walk of such stops asks
    `UI_RULES_UNFOCUSED`, saying so), ``scroll-cue`` and ``reflow-keeps`` by `layout_findings`. A
    stop that measured them passes as before, and one with no change of window has no reflow to
    measure (nothing asked of it)."""
    from tests.fixtures.browser import FOCUS_RULES, UI_RULES_UNFOCUSED, layout_findings, ui_findings

    check = {"overX": 0, "regions": [], "fields": [], "labels": [], "stage": None, "choices": [],
             "type": {"pairs": {}, "upper": [], "small": ["13px Tiny"]}, "layout": {}}
    unfocused = {"size": "1850x960", "page": "x", "check": check,
                 "focus": {"n": 0, "covered": [], "cues": [], "measured": False}}
    for rule in FOCUS_RULES:
        with pytest.raises(ValueError, match="focus walk"):
            ui_findings([unfocused], rules=(rule,))
    with pytest.raises(ValueError):
        ui_findings([unfocused])
    assert [f["rule"] for f in ui_findings([unfocused], rules=UI_RULES_UNFOCUSED)] == ["text-floor"]
    focused = {**unfocused, "focus": {"n": 3, "covered": ["#b \"Go\" under #x"], "cues": [], "measured": True}}
    assert [f["rule"] for f in ui_findings([focused])] == ["focus-covered", "text-floor"]
    walked = {"size": "1850x960", "page": "x", "check": check, "relations": {}, "scroll": [], "toggles": []}
    with pytest.raises(ValueError, match="relations"):
        layout_findings([{**walked, "relations": None}], rules=("scroll-cue",))
    with pytest.raises(ValueError, match="reflow"):
        layout_findings([{**walked, "reflow": None}], rules=("reflow-keeps",))
    assert layout_findings([walked], rules=("scroll-cue", "reflow-keeps")) == []
    lost = {**walked, "reflow": {"from": "1280x720", "focus": "#f", "kept": False, "now": "nothing", "changed": []}}
    assert [f["rule"] for f in layout_findings([lost], rules=("reflow-keeps",))] == ["reflow-keeps"]


#: R-ARR's windows and what each takes (the owner's D11 of 2026-11-24, the spec's table): the
#: arrangement each takes; every one is drawn at its own size (LR2g).
_ARR_WINDOWS = (((1850, 960), "side"), ((1280, 720), "side"), ((1280, 640), "side"), ((1233, 640), "stack"),
                ((1100, 1050), "stack"), ((1050, 1100), "stack"), ((800, 600), "stack"))
#: What a window draws: the arrangement, the frame's size and how far the document scrolls each way.
_ARR_JS = r"""() => {
  const se = document.scrollingElement, app = document.querySelector('gradio-app').getBoundingClientRect();
  return { layout: document.documentElement.getAttribute('data-shep-layout'), frame: app.width,
           height: app.height, overX: se.scrollWidth - se.clientWidth, overY: se.scrollHeight - se.clientHeight };
}"""


def test_a_window_wider_than_tall_stacks_where_side_by_side_does_not_fit(tmp_path):
    """R-ARR (the owner's D11 of 2026-11-24, the user's relayed request): wider than tall only
    means "try side by side first". At ``4a29637`` a landscape window under the display floor's
    width (1100 x 1050) was raised to that floor before the fit decision, drawn side by side and
    scrolled 180 px sideways, where its portrait twin (1050 x 1100) stacked with no sideways
    scroll. Now a window wider than tall is side by side only at the display floor's width or
    more and where the page fits; else it takes the stacked arrangement at its own width, with
    no sideways scroll, a window under the old stacked floor's width (800 x 600) included: at the
    base it was drawn 864 px wide and scrolled sideways by what it lacked (LR-S O3, O5; LR2g).
    Height never changes the arrangement: 1280 x 640 is side by side, drawn at its own height
    with the page not scrolling (it was drawn 720 px tall, its document scrolling). Settings at
    first use."""
    from tests.fixtures.browser import node_with_playwright, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    stops = [{"size": list(size), "page": "settings", "check": False} for size, _ in _ARR_WINDOWS]
    seen = walk_state("first_use", tmp_path, stops, extra_js=_ARR_JS)
    for ((w, h), want), stop in zip(_ARR_WINDOWS, seen):
        got = stop["extra"]
        assert got["layout"] == want, (stop["size"], got)
        assert got["overX"] <= 0 and abs(got["frame"] - w) <= 1, (stop["size"], got)
        if want == "side":
            assert got["overY"] <= 0 and abs(got["height"] - h) <= 1, (stop["size"], got)


#: **What the header and the footer draw at a stop** (LR2g's regressions): each part of the header
#: (the brand, the area switch's tabs, Settings, the chips, the research pages' tabs and the stage
#: hint, or in the compact form (LR2i) its control and its stage) and the footer's box, with the
#: part's box and its words' ink (the text's own line boxes, words kept for a screen reader alone
#: left out; a chip's words clipped to their capped box, where its ellipsis ends them), and the
#: window's width.
_HEAD_JS = r"""() => {
  const drawn = (e) => !!e && e.getClientRects().length > 0 && getComputedStyle(e).visibility !== 'hidden';
  const box = (r) => [r.left, r.top, r.right, r.bottom].map((n) => Math.round(n * 10) / 10);
  // Words kept for a screen reader alone (a visually hidden box: absolute and clipped) draw no ink.
  const unseen = (el) => { for (let a = el; a; a = a.parentElement) { const s = getComputedStyle(a);
    if (s.position === 'absolute' && s.clip !== 'auto' && s.clip !== '') { return true; } } return false; };
  const ink = (e, clip) => {
    const rs = [], walk = document.createTreeWalker(e, NodeFilter.SHOW_TEXT);
    for (let t = walk.nextNode(); t; t = walk.nextNode()) {
      if (!t.data.trim() || unseen(t.parentElement) || !drawn(t.parentElement)) { continue; }
      const g = document.createRange(); g.selectNodeContents(t);
      rs.push(...[...g.getClientRects()].filter((r) => r.width > 0 && r.height > 0));
    }
    if (!rs.length) { return null; }
    let b = [Math.min(...rs.map((r) => r.left)), Math.min(...rs.map((r) => r.top)),
             Math.max(...rs.map((r) => r.right)), Math.max(...rs.map((r) => r.bottom))];
    if (clip) {
      const c = clip.getBoundingClientRect();
      b = [Math.max(b[0], c.left), Math.max(b[1], c.top), Math.min(b[2], c.right), Math.min(b[3], c.bottom)];
    }
    return box({ left: b[0], top: b[1], right: b[2], bottom: b[3] });
  };
  const parts = [];
  const add = (role, e, clip) => {
    if (drawn(e)) {
      parts.push({ role, words: (e.innerText || '').replace(/\s+/g, ' ').trim().slice(0, 40),
                   box: box(e.getBoundingClientRect()), ink: ink(e, clip) });
    }
  };
  add('brand', document.querySelector('#shep-brand .shep-brand'));
  document.querySelectorAll('#shep-nav > .tab-wrapper > .tab-container > button[role="tab"]').forEach((b) => add('area', b));
  document.querySelectorAll('#shep-nav > .tab-wrapper .right-tab-group > button[role="tab"]').forEach((b) => add('settings', b));
  document.querySelectorAll('#shep-chips .shep-chip').forEach((c) => {
    const words = c.querySelector('.shep-chip-text');
    add('chip', c, words && !unseen(words) && words.scrollWidth > words.clientWidth + 1 ? words : null);
  });
  document.querySelectorAll('#shep-research-nav > .tab-wrapper > .tab-container > button[role="tab"]').forEach((b) => add('tab', b));
  add('stage', document.querySelector('#shep-research-nav .shep-stage'));
  add('nav', document.getElementById('shep-cnav-btn'));
  add('stage', document.getElementById('shep-cnav-stage'));
  const footer = document.querySelector('.shep-rt');
  return { parts, window: [innerWidth, innerHeight],
           footer: drawn(footer) ? box(footer.getBoundingClientRect()) : null };
}"""


def _head_problems(seen):
    """What `_HEAD_JS` found wrong at each stop, one line each: a header part or the footer drawn
    past the window's left or right edge, a part's words standing out of its own box (a chip's
    clipped to its cap), and two parts drawn over each other (their boxes and words)."""
    out = []
    for stop in seen:
        facts, where = stop["extra"], f"{stop['size']} {stop['page']} [{stop.get('condition', 'baseline')}]"
        width = facts["window"][0]
        for part in facts["parts"] + ([{"role": "footer", "words": "", "box": facts["footer"], "ink": None}]
                                      if facts["footer"] else []):
            left, _top, right, _bottom = part["box"]
            if left < -1 or right > width + 1:
                out.append(f"{where}: {part['role']} {part['words']!r} drawn at {left}..{right} in a {width} px window")
        parts = facts["parts"]
        for part in parts:
            ink, b = part["ink"], part["box"]
            if ink and (ink[0] < b[0] - 1 or ink[1] < b[1] - 1 or ink[2] > b[2] + 1 or ink[3] > b[3] + 1):
                out.append(f"{where}: {part['role']} {part['words']!r}: its words {ink} stand out of its box {b}")
        for i, a in enumerate(parts):
            for b in parts[i + 1:]:
                for one in (a["box"], a["ink"]):
                    for two in (b["box"], b["ink"]):
                        if one and two and min(one[2], two[2]) - max(one[0], two[0]) > 1 \
                                and min(one[3], two[3]) - max(one[1], two[1]) > 1:
                            out.append(f"{where}: {a['role']} {a['words']!r} drawn over {b['role']} {b['words']!r}")
                            break
                    else:
                        continue
                    break
    return out


#: **What the shell cuts of a page** (the review of lane G, LR2G-CUT-1): a control, or a line of a
#: page's own words, that a box hiding its overflow cuts before any scroll region would reach it
#: (the gate's ``clipped``, read the same way: either axis, at any window), when that box is the
#: shell's: the app's frame (`#shep-shell` or a box around it; Gradio's own ``.gradio-container``
#: hides its overflow) or a shared panel (`style.SHELL_CSS`'s ``.shep-panel``). A page's own box
#: that cuts is the page's (the gate's ``clipped`` and ``in-view``, listed with the page's step).
_CUT_JS = r"""() => {
  const shell = document.getElementById('shep-shell');
  if (!shell) { return []; }
  const frame = new Set();
  for (let a = shell; a; a = a.parentElement) { frame.add(a); }
  const drawn = (e) => e.getClientRects().length > 0 && getComputedStyle(e).visibility !== 'hidden';
  const named = (e) => (e.id ? '#' + e.id : (e.closest('[id]') ? '#' + e.closest('[id]').id + ' ' : '')
    + e.tagName.toLowerCase() + (typeof e.className === 'string' && e.className.trim()
      ? '.' + e.className.trim().split(/\s+/).slice(0, 2).join('.') : ''));
  const control = 'input:not([type=hidden]), textarea, button, select, a[href], summary, [role=combobox]';
  const boxes = (e) => {
    if (e.matches(control)) { return [e.getBoundingClientRect()]; }
    const rects = [];
    for (const n of e.childNodes) {
      if (n.nodeType !== 3 || !n.textContent.trim()) { continue; }
      const g = document.createRange(); g.selectNodeContents(n);
      rects.push(...[...g.getClientRects()].filter((r) => r.width > 0 && r.height > 0));
    }
    return rects;
  };
  // What a closed <details> holds is not drawn (only its summary is), whatever boxes it reports.
  const folded = (e) => {
    for (let d = e.closest('details'); d; d = d.parentElement && d.parentElement.closest('details')) {
      const summary = d.querySelector(':scope > summary');
      if (!d.open && !(summary && summary.contains(e))) { return true; }
    }
    return false;
  };
  const out = [];
  for (const e of shell.querySelectorAll('*')) {
    if (!drawn(e) || e.closest('#shep-help-texts, [hidden], .shep-vh, .sr-only') || folded(e)) { continue; }
    for (const r of boxes(e)) {
      if (r.width <= 2 || r.height <= 2) { continue; }
      let cut = null;
      for (let a = e.parentElement; a && a !== document.documentElement; a = a.parentElement) {
        const s = getComputedStyle(a);
        if (s.display === 'contents') { continue; }
        if (s.position === 'fixed' || /(auto|scroll)/.test(s.overflowX + ' ' + s.overflowY)) { break; }
        const q = a.getBoundingClientRect();
        const byX = /(hidden|clip)/.test(s.overflowX) ? Math.max(q.left - r.left, r.right - q.right) : 0;
        const byY = /(hidden|clip)/.test(s.overflowY) ? Math.max(q.top - r.top, r.bottom - q.bottom) : 0;
        if (byX > 1 || byY > 1) { cut = [a, byX > 1 ? Math.round(byX) + ' px sideways' : Math.round(byY) + ' px at its foot']; break; }
      }
      if (cut && (frame.has(cut[0]) || cut[0].matches('.shep-panel'))) {
        out.push(`${named(e)} "${(e.innerText || e.value || '').trim().replace(/\s+/g, ' ').slice(0, 30)}" cut ${cut[1]} `
                 + `by ${named(cut[0])}${frame.has(cut[0]) ? ' (the frame)' : ' (a shared panel)'}`);
        break;
      }
      if (cut) { break; }
    }
  }
  return out;
}"""
#: Both measures at a reflow stop: the header and footer (`_HEAD_JS`) and what the shell cuts (`_CUT_JS`).
_REFLOW_JS = "() => Object.assign((" + _HEAD_JS + ")(), { cut: (" + _CUT_JS + ")() })"


def _shell_cuts(seen):
    """What `_CUT_JS` found at each stop, one line each."""
    return [f"{stop['size']} {stop['page']} [{stop.get('condition', 'baseline')}]: {line}"
            for stop in seen for line in stop["extra"]["cut"]]


def _frame_problems(seen):
    """The walk's ``floor`` lines that are the shell's: the frame larger than its window, the
    document scrolling side by side, a fixed or sticky box over half the window. The document's
    sideways scroll is the shell's only while the frame is wider than the window; with the frame
    at the window's width it is a page's content past it, which that scroll reaches (the gate's
    ``page-sideways``, the page's step: LR2G-CUT-1)."""
    from tests.fixtures.browser import layout_problems

    lines = []
    for stop in seen:
        facts = stop["check"]["floor"]
        wider = facts["frame"][0] > facts["window"][0] + 1
        lines += [line for line in layout_problems([stop], rules=("floor",))
                  if wider or "the document scrolls sideways" not in line]
    return lines


#: LR2g's conditions and the windows each stands for (`conditions.stops`: the viewport is the
#: window divided by the zoom): the short side-by-side windows 1280 x 640 and 1280 x 540 after the
#: owner's (a reflow from one to the next; 540 the review of lane G's LR2G-A11Y-1), page zoom 200 %
#: of the owner's window and of the display floor (925 x 480, 640 x 360), and 400 % (462 x 240,
#: then the 320 x 180 reflow).
_SHELL_CONDITIONS = (("baseline", ((1850, 960), (1280, 640), (1280, 540))),
                     ("zoom-200", ((1850, 960), (1280, 720))), ("reflow-320", ((1850, 960), (1280, 720))))


def test_the_shell_reflows_at_320_and_draws_a_short_window_at_its_own_height(tmp_path):
    """**No minimum size draws a page larger than its window, and the shell cuts nothing of a
    page** (LR2g; LR-S O3, O5; LR1's roots R1 and P2; the review of lane G, LR2G-CUT-1 and
    LR2G-GATE-1). Every page at first use, in a real browser, under `_SHELL_CONDITIONS` (each
    produced as its stop names it, `conditions.condition_problems`): the frame is the window's own
    size (`_frame_problems`, the walk's ``floor``: no wider than the window, side by side no taller
    and the document still; nothing fixed or sticky over half the window), no region scrolls
    inside another, the page included (``region-nested``); nothing of a page lies past the window
    cut by the frame or a shared panel where no scroll reaches it (`_shell_cuts`); the header and
    the footer reflow: every part inside the window, none over another, each one's words in its box
    (`_head_problems`); and the reflow from one window to the next keeps what was entered and the
    focus (``reflow-keeps``). At ``f660010`` the 1280 x 640 window was drawn 720 px tall with its
    document scrolling 80 px around every page's regions (R1), and every window under 864 CSS px
    was drawn 864 px wide and scrolled sideways (P2: 544 px at 320 x 180, 224 px at 640 x 360).
    At ``80b0f7d`` (the floor gone) Gradio's ``.gradio-container`` and the shared panel hid what a
    page that has not moved still draws wider than the window: Training's Run name, Models' Export
    and Clear, Datasets' "Settings › Data locations", cut and out of reach.

    **The gate's rules on the pages' own content** are asked at the same stops and listed, by root
    and step, in LR1_FINDINGS ("The LR2g lane, the review's fixes"), never this item's: a page
    whose content still needs more width than the window scrolls the document sideways around it
    (``page-sideways``), and a page's own box that cuts, a box squeezed or two drawn over each
    other (``in-view``, ``clipped``, ``narrow-box``, ``overlap``) go with the page's move (LR3,
    LR4). They are printed with the test's output."""
    from tests.fixtures import conditions as cf
    from tests.fixtures.browser import UI_PAGES, layout_problems, node_with_playwright, ui_findings, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    seen = []
    for name, windows in _SHELL_CONDITIONS:
        cond = cf.BY_NAME[name]
        stops = [stop for page in UI_PAGES
                 for stop in cf.stops(cond, page, windows=windows, focus=False, relations=False, toggles=False)]
        seen += walk_state("first_use", tmp_path / name, stops, condition=cf.walk_options(cond),
                           footer=cond.footer, extra_js=_REFLOW_JS)
    assert len(seen) == 7 * len(UI_PAGES)
    assert cf.condition_problems(seen) == []
    assert {s["size"] for s in seen} == {"1850x960", "1280x640", "1280x540", "925x480", "640x360", "462x240",
                                         "320x180"}
    found = [f["line"] for f in ui_findings(seen, rules=("region-nested",))]
    found += layout_problems(seen, rules=("reflow-keeps",)) + _frame_problems(seen) + _shell_cuts(seen)
    found += _head_problems(seen)
    assert found == [], "\n".join(found)
    short = [s for s in seen if s["size"] in ("1280x640", "1280x540")]
    assert all(s["check"]["floor"]["layout"] == "side" for s in short), [s["check"]["floor"] for s in short]
    pages = [f["line"] for f in ui_findings(seen, rules=("page-sideways",))]
    pages += layout_problems(seen, rules=("in-view", "clipped", "narrow-box", "overlap"))
    print(f"The pages' own lines at these stops ({len(pages)}; their steps: LR1_FINDINGS):", *pages, sep="\n")


def test_the_header_holds_its_words_at_the_browsers_doubled_text_size(tmp_path):
    """**The header at the browser's 32 px default text** (LR2g; LR2h's "what breaks at 32 px",
    every page's header; LR1's root O1). At ``f660010`` the brand's reserved width was px
    (``style.BRAND_WIDTH``, 156 px), so "SHEPHERD-Advanced" ran under the area switch's first tab,
    and the area switch, Settings and the research pages' tabs kept boxes in px (36, 34 and 32 px)
    their words stood out of. Under Chromium's own default-font-size setting (`conditions`'
    ``text-200``) at the owner's window and the display floor, on a research page and Diagnosis:
    no header part drawn over another and none past the window's edge, and each one's words in its
    own box (`_head_problems`); the sizes follow the text (the brand's measured width, the boxes'
    ``min-height`` at the compact line height), never a new px figure."""
    from tests.fixtures import conditions as cf
    from tests.fixtures.browser import node_with_playwright, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    cond = cf.BY_NAME["text-200"]
    stops = [stop for page in ("training", "clinical")
             for stop in cf.stops(cond, page, focus=False, relations=False, toggles=False)]
    seen = walk_state("first_use", tmp_path, stops, condition=cf.walk_options(cond), extra_js=_HEAD_JS)
    assert cf.condition_problems(seen) == []
    assert [s["size"] for s in seen] == ["1850x960", "1280x720"] * 2
    assert {p["role"] for s in seen for p in s["extra"]["parts"]} >= {"brand", "area", "settings", "chip", "tab"}
    found = _head_problems(seen)
    assert found == [], "\n".join(found)


#: **A select's list after the real Tab** (G1): a start stop focused, then Tab pressed onto each
#: select and off the last onto a button; at each step where the focus is, what each select holds
#: and which option lists are drawn; then a pick by the pointer (the list drawn while its select
#: has the focus, an option clicked).
_TAB_OFF_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
(async () => {
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 1000, height: 700 } });
  await page.goto(process.argv[2], { waitUntil: 'networkidle' });
  await page.waitForSelector('#dd_a input', { timeout: 60000 });
  const read = () => page.evaluate(() => {
    const act = document.activeElement, block = act && act.closest('[id]');
    return { active: block ? block.id : act.tagName,
             values: [...document.querySelectorAll('input[role="combobox"]')].map((i) => i.value),
             drawn: [...document.querySelectorAll('ul.option-list')]
               .filter((u) => u.getClientRects().length > 0).map((u) => u.closest('.block[id]').id),
             expanded: Object.fromEntries([...document.querySelectorAll('input[role="combobox"]')]
               .map((i) => [i.closest('.block[id]').id, i.getAttribute('aria-expanded')])) };
  });
  const out = {};
  await page.evaluate(() => { const s = document.createElement('span'); s.tabIndex = 0; s.id = 'start';
                              document.body.prepend(s); s.focus(); });
  for (const at of ['onA', 'onB', 'off']) { await page.keyboard.press('Tab'); await page.waitForTimeout(500); out[at] = await read(); }
  // Shift+Tab back onto the second select (its list Gradio still holds), then Tab off again.
  await page.keyboard.press('Shift+Tab'); await page.waitForTimeout(500); out.backOnB = await read();
  await page.keyboard.press('Tab'); await page.waitForTimeout(500); out.offAgain = await read();
  // The pointer's pick, once the Tab states are read: a list left drawn over the option takes the
  // click (f660010: dd_b's list over dd_a's), which is said, not thrown, so those states are judged.
  try {
    await page.click('#dd_a input', { timeout: 5000 }); await page.waitForTimeout(400); out.clicked = await read();
    await page.click('#dd_a ul.option-list li:has-text("three")', { timeout: 5000 });
    await page.waitForTimeout(1000); out.picked = await read();
  } catch (e) { out.pointer = String(e.message || e).split('\n')[0]; }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_selects_list_is_drawn_only_while_the_focus_is_in_its_select(tmp_path):
    """G1 (LR2g; LR1's root G1, the recheck's ``left-open``): Gradio 6.30's Dropdown opens its
    option list when the real Tab focuses it and draws it on after Tab has left (its key handler
    opens it again a tick after the blur closed it), over what lies under it, until the select is
    focused and left again: reproduced in a bare Gradio app. With the shell's style sheet
    (`style.SHELL_CSS`) the list is drawn only while the focus is in its select: after Tab leaves
    no list is drawn, the focus is where Tab put it, no value changed and no change or select
    event was sent; the pointer's pick still works (the list drawn while its select has the
    focus, one change and one select). Fails at ``f660010`` on its Tab states, judged one by one
    before the pointer's pick (the review of lane G, LR2G-PROOF-1): Tab onto the second select
    leaves the first one's list drawn, and both are drawn on the button. **What the box says**
    (LR2G-A11Y-1; the planner of 2026-12-08): Gradio keeps ``aria-expanded="true"`` on a box whose
    list the style sheet no longer draws; with the shell's `SELECT_EXPANDED_HEAD` a box says
    expanded exactly while its list is drawn, back on the select and off it again (fails without
    that script: both boxes say "true" on the button)."""
    from src.webui.shell import SELECT_EXPANDED_HEAD
    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    events = []
    with gr.Blocks() as demo:
        a = gr.Dropdown(["one", "two", "three"], value="one", label="First", elem_id="dd_a", interactive=True)
        b = gr.Dropdown(["red", "green"], value="red", label="Second", elem_id="dd_b", interactive=True)
        gr.Button("After", elem_id="after")
        for name, select in (("a", a), ("b", b)):
            select.change(lambda v, n=name: events.append((n, "change", v)), select, None)
            select.select(lambda v, n=name: events.append((n, "select", v)), select, None)
    with served(demo, head=f"<style>{SHELL_CSS}</style>{SELECT_EXPANDED_HEAD}") as base:
        seen = run_node(_TAB_OFF_JS, tmp_path, base[:-len("gradio_api")])
    expanded = {at: seen[at].pop("expanded") for at in ("onA", "onB", "off", "backOnB", "offAgain")}
    assert seen["onA"] == {"active": "dd_a", "values": ["one", "red"], "drawn": ["dd_a"]}, seen
    assert seen["onB"] == {"active": "dd_b", "values": ["one", "red"], "drawn": ["dd_b"]}, seen
    assert seen["off"] == {"active": "after", "values": ["one", "red"], "drawn": []}, seen
    assert seen["backOnB"]["active"] == "dd_b" and seen["offAgain"]["drawn"] == [], seen
    for at, says in expanded.items():
        drawn = seen[at]["drawn"]
        assert says == {box: ("true" if box in drawn else "false") for box in ("dd_a", "dd_b")}, (at, says, drawn)
    assert "pointer" not in seen, seen
    assert seen["clicked"]["drawn"] == ["dd_a"] and seen["picked"]["values"] == ["three", "red"], seen
    assert sorted(events) == [("a", "change", "three"), ("a", "select", "three")], events


def test_the_real_tab_leaves_no_list_drawn_on_a_page_with_a_select(tmp_path):
    """G1 in the dashboard (LR2g): the gate's ``left-open`` (the real Tab walked round the page from
    its start, `TAB_WALK_JS`) on Fine-tune (its Run and Checkpoint selects) and Training (its
    Dataset select) at first use, at the owner's window. At ``f660010`` every select the Tab passed
    left its list drawn over what lies under it (Fine-tune's Run list over the Checkpoint ⓘ,
    Training's Dataset list over its Copy)."""
    from tests.fixtures.browser import node_with_playwright, ui_findings, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    stops = [{"size": [1850, 960], "page": page, "relations": False, "toggles": False}
             for page in ("finetune", "training")]
    seen = walk_state("first_use", tmp_path, stops)
    assert all(s["focus"]["measured"] and s["focus"]["tab"].get("cycled") for s in seen), \
        [s["focus"].get("tab") for s in seen]
    found = [f["line"] for f in ui_findings(seen, rules=("left-open",))]
    assert found == [], "\n".join(found)


@pytest.mark.parametrize("state", ["first_use", "empty", "configured", "read_only"])
def test_every_page_of_every_state_has_no_layout_finding(state, request):
    """**The layout rules held at zero** (the sweep's integration, its decision 4; no allow-list):
    every page as an operator sees it, at every layout size (`browser.LAYOUT_SIZES`: the owner's
    window, the owner's Firefox width, a laptop, the display floor, a large screen and one window
    below the floor, then the owner's again), at first use (no workspaces folder, no results registry: the owner's six
    screenshots), with an empty workspaces folder and registry, and configured (the demo
    workspace, a child served), and its drawers open as a reader first sees them (the Diagnosis
    Load drawer in every state; Training's Continue drawer and, since the Datasets round,
    Datasets' Evaluation data view and its import form configured), has none of the layout rules' findings (`browser.layout_problems`: beside,
    narrow-box, overlap, orphan, centred, split-group, edge, clipped, empty-region,
    help-on-page, notice-repeat, tab-groups, and since L7 scroll-cue, wrap-end,
    disabled-reason, token-break, sep-end, chain-break, row-top, row-height, and with the display
    floor in-view and sideways-scroll at every window at or above it and ``floor``). Since the
    sweep's L7 check (C5), the configured service as a read-only viewer sees it too, every
    page at every layout size (`ui_walk_read_only`). One service a state, one browser a walk.
    **Since LR1a only the gate's rules are held at zero** (the skill's §12): the visual-review
    rules' findings (beside, orphan, centred, split-group, edge, wrap-end, row-top,
    row-control-top, row-height, tab-lines, edge-heading, notice-repeat, reason-repeat, sep-end)
    are written to the walk's review report with each stop's screenshot (`review.walk_review`),
    never failing; ``floor``'s branch below the floor is retired (LR2g replaces it)."""
    from tests.fixtures.browser import layout_problems

    seen = request.getfixturevalue({"first_use": "ui_walk_first_use", "empty": "ui_walk_empty",
                                    "configured": "ui_walk_configured",
                                    "read_only": "ui_walk_read_only"}[state])
    # What was measured, so that none means something: every page at every size, every drawer,
    # and (configured) the Load drawer with a row chosen at each of its sizes.
    assert _walk_coverage(seen, state) == []
    assert layout_problems(seen) == []


#: The L8 close (CK8-2): Diagnosis' Options title, its scroll region's edge, and whether the title
#: shows above that edge by a quarter of its height, and each of its controls (Top-K's value line,
#: Explanations' box) by half of its height.
_OPTIONS_EDGE_JS = r"""() => {
  const title = document.querySelector('#shep-dx-options-label .shep-dx-opt');
  if (!title || !title.getClientRects().length) { return null; }
  let g = title.parentElement;
  while (g && g !== document.body && !(/(auto|scroll)/.test(getComputedStyle(g).overflowY)
         && g.scrollHeight > g.clientHeight + 1)) { g = g.parentElement; }
  if (!g || g === document.body) { return { region: null }; }
  const r = g.getBoundingClientRect(), edge = r.top + g.clientTop + g.clientHeight;
  const range = document.createRange(); range.selectNodeContents(title);
  const t = [...range.getClientRects()].filter((q) => q.width > 0).pop();
  const shown = (q) => q.top < edge - Math.max(1, q.height / 4), seen = (q) => q.top < edge - Math.max(1, q.height / 2);
  const line = (c) => {
    const q = c.getBoundingClientRect();
    if (c.type !== 'number' && c.type !== 'text') { return q; }
    const s = getComputedStyle(c), a = parseFloat(s.paddingTop) + parseFloat(s.borderTopWidth);
    const b = parseFloat(s.paddingBottom) + parseFloat(s.borderBottomWidth);
    return { top: q.top + a, height: q.height - a - b };
  };
  const controls = ['#dx_top_k input', '#dx_explanations input'].map((sel) => document.querySelector(sel))
    .filter((c) => c && c.getClientRects().length && c.getBoundingClientRect().width > 0);
  const masked = getComputedStyle(g).maskImage !== 'none';
  const fade = masked ? (parseFloat(g.style.getPropertyValue('--shep-more-fade')) || 28) : 0;
  return { region: g.id || g.className, edge, fade, top: g.scrollTop, title: [t.top, t.bottom], titleShown: shown(t),
           controls: controls.map((c) => { const q = c.getBoundingClientRect();
             return { id: c.closest('[id]').id, shown: seen(line(c)), box: [q.top, q.bottom] }; }) };
}"""


def test_diagnosis_options_controls_are_never_cut_or_faded_at_their_columns_edge(tmp_path):
    """**Diagnosis' Options at its column's edge** (the L8 close, CK8-2: at first use at 1366 x 768
    the Patient phenotypes column ended at its Options title, Top-K's box cut by the edge under the
    fade). Since checkpoint A's question 10, (b), 2026-12-09 (D4 withdrawn for titles) the Options
    title may stand alone at the edge, its controls under it; what stays is LR-S2 §3's: at its top
    state the column's fade covers none of Options' controls (each box out of the fade's reach, or
    wholly under the edge). At first use at 1366 x 768, 1280 x 720 and 1280 x 640."""
    from tests.fixtures.browser import layout_stops, node_with_playwright, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    sizes = ((1366, 768), (1280, 720), (1280, 640))
    seen = walk_state("first_use", tmp_path, layout_stops(("clinical",), sizes), extra_js=_OPTIONS_EDGE_JS)
    got = {stop["size"]: stop["extra"] for stop in seen}
    assert got["1366x768"] and got["1366x768"]["region"], got            # the column scrolls there
    for size, at in got.items():
        if not at or not at["region"] or not at["controls"]:
            continue
        assert at["top"] <= 1, (size, at)
        for c in at["controls"]:
            top, bottom = c["box"]
            # No part of the control lies in the fade (where one is drawn).
            assert not at["fade"] or bottom <= at["edge"] - at["fade"] + 0.5 or top >= at["edge"] - 0.5, (size, c, at)


#: UI-SW-ER2 (the external review of ffb1483): Diagnosis' fields region (``#shep-dx-fields``) as
#: its room changes, with controlled facts rather than this host's own: the footer drawn as the
#: product draws an environment warning since LR2e, one line of `renderers.marked_line('warn', …)`
#: closed by its "Details ›" as `app._runtime_footer` closes its last line (rows: at least the
#: Versions; R-INT1-4) (``__WARN_LEAD__``, the mark in a column of its own) in place of whatever lines this host's
#: runtime reports (a host with no issue draws its quiet line, no mark), its words read through
#: the footer box (``.shep-rt``: the rows its words are drawn on, the mark aside), the warning
#: stood in on one line and then on two (the product's own sentences, as many as make that many
#: lines), and for each the footer drawn taller in 3 px steps (a stand-in padding, so
#: the region's edge sweeps up across its Patient ID field wherever this host's fonts put it),
#: the shell's pass run after each change. At each step, at the region's top: its edge, its cut
#: (`data-shep-more-cut`) and the edge it would have uncut, the walk's own ``edge-heading`` and
#: ``scroll-cue`` findings for it, any field's box or control's whose top lies in the gap under
#: the last line shown while it ends under the edge (with the edge cue drawn: no fade over it),
#: and Patient ID's label and input. Where Patient ID's input lies under the edge, the input is
#: then focused as a keyboard would: the region scrolls it whole into its view, uncovered, the
#: caret drawn, and gives its cut back (H01): taller by exactly its cut, the block after it
#: (``#shep-dx-sticky``) where it was. Everything stood in is put back after.
def _FOOTER_LAST_LINE(marked_line) -> str:  # noqa: N802 - a constant's shape, built late
    """The footer's last line as `app._runtime_footer` draws it (R-INT1-4): a warning line
    closed by its "Details ›", whose rows hold at least the Versions; its words empty, for a
    sweep to fill."""
    return marked_line("warn", "", rows=[("Versions", "Python 3.12 · torch 2.9 · Gradio 5")])


_DX_FIELDS_SWEEP_JS = r"""async () => {
  const region = document.getElementById('shep-dx-fields'), foot = document.querySelector('.shep-rt');
  const label = document.getElementById('shep-lbl-dx_patient_id');
  const input = document.querySelector('#dx_patient_id input, #dx_patient_id textarea');
  const next = region && region.nextElementSibling;
  if (!region || !foot || !foot.firstElementChild || !label || !input || !next) { return null; }
  // The footer's lines, this host's own, swapped for one warning line the product draws
  // (`marked_line`); put back after.
  const keptFoot = foot.innerHTML;
  foot.innerHTML = __WARN_LEAD__;
  const words = foot.querySelector('.shep-nb-text');
  // The sentences go in the words' own text, before the line's "Details ›", as the product draws them.
  const said = words.firstChild && words.firstChild.nodeType === Node.TEXT_NODE ? words.firstChild
    : words.insertBefore(document.createTextNode(''), words.firstChild);
  const frames = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  const pass = async () => { window.ShepShell.layOut(); await frames(); await frames(); };
  const SAID = ['No CUDA device visible: GPU training is unavailable.', 'torch is built for CUDA 13.0.',
    'Check the driver and CUDA libraries.', 'The GPU vector backend cannot be constructed: cuVS is installed but',
    'cupy is missing (Voyager on the CPU is unaffected).', 'The CPU vector-index backend is unavailable:',
    'Voyager is not importable.'];
  // The footer's lines, read through its box: the rows its words are drawn on (the mark, hidden
  // from a reader in a column of its own, aside).
  const lines = () => {
    const tops = new Set(), walker = document.createTreeWalker(foot, NodeFilter.SHOW_TEXT), range = document.createRange();
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      if (!n.data.trim() || n.parentElement.closest('[aria-hidden="true"]')) { continue; }
      range.selectNodeContents(n);
      [...range.getClientRects()].filter((q) => q.width > 0).forEach((q) => tops.add(Math.round(q.top)));
    }
    return tops.size;
  };
  const drawn = (e) => e.getClientRects().length > 0
    && (!e.checkVisibility || e.checkVisibility({ opacityProperty: true, visibilityProperty: true }));
  const name = (e) => '#' + (e.id || (e.closest('[id]') || { id: '?' }).id);
  // The bottom of the lowest line drawn in the region shown above `edge` (half of it or more above).
  const floorOf = (top, edge) => {
    let low = top;
    const take = (q) => { if (q.width >= 1 && q.height >= 1 && q.bottom > top
                                && q.top <= edge - Math.max(1, q.height / 2)) { low = Math.max(low, q.bottom); } };
    const walker = document.createTreeWalker(region, NodeFilter.SHOW_TEXT), range = document.createRange();
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const p = n.parentElement;
      if (!p || !n.data.trim() || !drawn(p) || p.closest('.sr-only, .shep-vh, [hidden], ul.option-list')) { continue; }
      range.selectNodeContents(n);
      [...range.getClientRects()].forEach(take);
    }
    for (const f of region.querySelectorAll('input:not([type=hidden]):not([type=checkbox]):not([type=radio]), textarea, select')) {
      if (!(f.value || f.placeholder) || !drawn(f)) { continue; }
      const r = f.getBoundingClientRect(), s = getComputedStyle(f);
      const above = parseFloat(s.paddingTop) + parseFloat(s.borderTopWidth), below = parseFloat(s.paddingBottom) + parseFloat(s.borderBottomWidth);
      take({ top: r.top + above, bottom: r.bottom - below, width: r.width, height: r.height - above - below });
    }
    return low;
  };
  const box = (e) => { const r = e.getBoundingClientRect(); return [r.top, r.bottom]; };
  const out = { lines: [], foot: [], steps: [] };
  for (const want of [1, 2]) {
    let k = 1;
    said.data = SAID.slice(0, k).join(' ') + ' ';
    while (lines() < want && k < SAID.length) { k += 1; said.data = SAID.slice(0, k).join(' ') + ' '; }
    out.lines.push(lines());
    // The footer's height at this step of the warning, before the sweep's padding: the steps are
    // geometry, never a count of lines (LR-S2's test rule).
    foot.style.removeProperty('padding-bottom');
    out.foot.push(foot.getBoundingClientRect().height);
    for (let room = 0; room <= 72; room += 3) {
      foot.style.setProperty('padding-bottom', room + 'px');
      region.scrollTop = 0;
      await pass();
      const r = region.getBoundingClientRect(), top = r.top + region.clientTop, edge = top + region.clientHeight;
      const cut = parseFloat(region.getAttribute('data-shep-more-cut')) || 0;
      const look = window.__shepLook.check().layout, mine = (f) => f.startsWith('#shep-dx-fields ');
      const step = { lines: out.lines[out.lines.length - 1], room, edge, whole: edge + cut, cut,
                     more: region.scrollHeight - region.clientHeight > 1, fade: getComputedStyle(region).maskImage !== 'none',
                     head: look.fadeCover.filter(mine), cue: look.cue.filter(mine), gap: [],
                     label: box(label), input: box(input) };
      if (region.hasAttribute('data-shep-more-edge')) {
        const floor = floorOf(top, edge);
        for (const b of region.querySelectorAll('.block, input:not([type=hidden]), textarea, select, button')) {
          const [bt, bb] = drawn(b) ? box(b) : [0, 0];
          if (bt >= floor - 0.5 && bt < edge - 0.5 && bb > edge + 0.5) { step.gap.push(`${name(b)} ${Math.round(edge - bt)} px over the edge`); }
        }
      }
      if (step.input[0] >= edge - 0.5) {
        const height = region.clientHeight, below = next.getBoundingClientRect().top;
        input.focus();
        await frames();
        const q = input.getBoundingClientRect(), rr = region.getBoundingClientRect(), t = rr.top + region.clientTop;
        const hit = document.elementFromPoint((q.left + q.right) / 2, (q.top + q.bottom) / 2);
        step.focused = { scrolled: region.scrollTop, whole: q.top >= t - 0.5 && q.bottom <= t + region.clientHeight + 0.5,
                         grown: region.clientHeight - height, cut: region.getAttribute('data-shep-more-cut'),
                         nextMoved: next.getBoundingClientRect().top - below,
                         hit: !!hit && (hit === input || input.contains(hit)),
                         active: document.activeElement === input, caret: getComputedStyle(input).caretColor !== 'transparent' };
        input.blur();
      }
      out.steps.push(step);
    }
  }
  foot.style.removeProperty('padding-bottom');
  foot.innerHTML = keptFoot;
  region.scrollTop = 0;
  await pass();
  return out;
}"""


def test_diagnosis_fields_leave_no_box_cut_or_faded_at_their_edge_as_their_room_changes(tmp_path):
    """**UI-SW-ER2** (P3, the external review of ffb1483), as checkpoint A's question 10, (b),
    2026-12-09 leaves it: at first use at the display floor (1280 x 720), the footer's environment
    warning on two lines, Diagnosis' fields region's edge sweeps across its "Patient ID (optional)"
    field. A box that starts in the gap under the last line shown goes under the edge whole (its
    ground would hide the edge cue), its label left standing over the edge where it shows (until
    9106553 the label went under with it, a lone title: D4, withdrawn for titles).

    Controlled facts (`_DX_FIELDS_SWEEP_JS`): the footer drawn on every host as the product draws
    a warning since LR2e, one `renderers.marked_line('warn', …)` line closed by its "Details ›"
    (`_FOOTER_LAST_LINE`, as `app._runtime_footer` closes its last line) in place of the host's own,
    its lines read through the footer box, the warning stood in at two steps (the second footer
    taller than the first: its height, never its count of lines, LR-S2's test rule, 2026-12-08), and
    for each the footer drawn taller in 3 px steps, so the edge sweeps across the Patient ID field
    (the steps must cross it: the edge it would have uncut inside the field at some step). At every
    step, the Load drawer shut and open: the walk finds no ``fade-cover`` (a fade over a control or
    a field's label or note at the region's top) or ``scroll-cue`` finding for the region, no box's
    top is left over the edge in the gap, and where Patient ID's input lies under the edge,
    focusing it scrolls the region until it is whole in view, uncovered, the caret drawn. Since H01
    (the owner's direction of 2026-11-28) the region, scrolled by that focus, gives its cut back:
    taller by exactly the cut it had at its top, the block under it unmoved."""
    from tests.fixtures.browser import node_with_playwright, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    stops = [{"size": [1280, 720], "page": "clinical", "check": False},
             {"size": [1280, 720], "page": "clinical", "check": False, "open": _LOAD_DRAWER}]
    from src.webui.components.renderers import marked_line

    sweep = _DX_FIELDS_SWEEP_JS.replace("__WARN_LEAD__", json.dumps(_FOOTER_LAST_LINE(marked_line)))
    seen = walk_state("first_use", tmp_path, stops, extra_js=sweep)
    for stop in seen:
        got, where = stop["extra"], stop.get("open", "shut")
        # The warning's second step draws a taller footer than its first (its height, never its
        # count of lines, LR-S2's test rule): the sweep steps the room the region is left.
        assert got and got["foot"][1] > got["foot"][0], (where, got["foot"])
        steps = got["steps"]
        # The sweep crossed the field: the edge it would have uncut fell inside Patient ID.
        assert any(s["label"][0] < s["whole"] < s["input"][1] for s in steps), (where, steps)
        for s in steps:
            at = (where, s["lines"], s["room"], s)
            assert s["head"] == [] and s["cue"] == [] and s["gap"] == [], at
            if "focused" in s:
                f = s["focused"]
                assert f["scrolled"] > 0 and f["whole"] and f["hit"], at
                assert f["active"] and f["caret"], at
                # Scrolled by the focus, the region gave its cut back (H01): taller by exactly the cut
                # it had at its top, the block under it unmoved.
                assert f["cut"] is None and f["grown"] == s["cut"] and f["nextMoved"] == 0, at



#: **The scroll cue on the real app** (`test_real_regions_keep_their_cue_on_their_edge_and_give_a_cut_back_as_they_scroll`;
#: LR-S2 §3, LR2j): each of the shown page's scroll regions in turn (Diagnosis' fields,
#: ``#shep-dx-fields``; Runtime settings' body, ``#shep-settings-bd``, and Data locations' body,
#: ``#shep-dl-bd``), at its top, scrolled by a script, back at its top, scrolled by the focus moving
#: to a control under its edge, and scrolled to its end (the cut's attribute counted over 20
#: frames after). On every page the footer's environment warning is stood in, in two steps (its
#: first sentence, then as many as make it taller), as `_DX_FIELDS_SWEEP_JS` does (the footer's
#: lines replaced by one warning line the product draws since LR2e, `renderers.marked_line('warn',
#: …)` closed by its "Details ›", `_FOOTER_LAST_LINE`, ``__WARN_LEAD__``, with its own sentences
#: before that Details), each region read under each, the footer's height recorded at each step,
#: and the footer put back after:
#: whether a region's edge falls in a gap, and how wide, follows from the room the footer leaves
#: it, which on a host's own warning is the host's (the external recheck of `da30bd0`, UI-H01-R1).
#: At each step: the cut, the cue the region draws (more below, its fade's length, the edge cue,
#: its mask and inset shadow), the layers of the box it lies in, its height, the top of what
#: follows it (the next block shown, or where none is, the foot of the box it lies in), and, with
#: a control focused, that control's box against the region's view and its cue.
_CUE_REAL_JS = r"""async () => {
  const regions = ['shep-dx-fields', 'shep-settings-bd', 'shep-dl-bd'].map((id) => document.getElementById(id))
    .filter((e) => e && e.getClientRects().length > 0);
  if (!regions.length) { return null; }
  const frames = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  const pass = async () => { window.ShepShell.layOut(); await frames(); await frames(); };
  const foot = document.querySelector('.shep-rt');
  if (!foot || !foot.firstElementChild) { return null; }
  const kept = foot.innerHTML;
  foot.innerHTML = __WARN_LEAD__;
  const words = foot.querySelector('.shep-nb-text');
  const said = words.firstChild && words.firstChild.nodeType === Node.TEXT_NODE ? words.firstChild
    : words.insertBefore(document.createTextNode(''), words.firstChild);
  const SAID = ['No CUDA device visible: GPU training is unavailable.', 'torch is built for CUDA 13.0.',
    'Check the driver and CUDA libraries.', 'The GPU vector backend cannot be constructed: cuVS is installed but',
    'cupy is missing (Voyager on the CPU is unaffected).', 'The CPU vector-index backend is unavailable:',
    'Voyager is not importable.'];
  const count = () => {
    const tops = new Set(), walker = document.createTreeWalker(foot, NodeFilter.SHOW_TEXT), range = document.createRange();
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      if (!n.data.trim() || n.parentElement.closest('[aria-hidden="true"]')) { continue; }
      range.selectNodeContents(n);
      [...range.getClientRects()].filter((q) => q.width > 0).forEach((q) => tops.add(Math.round(q.top)));
    }
    return tops.size;
  };
  const say = (want) => {
    let k = 1;
    said.data = SAID[0] + ' ';
    while (count() < want && k < SAID.length) { k += 1; said.data = SAID.slice(0, k).join(' ') + ' '; }
    return count();
  };
  const one = async (region) => {
    region.scrollTop = 0;
    await pass();
    const host = region.parentElement;
    let next = region.nextElementSibling;
    while (next && next.getClientRects().length === 0) { next = next.nextElementSibling; }
    const read = () => {
      const r = region.getBoundingClientRect(), s = getComputedStyle(region);
      return { cut: parseFloat(region.getAttribute('data-shep-more-cut')) || 0, more: region.hasAttribute('data-shep-more'),
               edge: region.hasAttribute('data-shep-more-edge'), fade: parseFloat(region.style.getPropertyValue('--shep-more-fade')) || 0,
               mask: !!s.webkitMaskImage && s.webkitMaskImage !== 'none', shadow: /inset/.test(s.boxShadow),
               hostImage: getComputedStyle(host).backgroundImage, scrollbar: s.scrollbarWidth,
               height: region.clientHeight, scrollTop: region.scrollTop, max: region.scrollHeight - region.clientHeight,
               bottom: r.bottom, next: next ? next.getBoundingClientRect().top : host.getBoundingClientRect().bottom };
    };
    const out = { region: region.id, top: read() };
    region.scrollTop = 40;
    await frames(); await frames();
    out.scrolled = read();
    region.scrollTop = 0;
    await frames(); await frames();
    out.back = read();
    // A control under the edge, focused as a keyboard would: the region scrolls it into view.
    const edge = region.getBoundingClientRect().top + region.clientTop + region.clientHeight;
    // (A text area is judged by its first line, the line its caret is on, as `_FOCUS_CUE_JS` does;
    // Q-TEST-1 of LR2j's review.)
    const field = [...region.querySelectorAll('input:not([type=hidden]), textarea, select, button')]
      .find((c) => c.getClientRects().length > 0 && !c.disabled && c.getBoundingClientRect().top >= edge - 0.5);
    if (field) {
      field.focus();
      await frames(); await frames();
      const q = field.getBoundingClientRect(), r = region.getBoundingClientRect(), t = r.top + region.clientTop, e = t + region.clientHeight;
      const fs = getComputedStyle(field), line = parseFloat(fs.lineHeight) || 1.5 * parseFloat(fs.fontSize);
      const bottom = field.tagName === 'TEXTAREA' ? q.top + parseFloat(fs.borderTopWidth) + parseFloat(fs.paddingTop) + line : q.bottom;
      const s = read(), hit = document.elementFromPoint(q.left + q.width / 2, (q.top + bottom) / 2);
      const shadow = (el) => Math.max(0, ...getComputedStyle(el).boxShadow.split(/,(?![^(]*\))/).filter((p) => /inset/.test(p))
      .map((p) => Math.abs(parseFloat((p.replace(/rgba?\([^)]*\)/, '').match(/-?[\d.]+px/g) || [])[1]) || 0)));
      const cue = !s.more ? e : s.edge ? e - shadow(region) : e - s.fade;
      out.focused = { ...s, active: document.activeElement === field, top0: t, edgeAt: e, cue, box: [q.top, bottom],
                      hit: hit === field || field.contains(hit) };
      field.blur();
      region.scrollTop = 0;
      await pass();
    }
    let toggles = 0;
    const mo = new MutationObserver((rs) => { toggles += rs.length; });
    mo.observe(region, { attributes: true, attributeFilter: ['data-shep-more-cut'] });
    region.scrollTop = region.scrollHeight;
    for (let i = 0; i < 20; i++) { await new Promise((r) => requestAnimationFrame(r)); }
    mo.disconnect();
    out.end = { ...read(), toggles };
    region.scrollTop = 0;
    await pass();
    out.after = read();
    return out;
  };
  // UI-SW-ER2's geometry, the controlled case: Diagnosis' fields with the warning on two lines and
  // the region's edge, uncut, inside Patient ID's input (its label whole above it), so a cut takes
  // the label under the edge with its field; the footer padded until the edge reaches the input's
  // middle where the two lines leave the field whole, as `_DX_FIELDS_SWEEP_JS` steps it.
  const reach = async (region) => {
    const input = document.querySelector('#dx_patient_id input, #dx_patient_id textarea');
    if (region.id !== 'shep-dx-fields' || !input) { return; }
    region.scrollTop = 0;
    await pass();
    const r = region.getBoundingClientRect(), q = input.getBoundingClientRect();
    const whole = r.top + region.clientTop + region.clientHeight
      + (parseFloat(region.getAttribute('data-shep-more-cut')) || 0);
    const mid = (q.top + q.bottom) / 2;
    if (whole > mid) { foot.style.setProperty('padding-bottom', Math.ceil(whole - mid) + 'px'); }
  };
  const seen = [];
  for (const want of [1, 2]) {
    say(want);
    // The footer's height for this step of the warning, as the sweep sets it (its words, before
    // any stand-in padding): the steps are geometry, never a count of lines.
    const footH = foot.getBoundingClientRect().height;
    for (const region of regions) {
      if (want === 2) { await reach(region); }
      seen.push({ step: want, footH, ...(await one(region)) });
      foot.style.removeProperty('padding-bottom');
    }
  }
  foot.innerHTML = kept;
  await pass();
  return { regions: seen };
}"""


def test_real_regions_keep_their_cue_on_their_edge_and_give_a_cut_back_as_they_scroll(tmp_path):
    """**The scroll cue on the real app** (LR-S2 §3, 2026-12-08; LR2j; `_CUE_REAL_JS`), at first use
    on Diagnosis' fields (the Load drawer shut and open) and Settings' Runtime settings and Data
    locations bodies, each read with the footer's warning stood in at two steps, the second footer
    taller than the first (its height, never its count of lines, LR-S2's test rule), at the
    display floor (1280 x 720) and in the short window LR2g draws at its own height (1280 x 640,
    H01's DR-9 case: Runtime settings, its edge in its text, no cut). Whether a region's edge falls
    in a gap, and how wide, is the region's content and the room it is left; it is read, never
    assumed (UI-H01-R1). The relations, never a symbol:

    - **No row of the cue's own:** while more lies below, the region's cue is its own (its fade, or
      the edge cue's inset shadow) and the box it lies in carries no layer of a cue; a region with
      no cut is as tall at its top as scrolled, what follows it unmoved; a cut region gives up only
      its cut, and scrolled (a script, the focus on a control under its edge, its end) it is taller
      by exactly that, what follows unmoved; back at its top, its cut again.
    - **The cue follows the real state:** at its end, none; one change of the cut over 20 frames
      there, the view stopping at the end of the region at its whole height.
    - **The focus is never under the cue:** the control focused under the edge is brought whole into
      view, wholly above where the cue starts, the browser hitting it at its middle.
    - Its own scrollbar is never hidden by the shared style.

    The controlled case that must cut, on any host: Diagnosis' fields at the warning's second step
    (UI-SW-ER2's geometry, the region cut above Patient ID's label), the drawer shut and open; the
    footer is drawn taller there by a stand-in padding until the region's uncut edge lies inside
    Patient ID's input, so the geometry is the test's own. The stand-in page
    (`test_a_regions_cue_is_its_own_edge_and_its_cut_is_given_back_as_it_scrolls`) holds the other
    acts. Fails at ``df0c96d``: H01's chevron layers on the box the controlled case's band lies in
    (and Runtime settings' at 1280 x 720)."""
    from src.webui.components.renderers import marked_line
    from tests.fixtures.browser import node_with_playwright, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    stops = [{"size": [1280, 720], "page": "clinical", "check": False},
             {"size": [1280, 720], "page": "clinical", "check": False, "open": _LOAD_DRAWER},
             {"size": [1280, 720], "page": "settings", "check": False},
             {"size": [1280, 640], "page": "clinical", "check": False},
             {"size": [1280, 640], "page": "settings", "check": False}]
    script = _CUE_REAL_JS.replace("__WARN_LEAD__", json.dumps(_FOOTER_LAST_LINE(marked_line)))
    seen = walk_state("first_use", tmp_path, stops, extra_js=script)
    assert [(s["page"], [(g["step"], g["region"]) for g in (s["extra"] or {}).get("regions", [])]) for s in seen] == [
        ("clinical", [(1, "shep-dx-fields"), (2, "shep-dx-fields")]),
        ("clinical", [(1, "shep-dx-fields"), (2, "shep-dx-fields")]),
        ("settings", [(1, "shep-settings-bd"), (1, "shep-dl-bd"), (2, "shep-settings-bd"), (2, "shep-dl-bd")]),
        ("clinical", [(1, "shep-dx-fields"), (2, "shep-dx-fields")]),
        ("settings", [(1, "shep-settings-bd"), (1, "shep-dl-bd"), (2, "shep-settings-bd"), (2, "shep-dl-bd")])], seen
    # The warning's second step draws a taller footer than its first: the room the regions are left
    # changes between the steps (geometry, never a count of the footer's lines).
    for stop in seen:
        by = {g["step"]: g["footH"] for g in stop["extra"]["regions"]}
        assert by[2] > by[1], (stop["page"], stop["size"], by)

    def own_cue(s, at):
        if s["more"]:
            assert (s["mask"] and s["fade"] > 0) != (s["edge"] and s["shadow"]), at
        else:
            assert not s["edge"] and s["fade"] == 0 and not s["mask"], at
        assert s["hostImage"] == "none" and s["scrollbar"] != "none", at

    kinds = {}
    for stop in seen:
        for got in stop["extra"]["regions"]:
            size = stop["size"] if isinstance(stop["size"], str) else "x".join(map(str, stop["size"]))
            where = (stop["page"], size, "open" if stop.get("open") else "shut", got["region"], got["step"])
            top = got["top"]
            kind = "cut" if top["cut"] > 0 else "none"
            kinds[where] = kind
            own_cue(top, (where, kind, top))
            assert top["more"] == (top["max"] > 1), (where, top)
            if top["max"] <= 1:
                continue
            for step in ("scrolled", "focused", "end"):
                if step not in got:
                    continue
                s = got[step]
                at = (where, kind, step, s, top)
                own_cue(s, at)
                assert s["scrollTop"] > 1 and s["cut"] == 0, at
                assert s["height"] == top["height"] + top["cut"] and s["next"] == top["next"], at
            if "focused" in got:
                f = got["focused"]
                at = (where, "focused", f)
                assert f["active"] and f["hit"], at
                assert f["top0"] - 0.5 <= f["box"][0] and f["box"][1] <= f["cue"] + 0.5, at
            end = got["end"]
            assert not end["more"] and end["fade"] == 0 and not end["edge"], (where, end)
            assert end["toggles"] == (1 if top["cut"] else 0), (where, kind, end, top)
            assert end["scrollTop"] == end["max"] == top["max"] - top["cut"], (where, kind, end, top)
            for step in ("back", "after"):
                s = got[step]
                at = (where, kind, step, s, top)
                own_cue(s, at)
                assert s["scrollTop"] == 0 and s["cut"] == top["cut"] and s["height"] == top["height"], at
    # The controlled case cuts on any host: the fields cut above Patient ID's label.
    assert kinds[("clinical", "1280x720", "shut", "shep-dx-fields", 2)] == "cut", kinds
    assert kinds[("clinical", "1280x720", "open", "shep-dx-fields", 2)] == "cut", kinds


#: **A focused control is never under its region's cue** (LR-S2 §3; LR2j): every scroll region the
#: shown page has (any element whose own overflow scrolls, holding more than its box), and in each
#: every control it holds that the keyboard reaches (a button, a field, a select), focused in turn
#: from the region's top as the Tab would (``focus()``, which scrolls it into view as the Tab does,
#: by the browser's own rule and the room the shared style keeps, ``scroll-padding-bottom``): the
#: control's box (a text area's first line, the line its caret is on) against the region's view and
#: the cue the pass draws once it is in view (its fade's length, or the edge cue's inset shadow's offset, both
#: read from the page).
_FOCUS_CUE_JS = r"""async () => {
  const frames = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  const regions = [...document.querySelectorAll('body *')].filter((e) => {
    const s = getComputedStyle(e);
    return (s.overflowY === 'auto' || s.overflowY === 'scroll') && e.scrollHeight > e.clientHeight + 1
      && e.getClientRects().length > 0 && !e.matches('textarea, select, input, ul.option-list');
  });
  const out = [];
  for (const region of regions) {
    region.scrollTop = 0;
    await frames(); await frames();
    const controls = [...region.querySelectorAll('button, input:not([type=hidden]), select, textarea')]
      .filter((c) => c.getClientRects().length > 0 && !c.disabled && c.tabIndex >= 0
        && (!c.checkVisibility || c.checkVisibility({ visibilityProperty: true })));
    for (const c of controls) {
      c.focus();
      await frames(); await frames();
      if (document.activeElement !== c) { continue; }
      const r = region.getBoundingClientRect(), top = r.top + region.clientTop, edge = top + region.clientHeight;
      const q = c.getBoundingClientRect(), s = getComputedStyle(c);
      const line = parseFloat(s.lineHeight) || 1.5 * parseFloat(s.fontSize);
      const bottom = c.tagName === 'TEXTAREA'
        ? q.top + parseFloat(s.borderTopWidth) + parseFloat(s.paddingTop) + line : q.bottom;
      const more = region.hasAttribute('data-shep-more');
      const fade = parseFloat(region.style.getPropertyValue('--shep-more-fade')) || 0;
      const shadow = (el) => Math.max(0, ...getComputedStyle(el).boxShadow.split(/,(?![^(]*\))/).filter((p) => /inset/.test(p))
      .map((p) => Math.abs(parseFloat((p.replace(/rgba?\([^)]*\)/, '').match(/-?[\d.]+px/g) || [])[1]) || 0)));
      const cue = !more ? edge : region.hasAttribute('data-shep-more-edge') ? edge - shadow(region) : edge - fade;
      out.push({ region: region.id || region.className.slice(0, 30), control: (c.innerText || c.placeholder || c.getAttribute('aria-label') || c.tagName).trim().slice(0, 30),
                 top: q.top, bottom, view: [top, edge], cue, fade, more, scrollTop: region.scrollTop });
      c.blur();
    }
    region.scrollTop = 0;
    await frames();
  }
  return { focused: out };
}"""


def test_a_control_the_focus_brings_into_a_region_is_never_under_its_cue_at_the_doubled_text(tmp_path):
    """**The cue covers no focus** (LR-S2 §3, 2026-12-08: the cue never covers text in use, an
    operable area or the keyboard focus; LR2j). Under the browser's own default font size at 32 px
    (LR1e's ``text-200``, Chromium's profile setting) in a large window where Settings stays side by
    side (2560 x 1440), every control in each scroll region, focused in turn as the Tab would
    (`_FOCUS_CUE_JS`), lies whole in the region's view and wholly above where the region's cue
    starts. Fails at ``df0c96d``: the room the shared style keeps under what a region brings into
    view was a fixed 32 px while the fade reaches over one and a half of the region's 45 px lines,
    so Data locations' Check and Save, brought into view, sat 11 px under the fade (measured by the
    real Tab too, LR2j's evidence)."""
    from tests.fixtures import conditions as cf
    from tests.fixtures.browser import node_with_playwright, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    cond = cf.BY_NAME["text-200"]
    stops = cf.stops(cond, "settings", windows=((2560, 1440),), focus=False, relations=False, toggles=False,
                     check=False)
    seen = walk_state("first_use", tmp_path, stops, extra_js=_FOCUS_CUE_JS, condition=cf.walk_options(cond))
    assert cf.condition_problems(seen) == []
    focused = seen[0]["extra"]["focused"]
    assert len(focused) >= 10 and any(f["more"] for f in focused), focused
    under = [f for f in focused if not (f["view"][0] - 0.5 <= f["top"] and f["bottom"] <= f["cue"] + 0.5)]
    assert under == [], under


#: **What a region's cue covers at its top** (LR-S2 §3; Q-COVER-1 of LR2j's review;
#: `test_at_its_top_no_regions_fade_covers_a_control_or_a_fields_own_words`): every scroll region of
#: the shown page (any element whose own overflow scrolls, holding more than its box) taken to its
#: top, the shared pass run; then each region the pass marks as having more below: its cut, its cue
#: (the fade's length its mask uses, or the edge cue), and, where it draws a fade, each control in
#: its view (the shell's own list of controls) and each line of a field's own words (its label,
#: Gradio's ``block-info``, and its note, Gradio's ``info=`` line, ``.info-text``) in its view that
#: reaches into the fade. The edge cue is an inset shadow drawn under the region's content, so it
#: covers nothing; the fade is a mask over it.
_COVER_REAL_JS = r"""async () => {
  const frames = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  const scrolls = (s) => s.overflowY === 'auto' || s.overflowY === 'scroll';
  for (const e of document.querySelectorAll('body *')) {
    if (e.scrollTop > 0 && scrolls(getComputedStyle(e)) && !e.matches('textarea, select, input, ul.option-list')) { e.scrollTop = 0; }
  }
  window.ShepShell.layOut(); await frames(); await frames();
  const CTRL = 'button, summary, a[href], input:not([type=hidden]), select, textarea, [role=button], [role=tab], '
    + '[role=radio], [role=checkbox], [role=switch]';
  const WORDS = '[data-testid="block-info"], .info-text';
  const shown = (e) => e.getClientRects().length > 0
    && (!e.checkVisibility || e.checkVisibility({ opacityProperty: true, visibilityProperty: true }));
  const out = [];
  for (const el of document.querySelectorAll('[data-shep-more]')) {
    if (!shown(el)) { continue; }
    const r = el.getBoundingClientRect(), top = r.top + el.clientTop, edge = top + el.clientHeight;
    // The fade's length as the browser draws it (the first layer of the region's mask, its foot's,
    // ``calc(100% - <length>)``), the pass's own value only where that cannot be read.
    const edgeCue = el.hasAttribute('data-shep-more-edge'), cs = getComputedStyle(el);
    const drawn = ((cs.webkitMaskImage || cs.maskImage || '').match(/calc\(100% - ([\d.]+)px\)/) || [])[1];
    const fade = edgeCue ? 0 : parseFloat(drawn) || parseFloat(el.style.getPropertyValue('--shep-more-fade')) || 0;
    // Drawn in this region's own scroll, no region between them scrolling it.
    const own = (e) => {
      for (let a = e.parentElement; a && a !== el; a = a.parentElement) {
        if (scrolls(getComputedStyle(a)) && a.scrollHeight > a.clientHeight + 1) { return false; }
      }
      return true;
    };
    const items = [];
    for (const c of el.querySelectorAll(CTRL)) {
      if (shown(c) && own(c)) {
        items.push({ kind: 'control', words: (c.innerText || c.value || c.placeholder || c.getAttribute('aria-label') || c.type || '').trim().slice(0, 40), q: c.getBoundingClientRect() });
      }
    }
    for (const w of el.querySelectorAll(WORDS)) {
      if (!shown(w) || !own(w)) { continue; }
      const walker = document.createTreeWalker(w, NodeFilter.SHOW_TEXT), range = document.createRange();
      for (let n = walker.nextNode(); n; n = walker.nextNode()) {
        if (!n.data.trim() || !shown(n.parentElement)) { continue; }
        range.selectNodeContents(n);
        for (const q of range.getClientRects()) { items.push({ kind: 'words', words: n.data.trim().slice(0, 40), q }); }
      }
    }
    const covered = items.filter(({ q }) => fade > 0 && q.width >= 1 && q.height >= 1 && q.top < edge - 0.5
      && q.bottom > top + 0.5 && q.bottom > edge - fade + 0.5)
      .map(({ kind, words, q }) => ({ kind, words, into: Math.round(Math.min(q.bottom, edge) - (edge - fade)) }));
    out.push({ region: el.id || String(el.className).slice(0, 40), scrollTop: el.scrollTop, edge: edgeCue, fade,
               cut: parseFloat(el.getAttribute('data-shep-more-cut')) || 0, covered });
  }
  return { regions: out };
}"""


def test_at_its_top_no_regions_fade_covers_a_control_or_a_fields_own_words(tmp_path):
    """**At its top a region's cue covers no control and no field's own words** (LR-S2 §3,
    2026-12-08: the cue never covers text in use, an operable area or the keyboard focus; the
    automatic checks prove that the focus and the main operations are not covered; Q-COVER-1 of
    LR2j's review). At first use, on Diagnosis, Settings, Training (pilot 1), Fine-tune and Test, in
    the owner's two windows (1850 x 960, 1550 x 830), at the display floor (1280 x 720) and in the
    short window (1280 x 640), every region with more below, at its top (`_COVER_REAL_JS`): where it
    draws a fade, no control in its view (a button, a disclosure, a link, a field, a choice) and no
    line of a field's label or note (pilot 1's Device refusal among them) reaches into it. The fade
    stays the cue over reading text: some region still draws one. The focus scrolled into a region
    is `test_a_control_the_focus_brings_into_a_region_is_never_under_its_cue_at_the_doubled_text`'s.
    Fails at ``d3a9968``: Runtime settings' "What each allocator does" wholly in the fade at
    1550 x 830, Data locations' "Advanced: source ›" 19 px into it at 1850 x 960, Display's
    choices at 1550 x 830 and under, Training's Model disclosure at 1280 x 720 and its Device note
    at 1280 x 640, Fine-tune's Reset to reference and fields, Test's R10 evidence help."""
    from tests.fixtures.browser import node_with_playwright, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    windows = ((1850, 960), (1550, 830), (1280, 720), (1280, 640))
    stops = [{"size": list(w), "page": page, "check": False}
             for page in ("clinical", "settings", "training", "finetune", "test") for w in windows]
    seen = walk_state("first_use", tmp_path, stops, extra_js=_COVER_REAL_JS)
    read = [((s["page"], s["size"] if isinstance(s["size"], str) else "x".join(map(str, s["size"]))), g)
            for s in seen for g in (s["extra"] or {}).get("regions", [])]
    # Read at their top, and enough of them to mean something: the regions with more below, some
    # of them still faded over their reading text.
    assert len(read) >= 10 and all(g["scrollTop"] <= 1 for _, g in read), read
    assert any(g["fade"] > 0 for _, g in read), read
    covered = [(at, g["region"], g["covered"]) for at, g in read if g["covered"]]
    assert covered == [], covered


#: The L8 close, item 6: how many layout passes a change queues (the shell's script, as the
#: dashboard's head carries it, counted by the frames it asks for), a change inside Gradio's
#: status tracker and a change of a block's own content
#: (`test_a_status_trackers_change_lays_nothing_out_again`).
_TRACKER_PASS_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
(async () => {
  const head = require('fs').readFileSync(process.argv[2], 'utf8');
  const browser = await ENGINE.launch();
  const page = await (await browser.newContext({ viewport: { width: 1200, height: 900 } })).newPage();
  await page.setContent(`<!doctype html><html><head></head><body>
    <div class="block" id="out">
      <div class="wrap center hidden hide" data-testid="status-tracker"><span class="progress-text">0.1s</span></div>
      <div id="content">A value</div>
    </div>
    <div id="shep-help-bubble" class="shep-bubble" style="position: fixed; left: 10px; top: 10px"><div class="shep-bubble-bd">Help</div></div>
    <script>
      window.__passes = 0;
      const frame = window.requestAnimationFrame.bind(window);
      window.requestAnimationFrame = (f) => { window.__passes += 1; return frame(f); };
    </script>
    ${head}</body></html>`);
  const rest = () => page.evaluate(() => new Promise((done) => setTimeout(done, 400)));
  const queued = async (change) => {
    await rest();
    await page.evaluate(() => { window.__passes = 0; });
    await page.evaluate(change);
    await rest();
    return page.evaluate(() => window.__passes);
  };
  const out = {
    tracker: await queued(() => {
      const t = document.querySelector('[data-testid="status-tracker"]');
      t.querySelector('.progress-text').textContent = '0.2s';
      t.appendChild(document.createElement('span'));
      t.classList.toggle('hide');
    }),
    content: await queued(() => { document.getElementById('content').textContent = 'Another value'; }),
    bubble: await queued(() => {
      const b = document.getElementById('shep-help-bubble');
      b.classList.toggle('shep-at-right'); b.classList.toggle('shep-up');
      b.querySelector('.shep-bubble-bd').textContent = 'Other help';
    }),
  };
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_status_trackers_change_lays_nothing_out_again(tmp_path):
    """The L8 close, item 6 (why E1's walk never rested at the Diagnosis Load drawer): Gradio's
    status tracker (``data-testid="status-tracker"``, each output's progress overlay, hidden for
    a hidden progress) changes on every event sent, every timer's poll included, and each change
    laid the whole page out again. Once every page was drawn (3,186 elements) a pass took about
    200 ms, the trackers changed about 40 times a second, and a frame never came within the
    walk's ten quiet frames of the next poll (the walk's sample at stop 74 of 79: 13 frames in
    3 s, no request open). A change inside a tracker queues no layout pass; a change of a block's
    own content still queues one. So too the help bubble, fixed over the page (the L8 close's
    final fix): re-placed on each scroll, a change of its side (its class) laid the page out under
    a region the reader had scrolled, and the region went back to its top (Training at 1366 x
    768: "Reset to reference", focused, left under the edge)."""
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    head = tmp_path / "head.html"
    head.write_text(shell.SHELL_HEAD, encoding="utf-8")
    seen = run_node(_TRACKER_PASS_JS, tmp_path, str(head), timeout=120)
    assert seen["content"] >= 1, seen
    assert seen["tracker"] == 0, seen
    assert seen["bubble"] == 0, seen


def _walk_coverage(seen: list, state: str) -> list:
    """**What a layout walk of `state` must have measured** (E1's coverage), as the
    problems found: every page at every layout size; every drawer the state opens (none for a
    read-only viewer); and,
    configured, the Load drawer with a row chosen at each of `_PICKED_SIZES`, its chosen
    model's facts drawn (B-L6-4; the sweep's L7, FX-2: the walk recorded only which drawers
    opened, so removing the row-chosen stops passed unseen); no other state chooses a row."""
    from tests.fixtures.browser import LAYOUT_SIZES, UI_PAGES

    problems = []
    pages = [s for s in seen if not s.get("open") and "check" in s and "layout" in s["check"]]
    missing = {(page, f"{w}x{h}") for page in UI_PAGES for w, h in LAYOUT_SIZES} - {
        (s["page"], s["size"]) for s in pages}
    if missing:
        problems.append(f"pages not measured: {sorted(missing)}")
    drawers = set() if state == "read_only" else {"#shep-dx-change"} | (
        {"#shep-train-drawer", _EVAL_VIEW["shown"], _IMPORT_FORM["shown"], _MODELS_PICK["shown"]}
        if state == "configured" else set())
    opened = {s["open"] for s in seen if s.get("open")}
    if opened != drawers:
        problems.append(f"drawers opened {sorted(opened)}, wanted {sorted(drawers)}")
    picked = {s["size"] for s in seen if s.get("open") == "#shep-dx-change" and s.get("picked")}
    wanted = {f"{w}x{h}" for w, h in _PICKED_SIZES} if state == "configured" else set()
    if picked != wanted:
        problems.append(f"Load drawer stops with a row chosen at {sorted(picked)}, wanted "
                        f"{sorted(wanted)}")
    return problems


def test_a_walk_that_runs_past_its_limit_names_the_stop_it_was_at(tmp_path):
    """The L8 close, item 6 (E1's time budget): a walk stopped at its limit raised
    ``TimeoutExpired`` with nothing of where it was (E1[configured] at 1,500 s, S1C-3), and the
    limit was one number for every walk. A walk names each stop as it reaches it, and one stopped
    at its limit says the stop it was at; the limit is derived from the walk's stops
    (`browser.walk_limit`), so the configured layout walk's has room for what it walks."""
    from tests.fixtures.browser import (WALK_START_SECONDS, WALK_STOP_SECONDS, node_with_playwright,
                                        run_node, walk_limit)

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    script = r"""
for (const n of [1, 2, 3]) { process.stderr.write(`walk: stop ${n} of 5 (x at 1x1)\n`); }
setTimeout(() => {}, 60000);
"""
    with pytest.raises(AssertionError) as caught:
        run_node(script, tmp_path, timeout=3)
    said = str(caught.value)
    assert "ran past its 3 s" in said and "walk: stop 3 of 5" in said and "stop 2 of 5" not in said, said
    stops = _layout_walk_stops(True)
    assert walk_limit(stops) == WALK_START_SECONDS + WALK_STOP_SECONDS * len(stops)
    assert walk_limit(stops + stops[:10]) > walk_limit(stops)


def test_the_walks_coverage_names_a_row_chosen_stop_that_did_not_run():
    """FX-2 (the sweep's L7): E1 checked which drawers opened, not that the configured
    walk's row-chosen Load drawer stops ran; with them removed it still passed. The coverage
    now names each `_PICKED_SIZES` stop that did not choose a row and draw its facts, and a
    state that chose one where none is asked."""
    from tests.fixtures.browser import LAYOUT_SIZES, UI_PAGES

    pages = [{"page": page, "size": f"{w}x{h}", "check": {"layout": {}}}
             for page in UI_PAGES for w, h in LAYOUT_SIZES]
    drawers = [{"page": page, "size": "1850x960", "open": shown}
               for page, shown in (("clinical", "#shep-dx-change"), ("training", "#shep-train-drawer"),
                                   ("datasets", _EVAL_VIEW["shown"]), ("datasets", _IMPORT_FORM["shown"]),
                                   ("models", _MODELS_PICK["shown"]))]
    picked = [{"page": "clinical", "size": f"{w}x{h}", "open": "#shep-dx-change", "picked": "a/b.pt"}
              for w, h in _PICKED_SIZES]
    assert _walk_coverage(pages + drawers + picked, "configured") == []
    gone = _walk_coverage(pages + drawers + picked[:-1], "configured")
    assert len(gone) == 1 and "row chosen" in gone[0] and "1280x720" in gone[0], gone
    blank = [{**stop, "picked": ""} for stop in picked]           # facts never drawn
    assert _walk_coverage(pages + drawers + blank, "configured"), blank
    assert _walk_coverage(pages + drawers[:1], "first_use") == []
    assert _walk_coverage(pages + drawers[:1] + picked, "first_use")
    # A read-only viewer opens no drawer (Load is an operator control) and sees every page.
    assert _walk_coverage(pages, "read_only") == []
    assert _walk_coverage(pages + drawers[:1], "read_only")
    assert _walk_coverage([p for p in pages if p["page"] != "settings"], "read_only")


def test_a_page_that_never_holds_still_is_a_walk_finding_by_its_page_and_size():
    """The L8 LOOK5's L8-1: Training's fold opened and closed about 24 times a second at
    1050 x 1100 with no input, and no walk could see it: 1050 x 1100 was in none, and the walk's
    wait for the page to hold still read it every other frame (a page changing at every frame
    read as still) and, had it never held still, measured it anyway. A stop that never held
    still (``frames`` -1) is the ``settle`` finding of its size and page, with what kept moving
    and the marks set most; a stop that held still is none. 1050 x 1100 is a layout size.
    Since the owner's D9 of 2026-11-25 Training's Parameters are shown by default (Automatic
    folds them by the room only when chosen in ⚙ Settings › Display), so the example's marks
    are the layout pass's own (the "Set by you" line's and the run bar's)."""
    from tests.fixtures.browser import LAYOUT_RULES, LAYOUT_SIZES, layout_problems

    restless = {"moved": ["document height", "#shep-train-runview"],
                "marks": ["#shep-train-setby:data-shep-own-line x88", "#shep-train-runbar:data-shep-narrow x88"]}
    stops = [{"size": "1050x1100", "page": "training", "frames": -1, "restless": restless,
              "check": {"layout": {}}},
             {"size": "1100x1050", "page": "training", "frames": 3, "check": {"layout": {}}}]
    found = layout_problems(stops, rules=("settle",))
    assert len(found) == 1 and found[0].startswith("1050x1100 training: settle: "), found
    assert "#shep-train-runview" in found[0] and "data-shep-own-line x88" in found[0], found
    assert "settle" in LAYOUT_RULES and (1050, 1100) in LAYOUT_SIZES


#: **The walk's wait, frame by frame on a clock the script sets** (`browser.QUEUE_JS`' ``hold``
#: and ``held``, which `UI_WALK_JS`' ``idle`` starts after each act and reads once a frame): the
#: bookkeeping runs on a stand-in window whose requests the script asks and answers, under a
#: stand-in of the page's Gradio config in Gradio 6.30's shapes (a ``gr.Timer`` and a button; the
#: timer's tick, a poll that skips the queue, with a step chained after it; the button's click
#: with a step chained after it). Each case gives its frames a second, what is asked and answered
#: when, and the time ``held`` first says yes (``null``: never in 60 s), with each request as
#: the bookkeeping told it apart. Nothing waits on a real clock.
_WALK_WAIT_JS = r"""
const vm = require('vm');
const QUEUE_JS = __QUEUE_JS__;
const TIMER = 1, BUTTON = 2, POLL = 0, POLL_THEN = 1, ACT = 2, ACT_THEN = 3;
const CONFIG = {
  components: [{ id: TIMER, type: 'timer' }, { id: BUTTON, type: 'button' }],
  dependencies: [
    { id: POLL, targets: [[TIMER, 'tick']], trigger_after: null },
    { id: POLL_THEN, targets: [[null, 'then']], trigger_after: POLL },
    { id: ACT, targets: [[BUTTON, 'click']], trigger_after: null },
    { id: ACT_THEN, targets: [[null, 'then']], trigger_after: ACT },
  ] };
const flush = async () => { for (let i = 0; i < 20; i++) { await new Promise((r) => setImmediate(r)); } };

// One page: its window's fetch answered by the case, its clock set by the case.
const page = () => {
  const clock = { now: 0 }, enc = new TextEncoder(), answers = [];
  let sse = null, last = 0;
  const window = { gradio_config: CONFIG, fetch: (url) => {
    if (url.includes('/queue/data')) { return Promise.resolve(new Response(new ReadableStream({ start: (c) => { sse = c; } }))); }
    if (url.includes('/queue/join')) { last += 1; return Promise.resolve(new Response(JSON.stringify({ event_id: `e${last}` }))); }
    return new Promise((resolve) => { answers.push(() => resolve(new Response('{}'))); });
  } };
  vm.runInNewContext(QUEUE_JS, { window, document: { fonts: { status: 'loaded' } },
                                 performance: { now: () => clock.now }, Response, TextDecoder });
  const body = (fn, trigger) => ({ method: 'POST', body: JSON.stringify({ fn_index: fn, trigger_id: trigger, data: [], event_data: null, session_hash: 's' }) });
  window.fetch('http://h/gradio_api/queue/data?session_hash=s');
  return { clock, q: window.__shepQueue,
    // A queued event joined (its event id), and its answer on the event stream.
    join: (fn, trigger) => { window.fetch('http://h/gradio_api/queue/join', body(fn, trigger)); return `e${last}`; },
    complete: (id) => sse.enqueue(enc.encode(`data: ${JSON.stringify({ msg: 'process_completed', event_id: id, success: true })}\n\n`)),
    // A queue=False listener's request (its answer, to give later).
    direct: (fn, trigger) => { window.fetch('http://h/gradio_api/run/predict', body(fn, trigger)); return answers[answers.length - 1]; } };
};

// A case: `fps` frames a second for 60 s; `acts(p)` lists what is asked and answered when
// ([ms, () => ...], the walk's `hold` at 0 after those at 0); with `polls`, the timer's tick
// every 1.5 s, answered 400 ms later, and the step it chains joined 50 ms after that and
// answered 100 ms later. Returns when `held` first said yes, and each join as told apart.
const run = async ({ fps, polls, acts }) => {
  const p = page(), plan = [];
  if (polls) {
    for (let t = 0; t < 60000; t += 1500) {
      let answer = null, id = null;
      plan.push([t, () => { answer = p.direct(POLL, TIMER); }], [t + 400, () => answer()],
                [t + 450, () => { id = p.join(POLL_THEN, TIMER); }], [t + 550, () => p.complete(id)]);
    }
  }
  plan.push(...acts(p));
  plan.sort((a, b) => a[0] - b[0]);
  let k = 0;
  const due = async (t) => {
    let any = false;
    for (; k < plan.length && plan[k][0] <= t; k++) { p.clock.now = plan[k][0]; plan[k][1](); any = true; }
    if (any) { await flush(); }
  };
  await due(0);
  p.q.hold();
  let held = null;
  for (let i = 1; i <= 60 * fps; i++) {
    const t = i * 1000 / fps;
    await due(t);
    p.clock.now = t;
    if (p.q.held()) { held = Math.round(t); break; }
  }
  return { held, joins: p.q.joins.map((j) => [j.fn_index, j.trigger_id, j.background]) };
};

(async () => {
  const out = {};
  for (const fps of [5, 60]) {
    const frame = 1000 / fps;
    // Polls only, the act answered before the wait starts.
    out[`polls${fps}`] = await run({ fps, polls: true, acts: () => [] });
    // The act answered at 300 ms; the step it chains joins nine frames later (or 150 ms, the
    // longer), answered 300 ms after it.
    const late = 300 + Math.max(9 * frame, 150);
    out[`chain${fps}`] = { ...await run({ fps, polls: true, acts: (p) => {
      let a = null, b = null;
      return [[0, () => { a = p.join(ACT, BUTTON); }], [300, () => p.complete(a)],
              [late, () => { b = p.join(ACT_THEN, BUTTON); }], [late + 300, () => p.complete(b)]];
    } }), answered: late + 300 };
    // The act's own request never answered: a queued one, a queue=False one, and one whose
    // trigger_id is the timer's id while its listener hangs off no tick (a step Gradio sends
    // with no event carries a listener's id, which may equal a component's).
    out[`join${fps}`] = await run({ fps, polls: true, acts: (p) => [[0, () => p.join(ACT, BUTTON)]] });
    out[`direct${fps}`] = await run({ fps, polls: true, acts: (p) => [[0, () => p.direct(ACT, BUTTON)]] });
    out[`named${fps}`] = await run({ fps, polls: true, acts: (p) => [[0, () => p.join(ACT_THEN, TIMER)]] });
  }
  console.log(JSON.stringify(out));
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def walk_wait(tmp_path_factory):
    """`_WALK_WAIT_JS`' cases, once for the module."""
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    return run_node(_WALK_WAIT_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)),
                    tmp_path_factory.mktemp("walk-wait"), timeout=120)


def test_the_walks_wait_settles_at_five_frames_a_second_while_the_timers_poll(walk_wait):
    """UI-SW-ER1 (the external review of ffb1483, P2): the walk's one wait asked for ten frames in
    a row with nothing unanswered, the shell timers' polls included. At about 5 frames a second
    (Diagnosis with Load/Change open late in a long run) ten frames take 2 s, and the fast
    timer asks every 1.5 s, so with every act answered the wait never ended and the stop failed
    at 60 s (six such failures and errors in the full suite at 4b76af9, SW-B16). The wait now
    counts only the page's own requests: a timer's tick, and the step its tick chains, are told
    by what triggered them (the listener's chain starts at the timer's ``tick`` and the payload
    names the timer) and neither start nor end its window. At 5 frames a second it holds after
    its ten frames (2 s), and at 60 after ten frames and ten frames' time at 60 a second."""
    from tests.fixtures.browser import UI_WALK_JS

    slow, fast = walk_wait["polls5"], walk_wait["polls60"]
    assert slow["held"] is not None and slow["held"] <= 2200, slow
    assert fast["held"] is not None and fast["held"] <= 200, fast
    # The tick's chained step joined with the timer's trigger_id, and was told apart by it.
    assert slow["joins"] and all(j == [1, 1, True] for j in slow["joins"]), slow["joins"]
    # The walk waits through these two, once a frame.
    idle = UI_WALK_JS[UI_WALK_JS.index("const idle = async"):UI_WALK_JS.index("} catch (e)")]
    assert "window.__shepQueue.hold()" in idle and "window.__shepQueue.held()" in idle, idle
    assert "polling: 'raf'" in idle, idle


def test_the_walks_wait_still_waits_for_an_acts_chained_step_that_joins_late(walk_wait):
    """UI-SW-ER1's other side: the timers' polls set aside, the walk still waits for what the
    act asked and the steps its chain asks after it, the reason for its window of frames
    (d746a0f: a page's opening chain, `.then` after `.then`, leaves the queue idle for an
    instant between two of its events; Fine-tune's reason beside its disabled Start, drawn late
    in the chain, was missed at one stop in two). An act answered, then its chained step joined
    nine frames later (its window's last frame), at 5 and at 60 frames a second, the timers
    polling throughout: the wait ends only a full window after that step is answered."""
    for fps in (5, 60):
        seen = walk_wait[f"chain{fps}"]
        assert seen["held"] is not None, seen
        assert seen["held"] >= seen["answered"] + 10 * 1000 / fps - 1, seen
        assert seen["held"] >= seen["answered"] + 1000 / 6 - 1, seen
        own = [j for j in seen["joins"] if j[0] in (2, 3)]
        assert own == [[2, 2, False], [3, 2, False]], seen["joins"]


def test_the_walks_wait_never_ends_while_an_acts_own_request_is_unanswered(walk_wait):
    """UI-SW-ER1's guard: what the page itself asked is never set aside with the timers' polls.
    An act's request never answered, queued or not, keeps the wait from ending for its 60 s at
    5 and at 60 frames a second (the walk's 60 s bound then names it), and so does one whose
    payload names the timer while its listener hangs off no tick: a trigger_id alone is no proof
    of a poll (Gradio sends a step it dispatches with no event, a ``.failure`` or a load, with a
    listener's id, which may equal a component's)."""
    for fps in (5, 60):
        for case in ("join", "direct", "named"):
            seen = walk_wait[f"{case}{fps}"]
            assert seen["held"] is None, (case, fps, seen)
        assert [2, 2, False] in walk_wait[f"join{fps}"]["joins"]
        assert [3, 1, False] in walk_wait[f"named{fps}"]["joins"]


#: **What a served page's requests were told apart as** (`browser.QUEUE_JS`' ``background``, read
#: from the page's own Gradio config and each request's payload): a tick's poll while it is in
#: flight, and every join of the step its tick chains, of a click and of the step the click
#: chains, and of the page's load; then whether the walk's wait holds while the timer polls on.
_TOLD_APART_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const ids = JSON.parse(process.argv[3]);
  const browser = await ENGINE.launch();
  const page = await browser.newPage();
  await page.addInitScript(QUEUE_JS);
  await page.goto(process.argv[2], { waitUntil: 'load' });
  await page.waitForSelector('#act');
  await page.waitForFunction((poll) => window.__shepQueue.directs.some((d) => d.fn_index === poll), ids.poll, { timeout: 30000 });
  const poll = await page.evaluate((poll) => window.__shepQueue.directs.filter((d) => d.fn_index === poll)
    .map((d) => [d.trigger_id === undefined ? null : d.trigger_id, d.background === undefined ? null : d.background]), ids.poll);
  await page.waitForFunction((fn) => window.__shepQueue.answered(fn) >= 1, ids.pollThen, { timeout: 30000 });
  await page.waitForFunction((fn) => window.__shepQueue.answered(fn) >= 1, ids.load, { timeout: 30000 });
  await page.click('#act');
  await page.waitForFunction((fn) => window.__shepQueue.answered(fn) >= 1, ids.actThen, { timeout: 30000 });
  const held = await page.evaluate(() => { window.__shepQueue.hold(); return true; })
    .then(() => page.waitForFunction(() => window.__shepQueue.held(), null, { timeout: 30000, polling: 'raf' }))
    .then(() => true, () => false);
  const joins = await page.evaluate(() => window.__shepQueue.joins.map((j) => [j.fn_index,
    j.trigger_id === undefined ? null : j.trigger_id, j.background === undefined ? null : j.background]));
  console.log(JSON.stringify({ poll, joins, held }));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_served_pages_timer_polls_are_told_from_its_own_requests(tmp_path):
    """UI-SW-ER1, against Gradio 6.30 itself (the shapes `_WALK_WAIT_JS` stands in for): a
    ``gr.Timer``'s tick, a poll that skips the queue as the shell's do, is a background request
    while it is in flight, and so is every join of the step its tick chains (Gradio sends each
    with the timer's id as its trigger_id); a click, the step it chains (with the button's id)
    and the page's load (with the Blocks' id) are the page's own. The walk's wait holds while the timer
    goes on polling, each poll in flight 600 ms of every tick it does not skip."""
    import time

    import gradio as gr

    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")

    def _poll():
        time.sleep(0.6)
        return gr.update()

    with gr.Blocks() as demo:
        timer = gr.Timer(0.25)
        polled, count = gr.Textbox(visible=False), gr.State(0)
        button, shown = gr.Button("Act", elem_id="act"), gr.Textbox(elem_id="act-out")
        timer.tick(_poll, None, polled, queue=False, show_progress="hidden").then(
            lambda n: n + 1, count, count, show_progress="hidden")
        button.click(lambda: "asked", None, shown).then(lambda: "answered", None, shown)
        demo.load(lambda: "", None, shown)
    fns = list(demo.fns.values())
    on = {event: next(fn._id for fn in fns if (block, event) in fn.targets)
          for block, event in ((timer._id, "tick"), (button._id, "click"), (demo._id, "load"))}
    after = {fn.trigger_after: fn._id for fn in fns if fn.trigger_after is not None}
    ids = {"poll": on["tick"], "pollThen": after[on["tick"]], "act": on["click"],
           "actThen": after[on["click"]], "load": on["load"]}
    script = _TOLD_APART_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
    with served(demo) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")], json.dumps(ids), timeout=120)
    assert seen["poll"] and all(p == [timer._id, True] for p in seen["poll"]), seen
    told = {}
    for fn, trigger, background in seen["joins"]:
        told.setdefault(fn, set()).add((trigger, background))
    assert told[ids["pollThen"]] == {(timer._id, True)}, told
    assert told[ids["act"]] == {(button._id, False)}, told
    assert told[ids["actThen"]] == {(button._id, False)}, told
    # A load's event is sent with the Blocks' id (null when that id is 0, the first Blocks).
    assert told[ids["load"]] == {(demo._id or None, False)}, told
    assert seen["held"], seen


def test_prose_in_a_region_on_a_panels_edge_keeps_the_measure_and_a_reason_draws_no_box(built):
    """The independent check of the UI sweep (C3): Models' details column is
    a region on a panel's edge (`shep-edge`), not a `.shep-panel`, so the
    shared prose rule never reached its paragraphs: "No result is registered
    beside this checkpoint…" ran 138 characters a line at 1850 x 960 (169 for
    a read-only viewer), against the text brief's 56ch. The shared rule now
    covers a region on a panel's edge as it covers a panel, so Models'
    details and the shared list's columns keep the measure. The neutral
    reason (`shep-reason-grey`, beside Load on Models and in the Diagnosis
    drawer) was the one reason drawn in a filled box; it is a reason line
    like every other."""
    from src.webui.style import SHELL_CSS

    prose = _rule(SHELL_CSS, ":where(.shep-panel p, .shep-edge p)")
    assert "max-width: var(--shep-measure)" in prose
    demo, _ctx = built
    by_id = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
    assert "shep-edge" in (by_id["shep-mp-detail"].elem_classes or [])
    grey = _rule(SHELL_CSS, ".shep-reason-grey")
    assert not re.search(r"\b(border|background|padding)\b", grey), grey


def test_a_state_said_as_a_sentence_and_a_note_in_a_span_keep_the_measure():
    """The independent check of the UI sweep (C7): Settings' first-use line
    ("Nothing is set yet. Each folder is needed only by what its row names,
    …", 118 characters) was a status mark, an inline span the measure never
    reached: one line 816 px wide at 1550 x 830, where every go link lands.
    Datasets' note beside Use for training was an inline span too, its
    max-width ignored (493 px). A state said as a sentence is a reason line
    led by its mark in a column of its own, a block at the measure; a note in a
    span is an inline box that keeps the measure (both 470 px, measured).
    Settings says its first start as the one notice since L8 (M2; the L8
    close retargets this test at what Settings draws, `data_locations.notice_html`,
    no longer `renderers.marked_line`, which it does not draw): a block
    (``shep-nb``) at the measure, its state in the line's words column, the
    mark in a column of its own."""
    from types import SimpleNamespace

    from src.webui.components import data_locations as dl
    from src.webui.components import renderers as r
    from src.webui.style import SHELL_CSS

    view = SimpleNamespace(file=SimpleNamespace(problem=None, repairable=False), applicable=(),
                           nothing_set=True)
    notice = dl.notice_html(view, SimpleNamespace(allowed=True))
    block = re.search(r'<div class="shep-nb\b[^"]*"[^>]*>\s*<div class="shep-nb-line">'
                      r'<span class="shep-nb-mark\b[^"]*"[^>]*>○.*?</span></span>'
                      r'<span class="shep-nb-text">(.*?)</span>', notice, re.S)
    assert block, notice
    assert r.e(dl.NOTHING_SET) in block.group(1), notice
    assert "max-width: var(--shep-measure)" in _rule(SHELL_CSS, ".shep-nb")
    assert "grid-template-columns: var(--shep-nb-mark-w, 1em) minmax(0, 1fr)" in _rule(
        SHELL_CSS, ".shep-nb-line, .shep-nb-rel")
    assert "display: inline-block" in _rule(SHELL_CSS, "span.shep-note")
    assert "max-width: var(--shep-measure)" in _rule(SHELL_CSS, ".shep-note")
    assert "max-width: var(--shep-measure)" in _rule(SHELL_CSS, ".shep-reason")


#: R-WIDTH's growing roles in their containers, on a page of the shell's style sheet alone: a
#: search box with its role beside the same in the shared list's search row, and a path box with
#: its role in a row and in a column (Gradio's row, column and the form it wraps a row's fields
#: in, whose direction is its parent's).
_ROLE_BOX_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
(async () => {
  const css = require('fs').readFileSync(process.argv[2], 'utf8');
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 1200, height: 900 } });
  const field = (id, role) => `<div class="block ${role}" id="${id}"><label>Box</label><input type="text"></div>`;
  await page.setContent(`<!doctype html><html><head><style>${css}
    .row { display: flex; flex-direction: row; width: 900px; } .column { display: flex; flex-direction: column; width: 900px; height: 600px; }
    .form { display: flex; flex-direction: inherit; }</style></head><body><div class="gradio-container">
    <div class="row">${field('s-plain', 'shep-w-search')}</div>
    <div class="row shep-search-row shep-grp"><span class="shep-search-lbl">Search</span>${field('s-row', 'shep-w-search')}<button>Clear</button></div>
    <div class="row"><div class="form">${field('p-row', 'shep-w-path')}</div></div>
    <div class="column"><div class="form">${field('p-col', 'shep-w-path')}</div></div>
  </div></body></html>`);
  const out = await page.evaluate(() => Object.fromEntries(['s-plain', 's-row', 'p-row', 'p-col'].map((id) => {
    const e = document.getElementById(id), s = getComputedStyle(e), r = e.getBoundingClientRect();
    return [id, { minWidth: s.minWidth, flex: s.flex, height: r.height }];
  })));
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def role_boxes(tmp_path_factory):
    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    root = tmp_path_factory.mktemp("role-boxes")
    (root / "page.css").write_text(SHELL_CSS, encoding="utf-8")
    return run_node(_ROLE_BOX_JS, root, str(root / "page.css"), timeout=120)


def test_a_search_box_takes_its_roles_width_in_the_search_row(role_boxes):
    """R-WIDTH (m1-result's "Needs from shared" 2; the L8 close): the shared list's search row
    gave its box a width of its own (``.shep-search-row > :not(:first-child):not(button)``, 0,2,1)
    that overrode the box's role (``.shep-w-search``, 0,1,0), both !important, so the role was
    inert there. The row's rule is a default (the least specific, as the button rule's is, S2's
    d0c9ba6): the box grows and keeps its floor as its role says, in the row as anywhere."""
    plain, row = role_boxes["s-plain"], role_boxes["s-row"]
    assert (row["minWidth"], row["flex"]) == (plain["minWidth"], plain["flex"]), role_boxes


def test_a_path_box_grows_along_a_row_and_keeps_its_height_in_a_column(role_boxes):
    """R-WIDTH (t-result's "Needs from shared" 2; the L8 close): the path and search roles grew
    by a flex basis (``flex: 1 1 var(--shep-w-grow-min)``) wherever they stood, and in a column a
    basis is a height: a path box stood 24ch tall (lane T moved Training's typed path into a row to
    avoid it). The basis is scoped to row containers (a row, a bar, a group, the form Gradio wraps
    a row's fields in): in a column the box is as tall as in a row, and in a row it still grows."""
    in_row, in_column = role_boxes["p-row"], role_boxes["p-col"]
    assert abs(in_column["height"] - in_row["height"]) <= 1, role_boxes
    assert in_row["flex"].startswith("1 1 "), role_boxes


#: R-WIDTH at a wide window, Fine-tune at first use: Epochs' input box and its content width,
#: one ``ch`` of its font, the "More settings" title's words and its mark, and what lies under
#: the title's words (`test_fields_take_their_roles_width_and_an_accordions_mark_stays_by_its_title`).
_ROLE_WIDTH_JS = r"""() => {
  const input = document.querySelector('#ft_num_epochs input');
  const s = getComputedStyle(input), r = input.getBoundingClientRect();
  const probe = document.createElement('span');
  probe.style.cssText = `position:absolute;visibility:hidden;font:${s.font};letter-spacing:${s.letterSpacing}`;
  probe.textContent = '0'.repeat(100); document.body.appendChild(probe);
  const ch = probe.getBoundingClientRect().width / 100; probe.remove();
  const content = r.width - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight)
    - parseFloat(s.borderLeftWidth) - parseFloat(s.borderRightWidth);
  const tokens = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--shep-w-num'));
  const head = document.querySelector('#ft_more button.label-wrap');
  const label = [...head.children].find((e) => !e.classList.contains('icon')) || head;
  const range = document.createRange(); range.selectNodeContents(label);
  const words = [...range.getClientRects()].filter((x) => x.width > 0);
  const last = words[words.length - 1], icon = head.querySelector('.icon').getBoundingClientRect();
  const em = parseFloat(getComputedStyle(head).fontSize);
  const hit = document.elementFromPoint(words[0].left + 2, (words[0].top + words[0].bottom) / 2);
  return { content, ch, tokens, inputWidth: r.width, gap: icon.left - last.right, em,
           hitIsToggle: !!hit && hit.closest('button.label-wrap') === head };
}"""


def test_fields_take_their_roles_width_and_an_accordions_mark_stays_by_its_title(tmp_path):
    """R-WIDTH (the owner's D12 of 2026-11-24): at 2560 x 1440 Fine-tune's Epochs box was about
    440 px wide for a two-digit number, and "More settings"' mark stood about 1100 px from its
    title. A number field now takes the short number's width (``--shep-w-num`` of its own font,
    in ``ch``), white space beside it allowed, and an accordion's mark lies within 1em after its
    title's words, the whole title row still the one toggle."""
    from tests.fixtures.browser import node_with_playwright, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    stops = [{"size": [2560, 1440], "page": "finetune", "focus": False}]
    seen = walk_state("first_use", tmp_path, stops, extra_js=_ROLE_WIDTH_JS)
    got = seen[0]["extra"]
    assert got["tokens"] and got["tokens"] > 0, got
    assert got["content"] <= got["tokens"] * got["ch"] + 1, got
    assert 0 <= got["gap"] <= got["em"], got
    assert got["hitIsToggle"], got


# --------------------------------------------------------------------------- the Datasets states (A17)
#: What a Datasets stop shows, read after its measure: the view shown (its main panel's id), the
#: words of the places a state is said in (the lists' places, the details, the footers' lines,
#: the build's place), whether D8's phrase is drawn, and each view's primary: drawn, enabled,
#: in view (its box inside the window, scrolled to as a reader scrolls).
_DS_FACTS_JS = r"""() => {
  const shown = (e) => !!e && e.getClientRects().length > 0 && getComputedStyle(e).visibility !== 'hidden';
  const words = (s) => [...document.querySelectorAll(s)].filter(shown)
    .map((e) => e.innerText.replace(/\s+/g, ' ').trim()).filter(Boolean).join(' | ');
  const main = ['#shep-ds-ws-main', '#shep-ds-src-main', '#shep-ds-ev-main']
    .find((s) => shown(document.querySelector(s))) || null;
  const primary = ['#shep-ds-use', '#shep-ds-src-get', '#shep-ds-build', '#shep-ds-ev-test',
                   '#shep-ds-ev-import', '#shep-ds-src-save']
    .map((s) => document.querySelector(s)).filter(shown).map((b) => {
      const r = b.getBoundingClientRect();
      return { id: b.id, enabled: !b.disabled, words: b.innerText.trim(),
               inWindow: r.left >= 0 && r.right <= innerWidth + 0.5 };
    });
  return { main, primary, d8: /Operator controls only/.test(document.querySelector('#shep-page-datasets, body').innerText),
           list: words('#shep-ds-table, #shep-ds-src-table, #shep-ds-ev-table, #shep-ds-ev-line'),
           details: words('#shep-ds-details, #shep-ds-src-details, #shep-ds-ev-details, #shep-ds-build-hd, #shep-ds-build-lead, #shep-ds-build-body .shep-ds-stages, #shep-ds-src-form, #shep-ds-ev-preview-out'),
           foot: words('#shep-ds-new-note, #shep-ds-both-note, #shep-ds-use-note, #shep-ds-side-note, #shep-ds-src-note, #shep-ds-build-note, #shep-ds-ev-open-why, #shep-ds-ev-import-note') };
}"""

#: **What each Datasets state must show**, by its stop's tag (`datasets_states.views`): words in
#: the list's place, the details' or the footers' lines (`_DS_FACTS_JS`), so each walked state
#: is the state it is named for, not a page that failed to reach it. A need line beside a
#: control a read-only viewer may not use gives way to D8's phrase (`_DS_OPERATOR_ONLY`).
_DS_SAYS = {
    "zero-workspaces": ("list", "No workspaces folder is set"),
    "zero-sources": ("list", "No source files folder is set"),
    "zero-evaluation": ("list", "No results registry is set"),
    "empty-workspaces": ("list", "No workspace in this folder yet"),
    "empty-sources": ("list", "None yet"),
    "empty-sources-mondo": ("details", "Files (0)"),
    "partial-workspaces": ("list", "serving reads this workspace"),
    "partial-served": ("details", "Data versions"),
    "partial-sources": ("details", "Unknown"),
    "partial-source-form": ("details", "One address a line"),
    "partial-build-form": ("details", "New workspace"),
    "partial-stale-preview": ("details", "This preview no longer matches the form"),
    "downloading-sources": ("foot", "Downloading 1 of 2: MONDO"),
    "downloading-workspaces": ("foot", "A source download is running"),
    "receiving-sources": ("list", "12.1 MB received"),
    "building-workspaces": ("details", "Load HPO"),
    "building-sources": ("foot", "A workspace build is running"),
    "failed-workspaces": ("details", "Not built"),
    "failed-sources": ("details", "Not kept"),
    "cancelled-workspaces": ("details", "Cancelled"),
    "cancelled-sources": ("foot", "Cancelled at"),
    "interrupted-workspaces": ("details", "Interrupted"),
    "interrupted-sources": ("foot", "Interrupted"),
}


_DS_OPERATOR_ONLY = ("downloading-workspaces", "building-sources")
#: **A09 in the walk**: while a download holds the data slot, Workspaces' own primary (Use for
#: training ›, which waits on nothing) stays pressable for an operator; only what waits on the
#: slot dims, with its need line (`_DS_SAYS`). (A file being sent from this computer held no
#: data slot either, its Get pressable, stage G4, until the browser upload was retired on
#: 2026-12-02.)
_DS_USABLE = {"downloading-workspaces": "shep-ds-use", "receiving-workspaces": "shep-ds-use"}


@pytest.fixture(scope="module")
def datasets_served(tmp_path_factory):
    """**The Datasets states' service** (A17): the dashboard as the API mounts it, served in
    this process (`served_page.served`) over the states' folders (`datasets_states.build_world`,
    once a module), so each test's state (`datasets_states.use_state`: its settings and the
    runner's answers) is what every request of its walk reads."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import node_with_playwright
    from tests.fixtures.datasets_states import build_world
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    world = build_world(tmp_path_factory.mktemp("ds-world"))
    with served(create_gradio_app(), **mount_options()) as base:
        yield {"world": world, "page": base[:-len("gradio_api")]}


def _datasets_states_params():
    from tests.fixtures.datasets_states import OPERATOR_STATES, STATES

    return [pytest.param(state, access, id=f"{state}-{access}")
            for access in ("operator", "read_only") for state in STATES
            if not (access == "read_only" and state in OPERATOR_STATES)]


@pytest.mark.parametrize("state, access", _datasets_states_params())
def test_every_datasets_state_at_every_layout_size_has_no_finding(state, access, datasets_served,
                                                                   tmp_path):
    """**A17: every state of Datasets rendered and measured** (INTERFACE_SPEC §5.6; the owner's
    A17: zero setup, empty sources, partial sources, an empty workspaces folder, a workspace with
    a model, one with results, downloading, building, failed, cancelled, interrupted, a long
    error, an unknown version, one- and two-line warnings, read-only), each of its views reached
    by acting on the page (`datasets_states.views`) and walked at every layout size
    (`browser.LAYOUT_SIZES`: the owner's windows, a laptop, the display floor, a large screen,
    one window under the floor, a landscape window that stacks and its turned twin, two portrait
    windows), as an operator and as a read-only viewer: no shared UI problem and no layout
    finding (`ui_problems`, `layout_problems`: nothing overlapping, cut, off its edge or out of
    view, one scroll region with its cue, every dimmed control's reason beside it), the focus
    walked at the owner's window and the floor (its cue at 3:1, nothing over a focused control),
    each view's primary drawn inside the window, and the words that name the state drawn where
    it is said (`_DS_SAYS`). A read-only viewer's walk shows D8's phrase in every state but
    zero setup, whose only controls wait on a folder; "receiving" (a total not declared) is an
    operator's only, and so are the forms, which a read-only viewer cannot open. (A file sent
    from this computer, being sent and sent, stage G4's states, left the walk with the browser
    upload on 2026-12-02.)"""
    import os

    from tests.fixtures.browser import (LAYOUT_SIZES, READ_ONLY_HEADERS, UI_RULES_UNFOCUSED,
                                        focus_measured, layout_problems, ui_problems, walk_ui)
    from tests.fixtures.datasets_states import FOCUS_SIZES, state_stops, use_state, views

    read_only = access == "read_only"
    shots = Path(os.environ.get("SHEP_DS_STATE_SHOTS") or tmp_path / "shots") / access
    shots.mkdir(parents=True, exist_ok=True)
    with use_state(state, datasets_served["world"]) as found:
        stops = state_stops(state, LAYOUT_SIZES, read_only=read_only, found=found)
        seen = walk_ui(datasets_served["page"], tmp_path, stops, shots=shots,
                       extra_js=_DS_FACTS_JS, headers=READ_ONLY_HEADERS if read_only else None)
    # The shared check at every window: no window is drawn larger than itself (LR2g), so the one
    # under the floor's height is held too (it was drawn as at the floor, its document scrolling).
    floor = seen
    # Its views walk no focus, its focus stops do (`datasets_states.state_stops`): each asked the
    # rules it measured (the recheck of LR1, R2-PROBE-1).
    problems = (ui_problems([s for s in floor if focus_measured(s)])
                + ui_problems([s for s in floor if not focus_measured(s)], rules=UI_RULES_UNFOCUSED)
                + layout_problems(seen, pages=("datasets",)))
    assert not problems, "\n".join(problems)
    tags = [tag for tag, _steps in views(state, read_only=read_only, found=found)]
    measured = {(s.get("tag"), s["size"]) for s in seen if "check" in s and "layout" in s["check"]}
    assert measured == {(tag, f"{w}x{h}") for tag in tags for w, h in LAYOUT_SIZES}, measured
    walked = {(s.get("tag"), s["size"]) for s in seen if s.get("focus", {}).get("n")}
    assert walked == {(tag, f"{w}x{h}") for tag in tags for w, h in FOCUS_SIZES}, walked
    for stop in seen:
        tag, facts = stop["tag"], stop["extra"]
        where = f"{tag} {stop['size']}"
        assert facts["main"], where
        assert all(p["inWindow"] for p in facts["primary"]), (where, facts["primary"])
        if tag in _DS_SAYS and not (read_only and tag in _DS_OPERATOR_ONLY):
            place, words = _DS_SAYS[tag]
            # Which stop and what it showed (checkpoint B: "building-workspaces 1850x960" read an
            # empty details' place twice in the states' sequence, never alone; three stops share
            # that name, so the stop's index, its screenshot and its view are named).
            assert words in facts[place], (where, place, facts[place], seen.index(stop), stop.get("shot"),
                                           facts["main"], facts["list"][:80])
        if read_only and state != "zero":
            assert facts["d8"], (where, facts)
        if not read_only:
            assert not facts["d8"], (where, facts)
            if tag in _DS_USABLE:
                assert [p["enabled"] for p in facts["primary"] if p["id"] == _DS_USABLE[tag]] == [True], \
                    (where, facts["primary"])
