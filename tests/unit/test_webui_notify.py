"""
Toasts through one entry point, and an unexpected exception said safely (LR2b)
==============================================================================
The WebUI skill's §9a, §9b and §11; docs/working/layout-robustness/PLAN.md §6
("How the mechanism is built", "Unexpected errors", "Checks").

- `src/webui/components/notify.py` is the one entry point over Gradio's toasts: no
  page calls ``gr.Info``, ``gr.Warning``, ``gr.Success`` or ``gr.Error`` itself; a
  caller names what happened and the entry point chooses the level, the words, the
  escaping and the time (Success and Info 10 s, Warning and Error until closed).
- An unexpected exception in a listener (`notify.guard_listeners`, at the mount) goes
  to the service log with its traceback; the event still answers with what the page
  knows (its line, where it has one), and a queued event raises an Error toast in the
  page's words; ``show_error`` is off, so Gradio shows no exception text of its own.
- Gradio's ``.toast-wrap`` sits under the header and moves off the control in use.

Module: tests/unit/test_webui_notify.py
"""
from __future__ import annotations

import ast
import inspect
import json
import logging
from pathlib import Path

import gradio as gr
import pytest

from src.webui.components import notify

ROOT = Path(__file__).resolve().parents[2]
WEBUI = ROOT / "src" / "webui"
#: An exception's text that must reach no reader: a server path and markup.
SECRET = "/home/secret/path/libvoyager.so: <img src=x onerror=alert(1)>"


# ---------------------------------------------------------------------------
# The entry point (part 1)
# ---------------------------------------------------------------------------
_TOASTS = {"Info", "Warning", "Success", "Error"}


def _toast_calls(path: Path) -> list[str]:
    """Each use of Gradio's toasts in `path`: ``gr.Info(…)`` and the like (a call, a raise or a
    name taken), an import of one of them from gradio, and Gradio's message function."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _TOASTS | {"log_message"} \
                and isinstance(node.value, ast.Name) and node.value.id in {"gr", "gradio", "helpers"}:
            found.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.value.id}.{node.attr}")
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("gradio"):
            for alias in node.names:
                if alias.name in _TOASTS | {"log_message"}:
                    found.append(f"{path.relative_to(ROOT)}:{node.lineno} import {alias.name}")
    return found


def test_no_page_calls_gradios_toasts_itself():
    """Every toast goes through `notify` (the skill's §9a): a page that called ``gr.Info``
    itself would choose its own level, words and time."""
    own = WEBUI / "components" / "notify.py"
    found = [hit for path in sorted(WEBUI.rglob("*.py")) if path != own for hit in _toast_calls(path)]
    assert found == []
    assert _toast_calls(own), "the entry point reaches Gradio's toasts"


def test_each_level_has_one_time_and_none_is_zero():
    """Success and Info close after the shared default (10 s); Warning and Error stay until
    closed (None, never 0, which Gradio closes at once). One time per level, so Gradio's timer,
    which closes a level's whole group, never closes an untimed toast with a timed one."""
    assert notify.DURATIONS == {notify.SUCCESS: 10.0, notify.INFO: 10.0,
                                notify.WARNING: None, notify.ERROR: None}
    assert notify.TIMED_SECONDS == 10.0
    assert 0 not in notify.DURATIONS.values()
    assert {kind.level for kind in notify.KINDS} == set(notify.LEVELS)


def test_what_happened_sets_the_level_and_the_words():
    """A caller names what happened, never a level: "request sent", "started" and "finished"
    are three kinds with three sets of words; at most two sentences, the place's in the second."""
    said = {kind.name: notify.words(notify.Event(kind, "training run gat-7", "Training"))
            for kind in notify.KINDS}
    assert said["finished"] == "Training run gat-7 finished. Open Training to see the result."
    assert said["failed"] == "Training run gat-7 did not finish. Open Training to see why."
    assert said["started"].startswith("Training run gat-7 started.")
    assert said["sent"].startswith("Training run gat-7 sent.")
    assert said["ended_early"].startswith("Training run gat-7 stopped before it finished.")
    assert len(set(said.values())) == len(said)
    for text in said.values():
        assert text.count(". ") <= 1 and text.endswith(".")
    assert notify.words(notify.Event(notify.SAVED, "the data locations")) \
        == "The data locations saved."
    levels = {kind.name: kind.level for kind in notify.KINDS}
    assert levels == {"finished": "success", "saved": "success", "started": "info",
                      "sent": "info", "stopped": "info", "ended_early": "warning",
                      "failed": "error"}


def test_every_value_in_a_toast_is_escaped_and_names_no_server_path():
    """``<img src=x onerror=…>`` comes out literal (escaped), and a server path in a caller's
    value is redacted as every page redacts it."""
    said = notify.words(notify.Event(notify.FAILED, f"run {SECRET}", "Training <b>x"))
    assert "<img" not in said and "&lt;img src=x onerror=alert(1)&gt;" in said
    assert "/home/secret" not in said and "a server path" in said
    assert "<b>" not in said and "Open Training &lt;b&gt;x to see why." in said


def test_announce_reaches_gradio_at_its_levels_time(monkeypatch):
    """Each level reaches its own Gradio function with its level's time; the Error level its
    message channel (no raise: the event's outputs are drawn with it)."""
    seen = []
    for name in ("Success", "Info", "Warning"):
        monkeypatch.setattr(gr, name, lambda message, duration=10, _n=name, **_: seen.append(
            (_n, message, duration)))
    monkeypatch.setattr(notify, "ERROR_CHANNEL", lambda message, duration: seen.append(
        ("Error", message, duration)))
    for kind in (notify.FINISHED, notify.STARTED, notify.ENDED_EARLY, notify.FAILED):
        notify.announce(notify.Event(kind, "run a"))
    assert [(n, d) for n, _m, d in seen] == [("Success", 10.0), ("Info", 10.0),
                                            ("Warning", None), ("Error", None)]


def test_a_toast_that_cannot_be_shown_breaks_nothing(monkeypatch, caplog):
    def broken(*_a, **_k):
        raise RuntimeError("no queue")

    monkeypatch.setattr(gr, "Success", broken)
    with caplog.at_level(logging.ERROR, logger=notify.__name__):
        assert notify.announce(notify.Event(notify.FINISHED, "run a")) == "Run a finished."
    assert "A toast could not be shown" in caplog.text


def test_gradios_error_channel_takes_the_error_level():
    """The Error level goes through Gradio's own message function with ``"error"`` (what
    ``gr.Warning`` calls with ``"warning"``): this Gradio's wire message takes it, and its
    browser client draws an error toast for it (the browser test below)."""
    from gradio.helpers import log_message
    from gradio.server_messages import LogMessage

    assert LogMessage(log="x", level="error", title="Error", duration=None).level == "error"
    assert {"message", "title", "level", "duration"} <= set(inspect.signature(log_message).parameters)
    assert notify.ERROR_CHANNEL is notify._error_channel


def test_gradios_toast_wrap_is_in_the_inventory_and_placed_by_the_shell():
    """``.toast-wrap`` is a Gradio-internal class the shell styles (the skill's §11 inventory):
    this Gradio still draws it, each toast as a ``role=status`` box with a Close button, and
    the shell's style sheet places it under the header and, marked, over the footer's top."""
    from src.webui import shell, style

    assets = Path(gr.__file__).parent / "templates" / "frontend" / "assets"
    css = "".join(p.read_text(encoding="utf-8") for p in assets.glob("statustracker-*.css"))
    js = "".join(p.read_text(encoding="utf-8") for p in assets.glob("statustracker-*.js"))
    assert ".toast-wrap" in css and "position:fixed" in css
    assert 'role="status" aria-live="polite" data-testid="toast-body"' in js
    assert '<button type="button" aria-label="Close" data-testid="toast-close"' in js
    assert ".toast-wrap {\n  top: calc(var(--shep-toast-top, 0px)" in style.SHELL_CSS
    assert 'html[data-shep-toasts="low"] .toast-wrap {' in style.SHELL_CSS
    assert "'data-shep-toasts'" in shell.SHELL_HEAD and "'--shep-toast-top'" in shell.SHELL_HEAD
    assert "#shep-help-bubble, .toast-wrap'" in shell.SHELL_HEAD    # a toast lays nothing out


def test_the_shells_script_declares_each_of_its_constants_once():
    """The toasts' place shares the shell's one script scope: its first version named its
    selector ``WRAP``, the name of the layout pass's own attribute, and every pass then threw in
    ``spans()`` before it measured the header (the header test at 1280 px found it unwrapped)."""
    import re
    from collections import Counter

    from src.webui import shell

    names = re.findall(r"(?:\bvar|,)\s+([A-Z][A-Z0-9_]*)\s*=", shell.SHELL_HEAD)
    assert names and [n for n, c in Counter(names).items() if c > 1] == []
    assert "TOAST_WRAP = '.toast-wrap'" in shell.SHELL_HEAD


# ---------------------------------------------------------------------------
# Unexpected errors (part 2)
# ---------------------------------------------------------------------------
def _probe_blocks():
    """A small page as the dashboard wires one: an act whose line shows its progress
    (`shell.progress_on`), an act with one HTML output, a select with several outputs, and a
    ``queue=False`` poll with one line; each raises an exception holding a server path."""
    from src.webui import shell

    def boom(*_args):
        raise ValueError(SECRET)

    with gr.Blocks() as demo:
        line = shell.plain_html("<p>ready</p>", elem_id="t-line")
        other = shell.plain_html("<p>other</p>", elem_id="t-other")
        kept = gr.State("kept")
        act = gr.Button("Act", elem_id="t-act")
        solo = gr.Button("Solo", elem_id="t-solo")
        many = gr.Button("Many", elem_id="t-many")
        poll = gr.Button("Poll", elem_id="t-poll")
        act.click(boom, None, [kept, line], **shell.progress_on(line))
        solo.click(boom, None, [other, kept], show_progress="hidden")
        many.click(boom, None, [line, other], show_progress="hidden")
        poll.click(boom, None, [line], queue=False, show_progress="hidden")
    return demo, line, other


def test_every_listener_is_guarded_once_with_its_name_and_signature():
    """The guard wraps each listener's function once, keeping its kind, name and signature
    (Gradio reads the signature for a ``gr.Request``); a second pass changes nothing."""
    def plain(request: gr.Request, value):
        return value

    async def coroutine(value):
        return value

    def generator(value):
        yield value

    with gr.Blocks() as demo:
        box = gr.Textbox()
        box.change(plain, box, box)
        box.submit(coroutine, box, box)
        box.blur(generator, box, box)
        box.focus(None, js="() => 1")
    assert notify.guard_listeners(demo) == 3
    assert notify.guard_listeners(demo) == 0
    fns = [f.fn for f in demo.fns.values() if f.fn is not None]
    assert [f.__name__ for f in fns] == ["plain", "coroutine", "generator"]
    assert list(inspect.signature(fns[0]).parameters) == ["request", "value"]
    assert inspect.iscoroutinefunction(fns[1]) and inspect.isgeneratorfunction(fns[2])
    assert all(inspect.unwrap(f) is not f for f in fns)


def test_an_unexpected_exception_is_logged_and_the_page_draws_what_it_knows(monkeypatch, caplog):
    """The listener's line (its progress line, else its one HTML output) draws the unexpected
    error's notice, every other output stays as it was, a queued event raises the Error toast
    in the page's words, and the exception's text reaches none of them: it goes to the
    service log with its traceback."""
    demo, line, other = _probe_blocks()
    toasts = []
    monkeypatch.setattr(notify, "toast", lambda level, message: toasts.append((level, message)))
    notify.guard_listeners(demo)
    act, solo, many, poll = list(demo.fns.values())
    with caplog.at_level(logging.ERROR, logger=notify.__name__):
        kept, drawn = act.fn()
        solo_drawn, solo_kept = solo.fn()
        many_out = many.fn()
        polled = poll.fn()
    skip = gr.skip()
    assert kept == skip and solo_kept == skip and many_out == [skip, skip]
    for html in (drawn, solo_drawn, polled):
        assert html == notify.unexpected_html()
        assert 'role="alert"' in html and "Unexpected error while processing." in html
        assert "Check the job state or refresh the page to confirm the result." in html
    assert toasts == [("error", "Unexpected error while processing. The page shows what is known.")] * 2 \
        + [("error", "Unexpected error while processing. Check the job state or refresh the page "
                     "to confirm the result.")]                         # the poll is queue=False
    said = repr([drawn, solo_drawn, many_out, polled, toasts])
    assert "secret" not in said and "onerror" not in said and "Nothing" not in said
    assert caplog.text.count("Unexpected error in the listener") == 4
    assert caplog.text.count(SECRET) >= 4 and "Traceback" in caplog.text


def test_a_gradio_error_and_an_answer_pass_the_guard_unchanged():
    def said(value):
        if value == "refuse":
            raise gr.Error("Refused by design.")
        return f"<p>{value}</p>"

    with gr.Blocks() as demo:
        box = gr.Textbox()
        out = gr.HTML()
        box.change(said, box, out)
    notify.guard_listeners(demo)
    (fn,) = [f.fn for f in demo.fns.values()]
    assert fn("ok") == "<p>ok</p>"
    with pytest.raises(gr.Error):
        fn("refuse")


def test_the_mount_hides_gradios_exception_text_and_guards_every_listener(monkeypatch, tmp_path):
    """``show_error`` off (Gradio's own toast showed ``str(exc)``, a server path included) and
    every listener of the mounted dashboard guarded (`app.mount_dashboard`)."""
    from fastapi import FastAPI

    from src.webui import app as webui_app
    from tests.fixtures.registered_cohort import write_demo_workspace

    assert webui_app.mount_options()["show_error"] is False
    write_demo_workspace(tmp_path / "root" / "demo")
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path / "root"))
    blocks = webui_app.mount_dashboard(FastAPI())
    fns = [f.fn for f in blocks.fns.values() if f.fn is not None]
    assert fns and all(getattr(f, notify.GUARDED, False) for f in fns)


#: Clicks each control of `_probe_blocks`, reads the toasts, the lines and the focus.
_PROBE_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const [url] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1280, height: 720 } })).newPage();
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForSelector('#t-act');
  const out = {};
  for (const id of ['t-act', 't-solo', 't-many', 't-poll']) {
    await page.evaluate(() => document.querySelectorAll('.toast-wrap [data-testid="toast-close"]').forEach((b) => b.click()));
    await page.waitForTimeout(700);
    await page.click('#' + id);
    await page.waitForTimeout(1800);
    out[id] = await page.evaluate(() => ({
      toasts: [...document.querySelectorAll('.toast-wrap [data-testid="toast-body"]')].map((t) => ({
        cls: t.className, role: t.getAttribute('role'), text: t.innerText })),
      line: document.querySelector('#t-line').innerText, other: document.querySelector('#t-other').innerText,
      imgs: document.querySelectorAll('.toast-wrap img, #t-line img, #t-other img').length,
      focused: document.activeElement ? document.activeElement.id : null,
      page: document.body.innerText }));
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def _said(text: str) -> str:
    """Words as drawn, each run of spaces one plain space (a mark's own space is a thin one)."""
    return " ".join(text.split())


def test_in_a_browser_an_unexpected_exception_shows_no_text_of_its_own(tmp_path):
    """**The regression** (PLAN §6: with Gradio's default ``show_error`` the probe's toast
    showed the exception's text, an unredacted server path; fails on 85828a3, whose mount
    left it on and guarded nothing). Served with the dashboard's mount options and guard, in
    Chromium: a queued act raising an exception that holds a server path and markup draws the
    unexpected-error notice in its line and raises one Error toast in the page's words
    (``role=status``), its text nowhere; focus stays on the control; a ``queue=False`` poll
    raises no toast and draws the notice in its line."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    demo, _line, _other = _probe_blocks()
    notify.guard_listeners(demo)
    with served(demo, **mount_options()) as base:
        seen = run_node(_PROBE_JS, tmp_path, base[:-len("gradio_api")])
    for id_, step in seen.items():
        assert "secret" not in step["page"] and "onerror" not in step["page"], id_
        assert step["imgs"] == 0 and step["focused"] == id_, (id_, step)
    for id_ in ("t-act", "t-solo", "t-many"):
        (toast,) = seen[id_]["toasts"]
        assert "error" in toast["cls"] and toast["role"] == "status", toast
        assert "Unexpected error while processing." in toast["text"], toast
    assert _said(seen["t-act"]["line"]).startswith("✕ Unexpected error while processing."), seen["t-act"]
    assert "Check the job state or refresh the page" in seen["t-solo"]["other"]
    assert seen["t-many"]["line"] == seen["t-solo"]["line"]           # many outputs: none drawn
    assert seen["t-poll"]["toasts"] == []
    assert _said(seen["t-poll"]["line"]).startswith("✕ Unexpected error while processing."), seen["t-poll"]


#: The pilots' pages, each with an act made to raise (the test's own fault): Training's Start
#: (top right), Datasets' Use for training › (bottom right) and Models' search (left). After the
#: Error toast: what lies under each toast (`elementsFromPoint`, the toasts' own boxes), where
#: the focus is, the page's line, and the toast closed from its Close button by the keyboard.
#: With a third argument, a screenshot of each stop goes there (the evidence harness).
PLACE_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const [url, shots] = process.argv.slice(2);
  const browser = await chromium.launch();
  const out = {};
  const UNDER = `(sel) => {
    const els = typeof sel === 'string' ? [...document.querySelectorAll(sel)] : sel;
    return els.filter((el) => { const r = el.getBoundingClientRect(); if (!r.width || !r.height) return false;
      const pts = [[r.left + r.width / 2, r.top + r.height / 2], [r.left + 2, r.top + 2], [r.right - 2, r.top + 2],
                   [r.left + 2, r.bottom - 2], [r.right - 2, r.bottom - 2]];
      return pts.some(([x, y]) => document.elementsFromPoint(x, y).some((e) => e.closest('[data-testid="toast-body"]'))); })
      .map((el) => el.id || el.className || el.tagName); }`;
  for (const [w, h] of [[1850, 960], [1280, 720]]) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1 })).newPage();
    await page.goto(url, { waitUntil: 'load' });
    await page.waitForSelector('#shep-chips .shep-chips', { timeout: 60000 });
    await page.waitForTimeout(2000);
    const open = async (p) => {
      await page.click('#shep-tab-research-button', { force: true });
      await page.click(`#shep-page-${p}-button`, { force: true });
      await page.waitForSelector(`#shep-page-${p}-button[aria-selected="true"]`);
      await page.waitForTimeout(2500);
    };
    const stop = async (name, raiser, act) => {
      await act();
      await page.waitForSelector('.toast-wrap [data-testid="toast-body"]', { timeout: 30000 });
      await page.waitForTimeout(1500);
      const seen = await page.evaluate(([raiserSel, under]) => {
        const u = eval(under);
        const focused = document.activeElement;
        return {
          toasts: [...document.querySelectorAll('.toast-wrap [data-testid="toast-body"]')].map((t) => ({
            cls: t.className, role: t.getAttribute('role'), live: t.getAttribute('aria-live'), text: t.innerText })),
          under: { chips: u('#shep-chips .shep-chips, #shep-nav .right-tab-group [role="tab"]'), raiser: u(raiserSel),
                   focused: focused && focused !== document.body ? u([focused]) : [] },
          focused: focused ? (focused.id || focused.closest('[id]')?.id || focused.tagName) : null,
          place: document.documentElement.getAttribute('data-shep-toasts'),
          wrap: (() => { const r = document.querySelector('.toast-wrap [data-testid="toast-body"]').getBoundingClientRect();
                         return [r.left, r.top, r.right, r.bottom].map(Math.round); })(),
          text: document.body.innerText };
      }, [raiser, UNDER]);
      if (shots) { await page.screenshot({ path: `${shots}/${name}_${w}x${h}.png` }); }
      const close = await page.$('.toast-wrap [data-testid="toast-close"]');
      seen.closeTab = await close.evaluate((b) => b.tabIndex);
      await close.focus();
      await page.keyboard.press('Enter');
      await page.waitForTimeout(900);
      seen.after = await page.evaluate(() => ({ toasts: document.querySelectorAll('.toast-wrap [data-testid="toast-body"]').length,
                                                text: document.body.innerText }));
      out[`${name}_${w}x${h}`] = seen;
    };
    await open('training');
    if (await page.$eval('#shep-train-start', (b) => b.disabled)) {
      await page.click('#shep-train-dataset input', { force: true });
      await page.waitForSelector('ul[role="listbox"] li', { timeout: 10000 });
      await page.click('ul[role="listbox"] li >> nth=0');
      await page.waitForTimeout(2500);
    }
    await stop('training', '#shep-train-start', () => page.click('#shep-train-start'));
    await open('datasets');
    await page.click('#shep-ds-table tbody tr >> nth=0').catch(() => {});
    await page.waitForTimeout(2000);
    await stop('datasets', '#shep-ds-use', () => page.click('#shep-ds-use'));
    await open('models');
    await stop('models', '#shep-models-research-search textarea, #shep-models-research-search input',
               async () => { await page.click('#shep-models-research-search textarea, #shep-models-research-search input');
                             await page.keyboard.type('x'); });
    await page.context().close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def raising_acts(monkeypatch) -> None:
    """The fault this test (and its evidence harness) makes, once the dashboard is built: three
    real acts raise an exception holding a server path and markup, past their own checks
    (Start's run start, Use for training's page switch, the model list's search)."""
    from src.webui import shell
    from src.webui.components import model_list, training_console

    def boom(*_args, **_kwargs):
        raise ValueError(SECRET)

    real_go = shell.PageContext.go
    monkeypatch.setattr(training_console, "start_from_one_reading", boom)
    monkeypatch.setattr(shell.PageContext, "go", staticmethod(
        lambda page: boom() if page == "training" else real_go(page)))
    monkeypatch.setattr(model_list, "ListClock", boom)


def test_on_the_pilots_a_toast_covers_no_chip_nor_the_control_in_use(monkeypatch, tmp_path):
    """**The toasts' place** (the skill's §9a; PLAN §6's checks; at 85828a3 Gradio's own top
    right put them over row 1's chips and ⚙ Settings). On Training, Datasets and Models at
    1850 x 960 and 1280 x 720, an act that raises: one Error toast (``role=status``) in the
    page's words, no exception text on the page; under it no header chip, no Settings, not
    the control that raised it and not the focused one (each point of theirs read with
    `elementsFromPoint`); the focus where the reader left it; its Close button in the tab
    order and working from the keyboard; closed, the page's own line still says what it
    knows."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.registered_cohort import write_demo_workspace
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    write_demo_workspace(tmp_path / "root" / "demo")
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path / "root"))
    demo = create_gradio_app()
    raising_acts(monkeypatch)            # after the build: the list's clock is built with it
    notify.guard_listeners(demo)
    with served(demo, **mount_options()) as base:
        seen = run_node(PLACE_JS, tmp_path, base[:-len("gradio_api")], timeout=600)
    assert len(seen) == 6
    for stop, step in seen.items():
        (toast,) = step["toasts"]
        assert "error" in toast["cls"] and toast["role"] == "status", (stop, toast)
        assert toast["text"].endswith("Unexpected error while processing. The page shows what is known.") \
            or "Check the job state or refresh the page" in toast["text"], (stop, toast)
        assert step["under"] == {"chips": [], "raiser": [], "focused": []}, (stop, step["under"], step["wrap"])
        assert "secret" not in step["text"] and "onerror" not in step["text"], stop
        assert step["closeTab"] >= 0 and step["after"]["toasts"] == 0, stop
    for size in ("1850x960", "1280x720"):
        training = seen[f"training_{size}"]
        assert training["focused"] == "shep-train-start"
        assert "Unexpected error while processing." in training["after"]["text"]   # the run bar's notice
        assert seen[f"datasets_{size}"]["focused"] == "shep-ds-use"


# ---------------------------------------------------------------------------
# Jobs that change while the reader is elsewhere (part 3)
# ---------------------------------------------------------------------------
def _job(key: str) -> str:
    return f"Training run {key}"


DESCRIBE = notify.job_event(_job, "Training")


def test_a_change_is_announced_once_when_it_has_happened_and_the_reader_is_elsewhere():
    """The first reading announces nothing; a state the record reached is announced once (a
    second reading of it, a poll, raises nothing); a state that is no event (running, a stop
    asked for) raises none; on the job's own page the change is the page's, no toast; a
    reading with no marks keeps the ones seen."""
    marks = notify.job_marks
    seen, said = notify.changes(marks({"a": "completed", "b": "running"}), None, "models",
                                page="training", describe=DESCRIBE)
    assert said == [] and seen == {"a": "completed", "b": "running"}       # the first reading
    seen, said = notify.changes(marks({"a": "completed", "b": "stopping"}), seen, "models",
                                page="training", describe=DESCRIBE)
    assert said == []                                                   # a stop asked for: no event
    seen, said = notify.changes(marks({"a": "completed", "b": "failed", "c": "completed"}), seen,
                                "models", page="training", describe=DESCRIBE)
    assert [(e.kind, e.subject) for e in said] == [(notify.FAILED, "Training run b"),
                                                   (notify.FINISHED, "Training run c")]
    again, said = notify.changes(marks(seen), seen, "models", page="training", describe=DESCRIBE)
    assert said == [] and again == seen                                 # read again: nothing
    seen, said = notify.changes(marks({**seen, "d": "completed"}), seen, "training",
                                page="training", describe=DESCRIBE)
    assert said == [] and seen["d"] == "completed"                      # on its own page
    assert notify.changes("", seen, "models", page="training", describe=DESCRIBE) == (seen, [])
    assert notify.changes("not json", seen, "models", page="training", describe=DESCRIBE)[1] == []
    stopped = notify.changes(marks({"e": "cancelled"}), {}, "models", page="training",
                             describe=DESCRIBE)[1]
    assert [e.kind.level for e in stopped] == [notify.WARNING]


def test_the_marks_change_only_when_a_state_does():
    assert notify.job_marks({"b": "running", "a": "completed"}) \
        == notify.job_marks({"a": "completed", "b": "running"}) == '{"a":"completed","b":"running"}'
    assert notify.read_marks(notify.job_marks({1: "failed"})) == {"1": "failed"}


def test_the_away_notices_add_one_queued_listener_on_the_marks_change_only():
    """One hidden component the poll writes, one ``gr.State`` of what this session saw, one
    queued listener on the marks' change (no timer, no poll of its own, no poll made queued),
    showing no progress anywhere."""
    with gr.Blocks() as demo:
        location = gr.State("models")
        marks = notify.away_notices(page="training", location=location, describe=DESCRIBE)
    (listener,) = demo.fns.values()
    assert isinstance(marks, gr.Textbox) and marks.visible is False
    assert listener.queue is True and listener.targets == [(marks._id, "change")]
    assert listener.inputs[0] is marks and listener.inputs[2] is location
    assert listener.show_progress == "hidden" and listener.show_progress_on == []
    assert listener.trigger_mode == "always_last" and listener.concurrency_limit is None


#: A stub job record (a JSON file the script writes) polled by a ``queue=False`` timer, as a
#: page's poll reads its job record; the session's location moved by two buttons.
def _away_blocks(record: Path):
    from src.webui import shell

    def poll():
        job = json.loads(record.read_text(encoding="utf-8"))
        return (f'<p>Job {job["id"]}: {job["status"]}</p>',
                notify.job_marks({job["id"]: job["status"]}))

    with gr.Blocks() as demo:
        location = gr.State("models")
        gr.Textbox(label="Notes", elem_id="t-field")
        go_training = gr.Button("Training", elem_id="t-go-training")
        go_models = gr.Button("Models", elem_id="t-go-models")
        line = shell.plain_html("", elem_id="t-job")
        marks = notify.away_notices(page="training", location=location, describe=DESCRIBE)
        go_training.click(lambda: "training", None, location)
        go_models.click(lambda: "models", None, location)
        gr.Timer(0.5).tick(poll, None, [line, marks], queue=False, show_progress="hidden",
                           show_progress_on=[])
    return demo


#: The record moves through its states while the script reads the page: every toast that
#: appears is counted as it appears (a MutationObserver), with the time.
AWAY_JS = r"""
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const [url, record, shots] = process.argv.slice(2);
  const write = (id, status) => fs.writeFileSync(record, JSON.stringify({ id, status }));
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1280, height: 720 } })).newPage();
  await page.addInitScript(() => {
    window.__seen = [];
    new MutationObserver((records) => {
      for (const r of records) for (const n of r.addedNodes) {
        if (n.nodeType !== 1) continue;
        for (const t of [n, ...n.querySelectorAll('[data-testid="toast-body"]')]) {
          if (t.matches && t.matches('[data-testid="toast-body"]')) {
            window.__seen.push({ at: Math.round(performance.now()), cls: t.className, role: t.getAttribute('role'),
                                 text: t.innerText });
          }
        }
      }
    }).observe(document, { childList: true, subtree: true });
  });
  const out = {};
  const read = async () => page.evaluate(() => ({
    seen: window.__seen.map((s) => ({ ...s })), shown: [...document.querySelectorAll('.toast-wrap [data-testid="toast-body"]')]
      .map((t) => ({ cls: t.className, text: t.innerText })), job: document.querySelector('#t-job').innerText,
    focused: document.activeElement ? document.activeElement.id || document.activeElement.closest('[id]')?.id : null }));
  const shoot = async (name) => { if (shots) await page.screenshot({ path: `${shots}/${name}.png` }); };
  write('a', 'running');
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForFunction(() => /Job a: running/.test(document.querySelector('#t-job')?.innerText || ''));
  write('a', 'completed');            // finished before this page was read: no event for it
  await page.reload({ waitUntil: 'load' });
  await page.waitForFunction(() => /Job a: completed/.test(document.querySelector('#t-job')?.innerText || ''));
  await page.waitForTimeout(2000);
  out.first = await read();
  write('b', 'running');
  await page.waitForTimeout(1500);
  await page.click('#t-field textarea, #t-field input');
  write('b', 'completed');
  await page.waitForSelector('.toast-wrap [data-testid="toast-body"]', { timeout: 15000 });
  await page.waitForTimeout(800);
  await shoot('away_success');
  out.finished = await read();
  await page.waitForTimeout(3000);   // six more polls of the same record
  out.polled = await read();
  await page.waitForTimeout(8000);   // past the Success's 10 s
  out.timed = await read();
  await page.click('#t-go-training'); await page.waitForTimeout(1500);
  await page.click('#t-go-models'); await page.waitForTimeout(2000);
  out.returned = await read();
  write('c', 'running'); await page.waitForTimeout(1500);
  write('c', 'failed');
  await page.waitForTimeout(2000);
  write('d', 'running'); await page.waitForTimeout(1500);
  write('d', 'stopped');
  await page.waitForTimeout(2500);
  await shoot('away_error_and_warning');
  out.failed = await read();
  await page.waitForTimeout(11000);  // past 10 s: Warning and Error stay
  out.stays = await read();
  const record_before = fs.readFileSync(record, 'utf8');
  const close = await page.$('.toast-wrap [data-testid="toast-body"].warning [data-testid="toast-close"]');
  out.closeTab = await close.evaluate((b) => b.tabIndex);
  await close.focus();
  await page.keyboard.press('Enter');
  await page.waitForTimeout(1500);
  out.closed = await read();
  out.recordKept = fs.readFileSync(record, 'utf8') === record_before;
  await page.click('#t-go-training'); await page.waitForTimeout(1500);
  write('e', 'running'); await page.waitForTimeout(1500);
  write('e', 'completed'); await page.waitForTimeout(2500);
  out.onItsPage = await read();
  await page.reload({ waitUntil: 'load' });
  await page.waitForFunction(() => /Job e: completed/.test(document.querySelector('#t-job')?.innerText || ''));
  await page.waitForTimeout(2500);
  out.refreshed = await read();
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_in_a_browser_a_job_that_changed_elsewhere_is_announced_once(tmp_path):
    """**The away notices on a small harness** (PLAN §6's checks), in Chromium: a stub job
    record polled by a ``queue=False`` timer, the reader on another page. Nothing at the first
    read (a record already finished when the page loads, then a reload); a finish read while
    away: one Success toast (``role=status``) in the page's words, focus left where it was, no
    second one over six more polls, closed by itself after 10 s; nothing on a return to the page;
    a failure: an Error toast and a stop: a Warning, both still there after 10 s; the Warning
    closed from the keyboard, the record and the page's job line as they were; a change read on
    the job's own page: no toast; a refresh: nothing."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    record = tmp_path / "job.json"
    record.write_text('{"id": "a", "status": "running"}', encoding="utf-8")
    demo = _away_blocks(record)
    notify.guard_listeners(demo)
    with served(demo, **mount_options()) as base:
        seen = run_node(AWAY_JS, tmp_path, base[:-len("gradio_api")], str(record), timeout=300)
    assert seen["first"]["seen"] == []
    (finished,) = seen["finished"]["seen"]
    assert "success" in finished["cls"] and finished["role"] == "status"
    assert finished["text"].endswith("Training run b finished. Open Training to see the result.")
    assert seen["finished"]["focused"] == "t-field"
    assert seen["polled"]["seen"] == seen["finished"]["seen"]          # no poll raised it again
    assert seen["timed"]["shown"] == []                                # Success closed by itself
    assert seen["returned"]["seen"] == seen["finished"]["seen"]
    new = seen["failed"]["seen"][1:]
    assert [s["cls"].split()[1] for s in new] == ["error", "warning"], new
    assert new[0]["text"].endswith("Training run c did not finish. Open Training to see why.")
    assert new[1]["text"].endswith("Training run d stopped before it finished. Open Training to see why.")
    assert sorted(s["cls"].split()[1] for s in seen["stays"]["shown"]) == ["error", "warning"]
    assert seen["closeTab"] >= 0 and seen["recordKept"]
    assert [s["cls"].split()[1] for s in seen["closed"]["shown"]] == ["error"]
    assert seen["closed"]["job"] == seen["stays"]["job"] == "Job d: stopped"
    assert len(seen["onItsPage"]["seen"]) == 3                         # read on its own page
    assert seen["refreshed"]["seen"] == []
