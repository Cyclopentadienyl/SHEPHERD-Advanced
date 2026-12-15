"""
The Workspaces details' place under answers that arrive late (checkpoint B's B1)
================================================================================
Codex's review of 4b0e5b83 (B1, P2): on Datasets › Workspaces, while a build ran, the right
column could vanish (the list full width, nothing beside it; an operator found the build again
with "Show it ›") or keep a workspace's details instead of the build. The page's tick hands a
change of the build to a redraw that reads the place on the server; when that redraw ran before
the page's opening moved the place to the build and its answer reached the page after the
opening's own (the browser applies an answer once its join is answered, whatever order the
server ran them in), it switched the panels back to the details, and the package panel's answer
then hid the details without drawing the build. That intermittent finding of the Datasets
states walk (``building-read_only``) is this.

**Each case here fixes the order** on the real page, as the dashboard mounts it: a join is held
(its request, or its answer while the server runs it) and let go when the page has drawn the
answers it waits for, each listener found by what triggers it and what it writes (the page's
Gradio config: the build's lead, the package panel's lead, the view switch), never by a number,
a time or a size. After every answer is drawn the case reads which of the three right panels
shows, the job and stage drawn in it, and the openers' lines; then the runner's job moves on a
stage, the tick hands it over, and the page is read again.

**A held answer's run is read off the server's queue** (`_queue_ran`), never off the page's event
stream: Gradio's client opens that stream only once one of its joins is answered, so while the held
answer is the page's only join the stream stays shut and the run is never seen there. Run alone,
the Close case waited on it in vain; after ``package-operator-late_end`` other pages' watchers
happened to open it (the full run of ca6af7f5, 2026-12-15).

Module: tests/unit/test_webui_datasets_place.py
"""
from __future__ import annotations

import json
import threading
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest

#: The page's script: one case in a fresh browser, at the owner's window.
_LATE_JS = r"""
const { chromium } = require('playwright');
const fs = require('fs');
const QUEUE_JS = __QUEUE_JS__;
const READ_ONLY = __READ_ONLY__;
(async () => {
  const [base, dir, kind, who, scenario, shot] = process.argv.slice(2);
  const browser = await chromium.launch();
  const context = await browser.newContext({ viewport: { width: 1850, height: 960 },
    deviceScaleFactor: 1, ...(who === 'read_only' ? { extraHTTPHeaders: READ_ONLY } : {}) });
  const page = await context.newPage();
  await page.addInitScript(QUEUE_JS);
  const out = { steps: [] };
  // **A hold**: the first join of listener `fn` asked after it is armed. 'request': the join is
  // kept from the server until released; 'answer': the server takes it (and runs it in the
  // page's queue) while its answer is kept from the page until released.
  const rules = [];
  const arm = (fn, mode) => {
    const r = { fn, mode, used: false, event: null };
    r.seen = new Promise((res) => { r.mark = res; });
    r.gate = new Promise((res) => { r.release = res; });
    rules.push(r);
    return r;
  };
  await page.route('**/queue/join*', async (route) => {
    let body = {};
    try { body = route.request().postDataJSON() || {}; } catch (e) { body = {}; }
    const r = rules.find((x) => !x.used && x.fn === body.fn_index);
    if (!r) { return route.continue(); }
    r.used = true;
    if (r.mode === 'request') { r.mark(); await r.gate; return route.continue(); }
    const answer = await route.fetch();
    let event = null;
    try { event = (await answer.json()).event_id; } catch (e) { event = null; }
    // Said, never waited on (Codex's recheck of 116ce00c): a join the server did not take, or
    // took without an event id of its own form (Gradio's uuid4 hex), has no run to wait for.
    if (!answer.ok()) {
      r.problem = `the held join of listener ${r.fn} was answered ${answer.status()}, not a success`;
    } else if (typeof event !== 'string' || !/^[0-9a-f]{32}$/.test(event)) {
      r.problem = `the held join of listener ${r.fn} answered no valid event id: ${JSON.stringify(event)}`;
    } else {
      r.event = event;
    }
    r.mark();
    await r.gate;
    return route.fulfill({ response: answer });
  });
  // The server has run the held answer's event: asked of the test's watcher (`_queue_ran`), which
  // writes `ran-<event>` once the server's queue has dropped it. Never the page's event stream:
  // Gradio's client opens it only once one of its joins is answered, and the held one may be the
  // page's only join.
  const ran = async (r) => {
    if (r.problem || !r.event) {
      throw new Error(r.problem || `listener ${r.fn}'s held join has no answer to wait on`);
    }
    fs.writeFileSync(`${dir}/ask-${r.event}`, '');
    const until = Date.now() + 30000;
    while (!fs.existsSync(`${dir}/ran-${r.event}`)) {
      if (Date.now() > until) { throw new Error(`the server did not run event ${r.event} in 30 s`); }
      await new Promise((res) => setTimeout(res, 20));
    }
  };
  // **Drawn**: every request of the page's own answered and drawn, but the joins `held` keeps
  // (the walk's idle, `QUEUE_JS`' `held`: ten frames in a row with nothing asked or answered,
  // and as long as ten take at 60 a second).
  const calm = async (held) => {
    await page.evaluate(() => { window.__shepCalm = null; });
    await page.waitForFunction((heldFns) => {
      const q = window.__shepQueue, now = performance.now();
      const quiet = q.directs.every((d) => d.background) && document.fonts.status === 'loaded'
        && q.joins.every((j) => j.background || (j.event_id === null && heldFns.includes(j.fn_index))
                         || (j.event_id !== null && j.event_id in q.done));
      const w = window.__shepCalm;
      if (!w || !quiet || w.at !== q.ownAt) {
        window.__shepCalm = { at: q.ownAt, frames: 0, from: now };
        return false;
      }
      w.frames += 1;
      return w.frames >= 10 && now - w.from >= 10 * 1000 / 60;
    }, held, { polling: 'raf', timeout: 60000 });
  };
  const facts = () => page.evaluate(() => {
    const vis = (id) => { const e = document.getElementById(id); return !!e && e.getClientRects().length > 0; };
    const words = (sel) => { const e = document.querySelector(sel); return e ? e.textContent.replace(/\s+/g, ' ').trim() : ''; };
    const current = (sel) => {
      const li = Array.from(document.querySelectorAll(sel + ' li')).find((x) => x.querySelector('.shep-spinner'));
      return li ? li.textContent.replace(/\s+/g, ' ').trim() : null;
    };
    const button = (id) => {
      const b = document.getElementById(id);
      return b && b.getClientRects().length ? { enabled: !b.disabled, words: b.textContent.trim() } : null;
    };
    const on = document.querySelector('#shep-ds-view input:checked');
    const row = document.querySelector('#shep-ds-table tr.shep-on');
    return {
      view: on ? on.value : null,
      shown: ['shep-ds-ws-side', 'shep-ds-build-panel', 'shep-ds-pkg-panel'].filter(vis),
      sources: vis('shep-ds-src-main'),
      build: { head: words('#shep-ds-build-hd'), stage: current('#shep-ds-build-lead'),
               job: words('#shep-ds-build-lead').includes('hpo-2026-11'),
               cancel: button('shep-ds-build-cancel') },
      pkg: { head: words('#shep-ds-pkg-hd'), stage: current('#shep-ds-pkg-lead'),
             job: words('#shep-ds-pkg-lead').includes('demo-20261202'),
             cancel: button('shep-ds-pkg-cancel'), close: button('shep-ds-pkg-close') },
      details: words('#shep-ds-details').slice(0, 120),
      selected: row ? row.getAttribute('data-key') : null,
      lines: words('#shep-ds-new-note') + ' | ' + words('#shep-ds-both-note') + ' | '
        + words('#shep-ds-export-note'),
      acts: Array.from(document.querySelectorAll('#shep-ds-ws-main [data-act], #shep-ds-ws-side [data-act]'))
        .filter((b) => b.getClientRects().length).map((b) => b.getAttribute('data-act')),
      d8: /Operator controls only/.test(document.querySelector('#shep-page-datasets').innerText),
    };
  });
  const read = async (name) => { out.steps.push([name, await facts()]); };
  // The runner's job moves on a stage (the test's flag file): the tick hands it over.
  const move = () => fs.writeFileSync(dir + '/advance', '');
  // ...and the place's lead draws the new stage, whichever panel holds it.
  const moved = () => page.waitForFunction(([sel, w]) => Array.from(document.querySelectorAll(sel + ' li'))
    .some((li) => li.querySelector('.shep-spinner') && li.textContent.includes(w)),
    kind === 'package' ? ['#shep-ds-pkg-lead', 'Read them back'] : ['#shep-ds-build-lead', 'Read the annotations'],
    { timeout: 30000 });

  await page.goto(base);
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  // **The listeners, by what triggers them and what they write** (the page's Gradio config).
  const ids = await page.evaluate(() => {
    const cfg = window.gradio_config;
    const comp = (elem) => (cfg.components.find((c) => c.props && c.props.elem_id === elem) || {}).id;
    const deps = cfg.dependencies;
    const byId = new Map(deps.map((d) => [d.id, d]));
    const root = (d) => {
      for (let i = 0; d && d.trigger_after !== null && d.trigger_after !== undefined && i < 100; i++) {
        d = byId.get(d.trigger_after);
      }
      return d;
    };
    const writes = (d, elem) => (d.outputs || []).includes(comp(elem));
    const on = (d, elem, event) => (d.targets || []).some(([id, ev]) => id === comp(elem) && ev === event);
    const one = (pred, what) => {
      const found = deps.filter(pred);
      if (found.length !== 1) { throw new Error(`${what}: ${found.length} listeners`); }
      return found[0].id;
    };
    // The opening's build step: it writes the build's lead, in a chain whose first step writes
    // the view switch (the page's opening; a view chosen is that switch's own input).
    const openBuild = one((d) => writes(d, 'shep-ds-build-lead') && d.trigger_after !== null
                          && d.trigger_after !== undefined && writes(root(d), 'shep-ds-view'),
                          'the opening build step');
    return {
      tickBuild: one((d) => on(d, 'shep-ds-build-handoff', 'change') && writes(d, 'shep-ds-build-lead'),
                     "the tick's build redraw"),
      tickPkg: one((d) => on(d, 'shep-ds-pkg-handoff', 'change') && writes(d, 'shep-ds-pkg-lead'),
                   "the tick's package redraw"),
      openBuild,
      openPkg: one((d) => d.trigger_after === openBuild && writes(d, 'shep-ds-pkg-lead'),
                   'the opening package step'),
    };
  });
  const tickFn = kind === 'package' ? ids.tickPkg : ids.tickBuild;
  const openFn = kind === 'package' ? ids.openPkg : ids.openBuild;
  const order = ['late_mid', 'late_end'].includes(scenario) ? scenario : 'normal';
  // **The page opens on Workspaces while the job runs**, the tick's redraw run by the server
  // before the opening's step for the job's panel (whose join is kept until then): it reads the
  // place before the opening moves it to the job.
  const open = arm(openFn, 'request');
  const tick = arm(tickFn, 'answer');
  const after = order === 'late_mid' ? arm(ids.openPkg, 'request') : null;
  await page.click('#shep-tab-research-button', { force: true });
  await page.click('#shep-page-datasets-button', { force: true });
  await tick.seen;
  await ran(tick);
  if (order === 'normal') {
    // Its answer drawn first, then the opening's.
    tick.release();
    await calm([openFn]);
    open.release();
    await calm([]);
  } else if (order === 'late_mid') {
    // Drawn between the opening's build step and its package step: the package step is asked
    // once the build step's answer is drawn, and kept until the late answer is drawn.
    open.release();
    await after.seen;
    tick.release();
    await calm([ids.openPkg]);
    after.release();
    await calm([]);
  } else {
    // Drawn after the whole opening.
    open.release();
    await calm([tickFn]);
    tick.release();
    await calm([]);
  }
  await read('opened');
  // A later tick's redraw, read before the act and drawn after it (`late`).
  const lateTick = async (act) => {
    const late = arm(tickFn, 'answer');
    move();
    await late.seen;
    await ran(late);
    await act();
    await calm([tickFn]);
    late.release();
    await calm([]);
  };
  if (order === scenario) {
    // **Later polls keep it**: the job moves on, and the place draws its new stage.
    move();
    await moved();
    await calm([]);
    await read('later');
  } else if (scenario === 'row') {
    // **The reader's own choice wins**: another workspace chosen; then "Show it ›" brings the
    // build back.
    const other = await page.evaluate(() => {
      const on = document.querySelector('#shep-ds-table tr.shep-on');
      return Array.from(document.querySelectorAll('#shep-ds-table tr[data-key]'))
        .map((r) => r.getAttribute('data-key')).find((k) => !on || k !== on.getAttribute('data-key'));
    });
    out.other = other;
    await lateTick(() => page.click(`#shep-ds-table tr[data-key="${other}"] td:first-child`));
    await read('chosen');
    const show = page.locator('#shep-ds-ws-main button[data-act="show"]:visible');
    if (await show.count()) {
      await show.first().click();
      await calm([]);
    }
    await read('shown');
  } else if (scenario === 'subpage') {
    // **Another view chosen**: Sources, then Workspaces again.
    await lateTick(() => page.click("#shep-ds-view label:has(input[value='sources'])"));
    await read('sources');
    await page.click("#shep-ds-view label:has(input[value='workspaces'])");
    await calm([]);
    await read('back');
  } else if (scenario === 'close') {
    // **Close** on the running package job: the selected workspace's details again.
    await lateTick(() => page.click('#shep-ds-pkg-close'));
    await read('closed');
  }
  await page.screenshot({ path: shot });
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def late_served(tmp_path_factory):
    """The dashboard as the API mounts it, served in this process over the Datasets states'
    folders (`datasets_states.build_world`) and a transfer folder, once a module."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import node_with_playwright
    from tests.fixtures.datasets_states import build_world
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    top = tmp_path_factory.mktemp("ds-place")
    world = build_world(top / "world")
    world["transfer"] = top / "transfer"
    world["transfer"].mkdir()
    demo = create_gradio_app()
    with served(demo, **mount_options()) as base:
        yield {"world": world, "page": base[:-len("gradio_api")], "demo": demo}


@contextmanager
def _queue_ran(demo, flags: Path):
    """**The server has run an event** the page joined: for each ``ask-<event>`` the script writes
    in `flags`, ``ran-<event>`` once the event is gone from the served page's queue. Gradio keeps
    an event in its queue's `event_ids_to_events` from its join until its run has ended (sent its
    last message, finished or failed), and the script asks only once the join has answered its id,
    so the event's absence is its end. The page is served in this process (`late_served`), so the
    queue is read directly: Gradio 6.30's `Blocks._queue`, read at each look since `queue()` makes
    it. That private field is read here only (Codex's recheck of 116ce00c accepts it in this
    helper): a Gradio without it fails the case at once, naming its version, rather than leaving
    the script to wait on a run nobody can see."""
    queue = getattr(demo, "_queue", None)
    if not isinstance(getattr(queue, "event_ids_to_events", None), dict):
        import gradio

        pytest.fail(f"Gradio {gradio.__version__} has no Blocks._queue.event_ids_to_events (read "
                    "as Gradio 6.30.0 keeps it): this test cannot tell when the server ran an "
                    "event; the Gradio version in use is incompatible with `_queue_ran`",
                    pytrace=False)
    stop = threading.Event()

    def watch():
        while not stop.wait(0.02):
            events = demo._queue.event_ids_to_events
            for ask in flags.glob("ask-*"):
                event = ask.name[len("ask-"):]
                done = flags / f"ran-{event}"
                if not done.exists() and event not in events:
                    done.write_text("")

    thread = threading.Thread(target=watch, name="queue-ran", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(5)


@contextmanager
def _running(kind, world, flags: Path):
    """**A data job running** while the block runs: ``building``, the Datasets states' build
    (at Load HPO, `datasets_states.use_state`); ``package``, an export of the demo workspace
    (copying its files, `package_states`). Once the flag file ``advance`` exists the runner
    reports the job a stage on (Read the annotations; Read them back), as a later tick reads it."""
    from src.api.services.training_manager import training_manager
    from tests.fixtures import package_states as ps
    from tests.fixtures.datasets_states import use_state

    with ExitStack() as stack:
        stack.enter_context(use_state("building" if kind == "building" else "partial", world))
        mp = stack.enter_context(pytest.MonkeyPatch.context())
        if kind == "package":
            mp.setenv("SHEPHERD_TRANSFER_DIR", str(world["transfer"]))
            running = ps.export_job("running", progress={"stage": "copying", "done": 1,
                                                         "total": 2, "unit": "bytes"})
            stack.enter_context(ps.answering(mp, jobs={"package_export": running},
                                             running=ps.slot_of(running), facts=ps.folder()))
        real = training_manager.last_job
        later = {"build": {"stage": "parsing"},
                 "package_export": {"stage": "verifying", "done": 1, "total": 2, "unit": "bytes"}}

        def last_job(job_kind):
            job = real(job_kind)
            if job and job_kind in later and (flags / "advance").exists():
                job = {**job, "progress": later[job_kind]}
            return job

        mp.setattr(training_manager, "last_job", last_job)
        yield


#: Each case: the job running, who reads the page, and what happens (`_LATE_JS`).
_CASES = [("building", who, order) for who in ("read_only", "operator")
          for order in ("normal", "late_mid", "late_end")] + [
    ("building", "operator", "row"), ("building", "read_only", "subpage"),
    ("package", "operator", "late_end"), ("package", "operator", "close")]


def _only_the_build(seen, who, stage):
    """Workspaces shows the build's panel alone, drawn for the job running at `stage`: its
    record (the form's name) and its stages; an operator's Cancel build usable and no
    "Show it ›" beside the openers (the build is shown), a read-only viewer's locked."""
    assert seen["view"] == "workspaces" and seen["shown"] == ["shep-ds-build-panel"], seen
    build = seen["build"]
    assert "Workspace build" in build["head"] and build["job"], build
    assert build["stage"] and stage in build["stage"], build
    assert "show" not in seen["acts"] and "show-package" not in seen["acts"], seen
    if who == "operator":
        assert build["cancel"] == {"enabled": True, "words": "Cancel build"}, build
        assert "A workspace build is running." in seen["lines"], seen["lines"]
    else:
        assert build["cancel"]["enabled"] is False and "🔒" in build["cancel"]["words"], build
        assert seen["d8"], seen


def _only_the_package_job(seen, stage):
    assert seen["view"] == "workspaces" and seen["shown"] == ["shep-ds-pkg-panel"], seen
    pkg = seen["pkg"]
    assert "Package export" in pkg["head"] and pkg["job"], pkg
    assert pkg["stage"] and stage in pkg["stage"], pkg
    assert pkg["cancel"] == {"enabled": True, "words": "Cancel export"}, pkg
    assert pkg["close"]["enabled"] is True, pkg
    assert "show-package" not in seen["acts"], seen


@pytest.mark.parametrize("kind, who, scenario", [pytest.param(*c, id="-".join(c)) for c in _CASES])
def test_in_a_browser_a_late_answer_never_switches_or_empties_the_details_place(
        kind, who, scenario, late_served, tmp_path):
    """**Checkpoint B's B1** (Codex's review of 4b0e5b83, P2): the tick's redraw of the running
    job, run by the server before the page's opening moved the place to the job, its answer
    drawn first (``normal``), between the opening's build and package steps (``late_mid``) or
    after the whole opening (``late_end``). At 4b0e5b83 the late answers left no right panel
    (``late_mid``: the list full width) or the selected workspace's details instead of the
    job (``late_end``). Now, once every answer is drawn, Workspaces shows one right panel, the
    job's, its record and stage the runner's, for a read-only viewer and an operator (Cancel
    build usable, no "Show it ›" while it is shown); and a later tick, the job a stage on,
    keeps it, the new stage drawn. A late answer read before the reader acted never undoes
    the act: another workspace chosen keeps its details, with "Show it ›" bringing the build
    back (``row``); Sources chosen shows none of Workspaces' panels, and Workspaces again the
    build (``subpage``); a package export the same around the opening (``package``
    ``late_end``), and its Close keeps the details (``close``)."""
    from tests.fixtures.browser import QUEUE_JS, READ_ONLY_HEADERS, run_node

    flags = tmp_path / "flags"
    flags.mkdir()
    script = (_LATE_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
              .replace("__READ_ONLY__", json.dumps(READ_ONLY_HEADERS)))
    shot = tmp_path / f"{kind}-{who}-{scenario}.png"
    with _running(kind, late_served["world"], flags), _queue_ran(late_served["demo"], flags):
        out = run_node(script, tmp_path, late_served["page"], str(flags), kind, who, scenario,
                       str(shot), timeout=300)
    steps = dict(out["steps"])
    opened = steps["opened"]
    if kind == "building":
        _only_the_build(opened, who, "Load HPO")
    else:
        _only_the_package_job(opened, "Copy the files")
    if scenario in ("normal", "late_mid", "late_end"):
        if kind == "building":
            _only_the_build(steps["later"], who, "Read the annotations")
        else:
            _only_the_package_job(steps["later"], "Read them back")
    elif scenario == "row":
        chosen = steps["chosen"]
        assert chosen["shown"] == ["shep-ds-ws-side"], chosen
        # The details of the row chosen (their title names the relation, never the name again).
        assert chosen["selected"] == out["other"], chosen
        assert chosen["details"].startswith("Selected workspace"), chosen
        assert "show" in chosen["acts"], chosen
        assert "A workspace build is running. Show it ›" in chosen["lines"], chosen["lines"]
        _only_the_build(steps["shown"], who, "Read the annotations")
    elif scenario == "subpage":
        away = steps["sources"]
        assert away["view"] == "sources" and away["sources"] and away["shown"] == [], away
        _only_the_build(steps["back"], who, "Read the annotations")
    elif scenario == "close":
        closed = steps["closed"]
        assert closed["view"] == "workspaces" and closed["shown"] == ["shep-ds-ws-side"], closed
        assert "show-package" in closed["acts"], closed
