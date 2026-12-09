"""
The shared model list and the one Load (M5-2, UI-A).
====================================================
`src/webui/components/model_list.py`. What these pin:

- **listing opens checkpoints, so it is an operator control**: D8's helper on
  the triggering request first; refused, nothing is listed or opened, and the
  reason is said; a direct call through Gradio's HTTP API meets the same check;
- **the rows**: "In use" pinned on top by the **full** model fingerprint the
  status serves, marking the checkpoint only; the clinical preset shows models
  finetuned for a task only, the latest 4 runs then "Show older runs"; the
  research preset every run; an unreadable checkpoint greyed; each row's
  recorded tests a state read from the ledger beside the checkpoint and, for
  how each record's group compares (a description), the report store;
- **the presets and the page's view**: the research preset is a table with
  "In use (Diagnosis)" on its own row, not pinned, and its listing carries the
  family view of the same one listing; a page's view lists one filter of the
  one vocabulary (all, base, a task, task models) or its explicit
  rows, draws its groups in its order (the rest after them), fills one extra
  column, and puts a note beside Load; the list redraws when the view changes;
  each filter's empty state and count say it in its own words;
- **the Load**: D8 on the "Load" request; a base or a refused record (a file
  without a model spec among them) refused before anything of the file is read (the research Load off
  with its reason); the item found in the server's list again and its bytes
  hashed again (a list read earlier is caught), one confirmation (from → to:
  the task and scoring mode from the one table, the SP row a state of the
  task, the changed rows marked, what it replaces); then D8 again on "Reload
  with …", **both columns read again**: a change of what is served (any part
  of the served identity or the served workspace, the From column rebuilt
  from the plan's own listing) or of what would be loaded (the file's bytes,
  the workspace's graph; a file rewritten into a base is refused) is said with
  the new values and nothing is reloaded; a workspace SP table never changes a
  task model's To side; WP2's reload with the workspace, the checkpoint the
  server resolves (never a client path) and the task its record names, bound
  to the model fingerprint shown: through the real `run_reload` on a disease
  child trained in the test, bytes that replace the file after the Load hashed
  it are refused on the reload's own read and never served;
  "served model changed" set when any part of what is served changed; a Load
  writes no usage history entry (that writer retired with By test score,
  K8-6d);
- **the wiring**: Load and Reload refresh the chips, Reload sets the "served
  model changed" trigger and the phase and re-reads the list, Keep closes the
  confirmation; the 180 s count runs in the list's own confirmation, so both
  presets can sit in one page;
- **escaped**: a workspace name with markup in the confirmation.

Module: tests/unit/test_webui_model_list.py
"""
from __future__ import annotations

import copy
import hashlib
import html as html_lib
import json
import os
import re
import shutil
import time
from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")

from src.config.model_types import WRITTEN_BEFORE_SPEC  # noqa: E402
from src.utils.fingerprint import file_sha256  # noqa: E402
from src.webui.components import model_list as ml  # noqa: E402
from tests.fixtures.operator_access import (  # noqa: E402
    OPERATOR_BASE_URL,
    gradio_request,
    operator_mode,
    operator_request,
)

#: The base every task model here is finetuned from (its family's root run).
BASE_RUN = "20261001-000000_base_aaaaaa"
#: (architecture, run, files, kind) newest run first, as the listing orders
#: them: model bundles filed under ``gatv2`` (a base and its disease, gene and
#: patients-like-me children), a file without a model spec under ``hgt``
#: (an earlier build's directory, listed like any other) and one that cannot
#: be read under ``sage``.
RUNS = [
    ("gatv2", "20261018-091200_disease_8c2e7a", ("model-12.pt", "model-08.pt"), "disease"),
    ("gatv2", "20261017-091500_disease_3fa9c1", ("model-05.pt",), "disease"),
    ("sage", "20261016-083000_run_e4c2a9", ("broken.pt",), None),
    ("gatv2", "20261015-080000_gene_aaaaaa", ("model-03.pt",), "gene"),
    ("gatv2", "20261014-080000_patients_like_me_bbbbbb", ("model-02.pt",), "patients_like_me"),
    ("gatv2", "20261013-080000_disease_cccccc", ("model-01.pt",), "disease"),
    ("hgt", "20261012-080000_run_dddddd", ("model-07.pt",), "specless"),
    ("gatv2", BASE_RUN, ("base.pt",), "base"),
]


def _key(name):
    """A file's listed key (architecture/run/file) by its file name."""
    for arch, run, files, _kind in RUNS:
        if name in files:
            return f"{arch}/{run}/{name}"
    raise KeyError(name)


def payload(kind, epoch, fingerprint, parent=None):
    """A checkpoint's payload as the trainer writes it: a model bundle's record
    (a base, or a child of `parent` for a task; `test_task_first_selection`'s
    writer) or, for ``specless``, a file written before the model spec."""
    meta = {"checkpoint_kind": "weights", "epoch": epoch,
            "training_input_digests": {"split_manifest": fingerprint}}
    if kind == "specless":
        return {**meta, "logs": {"val_mrr": 0.3 + epoch / 100}}
    from tests.unit import test_task_first_selection as bundles

    assert bundles.BASE_RUN == BASE_RUN
    task = None if kind == "base" else kind
    metric = "val_lp_accuracy" if task is None else "val_pooled_mrr"
    return {**bundles._record_payload(task, logs={metric: 0.3 + epoch / 100}, parent=parent),
            **meta}


@pytest.fixture(scope="module")
def demo_workspace(tmp_path_factory):
    from tests.fixtures.registered_cohort import write_demo_workspace

    return write_demo_workspace(tmp_path_factory.mktemp("mlbuild") / "demo")


@pytest.fixture
def root(demo_workspace, tmp_path, monkeypatch):
    """A workspaces root with one workspace and eight runs of checkpoints."""
    from src.utils.checkpoint_io import write_checkpoint

    root = tmp_path / "root"
    workspace = shutil.copytree(demo_workspace, root / "demo")
    fingerprint = file_sha256(workspace / "split_manifest.json")
    now = time.time()
    shas = {}
    base = workspace / "runs" / "gatv2" / BASE_RUN / "checkpoints" / "base.pt"
    base.parent.mkdir(parents=True)
    shas["base.pt"] = write_checkpoint(payload("base", 1, fingerprint), base)
    parent = {"sha256": shas["base.pt"], "run": BASE_RUN}
    for index, (arch, run, files, kind) in enumerate(RUNS):
        directory = workspace / "runs" / arch / run / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        for offset, name in enumerate(files):
            path = directory / name
            if kind is None:
                path.write_bytes(b"not a checkpoint")
            elif kind != "base":
                epoch = int(name.split("-")[1].split(".")[0])
                shas[name] = write_checkpoint(payload(kind, epoch, fingerprint, parent), path)
            stamp = now - index * 3600 - offset * 60
            os.utime(path, (stamp, stamp))
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    monkeypatch.delenv("SHEPHERD_REGISTRY", raising=False)
    # A server whose device a load can take (BACKLOG 84: on one with no usable GPU, Load is
    # dimmed before any click); this CPU host is that only as a development host.
    monkeypatch.setenv("SHEPHERD_DEVICE", "cpu")
    return {"root": root, "workspace": workspace, "fingerprint": fingerprint, "shas": shas,
            "parent": parent}


def _status(root, served="model-05.pt", data_dir=None):
    """What the pipeline serves: a disease task model, as a bundle is served
    (`disease_task`, no shortest-path table, no mixing weight)."""
    sha = root["shas"].get(served)
    kg = json.loads((root["workspace"] / "split_manifest.json").read_text())["artifacts"]["kg"]
    return {
        "initialized": True, "current_data_dir": str(data_dir or root["workspace"]),
        "checkpoint_meta": {"epoch": 5},
        "served_identity": {
            "scoring_mode": "disease_task",
            "checkpoint": {"state": "verified" if sha else "absent", "sha256": sha},
            "graph": {"state": "verified", "kg_sha256": kg,
                      "split_manifest_sha256": root["fingerprint"]},
            "shortest_paths": {"state": "absent"},
            "dataset_record": {"state": "verified", "origin": "synthetic", "sha256": "e" * 64},
            "settings": {"device": "cpu", "device_requested": "cpu", "eta": None,
                         "max_path_length": 4, "path_length_penalty": 0.5,
                         "max_paths_per_candidate": 10,
                         "use_direct_path_optimization": True,
                         "phenotype_normalisation_version": 1},
        },
    }


@pytest.fixture
def serving(root, monkeypatch):
    status = {"value": _status(root)}
    monkeypatch.setattr(ml, "read_status", lambda: (status["value"], None))
    return status


# --------------------------------------------------------------------------- listing
def test_a_read_only_request_lists_nothing_and_opens_nothing(root, serving, monkeypatch):
    from src.api.services import server_lists

    monkeypatch.setattr(server_lists, "list_checkpoints",
                        lambda *a, **k: pytest.fail("a refused request listed checkpoints"))
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)
    listing = ml.list_models("demo", gradio_request())
    assert listing["refused"] is True and listing["items"] == []
    assert listing["problem"].startswith("Refused: ")
    operator_mode(monkeypatch)
    listing = ml.list_models("demo", gradio_request(server=("192.0.2.10", 8264)))
    assert listing["refused"] is True and "did not arrive on this machine" in listing["problem"]
    # A listing is no act (M5-3 review UI-6): the short line every page uses.
    shown = ml.list_html(listing, None, ml.PRESETS["clinical"])
    assert "Operator controls only</button>" in shown and 'data-why="d8"' in shown
    assert "Refused" not in shown and "Nothing was done" not in shown


def test_an_operator_lists_the_serving_workspace_with_the_one_in_use_located(
        root, serving, monkeypatch):
    """The drawer (the clinical preset) draws the one tree Models draws (D04:
    the two may differ in their defaults, never in how a model is drawn):
    each run a summary row in the one run words, its files folded under it,
    each by what it is; the model in use marked once, in its own row, its run
    unfolded and the row located (RC-B: it was pinned in an "In use now" group
    and named again in its run, "— in use, pinned above"); the latest four
    runs, then "Show older runs"; models finetuned for a task only."""
    listing = ml.list_models(None, operator_request(monkeypatch))
    assert listing["workspace"] == "demo" and listing["serving"] == "demo"
    assert listing["served_sha"] == root["shas"]["model-05.pt"]
    assert len(listing["items"]) == 9
    html = ml.list_html(listing, None, ml.PRESETS["clinical"])
    assert html.count('<table class="shep-tbl shep-mtbl shep-mtree ') == 1
    assert "In use now" not in html and "pinned above" not in html
    served = _row_of(html, "model-05.pt")
    assert html.count('shep-tag-accent">In use<') == 1 and 'In use<' in served
    assert " hidden" not in served and f'data-locate="{_key("model-05.pt")}"' in html
    assert " hidden" in _row_of(html, "model-12.pt")                     # another run: folded
    # Each run is named once, by its summary row in the one run words (B4,
    # BACKLOG 72's record of B3); its files say what each is.
    from src.webui.components import renderers as r

    for arch, run, files, _kind in RUNS[:2]:
        words = r.run_words(arch, run, fit=False)
        assert words in _visible(_run_row(html, f"{arch}/{run}")), run
        for name in files:
            assert words not in _visible(_row_of(html, name)), name
    assert [_cells(_row_of(html, name))[0] for name in ("model-12.pt", "model-08.pt")] == [
        "model-12.pt", "model-08.pt"]                       # no recorded selection here
    # the clinical preset: models finetuned for a task only (a base offers no
    # diagnosis; refused and unreadable files are never run), the latest four
    # runs, then the rest on request
    for other in ("base_aaaaaa", "run_dddddd", "run_e4c2a9", "metadata not readable"):
        assert other not in html, other
    assert "Show older runs (1)" in html and "disease_cccccc" not in html
    older = ml.list_html(listing, None, ml.PRESETS["clinical"], show_older=True)
    assert "disease_cccccc" in older and "Show older runs" not in older
    research = ml.list_html(listing, None, ml.PRESETS["research"])
    assert "disease_cccccc" in research and 'In use (Diagnosis)<' in research
    # One row group, its own tbody; the table's rows take no `aria-selected`.
    assert html.count("<tbody") == 1 and "aria-selected" not in html + research
    # The drawer's own rule is its scope, not a filter it names: no "· Task
    # models only, of 9 listed" (the 9 would count files it never shows); no
    # order word beside the order it is drawn in, no " · " (R-27, R-77).
    assert ml.count_line(listing, ml.PRESETS["clinical"], False) == (
        "Latest 4 of 5 runs, 5 saved files")


def test_the_drawer_shows_the_run_in_use_beyond_its_latest_runs(root, serving, monkeypatch):
    """BACKLOG 39, D04: a model in use in a run older than the latest four is
    drawn with them, its run unfolded and its row located, and the count line
    says so; a selection in a run left out is said, its details kept, never
    dropped (the rows' pinned "In use now" group is gone with the rows)."""
    serving["value"] = _status(root, served="model-01.pt")          # the oldest task run
    listing = ml.list_models("demo", operator_request(monkeypatch))
    two = ml.Preset("two", 2, "In use", rows="task_models")
    html = ml.list_html(listing, None, two)
    served = _row_of(html, "model-01.pt")
    assert 'In use<' in served and " hidden" not in served
    assert f'data-locate="{_key("model-01.pt")}"' in html
    assert "gene_aaaaaa" not in html and "Show older runs (2)" in html
    assert ml.count_line(listing, two, False) == (
        "Latest 2 of 5 runs and the one in use, 4 saved files")
    # The drawer reads on until the model in use is read (`_latest_checkpoints`):
    # here every task run, so every one is drawn and counted.
    clinical = ml.PRESETS["clinical"]
    listing = ml.list_models("demo", operator_request(monkeypatch),
                             latest_runs=clinical.latest_runs)
    html = ml.list_html(listing, None, clinical)
    assert 'In use<' in _row_of(html, "model-01.pt") and "Show older runs" not in html
    assert ml.count_line(listing, clinical, False) == "5 runs, 6 saved files"
    # A selection in a run the drawer leaves out: said, kept.
    serving["value"] = _status(root)
    listing = ml.list_models("demo", operator_request(monkeypatch))
    one = ml.Preset("one", 1, "In use", rows="task_models")
    picked = _key("model-03.pt")
    html = ml.list_html(listing, picked, one)
    assert f'data-key="{picked}"' not in html
    assert ("Selected model not shown among the latest runs: Gene, gene · GATv2 "
            "2026-10-15 08:00. Its details are kept.") in _visible(html)
    assert f'data-facts-key="{picked}"' in ml.facts_html(listing, picked)
    assert f'data-key="{picked}"' in ml.list_html(listing, picked, one, show_older=True)


def test_the_drawers_rows_and_facts_name_the_workspace_dataset_by_its_relation(
        root, serving, monkeypatch):
    """R-7+B51a, RC-B, B27-5 (the drawer's part), NEW-diagnosis-3: each row of
    the Load for inference drawer read "model fingerprint … · trained on demo
    · dataset fingerprint 50bef1bf5f9f · synthetic" (three " · "), repeating
    the dataset fingerprint and "synthetic" the workspace line under the
    select says, ten times on one screen. Now a row trained on the chosen
    workspace's current dataset says nothing of it (the dataset said once,
    under the select), every row has at most one " · ", and the chosen
    model's facts name that dataset by its relation ("the selected
    workspace's current dataset"), with no synthetic banner for a file that
    is listed, not served; counted on the drawer's one screen."""
    from src.webui.components import renderers as r

    listing = _listing(root, monkeypatch)
    clinical = ml.PRESETS["clinical"]
    picked = _key("model-12.pt")
    rows = ml.list_html(listing, picked, clinical, show_older=True)
    facts = ml.facts_html(listing, picked)
    line = ml.workspace_line_html(listing)
    workspace = next(w for w in listing["workspaces"] if w["name"] == "demo")
    digits = r.distinguishing_digits(w.get("dataset_fingerprint") for w in listing["workspaces"])
    dataset = root["fingerprint"][:digits]
    assert all(item.get("trained_on_this_dataset") is True for item in ml.shown_items(
        listing, None, clinical))
    seen = _visible(rows)
    assert dataset not in seen and "trained on" not in seen and "synthetic" not in seen
    for row in re.findall(r"<tr[ >].*?</tr>", rows, re.S):
        assert _visible(row).count(" · ") <= 1, _visible(row)
    assert r.CURRENT_DATASET in _visible(facts) and dataset not in _visible(facts)
    assert "SYNTHETIC WORKSPACE" not in facts
    screen = _visible(line + rows + facts)
    assert screen.count(dataset) == 1, screen                     # the workspace line
    if r.origin_of(workspace) == "synthetic":
        assert screen.count("synthetic") == 1, screen


def _diagnosis_page(root, monkeypatch):
    """The Diagnosis page alone (the shell, other pages empty), for an
    operator, the demo workspace's model served: its Load for inference
    drawer, as the browser tests below open it."""
    from src.webui import shell
    from src.webui.components import diagnosis_panel as dp

    operator_mode(monkeypatch)
    status = _status(root)
    monkeypatch.setattr(dp.card, "read_status_within", lambda *a, **k: (status, None))
    monkeypatch.setattr(dp.card, "served_facts", lambda s, **k: {
        "key": dp.card.served_key(s), "operator": True, "workspaces": [], "serving": None,
        "item": None, "item_problem": None, "recorded": None, "trained": None,
        "cohorts": None})
    with gr.Blocks() as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
    return demo


_DRAWER_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
const ROWS = '#shep-models-clinical-rows', FACTS = '#shep-models-clinical-facts',
      LOAD = '#shep-models-clinical-load';
// What this run draws (argv[3], JSON): `broken`, a style sheet a broken variant adds to the page
// ('' for the product as it is); `sweep`, whether the tree's type is walked across its fit;
// `stacked`, whether the stacked arrangement is walked.
const CFG = JSON.parse(process.argv[3]);
(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 } })).newPage();
  await page.addInitScript(QUEUE_JS);
  const idle = () => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.idle(), null, { timeout: 30000 });
  const frames = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const geometry = () => page.evaluate(([R, F, L]) => {
    const box = (e) => { const b = e.getBoundingClientRect(); return [Math.round(b.top), Math.round(b.bottom)]; };
    const rows = document.querySelector(R), facts = document.querySelector(F);
    const load = document.querySelector(L), lb = load.getBoundingClientRect();
    const top = document.elementsFromPoint(lb.left + lb.width / 2, lb.top + lb.height / 2)[0];
    const title = facts.querySelector('[data-facts-key]');
    return { layout: document.documentElement.getAttribute('data-shep-layout'),
             rows: [...rows.querySelectorAll('[data-key], tr.shep-tree-run')].filter((t) => !t.hidden)
               .slice(0, 4).map((t) => Math.round(t.getBoundingClientRect().top)),
             list: box(rows), facts: box(facts), load: box(load), loadOnTop: !!top && load.contains(top),
             title: title ? Math.round(title.getBoundingClientRect().top) : null,
             factsScroll: facts.scrollTop, factsScrolls: facts.scrollHeight > facts.clientHeight + 1,
             listScroll: rows.scrollTop, listScrolls: rows.scrollHeight > rows.clientHeight + 1,
             innerH: innerHeight };
  }, [ROWS, FACTS, LOAD]);
  // A region's content reached in it: scrolled to its end, the foot of the last line it draws
  // against the foot of what it shows (its client box, within the window); its scroll put back.
  const reach = (sel) => page.evaluate(async (S) => {
    const el = document.querySelector(S), was = el.scrollTop;
    el.scrollTop = el.scrollHeight;
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const shown = (e) => e.getClientRects().length > 0 && getComputedStyle(e).visibility !== 'hidden';
    const lines = [...el.querySelectorAll('tr, dt, dd, p, li, h3, button, .shep-facts-title')].filter(shown);
    const view = el.getBoundingClientRect();
    const foot = Math.min(view.top + el.clientTop + el.clientHeight, innerHeight);
    const last = lines.length ? Math.max(...lines.map((e) => e.getBoundingClientRect().bottom)) : view.top;
    el.scrollTop = was;
    return { last: Math.round(last * 10) / 10, foot: Math.round(foot * 10) / 10, lines: lines.length };
  }, sel);
  // A control focused as a keyboard would bring it: in view in its region and the window, and
  // nothing but itself under its centre.
  const focused = (sel) => page.evaluate(async (S) => {
    const el = document.querySelector(S);
    if (!el) { return null; }
    el.focus();
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const b = el.getBoundingClientRect();
    let inView = b.top >= -0.5 && b.bottom <= innerHeight + 0.5;
    for (let a = el.parentElement; a; a = a.parentElement) {
      const s = getComputedStyle(a);
      if (/(auto|scroll|hidden)/.test(s.overflowY)) { const q = a.getBoundingClientRect();
        if (b.top < q.top + a.clientTop - 0.5 || b.bottom > q.top + a.clientTop + a.clientHeight + 0.5) { inView = false; } }
    }
    const top = document.elementsFromPoint(b.left + b.width / 2, b.top + b.height / 2)[0];
    return { focused: document.activeElement === el, inView, onTop: !!top && el.contains(top) };
  }, sel);
  await page.goto(process.argv[2], { waitUntil: 'load' });
  if (CFG.broken) { await page.addStyleTag({ content: CFG.broken }); }
  await page.waitForSelector('#shep-dx-change-btn:not([disabled])', { timeout: 60000 });
  await idle();
  await page.click('#shep-dx-change-btn');
  await page.waitForSelector(`${ROWS} [data-key]`, { state: 'attached', timeout: 30000 });
  await idle();
  const out = {};
  // Side by side: choose the first file shown, then read its details with the wheel.
  const first = await page.$eval(`${ROWS} [data-key]:not([hidden])`, (r) => r.getAttribute('data-key'));
  await page.click(`${ROWS} [data-key="${first}"]`);
  await page.waitForSelector(`${FACTS} .shep-facts-title`, { timeout: 30000 });
  await idle(); await frames();
  out.before = await geometry();
  const middle = (sel) => page.$eval(sel, (e) => { const b = e.getBoundingClientRect();
    return [b.left + b.width / 2, Math.max(b.top, 0) + (Math.min(b.bottom, innerHeight) - Math.max(b.top, 0)) / 2]; });
  let at = await middle(FACTS);
  await page.mouse.move(at[0], at[1]);
  await page.mouse.wheel(0, 400);
  await page.waitForFunction((F) => { const f = document.querySelector(F);
    return f.scrollTop > 0 || f.closest('.shep-model-body').scrollTop > 0; }, FACTS, { timeout: 10000 });
  await frames();
  out.after = await geometry();
  // Then the wheel over the list, every run unfolded so it holds more than its view: the list
  // scrolls on its own, the details stay where the reader left them.
  await page.$$eval(`${ROWS} tr.shep-tree-run button.shep-fold[aria-expanded="false"]`,
                    (bs) => bs.forEach((b) => b.click()));
  await idle(); await frames();
  const listed = { before: await geometry() };
  at = await middle(ROWS);
  await page.mouse.move(at[0], at[1]);
  await page.mouse.wheel(0, 400);
  await frames(); await frames();
  listed.after = await geometry();
  out.listed = listed;
  out.reach = { list: await reach(ROWS), details: await reach(FACTS) };
  // The chosen row, focused from the list's end (brought back into its view), and Load.
  await page.$eval(ROWS, (e) => { e.scrollTop = e.scrollHeight; });
  await frames();
  out.focus = { row: await focused(`${ROWS} tr[data-key="${first}"]`), load: await focused(LOAD) };
  await page.evaluate(() => document.activeElement && document.activeElement.blur());
  // Side by side in a narrower window, the tree's type walked across its fit (letter spacing, a
  // stand-in for another host's metrics): from the type as served, step by step toward the
  // other form until the arrangement changes, a step past it, and far past (wider words than
  // any room the details leave). Each step measured once it holds still.
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.waitForFunction(() => document.documentElement.getAttribute('data-shep-layout') === 'side');
  await frames();
  const fit = () => page.evaluate(([R, F]) => {
    const rows = document.querySelector(R), facts = document.querySelector(F), body = rows.parentElement;
    return { rows: [rows.clientWidth, rows.scrollWidth], facts: [facts.clientWidth, facts.scrollWidth],
             body: [body.clientWidth, body.scrollWidth], narrow: !!rows.querySelector('[data-shep-narrow]'),
             factsWidth: Math.round(facts.getBoundingClientRect().width * 10) / 10,
             factsMin: parseFloat(getComputedStyle(facts).minWidth) || 0,
             listScrollsX: /(auto|scroll)/.test(getComputedStyle(rows).overflowX) }; }, [ROWS, FACTS]);
  const settled = async () => {
    let last = null;
    for (let i = 0; i < 30; i++) {
      await frames();
      const now = await fit();
      if (last && JSON.stringify(now) === JSON.stringify(last)) { return now; }
      last = now;
    }
    return { ...last, restless: true };
  };
  const spacing = async (em) => {
    await page.evaluate(([R, e]) => {
      let s = document.getElementById('shep-test-spacing');
      if (!s) { s = document.createElement('style'); s.id = 'shep-test-spacing'; document.head.appendChild(s); }
      s.textContent = e === null ? '' : `${R} table { letter-spacing: ${e}em; }`; }, [ROWS, em]);
    return { em: em === null ? 0 : em, ...(await settled()) };
  };
  out.fit = [await spacing(null)];
  if (CFG.sweep) {
    const start = out.fit[0].narrow, dir = start ? -1 : 1;
    let em = 0;
    for (let n = 1; n <= 30; n++) {
      em = Math.round(dir * 2 * n) / 100;
      const got = await spacing(em);
      out.fit.push(got);
      if (got.narrow !== start) { out.fit.push(await spacing(Math.round((em + dir * 0.02) * 100) / 100)); break; }
    }
    out.fit.push(await spacing(0.4));
    await spacing(null);
  }
  // Measured in the dashboard's own type: its fonts' faces, as the page loaded them.
  out.font = await page.evaluate(() => [...document.fonts]
    .filter((f) => f.family.replace(/["']/g, '') === 'IBM Plex Sans').map((f) => f.status));
  if (CFG.stacked) {
    // Stacked (a window no wider than tall): the list, the details, Load, in that order; a file
    // chosen brings its details into view, "Back to the list" the row.
    await page.setViewportSize({ width: 1280, height: 1280 });
    await page.waitForFunction(() => document.documentElement.getAttribute('data-shep-layout') === 'stack');
    await frames();
    out.stacked = await geometry();
    const second = await page.$eval(`${ROWS} tr[data-key]:not([hidden]):not([data-key="${first}"])`,
                                    (r) => r.getAttribute('data-key'));
    await page.click(`${ROWS} tr[data-key="${second}"]`);
    await page.waitForFunction(([F, k]) => { const t = document.querySelector(F + ' [data-facts-key]');
      if (!t || t.getAttribute('data-facts-key') !== k) { return false; }
      const b = t.getBoundingClientRect(); return b.top >= -1 && b.top < innerHeight / 2; },
      [FACTS, second], { timeout: 30000 });
    await idle();
    out.picked = await page.evaluate(() => !!document.activeElement.closest('[data-facts-key]'));
    await page.click(`${FACTS} button.shep-back-list`);
    await page.waitForFunction(([R, k]) => { const b = document.querySelector(`${R} tr[data-key="${k}"]`).getBoundingClientRect();
      return b.top >= 0 && b.bottom <= innerHeight; }, [ROWS, second], { timeout: 10000 });
    out.back = await page.evaluate(([R, k]) => document.activeElement === document.querySelector(`${R} tr[data-key="${k}"]`), [ROWS, second]);
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


#: **Broken drawers the check must fail on** (Codex's recheck of 36c4f4d, item 3: a test made to
#: accept any usable arrangement must still fail where the drawer is not usable), each a style
#: sheet added to the page: the two regions one box that scrolls as a whole (the list dragged by
#: the details' wheel, as at ba6e85e), and the list a fixed width with its overflow cut (a
#: region's size fitted to one host and the tree clipped in it, as at d7ebfc3, where it was
#: 616 px for a 640 px tree), and the list held narrow beside details at their minimum, the
#: tree scrolling sideways in the type as served. Their selectors outweigh the page's own rules
#: (`diagnosis_panel`'s drawer rules, `!important` under ``#shep-tab-clinical``), so the break
#: is drawn.
_BODY = "#shep-tab-clinical #shep-dx-change .shep-model-list > .shep-model-body"
BROKEN_DRAWERS = {
    "one-region": (f"{_BODY} {{ overflow: auto !important; }} "
                   f"{_BODY} > .shep-model-rows, {_BODY} > .shep-model-facts "
                   "{ overflow: visible !important; max-height: none !important; }"),
    "clipped": (f"{_BODY} > .shep-model-rows {{ min-width: 0 !important; "
                "flex: 0 0 300px !important; overflow-x: hidden !important; }"),
    # The review of 0b1ce7c (RV-C4): the list held narrow, scrolling sideways in its own region,
    # beside details at their minimum, in the type as served: the sweep's leeway for other
    # hosts' wider words, which must not pass where the words are the served ones.
    "squeezed": (f"{_BODY} > .shep-model-rows {{ min-width: 0 !important; "
                 "flex: 0 0 300px !important; overflow-x: auto !important; } "
                 f"{_BODY} > .shep-model-facts {{ flex: 0 0 0 !important; }}"),
}


#: **Usable drawers the gate must pass** (LR1c, Codex's recheck of 36c4f4d, item 3: a test made to
#: accept any usable arrangement), each a style sheet as `BROKEN_DRAWERS`: the details drawn a step
#: lower than the list's top, so the two regions no longer share one top and Load stands lower; a
#: shape, reported for visual review (`_drawer_shapes`), never a gate finding.
USABLE_DRAWERS = {
    "apart": f"{_BODY} > .shep-model-facts {{ margin-top: 24px !important; }}",
}


def _drawer_findings(seen):
    """The gate's part of `_drawer_judged`: what is not usable in the drawer, one line each."""
    return _drawer_judged(seen)[0]


def _drawer_shapes(seen):
    """The visual-review part of `_drawer_judged` (LR1c, the PLAN's §5.2): the drawer's pinned
    shape where it differs: the two regions side by side at one top, Load's box unchanged by the
    wheel, the tree whole in its region in the type as served."""
    return _drawer_judged(seen)[1]


def _drawer_judged(seen):
    """What is not usable in a walk of the Load drawer (`_DRAWER_JS`), one line each; judged by
    what the drawer draws against its own regions and the window, never by a pixel figure or a
    window's size: side by side the two regions stand side by side, the wheel over the details
    scrolls the details alone (the list's rows stay) and the wheel over the list the list alone
    (the details stay where the reader left them), Load stays where it was, in the window, with
    nothing over it; each region's last line is reached in it; the chosen row and Load, focused,
    are in their view with nothing over them. At each step of the type the tree is drawn in: the
    drawer's body never cut sideways, the details whole and never under their own minimum width
    (their style's ``min-width``), the tree whole in its region, or, where it is wider than any
    room the details leave, scrolling sideways in its own region while the details are at their
    minimum (they had nothing more to give), and its wide form drawn only where it is whole; in
    the type as served (the sweep's first step) the tree whole, as before the sweep.
    Across the steps: both forms drawn (the walk crossed the fit), and never wide again once
    narrow as the words widen. Stacked: the list, the details and Load in that order, a file
    chosen brings its details into view with the focus on their title, "Back to the list" the row
    with the focus on it.

    Returns ``(gate, shapes)`` (LR1c; the PLAN's §5.2 puts the drawer's same top, Load's
    unchanged box and the tree whole in the served type in visual review): the shapes are the
    side-by-side arrangement at one top, Load's box unchanged by the wheel, and the tree whole in
    the type as served; every other line is the gate's."""
    found, shapes = [], []
    before, after = seen["before"], seen["after"]
    if before["layout"] != "side" or after["list"][0] != after["facts"][0]:
        shapes.append(f"the list and the details are not side by side at one top: {before} {after}")
    if not (before["factsScrolls"] and after["factsScroll"] > 0):
        found.append(f"the details did not scroll in their own region: {before} {after}")
    if after["rows"] != before["rows"]:
        found.append(f"the list moved when the details scrolled: {before['rows']} to {after['rows']}")
    listed = seen["listed"]
    was, now = listed["before"], listed["after"]
    if (now["title"], now["factsScroll"], now["facts"]) != (was["title"], was["factsScroll"],
                                                            was["facts"]):
        found.append(f"the details moved when the list scrolled: {was} {now}")
    if was["listScrolls"] and not now["listScroll"] > 0:
        found.append(f"the list did not scroll in its own region: {was} {now}")
    for name, got in (("the details' wheel", after), ("the list's wheel", now)):
        if not got["loadOnTop"] or got["load"][1] > got["innerH"]:
            found.append(f"Load left the window or was covered after {name}: {got}")
        elif got["load"] != before["load"]:
            shapes.append(f"Load moved after {name}: {before['load']} to {got['load']}")
    for region, got in seen["reach"].items():
        if not got["lines"] or got["last"] > got["foot"] + 0.5:
            found.append(f"the {region}' last line not reached in its region: {got}")
    for name, got in seen["focus"].items():
        if not got or not (got["focused"] and got["inView"] and got["onTop"]):
            found.append(f"the {name}, focused, is not in view or is covered: {got}")
    steps = seen["fit"]
    for step in steps:
        where = f"at {step['em']} em"
        client, scroll = step["body"]
        if scroll > client:
            found.append(f"{where}: the drawer's body is cut sideways: {step}")
        client, scroll = step["facts"]
        if scroll > client or step["factsWidth"] + 0.5 < step["factsMin"]:
            found.append(f"{where}: the details are cut or under their minimum: {step}")
        client, scroll = step["rows"]
        whole = scroll <= client
        if not whole and not (step["listScrollsX"] and step["factsWidth"] <= step["factsMin"] + 1):
            found.append(f"{where}: the tree is cut in its region, or scrolls there while the "
                         f"details have room to give: {step}")
        if not whole and step["em"] == 0:
            # In the type as served, the tree is whole in its region, as this test asked before
            # the sweep (the review of 0b1ce7c, RV-C4: the sweep's leeway, a tree scrolling
            # sideways beside details at their minimum, stands in for other hosts' wider words).
            # A shape since LR1c: the tree scrolling in its own region is reached.
            shapes.append(f"{where}: in the type as served the tree is not whole in its region: "
                          f"{step}")
        if not whole and not step["narrow"]:
            found.append(f"{where}: the wide tree is drawn where it is not whole: {step}")
        if step.get("restless"):
            found.append(f"{where}: the drawer never held still: {step}")
    if len(steps) > 1:
        forms = [step["narrow"] for step in sorted(steps, key=lambda step: step["em"])]
        if len(set(forms)) < 2:
            found.append(f"the type walked never crossed the tree's fit: {steps}")
        elif forms != sorted(forms):
            found.append(f"the tree went wide again as its words widened: {steps}")
    if "stacked" in seen:
        stacked = seen["stacked"]
        if stacked["layout"] != "stack" or not (
                stacked["list"][1] <= stacked["facts"][0] < stacked["load"][0]):
            found.append(f"stacked, not the list, the details, then Load: {stacked}")
        if seen.get("picked") is not True or seen.get("back") is not True:
            found.append(f"stacked, choosing or going back left the focus elsewhere: "
                         f"{seen.get('picked')} {seen.get('back')}")
    return found, shapes


def test_the_drawers_list_and_details_each_scroll_on_their_own_in_a_browser(
        root, serving, monkeypatch, tmp_path):
    """UI-07 (RC-C) as drawn (Node and Playwright, skipped without), the Diagnosis page with its
    Load for inference drawer open for an operator, judged by `_drawer_findings`: side by side at
    the owner's window the details of the chosen model scroll on their own under the wheel and
    the list's rows stay where they were (they moved with the details: one region held both, 216
    px at ba6e85e), and the list scrolls on its own with the details staying; Load in view under
    both, nothing over it; each region's end reached in it; the chosen row and Load focused in
    view and uncovered. Stacked, the list, the details and Load in that order, a file chosen
    brings its details into view with the focus on their title, and "↑ Back to the list" brings
    the row back into view and focuses it. Measured in the dashboard's own type (IBM Plex Sans,
    served beside the page as the API serves it; the review of 6a2d52e: the test server served
    no fonts, and the tree was drawn in each host's fallback).

    OPS-FIX-R2 (the recheck of d7ebfc3): the list's region had a minimum fitted to this host's
    text, and on the reviewer's host the tree was 620 px in it. The region now takes the tree's
    own narrowest as far as the details' minimum leaves room, and the tree drops its optional
    columns where it does not fit. Codex's recheck of 36c4f4d (item 3, 2026-12-07): this test
    asked that, with the words 0.04em wider at 1280 x 900, the list grow or switch to its narrow
    form from a wide one; on Codex's host the tree was narrow before and after and whole both
    times (the rows 528 of 528 px, the details 352), so the test failed on a usable drawer
    (reproduced here by drawing the tree's words wider before that step: the same figures). The
    test now accepts any usable arrangement: the type is walked across the tree's fit from
    whatever form the host draws (`_DRAWER_JS`' sweep) and every step is judged by its content
    against its regions, and the walk must cross the fit, so both forms are judged on every
    host. The details' minimum is read from their style, never a figure here. The check still
    fails on a broken drawer (`BROKEN_DRAWERS`: one region dragging the other, a list cut at a
    fixed width), run here after the drawer as it is.

    LR1c (the PLAN's §5.2): the two regions' one top, Load's unchanged box and the tree whole in
    the type as served are shapes, reported for visual review (`_drawer_shapes`, ``shape-pin``),
    never failing: a usable drawer drawn otherwise (`USABLE_DRAWERS`: the details a step lower)
    passes the gate and its shape is reported; and the review of 0b1ce7c's (RV-C4) list held
    narrow beside details at their minimum, scrolling sideways in its own region in the type as
    served, is reported so, its tree reached in its region."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.review import visual_review
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    script = _DRAWER_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
    broken = {}
    with served(_diagnosis_page(root, monkeypatch), **mount_options()) as base:
        page = base[:-len("gradio_api")]
        seen = run_node(script, tmp_path, page,
                        json.dumps({"broken": "", "sweep": True, "stacked": True}))
        for name, sheet in {**BROKEN_DRAWERS, **USABLE_DRAWERS}.items():
            (tmp_path / name).mkdir()
            broken[name] = run_node(script, tmp_path / name, page,
                                    json.dumps({"broken": sheet, "sweep": False, "stacked": False}))
    assert not _drawer_findings(seen), "\n".join(_drawer_findings(seen))
    visual_review("shape-pin", "Diagnosis' Load drawer", _drawer_shapes(seen))
    assert seen["font"] and all(state == "loaded" for state in seen["font"]), seen["font"]
    dragged = _drawer_findings(broken["one-region"])
    assert any(line.startswith("the list moved when the details scrolled") for line in dragged), \
        dragged
    cut = _drawer_findings(broken["clipped"])
    assert any("the tree is cut in its region" in line for line in cut), cut
    squeezed = _drawer_findings(broken["squeezed"])
    assert not any("the tree is cut in its region" in line for line in squeezed), squeezed
    assert any("in the type as served the tree is not whole" in line
               for line in _drawer_shapes(broken["squeezed"])), _drawer_shapes(broken["squeezed"])
    apart = broken["apart"]
    assert _drawer_findings(apart) == [], _drawer_findings(apart)
    assert any("not side by side at one top" in line for line in _drawer_shapes(apart)), \
        _drawer_shapes(apart)


def _both_pages(root, monkeypatch):
    """Diagnosis (its Load drawer, the clinical preset) and Models (the research preset) in
    one shell, the other pages empty, for an operator, the demo workspace's model served."""
    from src.webui import shell
    from src.webui.components import diagnosis_panel as dp
    from src.webui.components import models_page as mp

    operator_mode(monkeypatch)
    status = _status(root)
    monkeypatch.setattr(mp, "read_status", lambda: (status, None))
    monkeypatch.setattr(dp.card, "read_status_within", lambda *a, **k: (status, None))
    monkeypatch.setattr(dp.card, "served_facts", lambda s, **k: {
        "key": dp.card.served_key(s), "operator": True, "workspaces": [], "serving": None,
        "item": None, "item_problem": None, "recorded": None, "trained": None,
        "cohorts": None})
    with gr.Blocks() as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab,
                                 shell.MODELS: mp.create_models_page})
    return demo


#: Each preset's tools bar as drawn (Models, then Diagnosis' Load drawer): its labels' type
#: and bottom edge, the bar's children on the search group's line and after it, the bar's
#: content edge, and the search box against its role's floor (`--shep-w-grow-min`, resolved
#: in the box's own type by a probe beside it).
_TOOLBAR_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
const measure = (p) => {
  const q = (s) => document.querySelector(s);
  const search = q(`#${p}-searchrow`), bar = search.parentElement;
  const lbl = (e) => { if (!e) { return null; } const cs = getComputedStyle(e), b = e.getBoundingClientRect();
    return { size: cs.fontSize, weight: cs.fontWeight, family: cs.fontFamily, bottom: b.bottom }; };
  const s = search.getBoundingClientRect();
  // A group is whole when its own parts (its label, box, select and buttons) share one line.
  const whole = (c) => { const parts = [...c.querySelectorAll('.shep-search-lbl, .shep-bar-lbl, input, textarea, '
      + 'button, .wrap:has(> .wrap-inner), label')].filter((x) => x.getClientRects().length && x.getBoundingClientRect().width > 1)
      .map((x) => x.getBoundingClientRect());
    return !parts.length || Math.max(...parts.map((r) => r.top)) < Math.min(...parts.map((r) => r.bottom)); };
  const kids = [...bar.children].filter((c) => c.getBoundingClientRect().height > 0).map((c) => {
    const b = c.getBoundingClientRect();
    return { id: c.id, grp: c.classList.contains('shep-grp'), note: c.classList.contains('shep-bar-note'),
             top: b.top, bottom: b.bottom, left: b.left, right: b.right, whole: whole(c),
             onLine: Math.min(b.bottom, s.bottom) - Math.max(b.top, s.top) > (s.bottom - s.top) / 2 };
  });
  const cs = getComputedStyle(bar), bb = bar.getBoundingClientRect();
  const input = q(`#${p}-search input, #${p}-search textarea`);
  const probe = document.createElement('div');
  probe.style.cssText = 'position:absolute;visibility:hidden;width:var(--shep-w-grow-min)';
  probe.style.font = getComputedStyle(input).font;
  input.parentElement.appendChild(probe);
  const floor = probe.getBoundingClientRect().width; probe.remove();
  return { search: lbl(q(`#${p}-search-lbl .shep-search-lbl`)), order: lbl(q('#shep-mp-order-lbl .shep-bar-lbl')),
           kids, barRight: bb.right - parseFloat(cs.paddingRight) - parseFloat(cs.borderRightWidth),
           box: input.getBoundingClientRect().width, floor };
};
(async () => {
  const browser = await chromium.launch();
  const out = {};
  // A run's windows and the style sheet it adds (`_TOOLBAR_STYLES`: wider type, a broken group).
  const CFG = JSON.parse(process.argv[3] || '{"sizes": [[1850, 960], [1280, 720]], "css": ""}');
  for (const [w, h] of CFG.sizes) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h },
                                                   deviceScaleFactor: 1 })).newPage();
    await page.addInitScript(QUEUE_JS);
    if (CFG.css) {
      await page.addInitScript((css) => { document.addEventListener('DOMContentLoaded', () => {
        const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st); }); }, CFG.css);
    }
    const idle = () => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.idle(), null, { timeout: 30000 });
    await page.goto(process.argv[2], { waitUntil: 'load' });
    await page.waitForSelector('#shep-dx-change-btn:not([disabled])', { timeout: 60000 });
    await idle();
    await page.click('#shep-tab-research-button');
    await page.click('#shep-page-models-button');
    await page.waitForSelector('#shep-models-research-rows [data-key]', { state: 'attached', timeout: 30000 });
    await idle();
    const models = await page.evaluate(measure, 'shep-models-research');
    await page.click('#shep-tab-clinical-button');
    await page.click('#shep-dx-change-btn');
    await page.waitForSelector('#shep-models-clinical-rows [data-key]', { state: 'attached', timeout: 30000 });
    await idle();
    const drawer = await page.evaluate(measure, 'shep-models-clinical');
    out[`${w}x${h}`] = { models, drawer };
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


#: **The toolbar under other type** (LR1c, `_TOOLBAR_JS`' style sheet): wider type, where Order
#: wraps to a line of its own, whole, beside nothing (usable: its shape is reported); and a broken
#: one, Order's label and its select parted onto two lines (a group no longer whole).
_TOOLBAR_STYLES = {
    "wider": "html body .gradio-container .shep-bar { letter-spacing: 0.45em !important; }",
    "split": "html body #shep-page-models #shep-mp-controls.shep-mp-order-row.shep-grp { "
             "flex-wrap: wrap !important; width: 4rem !important; flex: 0 0 4rem !important; }",
}


def _toolbar_judged(seen):
    """**What a reader cannot do with the toolbar, and its pinned shape** (`_TOOLBAR_JS`), one line
    each, as ``(gate, shapes, words)``: the gate's (LR1c), each group whole on a line of its own
    (its label and its box or select together), the bar's notes under the groups, the search box
    at or above its role's floor; the shapes, visual review (the PLAN's §5.2: `_TOOLBAR_JS`' one
    line and its 1 px end), Search and Order on the search group's line and nothing else there,
    the search reaching the bar's end, the labels on one bottom edge; the labels' one type, copy
    review (label styles)."""
    gate, shapes, words = [], [], []
    for size, at in seen.items():
        labels = [at["models"]["search"], at["models"]["order"], at["drawer"]["search"]]
        if len({(lb["size"], lb["weight"], lb["family"]) for lb in labels}) != 1:
            words.append(f"{size}: the toolbar's labels in more than one type: {labels}")
        if abs(labels[0]["bottom"] - labels[1]["bottom"]) > 1:
            shapes.append(f"{size}: Search's and Order's labels off one bottom edge: {labels[:2]}")
        for preset, bar in (("models", at["models"]), ("drawer", at["drawer"])):
            for kid in bar["kids"]:
                if kid["grp"] and not kid["whole"]:
                    gate.append(f"{size} {preset}: the group {kid['id']} is not whole on one line: {kid}")
            groups = [k for k in bar["kids"] if k["grp"]]
            below = max((k["bottom"] for k in groups), default=0)
            if not all(k["top"] >= below - 0.5 for k in bar["kids"] if k["note"]):
                gate.append(f"{size} {preset}: a note of the bar beside its groups: {bar['kids']}")
            if bar["box"] < bar["floor"] - 1:
                gate.append(f"{size} {preset}: the search box under its floor: {bar['box']} < {bar['floor']}")
            line = [k for k in bar["kids"] if k["onLine"]]
            if not line or not all(k["grp"] for k in line):
                shapes.append(f"{size} {preset}: the search group's line holds more than groups: {bar['kids']}")
            elif abs(line[-1]["right"] - bar["barRight"]) > 1:
                shapes.append(f"{size} {preset}: the line ends {bar['barRight'] - line[-1]['right']:.1f} px short "
                              "of the bar's end")
        on_line = [k["id"] for k in at["models"]["kids"] if k["onLine"]]
        if on_line != ["shep-models-research-searchrow", "shep-mp-controls"]:
            shapes.append(f"{size} models: Search and Order not on one line: {on_line}")
    return gate, shapes, words


def test_search_and_order_share_one_line_one_label_style_in_both_presets(
        root, serving, monkeypatch, tmp_path):
    """D14 / SW-LK4d (the owner's decision of 2026-11-24): Search and Order are one toolbar
    line through one component in Models and in Diagnosis' Load drawer. The drawer's tools
    were a row of fields of their own (the count squeezed beside the search box) where Models'
    are the shared bar. Now both presets draw the one bar (``shep-bar``): on the search
    group's line only groups (Search with its box and Clear; Models' Order), the search taking
    the line's free width to the bar's end, the bar's notes (the count) a row of their own
    under the line; the labels in one type (size, weight, family) on one bottom edge (±1 px);
    the search box at or above its role's floor (``shep-w-search``). At 1850 x 960 and the
    display floor. Fails before: the drawer's count shared the search's line and the search
    stopped short of the bar's end.

    LR1c (the PLAN's §5.2, `_toolbar_judged`): the gate is that each group is whole, the notes
    under the groups and the box at its floor; the one line, its 1 px end and the labels' one
    bottom edge are shapes, reported for visual review, and the labels' one type copy review.
    Under wider type (`_TOOLBAR_STYLES`' ``wider``) Order wraps whole to a line of its own: usable,
    no gate finding, its shape reported (it failed before, the documented false failure); a
    broken group (``split``: Order's label and select on two lines) fails."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.review import copy_review, visual_review
    from tests.fixtures.served_page import served

    demo, _ctx, clinical, research = _component("clinical", both=True)
    for handle in (clinical, research):
        assert "shep-w-search" in (handle.search.elem_classes or []), handle.search.elem_classes
    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    script = _TOOLBAR_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
    other = {}
    with served(_both_pages(root, monkeypatch), **mount_options()) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")])
        for name, css in _TOOLBAR_STYLES.items():
            (tmp_path / name).mkdir()
            other[name] = run_node(script, tmp_path / name, base[:-len("gradio_api")],
                                   json.dumps({"sizes": [[1850, 960], [1280, 720]], "css": css}))
    gate, shapes, words = _toolbar_judged(seen)
    assert gate == [], "\n".join(gate)
    visual_review("shape-pin", "the model list's toolbar", shapes)
    copy_review("label-styles", "the model list's toolbar", words)
    wider = _toolbar_judged(other["wider"])
    assert wider[0] == [], "\n".join(wider[0])
    assert [line for line in wider[1] if "not on one line" in line], wider
    visual_review("shape-pin", "the model list's toolbar, wider type", wider[1])
    split = _toolbar_judged(other["split"])[0]
    assert [line for line in split if "shep-mp-controls is not whole" in line], split


_DRAWER_HEAD_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
const SIZES = [[1850, 960], [1280, 900], [1440, 1600], [1280, 720]];
(async () => {
  const browser = await chromium.launch();
  const out = {};
  for (const [w, h] of SIZES) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h },
                                                   deviceScaleFactor: 1 })).newPage();
    await page.addInitScript(QUEUE_JS);
    const idle = () => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.idle(), null, { timeout: 30000 });
    await page.goto(process.argv[2], { waitUntil: 'load' });
    await page.waitForSelector('#shep-dx-change-btn:not([disabled])', { timeout: 60000 });
    await idle();
    await page.click('#shep-dx-change-btn');
    await page.waitForSelector('#shep-models-clinical-rows [data-key]', { state: 'attached', timeout: 30000 });
    await idle();
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    out[`${w}x${h}`] = await page.evaluate(() => {
      const drawer = document.querySelector('#shep-dx-change');
      const edge = drawer.getBoundingClientRect().right - (parseFloat(getComputedStyle(drawer).borderRightWidth) || 0);
      // Each word drawn in the title and the task segment, where the browser draws it.
      const words = [];
      for (const root of [document.querySelector('#shep-dx-change-title'), document.querySelector('#shep-dx-change-task')]) {
        const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
        for (let n = walk.nextNode(); n; n = walk.nextNode()) {
          const re = /\S+/g;
          for (let m = re.exec(n.textContent); m; m = re.exec(n.textContent)) {
            const range = document.createRange();
            range.setStart(n, m.index); range.setEnd(n, m.index + m[0].length);
            for (const b of range.getClientRects()) { words.push({ word: m[0], right: b.right }); }
          }
        }
      }
      const labels = [...document.querySelectorAll('#shep-dx-change-task label')].map((l) => {
        const span = l.querySelector('span') || l;
        return { text: l.innerText.trim(), whole: span.scrollWidth <= span.clientWidth + 1 };
      });
      return { edge, past: words.filter((x) => x.right > edge + 0.5), labels,
               drawer: [drawer.scrollWidth, drawer.clientWidth],
               page: [document.scrollingElement.scrollWidth, innerWidth] };
    });
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_drawers_title_and_task_segment_stay_inside_it_at_every_window(
        root, serving, monkeypatch, tmp_path):
    """V-19 (FL-UI-03's T04 review line, the WebUI skill §2): stacked at 390 x
    844 the Load for inference drawer's title note ran 217 px and its task
    segment 49 px past the drawer's right edge, cut ("operator controls · one
    mo", "Patients-like-"): both took their one line's width and never gave
    way. In a real browser (skipped without Node and Playwright), the drawer
    open for an operator at 1850 x 960, 1280 x 900, 1440 x 1600 (stacked) and the display floor's
    1280 x 720 (390 x 844, where it was found, is below the floor, drawn as at it):
    every word of its title and of its task segment is drawn inside the
    drawer, each segment label whole (no ellipsis), and nothing scrolls
    sideways, the drawer or the page. Fails on 78444a6 at 390 x 844."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    with served(_diagnosis_page(root, monkeypatch), **mount_options()) as base:
        seen = run_node(_DRAWER_HEAD_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")])
    assert set(seen) == {"1850x960", "1280x900", "1440x1600", "1280x720"}
    for size, got in seen.items():
        assert got["past"] == [], (size, got)
        assert [label["text"] for label in got["labels"]] == [
            "All tasks", "Disease", "Gene", "Patients-like-me"], (size, got)
        assert all(label["whole"] for label in got["labels"]), (size, got)
        assert got["drawer"][0] <= got["drawer"][1] and got["page"][0] <= got["page"][1], (size, got)


#: The Load drawer open, a file chosen, at each window: its facts' title, with
#: "↑ Back to the list", as the browser draws it.
_FACTS_TITLE_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
const ROWS = '#shep-models-clinical-rows', FACTS = '#shep-models-clinical-facts';
const SIZES = [[1850, 960], [1280, 1280], [1440, 1600]];
(async () => {
  const browser = await chromium.launch();
  const out = {};
  for (const [w, h] of SIZES) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h },
                                                   deviceScaleFactor: 1 })).newPage();
    await page.addInitScript(QUEUE_JS);
    const idle = () => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.idle(), null, { timeout: 30000 });
    await page.goto(process.argv[2], { waitUntil: 'load' });
    await page.waitForSelector('#shep-dx-change-btn:not([disabled])', { timeout: 60000 });
    await idle();
    await page.click('#shep-dx-change-btn');
    await page.waitForSelector(`${ROWS} [data-key]`, { state: 'attached', timeout: 30000 });
    await idle();
    const key = await page.$eval(`${ROWS} tr[data-key]:not([hidden])`, (r) => r.getAttribute('data-key'));
    await page.click(`${ROWS} tr[data-key="${key}"]`);
    await page.waitForFunction(([F, k]) => { const t = document.querySelector(F + ' [data-facts-key]');
      return !!t && t.getAttribute('data-facts-key') === k; }, [FACTS, key], { timeout: 30000 });
    await idle();
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    out[`${w}x${h}`] = await page.evaluate((F) => {
      const title = document.querySelector(F + ' [data-facts-key]');
      const back = title.querySelector('button.shep-back-list');
      const tb = title.getBoundingClientRect(), bb = back.getBoundingClientRect();
      const lines = (e) => { const range = document.createRange(); range.selectNodeContents(e);
        return new Set([...range.getClientRects()].map((x) => Math.round(x.top))).size; };
      const mid = (e) => { const b = e.getBoundingClientRect(); return b.top + b.height / 2; };
      // Each word drawn in the title, where the browser draws it.
      const past = [];
      const walk = document.createTreeWalker(title, NodeFilter.SHOW_TEXT);
      for (let n = walk.nextNode(); n; n = walk.nextNode()) {
        const re = /\S+/g;
        for (let m = re.exec(n.textContent); m; m = re.exec(n.textContent)) {
          const range = document.createRange();
          range.setStart(n, m.index); range.setEnd(n, m.index + m[0].length);
          for (const b of range.getClientRects()) {
            if (b.width && (b.left < tb.left - 0.5 || b.right > tb.right + 0.5)) { past.push(m[0]); }
          }
        }
      }
      return { layout: document.documentElement.getAttribute('data-shep-layout'),
               shown: getComputedStyle(back).display !== 'none',
               backLines: back.offsetParent ? lines(back) : 0,
               // Its words' one-line width and the room the title gives it: read with its own
               // wrap held off for the measure alone, put back before anything is painted.
               backOne: (() => { const was = back.style.whiteSpace; back.style.whiteSpace = 'nowrap';
                 const w = back.scrollWidth; back.style.whiteSpace = was; return w; })(),
               backRoom: title.clientWidth - parseFloat(getComputedStyle(title).paddingLeft)
                 - parseFloat(getComputedStyle(title).paddingRight),
               backWhole: back.scrollWidth <= back.clientWidth && back.scrollHeight <= back.clientHeight,
               backIn: bb.left >= tb.left - 0.5 && bb.right <= tb.right + 0.5,
               backHeight: Math.round(bb.height), past,
               chipBesideName: Math.abs(mid(title.querySelector('.shep-tag')) - mid(title.querySelector('b'))) < 2,
               page: [document.scrollingElement.scrollWidth, innerWidth] };
    }, FACTS);
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_back_to_the_list_keeps_its_words_on_one_line_in_a_stacked_drawer(
        root, serving, monkeypatch, tmp_path):
    """V-23 (the verification of 78444a6, R-28's look): stacked, the Load
    drawer's chosen model's title kept "↑ Back to the list" beside the name
    and the "selected" chip, and the button got what they left: 57 px at 390
    x 844, its words on three lines inside its 32 px box; 117 px and two
    lines at 1280 x 1280. In a real browser (skipped without Node and
    Playwright), the drawer open for an operator and a file chosen: stacked
    (1280 x 1280, the display floor's width, and 1440 x 1600; 760 x 1000 and
    390 x 844, where it was found, are below the floor) the button's words wrap only where no line
    of the title can hold them (LR-S2, 2026-12-08: never a line count pinned), whole,
    inside its box and the title, taking a line of its own when the name and
    chip leave it no room; every word of the title inside it; nothing scrolls
    sideways. Side by side at 1850 x 960, unchanged: no button, the chip
    beside the name. Fails on 78444a6 at 760 x 1000 and 390 x 844."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    with served(_diagnosis_page(root, monkeypatch), **mount_options()) as base:
        seen = run_node(_FACTS_TITLE_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")])
    side = seen.pop("1850x960")
    assert side["layout"] == "side" and not side["shown"], side
    assert side["chipBesideName"] and side["past"] == [], side
    assert set(seen) == {"1280x1280", "1440x1600"}
    for size, got in seen.items():
        assert got["layout"] == "stack" and got["shown"], (size, got)
        # Its words wrap only where no line of the title can hold them (LR-S2's test rule: no line
        # count pinned; V-23's defect was a button squeezed beside the name, three lines in 57 px).
        assert got["backLines"] == 1 or got["backOne"] > got["backRoom"] + 0.5, (size, got)
        assert got["backWhole"] and got["backIn"], (size, got)
        assert got["past"] == [], (size, got)
        # Its 32 px box is a shape (the PLAN's §5.2, LR1f): reported, never failed; its words
        # whole and inside it are the gate's (above).
        if got["backHeight"] != 32:
            from tests.fixtures.review import visual_review

            visual_review("shape-pin", f"Back to the list at {size}",
                          [f"its box is {got['backHeight']} px tall, not 32"])
        assert got["page"][0] <= got["page"][1], (size, got)


#: The Load drawer open side by side, a file chosen, its facts region read at its top state at
#: each window height of ``process.argv[3]`` (JSON) at 1850 px wide: each group title (a section's
#: heading) the region shows above its edge, and whether any line of what it heads shows too.
_FACTS_EDGE_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
const ROWS = '#shep-models-clinical-rows', FACTS = '#shep-models-clinical-facts';
(async () => {
  const browser = await chromium.launch();
  const out = {};
  const heights = JSON.parse(process.argv[3]);
  const page = await (await browser.newContext({ viewport: { width: 1850, height: heights[0] },
                                                 deviceScaleFactor: 1 })).newPage();
  await page.addInitScript(QUEUE_JS);
  const idle = () => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.idle(), null, { timeout: 30000 });
  await page.goto(process.argv[2], { waitUntil: 'load' });
  await page.waitForSelector('#shep-dx-change-btn:not([disabled])', { timeout: 60000 });
  await idle();
  await page.click('#shep-dx-change-btn');
  await page.waitForSelector(`${ROWS} [data-key]`, { state: 'attached', timeout: 30000 });
  await idle();
  const key = await page.$eval(`${ROWS} tr[data-key]:not([hidden])`, (r) => r.getAttribute('data-key'));
  await page.click(`${ROWS} tr[data-key="${key}"]`);
  await page.waitForFunction(([F, k]) => { const t = document.querySelector(F + ' [data-facts-key]');
    return !!t && t.getAttribute('data-facts-key') === k; }, [FACTS, key], { timeout: 30000 });
  await idle();
  for (const h of heights) {
    await page.setViewportSize({ width: 1850, height: h });
    await page.$eval(FACTS, (el) => { el.scrollTop = 0; });
    await page.waitForTimeout(400);
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    out[h] = await page.evaluate((F) => {
      const el = document.querySelector(F);
      const r = el.getBoundingClientRect(), edge = r.top + el.clientTop + el.clientHeight;
      // The edge the region would have at its whole height (its cut given back).
      const whole = edge + (parseFloat(el.getAttribute('data-shep-more-cut')) || 0);
      // A line shows where half its height or more lies above the edge.
      const shows = (q) => q.height > 0 && q.top + q.height / 2 < edge;
      const wouldShow = (q) => q.height > 0 && q.top + q.height / 2 < whole;
      const lines = (node) => { const got = [], walk = document.createTreeWalker(node, NodeFilter.SHOW_TEXT);
        for (let n = walk.nextNode(); n; n = walk.nextNode()) {
          if (!n.data.trim()) { continue; }
          const range = document.createRange(); range.selectNodeContents(n);
          got.push(...range.getClientRects());
        }
        return got; };
      const titles = [...el.querySelectorAll('.shep-facts-sec')].map((sec) => {
        const head = sec.querySelector('h3'), body = sec.querySelector('.shep-facts-bd');
        return { title: head.textContent.trim(), shown: lines(head).some(shows), whole: lines(head).some(wouldShow),
                 heads: !!body && lines(body).length > 0, said: !!body && lines(body).some(shows) };
      });
      return { layout: document.documentElement.getAttribute('data-shep-layout'),
               over: el.scrollHeight > el.clientHeight + 1, more: el.hasAttribute('data-shep-more'), titles };
    }, FACTS);
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_load_drawers_facts_run_to_their_foot_a_group_title_kept_in_view(root, serving, monkeypatch, tmp_path):
    """**A group title may stand at the facts' edge** (checkpoint A's question 10, the owner's answer
    (b) of 2026-12-09: a region runs to its foot and the fade says more lies below; D4 withdrawn
    for titles). Side by side at 1850 x 960 the Load drawer's facts end at their "Data" title,
    every row it heads under the edge (DR-12); LR4d had the shared cut send the title under the
    edge with its rows, a blank kept under the line above. In a real browser (skipped without Node
    and Playwright), the drawer open for an operator and a file chosen, its facts read at their top
    state as the window's height runs past each group's place: wherever the region overflows it
    draws its cue, and no group title the region's whole height shows is sent under its edge (the
    cut, where one is given, never takes a title's line). Fails on 9106553 (at 960 the "Uses"
    title under the cut). A relation, at every height of the sweep: no height is a pass line."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    heights = list(range(960, 700, -12))
    with served(_diagnosis_page(root, monkeypatch), **mount_options()) as base:
        seen = run_node(_FACTS_EDGE_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], json.dumps(heights))
    assert set(seen) == {str(h) for h in heights}
    assert any(got["over"] for got in seen.values()), seen
    for height, got in seen.items():
        assert got["layout"] == "side", (height, got)
        assert got["more"] or not got["over"], (height, got)
        sent_under = [t["title"] for t in got["titles"] if t["whole"] and not t["shown"]]
        assert sent_under == [], (height, got)


#: **A stand-in model tree under the tree's own script** (the recheck of the LR fix, 2026-12-09):
#: the real `MODEL_LIST_JS` (its path the script's first argument) in Chromium, on a region that
#: scrolls under the tree's sticky header (41 px), with a foot room of 38 px (the region's scroll
#: padding), each run's row a fold button and two lines of words, each file's row one line, the
#: list located on ``data-locate`` as the server draws it. ``choice``: the reader's wheel, then
#: their scroll leaves the header's edge across a run's words (its fold behind the header) or its
#: last file's (no control behind it), and a file row standing whole in view is chosen as a reader
#: chooses it (a pointer, then the server's drawing: the row marked ``shep-on``, the list naming
#: it); the region then settles 10 px shorter, then short enough to cut the row; and a row the
#: region's foot cuts, chosen.
#: ``hold``: the list located near its end, then the region shortened so the row is cut, with no
#: act, after each act of a reader the region hears (dispatched where the reader makes it: a row),
#: after a scroll by another script, and after a real wheel; then the list drawn again (a row's
#: class, as Gradio patches it).
_TREE_STANDIN_JS = r"""
const fs = require('fs');
const { chromium } = require('playwright');
const JS = fs.readFileSync(process.argv[2], 'utf8'), PART = process.argv[3];
const RUNS = Array.from({ length: 10 }, (_, r) => `<tr class="shep-tree-run"><td><button class="shep-fold"
  data-fold="r${r}" aria-expanded="true"><span>v</span></button>run ${r}, its name long enough to take two lines</td>
  <td>run</td></tr>` + [0, 1, 2].map((f) => `<tr data-key="r${r}f${f}" data-in="r${r}"><td>file r${r}f${f}.pt</td>
  <td>epoch ${f}</td></tr>`).join('')).join('');
const doc = (key) => `<!doctype html><html><head><style>
  body { margin: 0; font: 15px/20px sans-serif; }
  #reg { width: 420px; margin: 40px; overflow-y: auto; scroll-padding-bottom: 38px; }
  table { border-collapse: separate; border-spacing: 0; width: 100%; }
  th { position: sticky; top: 0; z-index: 1; height: 25px; padding: 8px 10px; background: #eee; text-align: left; }
  td { padding: 4px 10px; vertical-align: top; }
  button { width: 20px; height: 20px; margin: 0 6px 0 0; padding: 0; vertical-align: top; }
</style></head><body><div id="el"><div id="reg" style="height: 300px"><div data-locate="${key}">
  <table class="shep-mtree"><thead><tr><th>Model</th><th>Saved</th></tr></thead><tbody>${RUNS}</tbody></table>
</div></div></div></body></html>`;
const TOOLS = () => {
  const g = document.getElementById('reg'), H = g.querySelector('th').getBoundingClientRect().height, ROOM = 38;
  const box = (e) => { const b = e.getBoundingClientRect(), t = g.getBoundingClientRect().top + g.clientTop;
    return [b.top - t, b.bottom - t]; };
  const T = window.T = {
    g, H,
    frames: (n = 3) => new Promise((done) => { const f = (k) => (k ? requestAnimationFrame(() => f(k - 1)) : done()); f(n); }),
    // The region's scroll once it holds still (a wheel's scroll may be animated).
    still: async () => { let last = -1, same = 0;
      for (let i = 0; i < 120 && same < 5; i++) { await T.frames(1); same = g.scrollTop === last ? same + 1 : 0; last = g.scrollTop; }
      return g.scrollTop; },
    row: (key) => g.querySelector(`tr[data-key="${key}"]`),
    box: (key) => box(T.row(key)),
    whole: (key) => { const [a, b] = box(T.row(key)); return a >= H - 0.5 && b <= g.clientHeight + 0.5; },
    // Whole between the header's edge and the foot's room.
    clear: (key) => { const [a, b] = box(T.row(key)); return a >= H - 0.5 && b <= g.clientHeight - ROOM + 0.5; },
    // The fold buttons any part of which lies behind the header.
    under: () => [...g.querySelectorAll('button')].filter((c) => { const [a, b] = box(c); return b > 0.5 && a < H - 0.5; }).length,
    keys: () => [...g.querySelectorAll('tr[data-key]')].map((r) => r.getAttribute('data-key')),
    // A reader's choice: their pointer on the row, then the server's drawing of it.
    choose: (key) => { T.row(key).dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
      T.row(key).classList.add('shep-on'); g.querySelector('[data-locate]').setAttribute('data-locate', key); },
  };
};
const open = async (page, key) => {
  await page.setContent(doc(key));
  await page.evaluate(TOOLS);
  await page.evaluate((js) => { new Function('element', 'trigger', js)(document.getElementById('el'), () => {}); }, JS);
  return page.evaluate(() => T.still());
};
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 900, height: 700 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  const out = { errors };
  if (PART === 'choice') {
    out.cases = [];
    for (const [words, run] of [['run', 2], ['file', 2], ['run', 5], ['file', 5]]) {
      for (const cut of [0.25, 0.5, 0.75]) {
        await open(page, 'r0f0');
        out.cases.push(await page.evaluate(async ([words, run, cut]) => {
          const g = T.g, runRow = g.querySelectorAll('tr.shep-tree-run')[run];
          const cell = (words === 'run' ? runRow : runRow.nextElementSibling.nextElementSibling.nextElementSibling).cells[0];
          const range = document.createRange();
          range.selectNodeContents(cell.lastChild);
          const lines = [...range.getClientRects()], line = lines[lines.length - 1];
          // The reader's wheel lets go of the page's hold; their scroll leaves the header's edge
          // `cut` of the way down the line.
          g.dispatchEvent(new WheelEvent('wheel', { bubbles: true }));
          g.scrollTop = Math.round(line.top - (g.getBoundingClientRect().top + g.clientTop) + g.scrollTop
                                   + line.height * cut - T.H);
          const reader = await T.still(), under = T.under();
          const shown = T.keys().filter((k) => T.clear(k)), key = shown[Math.floor(shown.length / 2)];
          T.choose(key);
          const chosen = await T.still();
          g.style.height = '290px';
          const settled = await T.still(), stillClear = T.clear(key);
          g.style.height = Math.round(T.box(key)[0] + 10) + 'px';
          const cutBy = await T.still();
          return { words, run, cut, key, reader, under, chosen, settled, stillClear, cutBy, wholeAfter: T.whole(key) };
        }, [words, run, cut]));
      }
    }
    await open(page, 'r0f0');
    out.partial = await page.evaluate(async () => {
      const g = T.g;
      g.dispatchEvent(new WheelEvent('wheel', { bubbles: true }));
      for (let s = 200; s < 340; s += 7) {
        g.scrollTop = s;
        const reader = await T.still(), V = g.clientHeight;
        const key = T.keys().find((k) => { const [a, b] = T.box(k); return a < V - 4 && b > V + 4; });
        if (!key) { continue; }
        T.choose(key);
        const chosen = await T.still();
        return { key, reader, chosen, clear: T.clear(key), under: T.under() };
      }
      return null;
    });
  } else {
    const KEY = 'r6f1';
    const after = (act) => page.evaluate(async ([KEY, act]) => {
      const g = T.g, located = g.scrollTop, clear = T.clear(KEY);
      let reader = located;
      if (act === 'scroll') { g.scrollTop -= 40; reader = await T.still(); }
      else if (act) { T.row('r6f0').dispatchEvent(new Event(act, { bubbles: true })); }
      g.style.height = '200px';
      const resized = await T.still(), clearResized = T.clear(KEY);
      T.row('r6f0').classList.add('shep-drawn');
      return { act, located, clear, reader, resized, clearResized, redrawn: await T.still() };
    }, [KEY, act]);
    out.acts = [];
    for (const act of [null, 'wheel', 'touchstart', 'pointerdown', 'keydown', 'focusin', 'scroll']) {
      await open(page, KEY);
      out.acts.push(await after(act));
    }
    const located = await open(page, KEY);
    const at = await page.evaluate(() => { const b = T.g.getBoundingClientRect(); return [b.left + b.width / 2, b.top + b.height / 2]; });
    await page.mouse.move(at[0], at[1]);
    await page.mouse.wheel(0, -120);
    await page.evaluate(() => T.still());
    out.wheel = { ...(await after('')), located };
  }
  console.log(JSON.stringify(out));
  await browser.close();
})();
"""


def _tree_standin(tmp_path, part):
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    script = tmp_path / "tree.js"
    script.write_text(ml.MODEL_LIST_JS, encoding="utf-8")
    seen = run_node(_TREE_STANDIN_JS, tmp_path, str(script), part, timeout=200)
    assert seen["errors"] == [], seen["errors"]
    return seen


def test_a_row_chosen_where_it_stands_in_view_keeps_the_readers_scroll(tmp_path):
    """**CHOICE-JUMP-1** (the recheck of the LR fix, 2026-12-09): a row the operator chooses is
    located again (`MODEL_LIST_JS`' ``|chosen``), and the tree's order (then: no control behind
    the header, the row whole, no line of words cut by the header's edge, none behind it; since
    checkpoint A's answers the first two, then the browser's nearest position) placed it even
    where it stood whole in view: the list moved 4 to 13 px under the reader's pointer, to
    clear the header's edge of another row's words or fold, after the server's answer. On the
    stand-in tree (`_TREE_STANDIN_JS` ``choice``), in Chromium: chosen where it stands whole
    between the header's edge and the foot's room, whatever the reader's scroll leaves behind the
    header or cuts with its edge, the row leaves the reader's scroll where it is, also as the
    region settles 10 px shorter with the row still clear; once the region's foot cuts it, the
    page places it whole again (the hold the choice makes still serves it); and a row the foot
    cuts, chosen by its part in view, is placed whole with no fold behind the header. Fails on
    `6412f5e` (the list moved 5 to 36 px in every case)."""
    seen = _tree_standin(tmp_path, "choice")
    assert len(seen["cases"]) == 12, seen["cases"]
    assert {c["words"] for c in seen["cases"] if c["under"]} == {"run"}, seen["cases"]
    for case in seen["cases"]:
        assert case["chosen"] == case["reader"], case
        assert case["stillClear"] and case["settled"] == case["reader"], case
        assert case["wholeAfter"] and case["cutBy"] != case["settled"], case
    partial = seen["partial"]
    assert partial and partial["chosen"] != partial["reader"], partial
    assert partial["clear"] and partial["under"] == 0, partial


def test_the_trees_hold_lets_go_at_the_readers_first_act_in_its_region(tmp_path):
    """**HOLD-PROOF-1** (the recheck of the LR fix, 2026-12-09): the page places the located row
    again as its region settles or the list is drawn again (`MODEL_LIST_JS`' hold: the drawer's
    list is drawn before its region takes its height) until the reader acts in the region, and
    no test said it let go. On the stand-in tree (`_TREE_STANDIN_JS` ``hold``), in Chromium: with
    no act, the region shortened so the row is cut, the page places it whole again (the hold is
    live); after each act of a reader the region hears (a wheel, a touch, a pointer, a key, the
    focus), after another script's scroll and after a real wheel, the region shortened and the
    list drawn again leave the scroll where the reader or that script left it."""
    seen = _tree_standin(tmp_path, "hold")
    control, *acts = seen["acts"]
    assert control["act"] is None and control["clear"], control
    assert control["resized"] != control["located"] and control["clearResized"], control
    assert [a["act"] for a in acts] == ["wheel", "touchstart", "pointerdown", "keydown", "focusin", "scroll"]
    for act in acts:
        assert act["clear"] and not act["clearResized"], act
        assert act["resized"] == act["redrawn"] == act["reader"], act
    assert acts[-1]["reader"] != acts[-1]["located"], acts[-1]
    wheel = seen["wheel"]
    assert wheel["reader"] != wheel["located"], wheel
    assert wheel["resized"] == wheel["redrawn"] == wheel["reader"], wheel


def test_in_use_is_matched_by_the_full_fingerprint_only(root, serving, monkeypatch):
    sha = root["shas"]["model-05.pt"]
    serving["value"]["served_identity"]["checkpoint"]["sha256"] = sha[:12] + "f" * 52
    listing = ml.list_models("demo", operator_request(monkeypatch))
    html = ml.list_html(listing, None, ml.PRESETS["clinical"])
    assert "In use now" not in html and "In use<" not in html


def test_each_rows_recorded_tests_come_from_the_ledger_beside_it(root, serving, monkeypatch):
    from src.evaluation.sidecar import empty_ledger, write_ledger

    checkpoints = root["workspace"] / "runs" / "gatv2"
    write_ledger(checkpoints / RUNS[0][1] / "checkpoints" / "evaluations.json",
                 empty_ledger(), None)
    (checkpoints / RUNS[1][1] / "checkpoints" / "evaluations.json").write_text("{not json")
    listing = ml.list_models("demo", operator_request(monkeypatch))
    recorded = listing["recorded"]
    assert recorded[_key("model-12.pt")]["state"] == "none"
    assert recorded[_key("model-05.pt")]["state"] == "not_read"
    assert recorded[_key("model-03.pt")]["state"] == "no_ledger"
    assert _key("broken.pt") not in recorded                      # unreadable: no state


def test_contested_and_unchecked_are_counted_apart_from_the_report_store(root, monkeypatch):
    """A record whose group's runs differ in its version's report store
    (``contested``, a description since K8-6r.2) is counted; one whose
    comparison is incomplete (its store, or a version the registry does not
    list) is counted apart and never as agreeing, and never hides a known
    difference (M5-3 review EVAL-3: one uncheckable record turned
    "2 · 1 contested" into "3 · contested state not checked"). The row keeps
    one " · " (the skill's §5). The four records are real ones, registered in
    order, since the listing reads every record through the readers' one
    listing (K8-6e.1): only records that read as results are counted."""
    import src.evaluation.report_store as report_store
    import src.evaluation.sidecar as sidecar
    from src.webui.components import renderers as r
    from tests.unit.test_evaluation_sidecar import cohort_version, registered_report

    sha = root["shas"]["model-12.pt"]
    ledger = sidecar.empty_ledger()
    for n, digest in enumerate(("1" * 64, "1" * 64, "2" * 64, "3" * 64), start=1):
        report = registered_report(
            artifact_digests={"checkpoint": sha, "samples": "5" * 64, "node_features": "2" * 64,
                              "edge_indices": "3" * 64, "num_nodes": "4" * 64,
                              "kg": "1" * 64},
            split="research_selection",
            cohort_version=cohort_version(role="research_selection", manifest_sha256=digest))
        record = sidecar.build_record(report, f"{n:x}" * 64)
        _, ledger = sidecar.append_record(ledger, record,
                                          run_id=f"20261016T120000Z-{sha[:12]}-0000000{n}",
                                          registered_at="2026-10-16T12:00:00Z")
    monkeypatch.setattr(sidecar, "read_ledger", lambda path: (ledger, "x" * 64))

    class Version:
        def __init__(self, digest):
            self.identity = type("I", (), {"sha256": digest})()

    class Versions:
        def by_digest(self, digest):
            if digest == "3" * 64:
                return None, "its cohort version is not one the server's registry lists"
            return Version(digest), None

    class Status:
        def __init__(self, state):
            self.state, self.differing, self.disagreeing_runs, self.problems = state, (), (), ()

    class Scan:
        reports: dict = {}
        # Where each run was measured (packages SPEC I.5): no run is listed.
        runs: dict = {}
        digests: dict = {}
        imported: dict = {}
        imported_unread = frozenset()

        def __init__(self, state):
            self._state = state

        def status(self, key):
            return Status(self._state)

    from src.api.services.record_states import CohortVersions

    monkeypatch.setattr(CohortVersions, "listed",
                        classmethod(lambda cls, environ=None: Versions()))
    states = {"1" * 64: "contested", "2" * 64: "uncontested"}
    monkeypatch.setattr(report_store, "scan_report_store",
                        lambda version: Scan(states[version.identity.sha256]))
    item = {"architecture": "gatv2", "run": RUNS[0][1], "filename": "model-12.pt",
            "sha256": sha, "problem": None}
    result = ml.recorded_tests_for(root["workspace"], [item])[ml.item_key(item)]
    assert (result.state, result.count, result.contested, result.unchecked) == (
        "records", 4, 2, 1)
    # The stand-in scan lists no run, so where each record's run was measured cannot be
    # verified (packages SPEC I.5, `record_states.record_measured`): counted apart, never "here".
    assert (result.imported, result.where_unknown) == (0, 4)
    assert r.recorded_tests_text(result) == (
        "Recorded results: 4 · runs differ for 2, comparison incomplete for 1, where 4 were "
        "measured cannot be verified")
    states["2" * 64] = "cannot_be_checked"
    result = ml.recorded_tests_for(root["workspace"], [item])[ml.item_key(item)]
    assert (result.count, result.contested, result.unchecked) == (4, 2, 2)
    states["1" * 64] = "uncontested"
    states["2" * 64] = "uncontested"
    result = ml.recorded_tests_for(root["workspace"], [item])[ml.item_key(item)]
    assert r.recorded_tests_text(result) == (
        "Recorded results: 4 · comparison incomplete for 1, where 4 were measured cannot be "
        "verified")
    # K8-6e.1: a record that loses a field is counted apart, never as a result,
    # and never in a group's count; the others still read.
    del ledger["records"][0]["n_ranked"]
    states["1" * 64] = "contested"
    result = ml.recorded_tests_for(root["workspace"], [item])[ml.item_key(item)]
    assert (result.count, result.contested, result.unchecked, result.unreadable) == (3, 1, 1, 1)
    assert r.recorded_tests_text(result) == (
        "Recorded results: 3 · 1 not readable, runs differ for 1, comparison incomplete for 1, "
        "where 3 were measured cannot be verified")


# --------------------------------------------------------------------------- the Load
def _listing(root, monkeypatch):
    return ml.list_models("demo", operator_request(monkeypatch))


def _drawn(demo, handle, listing, selected=None, older=False, view=None, search="", fold=None,
           said=None):
    """The list's one draw (`_draw`, on its token's and its view's change) on
    a session's state and the search box: what it draws, by component."""
    (draw,) = [fn for fn in demo.fns.values() if fn.name == "_draw" and handle.rows in fn.outputs]
    out = draw.fn(*[listing, selected, older, view, search, fold or {}, said][:len(draw.inputs)])
    return dict(zip(map(id, draw.outputs), out, strict=True))


def test_load_needs_d8_on_its_own_request_and_resolves_nothing_when_refused(
        root, serving, monkeypatch):
    from src.api.services import server_lists

    listing = _listing(root, monkeypatch)
    key = _key("model-12.pt")
    monkeypatch.setattr(server_lists, "resolve_checkpoint",
                        lambda *a, **k: pytest.fail("a refused Load resolved a checkpoint"))
    plan, html = ml.request_load(listing, key, gradio_request(server=("192.0.2.10", 8264)))
    assert plan is None and "Refused: " in html


@pytest.mark.parametrize("setting", [None, "auto"])
def test_load_is_dimmed_before_any_click_on_a_server_with_no_usable_gpu(
        root, serving, monkeypatch, setting):
    """BACKLOG 84's audit (the owner's B of 2026-12-01): Models' and Diagnosis' Load (the
    one shared list) names no device, so the deployment's applies, and on a server with no
    usable GPU every reload is refused by its device step after the click. The list now
    reads **the reload's own step** (`pipeline.load_device_refusal`: `resolve_serving_device`
    of what `ServingLoad.settle` resolves) once per list read: Load is dimmed for a model it
    could load, with "No usable GPU here" beside it (R-WHY's ``no_gpu``, the bubble the
    Test page's Start opens too) and no view note. With ``cpu`` set (development) Load is
    offered as before. Fails on f219a9e: Load offered."""
    import gradio as gr

    import src.utils.training_device as td
    from src.api.routes import pipeline as pipeline_routes
    from src.config.serving_device import requested_serving_device
    from src.inference.pipeline import ServingDeviceUnavailable, resolve_serving_device
    from src.webui.components import renderers as r
    from src.webui.components.help import HelpRegistry, text_id
    from src.webui.shell import standalone_context

    monkeypatch.setattr(td, "cuda_visible", lambda: False)      # a server with no usable GPU
    if setting is None:
        monkeypatch.delenv("SHEPHERD_DEVICE", raising=False)
    else:
        monkeypatch.setenv("SHEPHERD_DEVICE", setting)
    with pytest.raises(ServingDeviceUnavailable) as refused:
        resolve_serving_device(requested_serving_device(None))
    assert pipeline_routes.load_device_refusal() == str(refused.value)
    asked, real = [], getattr(pipeline_routes, "load_device_refusal", None)
    if real is not None:
        monkeypatch.setattr(pipeline_routes, "load_device_refusal",
                            lambda *a: asked.append(a) or real(*a))
    listing = _listing(root, monkeypatch)
    assert asked == [()], "the reload's own step, read once with the list"
    disease = _key("model-12.pt")
    assert ml.can_load(ml.find_item(listing, disease))
    registry = HelpRegistry()
    with gr.Blocks() as demo:
        handle = standalone_context(demo, registry).create_model_list("research")
    assert r.NO_GPU_HELP[0] in registry
    for key in (disease, None):
        drawn = _drawn(demo, handle, listing, selected=key)
        reason = drawn[id(handle.reason)]
        assert drawn[id(handle.load_button)]["interactive"] is False, key
        assert 'data-why="no_gpu"' in reason and ">No usable GPU here</button>" in reason
        assert f'aria-describedby="{text_id(r.NO_GPU_HELP[0])}"' in reason
        assert drawn[id(handle.note)] == ""
    # Development: the CPU set when the service starts, and Load as before.
    monkeypatch.setenv("SHEPHERD_DEVICE", "cpu")
    listing = _listing(root, monkeypatch)
    drawn = _drawn(demo, handle, listing, selected=disease)
    assert drawn[id(handle.load_button)]["interactive"] is True
    assert drawn[id(handle.reason)] == ""


def test_the_drawers_note_is_the_lists_view_note_never_under_a_refused_load(
        root, serving, monkeypatch):
    """PKUX-R2 (the review of wt/pk-ux, 2026-12-01): Diagnosis › Change model…'s note ("Choose
    a model, then Load: …", `diagnosis_panel.CHANGE_NOTE`) was a block of the drawer's own
    foot, drawn whatever the list said, so on a server with no usable GPU it still explained
    a Load dimmed beside "No usable GPU here". It is the drawer's view note now (the list's
    first view, `diagnosis_panel.task_view`), drawn by the list's one rule as Models' note is
    (`note_html` in `list_drawing`): only for a selected row Load can serve, and none while
    the server cannot load. Fails on 5a66600: the list takes no first view, and the drawer's
    view names no note."""
    import gradio as gr

    import src.utils.training_device as td
    from src.webui.components import diagnosis_panel as dp
    from src.webui.components import renderers as r
    from src.webui.components.help import HelpRegistry
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        handle = standalone_context(demo, HelpRegistry()).create_model_list(
            "clinical", view=dp.task_view("all"))
    view = handle.view.value
    assert view == {"task": "all", "note": dp.CHANGE_NOTE}
    note = f'<span class="shep-note">{r.e(dp.CHANGE_NOTE)}</span>'
    disease = _key("model-12.pt")
    # A server that can load (the fixture's CPU, set when the service starts): the note
    # explains the Load offered for the chosen row, and nothing before a choice (R-78).
    listing = _listing(root, monkeypatch)
    drawn = _drawn(demo, handle, listing, selected=disease, view=view)
    assert drawn[id(handle.load_button)]["interactive"] is True
    assert drawn[id(handle.note)] == note
    assert _drawn(demo, handle, listing, view=view)[id(handle.note)] == ""
    # No usable GPU: Load dimmed beside its phrase, and no note explains it.
    monkeypatch.setattr(td, "cuda_visible", lambda: False)
    monkeypatch.delenv("SHEPHERD_DEVICE", raising=False)
    listing = _listing(root, monkeypatch)
    drawn = _drawn(demo, handle, listing, selected=disease, view=view)
    assert drawn[id(handle.load_button)]["interactive"] is False
    assert 'data-why="no_gpu"' in drawn[id(handle.reason)]
    assert drawn[id(handle.note)] == ""


def _changed_rows(html):
    rows = [row for row in html.split("<tr") if 'class="shep-changed"' in row]
    return [row.split('<th scope="row">')[1].split("<")[0] for row in rows]


def _from_cells(html):
    """The confirmation's "From — in use now" column as a person reads it: each
    row's label and its first cell, tags dropped and entities decoded."""
    import html as html_lib

    cells = {}
    for row in html.split("<tr")[1:]:
        if '<th scope="row">' not in row:
            continue
        label = row.split('<th scope="row">')[1].split("<")[0]
        cell = row.split("<td>")[1].split("</td>")[0]
        cells[label] = html_lib.unescape(re.sub(r"<[^>]+>", "", cell)).strip()
    return cells


def test_load_shows_one_confirmation_from_to_with_the_changed_rows_marked(
        root, serving, monkeypatch):
    listing = _listing(root, monkeypatch)
    key = _key("model-12.pt")
    plan, html = ml.request_load(listing, key, operator_request(monkeypatch))
    new, old = root["shas"]["model-12.pt"][:12], root["shas"]["model-05.pt"][:12]
    assert plan["to"]["sha256"] == root["shas"]["model-12.pt"]
    assert plan["from"]["sha256"] == root["shas"]["model-05.pt"]
    assert f"Reload the pipeline with <code>{new}</code> for every session?" in html
    assert ml.REPLACES_NOTE in html
    # Review of B4 (finding 4): the page's wait says only its own wait, the
    # load's state is the server's (the Diagnosis card's Loading), and no
    # word claims diagnoses wait: the model in use keeps answering every
    # session until the new one is published (I5).
    wait = html[html.index('<div class="shep-load-wait"'):]
    wait = wait[:wait.index("</div>")]
    assert "Reload sent. Waiting for the server&#x27;s answer…" in wait and "Loading" not in wait
    assert "wait" not in ml.REPLACES_NOTE and "Until then nothing changes" in ml.REPLACES_NOTE
    assert "Diagnoses wait" not in html
    assert _changed_rows(html) == ["Model", "Model fingerprint"]
    from src.webui.components import renderers as r

    # Each side's model is named by its facts, each one unit (`renderers.model_name_html`).
    assert r.chain_html("disease", "GATv2 2026-10-17 09:15, recorded epoch 5") in html and old in html
    assert "same dataset" in html and ">same<" in html
    # The task and its scoring mode from the one table, on both sides; the
    # disease task uses no shortest-path table, said as such on both sides.
    assert html.count("Disease (<code>disease_task</code>)") == 2
    assert html.count("not used by this task") == 2 and ">absent<" not in html
    assert "eta" not in html                         # no mixing weight is predicted
    # not a client path: the plan names the item, never a file
    assert all("/" not in str(plan[k]) or k == "run" for k in ("workspace", "filename"))
    # A gene model's To side: its task and the term it computes from its view.
    plan, html = ml.request_load(listing, _key("model-03.pt"),
                                 operator_request(monkeypatch))
    assert plan["to"]["mode"] == "gene_task" and plan["to"]["sp"] == "computed"
    assert _changed_rows(html) == ["Model", "Model fingerprint", "Task and scoring", "SP table"]
    assert "Gene (<code>gene_task</code>)" in html
    assert "computed from the model's graph view" in html
    # Nothing served (no model loaded, the first screen since K7): the From
    # rows that describe what is served say "not applicable", never words that
    # describe something served (unlisted, absent, files, and the fingerprint
    # "not recorded", which read as a model whose fingerprint is missing: the
    # round's closing check).
    serving["value"] = {"initialized": False}
    plan, html = ml.request_load(_listing(root, monkeypatch), key,
                                 operator_request(monkeypatch))
    frm = _from_cells(html)
    assert plan["from"]["served"] is False and frm["Model"] == "no model loaded"
    for row in ("Model fingerprint", "Trained on", "Serving workspace", "SP table", "Data"):
        assert frm[row] == "not applicable", row
    shown = " ".join(frm.values())
    for word in ("not in this workspace's list", "not a listed workspace", "absent", "files",
                 "not recorded"):
        assert word not in shown, word
    assert ">same<" not in html and "same dataset" not in html


def test_an_unloadable_item_cannot_be_loaded(root, serving, monkeypatch):
    listing = _listing(root, monkeypatch)
    plan, html = ml.request_load(listing, _key("broken.pt"),
                                 operator_request(monkeypatch))
    assert plan is None and "Select a model that can be loaded" in html
    plan, html = ml.request_load(listing, "../../../etc/passwd",
                                 operator_request(monkeypatch))
    assert plan is None


def _refused_record(root):
    """A file whose model record this build refuses (another record version),
    in a run of its own; its key."""
    from src.utils.checkpoint_io import write_checkpoint

    run = "20261019-080000_disease_ffffff"
    path = root["workspace"] / "runs" / "gatv2" / run / "checkpoints" / "model-09.pt"
    path.parent.mkdir(parents=True)
    write_checkpoint({**payload("disease", 9, root["fingerprint"], root["parent"]),
                      "record_version": 999}, path)
    return f"gatv2/{run}/model-09.pt"


def test_a_base_a_file_without_a_model_spec_and_a_refused_record_are_refused_before_any_read(
        root, serving, monkeypatch):
    """README §5 ("a base offers no diagnosis"), §4 and K6 decision 1: a base,
    a file without a model spec (its record refused by the one reader, in its
    one phrase) and any other refused record are refused from the listed
    record, before the file is resolved, hashed or the status read (the
    pipeline would refuse a base only after reading the graph)."""
    from src.api.services import server_lists
    from src.evaluation import sidecar

    refused = _refused_record(root)
    listing = _listing(root, monkeypatch)
    assert ml.find_item(listing, refused)["record"] == "refused"
    for target, name in ((server_lists, "resolve_checkpoint"), (sidecar, "checkpoint_matches"),
                         (ml, "read_status")):
        monkeypatch.setattr(target, name, lambda *a, **k: pytest.fail("a refused row was read"))
    for key, why in ((_key("base.pt"), ml.BASE_REFUSAL),
                     (_key("model-07.pt"), f"Record not readable: {WRITTEN_BEFORE_SPEC}."),
                     (refused, "Record not readable: ")):
        plan, html = ml.request_load(listing, key, operator_request(monkeypatch))
        assert plan is None and why in html and "Nothing was done." in html, key
        assert not ml.can_load(ml.find_item(listing, key))
    assert "record version 999" in ml.load_refusal(ml.find_item(listing, refused))
    assert ml.can_load(ml.find_item(listing, _key("model-12.pt")))
    # The reason beside Load is escaped (a record's problem is the server's words).
    evil = "<img src=x onerror=alert(1)>"
    shown = ml.load_reason_html({"record": "refused", "record_problem": evil,
                                 "sha256": "a" * 64, "problem": None})
    assert evil not in shown and "Record not readable: &lt;img src=x" in shown


def _plan(root, monkeypatch):
    listing = _listing(root, monkeypatch)
    plan, _html = ml.request_load(listing, _key("model-12.pt"), operator_request(monkeypatch))
    return plan


def test_confirm_needs_d8_again_and_a_refusal_reloads_nothing(root, serving, monkeypatch):
    plan = _plan(root, monkeypatch)
    calls = []
    step = ml.finish_load(plan, gradio_request(headers=[("Origin", "https://evil.example")]),
                          reload=lambda request: calls.append(request))
    assert calls == [] and "Refused: " in step.reason_html and step.plan == plan
    assert step.changed is False


def test_a_model_in_use_that_changed_since_is_said_never_reloaded_over(root, serving, monkeypatch):
    plan = _plan(root, monkeypatch)
    serving["value"] = _status(root, served="model-08.pt")
    calls = []
    step = ml.finish_load(plan, operator_request(monkeypatch),
                          reload=lambda request: calls.append(request))
    assert calls == [] and step.plan is not None and step.changed is False
    assert ml.FROM_CHANGED in step.confirm_html and ml.NOTHING_RELOADED in step.confirm_html
    assert step.plan["from"]["sha256"] == root["shas"]["model-08.pt"]
    # The From column is read as the confirmation reads it, from the plan's
    # own listing: the served workspace is named, the model and what it was
    # trained on are known, and an unchanged row is not marked.
    assert step.plan["from"]["model"] == "disease · GATv2 2026-10-18 09:12, recorded epoch 8"
    assert "not a listed workspace" not in step.confirm_html
    assert "not in this workspace's list" not in step.confirm_html
    assert _changed_rows(step.confirm_html) == ["Model", "Model fingerprint"]
    # Confirmed again as shown, it reloads.
    sent = []
    from src.api.routes.pipeline import PipelineReloadResponse, PipelineStatusResponse

    again = ml.finish_load(step.plan, operator_request(monkeypatch), reload=lambda request: (
        sent.append(request) or PipelineReloadResponse(success=True, message="ok",
                                                       status=PipelineStatusResponse(**_status(
                                                           root, served="model-12.pt")))))
    assert len(sent) == 1 and "Reloaded." in again.confirm_html


@pytest.mark.parametrize("change", ["workspace", "eta"])
def test_any_part_of_what_is_served_that_changed_is_said(root, serving, monkeypatch, change,
                                                       tmp_path):
    """The same checkpoint, served by another session with another workspace
    or eta: the Load says so rather than reloading over it. (The shortest-path
    state follows the model's task since K8-4, so the same checkpoint cannot be
    served with another one.)"""
    plan = _plan(root, monkeypatch)
    status = _status(root)
    if change == "workspace":
        other = tmp_path / "elsewhere"
        other.mkdir()
        status["current_data_dir"] = str(other)
    else:
        status["served_identity"]["settings"]["eta"] = 0.5
    serving["value"] = status
    calls = []
    step = ml.finish_load(plan, operator_request(monkeypatch),
                          reload=lambda request: calls.append(request))
    assert calls == [] and step.plan is not None and ml.FROM_CHANGED in step.confirm_html


def test_a_reload_of_the_same_checkpoint_with_another_workspace_is_a_change(
        root, serving, monkeypatch, tmp_path):
    """"served model changed" follows the whole served identity: the same
    checkpoint served from another directory is a change for the card."""
    from src.api.routes.pipeline import PipelineReloadResponse, PipelineStatusResponse

    other = tmp_path / "elsewhere"
    other.mkdir()
    serving["value"] = _status(root, served="model-05.pt", data_dir=other)
    listing = _listing(root, monkeypatch)
    plan, _html = ml.request_load(listing, _key("model-05.pt"),
                                  operator_request(monkeypatch))
    step = ml.finish_load(plan, operator_request(monkeypatch), reload=lambda request: (
        PipelineReloadResponse(success=True, message="ok", status=PipelineStatusResponse(
            **_status(root, served="model-05.pt")))))
    assert "Reloaded." in step.confirm_html and step.served == root["shas"]["model-05.pt"]
    assert step.changed is True
    unchanged = ml.finish_load(plan, operator_request(monkeypatch), reload=lambda request: (
        PipelineReloadResponse(success=False, message="refused", status=PipelineStatusResponse(
            **_status(root, served="model-05.pt", data_dir=other)))))
    assert unchanged.changed is False


def test_a_refused_reload_is_shown_without_a_server_path(root, serving, monkeypatch):
    """Review of B4 (finding 7): the reload route answers its operator with
    the build's own words, which name the checkpoint's absolute path (a
    listed child whose workspace graph changed after training is refused at
    build so); the page shows them through the dashboard's one redaction
    (`workspaces.redact`, as the list's problems), never the path."""
    from src.api.routes.pipeline import PipelineReloadResponse, PipelineStatusResponse

    plan = _plan(root, monkeypatch)
    checkpoint = (root["workspace"] / "runs" / "gatv2" / RUNS[0][1] / "checkpoints"
                  / "model-12.pt")
    elsewhere = "/srv/other/place/last.pt"
    message = (f"Pipeline initialization failed: Checkpoint {checkpoint} does not match this "
               f"workspace's graph: kg differs. Not {elsewhere}.")
    step = ml.finish_load(plan, operator_request(monkeypatch), reload=lambda request: (
        PipelineReloadResponse(success=False, message=message, status=PipelineStatusResponse(
            **_status(root)))))
    assert "Not reloaded. The model in use is unchanged." in step.confirm_html
    assert str(root["root"]) not in step.confirm_html and elsewhere not in step.confirm_html
    inside = checkpoint.relative_to(root["root"])
    assert f"Checkpoint {inside} does not match" in step.confirm_html
    assert "a path outside the workspaces root" in step.confirm_html


def _rewrite(root, name, epoch, kind="disease"):
    """Write other bytes into a listed checkpoint, as a training run that
    overwrites ``last.pt`` each epoch does (by default another epoch of the
    same disease model)."""
    from src.utils.checkpoint_io import write_checkpoint

    path = root["workspace"] / "runs" / "gatv2" / RUNS[0][1] / "checkpoints" / name
    return write_checkpoint(payload(kind, epoch, root["fingerprint"], root["parent"]),
                            path), path


def test_bytes_that_changed_after_the_confirmation_are_shown_never_loaded(
        root, serving, monkeypatch):
    """The trainer rewrites the file between "Load" and "Reload with …": the
    confirmation is shown again with what the file holds now; nothing is
    reloaded until that is confirmed."""
    from src.api.routes.pipeline import PipelineReloadResponse, PipelineStatusResponse

    plan = _plan(root, monkeypatch)
    new_sha, path = _rewrite(root, "model-12.pt", 13)
    calls = []
    step = ml.finish_load(plan, operator_request(monkeypatch),
                          reload=lambda request: calls.append(request))
    assert calls == [] and step.plan is not None and step.changed is False
    assert ml.TO_CHANGED in step.confirm_html
    assert step.plan["to"]["sha256"] == new_sha and step.plan["to"]["model"].endswith("epoch 13")
    assert f"Reload the pipeline with <code>{new_sha[:12]}</code>" in step.confirm_html
    sent = []
    again = ml.finish_load(step.plan, operator_request(monkeypatch), reload=lambda request: (
        sent.append(request) or PipelineReloadResponse(
            success=True, message="ok", status=PipelineStatusResponse(**{
                **_status(root), "served_identity": {
                    **_status(root)["served_identity"],
                    "checkpoint": {"state": "verified", "sha256": new_sha}}}))))
    assert [Path(r.checkpoint_path) for r in sent] == [path]
    assert "Reloaded." in again.confirm_html and again.served == new_sha


def test_a_file_rewritten_into_a_base_after_the_confirmation_is_never_reloaded(
        root, serving, monkeypatch):
    """The refusal is checked again on what the file holds at "Reload with
    …": a base written over the confirmed file is refused, never shown to
    confirm and never reloaded."""
    plan = _plan(root, monkeypatch)
    _rewrite(root, "model-12.pt", 3, kind="base")
    calls = []
    step = ml.finish_load(plan, operator_request(monkeypatch),
                          reload=lambda request: calls.append(request))
    assert calls == [] and step.plan is None and step.changed is False
    assert "Not reloaded." in step.confirm_html and ml.BASE_REFUSAL in step.confirm_html
    # Asked for again from the list read before: refused from what it holds now.
    plan, html = ml.request_load(_listing(root, monkeypatch), _key("model-12.pt"),
                                 operator_request(monkeypatch))
    assert plan is None and ml.BASE_REFUSAL in html


def test_a_workspace_sp_table_never_changes_a_task_models_to_side(root, serving, monkeypatch):
    """The To side was guessed from the workspace (an SP table there read as
    "gnn_plus_shortest_path" with the server's eta), which a task model's
    serving never reads: the mode is the task's, from the one table, so a
    table appearing after the confirmation changes nothing and the Load goes
    on with the task its record names."""
    from src.api.routes.pipeline import PipelineReloadResponse, PipelineStatusResponse

    plan = _plan(root, monkeypatch)
    assert (plan["to"]["mode"], plan["to"]["sp"]) == ("disease_task", "absent")
    (root["workspace"] / "shortest_paths.pt").write_bytes(b"a table")
    sent = []
    step = ml.finish_load(plan, operator_request(monkeypatch), reload=lambda request: (
        sent.append(request) or PipelineReloadResponse(success=True, message="ok",
                                                       status=PipelineStatusResponse(**_status(
                                                           root, served="model-12.pt")))))
    assert len(sent) == 1 and ml.TO_CHANGED not in step.confirm_html
    assert "Reloaded." in step.confirm_html and sent[0].task == "disease"


def test_the_to_sides_sp_state_is_the_served_identitys_one_rule(root, serving, monkeypatch):
    """The SP state the To column says for a task model is the one its scoring
    mode is served with (`core.types.SCORING_MODE_SP_STATES`, the rule
    `ServedIdentity` checks and the pipeline builds from), read from that one
    table and never from a copy: a change of the rule changes what the
    confirmation says, so reloading the same model never marks its SP row
    changed."""
    from src.core import types

    listing = _listing(root, monkeypatch)
    item = ml.find_item(listing, _key("model-12.pt"))
    for task, mode in types.TASK_SCORING_MODES.items():
        side = ml._to_side({**item, "task": task}, "demo", root["workspace"], [])
        assert (side["mode"], side["sp"]) == (mode, types.SCORING_MODE_SP_STATES[mode])
    monkeypatch.setitem(types.SCORING_MODE_SP_STATES, "patients_like_me", "computed")
    side = ml._to_side({**item, "task": "patients_like_me"}, "demo", root["workspace"], [])
    assert side["sp"] == "computed"


def test_a_list_read_earlier_is_caught_when_load_is_asked(root, serving, monkeypatch):
    listing = _listing(root, monkeypatch)
    new_sha, _path = _rewrite(root, "model-12.pt", 14)
    plan, html = ml.request_load(listing, _key("model-12.pt"),
                                 operator_request(monkeypatch))
    assert plan["to"]["sha256"] == new_sha and plan["to"]["model"].endswith("epoch 14")
    assert "The file changed since the list was read" in html and new_sha[:12] in html


def test_load_finds_the_item_in_the_servers_list_again(root, serving, monkeypatch):
    """A listed item whose file is gone since the list was read is refused,
    and nothing is opened from the listing's word for it."""
    listing = _listing(root, monkeypatch)
    (root["workspace"] / "runs" / "gatv2" / RUNS[0][1] / "checkpoints" / "model-12.pt").unlink()
    plan, html = ml.request_load(listing, _key("model-12.pt"),
                                 operator_request(monkeypatch))
    assert plan is None and "Refused: " in html and "is listed in the workspace" in html


def test_the_reload_gets_what_the_server_resolves_and_the_fingerprint_shown(
        root, serving, monkeypatch):
    from src.api.routes.pipeline import PipelineReloadResponse, PipelineStatusResponse

    plan = _plan(root, monkeypatch)
    sent = []

    def reload(request):
        sent.append(request)
        status = _status(root, served="model-12.pt")
        return PipelineReloadResponse(success=True, message="ok",
                                      status=PipelineStatusResponse(**status))

    step = ml.finish_load(plan, operator_request(monkeypatch), reload=reload)
    (request,) = sent
    expected = (root["workspace"] / "runs" / "gatv2" / RUNS[0][1] / "checkpoints" / "model-12.pt")
    assert Path(request.data_dir) == root["workspace"].resolve()
    assert Path(request.checkpoint_path) == expected
    assert request.expected_checkpoint_sha256 == root["shas"]["model-12.pt"]
    # The task the confirmed model's record names: the reload refuses a build
    # that serves another (switching task means loading another model).
    assert request.task == "disease"
    assert step.changed is True and step.served == root["shas"]["model-12.pt"]
    assert "Reloaded." in step.confirm_html and step.plan is None


def test_the_reload_takes_its_workspace_and_checkpoint_from_one_reading(
        root, serving, monkeypatch):
    """The review of `88bbccd` (JS-2, 2026-12-01): the reload's target (`_target_now`) read
    the workspaces folder for the workspace, then again for the checkpoint; an Apply of the
    folder between the two (from another thread, as a second request's) gave the reload a
    workspace from one folder and a checkpoint from the other. Both now come from one reading
    of the saved settings (`deployment_settings.one_reading`)."""
    import threading

    from src.api.routes.pipeline import PipelineReloadResponse, PipelineStatusResponse
    from src.api.services import data_locations, server_lists
    from src.config.deployment_settings import KEY_WORKSPACES_ROOT

    other = root["root"].parent / "root-b"
    shutil.copytree(root["root"], other, symlinks=True)
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT")
    assert data_locations.save_and_apply({KEY_WORKSPACES_ROOT: str(root["root"])}).apply.applied
    plan = _plan(root, monkeypatch)
    answers, sent = [], []
    real = server_lists.resolve_checkpoint

    def resolving(*args, **kwargs):
        if not answers:
            thread = threading.Thread(target=lambda: answers.append(
                data_locations.save_and_apply({KEY_WORKSPACES_ROOT: str(other)})))
            thread.start()
            thread.join(60)
        return real(*args, **kwargs)

    def reload(request):
        sent.append(request)
        return PipelineReloadResponse(success=True, message="ok", status=PipelineStatusResponse(
            **_status(root, served="model-12.pt")))

    monkeypatch.setattr(server_lists, "resolve_checkpoint", resolving)
    step = ml.finish_load(plan, operator_request(monkeypatch), reload=reload)

    (answer,) = answers
    assert answer.apply.applied, answer
    (request,) = sent
    assert Path(request.data_dir) == root["workspace"].resolve()
    assert Path(request.checkpoint_path).resolve().is_relative_to(Path(request.data_dir)), request
    assert "Reloaded." in step.confirm_html


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A complete workspace with a base and a disease child trained on it for
    real (`tests/fixtures/trained_children`, 1 epoch on CPU), once per module."""
    from tests.fixtures.registered_cohort import write_demo_workspace
    from tests.fixtures.trained_children import train_children

    return train_children(write_demo_workspace(tmp_path_factory.mktemp("mltrained") / "data"),
                          ("disease",))


@pytest.fixture
def buildable(trained, tmp_path, monkeypatch):
    """A workspaces root whose one workspace (``data``) the real reload builds:
    a graph, and a disease model finetuned on it as ``last.pt`` of its run, the
    file a running training job rewrites every epoch. Nothing is served yet;
    the device is the CPU."""
    import src.api.main as api_main
    from tests.fixtures.trained_children import CHILD_RUNS

    for field in ("pipeline", "kg", "_current_data_dir", "_current_checkpoint_path"):
        monkeypatch.setattr(api_main.app_state, field, None, raising=False)
    monkeypatch.setattr(api_main.app_state, "is_ready", False, raising=False)
    for name in ("SHEPHERD_KG_PATH", "SHEPHERD_DATA_DIR", "SHEPHERD_CHECKPOINT_PATH",
                 "SHEPHERD_REGISTRY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SHEPHERD_DEVICE", "cpu")
    root = tmp_path / "root"
    data_dir = shutil.copytree(trained["data_dir"], root / "data")
    run = CHILD_RUNS["disease"]
    last = data_dir / "runs" / "gatv2" / run / "checkpoints" / "last.pt"
    source = tmp_path / "source.pt"
    shutil.copyfile(last, source)
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    return {"api": api_main, "data_dir": data_dir, "last": last, "source": source,
            "key": f"gatv2/{run}/last.pt"}


def _shifted(source, shift):
    """The bytes of `source`'s model with every weight moved by `shift`: another
    model the build accepts (the same architecture, trained on the same graph)."""
    import io

    import torch

    contents = torch.load(source, map_location="cpu", weights_only=False)
    contents["state_dict"] = {name: value + shift if value.is_floating_point() else value
                              for name, value in contents["state_dict"].items()}
    buffer = io.BytesIO()
    torch.save(contents, buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("how", ["rename", "rewrite"])
def test_bytes_replaced_before_the_reloads_own_read_are_refused_never_served(
        buildable, monkeypatch, how):
    """EB-1, through the real `run_reload` and `build_pipeline`. A model loaded
    as shown is served (the positive control). Then another model is listed and
    confirmed, and the file is replaced after the Load hashed it, while the build
    reads the workspace's graph and before it reads the checkpoint, as a
    training run's next epoch renames a new ``last.pt`` into place (and once in
    place). The reload compares its own read with the fingerprint shown: nothing
    is published, the model in use stays, and the page says not reloaded and
    why. Catches the reload given no fingerprint (or not comparing it) and a
    check after publication."""
    from tests.fixtures.replacement import replace_after_read, replace_file

    api, last = buildable["api"], buildable["last"]
    published = []
    publish = api.publish_pipeline

    def spy(bundle):
        published.append(bundle.config["served_identity"]["checkpoint"]["sha256"])
        return publish(bundle)

    monkeypatch.setattr(api, "publish_pipeline", spy)

    def plan_for_last():
        listing = ml.list_models("data", operator_request(monkeypatch))
        plan, html = ml.request_load(listing, buildable["key"], operator_request(monkeypatch))
        assert plan is not None, html
        return plan

    first = file_sha256(last)
    loaded = ml.finish_load(plan_for_last(), operator_request(monkeypatch))
    assert "Reloaded." in loaded.confirm_html, loaded.confirm_html
    assert published == [first] and loaded.served == first
    serving = api.app_state.pipeline
    assert serving.served_identity().checkpoint.sha256 == first

    replace_file(last, _shifted(buildable["source"], 1.0), how)
    shown = file_sha256(last)
    plan = plan_for_last()
    assert plan["to"]["sha256"] == shown
    other = _shifted(buildable["source"], 2.0)
    swap = replace_after_read(monkeypatch, after=buildable["data_dir"] / "kg.json",
                              target=last, data=other, how=how)
    step = ml.finish_load(plan, operator_request(monkeypatch))

    assert swap.fired == 1
    held = file_sha256(last)
    assert held not in (first, shown)
    assert published == [first]
    assert api.app_state.pipeline is serving
    assert serving.served_identity().checkpoint.sha256 == first
    assert "Not reloaded. The model in use is unchanged." in step.confirm_html
    assert "is not the model that was shown" in step.confirm_html
    assert f"it holds {held[:12]} now, not {shown[:12]}" in step.confirm_html
    assert "Reloaded" not in step.confirm_html.replace("Not reloaded", "")
    assert step.served == first and step.changed is False and step.plan is None


@pytest.mark.parametrize("bytes_now", ["torn", "another graph", "not a dict", "gone"])
def test_any_other_bytes_at_the_shown_file_are_refused_as_not_the_model_shown(
        buildable, monkeypatch, bytes_now):
    """Root-cause round 3 (INT-R1), through the real `run_reload` and
    `build_pipeline`: whatever replaced the confirmed file after the Load
    hashed it -- torn bytes, a checkpoint recorded for another graph, a pickle
    that is not a checkpoint, or nothing -- is refused on the build's one
    checkpoint read before torch parses it, as "not the model that was shown":
    never as unreadable, another graph's or not a checkpoint. No model is
    built, nothing is published, and the model in use stays."""
    from tests.unit.test_served_identity import (
        change_after_the_graph_read,
        never_parsed_or_built,
        not_the_shown_bytes,
    )

    api, last = buildable["api"], buildable["last"]

    def plan_for_last():
        listing = ml.list_models("data", operator_request(monkeypatch))
        plan, html = ml.request_load(listing, buildable["key"], operator_request(monkeypatch))
        assert plan is not None, html
        return plan

    shown = file_sha256(last)
    loaded = ml.finish_load(plan_for_last(), operator_request(monkeypatch))
    assert "Reloaded." in loaded.confirm_html, loaded.confirm_html
    serving = api.app_state.pipeline
    plan = plan_for_last()
    data = not_the_shown_bytes(last, bytes_now)
    fired = change_after_the_graph_read(monkeypatch, buildable["data_dir"], last, data)
    never_parsed_or_built(monkeypatch)

    step = ml.finish_load(plan, operator_request(monkeypatch))

    assert fired, "the build never read the graph"
    held = (f"it is gone; {shown[:12]} was shown" if data is None
            else f"it holds {file_sha256(last)[:12]} now, not {shown[:12]}")
    assert "Not reloaded. The model in use is unchanged." in step.confirm_html
    assert f"is not the model that was shown: {held}. Nothing was published" in \
        step.confirm_html, step.confirm_html
    assert api.app_state.pipeline is serving
    assert step.served == shown and step.changed is False and step.plan is None


def test_a_refused_reload_leaves_the_model_in_use_and_says_so(root, serving, monkeypatch):
    from src.api.routes.pipeline import PipelineReloadResponse, PipelineStatusResponse

    plan = _plan(root, monkeypatch)
    step = ml.finish_load(plan, operator_request(monkeypatch), reload=lambda request: (
        PipelineReloadResponse(success=False, message="No checkpoint found.",
                               status=PipelineStatusResponse(**_status(root)))))
    assert "Not reloaded. The model in use is unchanged." in step.confirm_html
    assert "No checkpoint found." in step.confirm_html and step.changed is False
    raising = ml.finish_load(plan, operator_request(monkeypatch),
                             reload=lambda request: (_ for _ in ()).throw(RuntimeError("x")))
    assert "Not reloaded" in raising.confirm_html and "RuntimeError" in raising.confirm_html


#: An unexpected exception's text as a crash may carry it: a device, a server path, the
#: service's address and markup (the recheck of the LR2 roots lane, NEW-2).
_LEAKY = ("cannot serialise device cuda:0 for model at /srv/models/gb10/best.pt; "
          "pool host 10.0.0.7:8264 <img src=x onerror=alert(1)>")


@pytest.mark.parametrize("where", ["rendering", "rendering and status", "build",
                                   "build ValueError", "late configuration ValueError"])
def test_an_unexpected_reload_failure_reaches_load_without_its_text(buildable, monkeypatch,
                                                                    caplog, where):
    """**The regression** (the recheck of the LR2 roots lane, NEW-2; the WebUI skill's §9b):
    through the real `run_reload`, an unexpected exception holding a device, a server path,
    the service's address and markup, raised while the reload renders its response for a
    built candidate, also while it renders the running pipeline's status for that refusal,
    or while the candidate is built: a `RuntimeError`, and a `ValueError` that is none of
    the build's named refusals (`BUILD_REFUSALS`), from the build or from the real build's
    late configuration read. Load's outcome says not reloaded, what is known and where the
    error is, never its text; the service log has it whole; nothing is published. Fails on
    11554fa: the route answered with the text, and the page's redaction replaced only the
    path; the two `ValueError` cases fail on 1125efe, which kept any `ValueError`'s words."""
    import logging

    from src.api.routes import pipeline as pipeline_routes
    from src.inference.pipeline import DiagnosisPipeline

    api = buildable["api"]
    listing = ml.list_models("data", operator_request(monkeypatch))
    plan, html = ml.request_load(listing, buildable["key"], operator_request(monkeypatch))
    assert plan is not None, html
    broken = {"status": False}
    if where in ("build", "build ValueError"):
        kind = RuntimeError if where == "build" else ValueError
        monkeypatch.setattr(api, "build_pipeline", lambda **_kw: (_ for _ in ()).throw(
            kind(_LEAKY)))
    elif where == "late configuration ValueError":
        def unreportable(_self):
            raise ValueError(_LEAKY)

        monkeypatch.setattr(DiagnosisPipeline, "get_pipeline_config", unreportable)
    else:
        real_live = pipeline_routes._live_status

        class Unrenderable(pipeline_routes.PipelineReloadResponse):
            """The built candidate's answer cannot be rendered; a refusal still can."""

            def __init__(self, **data):
                if data.get("success"):
                    broken["status"] = where == "rendering and status"
                    raise RuntimeError(_LEAKY)
                super().__init__(**data)

        def live():
            if broken["status"]:
                raise RuntimeError(_LEAKY)
            return real_live()

        monkeypatch.setattr(pipeline_routes, "PipelineReloadResponse", Unrenderable)
        monkeypatch.setattr(pipeline_routes, "_live_status", live)
    with caplog.at_level(logging.ERROR):
        step = ml.finish_load(plan, operator_request(monkeypatch))

    said = step.confirm_html
    assert "Not reloaded. The model in use is unchanged." in said, said
    assert "written to the service log" in said, said
    assert ("Pipeline built but its configuration cannot be reported"
            if where.startswith("rendering") else "Pipeline initialization failed") in said, said
    if where == "rendering and status":
        assert "the running pipeline&#x27;s status could not be rendered" in said, said
    for leak in ("cuda:0", "10.0.0.7", "8264", "onerror", "&lt;img", "best.pt", "gb10",
                 "outside the workspaces root"):
        assert leak not in said, (leak, said)
    assert _LEAKY in caplog.text
    assert api.app_state.pipeline is None and step.changed is False


def test_the_builds_own_refusals_reach_load_in_their_words(buildable, monkeypatch, caplog):
    """The other side of the regression above (the recheck of the LR2 roots lane, NEW-2; the
    owner's supplement §3: an expected failure keeps its specific, safe guidance), through the
    real `run_reload` and `build_pipeline`: a refusal the build raises by name
    (`BUILD_REFUSALS`) keeps its words. A graph file that does not parse is refused naming
    what it is (`ArtifactRefused`, the artifacts' refusal). Nothing is published. A checkpoint
    the build's read refuses: `test_a_refused_checkpoint_read_says_its_type_and_logs_its_text`."""
    import logging

    api = buildable["api"]
    listing = ml.list_models("data", operator_request(monkeypatch))
    plan, html = ml.request_load(listing, buildable["key"], operator_request(monkeypatch))
    assert plan is not None, html
    (buildable["data_dir"] / "kg.json").write_bytes(b"not a graph")
    with caplog.at_level(logging.WARNING):
        step = ml.finish_load(plan, operator_request(monkeypatch))

    said = step.confirm_html
    assert "Not reloaded. The model in use is unchanged." in said, said
    assert "Pipeline initialization failed: " in said, said
    assert "written to the service log" not in said, said
    assert "could not be parsed as a knowledge graph" in said, said
    assert api.app_state.pipeline is None and step.changed is False


#: A loader's second line, holding what the first does in other words.
_LEAKY_TOO = "retry on cuda:1 via 10.0.0.8:8265 <b onmouseover=alert(2)>x</b>"


@pytest.mark.parametrize("raised", ["two lines", "one line"])
def test_a_refused_checkpoint_read_says_its_type_and_logs_its_text(buildable, monkeypatch,
                                                                  caplog, raised):
    """**A refused checkpoint read names its exception's kind only** (the owner's supplement,
    LR-S 三, 2026-12-07: an unexpected exception's text reaches no reader, Details included, and
    goes to the service log; an expected failure keeps its specific words). The loader's text
    is not this program's words: a loader exception holding a device, a host and port and
    markup, on two lines and on one, reaches a list's refusal (every page's listing,
    `checkpoint_paths._read_one`, here through Models' list) and Models' Load (the build's
    read, `inference.pipeline`) as the plain words and ``Ref: <its kind>``
    (`checkpoint_paths.refusal_line`), never a word of its message; the service log holds its
    whole text, both lines. Nothing is published. Fails on 411001d, whose reference carried the
    loader's first line (the recheck of the LR2 roots lane, NEW-4, left open there)."""
    import logging
    import pickle
    from collections import OrderedDict

    import src.inference.pipeline as inference
    import src.utils.checkpoint_io as checkpoint_io
    import src.utils.checkpoint_paths as checkpoint_paths

    error = (RuntimeError(f"{_LEAKY}\n{_LEAKY_TOO}") if raised == "two lines"
             else pickle.UnpicklingError(_LEAKY))
    kind = type(error).__name__
    leaks = ("cuda:0", "cuda:1", "10.0.0.7", "10.0.0.8", ":8264", ":8265", "onerror",
             "onmouseover", "&lt;img", "&lt;b ", "/srv/models", "gb10")

    def unreadable(*_args, **_kwargs):
        raise error

    # A list's refusal: the listing reads each file (nothing kept from an earlier read).
    monkeypatch.setattr(checkpoint_paths, "_READS", OrderedDict())
    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING):
        patch.setattr(checkpoint_io, "read_checkpoint", unreadable)
        listing = ml.list_models("data", operator_request(monkeypatch))
    refused = f"the file cannot be read as a checkpoint; Ref: {kind}"
    assert listing["items"] and all(i["problem"] == refused for i in listing["items"]), (
        listing["items"])
    shown = ml.list_html(listing, None, ml.PRESETS["research"])
    assert "Metadata not readable: the file cannot be read as a checkpoint. It cannot be loaded." in (
        shown)
    for leak in leaks:
        assert leak not in shown, (leak, shown)
    assert str(error) in caplog.text
    caplog.clear()

    # Models' Load: the build's own read refuses the file the list showed readable.
    monkeypatch.setattr(checkpoint_paths, "_READS", OrderedDict())
    listing = ml.list_models("data", operator_request(monkeypatch))
    plan, html = ml.request_load(listing, buildable["key"], operator_request(monkeypatch))
    assert plan is not None, html
    monkeypatch.setattr(inference, "read_checkpoint", unreadable)
    with caplog.at_level(logging.WARNING):
        step = ml.finish_load(plan, operator_request(monkeypatch))

    said = step.confirm_html
    assert "Not reloaded. The model in use is unchanged." in said, said
    assert f"{refused}." in said and "written to the service log" not in said, said
    for leak in leaks:
        assert leak not in said, (leak, said)
    assert str(error) in caplog.text
    assert buildable["api"].app_state.pipeline is None and step.changed is False


@pytest.mark.parametrize("raised", ["two lines", "one line"])
def test_a_refused_checkpoint_read_says_its_type_on_test_and_in_a_parents_check(
        tmp_path, monkeypatch, caplog, raised):
    """**The sibling of the regression above, on the other pages a refused read reaches**
    (the integration recheck's R-INT1-3; LR-S 三): Test's model line (`test_page.model_html`,
    from the listing's reason) and a parent's check, Continue's and Branch's
    (`TrainingManager._read_parent`), say a loader exception holding a device, a host and
    port and markup, on two lines and on one, as the plain words and ``Ref: <its kind>``,
    never a word of its message, and the service log holds its whole text. Fine-tune's start:
    `tests/unit/test_finetune_children.py`."""
    import logging
    import pickle
    from collections import OrderedDict

    import src.utils.checkpoint_io as checkpoint_io
    import src.utils.checkpoint_paths as checkpoint_paths
    from src.api.services.training_manager import TrainingManager
    from src.webui.components import test_page as tp

    error = (RuntimeError(f"{_LEAKY}\n{_LEAKY_TOO}") if raised == "two lines"
             else pickle.UnpicklingError(_LEAKY))
    refused = f"the file cannot be read as a checkpoint; Ref: {type(error).__name__}"
    leaks = ("cuda:0", "cuda:1", "10.0.0.7", "10.0.0.8", ":8264", ":8265", "onerror",
             "onmouseover", "&lt;img", "&lt;b ", "/srv/models", "gb10")

    def unreadable(*_args, **_kwargs):
        raise error

    run = tmp_path / "runs" / "gatv2" / "20261001-000000_a_111111" / "checkpoints"
    run.mkdir(parents=True)
    (run / "last.pt").write_bytes(b"x")
    monkeypatch.setattr(checkpoint_paths, "_READS", OrderedDict())
    monkeypatch.setattr(checkpoint_io, "read_checkpoint", unreadable)
    with caplog.at_level(logging.WARNING):
        (entry,) = checkpoint_paths.read_run_checkpoints(tmp_path)
        item = {"key": "gatv2/20261001-000000_a_111111/last.pt", "filename": "last.pt",
                "problem": entry.problem, "sha256": None, "size_bytes": 1}
        shown = tp.model_html({"roots": []}, {"workspace": "demo", "items": [item]},
                              item["key"])
        _read, _record, parent = TrainingManager.__new__(TrainingManager)._read_parent(
            str(run / "last.pt"), None, "The parent")

    assert entry.problem == refused
    assert "the file cannot be read as a checkpoint" in shown, shown
    assert parent["ok"] is False and parent["reason"] == f"last.pt: {refused}.", parent
    for leak in leaks:
        assert leak not in shown, (leak, shown)
        assert leak not in parent["reason"], (leak, parent)
    assert caplog.text.count(str(error)) >= 2, caplog.text


def test_a_markup_workspace_name_is_escaped_in_the_confirmation(root, serving, monkeypatch):
    listing = _listing(root, monkeypatch)
    plan, _html = ml.request_load(listing, _key("model-12.pt"),
                                  operator_request(monkeypatch))
    plan["to"]["workspace"] = "<b>x</b>"
    html = ml.confirmation_html(plan)
    assert "<b>x</b>" not in html and "&lt;b&gt;x&lt;/b&gt;" in html


# --------------------------------------------------------------------------- presets and views
def test_the_research_preset_is_a_tree_with_in_use_on_its_own_row(root, serving, monkeypatch):
    """D04: the research preset draws runs as summary rows, their files
    folded under them, each still a row of its own; no score column (a
    file's figures are its details, and validations of different tasks are
    never put on one scale); "In use (Diagnosis)" on the served file, whose
    run is unfolded and located."""
    listing = _listing(root, monkeypatch)
    research = ml.list_html(listing, None, ml.PRESETS["research"])
    assert '<table class="shep-tbl shep-mtbl shep-mtree ' in research
    assert "In use now" not in research
    heads = re.findall(r'<th scope="col"[^>]*>([^<]*)</th>', research)
    assert heads == list(ml.TREE_COLUMNS) == ["Model", "Task", "Operation", "Epochs", "Files",
                                              "Fingerprint"]
    assert "Validation" not in research and "0.3500" not in research
    served_row = _row_of(research, "model-05.pt")
    assert "In use (Diagnosis)" in served_row and " hidden" not in served_row
    assert research.count("In use (Diagnosis)") == 1
    assert f'data-locate="{_key("model-05.pt")}"' in research
    assert "Metadata not readable: the file cannot be read as a checkpoint. It cannot be loaded." in (
        research)
    # Every file a row (nothing dropped by folding), the others' runs folded.
    assert research.count(" data-key=") == 9
    assert ' hidden><td><div class="shep-tree-name shep-tree-leaf' in _row_of(
        research, "model-12.pt")


def test_a_pages_view_orders_and_filters_its_groups(root, serving, monkeypatch):
    """A page's view: its filter, its groups (each its own row group, B72-C5,
    its runs in the order it gives, the rest after them), its context rows
    counted apart, and its note beside Load. The table draws no group header
    and no depth (the stage-lineage round: By family's families are the family
    graph's, `_graph_html`, and a group's title is no header row of its own)."""
    listing = _listing(root, monkeypatch)
    keys = [ml.item_key(i) for i in listing["items"]]
    first, second = _key("model-01.pt"), _key("model-12.pt")
    run_a = "gatv2/20261013-080000_disease_cccccc"
    view = {"task": "disease",
            "groups": [{"title": "Group A", "keys": [first, second, "gatv2/nope/x.pt"],
                        "runs": [{"run": run_a, "depth": 0},
                                 {"run": "gatv2/20261018-091200_disease_8c2e7a", "depth": 1}]},
                       {"title": "Group B", "keys": []}],
            "rest_title": "The rest",
            "note": "A note from the page <b>."}
    html = ml.list_html(listing, None, ml.PRESETS["research"], view=view)
    assert html.index(f'data-key="{first}"') < html.index(
        f'data-key="{second}"') < html.index(f'data-key="{_key("model-05.pt")}"')
    for other in ("run_e4c2a9", "gene_aaaaaa", "base_aaaaaa", "run_dddddd"):
        assert other not in html, other                    # not disease models: filtered out
    bodies = re.findall(r"<tbody[^>]*>(.*?)</tbody>", html)
    assert len(bodies) == 2 and 'scope="rowgroup"' not in html     # Group B has no row
    for retired in ("Group A", "Group B", "The rest"):
        assert retired not in _visible(html), retired              # no group header row
    for retired in ("shep-grp", "shep-d1", "shep-d0", "rowgroup"):
        assert retired not in html, retired
    assert ml.count_line(listing, ml.PRESETS["research"], False, view) == "Disease: 3 of 8 runs"
    # The page's note beside Load only for a selected row Load can serve
    # (R-78): nothing before a selection, nor for a base, whose reason is said.
    assert ml.note_html(view) == ""
    servable = next(i for i in listing["items"] if ml.can_load(i))
    assert ml.note_html(view, servable) == (
        '<span class="shep-note">A note from the page &lt;b&gt;.</span>')
    base = next(i for i in listing["items"] if i.get("learning_stage") == "base")
    assert ml.loadable(base) and ml.note_html(view, base) == ""
    assert len(keys) == 9
    # A view's explicit rows (a family view's, its context rows included).
    rows = ml.shown_items(listing, {"task": "disease", "keys": [_key("base.pt"), first]})
    assert [ml.item_key(i) for i in rows] == [first, _key("base.pt")]
    # Its count says the filter's runs and the context runs apart: the base
    # shown as the parent of the disease models is never counted as one.
    family = [_key(name) for name in ("base.pt", "model-12.pt", "model-08.pt", "model-05.pt",
                                      "model-01.pt")]
    view = {"task": "disease", "keys": family, "context": [_key("base.pt")],
            "groups": [{"title": "Family from base", "keys": family}]}
    assert ml.count_line(listing, ml.PRESETS["research"], False, view) == (
        "Disease: 3 of 8 runs, with 1 run they come from")


def test_one_filter_vocabulary_and_the_drawer_lists_task_models_only(root, serving, monkeypatch):
    """The list's filters (`TASK_FILTERS`) by the server's one predicate; the
    clinical preset shows models finetuned for a task whatever the view asks,
    so a direct call with no view (or one asking for bases) lists no base or
    refused file; each filter's empty state is said in its own words. No
    filter sets a file without a model spec apart: it is a row of All, as
    any refused record is."""
    listing = _listing(root, monkeypatch)
    research, clinical = ml.PRESETS["research"], ml.PRESETS["clinical"]

    def shown(view, preset=research):
        return sorted(i["filename"] for i in ml.shown_items(listing, view, preset))

    assert shown({"task": "base"}) == ["base.pt"]
    assert shown({"task": "disease"}) == ["model-01.pt", "model-05.pt", "model-08.pt",
                                          "model-12.pt"]
    assert shown({"task": "gene"}) == ["model-03.pt"]
    assert shown({"task": "patients_like_me"}) == ["model-02.pt"]
    assert "history" not in ml.TASK_FILTERS
    assert shown({"task": "history"}) == shown({"task": "all"})
    assert shown({"task": "task_models"}) == shown(None, clinical) == shown({"task": "all"},
                                                                            clinical)
    assert len(shown({"task": "all"})) == len(shown(None)) == len(shown({"task": "x"})) == 9
    assert "base.pt" not in shown(None, clinical) and "model-07.pt" not in shown(None, clinical)
    assert shown({"task": "base"}, clinical) == []
    assert ml.list_html(listing, None, clinical, view={"task": "base"}) == (
        '<p class="shep-empty">No base is listed in this workspace.</p>')
    no_gene = {**listing, "items": [i for i in listing["items"] if i.get("task") != "gene"]}
    assert "No gene model is listed in this workspace." in ml.list_html(
        no_gene, None, research, view={"task": "gene"})
    assert ml.count_line(no_gene, research, False, {"task": "gene"}) == (
        "Gene: no checkpoint shown")
    assert ml.count_line(listing, research, False, {"task": "patients_like_me"}) == (
        "Patients-like-me: 1 of 8 runs")
    # Each count in its own number (K6 closing smoke: "1 checkpoints in 1 runs").
    assert ml.count_line(listing, research, False) == "8 runs, 9 saved files"
    assert ml.count_line(listing, research, False, {"task": "gene"}) == "Gene: 1 of 8 runs"
    # The drawer's task filter is counted against what the drawer lists (its
    # five runs of task models), never against the bases and refused files it
    # hides; asking for every row it shows names no filter at all.
    assert ml.count_line(listing, clinical, False, {"task": "disease"}) == (
        "Disease: 3 of 5 runs")
    assert ml.count_line(listing, clinical, False, {"task": "task_models"}) == ml.count_line(
        listing, clinical, False, {"task": "all"}) == ml.count_line(listing, clinical, False)


def test_the_list_redraws_when_the_page_changes_its_view(root, serving, monkeypatch):
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        handle = ctx.create_model_list("research", head=lambda: gr.Button("Full records"),
                                       foot=lambda: gr.Button("Compare"))
    (redraw,) = [fn for fn in demo.fns.values() if (handle.view._id, "change") in fn.targets]
    assert redraw.name == "_draw" and (handle.drawn._id, "change") in redraw.targets
    assert redraw.outputs == [handle.rows, handle.count, handle.facts, handle.load_button,
                              handle.reason, handle.note]
    listing = _listing(root, monkeypatch)
    # D04: a filter never changes what is selected; the list says it does not
    # show the selection, whose details stay.
    disease = _key("model-12.pt")
    rows, count, facts, load, reason, note = redraw.fn(listing, disease, False,
                                                       {"task": "gene"}, "", {}, None)
    assert "Selected model not shown by this filter (Task: Gene)" in rows
    assert disease not in re.findall(r'data-key="([^"]+)"', rows)
    assert "Select a model" not in facts and load["interactive"] is True and reason == ""
    _rows, _count, _facts, load, reason, _note = redraw.fn(listing, disease, False,
                                                           {"task": "disease"}, "", {}, None)
    assert load["interactive"] is True and reason == ""
    assert "not shown by this filter" not in _rows
    # A selection the listing does not hold is drawn as none (never described).
    gone = redraw.fn(listing, "gatv2/x/gone.pt", False, {"task": "disease"}, "", {}, None)
    assert "Select a model" in gone[2] and gone[3]["interactive"] is False
    assert handle.head_extra.value == "Full records" and handle.foot_extra.value == "Compare"
    assert handle.refresh["inputs"] == [handle.workspace, handle.show_older, handle.view,
                                        handle.listing, handle.selected, handle.search,
                                        handle.fold, handle.clock]


def test_the_list_is_drawn_in_one_place_from_the_state_as_it_is_then(
        root, serving, monkeypatch):
    """G07 (the review of 00258f4, SL-R1: a pick answered after a newer search
    drew the list for no search): what the list shows (its rows, its count,
    the facts) is drawn by one listener per list, on its draw token's and its
    view's change, from States (Gradio reads them when the draw runs) and the
    search box (the page reads it when it asks for the draw; the review of
    5171661: a search answered after a Clear drew its text again under the
    empty box), one draw of a list at a time and the last one asked for kept
    ("always_last"); every event that changes what the list shows writes the
    token and none draws the rows or the count itself. The draw is pure:
    nothing is read from disk or listed again."""
    import builtins

    demo, _ctx, handle, other = _component("clinical", both=True)
    for each in (handle, other):
        (draw,) = [fn for fn in demo.fns.values()
                   if fn.name == "_draw" and each.rows in fn.outputs]
        assert set(draw.targets) == {(each.drawn._id, "change"), (each.view._id, "change")}
        assert [i for i in draw.inputs if not isinstance(i, gr.State)] == [each.search]
        assert draw.trigger_mode == "always_last" and draw.concurrency_limit == 1
        assert draw.concurrency_id == f"{each.elem_id}-draw"
        for part in (each.rows, each.count, each.facts):
            assert [fn for fn in demo.fns.values() if part in fn.outputs] == [draw]
        for name in ("_refresh", "_select", "_searched"):
            changers = [fn for fn in demo.fns.values() if fn.name == name
                        and (each.drawn in fn.outputs or each.listing in fn.inputs)]
            assert changers and all(each.drawn in fn.outputs for fn in changers), name
    listing = _listing(root, monkeypatch)
    picked = _key("model-12.pt")
    with monkeypatch.context() as patched:
        patched.setattr(ml, "list_models", lambda *a, **k: pytest.fail("the draw listed"))
        patched.setattr(ml, "read_status", lambda *a, **k: pytest.fail("the draw read the status"))
        patched.setattr(builtins, "open", lambda *a, **k: pytest.fail("the draw read a file"))
        drawn = _drawn(demo, handle, listing, picked, False, {"task": "disease"}, "disease")
    assert 'aria-current="true"' in _row_of(drawn[id(handle.rows)], "model-12.pt")
    assert drawn[id(handle.count)].startswith("Disease: ") and "“disease”" in drawn[
        id(handle.count)]
    assert drawn[id(handle.load_button)]["interactive"] is True
    # The pure function the draw calls, the same from the same state.
    again = ml.list_drawing(listing, picked, ml.PRESETS["clinical"], view={"task": "disease"},
                            search="disease", fold={})
    assert (again.rows, again.count, again.facts) == (
        drawn[id(handle.rows)], drawn[id(handle.count)], drawn[id(handle.facts)])


class _Page:
    """One session of a list's page, as Gradio 6.30 runs its events
    (`served_page.ServedSession` for the real queue): a component's value is
    the page's when the event is asked, a ``gr.State`` the session's when it
    is processed, and an answer's outputs are applied before the changes they
    make fire their ``.change`` (the list's draw, on its token's change; the
    search, on the box's). `ask` gathers an event's component inputs; `run`
    processes it; `type` and `clear` change the box in the page, as a key
    typed, a delete or a paste, and Clear, do."""

    def __init__(self, demo, handle):
        self.demo = demo
        self.handle = handle
        # A session's own copy of each State's first value, as Gradio gives
        # each session (the list's clock a new one, its folds a new dict).
        self.values = {id(b): (copy.deepcopy(b.value) if isinstance(b, gr.State)
                               else getattr(b, "value", None)) for b in demo.blocks.values()}
        (self.draw,) = [fn for fn in demo.fns.values()
                        if fn.name == "_draw" and handle.rows in fn.outputs]
        # The box's change listeners: what the page asks when its text changes.
        self.on_search = [fn for fn in demo.fns.values()
                          if (handle.search._id, "change") in fn.targets]
        self.fns = {fn.name: fn for fn in demo.fns.values()
                    if set(map(id, fn.inputs + fn.outputs)) & {
                        id(handle.listing), id(handle.fold), id(handle.search),
                        id(handle.selected), id(handle.plan), id(handle.drawn)}}

    def __getitem__(self, block):
        return self.values[id(block)]

    def __setitem__(self, block, value):
        self.values[id(block)] = value

    def ask(self, name):
        fn = self.fns[name] if isinstance(name, str) else name
        return fn, {id(b): self.values[id(b)] for b in fn.inputs if not isinstance(b, gr.State)}

    def run(self, asked, *, evt=None, request=None):
        import inspect

        fn, gathered = asked
        inputs = iter([gathered.get(id(b), self.values[id(b)]) for b in fn.inputs])
        args = []
        # Gradio's special arguments by their parameter, the inputs in order.
        for param in inspect.signature(fn.fn).parameters.values():
            if param.name == "request":
                args.append(request if request is not None else gradio_request())
            elif param.name == "evt":
                args.append(gr.EventData(None, evt or {}))
            else:
                value = next(inputs, inspect.Parameter.empty)
                if value is inspect.Parameter.empty:
                    break
                args.append(value)
        out = fn.fn(*args)
        out = out if isinstance(out, tuple) else (out,)
        changed = set()
        for block, value in zip(fn.outputs, out, strict=True):
            if isinstance(value, dict) and value.get("__type__") == "update":
                if "value" not in value:
                    continue
                value = value["value"]
            if (isinstance(block, gr.State) or block is self.handle.search) \
                    and self.values[id(block)] != value:
                changed.add(id(block))
            self.values[id(block)] = value
        if id(self.handle.drawn) in changed or id(self.handle.view) in changed:
            self.run(self.ask(self.draw))
        if id(self.handle.search) in changed:
            for each in [self.ask(fn) for fn in self.on_search]:
                self.run(each)

    def act(self, name, **kw):
        self.run(self.ask(name), **kw)

    def type(self, text, *, answered=True):
        """The box's text changed in the page (a key typed, Backspace, a
        paste): its change listeners asked with the page as it is now, and
        answered unless `answered` is False (then returned, to run later)."""
        moved = self[self.handle.search] != text
        self[self.handle.search] = text
        asked = [self.ask(fn) for fn in self.on_search] if moved else []
        if answered:
            for each in asked:
                self.run(each)
        return asked

    def clear(self, *, answered=True):
        """Clear: a front-end function (no request of its own) whose return
        is the box's text, then the box's change, as `type`."""
        (fn,) = [fn for fn in self.demo.fns.values()
                 if (self.handle.search_clear._id, "click") in fn.targets]
        assert fn.fn is None and fn.outputs == [self.handle.search], fn
        assert fn.js == ml.CLEAR_SEARCH_JS == "() => ''"
        return self.type("", answered=answered)


def test_a_search_answered_after_its_clear_draws_the_box_as_it_is(root, serving, monkeypatch):
    """G07 (the review of 5171661, P2-1: "be" typed, Clear clicked, the
    search answered after Clear's: the list drew "be" under the empty box):
    the draw reads the search box as it is when it is asked, never the text a
    search was typed with, so a search answered once Clear has emptied the
    box draws the box as it is (Clear's own change, asked behind it, draws it
    again). The search kept is said alike by the count and the rows."""
    demo, _ctx, handle, _ = _component("research")
    page = _Page(demo, handle)
    page[handle.listing] = listing = _listing(root, monkeypatch)
    page.run(page.ask(page.draw))
    full = page[handle.count]
    late = page.type("disease", answered=False)  # its search asked, not answered yet
    behind = page.clear(answered=False)          # the box emptied in the page
    assert late and behind and page[handle.search] == ""
    for asked in late:                           # answered after Clear
        page.run(asked)
    assert page[handle.search] == ""
    assert page[handle.count] == full and "“disease”" not in page[handle.count]
    assert page[handle.rows] == ml.list_drawing(listing, None, ml.PRESETS["research"]).rows
    for asked in behind:
        page.run(asked)
    assert page[handle.count] == full
    # Typed and answered in order: the box's search drawn.
    page.type("disease")
    assert "“disease”" in page[handle.count]


def test_every_change_of_the_search_box_is_searched_by_one_path(root, serving, monkeypatch):
    """The adversarial check of 37912a9 (F2): Gradio 6.30's Textbox sends
    ``input`` from its keypress handler alone, so Backspace, Delete, a cut, a
    paste and an input method's composition never searched (the list kept
    drawing the old search under the box). The search is the box's
    ``change``, which Gradio sends for each new value, whatever made it, the
    last one asked kept ("always_last"), and its one listener: a page follows
    the search on the search token it writes. Clear is a front-end function
    that
    empties the box, with no request of its own, and the list's "Clear
    search" clicks Clear; no answer writes the box (a change it made would be
    searched once more). So each way the box changes drops the search's folds
    (`search_node`), keeps the operator's own and draws the box's text."""
    demo, _ctx, handle, other = _component("clinical", both=True)
    for each in (handle, other):
        on_box = [fn for fn in demo.fns.values()
                  if {(each.search._id, "input"), (each.search._id, "change")} & set(fn.targets)]
        (searched,) = [fn for fn in on_box if fn.name == "_searched"]
        assert searched.targets == [(each.search._id, "change")]
        assert searched.trigger_mode == "always_last"
        # The folds changed in place (`ListClock`), never an output.
        assert searched.inputs == [each.fold, each.clock]
        assert searched.outputs == [each.drawn, each.searched]
        # The box's one listener: two "always_last" listeners of one event set
        # each other off without end in Gradio 6.30 (a page follows the search
        # on `searched`; Models' wiring test checks it there).
        assert [fn.name for fn in demo.fns.values()
                if (each.search._id, "change") in fn.targets] == ["_searched"]
        (clear,) = [fn for fn in demo.fns.values()
                    if (each.search_clear._id, "click") in fn.targets]
        assert clear.fn is None and clear.outputs == [each.search]
        assert clear.js == ml.CLEAR_SEARCH_JS == "() => ''"
        assert [fn.name for fn in demo.fns.values() if fn.fn and each.search in fn.outputs] == []
    # "Clear search" is clicked as the list's Clear, in the page; the server
    # knows no such act (a page sending it changes nothing).
    assert "key === '__clear_search__'" in ml.MODEL_LIST_JS
    assert "list.id + '-search-clear'" in ml.MODEL_LIST_JS
    page = _Page(demo, handle)
    page[handle.listing] = listing = _listing(root, monkeypatch)
    page.run(page.ask(page.draw))
    full = page[handle.count]
    own, searched_fold = {"g:other": False}, ml.search_node(
        ml.run_node("gatv2/20261015-080000_gene_aaaaaa"))
    page[handle.fold] = {**own, searched_fold: False}
    page.act("_select", evt={"key": "__clear_search__"})
    assert page[handle.fold] == {**own, searched_fold: False} and page[handle.count] == full

    def drawn_for(query):
        return ml.list_drawing(listing, None, ml.PRESETS["clinical"], search=query,
                               fold=own).count

    # Typed; Backspace; select all and Delete; pasted; Clear: each drops the
    # search's folds (one folded while the search before it was shown) and
    # draws the box's text.
    for text, act in (("disease", page.type), ("diseas", page.type), ("", page.type),
                      ("disease", page.type), ("", lambda _text: page.clear())):
        page[handle.fold] = {**page[handle.fold], searched_fold: False}
        act(text)
        assert page[handle.search] == text
        assert page[handle.fold] == own, text
        assert page[handle.count] == drawn_for(text), text
    assert "“diseas”" in drawn_for("diseas")


def test_what_was_said_beside_load_stays_while_its_selection_is_drawn(
        root, serving, monkeypatch):
    """The review of 5171661 (P3-1 of the interaction review, Nit-2 of the
    correctness review): a refusal said beside Load when it was clicked is
    the session's (``said``), drawn by the list's one draw while the
    selection it was said for is drawn: a search, its Clear and "Show older
    runs" keep it (each draws the list again); a new pick, a refresh or a
    Load that opens its confirmation says the selection's own reason."""
    demo, _ctx, handle, _ = _component("clinical")
    page = _Page(demo, handle)
    operator_mode(monkeypatch)
    page[handle.workspace] = "demo"
    page.act("_refresh")
    listing = page[handle.listing]
    picked = _key("model-12.pt")
    page.act("_select", evt={"key": picked})
    assert page[handle.selected] == picked and page[handle.reason] == ""
    # Load asked from a host D8 refuses: the refusal is said beside it.
    page.act("_request", request=gradio_request(server=("192.0.2.10", 8264)))
    refusal = page[handle.reason]
    assert "shep-reason" in refusal and page[handle.plan] is None
    page.type("disease")
    assert "“disease”" in page[handle.count] and page[handle.reason] == refusal
    page.clear()
    assert page[handle.search] == "" and page[handle.reason] == refusal
    page.act("_select", evt={"key": "__older__"})
    assert page[handle.show_older] is True and page[handle.reason] == refusal
    # Another selection: its own reason; picked again: the refusal is not its.
    page.act("_select", evt={"key": _key("model-05.pt")})
    assert page[handle.reason] == ""
    page.act("_select", evt={"key": picked})
    assert page[handle.selected] == picked and page[handle.reason] == ""
    # Refused again, then the list read again: what was said was the list before.
    page.act("_request", request=gradio_request(server=("192.0.2.10", 8264)))
    assert page[handle.reason] == refusal
    page[handle.workspace] = listing["workspace"]
    page.act("_refresh")
    assert page[handle.selected] == picked and page[handle.reason] == ""
    assert page[handle.listing]["workspace"] == listing["workspace"]


def test_a_draw_token_is_new_every_time_whatever_the_clock_reads(root, serving, monkeypatch):
    """The review of 5171661 (P3-1 of the correctness review): Gradio fires a
    state's change only when its value differs at the end of an event, and a
    clock can read the same twice (Python 3.12 on Windows ticks
    ``time.monotonic`` every 15.6 ms), so a token from the clock could leave
    a change undrawn. The tokens are one count: with the clock held, two
    changes write two tokens."""
    demo, _ctx, handle, _ = _component("research")
    searched = next(fn for fn in demo.fns.values() if fn.name == "_searched")
    assert searched.outputs[0] is handle.drawn
    monkeypatch.setattr(time, "monotonic_ns", lambda: 1)
    monkeypatch.setattr(time, "monotonic", lambda: 1.0)
    first, second = searched.fn({})[0], searched.fn({})[0]
    assert first != second and 0 not in (first, second)
    assert ml.draw_token() != ml.draw_token()


def test_a_draw_that_fails_changes_nothing_drawn(root, serving, monkeypatch, caplog):
    """Nit-1 of the review of 5171661: Gradio 6.30 drops a deferred call
    after a failed one, so a draw that raised would leave a draw asked for
    meanwhile undone; the draw says the failure in the log and changes
    nothing (the list keeps its last drawing until the next change)."""
    demo, _ctx, handle, _ = _component("research")
    listing = _listing(root, monkeypatch)

    def broken(*_args, **_kwargs):
        raise RuntimeError("broken drawing")

    monkeypatch.setattr(ml, "list_drawing", broken)
    with caplog.at_level("ERROR", logger=ml.logger.name):
        drawn = _drawn(demo, handle, listing)
    assert all(value == gr.update() for value in drawn.values())
    assert "could not be drawn" in caplog.text


@pytest.mark.parametrize("kind", ["neutral", "error"])
def test_the_drawers_empty_list_says_its_state_and_the_notices_phrase_never_a_pointer(kind):
    """The owner's D6 of 2026-11-24 (S1's check, S1C-9): the Load drawer's empty list said
    "No model to list: no workspaces folder is set (see Model in use).", a pointer to a place
    that may have scrolled away or be in another region. It says its state and the notice's own
    phrase (R-WHY: "Needs a workspaces folder", a set folder not usable its own phrase), which
    brings the notice the screen draws into view and focuses its link, or opens its place; the
    notice itself is still the card's, said once (a relation here, ``data-notice-rel``).
    Models' list, whose page shows no card, says the notice itself. Fails before: the pointer."""
    from src.config.server_settings import ENV_WORKSPACES_ROOT
    from src.webui.components import renderers as r
    from src.webui.components.workspaces import NOTICES, notice_view

    notice = {**notice_view(NOTICES[ENV_WORKSPACES_ROOT], kind)}
    if kind == "error":
        notice = {**notice, "summary": "The workspaces folder cannot be used.",
                  "short": "the workspaces folder cannot be used"}
    listing = {"notice": notice, "items": []}
    drawer = ml._no_items_html(listing, None, ml.PRESETS["clinical"])
    words = re.sub(r"<[^>]+>", " ", drawer)
    assert not re.search(r"\(see\b|\bsee (above|below)\b", words), words
    assert 'data-notice-rel="workspaces_root"' in drawer and "data-notice=" not in drawer
    key = r.reason_key(notice)
    assert key == ("workspaces_root" if kind == "neutral" else "workspaces_root_unusable")
    assert f'>{r.REASON_PHRASES[key]}</button>' in drawer and f'data-why="{key}"' in drawer
    assert " ".join(words.split()).startswith(ml.NO_MODEL_TO_LIST), words
    assert 'data-notice="workspaces_root"' in ml._no_items_html(listing, None,
                                                               ml.PRESETS["research"])


@pytest.mark.parametrize("preset", ["clinical", "research"])
def test_a_dimmed_loads_phrase_names_the_load_it_explains_in_both_presets(preset):
    """R-WHY (the owner's D6 of 2026-11-24; S1's leftover, S1C-7): beside a dimmed Load the
    list drew its phrase ("Operator controls only" for a request D8 refuses, the notice's
    phrase beside an empty list's Load) with no ``data-for``: the list did not know which
    element it explained, so the dimmed Load had no ``aria-describedby``. Each instance names
    its own Load by its element id (the instance that draws it: Diagnosis' Load drawer and
    Models, never a page's name), so the shell's head script describes the Load by it. Fails
    before: no ``data-for``."""
    from src.config.server_settings import ENV_WORKSPACES_ROOT
    from src.webui.components import renderers as r
    from src.webui.components.workspaces import NOTICES, notice_view

    demo, _ctx, handle, _ = _component(preset)
    load_id = handle.load_button.elem_id
    assert load_id == f"shep-models-{preset}-load"
    refused = {**ml.empty_listing(), "refused": True, "condition": "forwarding_header"}
    notice = notice_view(NOTICES[ENV_WORKSPACES_ROOT])
    for listing, phrase in ((refused, r.REASON_PHRASES["d8"]),
                            ({**ml.empty_listing(), "notice": notice, "items": []},
                             r.REASON_PHRASES["workspaces_root"])):
        reason = _drawn(demo, handle, listing)[id(handle.reason)]
        assert f'>{phrase}</button>' in reason, reason
        assert f'data-for="{load_id}"' in reason and f'id="{r.why_id(load_id)}"' in reason, reason


def test_the_research_load_is_off_for_a_base_or_refused_row_with_its_reason(
        root, serving, monkeypatch):
    """Research › Models lists every row; a base or a refused record selected
    there turns Load off, its reason beside it (in the selection's, the
    redraw's and the refresh's answers), before anything is asked."""
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        handle = ctx.create_model_list("research")
    select = next(fn for fn in demo.fns.values() if fn.name == "_select")
    assert select.outputs[0] is handle.selected and handle.drawn in select.outputs
    listing = _listing(root, monkeypatch)

    def pick(name):
        out = select.fn(listing, None, False, None, "", {},
                        gr.EventData(None, {"key": _key(name)}), gradio_request())
        assert out[0] == _key(name)
        return _drawn(demo, handle, listing, out[0])

    for name, why in (("base.pt", ml.BASE_REFUSAL),
                      ("model-07.pt", f"Record not readable: {WRITTEN_BEFORE_SPEC}.")):
        drawn = pick(name)
        assert drawn[id(handle.load_button)]["interactive"] is False
        assert drawn[id(handle.reason)] == f'<div class="shep-reason shep-reason-grey">{why}</div>'
    drawn = pick("model-05.pt")
    assert drawn[id(handle.load_button)]["interactive"] is True
    assert drawn[id(handle.reason)] == ""
    operator_mode(monkeypatch)
    refreshed = handle.refresh["fn"]("demo", False, None, listing, _key("base.pt"),
                                     gradio_request())
    by = dict(zip(map(id, handle.refresh["outputs"]), refreshed, strict=True))
    drawn = _drawn(demo, handle, by[id(handle.listing)], by[id(handle.selected)])
    assert drawn[id(handle.load_button)]["interactive"] is False
    assert ml.BASE_REFUSAL in drawn[id(handle.reason)]


def test_a_view_shaped_for_another_workspace_never_hides_this_workspaces_rows(
        root, serving, monkeypatch):
    """Choosing another workspace draws the list (the shared refresh, then
    the one draw) with the page's view before the page shapes a new one. What
    a view names by key (a family view's rows, its groups and cells) was read
    from one workspace's listing (the view's ``workspace``; else the listing
    before the refresh), so on another workspace's listing it is left out and
    the view's filter, column and note apply: never "No checkpoint is listed
    in this workspace." over a workspace that holds checkpoints, nor another
    workspace's family titles. The same workspace's listing (the refresh after
    a Load) keeps the view whole."""
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        handle = ctx.create_model_list("research")
    elsewhere = "gatv2/20260901-000000_base_ffffff/base.pt"
    family = {"task": "disease", "keys": [elsewhere],
              "groups": [{"title": "Family from run 2026-09-01 00:00 · 1 file",
                          "keys": [elsewhere]}],
              "column": "Lineage", "cells": {elsewhere: "New run"}, "note": "Reloads.",
              "workspace": "other"}
    operator_mode(monkeypatch)

    def refresh(view, previous):
        fold = {}
        out = handle.refresh["fn"]("demo", False, view, previous, None, gradio_request(), "",
                                   fold)
        by = dict(zip(map(id, handle.refresh["outputs"]), out, strict=True))
        return by, _drawn(demo, handle, by[id(handle.listing)], by[id(handle.selected)],
                          by[id(handle.show_older)], view, "", fold)

    by, drawn = refresh(family, {**ml.empty_listing(), "workspace": "other"})
    rows = drawn[id(handle.rows)]
    for name in ("model-12.pt", "model-08.pt", "model-05.pt", "model-01.pt"):
        assert f'data-key="{_key(name)}"' in rows, name
    assert "Family from run" not in rows and "Group" not in rows
    assert drawn[id(handle.count)] == "Disease: 3 of 8 runs"
    # Nothing is selected: no note beside Load (R-78).
    assert drawn[id(handle.note)] == ""
    # A view that names no workspace was read from the listing before the refresh.
    listing = by[id(handle.listing)]
    unnamed = {k: v for k, v in family.items() if k != "workspace"}
    assert "keys" not in ml.view_for_listing(unnamed, {"workspace": "other"}, listing)
    assert ml.view_for_listing(unnamed, listing, listing) is unnamed
    # The same workspace: the view's own rows and groups.
    mine = {**family, "workspace": "demo", "keys": [_key("model-05.pt")],
            "groups": [{"title": "Family from run 2026-10-01 00:00 · 1 file",
                        "keys": [_key("model-05.pt")]}]}
    rows = refresh(mine, listing)[1][id(handle.rows)]
    assert rows.count(" data-key=") == 1 and "Family from run 2026-10-01" in rows
    assert "Group" not in rows


def _row_of(html, name):
    """The row (a drawer's button, or a table's row) of the file `name`."""
    at = html.index(f'data-key="{_key(name)}"')
    start = max(html.rfind("<button", 0, at), html.rfind("<tr", 0, at))
    return html[start:html.index("</button>" if html[start:].startswith("<button") else "</tr>",
                                 at)]


def _run_row(html, run):
    """The tree's summary row of the run directory `run`."""
    at = html.index(f'data-fold="r:{run}"')
    start = html.rfind("<tr", 0, at)
    return html[start:html.index("</tr>", at)]


#: An optional column's fact said in its row while the column is dropped (`style.COL_TWIN`):
#: drawn only in the narrow form, so a cell as the wide form shows it leaves it out.
_TWIN = re.compile(r'<div class="shep-col-twin[^"]*">.*?</div>')


def _cells(row):
    """A table row's cells as the words the wide form shows (tags dropped)."""
    return [re.sub(r"<[^>]+>", "", _TWIN.sub("", cell))
            for cell in re.findall(r"<td[^>]*>(.*?)</td>", row)]


def _visible(html):
    """HTML as the words it shows (tags dropped, entities read, a no-break space
    read as the space it shows)."""
    import html as html_

    return html_.unescape(re.sub(r"<[^>]+>", "", html)).replace("\u00a0", " ")


def test_a_files_dropped_facts_stand_under_its_name_on_its_edge(root, serving, monkeypatch):
    """The sweep's L7 check (C10, SW-LK4): while the Epochs and Fingerprint columns are dropped
    (the narrow tree, 1366 and 1280), a saved file's line under its name said how far it
    trained, started 26 px left of its name (the cell's edge, not the name's indent) and named
    no fingerprint, though the list is searched by name or fingerprint. The line now follows
    the name's own box (the one rule that indents a file's name indents it) and holds both
    dropped facts, each a unit of one chain: the epochs and the fingerprint the column draws."""
    from src.webui.style import COL_TWIN, SHELL_CSS

    listing = _listing(root, monkeypatch)
    table = ml.list_html(listing, None, ml.PRESETS["research"], show_older=True)
    twins = re.findall(r'<div class="shep-tree-name shep-tree-leaf">.*?</div>'
                       rf'(<div class="{COL_TWIN}[^"]*">(.*?)</div>)', table)
    assert twins, table
    for _whole, inner in twins:
        facts = re.findall(r'<span class="shep-fact">(.*?)</span>(?=<span class="shep-sep"|$)', inner)
        assert len(facts) == 2 and "epoch" in _visible(facts[0]), inner
        assert re.fullmatch(r"[0-9a-f]{12}", _visible(facts[1]).strip()), inner
    rule = next(line for line in SHELL_CSS.splitlines() if ".shep-mtree .shep-tree-leaf," in line)
    assert rule.startswith(f".shep-mtree .shep-tree-leaf, .shep-mtree .shep-tree-leaf + .{COL_TWIN} {{")


def test_every_row_says_what_its_file_is_in_both_presets(root, serving, monkeypatch):
    """README §5 (map B7): what a file is is said once where a person reads
    its row: in its run's Task column (a run's files share their record,
    `renderers.record_kind_text`), in the drawer, which lists every task's
    models together, as in the research tree, its refused and unreadable
    files included, under any group."""
    listing = _listing(root, monkeypatch)
    rows = ml.list_html(listing, None, ml.PRESETS["clinical"], show_older=True)
    for run, kind in (("20261018-091200_disease_8c2e7a", "Disease"),
                      ("20261017-091500_disease_3fa9c1", "Disease"),
                      ("20261015-080000_gene_aaaaaa", "Gene"),
                      ("20261014-080000_patients_like_me_bbbbbb", "Patients-like-me")):
        assert _cells(_run_row(rows, f"gatv2/{run}"))[1] == kind, run
    view = {"groups": [{"title": "Group A", "keys": [_key("model-07.pt")]}]}
    table = ml.list_html(listing, None, ml.PRESETS["research"], view=view)
    for run, kind, operation in (
            ("gatv2/20261001-000000_base_aaaaaa", "Base", "New run"),
            ("hgt/20261012-080000_run_dddddd", "Record not readable", "Unknown"),
            ("sage/20261016-083000_run_e4c2a9", "Record unknown", "Unknown"),
            ("gatv2/20261015-080000_gene_aaaaaa", "Gene", "Fine-tune")):
        row = _run_row(table, run)
        assert _cells(row)[1] == kind and _cells(row)[2].startswith(operation), (run, row)


def test_a_frozen_backbone_row_says_so_in_both_presets(root, serving, monkeypatch):
    """Ops-wiring round, decision F1; D04's three freeze words: the
    frozen-backbone control's drawer row leads with "Disease · frozen graph
    backbone" (`renderers.model_kind_text`, from its record's weight
    transfer), its run in the research tree reads "Fine-tune, frozen"
    (`renderers.operation_words`); a fine-tune recording every part
    trainable "Fine-tune, full", other frozen parts "Fine-tune, partly
    frozen"."""
    listing = _listing(root, monkeypatch)
    frozen = {"trainable": ["patient_encoder", "task_head"],
              "parts": {"input": "frozen", "encoder": "frozen", "lp_head": "frozen",
                        "patient_encoder": "trainable", "task_head": "trainable"}}
    partly = {"parts": {"input": "frozen", "encoder": "trainable", "lp_head": "trainable",
                        "patient_encoder": "trainable", "task_head": "trainable"}}
    for item in listing["items"]:
        if item.get("filename") in ("model-12.pt", "model-08.pt"):
            item["weight_transfer"] = frozen
        elif item.get("filename") == "model-05.pt":
            item["weight_transfer"] = {"trainable": "all"}
        elif item.get("filename") == "model-01.pt":
            item["weight_transfer"] = partly
    rows = ml.list_html(listing, None, ml.PRESETS["clinical"], show_older=True)
    table = ml.list_html(listing, None, ml.PRESETS["research"])
    for run, words in (("20261018-091200_disease_8c2e7a", "Fine-tune, frozen"),
                       ("20261017-091500_disease_3fa9c1", "Fine-tune, full"),
                       ("20261013-080000_disease_cccccc", "Fine-tune, partly frozen")):
        for html in (rows, table):
            assert _cells(_run_row(html, f"gatv2/{run}"))[1:3] == ["Disease", words], run
    # Each word whole: a narrow frame may break the line at a space, never at a
    # word's own hyphen (D8): a hyphenated word one unit, closed by its comma (LR2a).
    assert ('<span class="shep-op"><span class="shep-unit"><span class="shep-brk"><span>Fine'
            '</span><wbr><span><span class="shep-nowrap">-t</span>une,</span></span></span> '
            'partly frozen</span>') in table
    # A task and an operation are values of a closed set: their cells keep their
    # line (`style.CELL_WHOLE`), so the Model column wraps instead (the L6 check:
    # "Fine-tune, / full" while the Model column had room).
    from src.webui.style import CELL_WHOLE

    run_row = _run_row(table, "gatv2/20261017-091500_disease_3fa9c1")
    assert run_row.count(f'<td class="{CELL_WHOLE}">') == 2, run_row


def test_the_research_listing_carries_the_family_view_from_its_one_listing(
        root, serving, monkeypatch):
    """`listing["family"]`: per filter, the server's family view
    (`list_family(listing=)`) of the same listing the rows came from, so the
    files are listed once; parent first, the base kept as a context row of a
    task's view; a parent that is not available says why with no server path
    (a file's problem may name one)."""
    from src.api.services import server_lists
    from src.utils.checkpoint_io import write_checkpoint

    # A child whose recorded parent run holds a file that cannot be read, in a
    # family of its own (its record names its own run as the family's root).
    run = "20261012-070000_disease_eeeeee"
    orphan = root["workspace"] / "runs" / "gatv2" / run / "checkpoints" / "model-04.pt"
    orphan.parent.mkdir(parents=True)
    write_checkpoint({**payload("disease", 4, root["fingerprint"],
                                {"sha256": "9" * 64, "run": RUNS[2][1]}), "family_id": run},
                     orphan)
    os.utime(orphan, (time.time() - 10 * 3600,) * 2)
    calls = []
    real = server_lists.list_checkpoints
    monkeypatch.setattr(server_lists, "list_checkpoints",
                        lambda *a, **k: calls.append(a) or real(*a, **k))
    listing = ml.list_models("demo", operator_request(monkeypatch), family=True)
    assert len(calls) == 1
    family = listing["family"]
    assert set(family) == {"all", "base", "disease", "gene", "patients_like_me"}
    disease = family["disease"]
    assert [(row["key"], row["depth"], row["context"]) for row in disease] == [
        (_key("base.pt"), 0, True), *((_key(name), 1, False) for name in (
            "model-12.pt", "model-08.pt", "model-05.pt", "model-01.pt")),
        (f"gatv2/{run}/model-04.pt", 0, False)]
    assert all(row["parent"] == _key("base.pt") for row in disease[1:5])
    assert [(row["key"], row["group"]) for row in family["all"]][-2:] == [
        (_key("broken.pt"), "refused"), (_key("model-07.pt"), "refused")]
    assert [row["key"] for row in family["base"]] == [_key("base.pt")]
    assert [row["key"] for row in family["gene"]] == [_key("base.pt"), _key("model-03.pt")]
    lost = disease[-1]
    assert lost["parent_state"] == "unavailable" and "could not be read" in lost[
        "parent_problem"]
    assert str(root["root"]) not in json.dumps(family)
    # The drawer's listing reads no family view.
    assert "family" not in ml.list_models("demo", operator_request(monkeypatch))
    # A parent's problem that names a server path (an OSError's words, say) is
    # redacted as the list's own problems are.
    import dataclasses

    named = f"[Errno 13] Permission denied: '{root['workspace']}/runs/gatv2/x/last.pt'"
    real_family = server_lists.list_family
    monkeypatch.setattr(server_lists, "list_family", lambda *a, **k: server_lists.Listing(tuple(
        dataclasses.replace(row, parent_problem=named) for row in real_family(*a, **k).items)))
    listing = ml.list_models("demo", operator_request(monkeypatch), family=True)
    assert str(root["root"]) not in json.dumps(listing["family"])
    assert "Permission denied" in listing["family"]["disease"][-1]["parent_problem"]


# --------------------------------------------------------------------------- the wiring
def _component(preset="clinical", both=False):
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        handle = ctx.create_model_list(preset)
        other = ctx.create_model_list("research") if both else None
    return demo, ctx, handle, other


def _named(demo, name, handle=None):
    found = [fn for fn in demo.fns.values() if fn.name == name
             and (handle is None or set(map(id, fn.outputs)) & {id(handle.reason),
                                                                 id(handle.phase)})]
    assert len(found) == 1, (name, len(found))
    return found[0]


def _after(demo, fn):
    nxt = [d for d in demo.fns.values() if d.trigger_after == fn._id]
    assert len(nxt) == 1, fn.name
    return nxt[0]


def test_load_and_reload_refresh_the_chips_and_reload_sets_the_trigger(root, serving, monkeypatch):
    from src.webui.components.chips import read_chips

    demo, ctx, handle, _ = _component()
    request = _named(demo, "_request")
    assert handle.phase in request.outputs and handle.plan in request.outputs
    chips = _after(demo, request)
    assert chips.fn is read_chips and chips.outputs == [ctx.chips]
    loading = _named(demo, "_loading")
    assert loading.outputs == [handle.phase, handle.reload_button, handle.keep_button]
    assert loading.queue is False
    assert '"shep-models-clinical-confirm"' in loading.js
    assert '"shep-models-clinical-reload"' in loading.js        # Reload off at once, in the page
    confirm = _after(demo, loading)
    assert confirm.name == "_confirm" and handle.reload_done is not None
    assert ctx.served_model_changed in confirm.outputs and handle.phase in confirm.outputs
    answered = _after(demo, confirm)                    # the page's step (`load_answered_js`)
    assert answered.fn is None and answered.js == ml.load_answered_js(handle.elem_id)
    chips = _after(demo, answered)
    assert chips.fn is read_chips
    assert _after(demo, chips).fn is handle.refresh["fn"]


def test_confirm_returns_the_phase_and_the_served_model_changed_token(root, serving, monkeypatch):
    """The confirmed Load is a plain ``def`` handler: Gradio runs it, and the
    reload's build, in a worker thread, never on the event loop (BACKLOG 28,
    checkpoint A's verification), as the API route runs its reload."""
    import inspect

    from src.api.routes import pipeline as pipeline_routes
    from src.api.routes.pipeline import PipelineReloadResponse, PipelineStatusResponse
    from src.webui.components import notify

    demo, ctx, handle, _ = _component()
    confirm = _named(demo, "_confirm")
    assert not inspect.iscoroutinefunction(confirm.fn)
    phase_at = confirm.outputs.index(handle.phase)
    token_at = confirm.outputs.index(ctx.served_model_changed)
    plan = _plan(root, monkeypatch)
    monkeypatch.setattr(pipeline_routes, "run_reload", lambda request: PipelineReloadResponse(
        success=True, message="ok", status=PipelineStatusResponse(
            **_status(root, served="model-12.pt"))))
    said = []
    monkeypatch.setattr(notify, "toast", lambda level, words: said.append((level, words)))
    out = confirm.fn(plan, operator_request(monkeypatch))
    assert out[0] is None and out[phase_at] == "idle"
    assert out[token_at].startswith(root["shas"]["model-12.pt"] + "@")
    # Done, the loaded state shows the result: a Success toast names the reload, and the
    # confirmation closes with no "Reloaded." box left (PLAN §6, toast only; LR3b).
    box_at = confirm.outputs.index(handle.confirm)
    assert out[box_at] == gr.update(visible=False), out[box_at]
    assert said == [(notify.SUCCESS, f"The reload of {root['shas']['model-12.pt'][:12]} finished.")], said
    # shown again (what is served changed): still confirming, no token
    serving["value"] = _status(root)
    shown = _plan(root, monkeypatch)
    serving["value"] = _status(root, served="model-08.pt")
    out = confirm.fn(shown, operator_request(monkeypatch))
    assert out[phase_at] == "confirming" and out[token_at] == gr.update()
    # an unexpected error never leaves the page "loading"
    monkeypatch.setattr(ml, "finish_load", lambda *a, **k: (_ for _ in ()).throw(KeyError("x")))
    out = confirm.fn(plan, operator_request(monkeypatch))
    assert out[phase_at] == "idle" and "The Load stopped with an error." in out[2]


def test_while_a_reload_runs_the_confirmation_shows_only_its_status_and_close():
    """M5-3 (the mockup's footer after "Reload with …"): Reload and Keep were
    still drawn while the reload ran, and a second click could ask for a second
    reload. The step before the reload hides Reload and makes Keep "Close"
    (closing does not stop it); the page's script disables Reload at once and
    counts in this list's confirmation only: a page says the load from the
    server's status (B4: Diagnosis' card), never from this count."""
    phase, reload_, keep = ml.loading_buttons({"to": {"sha256": "a" * 64}})
    assert phase == "loading" and reload_["visible"] is False and keep["value"] == "Close"
    assert ml.loading_buttons(None) == ("idle", gr.update(), gr.update())
    script = ml.start_wait_js("x-confirm", "x-reload")
    assert 'getElementById("x-reload")' in script and "again.disabled = true" in script
    assert "data-shep-load-elapsed" not in script and "data-shep-load-card" not in script
    # A page's own outputs ride on the same step, before the reload holds the server.
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        extra_in, extra_out = gr.State("s"), gr.HTML("")
        seen = []
        handle = ctx.create_model_list(
            "clinical", on_loading={"fn": lambda plan, s: seen.append((plan, s)) or ("line",),
                                    "inputs": [extra_in], "outputs": [extra_out]})
    loading = _named(demo, "_loading")
    assert loading.inputs == [handle.plan, extra_in]
    assert loading.outputs == [handle.phase, handle.reload_button, handle.keep_button, extra_out]
    plan = {"to": {"sha256": "b" * 64}}
    out = loading.fn(plan, "s")
    assert out[0] == "loading" and out[2]["value"] == "Close" and out[3] == "line"
    assert seen == [(plan, "s")]
    assert loading.fn(None, "s")[0] == "idle" and seen[-1] == (None, "s")


def test_a_close_while_the_reload_runs_is_done_in_the_page_and_sent_after_its_answer():
    """M5-3 review: while the reload ran, Close (and the drawer's ×) did
    nothing until the reload answered; then its close and
    the answer came back in no fixed order, and the box could be left open,
    empty, with "Reload with <the model now served>". While a reload runs the
    page closes it at once (`load_guard`) and clicks Close again only after
    the answer (`load_answered_js`), so the server handles it in order; the
    page's own hiding goes when that close is done (`load_closed_js`)."""
    assert ml.load_guard("x") == {"list": "x", "closers": ["#x-keep"], "hide": "#x-confirm-box",
                                  "then": "#x-keep", "openers": ["#x-load"]}
    drawer = {"hide": "#d", "then": "#d-x button", "also": ["#d-x button", "#d-cancel"],
              "openers": ["#open"]}
    assert ml.load_guard("x", drawer) == {"list": "x", "closers": ["#x-keep", "#d-x button",
                                                                   "#d-cancel"],
                                          "hide": "#d", "then": "#d-x button",
                                          "openers": ["#open"]}
    demo, _ctx, handle, _ = _component()
    assert handle.confirm.elem_id == "shep-models-clinical-confirm-box"
    loading = _named(demo, "_loading")
    from src.webui.components.help import as_json_for_script

    assert as_json_for_script(ml.load_guard("shep-models-clinical")) in loading.js
    for part in ("document.addEventListener('click'", "e.stopImmediatePropagation()",
                 "'shep-load-closed-' + id", "{ display: none !important; }",
                 ":not(#shep-load-x1):not(#shep-load-x2):not(#shep-load-x3)",
                 "g.openers.some(hit)"):
        assert part in loading.js, part
    # A close and an opener are both held from the page's own handlers.
    assert loading.js.count("e.preventDefault(); e.stopImmediatePropagation();") == 2
    answered = _after(demo, _after(demo, loading))
    assert answered.fn is None and "st.busy = false" in answered.js
    assert "document.querySelector(st.guard.then)" in answered.js and "el.click()" in answered.js
    assert '"shep-models-clinical"' in answered.js
    # Close's own chain ends with the page's step that drops its hiding.
    done = _after(demo, _after(demo, _named(demo, "_keep")))
    assert done.fn is None and done.js == ml.load_closed_js(handle.elem_id) == handle.after_close_js
    assert "!st.busy" in done.js and "css.remove()" in done.js
    # A page that puts the list in a drawer names it, and its own closes.
    from src.webui.shell import standalone_context

    with gr.Blocks() as page:
        ctx = standalone_context(page)
        listed = ctx.create_model_list("clinical", close_while_loading=drawer)
    script = _named(page, "_loading").js
    assert as_json_for_script(ml.load_guard(listed.elem_id, drawer)) in script


def test_keep_closes_the_confirmation(root, serving, monkeypatch):
    demo, _ctx, handle, _ = _component()
    keep = _named(demo, "_keep")
    out = dict(zip(map(id, keep.outputs), keep.fn(), strict=True))
    assert out[id(handle.plan)] is None and out[id(handle.confirm)]["visible"] is False
    assert out[id(handle.phase)] == "idle"


def test_keep_changes_nothing_inside_the_box_it_hides_and_resets_it_next():
    """A response that hides a column and updates a component inside it
    leaves detached elements and listeners in the browser on every cycle
    (Gradio 6.30, measured: about 113 elements and 2 listeners per
    Load-then-Keep). Keep hides the box; the step after it empties the box and
    puts Reload back, unless a Load has opened a confirmation meanwhile."""
    demo, _ctx, handle, _ = _component()
    keep = _named(demo, "_keep")
    inside = {id(handle.confirm_html), id(handle.reload_button), id(handle.keep_button)}
    assert id(handle.confirm) in set(map(id, keep.outputs))
    assert not inside & set(map(id, keep.outputs))
    after = _after(demo, keep)
    assert after.name == "_after_keep" and after.inputs == [handle.plan]
    assert after.outputs == [handle.confirm_html, handle.reload_button]
    html_, reload_ = after.fn(None)
    assert html_ == "" and reload_["visible"] is True
    assert after.fn({"to": {"sha256": "a" * 64}}) == (gr.update(), gr.update())


def test_both_presets_sit_in_one_page_each_counting_in_its_own_confirmation():
    demo, _ctx, clinical, research = _component(both=True)
    assert (clinical.elem_id, research.elem_id) == ("shep-models-clinical", "shep-models-research")
    ids = [getattr(b, "elem_id", None) for b in demo.blocks.values() if getattr(b, "elem_id", None)]
    assert len(ids) == len(set(ids))
    scripts = sorted(fn.js for fn in demo.fns.values() if fn.name == "_loading")
    assert len(scripts) == 2
    assert '"shep-models-clinical-confirm"' in scripts[0] + scripts[1]
    # Each names only its own list's confirmation and Reload button.
    import re

    for script in scripts:
        named = re.findall(r'"(shep-models-[a-z]+)-(confirm|reload)"', script)
        assert sorted(kind for _p, kind in named) == ["confirm", "reload"]
        assert len({prefix for prefix, _k in named}) == 1
    assert "document.querySelector('.shep-model-confirm')" not in "".join(scripts)


# --------------------------------------------------------------------------- through Gradio
def test_a_direct_call_through_gradios_api_meets_the_same_check(root, serving, monkeypatch):
    """The list's events, called as `gradio_client` would: refused off
    loopback, listed for an operator. No workspace is posted (the dropdown has
    no choices until the first read), so the server picks the serving one."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        handle = ctx.create_model_list("clinical")
    app = FastAPI()
    gr.mount_gradio_app(app, demo, path="/ui")
    import uuid

    refresh = next(d for d in demo.fns.values() if d.name == "_refresh")
    draw = next(d for d in demo.fns.values() if d.name == "_draw")
    operator_mode(monkeypatch)

    def call(base_url):
        # One session: the refresh, then the draw it asks for (its token's change).
        session = uuid.uuid4().hex
        answers = []
        with TestClient(app, base_url=base_url) as client:
            for fn, data in ((refresh, [None, False, None, None, None, "", {}, None]),
                             (draw, [None] * len(draw.inputs))):
                started = client.post(f"/ui/gradio_api/call/{fn.api_name}",
                                      json={"data": data, "session_hash": session})
                assert started.status_code == 200, started.text
                stream = client.get(f"/ui/gradio_api/call/{fn.api_name}/"
                                    f"{started.json()['event_id']}")
                lines = stream.text.splitlines()
                answers.append(json.loads(lines[lines.index("event: complete") + 1]
                                          [len("data:"):]))
        return answers

    # The outputs a client sees: the listing itself is session state (not
    # returned: a State's place holds nothing), so the refresh answers the
    # workspace choice; the draw, the rows, the count, the facts, from that
    # session's listing.
    refused = call("http://192.0.2.10")
    assert "Operator controls only</button>" in json.dumps(refused)
    assert "disease_8c2e7a" not in json.dumps(refused)
    (_listing, _selected, workspace, *_states), (rows, count, *_rest) = call(OPERATOR_BASE_URL)
    assert workspace["value"] == "demo"
    # The drawer opened the latest runs only (BACKLOG 39), so how many older
    # runs hold a model is not said.
    assert count == "Latest 4 runs, 5 saved files" and "listed" not in count
    # The run named once, by its row in the tree (B4), its file by what it is.
    assert "disease · GATv2 2026-10-18 09:12" in _visible(_run_row(
        rows, "gatv2/20261018-091200_disease_8c2e7a"))
    assert _cells(_row_of(rows, "model-12.pt"))[:4] == ["model-12.pt", "", "",
                                                         "recorded epoch 12"]
    assert handle.load_button is not None and handle.refresh["fn"] is refresh.fn


def test_the_list_shows_no_absolute_server_path(root, serving, monkeypatch, tmp_path):
    """M5-3 review SECURITY-3: a workspace that is a link out of the root was
    refused with its absolute target and the root's path, which the list
    printed escaped but not redacted (Datasets redacts the same reason)."""
    outside = tmp_path / "outside" / "elsewhere_ws"
    outside.mkdir(parents=True)
    (root["root"] / "leaving_ws").symlink_to(outside)
    listing = ml.list_models("leaving_ws", operator_request(monkeypatch))
    assert listing["workspace"] == "leaving_ws" and listing["items"] == []
    shown = (ml.list_html(listing, None, ml.PRESETS["clinical"])
             + ml.count_line(listing, ml.PRESETS["clinical"], False) + repr(listing["problem"]))
    assert listing["problem"] and "outside the workspaces root" in listing["problem"]
    assert str(tmp_path) not in shown and str(root["root"]) not in shown, shown


def test_a_selection_made_after_a_load_survives_the_lists_re_read(root, serving, monkeypatch):
    """M5-3 review UI-3: the re-read chained after every Load reset the list,
    dropping a row picked once the outcome was closed (its facts gone, Load
    disabled, nothing said). A selection still listed in the same workspace
    stays; one of another workspace, or no longer listed, does not."""
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        handle = ctx.create_model_list("clinical")
    refresh = handle.refresh
    assert refresh["inputs"][3:5] == [handle.listing, handle.selected]
    operator_mode(monkeypatch)
    request = gradio_request()
    before = ml.list_models("demo", request)
    picked = _key("model-12.pt")
    out = refresh["fn"]("demo", False, None, before, picked, request)
    by = dict(zip(map(id, refresh["outputs"]), out, strict=True))
    assert by[id(handle.selected)] == picked
    drawn = _drawn(demo, handle, by[id(handle.listing)], picked)
    assert drawn[id(handle.load_button)]["interactive"] is True
    assert 'aria-current="true"' in _row_of(drawn[id(handle.rows)], "model-12.pt")
    assert "Select a model" not in drawn[id(handle.facts)]
    elsewhere = ({**before, "workspace": "other"}, picked)
    gone = (before, "gatv2/x/gone.pt")
    for previous, key in (elsewhere, gone):
        out = refresh["fn"]("demo", False, None, previous, key, request)
        by = dict(zip(map(id, refresh["outputs"]), out, strict=True))
        assert by[id(handle.selected)] is None
        drawn = _drawn(demo, handle, by[id(handle.listing)], None)
        assert drawn[id(handle.load_button)]["interactive"] is False


# --------------------------------------------------------------------------- the tree (D04)
def _rows(html):
    """Every row of the tree: its keys and whether it is folded away."""
    return [(m.group(1), m.group(2), " hidden" in m.group(0))
            for m in re.finditer(r'<tr class="([^"]*)"(?: data-key="([^"]*)")?[^>]*>', html)]


def test_the_tree_folds_runs_and_unfolds_the_selected_and_the_served(root, serving, monkeypatch):
    """D04: every run a summary row, its files folded; the run of the model in
    use and of the selection unfolded (each file still its own row); what the
    operator folds or unfolds is kept (the fold state) and wins over the
    default; a group has no toggle of its own (its title was By family's
    header row, retired with the family table: the stage-lineage round), so a
    group entry left in the fold state hides nothing; folding never changes
    what is selected, and nothing is dropped from the table."""
    listing = _listing(root, monkeypatch)
    research = ml.PRESETS["research"]
    html = ml.list_html(listing, None, research)
    files = {key: hidden for cls, key, hidden in _rows(html) if key}
    assert len(files) == 9                                     # nothing dropped
    served_run = {_key("model-05.pt")}
    assert {k for k, hidden in files.items() if not hidden} == served_run
    # A selection unfolds its run too, and is the row located.
    picked = _key("model-03.pt")
    html = ml.list_html(listing, picked, research)
    files = {key: hidden for cls, key, hidden in _rows(html) if key}
    assert files[picked] is False and files[_key("model-05.pt")] is False
    assert f'data-locate="{picked}"' in html
    assert 'aria-current="true"' in _row_of_key(html, picked)
    # The operator's own folds win: the selection's run folded by hand stays
    # folded, another run unfolded stays open; the selection is unchanged.
    fold = {ml.run_node("gatv2/20261015-080000_gene_aaaaaa"): False,
            ml.run_node("gatv2/20261014-080000_patients_like_me_bbbbbb"): True}
    html = ml.list_html(listing, picked, research, fold=fold)
    files = {key: hidden for cls, key, hidden in _rows(html) if key}
    assert files[picked] is True and files[_key("model-02.pt")] is False
    assert 'aria-current="true"' in _row_of_key(html, picked)
    assert 'aria-expanded="false"' in html and "▸" in html
    # A group draws no toggle; an old group entry hides none of its runs.
    view = {"groups": [{"node": "g:fam", "title": "Family A",
                        "keys": [_key("model-12.pt"), _key("model-08.pt")]}]}
    html = ml.list_html(listing, None, research, view=view, fold={"g:fam": False})
    body = re.search(r'<tbody data-node="g:fam">(.*?)</tbody>', html, re.S).group(1)
    assert 'data-fold="g:fam"' not in html and "Family A" not in html
    assert [hidden for cls, _key_, hidden in _rows(body) if "shep-tree-run" in cls] == [False]
    assert ml.count_line(listing, research, False, view, fold={"g:fam": False}) == (
        ml.count_line(listing, research, False, view))           # folding hides, counts nothing


def test_a_search_finds_names_and_fingerprints_and_keeps_where_they_come_from(
        root, serving, monkeypatch):
    """D04's search: plain text, ignoring case, in a run's name or words or a
    file's name; a model fingerprint by its first hex digits (four or more) or
    whole; a match keeps the runs it comes from (the view's exact parent
    files) as context, which the family graph draws quieter and says so; a file
    found by its own name or fingerprint has its run unfolded; nothing matched
    says so; the selection never changes."""
    listing = _listing(root, monkeypatch)
    research = ml.PRESETS["research"]
    sha = root["shas"]["model-03.pt"]
    family = [_key(n) for n in ("base.pt", "model-12.pt", "model-08.pt", "model-05.pt",
                                "model-01.pt", "model-03.pt", "model-02.pt")]
    parents = {key: _key("base.pt") for key in family[1:]}
    view = {"keys": family, "parents": parents,
            "groups": [{"node": "g:base", "title": "Family from base", "keys": family,
                        "family": True}]}
    by_name = ml.tree_view(listing, view, research, search="GENE")
    assert by_name.matched == (_key("model-03.pt"),) and by_name.context == (_key("base.pt"),)
    assert ml.count_line(listing, research, False, view, search="GENE") == (
        "1 run matches “GENE”, with 1 run they come from")
    for query in (sha[:4].upper(), sha[:12], sha):
        tree = ml.tree_view(listing, view, research, search=query)
        assert tree.matched == (_key("model-03.pt"),), query
        assert ml.run_node("gatv2/20261015-080000_gene_aaaaaa") in tree.open_nodes
    assert ml.tree_view(listing, view, research, search=sha[:3]).matched == ()   # too short
    assert ml.search_hit({"filename": "model-03.pt", "run": "x"}, "MODEL-03") == "file"
    html = ml.list_html(listing, _key("model-12.pt"), research, view=view, search="gene")
    assert "Selected model not shown by this filter (search “gene”)" in html
    assert 'data-key="__clear_search__"' in html
    # The family graph (the same view with its edges) draws the run they come
    # from as context: quieter, in words.
    gene = "gatv2/20261015-080000_gene_aaaaaa"
    graph = ml.list_html(listing, None, research, search="gene",
                         view={**view, "edges": [{"from": _key("base.pt"), "to": gene}]})
    base = graph[graph.index('data-run="gatv2/20261001-000000_base_aaaaaa"'):]
    base = base[:base.index("</button>")]
    assert "shep-fam-node shep-ctx" in base and ml.r.status_mark(
        "neutral", "Parent of a shown run") in base
    assert f'data-run="{gene}"' in graph and "shep-ctx" not in graph[
        graph.index(f'<li class="shep-fam-li" data-run="{gene}"'):].split("</button>")[0]
    nothing = ml.list_html(listing, None, research, view=view, search="zzz")
    assert "No checkpoint matches “zzz” in this workspace." in nothing
    assert ml.count_line(listing, research, False, view, search="zzz") == "No run matches “zzz”"


def test_the_refresh_keeps_the_selection_and_the_folds_and_a_lone_row_is_chosen(
        root, serving, monkeypatch):
    """D04: a refresh keeps a selection still listed in the same workspace,
    whatever the filter or search show, and what was folded; another
    workspace starts afresh. R-27: a lone candidate is chosen, so Load is no
    dead end."""
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        handle = ctx.create_model_list("research")
    operator_mode(monkeypatch)
    request = gradio_request()
    before = ml.list_models("demo", request)
    picked = _key("model-03.pt")
    fold = {ml.run_node("gatv2/20261013-080000_disease_cccccc"): True}
    # The session's one fold dict: a refresh changes it in place, never returns it.
    session_fold = dict(fold)
    assert handle.fold not in handle.refresh["outputs"]
    out = handle.refresh["fn"]("demo", False, {"task": "disease"}, before, picked, request,
                               "nothing matches this", session_fold)
    by = dict(zip(map(id, handle.refresh["outputs"]), out, strict=True))
    assert by[id(handle.selected)] == picked and session_fold == fold
    drawn = _drawn(demo, handle, by[id(handle.listing)], picked, False, {"task": "disease"},
                   "nothing matches this", session_fold)
    assert "Selected model not shown by this filter (Task: Disease" in drawn[id(handle.rows)]
    out = handle.refresh["fn"]("demo", False, None, {**before, "workspace": "other"}, picked,
                               request, "", session_fold)
    by = dict(zip(map(id, handle.refresh["outputs"]), out, strict=True))
    assert by[id(handle.selected)] is None and session_fold == {}
    # A lone candidate (the drawer's one task model) is chosen.
    lone = {**before, "items": [i for i in before["items"] if i["filename"] == "model-03.pt"]}
    assert ml.kept_selection(None, lone, None, None, ml.PRESETS["clinical"]) == picked
    assert ml.kept_selection(None, before, None, None, ml.PRESETS["clinical"]) is None
    assert ml.kept_selection(None, {**before, "items": [ml.find_item(before, _key(
        "base.pt"))]}, None, None, ml.PRESETS["research"]) is None    # a base: never loaded


def test_a_fold_toggle_is_kept_and_draws_nothing_again(root, serving, monkeypatch):
    """A fold toggle is folded in the page at once (`MODEL_LIST_JS`); the
    server only keeps it, for the next drawing."""
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        handle = ctx.create_model_list("research")
    select = next(fn for fn in demo.fns.values() if fn.name == "_select")
    assert select.trigger_mode == "multiple"
    listing = _listing(root, monkeypatch)
    node = ml.run_node("gatv2/20261015-080000_gene_aaaaaa")
    fold = {}
    out = select.fn(listing, None, False, None, "", fold, gr.EventData(None, {"fold": node,
                                                                            "open": True}),
                    gradio_request())
    by = dict(zip(map(id, select.outputs), out, strict=True))
    # Kept in the session's one fold dict, in place (`ListClock`), never an output.
    assert fold == {node: True} and handle.fold not in select.outputs
    # Nothing else changed, and no draw asked for (the draw token unchanged).
    assert handle.drawn in select.outputs and handle.rows not in select.outputs
    assert all(v == gr.update() for v in by.values())
    assert "foldRows(node, open)" in ml.MODEL_LIST_JS and "scrollIntoView" in ml.MODEL_LIST_JS


def test_the_tree_escapes_and_names_entries_it_could_not_list(root, serving, monkeypatch):
    """Text from a run's name is escaped in its row; a plain table's selected
    row is `aria-current`, never `aria-selected` (the skill's §8); a file's
    Fingerprint cell is its 12 hex by the one digest value, with its dataset
    only where it is not the workspace's current one (BACKLOG 69 L1:) an
    entry the listing could not list reads its own name and where it sits,
    never an upper-cased directory as an architecture."""
    listing = _listing(root, monkeypatch)
    research = ml.PRESETS["research"]
    item = ml.find_item(listing, _key("model-03.pt"))
    marked = {**item, "run": "20261015-080000_<b>x_aaaaaa", "key": "gatv2/m/model-03.pt",
              "run_key": "gatv2/m", "trained_on_this_dataset": False,
              "dataset_fingerprint": "f" * 64}
    unlisted = {"workspace": "demo", "architecture": "runs", "run": "bad\\xff",
                "filename": "bad\\xff", "key": "/626164ff", "run_key": "/626164ff",
                "sha256": None, "problem": "runs/bad\\xff cannot be listed (…)", "record": None}
    data = {**listing, "items": [marked, unlisted, *listing["items"]]}
    html = ml.list_html(data, "gatv2/m/model-03.pt", research)
    assert "<b>x" not in html and "&lt;b&gt;x" in html and "aria-selected" not in html
    assert "Another dataset" in _row_of_key(html, "gatv2/m/model-03.pt")
    cells = re.findall(r"<td(?: class=\"[^\"]*\")?>(.*?)</td>", _row_of_key(html, _key("model-03.pt")),
                       re.S)
    assert cells[-1] == r_fingerprint(item["sha256"], listing)
    (entry,) = _entry_rows(html)
    assert "bad\\xff" in entry and "a folder in runs/" in entry and "RUNS" not in entry
    assert "runs/bad\\xff cannot be listed (…)" in entry          # why, on the page
    # Counted apart, never as a run or a saved file (B69 L3), a filter's
    # "of N runs" too (it read "Disease: 3 of 10 runs"), by its state (V-22).
    assert ml.count_line(data, research, False) == "9 runs, 10 saved files, 1 entry not read"
    assert ml.count_line(data, research, False, {"task": "disease"}) == "Disease: 3 of 9 runs"
    # A file whose metadata cannot be read: named once, in its Model cell; its
    # state and reason in words on the page, the loader's reference left to
    # its details; at most one " · ", nothing said only on hover (the skill's
    # §2, §5, §6). It read "broken.pt | broken.pt · metadata not readable ·
    # cannot be loaded", its reason in a title only.
    broken = _row_of_key(html, _key("broken.pt"))
    words = _visible(broken)
    assert words.count("broken.pt") == 1, words
    assert ("Metadata not readable: the file cannot be read as a checkpoint. It cannot be loaded."
            in words), words
    assert words.count(" · ") <= 1 and "title=" not in broken, broken


def _entry_rows(html):
    """The rows of entries the listing could not list (no key: no choice)."""
    return re.findall(r'<tr class="shep-tree-entry[^"]*"[^>]*>.*?</tr>', html, re.S)


def test_the_count_line_says_an_unlisted_entry_in_its_rows_words(root, serving, monkeypatch):
    """V-22 (the verification of fcc3dea, part RB2): beside a run folder whose
    name is not valid text, Models' count line read "3 runs, 7 saved files, 1
    entry not listed" while that entry's row was drawn in the list, saying it
    "cannot be listed …, so no file in it is read". The count says the
    entry's state as its row does: never opened, "not read" (the one word
    for that state, `renderers.unreadable_words`), counted once, apart from
    the runs and files; the drawer, which lists task models only, draws no
    such row and counts none. Fails on 78444a6.

    The review of 6a14d6b (R3-1): an alias (runs/alias -> gatv2, B69-L4) is
    such an entry too, and its row says the opposite of "not read": its runs
    were read and are listed under gatv2 once, "so it is not listed again".
    Each entry is counted by the state its own row says, in that state's own
    words (the skill's §6: missing states keep their own words), never
    merged: it read "2 entries not read". Fails on 6a14d6b."""
    from src.webui.components import renderers as r

    runs = root["workspace"] / "runs" / "gatv2"
    (runs / os.fsdecode(b"bad\xff")).mkdir()
    listing = ml.list_models("demo", operator_request(monkeypatch))
    research, clinical = ml.PRESETS["research"], ml.PRESETS["clinical"]
    count = ml.count_line(listing, research, False)
    assert count == "8 runs, 9 saved files, 1 entry not read", count
    (item,) = [i for i in listing["items"] if r.entry_place(i)]
    assert r.unreadable_words(item) == "not read"
    (row,) = _entry_rows(ml.list_html(listing, None, research))
    assert "so no file in it is read" in _visible(row)
    assert _entry_rows(ml.list_html(listing, None, clinical, show_older=True)) == []
    assert "entry" not in ml.count_line(listing, clinical, True)
    # An alias beside it: its runs are the runs counted on the same line.
    os.symlink("gatv2", runs.parent / "alias")
    listing = ml.list_models("demo", operator_request(monkeypatch))
    count = ml.count_line(listing, research, False)
    assert count == "8 runs, 9 saved files, 1 entry not read, 1 entry not listed again", count
    rows = [_visible(row) for row in _entry_rows(ml.list_html(listing, None, research))]
    states = {i["run"]: r.unreadable_words(i) for i in listing["items"] if r.entry_place(i)}
    assert states == {"bad\\xff": "not read", "alias": "not listed again"}, states
    for name, state in states.items():
        (words,) = [w for w in rows if w.startswith(name)]
        # Its row and the count say its state alike.
        assert f"1 entry {state}" in count and (
            "so no file in it is read" if state == "not read" else f"so it is {state}") in words
    assert "entry" not in ml.count_line(listing, clinical, True)


def _row_of_key(html, key):
    at = html.index(f'data-key="{key}"')
    start = html.rfind("<tr", 0, at)
    return html[start:html.index("</tr>", at)]


def r_fingerprint(sha, listing):
    from src.webui.components import renderers as r

    return r.fingerprint_value(sha, what="model fingerprint", copy=False,
                               digits=r.distinguishing_digits(
                                   i.get("sha256") for i in listing["items"]))


def test_the_drawer_opens_only_the_runs_it_shows_and_the_rest_on_show_older_runs(
        root, serving, monkeypatch):
    """BACKLOG 39 (M5-3 review UI-2): the drawer read every checkpoint of the
    workspace to show four runs. Its first listing opens the latest runs only
    (a base run read on the way is not shown), the model in use's included,
    and "Show older runs" opens the rest."""
    import src.utils.checkpoint_io as checkpoint_io
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        handle = ctx.create_model_list("clinical")
    operator_mode(monkeypatch)
    opened = []
    original = checkpoint_io.read_checkpoint
    monkeypatch.setattr(checkpoint_io, "read_checkpoint",
                        lambda path, **kw: opened.append(Path(path).name) or original(path, **kw))
    out = handle.refresh["fn"]("demo", False, None, None, None, gradio_request())
    by = dict(zip(map(id, handle.refresh["outputs"]), out, strict=True))
    first = sorted(opened)
    assert first == ["broken.pt", "model-02.pt", "model-03.pt", "model-05.pt", "model-08.pt",
                     "model-12.pt"], first
    listing = by[id(handle.listing)]
    assert listing["runs_unread"] == 3
    drawn = _drawn(demo, handle, listing)
    assert "Show older runs (up to 3 more)" in drawn[id(handle.rows)]
    assert drawn[id(handle.count)] == "Latest 4 runs, 5 saved files"
    select = next(fn for fn in demo.fns.values() if fn.name == "_select")
    opened.clear()
    out = select.fn(listing, None, False, None, "", {}, gr.EventData(None, {"key": "__older__"}),
                    gradio_request())
    shown = dict(zip(map(id, select.outputs), out, strict=True))
    assert {"model-01.pt", "base.pt", "model-07.pt"} <= set(opened)
    older = shown[id(handle.listing)]
    assert older["runs_unread"] == 0 and shown[id(handle.show_older)] is True
    assert "disease_cccccc" in _drawn(demo, handle, older, None, True)[id(handle.rows)]
    # Another workspace picked after "Show older runs" lists its latest runs
    # only (its every file was opened: "Show older runs" was kept for the
    # session); the same workspace read again keeps what was asked.
    shutil.copytree(root["workspace"], root["root"] / "other")
    opened.clear()
    out = handle.refresh["fn"]("other", True, None, older, None, gradio_request())
    by = dict(zip(map(id, handle.refresh["outputs"]), out, strict=True))
    assert sorted(opened) == first, sorted(opened)
    assert by[id(handle.listing)]["workspace"] == "other" and by[id(handle.show_older)] is False
    assert "Show older runs (up to 3 more)" in _drawn(demo, handle, by[id(handle.listing)])[
        id(handle.rows)]
    out = handle.refresh["fn"]("demo", True, None, older, None, gradio_request())
    by = dict(zip(map(id, handle.refresh["outputs"]), out, strict=True))
    assert by[id(handle.show_older)] is True and by[id(handle.listing)]["runs_unread"] == 0


def test_a_drawer_search_says_the_older_runs_it_has_not_searched(root, serving, monkeypatch):
    """The drawer's first listing reads its latest runs only (BACKLOG 39), so
    its search and its Task filter see those runs only: a query that matches
    an older run not read yet is never "no match in this workspace" (it was,
    with no way to the run). The count and the empty list say the latest runs
    were searched, "Show older runs" stays under them, and once clicked the
    search finds the older run."""
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        handle = ctx.create_model_list("clinical")
    operator_mode(monkeypatch)
    clinical = ml.PRESETS["clinical"]
    listing = ml.list_models("demo", gradio_request(), latest_runs=clinical.latest_runs)
    assert listing["runs_unread"] == 3
    html = ml.list_html(listing, None, clinical, search="cccccc")
    assert "in this workspace" not in html
    assert ("No model finetuned for a task matches “cccccc” in the latest runs. Show older runs "
            "searches the rest.") in _visible(html)
    assert "Show older runs (up to 3 more)" in html
    assert ml.count_line(listing, clinical, False, search="cccccc") == (
        "No run matches “cccccc” in the latest runs")
    assert ml.count_line(listing, clinical, False, search="disease") == (
        "2 runs match “disease” in the latest runs")
    assert ml.count_line(listing, clinical, False, {"task": "disease"}) == (
        "Disease: 2 of the latest 4 runs")
    no_plm = {**listing, "items": [i for i in listing["items"] if "patients" not in i["run"]]}
    empty = ml.list_html(no_plm, None, clinical, view={"task": "patients_like_me"})
    assert ("No patients-like-me model is listed in the latest runs. Show older runs reads the "
            "rest.") in _visible(empty) and "Show older runs (up to 3 more)" in empty
    # Show older runs reads the rest, and the search finds the older run.
    select = next(fn for fn in demo.fns.values() if fn.name == "_select")
    out = select.fn(listing, None, False, None, "cccccc", {},
                    gr.EventData(None, {"key": "__older__"}), gradio_request())
    shown = dict(zip(map(id, select.outputs), out, strict=True))
    drawn = _drawn(demo, handle, shown[id(handle.listing)], None, shown[id(handle.show_older)],
                   None, "cccccc")
    assert "disease_cccccc" in drawn[id(handle.rows)]
    assert drawn[id(handle.count)] == "1 run matches “cccccc”"
    # Every run read: the whole workspace's words.
    full = ml.list_models("demo", gradio_request())
    assert "No model finetuned for a task matches “zzz” in this workspace." in _visible(
        ml.list_html(full, None, clinical, search="zzz"))


def test_a_search_reveals_what_it_found_and_clearing_it_brings_the_folds_back(
        root, serving, monkeypatch):
    """G7 (the stage-lineage round; it was "a search unfolds what it found",
    which dropped the operator's own folds for good): a match is never folded
    away while the search shows the list, a run holding a file found by its
    own name or fingerprint revealed as the list is drawn, and the fold state
    is not changed by it; what the operator folds while the search is shown
    is that search's (``q:`` entries, `search_node`), so clearing the search
    (or another search) drops it and brings the operator's own folds back.
    The drawer's tree and the family graph read the one rule (`fold_open`)."""
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        handle = ctx.create_model_list("research")
    fns = {fn.name: fn for fn in demo.fns.values()}
    searched, select = fns["_searched"], fns["_select"]
    listing = _listing(root, monkeypatch)
    run = ml.run_node("gatv2/20261015-080000_gene_aaaaaa")
    manual = {run: False, "g:other": False}

    def hidden(rows):
        return {k: h for _c, k, h in _rows(rows) if k}[_key("model-03.pt")]

    query = root["shas"]["model-03.pt"][:8]
    fold = {**manual, ml.search_node(run): False}
    searched.fn(fold)
    assert fold == manual                      # the operator's folds kept; an old search's dropped
    assert searched.outputs == [handle.drawn, handle.searched]
    drawn = _drawn(demo, handle, listing, None, False, None, query, fold)
    assert not hidden(drawn[id(handle.rows)])  # revealed while the search shows the list
    assert drawn[id(handle.count)].startswith("1 run matches")
    # Folded again while the search is shown: that search's, the manual entry untouched.
    select.fn(listing, None, False, None, query, fold,
              gr.EventData(None, {"fold": run, "open": False, "searched": True}),
              gradio_request())
    during = dict(fold)
    assert during == {**manual, ml.search_node(run): False}
    assert hidden(ml.list_html(listing, None, ml.PRESETS["research"], search=query, fold=during))
    # Cleared (Clear empties the box in the page, and its change is the
    # search's): the operator's own folds are back, the search's are gone.
    (clear,) = [fn for fn in demo.fns.values() if (handle.search_clear._id, "click") in fn.targets]
    assert clear.fn is None and clear.outputs == [handle.search]
    assert searched.targets == [(handle.search._id, "change")]
    fold = dict(during)
    searched.fn(fold)
    assert fold == manual
    assert hidden(_drawn(demo, handle, listing, None, False, None, "", fold)[id(handle.rows)])
    assert ml.fold_open(manual, run, "", False, True) is False
    assert ml.fold_open(manual, run, query, True, False) is True


def _selected_item(run, filename, completed, figure, top):
    """A listed task-model file as the server lists it (the T08 flow's
    b-ft-full-disease and b-ft-frozen-disease runs): its progress, whether a
    record of its run names it among the best-k, its Trainer validation
    figure and the run's recorded selection."""
    digest = hashlib.sha256(f"{run}/{filename}".encode()).hexdigest()
    return {"workspace": "demo", "architecture": "gatv2", "run": run, "filename": filename,
            "sha256": digest, "checkpoint_kind": "training_state", "epoch": completed - 1,
            "completed_epochs": completed, "in_best_k": top,
            "validation": {"metric": "val_pooled_mrr", "value": figure},
            "selection": {"monitor": "val_pooled_mrr", "mode": "max"}, "problem": None,
            "record": "model", "learning_stage": "finetune", "task": "disease",
            "operation": "finetune", "key": f"gatv2/{run}/{filename}",
            "run_key": f"gatv2/{run}"}


def test_the_tree_names_tied_best_and_top_k_saves_as_its_selects_do():
    """T08-flow-4 (the WebUI skill §8): the tree's rows say what each file is
    by the words its Run → Checkpoint option leads with, one rule
    (`_checkpoint_entries`): the two files tied at the run's best recorded
    pooled MRR both read "Best pooled MRR" and two top-k saves "Top-k save",
    their Epochs telling them apart; a file's name only where two files would
    read exactly alike (what and how far they trained). The T08 flow saw
    "model-01-0.8400.pt" and "model-00-0.8400.pt" where Test's and Fine-tune's
    selects said "Best pooled MRR". A search that shows one file of a run
    never makes it its run's best (it was named among the files shown)."""
    full, frozen, twins = ("20261117-071255_b-ft-full-disease_263055",
                           "20261117-071330_b-ft-frozen-disease_cf68f3",
                           "20261117-071400_b-ft-twins-disease_aaaaaa")
    items = [_selected_item(full, "last.pt", 3, 0.39, False),
             _selected_item(full, "model-02-0.3900.pt", 3, 0.39, True),
             _selected_item(full, "model-01-0.8400.pt", 2, 0.84, True),
             _selected_item(full, "model-00-0.8400.pt", 1, 0.84, True),
             _selected_item(frozen, "last.pt", 3, 0.27, False),
             _selected_item(frozen, "model-02-0.2700.pt", 3, 0.27, True),
             _selected_item(frozen, "model-01-0.3333.pt", 2, 0.3333, True),
             _selected_item(frozen, "model-00-0.4467.pt", 1, 0.4467, True),
             _selected_item(twins, "last.pt", 4, 0.9, False),
             _selected_item(twins, "model-03-0.1.pt", 4, 0.1, True),
             _selected_item(twins, "model-03-0.2.pt", 4, 0.2, True)]
    listing = {"items": items, "workspaces": []}
    expected = {
        (full, "last.pt"): ["Latest save", "3"],
        (full, "model-02-0.3900.pt"): ["Top-k save", "3"],
        (full, "model-01-0.8400.pt"): ["Best pooled MRR", "2"],
        (full, "model-00-0.8400.pt"): ["Best pooled MRR", "1"],
        (frozen, "last.pt"): ["Latest save", "3"],
        (frozen, "model-02-0.2700.pt"): ["Top-k save", "3"],
        (frozen, "model-01-0.3333.pt"): ["Top-k save", "2"],
        (frozen, "model-00-0.4467.pt"): ["Best pooled MRR", "1"],
        (twins, "last.pt"): ["Latest save", "4"],
        # Alike in what they are and how far they trained: their names.
        (twins, "model-03-0.1.pt"): ["model-03-0.1.pt", "4"],
        (twins, "model-03-0.2.pt"): ["model-03-0.2.pt", "4"]}
    for preset in ("research", "clinical"):
        html = ml.list_html(listing, None, ml.PRESETS[preset], show_older=True)
        for (run, name), (what, epochs) in expected.items():
            row = _row_of_key(html, f"gatv2/{run}/{name}")
            cells = [_visible(cell).strip() for cell in _cells(row)]
            assert [cells[0], cells[3]] == [what, epochs], (preset, run, name, cells)
            # The narrow form, its Epochs column dropped, says how far it trained under its
            # name (the sweep's L7, SW-LK4: a file row showed its name and empty cells).
            twin = _visible(_TWIN.search(row).group(0)).strip()
            assert twin.startswith(epochs + " epoch") or twin == f"recorded epoch {epochs}", (row, twin)
        # The selects' options lead with the same words (one rule).
        for run in (full, frozen, twins):
            parents = {item["key"]: item for item in items if item["run"] == run}
            for label, key in ml.checkpoint_choices(parents, list(parents)):
                run_, name = key.split("/")[1:]
                assert label.startswith(expected[(run_, name)][0] + " · "), (label, key)
        # A search shows one file of a run: still called what it is.
        found = ml.list_html(listing, None, ml.PRESETS[preset], show_older=True,
                             search="model-02-0.3900")
        assert [_visible(c).strip() for c in _cells(
            _row_of_key(found, f"gatv2/{full}/model-02-0.3900.pt"))][0] == "Top-k save"
        assert found.count('class="shep-tree-file') == 1


# --------------------------------------------------------------------------- the list's clock
# The review of dcaed68 (SL-R3): a handler wrote session state computed from
# what it read as it began, over what another handler committed meanwhile. A
# handler that waits inside another is held by patching what it reads
# (`list_models`), so what commits meanwhile is run in order, no thread, no
# timed wait.
def _session(preset="research"):
    demo, _ctx, handle, _ = _component(preset)
    return _Page(demo, handle), handle


def test_the_lists_clock_is_one_object_per_session_and_no_handler_returns_it(
        root, serving, monkeypatch):
    """Gradio 6.30 gives each session a deep copy of a State's first value and
    passes that object itself to every handler that reads the State; one no
    handler returns is the session's one object. The clock deep-copies into
    a new clock (its own lock, nothing committed), and neither it nor the
    folds (changed in place under it) is any handler's output; every list
    handler that reads the list's state reads the clock."""
    demo, _ctx, handle, other = _component("clinical", both=True)
    for each in (handle, other):
        assert isinstance(each.clock, gr.State) and isinstance(each.clock.value, ml.ListClock)
        for fn in demo.fns.values():
            assert each.clock not in fn.outputs and each.fold not in fn.outputs, fn.name
        for name in ("_refresh", "_select", "_searched", "_draw"):
            fns = [f for f in demo.fns.values() if f.name == name and each.fold in f.inputs]
            assert fns and all(f.inputs[-1] is each.clock for f in fns), name
    assert handle.clock is not other.clock
    clock = handle.clock.value
    clock.generation, clock.selected = 3, _key("model-12.pt")
    copied = copy.deepcopy(clock)
    assert isinstance(copied, ml.ListClock) and copied is not clock
    assert copied.lock is not clock.lock
    assert (copied.generation, copied.selected, copied.listed) == (0, None, False)
    # Two sessions of one page: two clocks.
    one, two = _Page(demo, handle), _Page(demo, handle)
    assert one[handle.clock] is not two[handle.clock] and one[handle.fold] is not two[handle.fold]


def test_a_re_read_keeps_a_pick_a_fold_and_show_older_runs_committed_while_it_read(
        root, serving, monkeypatch):
    """SL-R3b: the list read again (Models' opening, the re-read after a
    Load) while a newer pick, a fold and "Show older runs" are committed: its
    answer writes the listing and keeps them (the selection committed last,
    judged by `kept_selection`), never the selection, folds or "Show older
    runs" it began with."""
    page, handle = _session("research")
    operator_mode(monkeypatch)
    page[handle.workspace] = "demo"
    page.act("_refresh")
    first, newer = _key("model-12.pt"), _key("model-05.pt")
    page.act("_select", evt={"key": first, "gen": "1"})
    node = ml.run_node("gatv2/20261015-080000_gene_aaaaaa")
    original = ml.list_models

    def meanwhile(*args, **kwargs):
        monkeypatch.setattr(ml, "list_models", original)
        page.act("_select", evt={"key": newer, "gen": "1"})
        page.act("_select", evt={"fold": node, "open": False, "gen": "1"})
        page.act("_select", evt={"key": "__older__", "gen": "1"})
        assert page[handle.selected] == newer and page[handle.show_older] is True
        return original(*args, **kwargs)

    monkeypatch.setattr(ml, "list_models", meanwhile)
    page.act("_refresh")
    assert page[handle.selected] == newer
    assert page[handle.fold] == {node: False} and page[handle.show_older] is True
    # The drawing agrees: the newer pick is the one current.
    assert 'aria-current="true"' in _row_of(page[handle.rows], "model-05.pt")
    assert page[handle.listing][ml.GENERATION] == 1               # the same workspace
    assert handle.clock.value is not page[handle.clock]          # the session's own
    assert page[handle.clock].selected == newer


def test_a_re_read_clears_a_newer_pick_no_longer_listed_and_never_sets_back_its_own(
        root, serving, monkeypatch):
    """The latest selection judged by the shared rule (`kept_selection`): a
    pick made while the list was read, whose file the read no longer lists,
    is cleared, never replaced by the selection the re-read began with."""
    page, handle = _session("research")
    operator_mode(monkeypatch)
    page[handle.workspace] = "demo"
    page.act("_refresh")
    first, newer = _key("model-12.pt"), _key("model-05.pt")
    page.act("_select", evt={"key": first, "gen": "1"})
    original = ml.list_models

    def meanwhile(*args, **kwargs):
        monkeypatch.setattr(ml, "list_models", original)
        page.act("_select", evt={"key": newer, "gen": "1"})
        read = original(*args, **kwargs)
        return {**read, "items": [i for i in read["items"] if ml.item_key(i) != newer]}

    monkeypatch.setattr(ml, "list_models", meanwhile)
    page.act("_refresh")
    assert page[handle.selected] is None
    assert "Select a model" in page[handle.facts]


def test_a_selection_gone_from_a_re_read_is_cleared_and_said_never_replaced(
        root, serving, monkeypatch):
    """The owner's selection rule (the recheck of bd5e678), in the shared
    rule (`kept_selection`, `ListClock.commit_listing`): (a) a first listing,
    or another workspace's, with nothing selected preselects its lone
    loadable row (R-27; a preselection loads nothing); (c) a search or a
    filter that hides the selection keeps it, said as not shown; (b) the same
    workspace read again without the checkpoint selected clears it and never
    selects another file, not even the lone loadable row left, and says so
    beside Load (the list's `said`), Load off and the facts empty; a re-read
    with nothing selected chooses nothing, and a pick is the selection."""
    shutil.copytree(root["workspace"], root["root"] / "other")
    page, handle = _session("research")
    operator_mode(monkeypatch)
    said = handle.refresh["outputs"][4]
    preset = ml.PRESETS["research"]
    chosen, lone = _key("model-12.pt"), _key("model-05.pt")
    original = ml.list_models

    def only(*keys):
        def read(*args, **kwargs):
            listing = original(*args, **kwargs)
            return {**listing, "items": [i for i in listing["items"] if ml.item_key(i) in keys]}
        return read

    # (a) The first listing: its lone loadable row preselected, nothing said.
    monkeypatch.setattr(ml, "list_models", only(lone))
    page[handle.workspace] = "demo"
    page.act("_refresh")
    assert page[handle.selected] == lone and page[said] is None
    # (c) Read again whole (the preselection kept), another row picked, a
    # search hiding it, read again: kept, said as not shown.
    monkeypatch.setattr(ml, "list_models", original)
    page.act("_refresh")
    assert page[handle.selected] == lone and page[said] is None
    page.act("_select", evt={"key": chosen, "gen": "1"})
    assert page[handle.selected] == chosen
    page.type("gene")
    page.act("_refresh")
    assert page[handle.selected] == chosen and page[said] is None
    assert "Selected model not shown" in page[handle.rows]
    page.clear()
    # (b) Read again without it, one loadable row left: cleared and said, never
    # that row; Load off, no facts.
    monkeypatch.setattr(ml, "list_models", only(lone))
    page.act("_refresh")
    assert page[handle.selected] is None and page[handle.clock].selected is None
    assert page[said] == {"key": None, "html": f'<div class="shep-reason shep-reason-grey">'
                                               f'{ml.SELECTION_GONE}</div>'}
    assert ml.SELECTION_GONE in page[handle.reason]
    assert "Select a model" in page[handle.facts]
    assert 'aria-current="true"' not in page[handle.rows]
    drawing = ml.list_drawing(page[handle.listing], page[handle.selected], preset,
                              said=page[said])
    assert drawing.load["interactive"] is False and ml.SELECTION_GONE in drawing.reason
    # A search keeps what was said (`said` is the list's state, drawn with no selection).
    page.type("disease")
    assert ml.SELECTION_GONE in page[handle.reason]
    page.clear()
    # Read again with nothing selected: still nothing chosen, nothing said.
    page.act("_refresh")
    assert page[handle.selected] is None and page[said] is None
    assert ml.SELECTION_GONE not in page[handle.reason]
    # A pick is the selection, and nothing is said beside Load.
    page.act("_select", evt={"key": lone, "gen": "1"})
    assert page[handle.selected] == lone and page[said] is None
    # (a) Another workspace, one loadable row: preselected, nothing said.
    page[handle.workspace] = "other"
    page.act("_refresh")
    assert page[handle.listing][ml.GENERATION] == 2
    assert page[handle.selected] == lone and page[said] is None
    # The rule alone: of the same workspace never a lone candidate.
    listing = only(lone)("demo", gradio_request())
    same = {"workspace": "demo"}
    assert ml.kept_selection(same, listing, chosen, None, preset) is None
    assert ml.kept_selection(same, listing, None, None, preset) is None
    assert ml.kept_selection(same, listing, lone, None, preset) == lone
    assert ml.kept_selection(None, listing, None, None, preset) == lone
    assert ml.kept_selection({"workspace": "other"}, listing, chosen, None, preset) == lone


def test_a_re_read_answered_after_another_workspace_was_chosen_changes_nothing(
        root, serving, monkeypatch):
    """SL-R3 (the opening's re-read held while another workspace is chosen and
    drawn): its answer is of a workspace the list no longer shows, so it
    changes nothing, the workspace chosen, its listing and its selection
    kept. And "Show older runs" asked while the drawer read its latest runs
    only drops that read (what it holds is less than what is shown)."""
    shutil.copytree(root["workspace"], root["root"] / "other")
    page, handle = _session("research")
    operator_mode(monkeypatch)
    page[handle.workspace] = "demo"
    page.act("_refresh")
    original = ml.list_models

    def meanwhile(*args, **kwargs):
        monkeypatch.setattr(ml, "list_models", original)
        page[handle.workspace] = "other"
        page.act("_refresh")
        page.act("_select", evt={"key": _key("model-05.pt"), "gen": "2"})
        return original(*args, **kwargs)

    monkeypatch.setattr(ml, "list_models", meanwhile)
    page[handle.workspace] = "demo"
    page.act("_refresh")
    assert page[handle.listing]["workspace"] == "other"
    assert page[handle.listing][ml.GENERATION] == 2
    assert page[handle.selected] == _key("model-05.pt")
    assert page[handle.clock].workspace == "other"

    drawer, handle = _session("clinical")
    drawer[handle.workspace] = "demo"
    drawer.act("_refresh")
    assert drawer[handle.listing]["runs_unread"] == 3

    def older_meanwhile(*args, **kwargs):
        monkeypatch.setattr(ml, "list_models", original)
        drawer.act("_select", evt={"key": "__older__", "gen": "1"})
        return original(*args, **kwargs)

    monkeypatch.setattr(ml, "list_models", older_meanwhile)
    drawer.act("_refresh")
    assert drawer[handle.show_older] is True and drawer[handle.listing]["runs_unread"] == 0


def test_a_pick_for_another_generation_is_refused_even_back_in_the_same_workspace(
        root, serving, monkeypatch):
    """SL-R3a: a pick is committed only for the listing the list shows now,
    the one it was judged on and the rows it was made in (the generation the
    page sends, `generation_marker`). A pick answered after another workspace
    was chosen, one sent from the rows before the switch, and one from before
    a switch away and back (A, B, then A again: the same relative key, the
    same workspace) select nothing; a fold sent from them changes no fold. A
    pick of the rows drawn now is the selection."""
    shutil.copytree(root["workspace"], root["root"] / "other")
    page, handle = _session("research")
    operator_mode(monkeypatch)
    key = _key("model-05.pt")
    page[handle.workspace] = "demo"
    page.act("_refresh")
    before = page[handle.listing]
    # Asked from demo's rows, processed once other's listing is committed
    # (Gradio reads a State as the event is processed: other's listing).
    queued = page.ask("_select")
    page[handle.workspace] = "other"
    page.act("_refresh")
    assert ml.find_item(page[handle.listing], key) is not None   # the same key there
    page.run(queued, evt={"key": key, "gen": "1"})
    assert page[handle.selected] is None
    assert 'data-gen="2"' in page[handle.rows]                   # what the rows say now
    page.act("_select", evt={"key": key, "gen": "1"})            # sent from demo's rows
    assert page[handle.selected] is None
    page.act("_select", evt={"fold": ml.run_node("gatv2/20261015-080000_gene_aaaaaa"),
                             "open": False, "gen": "1"})
    assert page[handle.fold] == {}
    # Back to demo: a third generation; an act of the first is not a new one.
    page[handle.workspace] = "demo"
    page.act("_refresh")
    page.act("_select", evt={"key": key, "gen": "1"})
    assert page[handle.selected] is None
    assert page[handle.listing][ml.GENERATION] == 3 and 'data-gen="3"' in page[handle.rows]
    held = page.ask("_select")
    page[handle.listing] = before                # judged on the first listing, held inside
    page.run(held, evt={"key": key})
    assert page[handle.selected] is None
    page[handle.listing] = {**before, ml.GENERATION: 3}
    for sent in ("x", "", "1.0"):                                # never a generation
        page.act("_select", evt={"key": key, "gen": sent})
        assert page[handle.selected] is None, sent
    page.act("_select", evt={"key": key, "gen": "3"})
    assert page[handle.selected] == key
    assert ml.list_generation("3") == 3 and ml.list_generation({ml.GENERATION: 3}) == 3
    assert ml.list_generation(True) is None and ml.list_generation("x") is None


def test_a_newer_pick_stays_when_an_older_pick_answers_after_it(root, serving, monkeypatch):
    """SL-R3a (the review of dcaed68, acceptance 3): a run's pick in ``demo``
    held where it chooses the run's file; meanwhile ``other`` is chosen and a
    file of it picked (the same relative keys there). The held pick answers
    after that: it selects nothing, and the newer pick stays."""
    shutil.copytree(root["workspace"], root["root"] / "other")
    page, handle = _session("research")
    operator_mode(monkeypatch)
    page[handle.workspace] = "demo"
    page.act("_refresh")
    held_run, newer = _key("model-12.pt").rsplit("/", 1)[0], _key("model-05.pt")
    original = ml.run_choice

    def meanwhile(*args, **kwargs):
        monkeypatch.setattr(ml, "run_choice", original)
        page[handle.workspace] = "other"
        page.act("_refresh")
        page.act("_select", evt={"key": newer, "gen": "2"})
        assert page[handle.selected] == newer
        return original(*args, **kwargs)

    monkeypatch.setattr(ml, "run_choice", meanwhile)
    page.act("_select", evt={"run": held_run, "gen": "1"})
    assert page[handle.selected] == newer and page[handle.listing]["workspace"] == "other"
    assert 'aria-current="true"' in _row_of(page[handle.rows], "model-05.pt")
    assert 'aria-current="true"' not in _row_of(page[handle.rows], "model-12.pt")


def test_the_folds_are_changed_in_place_and_never_written_back(root, serving, monkeypatch):
    """The fold-dict overwrite (OPS-SL-R3): the folds are the session's one
    dict, changed in place under the clock (a fold kept, a search's dropped,
    a pick's unfolds, another workspace's cleared) and returned by no handler,
    so an answer that began before a fold cannot write an older copy back."""
    page, handle = _session("research")
    operator_mode(monkeypatch)
    page[handle.workspace] = "demo"
    page.act("_refresh")
    folds = page[handle.fold]
    node = ml.run_node("gatv2/20261015-080000_gene_aaaaaa")
    page.act("_select", evt={"fold": node, "open": False, "gen": "1"})
    page.type("disease")
    page.act("_select", evt={"fold": node, "open": True, "searched": True, "gen": "1"})
    assert page[handle.fold] is folds and folds == {node: False, ml.search_node(node): True}
    page.clear()
    assert page[handle.fold] is folds and folds == {node: False}
    # A search's change held while a fold is kept: the fold stays.
    late = page.type("gene", answered=False)
    page.act("_select", evt={"fold": ml.run_node("gatv2/20261013-080000_disease_cccccc"),
                             "open": True, "gen": "1"})
    for asked in late:
        page.run(asked)
    assert folds == {node: False, ml.run_node("gatv2/20261013-080000_disease_cccccc"): True}
    shutil.copytree(root["workspace"], root["root"] / "other")
    page[handle.workspace] = "other"
    page.act("_refresh")
    assert page[handle.fold] is folds and folds == {}


# --------------------------------------------------------------------------- the UI sweep of 2026-11-22
def test_a_pages_tools_share_one_bar_with_the_search_and_the_drawer_draws_the_same_bar():
    """GB10-UI-03, B-03 (the sweep's M2): a page's own tools (`tools`) are
    built inside the list's tools row right after the search group, so a
    page's group (Models' Order) and the search share one bar
    (``shep-bar``): the search group (``shep-grp shep-grp-grow``) grows and
    keeps its box's floor, a group that does not fit moves under it whole, and
    the count line is the bar's note (a row of its own). The page's column is
    on the panel's one content edge (``shep-edge``). D14 (the owner's
    decision of 2026-11-24): the Diagnosis drawer passes no tools and draws
    the same bar, its search group the same group and its count the bar's
    note (it kept a field row of its own, the count beside the search box)."""
    from src.webui.shell import standalone_context

    def tools_of(preset, tools=None):
        with gr.Blocks() as demo:
            ctx = standalone_context(demo)
            ctx.create_model_list(preset, tools=tools)
        config = demo.get_config_file()
        known = {c["id"]: (c.get("props") or {}) for c in config["components"]}
        props = type("Props", (dict,), {"__missing__": lambda self, key: {}})(known)

        def walk(node):
            yield node
            for child in node.get("children", []):
                yield from walk(child)

        row = next(n for n in walk(config["layout"])
                   if "shep-model-tools" in (props[n["id"]].get("elem_classes") or []))
        kids = [(props[c["id"]].get("elem_id"), props[c["id"]].get("elem_classes") or [])
                for c in row.get("children", [])]
        main = [props[n["id"]].get("elem_classes") or [] for n in walk(config["layout"])
                if "shep-model-main" in (props[n["id"]].get("elem_classes") or [])]
        return props[row["id"]].get("elem_classes") or [], kids, main

    def tools():
        with gr.Row(elem_id="page-order", elem_classes=["shep-grp"]):
            gr.Radio(choices=["a", "b"], show_label=False, container=False)

    classes, kids, main = tools_of("research", tools)
    assert "shep-bar" in classes and "shep-field-row" not in classes
    assert [k for k, _c in kids] == ["shep-models-research-searchrow", "page-order",
                                     "shep-models-research-count"]
    assert {"shep-search-row", "shep-grp", "shep-grp-grow"} <= set(kids[0][1])
    assert "shep-bar-note" in kids[2][1]
    assert main and "shep-edge" in main[0]
    # The drawer: no tools, the same bar, its search group and its note.
    classes, kids, main = tools_of("clinical")
    assert "shep-bar" in classes and "shep-field-row" not in classes and main == []
    assert [k for k, _c in kids] == ["shep-models-clinical-searchrow", "shep-models-clinical-count"]
    assert {"shep-search-row", "shep-grp", "shep-grp-grow"} <= set(kids[0][1])
    assert "shep-bar-note" in kids[1][1]


def test_the_trees_optional_columns_are_marked_and_its_frame_is_a_fit_box(root, monkeypatch):
    """B-13 and the sweep's M6: the tree's Epochs, Files and Fingerprint are
    optional columns (``shep-col-opt`` on their header and on every cell of
    theirs, a run's and a file's), so the table can drop them while it does not
    fit, before its frame scrolls sideways; Model, Task and Operation never
    carry the mark. The frame is a fit box (``style.FIT``) whose wide form is
    the table (``style.FIT_WIDE``): the shell's layout pass measures it and
    marks it narrow (`style.NARROW_ATTR`). A row that spans the columns (an
    unreadable file, an entry not listed) still spans them."""
    from src.webui.style import FIT, FIT_WIDE

    listing = _listing(root, monkeypatch)
    research = ml.PRESETS["research"]
    view = {"keys": None}
    tree = ml.tree_view(listing, None, research, show_older=True,
                        fold={ml.run_node(ml.item_run_key(i)): True for i in listing["items"]})
    html = ml._tree_html(listing, None, research, view, tree)
    assert f'class="shep-tbl-wrap shep-mtbl-wrap {FIT}"' in html
    assert f'class="shep-tbl shep-mtbl shep-mtree {FIT_WIDE}"' in html
    heads = re.findall(r'<th scope="col"( class="([^"]*)")?>([^<]+)</th>', html)
    marked = {name: "shep-col-opt" in (classes or "") for _a, classes, name in heads}
    assert marked == {"Model": False, "Task": False, "Operation": False, "Epochs": True,
                      "Files": True, "Fingerprint": True}, heads
    assert ml.OPTIONAL_COLUMNS == ("Epochs", "Files", "Fingerprint")
    for row in re.findall(r"<tr class=\"shep-tree-(?:run|file)[^>]*>(.*?)</tr>", html):
        cells = re.findall(r"<td([^>]*)>", row)
        if len(cells) == len(ml.TREE_COLUMNS):
            assert ["shep-col-opt" in c for c in cells] == [False, False, False, True, True, True], row
        else:                                     # a row spanning the columns after Model
            assert len(cells) == 2 and f'colspan="{len(ml.TREE_COLUMNS) - 1}"' in cells[1], row


def test_the_lists_empty_state_says_each_cause_once_in_the_flow(monkeypatch, tmp_path):
    """The skill's §9 and the sweep's first use: the list with no workspaces
    folder set drew the folder's whole problem (296 characters, its variable in
    the sentence) as a bare reason; it is now the folder's one notice
    (`renderers.notice_block`: its state, the way to Settings › Data
    locations, the rest under Details ›), which the listing carries
    (``notice``, from `workspaces.read_workspaces`). An empty workspaces folder
    says there is no workspace yet and the next step; a workspace with no
    checkpoint says so. Each is in the flow (``.shep-empty``), never a bare
    reason, and names no variable in its words."""
    research = ml.PRESETS["research"]
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
    first = ml.list_models(None, operator_request(monkeypatch))
    assert first["notice"]["key"] == "workspaces_root" and first["workspace"] is None
    html = ml.list_html(first, None, research)
    assert 'data-notice="workspaces_root"' in html and 'data-shep-go="settings"' in html
    assert "SHEPHERD_WORKSPACES_ROOT" not in _visible(html).split("Details")[0]
    assert "shep-reason" not in html
    empty_root = tmp_path / "workspaces"
    empty_root.mkdir()
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(empty_root))
    empty = ml.list_models(None, operator_request(monkeypatch))
    assert empty["notice"] is None and empty["workspaces"] == []
    said = ml.list_html(empty, None, research)
    assert said.startswith('<p class="shep-empty">') and re.sub(
        r"<[^>]+>", "", said[:said.index("</p>")]) == ml.NO_WORKSPACE, said
    (empty_root / "demo").mkdir()
    none_listed = {**empty, "workspace": "demo", "workspaces": [{"name": "demo"}]}
    assert ml.list_html(none_listed, None, research).startswith(
        f'<p class="shep-empty">{ml.NO_CHECKPOINT}</p>')


def test_load_says_why_it_is_off_with_no_model_chosen():
    """The sweep's L7 (SW-LK6; the skill's §9: a refusal stays visible next
    to what it disables): "Load this model" stood disabled with nothing said
    at first use, its list empty for want of a workspaces folder, and with
    nothing chosen. With the list's notice and no item, Load says its
    relation to that notice (the notice is the list's, said once; a relation
    is no repeat); with no model chosen, that a model is to be chosen; both in
    the shared reason form, led by the neutral mark."""
    from src.webui.components import renderers as r
    from src.webui.components import workspaces as w

    notice = w.notice_view(w.NOTICES[w.ENV_WORKSPACES_ROOT])
    first_use = ml.load_reason_html(None, {"notice": notice, "items": []})
    assert f'data-notice-rel="{notice["key"]}"' in first_use and 'class="shep-reason' in first_use
    assert r.REASON_PHRASES["workspaces_root"] in first_use and "disabled" not in first_use
    assert notice["summary"] not in first_use                       # the notice is not said again
    nothing = ml.load_reason_html(None, {"items": [{"key": "x"}]})
    assert ml.CHOOSE_A_MODEL == r.need_words("choose a model in the list first")
    assert ml.CHOOSE_A_MODEL in nothing
    assert 'class="shep-reason' in nothing and "data-notice-rel" not in nothing
    # Named by its Load, as each cause is (`control`): checkpoint B's empty walk read a dimmed
    # Load on Models and in the Diagnosis drawer described by nothing (fails before).
    for listing in ({"items": [{"key": "x"}]}, {"items": []}):
        assert 'data-for="m-load"' in ml.load_reason_html(None, listing, control="m-load"), listing
    # A page's control no model chosen dims too (Models' Export): that cause said once after
    # both, naming both, Load's own line empty (checkpoint B's page walks: Export described by
    # nothing, at first use, empty and configured); a refused listing's line stays Load's.
    research = ml.PRESETS["research"]
    drawn = ml.list_drawing({"items": [{"key": "x"}]}, None, research, load_id="m-load",
                            shared_with="m-export")
    assert drawn.reason == "" and 'data-for="m-load m-export"' in drawn.shared
    assert ml.CHOOSE_A_MODEL in drawn.shared
    alone = ml.list_drawing({"items": [{"key": "x"}]}, None, research, load_id="m-load")
    assert alone.shared == "" and 'data-for="m-load"' in alone.reason
    refused = ml.list_drawing({"refused": True, "items": []}, None, research, load_id="m-load",
                              shared_with="m-export")
    assert refused.shared == "" and refused.reason


def test_the_empty_folders_next_step_keeps_its_gui_place_one_unit():
    """LR3b, DR-12 (the design review of LR2, 1850 x 960): the empty list's next step broke its
    GUI place, "(Research" / "› Datasets).". The place and the stop after it are one unit given
    by its role (`renderers.Unit`): a line breaks before the place, never inside it."""
    html = ml._no_items_html({"status_read": True, "workspace": None, "workspaces": []}, None, None)
    unit = re.search(r'<span class="shep-unit">([^<]*)</span>', html)
    assert unit and unit.group(1) == html_lib.escape(ml.NO_WORKSPACE_PLACE + "."), html
    assert re.sub(r"<[^>]+>", "", html) == html_lib.escape(ml.NO_WORKSPACE)
