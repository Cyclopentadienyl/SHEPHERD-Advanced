"""
Models and the packages (lane P5-M): the export aside, the grey lineage, the measured marks
==========================================================================================
`docs/working/packages/SPEC.md` E.6, E.7, I.4 to I.6 and I.12, as built in
`src/webui/components/model_export.py`, `model_list.py`, `models_page.py`,
`results_segment.py` and `test_page.py`. What these pin:

- **the grey lineage** (I.4, I.6.4): the family view passes a recorded parent's
  chain on; the graph draws each generation nested, the farthest outermost and
  the lit run innermost, as a box that is no control (no button, no ``data-run``,
  no tab stop), its words escaped, part of the graph's ``data-shape``; the Parent
  row's ``recorded`` state with its ⓘ and Details › rows; the Family row of a
  root not here; the review Q5-R4 regression closed (a recorded parent is said,
  never shown as unremarkable);
- **where a result was measured** (I.5), by the one builder on every surface:
  Models › Results' State cell, Compare's Measured field, the Test page's
  Measured row (none when here), each record's block (the operator's group and
  the read-only route's ``where_measured``), the counts the list and the
  Diagnosis card say, and the usage history's ``imported`` entry;
- **the export** (E.6, E.7, I.6.1, I.12): the foot's causes, the aside's place
  (`settle`), its form from the service's one plan and one check, its job's
  states, Cancel's job id, the slow poll, D8 first in every handler, and the page
  foot's bar of groups and the aside rule;
- **in a browser**: every state at the owner's window and the display floor
  (and 960 x 1080 for the aside and the grey tree), the shared walk's layout and
  UI rules at zero, the grey nodes no tab stop.

Module: tests/unit/test_webui_models_export.py
"""
from __future__ import annotations

import html as html_lib
import inspect
import json
import os
import re
import shutil
from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")

from src.webui.components import model_export as me  # noqa: E402
from src.webui.components import model_list as ml  # noqa: E402
from src.webui.components import models_page as mp  # noqa: E402
from src.webui.components import package_panel as pp  # noqa: E402
from src.webui.components import renderers as r  # noqa: E402

EVIL = "<img src=x onerror=1>"
BASE_RUN = "20261128-101500_base_ab12cd"
FT1_RUN = "20261129-091000_disease_cd34ef"
FT2_RUN = "20261130-142000_disease-tuned_ef56ab"
FP = "f" * 64


def _text(markup: str) -> str:
    """The words a reader sees: a name's own pieces and inline marks joined as drawn."""
    inline = re.sub(r"</?(?:span|wbr|b|code)\b[^>]*>", "", markup)
    return " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", inline)).split())


def _gen(run, sha, *, parent=None, task=None, carried=False, package="demo-disease-20261202",
         files=2, dataset=FP):
    return {"layout": "gatv2", "run": run, "task": task,
            "stage": "base" if parent is None else "finetune",
            "operation": "new" if parent is None else "finetune", "family_id": BASE_RUN,
            "dataset_fingerprint": dataset, "parent_run": parent[0] if parent else None,
            "parent_sha256": parent[1] if parent else None, "files": files,
            "checkpoints": [{"file": "last.pt", "sha256": sha}], "carried": carried,
            "package": package, "imported_at": "2026-12-02T08:10:00Z"}


#: The grey chain of the lit disease-tuned run, nearest first, as the family view gives it.
LINEAGE = [_gen(FT1_RUN, "4" * 64, parent=(BASE_RUN, "3" * 64), task="disease"),
           _gen(BASE_RUN, "3" * 64, files=3)]
ITEM = {"workspace": "lab-a", "architecture": "gatv2", "run": FT2_RUN, "filename": "last.pt",
        "sha256": "a" * 64, "record": "model", "learning_stage": "finetune", "task": "disease",
        "operation": "finetune", "family_id": BASE_RUN, "parent_sha256": "4" * 64,
        "parent_run": FT1_RUN, "dataset_fingerprint": FP, "trained_on_this_dataset": True,
        "encoder": "gatv2", "problem": None}
ROW = {"key": "gatv2/" + FT2_RUN + "/last.pt", "group": "family", "family_id": BASE_RUN,
       "depth": 0, "parent": None, "parent_state": "recorded", "parent_workspace": None,
       "parent_problem": None, "context": False, "lineage": LINEAGE}


# =============================================================================
# The grey lineage (I.4, I.6.4)
# =============================================================================
def test_a_grey_generation_leads_with_its_state_and_is_no_control():
    """"○ Not on this server", the run words with the date and time one unit, the task
    words; no button, no data-run, no tab stop; its own look (``shep-fam-gone``)."""
    node = ml.grey_node_html(LINEAGE[1])
    lines = re.findall(r'<span class="shep-fam-ln[^"]*">(.*?)</span>'
                       r'(?=<span class="shep-fam-ln|</div>)', node)
    assert [_text(line) for line in lines] == [
        "○ Not on this server", "base · GATv2 2026-11-28 10:15", "Base model"]
    assert 'class="shep-fam-node shep-fam-gone"' in node
    # The date and its time one unit, two pieces that never break inside (LR-D1, LR2a).
    assert ('<span class="shep-unit"><span class="shep-nowrap">2026-11-28</span> '
            '<span class="shep-nowrap">10:15</span></span>') in node
    for absent in ("<button", "data-run", "tabindex", "shep-fam-body", "shep-fam-bound"):
        assert absent not in node
    assert "Disease model" in _text(ml.grey_node_html(LINEAGE[0]))
    assert "Task not recorded" in _text(ml.grey_node_html({**LINEAGE[0], "task": None}))


def test_a_grey_generations_words_from_the_record_are_literal_text():
    node = ml.grey_node_html({**LINEAGE[1], "run": EVIL, "task": EVIL, "stage": EVIL})
    assert "<img" not in node and "&lt;img src=x onerror=1&gt;" in node


def _listing():
    items = [dict(ITEM)]
    return {"workspace": "lab-a", "items": items, "workspaces": [], "family": {
        name: [dict(ROW)] for name in ml.FAMILY_FILTERS}}


def test_the_listings_family_view_passes_each_rows_grey_chain_on(monkeypatch):
    """`model_list.family_views` carries `FamilyRow.lineage` as plain data (I.4)."""
    from types import SimpleNamespace

    from src.api.services import server_lists

    item = SimpleNamespace(**{"workspace": "lab-a", "architecture": "gatv2", "run": FT2_RUN,
                              "filename": "last.pt"})
    row = server_lists.FamilyRow(item=item, group="family", family_id=BASE_RUN,
                                 parent_state="recorded", lineage=tuple(LINEAGE))
    monkeypatch.setattr(server_lists, "list_family",
                        lambda *a, **k: SimpleNamespace(items=(row,)))
    monkeypatch.setattr(ml, "asdict", lambda value: vars(value))
    views = ml.family_views("lab-a", (), None)
    assert views["all"][0]["parent_state"] == "recorded"
    assert views["all"][0]["lineage"] == LINEAGE


def test_the_family_view_carries_a_recorded_parents_chain_to_the_graph():
    view = mp.family_view(_listing(), "all")
    bound = view["bounds"]["gatv2/" + FT2_RUN]
    assert bound["state"] == "recorded" and bound["lineage"] == LINEAGE


def _graph(listing, selected=None):
    view = mp.shape(listing, {"readonly": False}, {"order": mp.BY_FAMILY, "task": "all"})
    return ml.list_html(listing, selected, ml.PRESETS["research"], view=view)


def test_the_graph_nests_the_grey_generations_farthest_outermost_around_the_lit_run():
    html = _graph(_listing())
    grey = [m.start() for m in re.finditer("shep-fam-node shep-fam-gone\"", html)]
    # Each generation's run words as the shared builder draws them (`renderers.run_words_html`:
    # its separator the shared `SEP`, lane P5-D), not as plain " · " text.
    base_words = r.run_words_html("gatv2", BASE_RUN)
    ft1_words = r.run_words_html("gatv2", FT1_RUN)
    base, ft1, lit = (html.index(base_words), html.index(ft1_words),
                      html.index('data-run="gatv2/' + FT2_RUN))
    assert len(grey) == 2 and base < ft1 < lit
    # The lit run is inside the nearest generation's children, which is inside the base's.
    assert re.search(r'shep-fam-gli">.*?' + re.escape(base_words)
                     + r'.*?<ul class="shep-fam-kids">'
                     r'<li class="shep-fam-li shep-fam-gli">.*?' + re.escape(ft1_words) + r'.*?'
                     r'<ul class="shep-fam-kids"><li class="shep-fam-li" '
                     r'data-run="gatv2/' + FT2_RUN, html, re.S)
    assert "Parent unavailable" not in html
    assert html.count("<button") == html.count("shep-fam-body") + html.count("shep-fam-tog") \
        + html.count("shep-fam-show")


def test_the_grey_generations_are_part_of_what_the_graph_is_drawn_from():
    """I.12 item 19: another recorded chain draws another ``data-shape``, so the graph's
    orientation is decided again with the grey generations counted."""
    one = re.search(r'data-shape="(\w+)"', _graph(_listing())).group(1)
    listing = _listing()
    for rows in listing["family"].values():
        rows[0]["lineage"] = LINEAGE[:1]
    two = re.search(r'data-shape="(\w+)"', _graph(listing)).group(1)
    assert one != two


def test_the_parent_row_says_a_recorded_parent_with_its_record_one_details_away():
    """I.6.4, I.12 items 32 and 33: the state and the run words, the ⓘ ``models-not-here``,
    then Task, Dataset, Files, Checked here, Earlier and Recorded by."""
    html = mp.parent_html(ITEM, ROW)
    assert _text(html).startswith("○ Not on this server: disease · GATv2 2026-11-29 09:10")
    assert 'data-help="models-not-here"' in html and "Details ›" in html
    rows = dict(re.findall(r'<dt class="shep-k">(.*?)</dt><dd class="shep-v">(.*?)</dd>', html))
    assert list(rows) == ["Task", "Dataset", "Files", "Checked here", "Earlier", "Recorded by"]
    assert _text(rows["Task"]) == "Disease model"
    assert _text(rows["Dataset"]) == "Same as this workspace's"
    assert _text(rows["Files"]).startswith("2 saved files 444444444444")
    assert _text(rows["Checked here"]) == "○ Not checked: as the package recorded it"
    assert _text(rows["Earlier"]).startswith("base · GATv2 2026-11-28 10:15 333333333333")
    assert _text(rows["Recorded by"]) == ("package demo-disease-20261202, imported "
                                          "2026-12-02 08:10 UTC")
    assert "parent unavailable" not in _text(html)


def test_a_carried_generation_was_checked_here_and_another_dataset_is_named():
    lineage = [{**LINEAGE[0], "carried": True, "dataset_fingerprint": "e" * 64}]
    html = mp.parent_html(ITEM, {**ROW, "lineage": lineage})
    rows = dict(re.findall(r'<dt class="shep-k">(.*?)</dt><dd class="shep-v">(.*?)</dd>', html))
    assert _text(rows["Checked here"]) == "● When it was imported"
    assert "eeeeeeeeeeee" in rows["Dataset"] and "Earlier" not in rows


def test_the_parent_rows_record_values_are_literal_text():
    lineage = [{**LINEAGE[0], "package": EVIL, "run": EVIL}]
    html = mp.parent_html(ITEM, {**ROW, "lineage": lineage})
    assert "<img" not in html and "onerror" in html


def test_the_family_row_marks_a_root_not_on_this_server():
    assert _text(mp.family_html(ITEM, ROW)) == "○ Not on this server: run base · 2026-11-28 10:15"
    listed = {**ROW, "parent_state": "listed", "lineage": []}
    assert _text(mp.family_html(ITEM, listed)) == "run base · 2026-11-28 10:15"


def test_a_recorded_root_that_is_the_parent_is_said_by_its_relation_once():
    """Review UX-11 (the skill's §1.2, each fact once): the Parent row marks the recorded
    parent "Not on this server"; where that parent is the family's root, the Family row says
    its relation, as where the parent is here, never a second mark naming the same run."""
    child = {**ITEM, "parent_run": BASE_RUN, "parent_sha256": "4" * 64}
    said = mp.family_html(child, ROW)
    assert _text(said) == mp.PARENT_FAMILY and pp.NOT_HERE not in _text(said)
    assert "shep-st-" not in said


def test_review_q5_r4_a_recorded_parent_is_said_on_the_detail_never_left_unremarked():
    """The interim regression (SPEC Deviations, Q5-R4): the Parent row and the graph say the
    recorded state where a4f7ef9 said "parent unavailable" and Q5 said nothing."""
    html = mp.identity_html(ITEM, ROW)
    assert "Not on this server: disease · GATv2" in _text(html)
    assert "Not on this server: run base" in _text(html)


# =============================================================================
# Where a result was measured (I.5)
# =============================================================================
ELSEWHERE = {"where": "another_server", "package": "demo-disease-20261202",
             "imported_at": "2026-12-02T08:10:00Z"}
UNVERIFIED = {"where": "cannot_be_verified", "package": None, "imported_at": None}
HERE = {"where": "here", "package": None, "imported_at": None}
#: A results row's two fields (`results._result`, SPEC I.5): the word, and the import apart.
ROW_ELSEWHERE = {"measured": "another_server",
                 "imported": {"package": "demo-disease-20261202",
                              "imported_at": "2026-12-02T08:10:00Z", "revision": "abc123"}}
ROW_UNVERIFIED = {"measured": "cannot_be_verified", "imported": None}
ROW_HERE = {"measured": "here", "imported": None}


def test_results_result_cell_says_where_measured_by_the_one_builder():
    """Review UX-6: where a result was measured is said under its name, in the first column
    (always in view), never in State (cut at the wrap's edge in By family's narrower column);
    the name and the mark are each escaped."""
    from src.api.services import results as service
    from src.webui.components import results_segment as rs

    row = {"report": service.REPORT_KEPT, "registered": "registered", "group": {}}
    name = "2026-12-02 08:10:00 UTC · 3b2c7aea27be"
    for found in (ROW_ELSEWHERE, ROW_UNVERIFIED, ROW_HERE, {}):
        assert "Measured" not in _text(rs._state_cell({**row, **found}))
        assert "shep-measured" not in rs._state_cell({**row, **found})
    cell = rs._result_cell({**row, **ROW_ELSEWHERE}, name)
    assert cell.startswith(rs._name_html(name)) and "shep-measured" in cell
    assert _text(cell) == f"{name} Measured on another server"
    assert _text(rs._result_cell({**row, **ROW_UNVERIFIED}, name)).endswith(
        "Where measured: cannot be verified")
    assert _text(rs._result_cell(row, name)).endswith("Where measured: cannot be verified")
    assert rs._result_cell({**row, **ROW_HERE}, name) == rs._name_html(name)
    hostile = rs._result_cell({**row, **ROW_ELSEWHERE}, f"run <img src=x> · {name}")
    assert "<img" not in hostile and "&lt;img" in hostile
    table = rs.protocol_table_html("disease", [{**row, **ROW_ELSEWHERE, "metrics": []}],
                                   names=[name])
    assert re.search(r'<td class="shep-rs-name">[^<]*(?:<span[^>]*>[^<]*</span>\s*)+'
                     r'<p class="shep-measured">', table)
    assert rs.measured_of_row(ROW_ELSEWHERE) == ELSEWHERE
    assert rs.measured_of_row({}) == {"where": None, "package": None, "imported_at": None}


def test_results_rows_the_service_reads_say_where_each_was_measured(idle):
    """The service's own rows (``measured`` a word, ``imported`` apart), not a hand-made
    shape: lab-a's imported result reads "Measured on another server" (its package is
    Compare's and the Test page's fact), demo's results nothing. Fails while the cell read
    ``measured`` as the builder's mapping (every row then "cannot be verified")."""
    from src.api.services import results as service
    from src.webui.components import results_segment as rs
    from tests.fixtures.models_states import PACKAGE

    rows = service.query(service.deployment_sources(os.environ))
    measured = {(row.get("measured"), (row.get("imported") or {}).get("package")) for row in rows}
    assert ("another_server", PACKAGE) in measured and ("here", None) in measured
    for row in rows:
        cell = _text(rs._result_cell(row, "r"))
        if row.get("measured") == "another_server":
            assert cell.endswith("Measured on another server") and PACKAGE not in cell, cell
            fields = {f.label: f.value for f in rs._fields(row)}
            assert f"On another server: package {PACKAGE}, imported " in _text(
                fields["Measured"])
        else:
            assert "Measured" not in cell and "cannot be verified" not in cell, cell
        assert "Measured" not in _text(rs._state_cell(row))


def test_compare_has_one_measured_field_after_registration():
    from src.webui.components import results_segment as rs

    fields = [(f.label, f.value) for f in rs._fields(ROW_ELSEWHERE)]
    labels = [label for label, _value in fields]
    assert labels[labels.index("Registration") + 1] == "Measured"
    value = dict(fields)["Measured"]
    assert _text(value) == ("On another server: package demo-disease-20261202, imported "
                            "2026-12-02 08:10 UTC")
    assert rs._cell_html(value, None, full=False, drawn=True) == f"<td>{value}</td>"
    here = {f.label: f.value for f in rs._fields(ROW_HERE)}
    assert _text(here["Measured"]) == "On this server"


def test_the_test_pages_result_names_where_it_was_measured_unless_here():
    from src.webui.components import test_page as tp

    record = {"checkpoint_digest": "a" * 64}
    view = {"cohort": {"version_manifest_sha256": "b" * 64, "kind": "supplied", "role": "test",
                       "label": "demo-cohort"}}
    def rows(measured):
        import unittest.mock as mock

        with mock.patch.object(tp, "result_dataset_html", lambda *a: "d"):
            return dict(tp.result_identity_rows(record, view, None, {}, [], measured=measured))

    assert "Measured" not in rows(HERE)
    assert _text(rows(ELSEWHERE)["Measured"]).startswith("On another server: package demo")
    assert _text(rows(None)["Measured"]) == "○ Cannot be verified"


def test_a_records_block_says_where_measured_for_the_operator_and_the_read_only_view():
    view = {"run_id": "20261202T081200Z-aaaaaaaaaaaa-00000001", "cohort": {"label": "c"}}
    group = {"measured": {view["run_id"]: ELSEWHERE}}
    assert _text(mp.measured_of_view(view, group)["where"]) == "another_server"
    assert mp.measured_of_view(view, {"measured": {}})["where"] == "cannot_be_verified"
    # A record's run whose group was not read is never said to be measured here.
    assert mp.measured_of_view(view, None)["where"] == "cannot_be_verified"
    assert mp.measured_of_view({"run_id": None}, None)["where"] == "here"
    assert mp.measured_of_view({**view, "where_measured": HERE}, group)["where"] == "here"
    line = r.measured_html(mp.measured_of_view(view, group), package=True)
    assert _text(line) == "Measured on another server · package demo-disease-20261202"


def test_the_list_counts_results_measured_elsewhere_and_unverifiable_apart(monkeypatch):
    from src.evaluation import sidecar

    monkeypatch.setattr(sidecar, "record_key", lambda record: (record["run_id"],))
    ledgers = {"a": {"state": "records", "records": [
        {"run_id": "r1"}, {"run_id": "r2"}, {"run_id": "r3"}]}}
    contest = {mp.key_text(("r1",)): {"state": "uncontested", "measured": {"r1": ELSEWHERE}},
               mp.key_text(("r2",)): {"state": "uncontested", "measured": {"r2": HERE}},
               mp.key_text(("r3",)): {"state": "uncontested", "measured": {}}}
    found = ml.recorded_tests(ledgers, contest)["a"]
    assert (found.imported, found.where_unknown) == (1, 1)
    assert r.recorded_tests_text(found) == (
        "Recorded results: 3 · 1 measured on another server, where 1 was measured cannot be "
        "verified")


def test_the_usage_history_names_an_import():
    row = mp.usage_entry_html({"kind": "imported", "at": "2026-12-02T08:10:00Z",
                               "version": "demo-cohort", "run_id": "r1", "package": EVIL})
    assert "Imported" in _text(row) and "run r1" in _text(row) and "<img" not in row


def test_a_package_is_named_as_one_unit_closed_by_what_follows_it():
    """Codex's recheck of 36c4f4d, item 2, the markup: "package" and its name are one unit
    (``shep-unit``, `renderers.package_html`), the name a unit of its own inside it (the review
    of 0b1ce7c, RV-6: a line breaks after "package" first), escaped. **No line led by
    punctuation, date and time together where they fit** (BACKLOG 99, LR2a): the comma after
    the name closes the name's unit through the one closing every unit has
    (`renderers.closed_html`; ``after`` retired), never by a caller's own argument; the import's
    date and time are one unit that parts only between them (`renderers.bound_html`). The
    record's line, the row's value and the Parent row's Recorded by all draw it so."""
    from tests.fixtures.text_units import led_after_unit

    unit = r.package_html("demo-disease-20261202")
    assert isinstance(unit, r.Unit) and "after" not in inspect.signature(r.package_html).parameters
    assert unit.startswith('<span class="shep-unit">package <span class="shep-unit">'
                           '<span class="shep-brk">'), unit
    assert unit.endswith("</span></span></span>") and _text(unit) == "package demo-disease-20261202"
    closed = r.closed_html(unit, ", imported")
    assert closed.endswith(",</span></span> imported") and led_after_unit(closed) == [], closed
    assert "<img" not in r.closed_html(r.package_html(EVIL), EVIL)
    line = r.measured_html(ELSEWHERE, package=True)
    assert line.count('class="shep-unit"') == 2
    assert _text(line) == "Measured on another server · package demo-disease-20261202"
    dated = ('<span class="shep-unit"><span class="shep-nowrap">2026-12-02</span> '
             '<span class="shep-nowrap">08:10 UTC</span></span>')
    row = r.measured_html(ELSEWHERE, row=True)
    assert '<span class="shep-unit">package ' in row and "</span>,</span></span> imported" in row, \
        row
    assert row.endswith(f"imported {dated}") and led_after_unit(row) == [], row
    assert _text(row) == ("On another server: package demo-disease-20261202, imported "
                          "2026-12-02 08:10 UTC")
    recorded = mp.parent_html(ITEM, ROW)
    assert '<span class="shep-unit">package ' in recorded
    assert "</span>,</span></span> imported" in recorded and f"imported {dated}" in recorded
    assert led_after_unit(recorded) == [], recorded
    # The markup before LR2a, the comma after the name's unit, is what the check finds.
    assert led_after_unit(unit + ", imported") == [", imported"]


#: **Where a result was measured, read whole in any box** (Codex's recheck of 36c4f4d, item 2):
#: each box of the page holds one drawing of a renderer's user, with the words it must read
#: (``data-text``) and the fact a line never parts where it fits (``data-unit``: "package" and its
#: name). For each condition (a font the page is drawn in, a zoom), each box is swept from narrow
#: to wide; a box whose block is narrower than a piece it may never break (a ``shep-nowrap`` span
#: with the separator its no-break space glues to it, a name's own piece) is out of any
#: renderer's reach and is not judged. Judged: the words read in full; nothing drawn past the
#: box's edges nor over the line under it; no line starting with a comma, a stop or a colon; the
#: unit (with the comma that closes it) on one line wherever it fits a line of its block, and,
#: wider than that, broken only after "package" or before its name's own separators. Relative to
#: what is drawn, never a line count.
_PACKAGE_UNIT_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const [url, conditions] = [process.argv[2], JSON.parse(process.argv[3])];
  const browser = await chromium.launch();
  const out = [];
  for (const c of conditions) {
    const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: c.zoom });
    await page.goto(url);
    await page.evaluate((font) => { document.documentElement.dataset.font = font; }, c.font);
    await page.evaluate(() => document.fonts.ready);
    const found = await page.evaluate(() => {
      const problems = [];
      let judged = 0;
      const natural = (el, text) => {
        const m = document.createElement('span');
        m.textContent = text;
        m.style.cssText = 'position: absolute; visibility: hidden; white-space: nowrap';
        el.appendChild(m);
        const w = m.getBoundingClientRect().width;
        m.remove();
        return w;
      };
      const block = (el) => {
        for (let a = el; a; a = a.parentElement) {
          const d = getComputedStyle(a).display;
          if (!d.startsWith('inline') && d !== 'contents') { return a; }
        }
        return null;
      };
      const roomOf = (el) => {
        const h = block(el), hs = getComputedStyle(h);
        return h.clientWidth - parseFloat(hs.paddingLeft) - parseFloat(hs.paddingRight);
      };
      const chars = (el) => {
        const cs = [], wk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
        for (let n = wk.nextNode(); n; n = wk.nextNode()) {
          for (let i = 0; i < n.data.length; i++) {
            const rg = document.createRange(); rg.setStart(n, i); rg.setEnd(n, i + 1);
            cs.push({ c: n.data[i], el: n.parentElement, n, i,
                      r: [...rg.getClientRects()].find((q) => q.width > 0.1) || null });
          }
        }
        return cs;
      };
      const fonts = new Set(), seenBoxes = new Set();
      for (let w = 200; w <= 640; w += 4) {
        for (const box of document.querySelectorAll('.box')) {
          box.style.width = w + 'px';
          // A box whose block is narrower than a piece it may never break is not judged: a
          // nowrap span (with the separator its no-break space glues to it), a name's piece.
          const glued = (s) => s.textContent + (s.nextSibling && s.nextSibling.nodeType === 1
            && s.nextSibling.classList.contains('shep-sep') ? s.nextSibling.textContent.trimEnd() : '');
          if ([...box.querySelectorAll('.shep-nowrap, .shep-brk > span')]
            .some((s) => natural(s.parentElement, glued(s)) > roomOf(s) + 0.5)) { continue; }
          judged += 1;
          seenBoxes.add(box.id);
          const at = `${box.id} at ${w} px`;
          const said = box.innerText.replace(/\s+/g, ' ').trim();
          if (said !== box.dataset.text) { problems.push(`${at}: reads "${said}"`); }
          const cs = chars(box), b = box.getBoundingClientRect();
          let line = -1, bottom = -Infinity;
          for (const ch of cs) {
            if (!ch.r || /\s/.test(ch.c)) { continue; }
            fonts.add(getComputedStyle(ch.el).fontFamily.split(',')[0]);
            if (ch.r.top > bottom - ch.r.height / 2) {
              line += 1; bottom = ch.r.bottom;
              if (line > 0 && ',.;:)'.includes(ch.c)) { problems.push(`${at}: a line starts with "${ch.c}"`); }
            } else { bottom = Math.max(bottom, ch.r.bottom); }
            ch.line = line;
            if (ch.r.left < b.left - 0.5 || ch.r.right > b.right + 0.5 || ch.r.bottom > b.bottom + 0.5) {
              problems.push(`${at}: "${ch.c}" is drawn past the box`);
              break;
            }
          }
          const next = box.nextElementSibling;
          if (next && b.bottom > next.getBoundingClientRect().top + 0.5) {
            problems.push(`${at}: lies over the line under it`);
          }
          const unit = box.dataset.unit;
          if (!unit) { continue; }
          const start = cs.map((ch) => ch.c).join('').replace(/ /g, ' ').indexOf(unit);
          if (start < 0) { problems.push(`${at}: "${unit}" is not drawn`); continue; }
          const part = cs.slice(start, start + unit.length);
          // Its width on one line: its own nodes, as drawn, cloned into a line that never breaks
          // (its pieces shaped apart, as on the page).
          const room = roomOf(part[0].el), last = part[part.length - 1];
          const span = document.createRange();
          span.setStart(part[0].n, part[0].i); span.setEnd(last.n, last.i + 1);
          const line1 = document.createElement('span');
          line1.style.cssText = 'position: absolute; visibility: hidden; white-space: nowrap';
          line1.appendChild(span.cloneContents());
          block(part[0].el).appendChild(line1);
          const width = line1.getBoundingClientRect().width;
          line1.remove();
          const inked = part.map((ch, k) => [ch, k]).filter(([ch]) => ch.r && !/\s/.test(ch.c));
          // The unit's own lines, read from its own characters only: a key beside it in a summary
          // list (its ``dt``) spans the value's lines, so the box's lines may hold two of them.
          let ln = -1, low = -Infinity;
          for (const [ch] of inked) {
            if (ch.r.top > low - ch.r.height / 2) { ln += 1; low = ch.r.bottom; }
            else { low = Math.max(low, ch.r.bottom); }
            ch.line = ln;
          }
          if (new Set(inked.map(([ch]) => ch.line)).size < 2) { continue; }
          if (width <= room - 1) {
            problems.push(`${at}: "${unit}" over two lines though it fits a line (${Math.round(width)} of ${Math.round(room)} px)`);
            continue;
          }
          const name = unit.indexOf(' ') + 1;
          for (let i = 1; i < inked.length; i++) {
            const [ch, k] = inked[i];
            if (ch.line !== inked[i - 1][0].line && k !== name && !'/._-'.includes(ch.c)) {
              problems.push(`${at}: "${unit}" breaks before "${unit.slice(k, k + 8)}"`);
            }
          }
          // Wider than its block, the line breaks after "package" first: the name (with what
          // closes it) on one line wherever it fits one (the review of 0b1ce7c, RV-6).
          const own = document.createRange();
          own.setStart(part[name].n, part[name].i); own.setEnd(last.n, last.i + 1);
          const line2 = document.createElement('span');
          line2.style.cssText = 'position: absolute; visibility: hidden; white-space: nowrap';
          line2.appendChild(own.cloneContents());
          block(part[0].el).appendChild(line2);
          const named = line2.getBoundingClientRect().width;
          line2.remove();
          const lines = new Set(inked.filter(([, k]) => k >= name).map(([ch]) => ch.line));
          if (named <= room - 1 && lines.size > 1) {
            problems.push(`${at}: "${unit}" breaks inside its name though the name fits a line `
                          + `(${Math.round(named)} of ${Math.round(room)} px)`);
          }
        }
      }
      return { problems, judged, fonts: [...fonts], boxes: [...seenBoxes] };
    });
    out.push({ ...c, ...found });
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_where_a_result_was_measured_reads_whole_in_any_box_type_and_zoom_in_a_browser(tmp_path):
    """Codex's recheck of 36c4f4d, item 2: under wider type than this host's (Codex's host, and
    here with the letters spaced 0.02em), Models' grey views drew "package demo" /
    "-disease-20261202" though "package demo-disease-20261202" fit a line of its own. Every
    direct user of the one builder (`renderers.measured_html`: Models' records block, the Test
    page's Measured row and Compare's Measured field; Results' Result cell; and the Parent row's
    Recorded by, `renderers.package_html`), with a short package name and one longer than the
    boxes, under the shell's style sheet, in IBM Plex Sans as served and in DejaVu Sans (the
    fallback a host without Plex draws), each at 100 % and 125 % zoom, from 200 to 640 px wide:
    every box reads its words in full, nothing is drawn past it or over the line under it, and
    "package <name>" is one line wherever it fits one, else broken after "package" first (the
    name on one line wherever it fits one) and before its name's own separators only where the
    name is wider than its line. The markup of 36c4f4d (the word and the name not one unit)
    fails the same judgement under each font and zoom, and so does 0b1ce7c's (one unit, the
    name not a unit of its own: "package demo" / "-disease-20261202," in a narrow Recorded by,
    the review of 0b1ce7c, RV-6).

    The review of 0b1ce7c (RV-C3): the Test page's Measured row and Compare's Measured field
    are drawn in their own containers' markup and style sheets, not in a bare box: the row in
    the Test page's identity summary list (``shep-test-ident-rows`` under
    ``#shep-test-result-body``, `test_page.PAGE_CSS`), and the field in a Compare cell
    (`results_segment._cell_html` in ``.shep-rs-cmp``, `models_page.PAGE_CSS`: its cells'
    ``overflow-wrap: break-word``), as are Models' records line and Recorded by. Neither real
    page is walked with such a result here: no fixture draws one there (Compare's field and
    column widths, and its roomy pass, are the real page's)."""
    from src import webui
    from src.webui.components import results_segment as rs
    from src.webui.components import test_page as tp
    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    fonts = Path(webui.__file__).parent / "static" / "fonts"
    faces = "".join(
        f"@font-face {{ font-family: 'IBM Plex Sans'; font-weight: {weight}; "
        f"src: url('{(fonts / f'ibm-plex-sans-{weight}.woff2').as_uri()}') format('woff2'); }}"
        for weight in (400, 600))
    # The dashboard's own face rule (`app.DASHBOARD_CSS`), and the fallback face in its place.
    type_css = (".gradio-container, .gradio-container * { font-family: 'IBM Plex Sans', system-ui,"
                " sans-serif !important; } html[data-font='dejavu'] .gradio-container, "
                "html[data-font='dejavu'] .gradio-container * { font-family: 'DejaVu Sans', "
                "sans-serif !important; } .gradio-container { font-size: 15px; } "
                ".box { margin-bottom: 8px; } .box + p { margin: 0; }")
    long_name = "lab-a-disease-finetune-of-a-much-longer-run-name-20261202"
    when = "2026-12-02 08:10 UTC"
    row = {"report": "kept", "registered": "registered", "group": {}}
    boxes, test_boxes = [], []

    def box(key, markup, text, unit="", into=boxes):
        into.append(f'<div class="box" id="{key}" data-text="{html_lib.escape(text)}" '
                    f'data-unit="{html_lib.escape(unit)}">{markup}</div><p>Next line.</p>')

    def mid(name, after=""):  # the markup of 0b1ce7c: one unit, the name not a unit of its own
        return f'<span class="shep-unit">package {r.name_pieces_html(name)}{r.e(after)}</span>'

    def old_line(name):  # the markup of 36c4f4d: the word and the name apart
        return (f'<p class="shep-measured"><span class="shep-nowrap">{r.MEASURED_ELSEWHERE}</span>'
                f'{r.SEP}package {r.name_pieces_html(name)}</p>')

    def old_row(name):
        return (f"{r.ON_ANOTHER_SERVER}: package {r.name_pieces_html(name)}, imported "
                f'<span class="shep-nowrap">{when[:-4]}</span> UTC')

    for size, name in (("short", ELSEWHERE["package"]), ("long", long_name)):
        measured = {**ELSEWHERE, "package": name}
        unit = f"package {name}"
        line_text = f"{r.MEASURED_ELSEWHERE} · {unit}"
        row_text = f"{r.ON_ANOTHER_SERVER}: {unit}, imported {when}"
        box(f"new-line-{size}", r.measured_html(measured, package=True), line_text, unit)
        # Its comma closes it (`renderers.package_html`'s ``after``): no line starts with it. The
        # row in its two pages' containers: the Test page's identity rows, a Compare cell.
        row_html = r.measured_html(measured, row=True)
        box(f"new-row-{size}", r.summary_list([("Measured", row_html)],
                                              classes="shep-test-ident-rows"),
            f"Measured {row_text}", unit + ",", into=test_boxes)
        box(f"new-cmp-{size}", '<div class="shep-tbl-wrap shep-rs-wrap"><table class="shep-tbl '
            'shep-rs-tbl shep-rs-cmp"><tbody><tr>'
            + rs._cell_html(row_html, None, full=False, drawn=True)
            + "</tr></tbody></table></div>", row_text, unit + ",")
        recorded = dict(re.findall(r'<dt class="shep-k">(.*?)</dt><dd class="shep-v">(.*?)</dd>',
                                   mp.parent_html(ITEM, {**ROW, "lineage": [
                                       {**g, "package": name} for g in LINEAGE]})))["Recorded by"]
        box(f"new-recorded-{size}", r.summary_list([("Recorded by", recorded)]),
            f"Recorded by {unit}, imported {when}", unit + ",")
        box(f"mid-recorded-{size}", r.summary_list([("Recorded by", recorded.replace(
            r.package_html(name).closed(","), mid(name, after=",")))]),
            f"Recorded by {unit}, imported {when}", unit + ",")
        box(f"new-cell-{size}", rs._result_cell(
            {**row, "measured": "another_server",
             "imported": {"package": name, "imported_at": ELSEWHERE["imported_at"]}}, name),
            f"{name} {r.MEASURED_ELSEWHERE}")
        box(f"old-line-{size}", old_line(name), line_text, unit)
        box(f"old-row-{size}", old_row(name), row_text, unit + ",")
    page = tmp_path / "measured.html"
    page.write_text(f'<!doctype html><html><head><meta charset="utf-8"><style>{faces}{SHELL_CSS}'
                    f'{mp.PAGE_CSS}{tp.PAGE_CSS}{type_css}</style></head><body>'
                    f'<div class="gradio-container"><div id="shep-page-models">{"".join(boxes)}'
                    f'</div><div id="shep-page-test"><div id="shep-test-result-body">'
                    f'{"".join(test_boxes)}</div></div></div></body></html>', encoding="utf-8")
    conditions = [{"font": font, "zoom": zoom} for font in ("plex", "dejavu") for zoom in (1, 1.25)]
    seen = run_node(_PACKAGE_UNIT_JS, tmp_path, page.as_uri(), json.dumps(conditions))
    assert [s["fonts"] for s in seen] == [['"IBM Plex Sans"']] * 2 + [['"DejaVu Sans"']] * 2, seen
    for found in seen:
        new = [p for p in found["problems"] if p.startswith("new-")]
        old = [p for p in found["problems"] if p.startswith("old-")]
        flat = [p for p in found["problems"] if p.startswith("mid-")]
        assert found["judged"] > 1000 and new == [], (found["font"], found["zoom"], new[:5])
        judged = set(found["boxes"])
        assert {f"new-{kind}-{size}" for kind in ("line", "row", "cmp", "recorded", "cell")
                for size in ("short", "long")} <= judged, judged
        # The broken variants: the markup of 36c4f4d parts the word from the name, or the name
        # itself, though "package <name>" fits a line; 0b1ce7c's breaks inside the name where
        # the name alone fits a line, under each font and zoom.
        assert any("fits a line" in p for p in old), (found["font"], found["zoom"], old[:5])
        assert any("breaks inside its name" in p for p in flat), (found["font"], found["zoom"],
                                                                 flat[:5])


#: The type the walk below draws the page in: as served, its letters spaced 0.02em wider (a host
#: whose type runs wider than this one's; Codex's drew the fact 243 of 446 px wide and the line
#: past its room, where this host's line held 435 of 446 px).
WIDER_TYPE = "<style>html body .gradio-container { letter-spacing: 0.02em; }</style>"


def test_the_grey_views_keep_the_package_fact_whole_under_wider_type_and_zoom_in_a_browser(
        tmp_path):
    """Codex's recheck of 36c4f4d, item 2, on the real page: Models' grey views (G1_grey,
    G2_parent), the record's line "Measured on another server · package demo-disease-20261202"
    brought into view, walked in wider type (`WIDER_TYPE`) at 1850 x 960 and 1280 x 720, and at
    125 % zoom of 1850 x 960 (1480 x 768 CSS px, 1.25 device pixels each): the shared walk's
    layout and UI rules find nothing (its ``chain-break`` named "package demo-disease-20261202"
    drawn over two lines though it fits a line of its own at 1280 x 720, as on Codex's host;
    36c4f4d fails here so), and the line reads its words in full. Screenshots under
    ``SHEP_SHOTS`` when set."""
    pytest.importorskip("torch")
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import (
        UI_RULES_UNFOCUSED,
        layout_problems,
        node_with_playwright,
        ui_problems,
        walk_ui,
    )
    from tests.fixtures.models_states import VIEWS, build_world, use_state
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    shots = Path(os.environ.get("SHEP_SHOTS") or tmp_path / "shots")
    shots.mkdir(parents=True, exist_ok=True)
    world = build_world(tmp_path / "world")
    mount = mount_options()
    mount = {**mount, "head": mount["head"] + WIDER_TYPE}
    # Each line's words as drawn: a separator its line breaks after is not drawn (the shell's
    # layout pass), so the words are read apart from it.
    lines = ("() => [...document.querySelectorAll('#shep-mp-detail .shep-measured')]"
             ".filter((m) => m.getClientRects().length)"
             ".map((m) => [m.textContent.replace(/\\s+/g, ' ').trim(), m.innerText])")
    seen = []
    with served(create_gradio_app(), **mount) as base:
        page = base[:-len("gradio_api")]
        for tag, state, after, steps in VIEWS:
            if tag not in ("G1_grey", "G2_parent"):
                continue
            for scale, sizes in ((1, ((1850, 960), (1280, 720))), (1.25, ((1480, 768),))):
                stops = [{"size": [w, h], "page": "models", "tag": tag, "focus": False,
                          "act": [{"top": True}, *(steps if n == 0 else ()),
                                  {"reveal": "#shep-mp-detail .shep-measured"}]}
                         for n, (w, h) in enumerate(sizes)]
                folder = tmp_path / f"{tag}-{scale}"
                folder.mkdir()
                with use_state(state, world, after):
                    seen += walk_ui(page, folder, stops, shots=shots, extra_js=lines,
                                    device_scale=scale)
    # No gate line is filtered out (the review of LR1: Recorded results' mode note, the
    # measurement's help text drawn on the page, was excused here by its words; it is the known base
    # defect H1 of LR1_FINDINGS.md, LR3b's to fix, and fails this test until then).
    # Its stops walk no focus (``focus: False``): the focus rules are not asked of them (the recheck of
    # LR1, R2-PROBE-1: asked, they passed on data never measured).
    found = layout_problems(seen, pages=("models",)) + ui_problems(seen, rules=UI_RULES_UNFOCUSED)
    (shots / "findings-wider-type.txt").write_text("\n".join(found), encoding="utf-8")
    assert found == [], "\n".join(found)
    whole = "Measured on another server · package demo-disease-20261202"
    assert len(seen) == 6 and all(
        [text for text, _shown in s["extra"]] == [whole]
        and all(words in shown for words in whole.split(" · ") for _text, shown in s["extra"])
        for s in seen), [(s["tag"], s["size"], s.get("extra")) for s in seen]


# =============================================================================
# The export (E.6, E.7, I.6.1, I.12)
# =============================================================================
def test_the_foot_says_its_own_causes_and_leaves_the_shared_ones_to_loads_line(monkeypatch):
    monkeypatch.setattr(pp, "transfer_notice", lambda environ=None: None)
    monkeypatch.setattr(me.training_manager, "writing_run_dirs", lambda: ())
    listing = {"workspace": "lab-a", "items": [ITEM]}
    # D8: its own phrase after it, naming it (checkpoint A's question 1, the owner's (b) of
    # 2026-12-09: Load's phrase, before it in the bar, is not next to it).
    button, line = me.foot_state({"refused": True}, None, allowed=False, slot=None, place=me.CLOSED)
    assert button["interactive"] is False and button["value"].startswith("🔒")
    assert 'data-why="d8"' in line and f'data-for="{me.EXPORT_ID}"' in line
    button, line = me.foot_state(listing, None, allowed=True, slot=None, place=me.CLOSED)
    assert button == {"value": pp.EXPORT_MODEL, "interactive": False} and line == ""
    for item, words in (({**ITEM, "record": "refused"}, "Its record cannot be read here."),
                        ({**ITEM, "trained_on_this_dataset": False},
                         "Trained on another dataset than this workspace's.")):
        button, line = me.foot_state(listing, item, allowed=True, slot=None, place=me.CLOSED)
        assert not button["interactive"] and _text(line) == "○ " + words
    base = {**ITEM, "learning_stage": "base", "task": None}
    assert me.foot_state(listing, base, allowed=True, slot=None, place=me.CLOSED) == (
        {"value": pp.EXPORT_MODEL, "interactive": True}, "")


def test_the_foot_says_a_run_being_trained_and_a_running_export(monkeypatch):
    monkeypatch.setattr(pp, "transfer_notice", lambda environ=None: None)
    monkeypatch.setattr(me.training_manager, "writing_run_dirs",
                        lambda: (Path("/w/lab-a/runs/gatv2") / FT2_RUN,))
    listing = {"workspace": "lab-a", "items": [ITEM]}
    _button, line = me.foot_state(listing, ITEM, allowed=True, slot=None, place=me.CLOSED)
    assert "Its run is being trained now." in _text(line)
    monkeypatch.setattr(me.training_manager, "writing_run_dirs", lambda: ())
    slot = {"kind": pp.EXPORT_KIND, "noun": "A package export", "job_id": "j", "status": "running"}
    _button, line = me.foot_state(listing, ITEM, allowed=True, slot=slot, place=me.CLOSED)
    assert _text(line) == "○ A package export is running. Show it ›"
    assert 'data-act="show"' in line
    _button, line = me.foot_state(listing, ITEM, allowed=True, slot=slot, place=me.JOB)
    assert "Show it" not in line


def test_a_dimmed_exports_own_line_names_its_button(monkeypatch):
    """LR3b (LR1's A1 and A5): a cause in the page's words dims Export with its workspace… (its
    run being trained, the data slot's need) or Export again (the export's model gone, a start
    refused): its line names that button (R-WHY's ``data-for``), so the button is described by
    it (the shell's head script reads every line that names a control)."""
    monkeypatch.setattr(pp, "transfer_notice", lambda environ=None: None)
    monkeypatch.setattr(me.training_manager, "writing_run_dirs",
                        lambda: (Path("/w/lab-a/runs/gatv2") / FT2_RUN,))
    listing = {"workspace": "lab-a", "items": [ITEM]}
    _button, line = me.foot_state(listing, ITEM, allowed=True, slot=None, place=me.CLOSED)
    assert f'data-for="{me.EXPORT_ID}"' in line, line
    monkeypatch.setattr(me.training_manager, "writing_run_dirs", lambda: ())
    slot = {"kind": "build", "noun": "A dataset build", "job_id": "j", "status": "running"}
    _button, line = me.foot_state(listing, ITEM, allowed=True, slot=slot, place=me.CLOSED)
    assert f'data-for="{me.EXPORT_ID}"' in line, line
    gone = me.form_parts(MODEL, None, "The model is not listed here now.", {}, allowed=True,
                         slot=None, touched=False, said=None, again={"id": "j1"})
    assert gone["go"]["interactive"] is False and f'data-for="{me.GO_ID}"' in gone["line"]
    assert 'class="shep-why"' not in gone["line"]   # a line in the page's words, not a phrase


def test_the_foot_says_the_transfer_folders_phrase(monkeypatch, tmp_path):
    """E.7 and review P5-R4: unset (or not usable), its phrase keyed to the opener; a drive
    only unplugged (the folder not there now) dims nothing, as Datasets' Export… (one rule,
    `package_panel.transfer_notice`): the aside says it with Look again."""
    from src.config import server_settings

    monkeypatch.delenv("SHEPHERD_TRANSFER_DIR", raising=False)
    monkeypatch.setattr(me.training_manager, "writing_run_dirs", lambda: ())
    assert pp.transfer_notice() is not None
    button, line = me.foot_state({"items": [ITEM]}, ITEM, allowed=True, slot=None,
                                 place=me.CLOSED)
    assert 'class="shep-why"' in line and f'data-for="{me.EXPORT_ID}"' in line
    assert button["interactive"] is False
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(tmp_path / "unplugged" / "shepherd"))
    setting = server_settings.transfer_directory()
    assert setting.missing and not setting.available and pp.transfer_notice() is None
    assert me.foot_state({"items": [ITEM]}, ITEM, allowed=True, slot=None,
                         place=me.CLOSED) == ({"value": pp.EXPORT_MODEL, "interactive": True}, "")


def test_the_aside_settles_by_d8_the_job_and_close():
    """E.6, E.7, review P5-R3 and UX-7: a Close holds whatever opens next (the page, a
    workspace, a model picked), the running job's (``j1:running``) as its end's
    (``j1:ended``); a run closed is not its end, which still comes back for this tab; Show
    it › (the place the job's) brings a closed running job back."""
    running = {"job_id": "j1", "status": "running"}
    stopping = {"job_id": "j1", "status": "stopping"}
    done = {"job_id": "j1", "status": "completed"}
    failed = {"job_id": "j1", "status": "failed"}
    s = me.settle
    # What Close put away, as the one record writes it (`package_panel.closing`).
    ran, ended = pp.closing(None, "j1:running"), pp.closing(None, "j1:ended")
    assert pp.shown_key(running) == "j1:running" == pp.shown_key(stopping)
    assert pp.shown_key(done) == "j1:ended" == pp.shown_key(failed)
    assert s(me.FORM, running, None, None, allowed=False, opening=True) == me.CLOSED
    assert s(me.CLOSED, running, None, None, allowed=True, opening=True) == me.JOB
    assert s(me.FORM, running, None, None, allowed=True, opening=False) == me.FORM
    assert s(me.CLOSED, running, None, ran, allowed=True, opening=True) == me.CLOSED
    assert s(me.CLOSED, stopping, None, ran, allowed=True, opening=True) == me.CLOSED
    assert s(me.JOB, running, None, ran, allowed=True, opening=True) == me.JOB
    assert s(me.CLOSED, running, None, ended, allowed=True, opening=True) == me.JOB
    assert s(me.JOB, done, None, None, allowed=True, opening=False) == me.JOB
    assert s(me.JOB, done, None, ended, allowed=True, opening=False) == me.CLOSED
    assert s(me.CLOSED, done, None, None, allowed=True, opening=True) == me.CLOSED
    assert s(me.CLOSED, failed, "j1", None, allowed=True, opening=True) == me.JOB
    assert s(me.CLOSED, failed, "j1", ran, allowed=True, opening=True) == me.JOB
    assert s(me.CLOSED, failed, "j1", ended, allowed=True, opening=True) == me.CLOSED
    assert s(me.FORM, None, None, None, allowed=True, opening=True) == me.FORM
    assert s(me.JOB, None, None, None, allowed=True, opening=False) == me.CLOSED


def test_an_ended_exports_form_is_its_record_as_submitted():
    job = {"inputs": {"workspace": "demo", "package": "p-1", "include_sources": True,
                      "include_ancestors": False, "include_results": True,
                      "model": {"workspace": "demo", "key": "gatv2/r/last.pt"}}}
    assert me.recorded_values(job) == {"name": "p-1", "ancestors": False, "results": True,
                                       "sources": True}
    assert me.job_model(job) == {"workspace": "demo", "key": "gatv2/r/last.pt", "layout": None,
                                 "run": None, "file": None, "sha256": None}
    # BACKLOG 98: the record's layout, run, file and fingerprint come with it, by which the form
    # names it (the review of 0b1ce7c, RV-7: its fingerprint).
    named = {**job["inputs"]["model"], "layout": "gatv2", "run": "r", "file": "last.pt",
             "sha256": "2f" * 32}
    assert me.job_model({"inputs": {**job["inputs"], "model": named}}) == named
    form = me.form_of(me.job_model(job), me.recorded_values(job))
    assert (form.workspace, form.model.key, form.include_ancestors, form.include_results) == (
        "demo", "gatv2/r/last.pt", False, True)
    # KI-EXPORT-RETRY-IDENTITY (Codex's review of 4f634d2): Export again keeps the fingerprint
    # its record names ("" when it names none, which the service refuses to retry); a model
    # selected for a new export names none (None: the file's model when it is planned).
    assert form.model.sha256 == ""
    named_job = {"inputs": {**job["inputs"], "model": named}}
    assert me.form_of(me.job_model(named_job), {}).model.sha256 == "2f" * 32
    assert me.form_of({"workspace": "demo", "key": "gatv2/r/last.pt"}, {}).model.sha256 is None


def test_the_slow_poll_does_nothing_off_models_or_with_the_slot_idle(monkeypatch):
    from tests.fixtures.operator_access import gradio_request, operator_request

    calls = []
    monkeypatch.setattr(me.sv, "data_slot", lambda: calls.append("slot"))
    monkeypatch.setattr(me.training_manager, "last_job", lambda kind: calls.append(kind))
    allowed = operator_request(monkeypatch)
    assert me._export_poll("datasets", None, allowed) == [gr.update(), gr.update()]
    assert calls == []
    # Idle and idle at the last tick: the slot is read (memory), no job record is.
    assert me._export_poll("models", {"busy": False}, allowed) == [gr.update(), gr.update()]
    assert calls == ["slot"]
    # A request D8 refuses (M1, forwarded) is never shown the aside: no read at all.
    refused = gradio_request(headers=[("x-forwarded-for", "203.0.113.7")])
    assert me._export_poll("models", None, refused) == [gr.update(), gr.update()]
    assert calls == ["slot"]
    slot = {"kind": pp.EXPORT_KIND, "job_id": "j", "status": "running"}
    monkeypatch.setattr(me.sv, "data_slot", lambda: slot)
    monkeypatch.setattr(me.training_manager, "last_job", lambda kind: {"job_id": "j",
                                                                      "status": "running"})
    seen, handoff = me._export_poll("models", None, allowed)
    assert seen["busy"] is True and "at" in handoff
    assert me._export_poll("models", seen, allowed) == [gr.update(), gr.update()]


# ---------------------------------------------------------------------------
# On the service's own plan (a real world: the browser states' world)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def world(tmp_path_factory):
    pytest.importorskip("torch")
    from tests.fixtures.models_states import build_world

    return build_world(tmp_path_factory.mktemp("models-export"))


@pytest.fixture
def idle(world, monkeypatch):
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(world["root"]))
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(world["registry"]))
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(world["transfer"]))
    return world


MODEL = {"workspace": "demo", "key": f"gatv2/{FT2_RUN}/last.pt"}
FRESH = {"ancestors": True, "results": False, "sources": False, "name": "demo-disease-20261202"}


def _parts(values, **kw):
    cache, plan, why = me.plan_for(MODEL, values, None)
    assert why is None
    return me.form_parts(MODEL, plan, None, values, allowed=kw.pop("allowed", True),
                         slot=kw.pop("slot", None), touched=False, said=kw.pop("said", None),
                         **kw), cache


def test_the_form_says_what_goes_and_its_defaults_from_the_one_plan(idle):
    """M2: Model and Workspace; the ancestors box ticked with its count; the results box
    unticked, "They stay on this server."; Size; the transfer folder by its names; Export
    package usable (the name is free)."""
    parts, _cache = _parts(FRESH)
    assert _text(parts["goes"]) == ("Model Its whole run: 2 saved files and its training logs "
                                    "Workspace demo, always included")
    assert parts["anc"] == {"visible": True, "interactive": True}
    assert _text(parts["anc_lines"]).startswith("2 earlier runs: 5 saved files")
    assert "Left out" not in _text(parts["anc_lines"])
    assert _text(parts["res_lines"]) == pp.RESULTS_OFF
    assert _text(parts["size"]).startswith("Size ")
    assert "Folder transfer" in _text(parts["transfer"])
    assert parts["go"]["interactive"] is True and parts["go"]["value"] == pp.EXPORT_GO
    assert "/" not in _text(parts["transfer"]).replace(" · ", " ")


def test_the_choices_say_their_lines_as_the_owner_settled(idle):
    """M3: the ancestors box unticked, its ▲ left-out line; the results box ticked, what
    goes and what stays by its cause (the world's two reports do not pass the export's checks
    here), and no duty line while nothing goes (I.6.1, the owner's defaults)."""
    parts, cache = _parts({**FRESH, "ancestors": False, "results": True})
    assert cache["results"] is True
    assert "▲ " + pp.ANCESTORS_LEFT_OUT in _text(parts["anc_lines"])
    assert _text(parts["res_lines"]) == (pp.NO_RESULTS_HERE + " 2 more do not pass their "
                                         "checks here and stay.")
    assert pp.RESULTS_DUTY not in _text(parts["res_lines"])


def test_the_transfer_folders_names_are_a_line_of_their_own(idle):
    """Its names and free space one block, the own-disk ▲ line another (the walk's chain
    rule: "3.4 GB free" and "Not on a drive" read as one fact)."""
    parts, _cache = _parts(FRESH)
    assert re.search(r"<div>Folder <span[^>]*>.*?</span>.* free</div><p class=\"shep-reason",
                     parts["transfer"])


def test_the_test_pages_runs_carry_where_each_was_measured(idle, monkeypatch):
    """`test_page.read_reports` keeps the run listing's ``measured`` per run (I.5)."""
    from src.webui.components import test_page as tp

    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(idle["grey_root"]))
    runs = tp.read_reports("demo-cohort")["runs"]
    assert sorted(run["measured"]["where"] for run in runs) == ["another_server", "here"]


def test_a_dimmed_box_writes_no_tick_and_ticking_results_reads_the_plan_again(idle, monkeypatch):
    """Review P5-R5 (M1, M10): a box drawn dimmed writes value False whatever the reader had
    ticked (no usable results registry: the results box); a plan read without test results
    is read again once the results box asks for them, so its lines are the plan's own (what
    stays here, by cause), never the box-free plan's."""
    from src.api.services import packages

    assert me._box(True, False, True) == {"visible": True, "interactive": False, "value": False}
    assert me._box(True, True, True) == {"visible": True, "interactive": True, "value": True}
    assert "value" not in me._box(True, True)
    plain, _plan, _why = me.plan_for(MODEL, FRESH, None)
    assert plain["results"] is False
    read = []
    real = packages.plan_export
    monkeypatch.setattr(packages, "plan_export",
                        lambda form, *a, **k: read.append(form) or real(form, *a, **k))
    again, plan, _why = me.plan_for(MODEL, {**FRESH, "results": True}, plain)
    assert len(read) == 1 and read[0].include_results is True and again["results"] is True
    parts = me.form_parts(MODEL, plan, None, {**FRESH, "results": True}, allowed=True,
                          slot=None, touched=False, said=None)
    assert "2 more do not pass their checks here and stay." in _text(parts["res_lines"])
    assert me.plan_for(MODEL, {**FRESH, "results": True}, again)[0] == again and len(read) == 1
    monkeypatch.delenv("SHEPHERD_REGISTRY", raising=False)
    _cache, plan, _why = me.plan_for(MODEL, {**FRESH, "results": True}, None)
    parts = me.form_parts(MODEL, plan, None, {**FRESH, "results": True}, allowed=True,
                          slot=None, touched=False, said=None)
    assert parts["res"]["interactive"] is False and parts["res"]["value"] is False


def test_a_refusal_from_a_start_replaces_the_need_line(idle):
    parts, _cache = _parts(FRESH, said="The drive was removed. Nothing was started.")
    assert "✕ The drive was removed." in _text(parts["line"])


def test_a_read_only_request_gets_the_lock_beside_export_package(idle):
    parts, _cache = _parts(FRESH, allowed=False)
    assert parts["go"]["interactive"] is False and parts["go"]["value"].startswith("🔒")
    assert "Operator controls only" in _text(parts["line"])


def test_a_name_the_folder_holds_is_refused_once_touched(idle):
    (idle["transfer"] / "demo-disease-20261202").mkdir(exist_ok=True)
    try:
        parts, _cache = _parts(FRESH)
        assert parts["go"]["interactive"] is False
        assert _text(parts["line"]) == "○ Choose a new name first."
    finally:
        (idle["transfer"] / "demo-disease-20261202").rmdir()


def test_the_job_is_drawn_in_the_aside_with_its_ends(idle, fixture_day):
    from tests.fixtures.models_states import runner_answers

    listing = {"workspace": "demo", "items": []}
    job = runner_answers("running", idle)[0]["package_export"]
    drawing = me.draw(me.JOB, listing, None, job, {"kind": pp.EXPORT_KIND}, FRESH, {},
                      allowed=True, touched=False, said=None, drawn={})
    assert pp.EXPORT_JOB_TITLE in drawing.updates["hd"]
    assert "312 MB of 674 MB" in _text(drawing.updates["lead"])
    assert drawing.updates["cancel"]["visible"] is True
    assert pp.CANCEL_EXPORT_NOTE in _text(drawing.updates["line"])
    # The job's one footer: Cancel and its words, then Close (the shared action foot).
    assert drawing.updates["close"]["visible"] is True
    assert drawing.state["drawn"]["shown"] == f'{job["job_id"]}:running'
    stopping = {**job, "status": "stopping"}
    drawing = me.draw(me.JOB, listing, None, stopping, {"kind": pp.EXPORT_KIND}, FRESH, {},
                      allowed=True, touched=False, said=None, drawn={})
    assert drawing.updates["cancel"]["interactive"] is False
    assert drawing.updates["line"] == ""
    assert drawing.state["drawn"]["job_id"] == job["job_id"]
    done = runner_answers("done", idle)[0]["package_export"]
    drawing = me.draw(me.JOB, listing, None, done, None, FRESH, {}, allowed=True,
                      touched=False, said=None, drawn={})
    said = _text(drawing.updates["lead"])
    assert said.startswith("● Exported at 07:44 UTC as demo-disease-20261202 (")
    assert pp.NEXT_SERVER_STEP in said and pp.EJECT in said and pp.RESULTS_DUTY in said
    assert said.index(pp.EJECT) < said.index(pp.NEXT_SERVER_STEP) < said.index(pp.RESULTS_DUTY)
    assert "1 test result stayed here: it has no kept report." in said
    failed = runner_answers("failed", idle)[0]["package_export"]
    drawing = me.draw(me.JOB, listing, None, failed, None, FRESH, {}, allowed=True,
                      touched=False, said=None, drawn={})
    said = _text(drawing.updates["lead"])
    assert said.startswith("✕ Not exported:") and pp.EXPORT_NEXT["no_space"] in said
    # Refilled once from its record, Export again secondary for a failure's cause.
    assert drawing.state["values"]["name"] == "demo-disease-20261202"
    assert drawing.updates["go"]["value"] == pp.EXPORT_AGAIN
    assert drawing.updates["go"]["variant"] == "secondary"
    # Refilled too when the export drawn while it ran ends (the same job), and only once.
    watched = me.draw(me.JOB, listing, None, failed, None, FRESH, {}, allowed=True,
                      touched=False, said=None, drawn={"job_id": failed["job_id"],
                                                       "ended": False})
    assert watched.state["values"]["ancestors"] is False
    assert watched.updates["name"]["value"] == "demo-disease-20261202"
    again = me.draw(me.JOB, listing, None, failed, None, FRESH, {}, allowed=True,
                    touched=False, said=None, drawn=watched.state["drawn"])
    assert again.state["values"] is None


# ---------------------------------------------------------------------------
# The wiring: D8 first, Cancel's job id, the page's style sheet
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def demo():
    from src.webui.app import create_gradio_app

    return create_gradio_app()


def _fn(demo, name):
    found = [fn for fn in demo.fns.values()
             if fn.name == name and getattr(fn.fn, "__module__", "") == me.__name__]
    assert len({id(f.fn) for f in found}) == 1, (name, len(found))
    return found[0].fn


def test_every_act_asks_d8_first(demo, monkeypatch):
    from types import SimpleNamespace

    from tests.fixtures.operator_access import gradio_request, operator_request

    monkeypatch.setenv("SHEPHERD_DEPLOYMENT_MODE", "M1")
    refused = gradio_request(headers=[("x-forwarded-for", "203.0.113.7")])
    calls = []
    monkeypatch.setattr(me.packages, "start_export", lambda form: calls.append(form))
    monkeypatch.setattr(me.training_manager, "cancel_job", lambda job_id: calls.append(job_id))
    monkeypatch.setattr(me.packages, "plan_export", lambda form, env=None: calls.append(form))
    listing = {"workspace": "demo", "items": [{**ITEM, "workspace": "demo"}]}
    key = ml.item_key(ITEM)
    assert _fn(demo, "_export_open")(listing, key, refused) == [gr.update()] * 8
    assert _fn(demo, "_export_go")(listing, key, {"model": MODEL}, True, False, False, "n",
                            refused) == [gr.update()] * 3
    assert _fn(demo, "_export_cancel")({"job_id": "j"}, refused) == gr.update()
    assert _fn(demo, "_export_changed")(True, refused) == [gr.update(), gr.update()]
    assert _fn(demo, "_export_named")(refused) == [gr.update(), gr.update()]
    # Navigation too: Close, Show it ›, the Cancel button's own dimming, another model.
    assert _fn(demo, "_export_close")({"job_id": "j"}, None, refused) == [gr.update()] * 3
    show = SimpleNamespace(_data={"act": me.SHOW_ACT})
    assert _fn(demo, "_export_show")(show, operator_request(monkeypatch)) == me.JOB
    assert _fn(demo, "_export_show")(show, refused) == gr.update()
    assert _fn(demo, "_export_cancelling")(refused) == gr.update()
    assert _fn(demo, "_export_moved")(me.FORM, {"model": MODEL}, "other", refused) == gr.update()
    assert calls == []


def test_another_model_closes_the_form_and_close_holds_a_running_export(demo, monkeypatch):
    """E.7, review P5-R3 and P5-R5 (M4): another model chosen closes the form for the model it
    drew; Close of a running export records its run (`package_panel.shown_key`), and the
    opening redraw a pick chains does not bring it back."""
    from tests.fixtures.operator_access import operator_request

    request = operator_request(monkeypatch)
    moved = _fn(demo, "_export_moved")
    assert moved(me.FORM, {"model": MODEL}, "other", request) == me.CLOSED
    assert moved(me.FORM, {"model": MODEL}, MODEL["key"], request) == gr.update()
    assert moved(me.JOB, {"job_id": "j", "model": MODEL}, "other", request) == gr.update()
    running = {"job_id": "package_export-1", "kind": pp.EXPORT_KIND, "status": "running",
               "started": "2026-12-02T07:40:00Z", "inputs": {"package": "p"},
               "progress": {"stage": "copying", "done": 1, "total": 2, "unit": "bytes"}}
    monkeypatch.setattr(pp, "read_export_job", lambda: dict(running))
    monkeypatch.setattr(me.training_manager, "writing_run_dirs", lambda: [])
    drawn = me.draw(me.JOB, {}, None, running, None, FRESH, {}, allowed=True, touched=False,
                    said=None, drawn={}).state["drawn"]
    place, closed, _said = _fn(demo, "_export_close")(drawn, None, request)
    assert (place, closed) == (me.CLOSED, {"package_export-1": "package_export-1:running"})
    listing = {"workspace": "lab-a", "items": [ITEM]}
    assert moved(place, drawn, "other", request) == gr.update()
    out = _fn(demo, "_export_opening")(listing, "other", place, None, closed, {}, False, None,
                                       {}, True, False, False, "", request)
    assert out[0] == me.CLOSED


#: Two models of one listing, for the handlers judged by the list's clock (review PK-R1).
OTHER = {**ITEM, "run": FT1_RUN, "parent_run": BASE_RUN}
PAIR = {"workspace": "lab-a", "items": [ITEM, OTHER]}
KEY, OTHER_KEY = ml.item_key(ITEM), ml.item_key(OTHER)


def test_the_list_clock_says_whether_an_answer_is_still_of_the_selection():
    """Review PK-R1, the shared rule: an answer computed for a selection is still of the list
    only while that selection is the one committed last, in the listing committed now
    (`ListClock.still_selected`, judged as a commit is). The review of ce5406a: the listing's
    half is judged too (the same key selected in another workspace's listing is not that
    answer's), and with the mark taken as the answer's reads began, a change of the selection
    since (A, B, then A again) or a page's act since (`acted`) makes it stale; a pick of the
    key already selected is no change."""
    clock = ml.ListClock.seeded(PAIR, KEY)
    assert clock.still_selected(PAIR, KEY)
    assert not clock.still_selected(PAIR, OTHER_KEY)
    assert clock.commit_pick(PAIR, None, OTHER_KEY, {}, {})
    assert clock.still_selected(PAIR, OTHER_KEY) and not clock.still_selected(PAIR, KEY)
    # A, B, then A again: the selection is A's, but an answer begun at the first A is stale.
    began = clock.mark()
    assert clock.commit_pick(PAIR, None, KEY, {}, {})
    assert clock.commit_pick(PAIR, None, OTHER_KEY, {}, {})
    assert clock.still_selected(PAIR, OTHER_KEY)
    assert not clock.still_selected(PAIR, OTHER_KEY, began)
    began = clock.mark()
    assert clock.commit_pick(PAIR, None, OTHER_KEY, {}, {})
    assert clock.still_selected(PAIR, OTHER_KEY, began)
    # An act of the page on what it draws (its form closed) since: stale too.
    clock.acted()
    assert clock.still_selected(PAIR, OTHER_KEY) and not clock.still_selected(PAIR, OTHER_KEY,
                                                                                began)
    # Another workspace's listing committed since, the same key preselected there (its lone
    # candidate): no answer of the one before is, though the selection's key is the same.
    other = clock.commit_listing(clock.began(), {"workspace": "demo", "items": [ITEM]},
                                 view=None, preset=None, search="", fold={})
    assert other is not None and other.selected == KEY
    assert not clock.still_selected(PAIR, KEY)
    assert not clock.still_selected(PAIR, OTHER_KEY)
    assert clock.still_selected(other.listing, other.selected)
    # And back to the first workspace: its earlier listing is of a generation gone.
    first = clock.commit_listing(clock.began(), PAIR, view=None, preset=None, search="", fold={})
    assert clock.commit_pick(first.listing, None, KEY, {}, {})
    assert clock.still_selected(first.listing, KEY)
    assert not clock.still_selected(other.listing, KEY)
    assert not clock.still_selected({**first.listing, ml.GENERATION: other.listing[ml.GENERATION]},
                                    KEY)


def _no_plan(monkeypatch):
    """`plan_for` answering without reading a workspace: the model's words, no plan."""
    monkeypatch.setattr(me, "plan_for", lambda model, values, cached: (
        {"model": [model.get("workspace"), model.get("key")]}, None, "No plan read here."))


def test_a_drawing_for_a_selection_no_longer_committed_draws_nothing(demo, monkeypatch):
    """Review PK-R1: the aside's redraw and Export with its workspace…'s opening are judged
    by the list's clock once their reads are done. Computed for the model selected when they
    were asked, they write nothing at all once another is committed (no place, no drawn
    model, no form, no foot): a late answer never reopens the previous model's form. For
    the selection committed now, they draw as before, the form's model written where the
    page holds it for Export package (`SHOWN_ID`)."""
    from tests.fixtures.operator_access import operator_request

    request = operator_request(monkeypatch)
    _no_plan(monkeypatch)
    redraw, opening, open_ = (_fn(demo, "_export_redraw"), _fn(demo, "_export_opening"),
                              _fn(demo, "_export_open"))
    moved_on = ml.ListClock.seeded(PAIR, OTHER_KEY)
    args = (PAIR, KEY, me.FORM, None, None, {}, False, None, {"model": None}, True, True, False,
            "n", request)
    assert all(part == gr.update() for part in redraw(*args, moved_on))
    assert all(part == gr.update() for part in opening(*args, moved_on))
    assert open_(PAIR, KEY, request, moved_on) == [gr.update()] * 8
    # The same key selected in another workspace's listing committed since: not this one's.
    elsewhere = ml.ListClock.seeded({"workspace": "demo", "items": [ITEM]}, KEY)
    assert all(part == gr.update() for part in redraw(*args, elsewhere))
    assert open_(PAIR, KEY, request, elsewhere) == [gr.update()] * 8
    here = ml.ListClock.seeded(PAIR, KEY)
    out = redraw(*args, here)
    assert out[0] == me.FORM and out[2]["model"] == {"workspace": "lab-a", "key": KEY}
    shown = next(i for i, block in enumerate(
        next(f for f in demo.fns.values() if f.name == "_export_redraw").outputs)
        if getattr(block, "elem_id", None) == me.SHOWN_ID)
    assert out[shown] == {"workspace": "lab-a", "key": KEY}
    assert open_(PAIR, KEY, request, here)[0] == me.FORM
    # Closed, the page holds no model for the form.
    assert redraw(PAIR, KEY, me.CLOSED, *args[3:], here)[shown] is None


def test_export_package_starts_only_the_model_the_form_shows_and_the_page_has_selected(
        demo, monkeypatch):
    """Review PK-R1: Export package's request carries the model the page shows the form for
    (`SHOWN_ID`); the start goes only when that is the model the aside drew and the one the
    list's clock has committed as the selection, in the listing's workspace. Otherwise
    nothing is started and the refusal is said under the buttons (`FORM_CHANGED`),
    whatever the selection the request was asked with says."""
    from tests.fixtures.operator_access import operator_request

    request = operator_request(monkeypatch)
    calls = []
    monkeypatch.setattr(me.packages, "start_export", lambda form: calls.append(form.model.key)
                        or {"success": True, "job_id": "package_export-1"})
    go = _fn(demo, "_export_go")
    model = {"workspace": "lab-a", "key": KEY}
    here, moved_on = ml.ListClock.seeded(PAIR, KEY), ml.ListClock.seeded(PAIR, OTHER_KEY)
    boxes = (True, False, False, "lab-a-disease-20261206")
    refused = [gr.update(), gr.update(), me.FORM_CHANGED]
    # The form drawn for the model selected before, the request asked while it was selected:
    # another one is committed now.
    assert go(PAIR, KEY, {"model": model}, *boxes, request, model, moved_on) == refused
    # The page shows another model's form, or none, than the aside drew.
    other = {"workspace": "lab-a", "key": OTHER_KEY}
    assert go(PAIR, KEY, {"model": model}, *boxes, request, other, here) == refused
    assert go(PAIR, KEY, {"model": model}, *boxes, request, None, here) == refused
    # The same key in another workspace's listing is another file.
    elsewhere = {"workspace": "demo", "items": [ITEM]}
    assert go(elsewhere, KEY, {"model": model}, *boxes, request, model,
              ml.ListClock.seeded(elsewhere, KEY)) == refused
    assert calls == []
    assert go(PAIR, KEY, {"model": model}, *boxes, request, model, here) == [
        me.JOB, "package_export-1", None]
    assert calls == [KEY]


def test_export_again_starts_the_model_its_ended_export_recorded_whatever_is_selected(
        demo, monkeypatch):
    """The review of ce5406a (RV-1): an ended export's form (Export again) is its job's, the
    model its record names, drawn whatever the page has selected. Export again starts it with
    nothing selected (Models opened or reloaded after the export failed), with another model
    selected, and with another workspace listed; only a page showing another form than the one
    the aside drew is refused (`FORM_CHANGED`). At ce5406a every one of those was refused
    ("this form is not for the model selected now"), with nothing selected to choose."""
    from tests.fixtures.operator_access import operator_request

    request = operator_request(monkeypatch)
    calls = []
    monkeypatch.setattr(me.packages, "start_export",
                        lambda form: calls.append((form.model.key, form.model.sha256))
                        or {"success": True, "job_id": "package_export-2"})
    go = _fn(demo, "_export_go")
    # The model as `job_model` reads it: with the fingerprint its export recorded, which Export
    # again keeps whatever is selected (KI-EXPORT-RETRY-IDENTITY).
    model = {"workspace": "lab-a", "key": KEY, "sha256": "ab" * 32}
    ended = {"job_id": "package_export-1", "model": model, "ended": True}
    boxes = (True, False, False, "lab-a-disease-20261206")
    started = [me.JOB, "package_export-2", None]
    assert go(PAIR, None, ended, *boxes, request, model, ml.ListClock.seeded(PAIR, None)) == started
    assert go(PAIR, OTHER_KEY, ended, *boxes, request, model,
              ml.ListClock.seeded(PAIR, OTHER_KEY)) == started
    elsewhere = {"workspace": "demo", "items": [ITEM]}
    assert go(elsewhere, None, ended, *boxes, request, model,
              ml.ListClock.seeded(elsewhere, None)) == started
    assert calls == [(KEY, "ab" * 32)] * 3
    other = {"workspace": "lab-a", "key": OTHER_KEY}
    assert go(PAIR, None, ended, *boxes, request, other, ml.ListClock.seeded(PAIR, None)) == [
        gr.update(), gr.update(), me.FORM_CHANGED]
    assert calls == [(KEY, "ab" * 32)] * 3


def _retry_problems(demo, request, job, pages, calls, *, before=None):
    """**What Export again's form says against what it retries** (BACKLOG 98), for each page
    state in `pages` (``name -> (listing, selected)``): the aside redrawn with `job` ended
    (the page's own redraw, its list clock seeded with the page's selection), then Export
    again pressed once with the boxes the form was refilled with. A finding when the form does
    not open "Export again retries the previous export", does not name the job's model by its
    run's words, its file and its recorded fingerprint, names the selected model instead, drops
    its whole run as what goes or the job's workspace, when the press starts anything but the
    job's model or asks anything first, or when the run and file the form names are not the
    submitted key's. `before(listing, selected)` runs before each redraw (a broken variant's
    hook)."""
    redraw, go = _fn(demo, "_export_redraw"), _fn(demo, "_export_go")
    goes_at, shown_at = 4 + me.PARTS.index("goes"), 4 + me.PARTS.index("shown")
    recorded = job["inputs"]["model"]
    words = f"{r.run_words(recorded['layout'], recorded['run'], fit=False)}, {recorded['file']}"
    found = []
    for page, (listing, selected) in pages.items():
        if before is not None:
            before(listing, selected)
        clock = ml.ListClock.seeded(listing, selected)
        values = me.recorded_values(job)
        out = redraw(listing, selected, me.JOB, job["job_id"], None, {}, False, None, {},
                     values["ancestors"], values["results"], values["sources"], values["name"],
                     request, clock)
        said = _text(out[goes_at])
        chosen = ml.find_item(listing, selected)
        other = (r.run_words(chosen["architecture"], chosen["run"], fit=False)
                 if chosen is not None and chosen["run"] != recorded["run"] else None)
        if not said.startswith(pp.RETRYING):
            found.append(f"{page}: the form opens {said[:40]!r}")
        if words not in said or recorded["sha256"][:12] not in said or (other and other in said):
            found.append(f"{page}: the form names {said!r}")
        if ("Its whole run: 2 saved files and its training logs" not in said
                or f"{recorded['workspace']}, always included" not in said):
            found.append(f"{page}: what goes is {said!r}")
        calls.clear()
        started = go(listing, selected, out[2], values["ancestors"], values["results"],
                     values["sources"], values["name"], request, out[shown_at], clock)
        sent = [(f.model.workspace, f.model.key) for f in calls]
        if started[0] != me.JOB or sent != [(recorded["workspace"], recorded["key"])]:
            found.append(f"{page}: Export again answered {started[0]!r} and started {sent}")
        for _workspace, key in sent:
            layout, run, file = key.split("/")
            if f"{r.run_words(layout, run, fit=False)}, {file}" not in said:
                found.append(f"{page}: the form names another model than the submitted {key}")
    return found


def test_export_again_names_the_model_its_ended_export_recorded_never_the_selection(
        demo, idle, monkeypatch):
    """BACKLOG 98 (Codex's recheck of 36c4f4d, item 4): after an export of A failed, the form
    with Export again opens "Export again retries the previous export" and names A, the model
    its job recorded (its run's words and its file, `package_panel.recorded_model_html`, and
    its fingerprint as recorded, the review of 0b1ce7c, RV-7), with its
    whole run as what goes and its workspace, whatever the page has selected: B in A's
    workspace, nothing (selection cleared), or a model of another workspace listed; Export
    again, pressed once with no question first, starts A; the run and file the form names are
    the submitted key's. At 36c4f4d the form read only "Its whole run: 2 saved files and its
    training logs", beside B selected in the list. The broken variant, the form drawn for the
    page's selection (`job_model` read from it), fails the same check."""
    from tests.fixtures.models_states import FT1, FT2, runner_answers
    from tests.fixtures.operator_access import operator_request

    request = operator_request(monkeypatch)
    job = runner_answers("failed", idle)[0]["package_export"]
    monkeypatch.setattr(pp, "read_export_job", lambda: dict(job))
    monkeypatch.setattr(me.training_manager, "running_jobs", lambda: [])
    monkeypatch.setattr(me.training_manager, "writing_run_dirs", lambda: [])
    calls = []
    monkeypatch.setattr(me.packages, "start_export", lambda form: calls.append(form)
                        or {"success": True, "job_id": "package_export-2"})
    a = {**ITEM, "workspace": "demo", "run": FT2}
    b = {**ITEM, "workspace": "demo", "run": FT1, "parent_run": BASE_RUN}
    pages = {"B selected": ({"workspace": "demo", "items": [a, b]}, ml.item_key(b)),
             "nothing selected": ({"workspace": "demo", "items": [a, b]}, None),
             "another workspace": ({"workspace": "lab-a", "items": [ITEM]}, ml.item_key(ITEM))}
    assert job["inputs"]["model"]["key"] == ml.item_key(a)
    assert _retry_problems(demo, request, job, pages, calls) == []

    # The broken variant: the form drawn for the model the page has selected.
    def selection(listing, selected):
        item = ml.find_item(listing, selected)
        monkeypatch.setattr(me, "job_model", lambda _job: None if item is None else {
            "workspace": listing["workspace"], "key": selected, "layout": item["architecture"],
            "run": item["run"], "file": item["filename"]})

    broken = _retry_problems(demo, request, job, pages, calls, before=selection)
    assert {line.split(":")[0] for line in broken} == set(pages), broken


def test_export_again_says_what_its_record_names_when_its_model_or_workspace_is_gone(
        demo, idle, monkeypatch):
    """BACKLOG 98, the record outliving its file (Codex's recheck of 36c4f4d, item 4): the
    model the failed export recorded no longer listed in its workspace, or its workspace not
    listed: the form still opens "Export again retries the previous export" and names the model
    as the record names it, its fingerprint as recorded, with "Its whole run cannot be verified
    here now" in place of what goes, never the model selected; Export again stays dimmed, so
    nothing is started, and the service's words of why are the line under it, the name field
    hidden between them (the review of 0b1ce7c, RV-2: why stood above the refilled name field,
    nothing beside or under the dimmed button, and said "The model chosen"). A record naming no
    run or file says its key."""
    from tests.fixtures.models_states import FT1, FT2, runner_answers
    from tests.fixtures.operator_access import operator_request

    request = operator_request(monkeypatch)
    failed = runner_answers("failed", idle)[0]["package_export"]
    monkeypatch.setattr(me.training_manager, "running_jobs", lambda: [])
    monkeypatch.setattr(me.training_manager, "writing_run_dirs", lambda: [])
    redraw = _fn(demo, "_export_redraw")
    at = {part: 4 + me.PARTS.index(part) for part in ("goes", "go", "name", "line")}
    b = {**ITEM, "workspace": "demo", "run": FT1, "parent_run": BASE_RUN}
    listing = {"workspace": "demo", "items": [b]}
    gone_file = {**failed["inputs"]["model"], "key": f"gatv2/{FT2}/model-99.pt",
                 "file": "model-99.pt"}
    gone_workspace = {**failed["inputs"]["model"], "workspace": "lab-z",
                      "key": f"gatv2/{FT2}/last.pt"}
    for model, said_why in ((gone_file, "The model to export is not listed in this workspace now."),
                            (gone_workspace, "'lab-z' is not a workspace the server lists")):
        job = {**failed, "inputs": {**failed["inputs"], "workspace": model["workspace"],
                                    "model": model}}
        monkeypatch.setattr(pp, "read_export_job", lambda job=job: dict(job))
        out = redraw(listing, ml.item_key(b), me.JOB, job["job_id"], None, {}, False, None, {},
                     False, True, False, "demo-disease-20261202", request,
                     ml.ListClock.seeded(listing, ml.item_key(b)))
        said = _text(out[at["goes"]])
        assert said.startswith(pp.RETRYING), said
        assert f"{r.run_words('gatv2', FT2, fit=False)}, {model['file']}" in said, said
        assert model["sha256"][:12] in said, said
        assert pp.RETRY_UNVERIFIED in said and "Its whole run:" not in said, said
        assert f"Workspace {model['workspace']}" in said, said
        assert r.run_words("gatv2", FT1, fit=False) not in said, said
        assert out[at["go"]]["interactive"] is False and out[at["go"]]["value"] == pp.EXPORT_AGAIN
        # Why: the dimmed button's words, nothing between them (the name field hidden).
        under = _text(out[at["line"]])
        assert under.startswith("✕ ") and said_why in under and said_why not in said, under
        assert out[at["name"]]["visible"] is False, out[at["name"]]
        assert out[at["name"]]["value"] == "demo-disease-20261202"
    # A record that names no run or file: its key as recorded, a token.
    bare = {"workspace": "demo", "key": f"gatv2/{FT2}/last.pt"}
    assert _text(pp.recorded_model_html(bare)) == f"gatv2/{FT2}/last.pt"
    assert _text(pp.recorded_model_html({})) == "○ Not recorded"
    assert "<img" not in pp.recorded_model_html({**bare, "key": EVIL})


def _reading(monkeypatch, during):
    """`plan_for` answering without reading a workspace, `during` called while it reads (what
    another handler commits meanwhile)."""
    def read(model, values, cached):
        during()
        return {"model": [model.get("workspace"), model.get("key")]}, None, "No plan read here."
    monkeypatch.setattr(me, "plan_for", read)


def test_a_drawing_begun_before_a_change_or_an_act_draws_nothing(demo, monkeypatch):
    """The review of ce5406a (RV-2, RV-3): a drawing of the aside takes the list's clock's mark
    before its reads and is judged by it once they are done. One whose reads began before the
    selection went to another model and back (A, B, then A again), or before an act on the
    aside (Close; any handler that writes the aside's state), writes nothing: the late answer
    reopened A's form with its old boxes, or drew the form again over Close. One with nothing
    committed meanwhile draws as before."""
    from tests.fixtures.operator_access import operator_request

    request = operator_request(monkeypatch)
    redraw, opening, open_ = (_fn(demo, "_export_redraw"), _fn(demo, "_export_opening"),
                              _fn(demo, "_export_open"))
    args = (PAIR, KEY, me.FORM, None, None, {}, False, None, {"model": None}, True, True, False,
            "n", request)
    clock = ml.ListClock.seeded(PAIR, KEY)

    def away_and_back():
        assert clock.commit_pick(PAIR, None, OTHER_KEY, {}, {})
        assert clock.commit_pick(PAIR, None, KEY, {}, {})

    for during in (away_and_back, clock.acted):
        _reading(monkeypatch, during)
        assert all(part == gr.update() for part in redraw(*args, clock))
        assert all(part == gr.update() for part in opening(*args, clock))
        assert open_(PAIR, KEY, request, clock) == [gr.update()] * 8
    _reading(monkeypatch, lambda: None)
    assert redraw(*args, clock)[0] == me.FORM
    assert open_(PAIR, KEY, request, clock)[0] == me.FORM


def test_every_act_that_writes_the_aside_is_counted_on_the_list_clock(demo, monkeypatch):
    """The review of ce5406a (RV-3): every handler that writes the aside's state counts its act
    on the session's list clock (`ListClock.acted`), so a drawing begun before it writes
    nothing: Export with its workspace…, a box or the name changed, Export package, Cancel
    export, Close, Show it › and Look again. A request D8 refuses changes nothing, so counts
    nothing."""
    from types import SimpleNamespace

    from tests.fixtures.operator_access import gradio_request, operator_request

    request = operator_request(monkeypatch)
    _no_plan(monkeypatch)
    monkeypatch.setattr(me.packages, "start_export",
                        lambda form: {"success": False, "error": "Not here."})
    monkeypatch.setattr(me.training_manager, "cancel_job", lambda job_id: {"success": True})
    model = {"workspace": "lab-a", "key": KEY}
    acts = {
        "_export_open": lambda fn, c: fn(PAIR, KEY, request, c),
        "_export_changed": lambda fn, c: fn(True, request, c),
        "_export_named": lambda fn, c: fn(request, c),
        "_export_go": lambda fn, c: fn(PAIR, KEY, {"model": model}, True, False, False, "n",
                                       request, model, c),
        "_export_cancel": lambda fn, c: fn({"job_id": "j"}, request, c),
        "_export_close": lambda fn, c: fn({"job_id": "j"}, None, request, c),
        "_export_show": lambda fn, c: fn(SimpleNamespace(_data={"act": me.SHOW_ACT}), request, c),
        "_export_look": lambda fn, c: fn(SimpleNamespace(_data={"act": me.LOOK_ACT}), request, c),
    }
    for name, act in acts.items():
        clock = ml.ListClock.seeded(PAIR, KEY)
        began = clock.mark()
        act(_fn(demo, name), clock)
        assert clock.mark() != began, name
    monkeypatch.setenv("SHEPHERD_DEPLOYMENT_MODE", "M1")
    request = gradio_request(headers=[("x-forwarded-for", "203.0.113.7")])
    for name, act in acts.items():
        clock = ml.ListClock.seeded(PAIR, KEY)
        began = clock.mark()
        act(_fn(demo, name), clock)
        assert clock.mark() == began, name


def test_close_on_either_page_writes_the_one_record_both_pages_read(demo):
    """Review UX-7: Datasets' Close and Models' write the session's one record of what was
    closed (`PageContext.package_closed`), and each page's redraw reads that same record, so
    an export's end closed on Models no longer holds Datasets' details (and the reverse)."""
    from src.webui.components import datasets_packages as dp

    def fns(name, module):
        return [f for f in demo.fns.values()
                if f.name == name and getattr(f.fn, "__module__", "") == module.__name__]

    def ids(blocks):
        return {getattr(b, "_id", None) for b in blocks}

    (ds_close,), (mp_close,) = fns("_on_pkg_close", dp), fns("_export_close", me)
    shared = ids(ds_close.outputs) & ids(mp_close.outputs)
    assert len(shared) == 1
    readers = fns("_pkg_redraw", dp) + fns("_pkg_opening", dp) + fns("_export_redraw", me) \
        + fns("_export_opening", me)
    assert readers and all(shared <= ids(f.inputs) for f in readers)


def _page_fn(demo, name, module):
    """The handler `name` of `module`, whichever page of the app wired it."""
    found = {f.fn for f in demo.fns.values()
             if f.name == name and getattr(f.fn, "__module__", "") == module.__name__}
    assert len(found) == 1, (name, found)
    return found.pop()


def test_a_close_or_a_publish_on_one_page_leaves_the_other_pages_close_standing(
        demo, idle, monkeypatch):
    """Review RC-N1 (UX-7's rest): the two pages settle different jobs (Datasets the latest
    package job of either kind, Models the latest export), and what Close put away is kept
    per job, so neither page's Close, nor the import Datasets publishes, brings back an end
    the reader closed on the other page. The recheck's two sequences, through the handlers:
    (1) an export done and closed on Models, then an import published on Datasets, then a
    model picked: the aside stays closed; (2) a failed import closed on Datasets, then an
    older export's end closed on Models, then Datasets opened again: the details stay."""
    from src.webui.components import build_form as bf
    from src.webui.components import datasets_packages as dp
    from src.webui.components import datasets_page as dsp
    from tests.fixtures import package_states as ps
    from tests.fixtures.operator_access import operator_request

    request = operator_request(monkeypatch)
    operator = {"allowed": True, "reason": None}
    exported = ps.export_job("completed", ended=ps.now_stamp())
    published = ps.import_job("completed", ended=ps.now_stamp(), name="demo", action="reuse")
    failed = ps.import_job("failed", ended=ps.now_stamp())
    listing = {"workspace": "lab-a", "items": [ITEM]}
    ds_redraw, ds_opening = _page_fn(demo, "_pkg_redraw", dp), _page_fn(demo, "_pkg_opening", dp)
    ds_close = _page_fn(demo, "_on_pkg_close", dp)
    mp_close, mp_opening = _fn(demo, "_export_close"), _fn(demo, "_export_opening")

    def models_aside(closed):
        """Models' aside drawn for its latest export (this tab started it), then a pick."""
        drawn = me.draw(me.JOB, listing, None, pp.read_export_job(), None, FRESH, {},
                        allowed=True, touched=False, said=None, drawn={}).state["drawn"]
        return drawn, lambda record: mp_opening(listing, "other", me.CLOSED, exported["job_id"],
                                                record, {}, False, None, drawn, True, False,
                                                False, "", request)[0]

    def datasets(place, mine, closed, opening=False):
        fn = ds_opening if opening else ds_redraw
        return fn(bf.VIEW, dsp.read_datasets(), place, mine, closed, [], operator, None, {}, {},
                  "demo", None, "", False, False, "", request=request)

    # (1) Closed on Models; the import Datasets watched publishes; a model picked on Models.
    with ps.answering(monkeypatch, jobs={"package_export": exported,
                                         "package_import": published}):
        drawn, pick = models_aside(None)
        assert pick(None) == me.JOB
        _place, closed, _said = mp_close(drawn, None, request)
        assert pick(closed) == me.CLOSED
        out = datasets(dp.PACKAGE_JOB, published["job_id"], closed)
        assert out[0] == bf.DETAILS and out[4]["name"] == "demo"
        assert pick(out[1]) == me.CLOSED
    # (2) A failed import closed on Datasets; an older export's end closed on Models; then
    # Datasets opened again.
    with ps.answering(monkeypatch, jobs={"package_export": exported, "package_import": failed}):
        assert datasets(bf.DETAILS, failed["job_id"], None, opening=True)[0] == dp.PACKAGE_JOB
        out = datasets(dp.PACKAGE_JOB, failed["job_id"], None)
        _place, closed, _said = ds_close(out[-1], None, request=request)
        assert datasets(bf.DETAILS, failed["job_id"], closed, opening=True)[0] == bf.DETAILS
        drawn, pick = models_aside(closed)
        _place, closed, _said = mp_close(drawn, closed, request)
        assert pick(closed) == me.CLOSED
        assert datasets(bf.DETAILS, failed["job_id"], closed, opening=True)[0] == bf.DETAILS


def test_an_export_that_ends_at_once_is_handed_to_the_aside_at_the_next_tick(
        demo, monkeypatch, tmp_path):
    """Review RC-N2: an export that starts and ends between two slow ticks reaches the aside.
    The redraw writes what it drew (the slot held, the export running) as the poll's last
    sight, as Datasets' redraw does, so the next tick, the slot free, reads the export's end
    and hands it over; drawn again, the aside shows the end, and the tick after hands
    nothing."""
    from tests.fixtures import package_states as ps
    from tests.fixtures.operator_access import operator_request

    request = operator_request(monkeypatch)
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(tmp_path))
    ticks = [f for f in demo.fns.values() if f.name == "_export_poll"]
    assert len(ticks) == 1
    seen = ticks[0].inputs[1]
    redraws = [f for f in demo.fns.values() if f.name == "_export_redraw"
               and getattr(f.fn, "__module__", "") == me.__name__]
    assert redraws and all(seen in f.outputs for f in redraws)
    at = redraws[0].outputs.index(seen)
    lead = next(i for i, block in enumerate(redraws[0].outputs)
                if getattr(block, "elem_id", None) == "shep-mp-export-lead")
    redraw = redraws[0].fn
    running = ps.export_job("running", progress={"stage": "copying", "unit": "bytes",
                                                 "done": 1, "total": 2})
    done = ps.export_job("completed", ended=ps.now_stamp(),
                         progress={"stage": "published", "items": {}})
    listing = {"workspace": "lab-a", "items": [ITEM]}

    def drawn_now(place):
        return redraw(listing, None, place, running["job_id"], None, {}, False, None, {}, True,
                      False, False, "", request)

    # Export package pressed: the start's redraw draws the running export, the slot held.
    with ps.answering(monkeypatch, jobs={"package_export": running}, running=ps.slot_of(running)):
        out = drawn_now(me.JOB)
    assert out[0] == me.JOB and out[at]["busy"] is True
    # It ends at once: at the next tick the slot is free, and the end is handed over.
    with ps.answering(monkeypatch, jobs={"package_export": done}):
        sight, handoff = me._export_poll("models", out[at], request)
        assert sight["busy"] is False and "at" in handoff
        out = drawn_now(me.JOB)
        assert out[0] == me.JOB and "Exported" in str(out[lead])
        assert me._export_poll("models", out[at], request) == [gr.update(), gr.update()]


def test_show_it_in_models_hands_the_imported_model_over(demo, idle, monkeypatch, tmp_path):
    """Review UX-2: Datasets' "Show it in Models ›" hands the workspace and the first run the
    import added to Models (`PageContext.models_pick`); Models' opening reads that workspace,
    selects the run's latest save as a pick (its run unfolded by the selection), clears the
    hand-over and names the row its page focuses once drawn."""
    from src.webui.components import datasets_packages as dp
    from src.webui.components import datasets_page as dsp
    from tests.fixtures.operator_access import operator_request
    from tests.fixtures.package_states import import_job

    job = import_job("completed", name="demo", action="reuse", progress={"items": {
        f"run:gatv2/{FT2_RUN}": {"level": "added"}, "run:gatv2/other": {"level": "added"},
        f"run:gatv2/{FT1_RUN}": {"level": "already_here"}}})
    handed = dp.models_pick(job)
    assert handed == {"workspace": "demo", "run": f"gatv2/{FT2_RUN}"}
    assert dp.models_pick(import_job("completed", progress={"items": {}})) is None
    show = [f for f in demo.fns.values() if f.name == "_show_models"
            and getattr(f.fn, "__module__", "") == dsp.__name__]
    assert len(show) == 1
    new = dsp.fresh_line("demo", "<p>line</p>", handed)
    evt = type("E", (), {"_data": {"act": "show-models"}})()
    out = show[0].fn(new, evt)
    assert out[0] == handed and out[-1] == "models" and len(out) == 4
    assert show[0].fn(new, type("E", (), {"_data": {"act": "other"}})())[0] == gr.update()
    opening = [f for f in demo.fns.values() if f.name == "_open"
               and getattr(f.fn, "__module__", "") == mp.__name__]
    assert len(opening) == 1
    # The Workspace select names another listed workspace, which holds the same run: the one
    # handed over is the one read.
    both = tmp_path / "workspaces"
    shutil.copytree(idle["demo"], both / "demo")
    shutil.copytree(idle["lab"], both / "lab-a")
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(both))
    fold = {}
    out = opening[0].fn("lab-a", False, None, None, None, "", fold, mp.NEWEST, mp.ALL_TASKS,
                        mp.RECORDS, "idle", operator_request(monkeypatch), handed=handed)
    assert out[0]["workspace"] == "demo"
    assert str(out[1]).startswith(f"gatv2/{FT2_RUN}/")
    assert out[-2] is None and out[-1]["key"] == out[1]
    # Review RC-N5 (X14): the run handed over is unfolded with its pick, in the fold state the
    # list draws from.
    assert fold.get(ml.run_node(f"gatv2/{FT2_RUN}")) is True
    # Review RC-N5 (X13): a hand-over whose workspace is not the listing read (no longer
    # listed: the select's own is read instead, holding a run of the same name) picks nothing
    # there and focuses nothing; the hand-over is cleared all the same.
    gone = opening[0].fn("lab-a", False, None, None, None, "", {}, mp.NEWEST, mp.ALL_TASKS,
                         mp.RECORDS, "idle", operator_request(monkeypatch),
                         handed={**handed, "workspace": "gone"})
    assert gone[0]["workspace"] != "gone" and gone[1] in (None, "")
    assert gone[-2] is None and gone[-1] == gr.update()
    # Nothing handed: the opening reads the select's workspace, keeps its own selection and
    # touches neither.
    plain = opening[0].fn("lab-a", False, None, None, None, "", {}, mp.NEWEST, mp.ALL_TASKS,
                          mp.RECORDS, "idle", operator_request(monkeypatch))
    assert plain[0]["workspace"] == "lab-a"
    assert plain[-2] == gr.update() and plain[-1] == gr.update()


def test_cancel_sends_the_job_the_aside_drew(demo, monkeypatch):
    from tests.fixtures.operator_access import operator_request

    sent = []
    monkeypatch.setattr(me.training_manager, "cancel_job",
                        lambda job_id: sent.append(job_id) or {"success": True})
    cancel = _fn(demo, "_export_cancel")
    assert cancel({"job_id": "package_export-1"}, operator_request(monkeypatch)) is None
    assert sent == ["package_export-1"]


def test_the_foot_is_the_shared_bar_and_the_aside_hides_it(demo):
    """E.7, review UX-9 and LR3b (the E.7 foot onto LR2c's shared bar): Export's own line names
    Export alone, so it is drawn by Export, never from Load's edge. The foot's actions are one
    bar (``shep-bar``) of two groups, each a button followed by its words (``shep-beside``: beside
    it while one line holds both, else under it): Load with its reason, then Export with its
    phrase; each group moves to the next line whole; then the bar's note, a cause both share
    said once under both (no model chosen: `model_list`'s ``shared_with``, the skill's §9;
    said in Load's line it came before Export, which nothing described: checkpoint B's page
    walks). No grid of the page's own places them (its areas and the ``shep-beside-cell``
    measure are gone). The aside hides the foot while shown."""
    css = mp.PAGE_CSS
    assert "grid-template-areas" not in css[css.index("The detail's foot"):css.index("The export aside")]
    assert (":has(> .shep-model-aside:not(.hide):not(.hidden)) > .shep-model-foot "
            "{ display: none !important; }") in css

    def holding(elem_id):
        return next(b for b in demo.blocks.values()
                    if elem_id in [getattr(c, "elem_id", None) for c in getattr(b, "children", ())])

    groups = []
    for button, words in (("shep-models-research-load", "shep-models-research-reason"),
                          (me.EXPORT_ID, me.NOTE_ID)):
        group = holding(button)
        ids = [getattr(c, "elem_id", None) for c in group.children]
        assert "shep-grp" in group.elem_classes and ids == [button, words], ids
        assert "shep-beside" in group.children[1].elem_classes
        groups.append(group)
    bar = next(b for b in demo.blocks.values() if groups[0] in getattr(b, "children", ()))
    assert "shep-bar" in bar.elem_classes and list(bar.children[:2]) == groups
    shared = bar.children[2:]
    assert [c.elem_id for c in shared] == ["shep-models-research-shared"], shared
    assert "shep-bar-note" in shared[0].elem_classes
    foot = next(b for b in demo.blocks.values() if bar in getattr(b, "children", ()))
    assert "shep-model-foot" in foot.elem_classes
    ids = [getattr(c, "elem_id", None) for c in foot.children]
    assert ids[0] == "shep-mp-detail" and ids[-1] == "shep-models-research-note", ids


def test_loads_d8_line_names_load_alone_and_export_has_its_own():
    """Checkpoint A's question 1, the owner's (b) of 2026-12-09 (LR1's A3): read-only, Load's
    D8 phrase named Export too, so Export's words stood before it with Load's group between; each
    now has its phrase after it, naming it alone."""
    html = ml.load_reason_html(None, {"refused": True, "condition": "forwarded"},
                               control="shep-models-research-load")
    assert 'data-for="shep-models-research-load"' in html and me.EXPORT_ID not in html
    _button, line = me.foot_state({"refused": True}, None, allowed=False, slot=None,
                                  place=me.CLOSED)
    assert f'data-for="{me.EXPORT_ID}"' in line and "Operator controls only" in line


# =============================================================================
# In a browser
# =============================================================================
def test_every_models_package_state_has_no_layout_finding(tmp_path):
    """Each state of `tests.fixtures.models_states.VIEWS` at 1850 x 960 and 1280 x 720 (and
    960 x 1080 for the aside and the grey tree), operator, and a read-only viewer's Models:
    the shared walk's layout and UI rules find nothing, each fingerprint is drawn once, and
    the grey generations are no tab stop. The foot (the integration's FS-1 and its review's R1
    to R3, 2026-12-02; LR3b, the shared bar): it never scrolls sideways; each button's words
    stand beside it on its line or under it from its edge, never past the page's edge, and
    Export's group never stands between Load and its reason.
    Screenshots under ``SHEP_SHOTS`` when set."""
    pytest.importorskip("torch")
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import (
        READ_ONLY_HEADERS,
        UI_RULES_UNFOCUSED,
        layout_problems,
        node_with_playwright,
        repeat_problems,
        ui_problems,
        walk_ui,
    )
    from tests.fixtures import package_states as ps
    from tests.fixtures.models_states import VIEWS, build_world, use_state
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    shots = Path(os.environ.get("SHEP_SHOTS") or tmp_path / "shots")
    shots.mkdir(parents=True, exist_ok=True)
    sizes, tall = ((1850, 960), (1280, 720)), {"M2_aside", "M3_choices", "G1_grey"}
    # The grey generations, and each export box with its ⓘ: the box before the ⓘ in the
    # document (the order Tab takes; `test_webui_help.py`'s order walk leaves the aside out).
    grey_js = ("() => ({gone: [...document.querySelectorAll('.shep-fam-gone')].map((n) => "
               "[n.tabIndex, n.querySelectorAll('button, [tabindex]').length, "
               "getComputedStyle(n).cursor, getComputedStyle(n).borderTopStyle]), "
               "boxes: ['shep-mp-export-ancestors', 'shep-mp-export-results'].map((id) => {"
               " const el = document.getElementById(id); if (!el || !el.offsetParent) return null;"
               " const box = el.querySelector('input[type=checkbox]'),"
               " i = el.querySelector('button.shep-i[data-help=\"' + id + '\"]');"
               " return [!!box, !!i, !!(box && i && (box.compareDocumentPosition(i)"
               " & Node.DOCUMENT_POSITION_FOLLOWING))]; }).filter(Boolean),"
               # Review UX-1: each box opens a group; UX-6: the measured mark wholly inside its
               # table's wrap, the wrap at its start (never scrolled sideways to show it).
               " gaps: (" + ps.BOX_GAPS_JS + ")('#shep-mp-export-body'),"
               # FS-1 and its review: the foot's sideways overflow, and the boxes of Load, its
               # reason's row, Export and Export's own line, each [left, top, right, bottom].
               " foot: (() => { const f = document.querySelector('.shep-model-foot');"
               " if (!f || !f.getClientRects().length) return null;"
               " const box = (s) => { const e = f.querySelector(s);"
               " if (!e || !e.getClientRects().length) return null;"
               " const q = e.getBoundingClientRect(); return [q.left, q.top, q.right, q.bottom]; };"
               " return {over: f.scrollWidth - f.clientWidth, load: box('#shep-models-research-load'),"
               " reason: box('#shep-models-research-reason:has(.shep-reason)'),"
               " export: box('#shep-mp-export'), line: box('#shep-mp-export-note .shep-reason')}; })(),"
               " measured: [...document.querySelectorAll('.shep-rs-tbl .shep-measured')]"
               ".filter((m) => m.getClientRects().length).map((m) => {"
               " const w = m.closest('.shep-rs-wrap').getBoundingClientRect(),"
               " b = m.getBoundingClientRect();"
               " return [b.left >= w.left - 0.5 && b.right <= w.right + 0.5,"
               " m.closest('.shep-rs-wrap').scrollLeft]; })})")
    world = build_world(tmp_path / "world")
    seen = []
    with served(create_gradio_app(), **mount_options()) as base:
        page = base[:-len("gradio_api")]
        for tag, state, after, steps in VIEWS:
            stops = [{"size": [w, h], "page": "models", "tag": tag, "focus": False,
                      # A view brought into view (`reveal`) is brought there at every size.
                      "act": [{"top": True}, *steps] if n == 0
                      else [{"top": True}, *(s for s in steps if "reveal" in s)]}
                     for n, (w, h) in enumerate(sizes + (((960, 1080),) if tag in tall else ()))]
            folder = tmp_path / tag
            folder.mkdir()
            with use_state(state, world, after):
                seen += walk_ui(page, folder, stops, shots=shots, extra_js=grey_js)
        with use_state("idle", world):
            folder = tmp_path / "read-only"
            folder.mkdir()
            seen += walk_ui(page, folder, [{"size": list(size), "page": "models",
                                            "tag": "R1_readonly", "focus": False}
                                           for size in sizes],
                            shots=shots, headers=READ_ONLY_HEADERS)
    # No gate line is filtered out (the review of LR1): the old exemption dropped every line naming
    # the Results table's frame (``shep-rs-wrap``, ``td.shep-rs-name``), written for the old
    # sideways-scroll and row-height lines, and so hid the frame's restated gate rules (its rows'
    # identity, its cue, its keys and wheel, its slivers) on the one unit test that walks it, and
    # Recorded results' mode note drawn on the page (H1, LR3b). Each is a known base defect listed
    # in LR1_FINDINGS.md, and fails this test until its step fixes it. The repeats with their
    # reasons are visual review (`repeat_problems` returns no gate line and reports them).
    # Each box opens a group 16 to 24 px under the line above it: a shape (the PLAN's §5.2,
    # LR1f), reported with its stop's screenshot before the gate is asserted (the review of LR1:
    # recorded after it, a gate failure skipped the report); that the form's boxes are drawn and
    # measured stays asserted.
    from tests.fixtures.review import finding, record

    gaps = [(s, g) for s in seen if s.get("tag", "").startswith(("M2", "M3"))
            for g in (s["extra"].get("gaps") or [])]
    record([finding("shape-pin", f"a box {g} px under the line above it (16 to 24 px pinned)",
                    where=f"models {s.get('tag')} {s['size']}", stop=s)
            for s, g in gaps if g is not None and not 15.5 <= g <= 24.5])
    found = (layout_problems(seen, pages=("models",)) + ui_problems(seen, rules=UI_RULES_UNFOCUSED)
             + repeat_problems(seen))                      # no stop walks its focus (R2-PROBE-1)
    (shots / "findings.txt").write_text("\n".join(found), encoding="utf-8")
    assert found == [], "\n".join(found)
    assert gaps, seen
    grey = [s["extra"] for s in seen if s.get("tag", "").startswith("G")]
    assert grey and all(g["gone"] for g in grey)
    assert all(node == [-1, 0, "default", "dotted"] for g in grey for node in g["gone"])
    form = [s["extra"]["boxes"] for s in seen if s.get("tag", "").startswith(("M2", "M3"))]
    assert form and all(boxes == [[True, True, True]] * 2 for boxes in form), form
    # The integration's FS-1 and its review's R1 to R3 (2026-12-02), and LR3b (the foot onto the
    # shared bar): the foot never scrolls sideways (R2). Each button's words stand beside it on
    # its line or under it from its edge (the bar's rule; under 200 % text Load and its reason
    # were drawn two grid rows apart), and Export's group is never drawn between Load and its
    # reason (R1, R3): it follows them on their line or stands under them. Export's phrase with
    # no transfer folder set and its own longer line (its run being trained now) are tied to
    # Export alike.
    feet = {(s["tag"], s["size"]): s["extra"]["foot"] for s in seen
            if (s.get("extra") or {}).get("foot")}
    assert {"M0_no_transfer", "M0_live_run", "M1_foot"} <= {tag for tag, _ in feet}, feet
    assert all(abs(f["over"]) <= 0.5 for f in feet.values()), feet

    def tied(button, words):  # beside on its line, or under it from its edge
        beside = words[0] >= button[2] - 0.5 and words[1] < button[3] and words[3] > button[1]
        under = words[1] >= button[3] - 0.5 and abs(words[0] - button[0]) <= 0.5
        return beside or under

    for key, f in feet.items():
        if f["reason"] is not None:
            assert tied(f["load"], f["reason"]), (key, f)
            after = f["export"][0] >= f["reason"][2] - 0.5 and f["export"][1] < f["reason"][3]
            assert after or f["export"][1] >= f["reason"][3] - 0.5, (key, f)
    for size in ("1850x960", "1280x720"):
        for tag in ("M0_no_transfer", "M0_live_run"):
            f = feet[(tag, size)]
            assert f["line"] is not None and tied(f["export"], f["line"]), (tag, size, f)
    measured = {s["tag"]: s["extra"]["measured"] for s in seen
                if s.get("tag", "").startswith("T") and s["size"] == "1850x960"}
    assert set(measured) == {"T1_results", "T2_results_newest"}, measured
    assert all(marks and all(inside and left == 0 for inside, left in marks)
               for marks in measured.values()), measured


#: An operator's keyboard and hand-over round (review UX-2, UX-8): a package chosen with Enter
#: keeps the focus on its row; the import that published hands its model to Models through
#: "Show it in Models ›", which selects it and focuses its row; Close on Datasets' export form
#: and on Models' aside gives the focus back to the opener.
_FOCUS_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const base = process.argv[2], shots = process.argv[3];
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1850, height: 960 } });
  const out = {};
  const active = () => page.evaluate(() => { const a = document.activeElement;
    return a ? (a.id || a.getAttribute('data-key') || a.tagName) : null; });
  const until = (fn, arg) => page.waitForFunction(fn, arg, { timeout: 30000, polling: 100 });
  await page.goto(base);
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await page.click('#shep-tab-research-button', { force: true });
  await page.click('#shep-page-datasets-button', { force: true });
  await page.waitForSelector('#shep-ds-import:not([disabled])', { timeout: 60000 });
  await page.click('#shep-ds-import');
  const row = '#shep-ds-pkg-table tr[data-key="lab-a-disease-20261202"]';
  await page.waitForSelector(row);
  await page.focus(row);
  await page.keyboard.press('Enter');
  await page.waitForSelector('#shep-ds-pkg-target input', { state: 'visible' });
  await until(() => !!document.activeElement && document.activeElement !== document.body);
  out.picked = await active();
  await page.fill('#shep-ds-pkg-target input', 'lab-b');
  await page.waitForSelector('#shep-ds-pkg-go:not([disabled])');
  await page.click('#shep-ds-pkg-go');
  await page.waitForSelector('#shep-ds-details button[data-act="show-models"]', { timeout: 60000 });
  await page.click('#shep-ds-details button[data-act="show-models"]');
  await page.waitForSelector('#shep-models-research-rows tr.shep-on', { timeout: 60000 });
  await until(() => { const a = document.activeElement;
    return !!a && a.matches && a.matches('#shep-models-research-rows tr.shep-on'); });
  out.handed = await active();
  out.workspace = await page.$eval('#shep-models-research-workspace input', (e) => e.value);
  if (shots) { await page.screenshot({ path: shots + '/handed_models_1850.png' }); }
  await page.click('#shep-mp-export');
  await page.waitForSelector('#shep-mp-export-close', { state: 'visible' });
  await page.click('#shep-mp-export-close');
  await until(() => document.activeElement && document.activeElement.id === 'shep-mp-export');
  out.modelsClose = await active();
  await page.click('#shep-page-datasets-button', { force: true });
  await page.waitForSelector('#shep-ds-table tr[data-key="demo"]', { state: 'visible' });
  await page.click('#shep-ds-table tr[data-key="demo"] td:first-child');
  await page.waitForSelector('#shep-ds-export:not([disabled])');
  await page.click('#shep-ds-export');
  await page.waitForSelector('#shep-ds-pkg-hd [data-pkg="export"]');
  await page.click('#shep-ds-pkg-close');
  await until(() => document.activeElement && document.activeElement.id === 'shep-ds-export');
  out.datasetsClose = await active();
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_in_a_browser_the_focus_follows_a_pick_a_hand_over_and_a_close(tmp_path):
    """Review UX-2 and UX-8, on the real page: Enter on a package row chooses it and the focus
    stays on its row; the import that published, "Show it in Models ›" opens Models on its
    workspace with its model selected and that row focused; Close gives the focus back to the
    opener on both pages (never the page's body)."""
    pytest.importorskip("torch")
    from src.api.services import packages
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures import package_states as ps
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.models_states import FT2, build_world, use_state
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    world = build_world(tmp_path / "world")
    shots = Path(os.environ.get("SHEP_SHOTS") or tmp_path / "shots")
    shots.mkdir(parents=True, exist_ok=True)
    jobs = {}
    # Two packages, so none is chosen for the operator (I.12 item 2): Enter on a row draws the
    # form anew, its table the chosen package's alone, and the focus has a new row to follow.
    lab_a, newer = ps.item(ps.LAB_A), ps.item(ps.NEWER, "newer")

    def start_import(form):
        job = ps.import_job("completed", name="demo", action="reuse", ended=ps.now_stamp(),
                            progress={"items": {f"run:gatv2/{FT2}": {"level": "added"}}})
        jobs["package_import"] = {**job, "started": ps.now_stamp()}
        return {"success": True, "job_id": job["job_id"], "status": "completed", "error": None}

    with use_state("idle", world), pytest.MonkeyPatch.context() as mp:
        mp.setattr(packages, "start_import", start_import)
        with ps.answering(mp, packages_listed=ps.listing([lab_a, newer]),
                          previews={ps.LAB_A: ps.preview(lab_a, root=world["root"])},
                          facts=ps.folder()):
            from src.api.services.training_manager import training_manager

            exports = training_manager.last_job
            mp.setattr(training_manager, "last_job",
                       lambda kind: jobs.get(kind) if kind == "package_import" else exports(kind))
            with served(create_gradio_app(), **mount_options()) as base:
                seen = run_node(_FOCUS_JS, tmp_path, base[:-len("gradio_api")], str(shots),
                                timeout=600)
    assert seen["picked"] == ps.LAB_A, seen
    assert str(seen["handed"]).startswith(f"gatv2/{FT2}/") and seen["workspace"] == "demo", seen
    assert seen["modelsClose"] == me.EXPORT_ID and seen["datasetsClose"] == "shep-ds-export", seen


#: Review PK-R1 on the real page (Codex's `probe_export_race.py`, made a test): the export form
#: of one model is open; its results box is ticked, and the redraw that follows is held on the
#: server where it reads the plan's test results (a file handshake: ``arm`` before the tick,
#: ``entered`` once held, ``release`` to let it go); meanwhile, by the ``mode``, another model
#: is chosen and its form closes (``another``), or then the first model is chosen again
#: (``aba``, the review of ce5406a's RV-2), or Close is pressed (``close``, its RV-3); then the
#: held answer is let go and every request answered. What the page shows then is read; Export
#: package is pressed if it is offered, and then the form of the model selected now is opened
#: and exported. ``start_export`` records each form it is given.
_LATE_EXPORT_JS = r"""
const { chromium } = require('playwright');
const fs = require('fs');
const QUEUE_JS = __QUEUE_JS__;
const [base, dir, ft1, ft2, mode] = process.argv.slice(2);
const at = (name) => dir + '/' + name;
const sent = () => (fs.existsSync(at('submitted.json'))
  ? JSON.parse(fs.readFileSync(at('submitted.json'), 'utf8')) : []);
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1850, height: 960 }, deviceScaleFactor: 1 });
  page.setDefaultTimeout(30000);
  await page.addInitScript(QUEUE_JS);
  const frames = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const idle = async () => {
    await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
    await frames();
    await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
  };
  const until = async (name, what) => {
    const end = Date.now() + 60000;
    while (!fs.existsSync(at(name))) {
      if (Date.now() > end) { throw new Error(what); }
      await new Promise((r) => setTimeout(r, 20));
    }
  };
  const shown = () => page.evaluate(() => {
    const seen = (s) => { const e = document.querySelector(s); return !!e && e.getClientRects().length > 0; };
    const head = document.querySelector('#shep-mp-detail-hd h2[data-key]');
    return { aside: seen('#shep-models-research-aside'), go: seen('#shep-mp-export-go'),
             selected: head ? head.getAttribute('data-key') : null,
             line: (document.querySelector('#shep-mp-export-line') || { innerText: '' }).innerText.trim() };
  });
  const headIs = (run) => page.waitForFunction((r) => { const h = document.querySelector('#shep-mp-detail-hd h2[data-key]'); return !!h && h.getAttribute('data-key').includes(r + '/'); }, run);
  const out = {};
  await page.goto(base, { waitUntil: 'domcontentloaded' });
  await page.click('#shep-tab-research-button', { timeout: 60000 });
  await page.click('#shep-page-models-button');
  await page.waitForSelector('#shep-models-research-rows tr.shep-tree-run');
  await idle();
  for (const run of [ft2, ft1]) {
    await page.click(`tr.shep-tree-run[data-fold*="${run}"] button.shep-fold`);
    await page.waitForSelector(`tr[data-key*="${run}/last.pt"]`);
  }
  await page.click(`tr[data-key*="${ft2}/last.pt"] td:first-child`);
  await page.waitForSelector('#shep-mp-export:not([disabled])');
  await idle();
  await page.click('#shep-mp-export');
  await page.waitForSelector('#shep-mp-export-go:not([disabled])');
  await idle();
  // The results box ticked: its redraw reads the plan's test results, held there.
  fs.writeFileSync(at('arm'), '1');
  await page.click('#shep-mp-export-results input');
  await until('entered', 'the plan with test results was never read');
  if (mode === 'close') {
    // Close pressed meanwhile: its own drawing waits behind the held one.
    await page.click('#shep-mp-export-close');
    await until('closed', 'Close was never handled');
  } else {
    // Another model chosen meanwhile: the form for the one before closes, drawn so.
    await page.click(`tr[data-key*="${ft1}/last.pt"] td:first-child`);
    await page.waitForSelector('#shep-mp-export-close', { state: 'hidden' });
    await headIs(ft1);
    if (mode === 'aba') {
      // And the first one chosen again: its form stays closed.
      await page.click(`tr[data-key*="${ft2}/last.pt"] td:first-child`);
      await headIs(ft2);
    }
  }
  out.during = await shown();
  // The held answer let go, then everything answered.
  fs.writeFileSync(at('release'), '1');
  await idle();
  out.after = await shown();
  if (out.after.go) {
    // Export package where it is offered now.
    await page.click('#shep-mp-export-go');
    await idle();
    out.pressed = await shown();
  }
  out.stale = sent();
  if (!out.after.aside) {
    // The form of the model selected now, opened and exported.
    await page.click('#shep-mp-export');
    await page.waitForSelector('#shep-mp-export-go:not([disabled])');
    await idle();
    await page.click('#shep-mp-export-go');
    await idle();
    out.exported = sent();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.mark.parametrize("mode", ["another", "aba", "close"])
def test_a_late_drawing_never_reopens_the_previous_models_export_form_in_a_browser(
        world, tmp_path, mode):
    """Review PK-R1 (an answer that comes late never draws an older state, G07): with the
    export form of one model open, a redraw held where it reads the plan's test results and
    meanwhile another model chosen (``another``), or another and then the first again
    (``aba``), or Close pressed (``close``), the held answer, once let go, draws nothing: the
    form stays closed and no Export package is offered, so nothing is submitted with the old
    boxes; the form of the model selected now exports that model, the request carrying the
    model the page shows (`SHOWN_ID`). At aadf4a8 the held answer reopened the previous
    model's form and Export package submitted it (``another``); at ce5406a it reopened the
    first model's form with its results box ticked (``aba``) and drew the form again over
    Close (``close``), and Export package submitted it with its test results."""
    import dataclasses
    import json
    import time

    from src.api.services import packages
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.models_states import FT1, FT2, use_state
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    arm, entered, release = (tmp_path / name for name in ("arm", "entered", "release"))
    submitted = tmp_path / "submitted.json"
    real = packages._results_plan

    def held(*args, **kwargs):
        # The redraw has read its inputs; it waits here once armed, until let go.
        if arm.exists() and not entered.exists():
            entered.write_text("in")
            deadline = time.monotonic() + 90
            while not release.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("the held plan was never let go")
                time.sleep(0.01)
        return real(*args, **kwargs)

    def start(form):
        found = json.loads(submitted.read_text()) if submitted.exists() else []
        submitted.write_text(json.dumps(found + [dataclasses.asdict(form)]))
        return {"success": False, "error": "Recorded by the test: nothing was started."}

    real_close = me.pp.closing

    def closing(*args, **kwargs):
        # Close's own handler has run (its drawing waits behind the held one).
        (tmp_path / "closed").write_text("closed")
        return real_close(*args, **kwargs)

    script = _LATE_EXPORT_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
    with use_state("idle", world), pytest.MonkeyPatch.context() as mp:
        mp.setattr(packages, "_results_plan", held)
        mp.setattr(packages, "start_export", start)
        mp.setattr(me.pp, "closing", closing)
        with served(create_gradio_app(), **mount_options()) as base:
            try:
                seen = run_node(script, tmp_path, base[:-len("gradio_api")], str(tmp_path), FT1,
                                FT2, mode)
            finally:
                release.write_text("release")
    now = f"gatv2/{FT1 if mode == 'another' else FT2}/last.pt"
    if mode != "close":
        assert seen["during"]["selected"] == now and not seen["during"]["aside"], seen
    # Let go, the held answer drew nothing: the form stays closed, nothing is offered.
    assert seen["after"]["selected"] == now, seen
    assert not seen["after"]["aside"] and not seen["after"]["go"], seen
    assert seen["stale"] == [], seen
    # The form of the model selected now exports that model, and only it, with its boxes fresh.
    assert [form["model"]["key"] for form in seen["exported"]] == [now], seen
    assert [form["include_results"] for form in seen["exported"]] == [False], seen


#: BACKLOG 98 on the real page (Codex's recheck of 36c4f4d, item 4): A (the last fine-tune's latest
#: save) chosen, its export running in the aside, then failing (the runner's answer once Cancel
#: export is pressed); B (its parent run's latest save) chosen in the list; another workspace
#: listed (nothing of A there, nothing selected); Export again pressed once. At each step the
#: selection in the list, the aside's lead, what goes, the footer's line and Export again are
#: read; ``start_export`` records the forms it is given; a dialog, had one opened, is recorded
#: and dismissed. With a ``shots`` folder, each step at 1850 x 960 and 1280 x 720; with a
#: ``video`` folder, the run recorded, paced for a person.
_RETRY_EXPORT_JS = r"""
const { chromium } = require('playwright');
const fs = require('fs');
const QUEUE_JS = __QUEUE_JS__;
const [base, dir, ft1, ft2, other, shots, video] = process.argv.slice(2);
const at = (name) => dir + '/' + name;
const sent = () => (fs.existsSync(at('submitted.json'))
  ? JSON.parse(fs.readFileSync(at('submitted.json'), 'utf8')) : []);
(async () => {
  const browser = await chromium.launch();
  const context = await browser.newContext({
    viewport: { width: 1850, height: 960 }, deviceScaleFactor: 1,
    ...(video ? { recordVideo: { dir: video, size: { width: 1850, height: 960 } } } : {}) });
  const page = await context.newPage();
  page.setDefaultTimeout(30000);
  const dialogs = [];
  page.on('dialog', (d) => { dialogs.push(d.message()); d.dismiss().catch(() => {}); });
  await page.addInitScript(QUEUE_JS);
  const frames = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const idle = async () => {
    await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
    await frames();
    await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
  };
  const pause = (ms) => (video ? page.waitForTimeout(ms) : Promise.resolve());
  const panel = () => page.evaluate(() => {
    const seen = (s) => { const e = document.querySelector(s); return !!e && e.getClientRects().length > 0; };
    const text = (s) => { const e = document.querySelector(s);
      return e && e.getClientRects().length ? e.innerText.replace(/\s+/g, ' ').trim() : ''; };
    const row = document.querySelector('#shep-models-research-rows tr.shep-on[data-key]');
    const go = document.querySelector('#shep-mp-export-go');
    const ws = document.querySelector('#shep-models-research-workspace input');
    return { selected: row ? row.getAttribute('data-key') : null,
             workspace: ws ? ws.value : null, lead: text('#shep-mp-export-lead'),
             goes: text('#shep-mp-export-goes'), line: text('#shep-mp-export-line'),
             go: go && seen('#shep-mp-export-go') ? go.innerText.trim() : null,
             goEnabled: !!go && !go.disabled };
  });
  const shot = async (name) => {
    if (!shots) { return; }
    for (const [w, h] of [[1850, 960], [1280, 720]]) {
      await page.setViewportSize({ width: w, height: h });
      await idle();
      await page.screenshot({ path: `${shots}/${name}_${w}x${h}.png` });
    }
    await page.setViewportSize({ width: 1850, height: 960 });
    await idle();
  };
  const pick = async (run) => {
    const row = `tr[data-key*="${run}/last.pt"]`;
    if (!(await page.isVisible(row))) {
      await page.click(`tr.shep-tree-run[data-fold*="${run}"] button.shep-fold`);
      await page.waitForSelector(row);
    }
    await page.click(`${row} td:first-child`);
    await page.waitForFunction((r) => { const h = document.querySelector('#shep-models-research-rows tr.shep-on[data-key]');
      return !!h && h.getAttribute('data-key').includes(r + '/'); }, run);
    await idle();
  };
  const out = {};
  await page.goto(base, { waitUntil: 'domcontentloaded' });
  await page.click('#shep-tab-research-button', { timeout: 60000 });
  await page.click('#shep-page-models-button');
  await page.waitForSelector('#shep-models-research-rows tr.shep-tree-run');
  await idle();
  // A (the last fine-tune's latest save) chosen; its export runs, shown in the aside.
  await pick(ft2);
  await page.waitForSelector('#shep-mp-export-cancel', { state: 'visible' });
  await pause(800);
  // The export fails (the runner's answer once Cancel export is pressed: a failed end).
  await page.click('#shep-mp-export-cancel');
  await page.waitForSelector('#shep-mp-export-lead .shep-st-error', { state: 'visible' });
  await idle();
  out.failed = await panel();
  await pause(1200);
  // B chosen in the list: the aside still shows A's ended export.
  await pick(ft1);
  out.other = await panel();
  await shot('item4_B_selected');
  await pause(1500);
  if (other) {
    // Another workspace listed: nothing of A is selected there.
    const input = '#shep-models-research-workspace input';
    await page.click(input);
    const list = await page.getAttribute(input, 'aria-controls');
    await page.locator(`#${list} [role=option]`, { hasText: other }).first().click();
    await page.waitForFunction((w) => { const e = document.querySelector('#shep-models-research-workspace input');
      return !!e && e.value === w; }, other);
    await idle();
    out.elsewhere = await panel();
    await shot('item4_other_workspace');
    await pause(1500);
  }
  // Export again: pressed once, no question asked.
  await page.click('#shep-mp-export-go');
  await idle();
  await pause(1500);
  out.after = await panel();
  out.submitted = sent();
  out.dialogs = dialogs;
  await shot('item4_after_export_again');
  console.log(JSON.stringify(out));
  await context.close();
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def retry_in_a_browser(world: dict, folder: Path, *, shots: str = "", video: str = "") -> dict:
    """**Run `_RETRY_EXPORT_JS` against the real dashboard** in `world`
    (`models_states.build_world`, a second workspace ``demo-b`` added beside ``demo`` with its
    base run only), the runner's answers stood in: the latest export running, failed once
    Cancel export is pressed, and running again for the form Export again sends (each form
    recorded in ``submitted.json``)."""
    import dataclasses

    from src.api.services import packages
    from src.api.services.training_manager import training_manager
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, run_node
    from tests.fixtures.models_states import BASE, FT1, FT2, runner_answers, use_state
    from tests.fixtures.served_page import served

    other = world["root"] / "demo-b"
    if not other.exists():
        shutil.copytree(world["demo"], other, ignore=shutil.ignore_patterns("runs"))
        shutil.copytree(world["demo"] / "runs" / "gatv2" / BASE, other / "runs" / "gatv2" / BASE)
    submitted = folder / "submitted.json"
    jobs, slots = runner_answers("running", world)
    box = {"jobs": dict(jobs), "slots": list(slots)}

    def cancel(job_id):
        ended, _slots = runner_answers("failed", world)
        box["jobs"], box["slots"] = dict(ended), []
        return {"success": True, "job_id": job_id}

    def start(form):
        found = json.loads(submitted.read_text()) if submitted.exists() else []
        submitted.write_text(json.dumps(found + [dataclasses.asdict(form)]))
        running, slot = runner_answers("running", world)
        job = {**running["package_export"], "job_id": "package_export-20261207-090000-cd34ef"}
        job["inputs"] = {**job["inputs"], "workspace": form.workspace, "package": form.name,
                         "model": {**job["inputs"]["model"], "workspace": form.model.workspace,
                                   "key": form.model.key}}
        box["jobs"], box["slots"] = {"package_export": job}, [{**slot[0], "job_id": job["job_id"]}]
        return {"success": True, "job_id": job["job_id"]}

    script = _RETRY_EXPORT_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
    with use_state("idle", world), pytest.MonkeyPatch.context() as mp:
        real = training_manager.last_job
        mp.setattr(training_manager, "last_job",
                   lambda kind: box["jobs"].get(kind) if kind == "package_export" else real(kind))
        mp.setattr(training_manager, "running_jobs", lambda: list(box["slots"]))
        mp.setattr(training_manager, "cancel_job", cancel)
        mp.setattr(packages, "start_export", start)
        with served(create_gradio_app(), **mount_options()) as base:
            return run_node(script, folder, base[:-len("gradio_api")], str(folder), FT1, FT2,
                            other.name, shots, video, timeout=600)


def test_export_again_names_and_retries_the_failed_exports_model_in_a_browser(tmp_path):
    """BACKLOG 98 on the real page (Codex's recheck of 36c4f4d, item 4): A's export fails; with B
    chosen in the list, and then with another workspace listed and nothing selected, the aside
    opens "Export again retries the previous export" and names A by its run's words, its file
    and its fingerprint as recorded (the list's Fingerprint column's 12 hex digits for A, the
    review of 0b1ce7c, RV-7), with its whole run as what goes and A's workspace, never B; Export
    again, pressed once, with no
    dialog, starts A's export as recorded (its workspace, its key, its boxes and name), and the
    aside then shows that export running. Screenshots under ``SHEP_SHOTS`` when set."""
    pytest.importorskip("torch")
    from tests.fixtures.browser import node_with_playwright
    from tests.fixtures.models_states import FT1, FT2, build_world

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    shots = os.environ.get("SHEP_SHOTS") or ""
    world = build_world(tmp_path / "world")
    seen = retry_in_a_browser(world, tmp_path, shots=shots)
    a = r.run_words("gatv2", FT2, fit=False)
    fingerprint = world["shas"][(FT2, "last.pt")][:12]
    b = r.run_words("gatv2", FT1, fit=False)
    assert seen["failed"]["lead"].startswith("✕ Not exported:"), seen
    assert seen["other"]["selected"] == f"gatv2/{FT1}/last.pt", seen
    assert seen["elsewhere"]["workspace"] == "demo-b" and seen["elsewhere"]["selected"] is None, seen
    for step in ("failed", "other", "elsewhere"):
        goes = seen[step]["goes"]
        assert goes.startswith(pp.RETRYING) and f"{a}, last.pt" in goes, (step, goes)
        assert fingerprint in goes and b not in goes, (step, goes)
        assert "Its whole run: 2 saved files and its training logs" in goes, (step, goes)
        assert "demo, always included" in goes, (step, goes)
        assert seen[step]["go"] == pp.EXPORT_AGAIN and seen[step]["goEnabled"], (step, seen[step])
    assert seen["dialogs"] == [], seen
    assert seen["submitted"] == [{
        "workspace": "demo", "name": "demo-disease-20261202", "include_sources": False,
        # With the fingerprint A's export recorded, the one model it retries
        # (KI-EXPORT-RETRY-IDENTITY).
        "model": {"workspace": "demo", "key": f"gatv2/{FT2}/last.pt",
                  "sha256": world["shas"][(FT2, "last.pt")]},
        "include_ancestors": False, "include_results": True}], seen
    assert "Exporting" in seen["after"]["lead"] and seen["after"]["go"] is None, seen
