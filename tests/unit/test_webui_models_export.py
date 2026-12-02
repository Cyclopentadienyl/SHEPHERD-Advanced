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
  style sheet's foot grid and aside rule;
- **in a browser**: every state at the owner's window and the display floor
  (and 960 x 1080 for the aside and the grey tree), the shared walk's layout and
  UI rules at zero, the grey nodes no tab stop.

Module: tests/unit/test_webui_models_export.py
"""
from __future__ import annotations

import html as html_lib
import os
import re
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
    assert '<span class="shep-nowrap">2026-11-28 10:15</span>' in node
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


def test_results_state_cell_says_where_measured_by_the_one_builder():
    from src.api.services import results as service
    from src.webui.components import results_segment as rs

    row = {"report": service.REPORT_KEPT, "registered": "registered", "group": {}}
    assert "Measured on another server" in _text(rs._state_cell({**row, **ROW_ELSEWHERE}))
    assert "shep-measured" in rs._state_cell({**row, **ROW_ELSEWHERE})
    assert "Where measured: cannot be verified" in _text(rs._state_cell(
        {**row, **ROW_UNVERIFIED}))
    assert "Where measured: cannot be verified" in _text(rs._state_cell(row))
    assert "Measured" not in _text(rs._state_cell({**row, **ROW_HERE}))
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
        cell = _text(rs._state_cell(row))
        if row.get("measured") == "another_server":
            assert cell.endswith("Measured on another server") and PACKAGE not in cell, cell
            fields = {f.label: f.value for f in rs._fields(row)}
            assert f"On another server: package {PACKAGE}, imported " in _text(
                fields["Measured"])
        else:
            assert "Measured" not in cell and "cannot be verified" not in cell, cell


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


# =============================================================================
# The export (E.6, E.7, I.6.1, I.12)
# =============================================================================
def test_the_foot_says_its_own_causes_and_leaves_the_shared_ones_to_loads_line(monkeypatch):
    monkeypatch.setattr(me, "setting_notice", lambda setting: None)
    monkeypatch.setattr(me.training_manager, "writing_run_dirs", lambda: ())
    listing = {"workspace": "lab-a", "items": [ITEM]}
    button, line = me.foot_state({"refused": True}, None, allowed=False, slot=None, place=me.CLOSED)
    assert button["interactive"] is False and button["value"].startswith("🔒") and line == ""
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
    monkeypatch.setattr(me, "setting_notice", lambda setting: None)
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


def test_the_foot_says_the_transfer_folders_phrase(monkeypatch):
    from src.config import server_settings

    monkeypatch.delenv("SHEPHERD_TRANSFER_DIR", raising=False)
    monkeypatch.setattr(me.training_manager, "writing_run_dirs", lambda: ())
    assert me.setting_notice(server_settings.transfer_directory()) is not None
    _button, line = me.foot_state({"items": [ITEM]}, ITEM, allowed=True, slot=None,
                                  place=me.CLOSED)
    assert 'class="shep-why"' in line and f'data-for="{me.EXPORT_ID}"' in line


def test_the_aside_settles_by_d8_the_job_and_close():
    running = {"job_id": "j1", "status": "running"}
    done = {"job_id": "j1", "status": "completed"}
    failed = {"job_id": "j1", "status": "failed"}
    s = me.settle
    assert s(me.FORM, running, None, None, allowed=False, opening=True) == me.CLOSED
    assert s(me.CLOSED, running, None, None, allowed=True, opening=True) == me.JOB
    assert s(me.FORM, running, None, None, allowed=True, opening=False) == me.FORM
    assert s(me.JOB, done, None, None, allowed=True, opening=False) == me.JOB
    assert s(me.JOB, done, None, "j1", allowed=True, opening=False) == me.CLOSED
    assert s(me.CLOSED, done, None, None, allowed=True, opening=True) == me.CLOSED
    assert s(me.CLOSED, failed, "j1", None, allowed=True, opening=True) == me.JOB
    assert s(me.FORM, None, None, None, allowed=True, opening=True) == me.FORM
    assert s(me.JOB, None, None, None, allowed=True, opening=False) == me.CLOSED


def test_an_ended_exports_form_is_its_record_as_submitted():
    job = {"inputs": {"workspace": "demo", "package": "p-1", "include_sources": True,
                      "include_ancestors": False, "include_results": True,
                      "model": {"workspace": "demo", "key": "gatv2/r/last.pt"}}}
    assert me.recorded_values(job) == {"name": "p-1", "ancestors": False, "results": True,
                                       "sources": True}
    assert me.job_model(job) == {"workspace": "demo", "key": "gatv2/r/last.pt"}
    form = me.form_of(me.job_model(job), me.recorded_values(job))
    assert (form.workspace, form.model.key, form.include_ancestors, form.include_results) == (
        "demo", "gatv2/r/last.pt", False, True)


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


def test_a_refusal_from_a_start_replaces_the_need_line(idle):
    parts, _cache = _parts(FRESH, said="The drive was removed. Nothing was started.")
    assert parts["beside"] == "" and "✕ The drive was removed." in _text(parts["ftline"])


def test_a_read_only_request_gets_the_lock_beside_export_package(idle):
    parts, _cache = _parts(FRESH, allowed=False)
    assert parts["go"]["interactive"] is False and parts["go"]["value"].startswith("🔒")
    assert "Operator controls only" in _text(parts["beside"])


def test_a_name_the_folder_holds_is_refused_once_touched(idle):
    (idle["transfer"] / "demo-disease-20261202").mkdir(exist_ok=True)
    try:
        parts, _cache = _parts(FRESH)
        assert parts["go"]["interactive"] is False
        assert _text(parts["ftline"]) == "○ Choose a new name first."
    finally:
        (idle["transfer"] / "demo-disease-20261202").rmdir()


def test_the_job_is_drawn_in_the_aside_with_its_ends(idle):
    from tests.fixtures.models_states import runner_answers

    listing = {"workspace": "demo", "items": []}
    job = runner_answers("running", idle)[0]["package_export"]
    drawing = me.draw(me.JOB, listing, None, job, {"kind": pp.EXPORT_KIND}, FRESH, {},
                      allowed=True, touched=False, said=None, drawn={})
    assert pp.EXPORT_JOB_TITLE in drawing.updates["hd"]
    assert "312 MB of 674 MB" in _text(drawing.updates["lead"])
    assert drawing.updates["cancel"]["visible"] is True
    assert pp.CANCEL_EXPORT_NOTE in drawing.updates["ftline"]
    assert drawing.state["drawn"]["job_id"] == job["job_id"]
    done = runner_answers("done", idle)[0]["package_export"]
    drawing = me.draw(me.JOB, listing, None, done, None, FRESH, {}, allowed=True,
                      touched=False, said=None, drawn={})
    said = _text(drawing.updates["lead"])
    assert said.startswith("● Exported at 07:44 UTC as demo-disease-20261202.")
    assert pp.NEXT_SERVER in said and pp.EJECT in said and pp.RESULTS_DUTY in said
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


def test_cancel_sends_the_job_the_aside_drew(demo, monkeypatch):
    from tests.fixtures.operator_access import operator_request

    sent = []
    monkeypatch.setattr(me.training_manager, "cancel_job",
                        lambda job_id: sent.append(job_id) or {"success": True})
    cancel = _fn(demo, "_export_cancel")
    assert cancel({"job_id": "package_export-1"}, operator_request(monkeypatch)) is None
    assert sent == ["package_export-1"]


def test_the_page_style_sheet_draws_the_foot_grid_and_hides_the_foot_under_the_aside():
    css = mp.PAGE_CSS
    assert '"detail detail" "load export" "reason reason" "xreason xreason" "note note"' in css
    assert (":has(> .shep-model-aside:not(.hide):not(.hidden)) > .shep-model-foot "
            "{ display: none !important; }") in css
    assert "#shep-mp-export { grid-area: export;" in css
    assert "#shep-mp-export-note { grid-area: xreason;" in css


def test_loads_d8_line_names_export_too():
    html = ml.load_reason_html(None, {"refused": True, "condition": "forwarded"},
                               control="shep-models-research-load", also=(me.EXPORT_ID,))
    assert f'data-for="shep-models-research-load {me.EXPORT_ID}"' in html
    gpu = ml.load_reason_html(None, {"no_gpu": True}, control="shep-models-research-load",
                              also=(me.EXPORT_ID,))
    assert me.EXPORT_ID not in gpu


# =============================================================================
# In a browser
# =============================================================================
def test_every_models_package_state_has_no_layout_finding(tmp_path):
    """Each state of `tests.fixtures.models_states.VIEWS` at 1850 x 960 and 1280 x 720 (and
    960 x 1080 for the aside and the grey tree), operator, and a read-only viewer's Models:
    the shared walk's layout and UI rules find nothing, each fingerprint is drawn once, and
    the grey generations are no tab stop. Screenshots under ``SHEP_SHOTS`` when set."""
    pytest.importorskip("torch")
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import (
        READ_ONLY_HEADERS,
        layout_problems,
        node_with_playwright,
        repeat_problems,
        ui_problems,
        walk_ui,
    )
    from tests.fixtures.models_states import FT2, VIEWS, build_world, use_state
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
               " & Node.DOCUMENT_POSITION_FOLLOWING))]; }).filter(Boolean)})")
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
    # Older than this lane, and drawn here only because this world keeps results (no walk drew a
    # Models record or a Results table with rows before): Recorded results' mode note is the
    # measurement's help text drawn on the page (`models_page.records_block_html`); the selected
    # model's 12 hex is said again inside the run ids the records and the Results table name
    # (a run id embeds its checkpoint's digest); the Results table scrolls sideways in its own
    # wrap, its result names break after their " · " and its rows are as tall as their longest
    # cell (`results_segment`, "as built" in the mockups' README). Each is an open point of the
    # lane's report, never one of its findings.
    model = world["shas"][(FT2, "last.pt")][:12]

    def older(problem):
        return (("help-on-page" in problem
                 and "A score from the finetuned model's disea" in problem)
                or "shep-rs-wrap" in problem or "td.shep-rs-name" in problem
                or problem.endswith(f"fingerprint {model} said 2 times")
                or (" T1_results: " in problem and problem.endswith(f"{model} said 3 times")))

    found = [p for p in (layout_problems(seen, pages=("models",)) + ui_problems(seen)
                         + repeat_problems(seen)) if not older(p)]
    (shots / "findings.txt").write_text("\n".join(found), encoding="utf-8")
    assert found == [], "\n".join(found)
    grey = [s["extra"] for s in seen if s.get("tag", "").startswith("G")]
    assert grey and all(g["gone"] for g in grey)
    assert all(node == [-1, 0, "default", "dotted"] for g in grey for node in g["gone"])
    form = [s["extra"]["boxes"] for s in seen if s.get("tag", "").startswith(("M2", "M3"))]
    assert form and all(boxes == [[True, True, True]] * 2 for boxes in form), form
