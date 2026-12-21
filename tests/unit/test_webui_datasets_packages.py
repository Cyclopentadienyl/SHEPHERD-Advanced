"""
Datasets › Workspaces: Import package…, Export… and the package jobs (lane P5-D)
================================================================================
`src/webui/components/datasets_packages.py`, its openers in `datasets_page.py` and the
build's shared place (`build_form.py`), as `docs/working/packages/SPEC.md` §E, §I.6.3 and
§I.12 say. What these pin:

- **the openers' lines** (E.1, E.4, I.12 item 22): a cause New workspace… and Import
  package… share is one line naming both; the transfer folder's phrase is Import's own; a
  transfer folder not there now dims neither; Export… says only its own causes, Use's line
  naming both for the causes they share; "Show it ›" for a package job;
- **the import form** (E.2, I.6.3, I.12): the table (Holds, "○ Not read", the size, the
  state's mark and word; escaped), one package preselected only alone and complete, the
  empty states by cause each closed by Look again, the chosen package kept as one row, the
  preview in the order of its decisions, the same dataset's relation instead of its
  fingerprint, a taken suggestion at once with the field empty, the results box by case
  (unticked by default), the need lines in their order, the leads of a package that is not
  complete;
- **the export form** (E.5, I.12): its rows in order, Size after the box, the transfer
  folder by its names, the need line;
- **the jobs** (E.3, E.6): `settle` (a busy job wins, a published import gives way, a
  published export stays, an unfinished one comes back the day it ended, Close is
  respected, a later-ended build keeps the place), the build leaving the package places
  alone, Cancel carrying the drawn id, the start submitting the form as drawn by listed
  names, a published import's outcome and Imported (UTC) row;
- **D8 first in every handler**, a read-only request getting locks, no form and no package
  listed or previewed;
- **the tick** handing a change of a package job to the panel alone, on Workspaces only;
- **no row marked** while the import form or a package job holds the place.

Browser checks (wiring and layout, under the lanes' shared slot) are at the end.

Module: tests/unit/test_webui_datasets_packages.py
"""
from __future__ import annotations

import html as htmllib
import os
import re
import shutil
from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")

from src.webui.components import build_form as bf  # noqa: E402
from src.webui.components import datasets_packages as dp  # noqa: E402
from src.webui.components import datasets_page as dsp  # noqa: E402
from src.webui.components import package_panel as pp  # noqa: E402
from src.webui.components import renderers as r  # noqa: E402
from tests.fixtures import package_states as ps  # noqa: E402

ODD = "<img src=x onerror=1>"
OPERATOR = {"allowed": True, "reason": None}
READ_ONLY = {"allowed": False, "reason": "forwarded by a proxy"}
#: `datasets_packages.draw`'s components by name, in its order (which panel shows and the
#: openers are the page's one step, `datasets_page.column_updates`).
DRAWN = ("head", "lead", "imp", "target", "target_note", "results", "results_note", "exp",
         "sources", "sources_note", "size", "name", "name_note", "rest", "go", "cancel", "close",
         "foot", "drawn")
assert len(DRAWN) == dp.DRAWN
#: `datasets_page.column_updates`' components by name, in its order.
COLUMN = ("details", "build", "panel", "new", "new_note", "both_note", "import", "import_note",
          "export", "export_note")


#: Tags that end a block of words (a line, a cell, a row's key or value, a button).
_BLOCK = re.compile(r"</?(?:p|div|dt|dd|td|th|tr|li|h2|h3|summary|button|ol|ul|dl|table|thead|"
                    r"tbody)\b[^>]*>|<span class=\"shep-panel-right\">")


def _text(markup) -> str:
    """The words a reader sees, a space between blocks, none inside a name's pieces."""
    text = re.sub(r"<[^>]+>", "", _BLOCK.sub(" ", str(markup)))
    return " ".join(htmllib.unescape(text).replace("\N{NO-BREAK SPACE}", " ").split())


@pytest.fixture(scope="module")
def demo_workspace(tmp_path_factory):
    from tests.fixtures.registered_cohort import write_demo_workspace

    return write_demo_workspace(tmp_path_factory.mktemp("pkws") / "demo")


@pytest.fixture
def world(demo_workspace, tmp_path, monkeypatch):
    """A workspaces root holding `demo`, a transfer folder and a source files folder, in
    effect; nothing served; no job."""
    root, transfer, sources = tmp_path / "root", tmp_path / "transfer", tmp_path / "sources"
    for folder in (root, transfer, sources):
        folder.mkdir()
    shutil.copytree(demo_workspace, root / "demo")
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(transfer))
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(sources))
    monkeypatch.delenv("SHEPHERD_REGISTRY", raising=False)
    monkeypatch.setattr(dsp, "read_status", lambda: (None, "x"))
    from src.api.services.training_manager import training_manager

    monkeypatch.setattr(training_manager, "last_job", lambda kind: None)
    monkeypatch.setattr(training_manager, "running_jobs", lambda: [])
    monkeypatch.setattr(training_manager, "busy_reason", lambda resource="gpu": None)
    return {"root": root, "transfer": transfer, "sources": sources}


def _draw(data, place, *, job=None, slot=None, read=None, values=None, touched=(),
          access=OPERATOR, said=None, selected="demo", fill=True):
    out = dp.draw(bf.VIEW, data, place, job, slot, read or {}, values or {}, list(touched),
                  access, said, selected, fill=fill)
    return dict(zip(DRAWN, out, strict=True))


def _three(world_root):
    a = ps.item(ps.LAB_A)
    b = ps.item(ps.INCOMPLETE, "incomplete", contents="workspace", runs=0, results=0,
                missing=tuple(f"workspace/f{i}.json" for i in range(7)), files=14)
    c = ps.item(ps.NEWER, "newer")
    return a, b, c


# ---------------------------------------------------------------------------- the openers
def test_a_cause_both_list_openers_share_is_one_line_naming_both(world):
    """E.1: D8 and the workspaces folder dim New workspace… and Import package… with one line,
    New workspace…'s, naming both controls (``data-for``); the data slot too while nothing
    dims Import package… first; Import package…'s own line says nothing then."""
    data = dsp.read_datasets()
    for access in (READ_ONLY,):
        new, line = bf.new_state(data, None, None, bf.DETAILS, access)
        imp, own = dp.import_state(data, None, access)
        assert 'data-for="shep-ds-new shep-ds-import"' in line and own == ""
        assert imp["interactive"] is False and "🔒" in imp["value"]
    notice = {"kind": "neutral", "summary": "No workspaces folder is set.", "key": "workspaces_root"}
    unset = {**data, "notice": notice, "rows": []}
    _new, line = bf.new_state(unset, None, None, bf.DETAILS, OPERATOR)
    imp, own = dp.import_state(unset, None, OPERATOR)
    assert 'data-for="shep-ds-new shep-ds-import"' in line and own == "" and not imp["interactive"]
    slot = {"kind": "package_import", "noun": "A package import", "job_id": ps.IMPORT_JOB,
            "status": "running"}
    _new, line = bf.new_state(data, None, slot, bf.DETAILS, OPERATOR)
    imp, own = dp.import_state(data, slot, OPERATOR)
    assert _text(line) == "○ A package import is running. Show it ›" and own == ""
    assert 'data-act="show-package"' in line and not imp["interactive"]
    _new, line = bf.new_state(data, None, slot, bf.PACKAGE_JOB, OPERATOR)
    assert "Show it" not in line, "the job is in the place already"
    # New workspace… dimmed first for its own folder: the slot's line is Import package…'s.
    no_sources = {**data, "sources_notice": {"kind": "neutral", "summary": "x",
                                             "key": "sources_dir"}}
    _new, line = bf.new_state(no_sources, None, slot, bf.DETAILS, OPERATOR)
    _imp, own = dp.import_state(no_sources, slot, OPERATOR)
    assert 'data-for="shep-ds-new"' in line and _text(own) == "○ A package import is running."


def test_the_transfer_folder_dims_import_by_its_own_phrase_and_not_when_only_unplugged(
        world, monkeypatch, tmp_path):
    """E.1: unset, Import package… dims with "Needs a transfer folder" keyed to it, New
    workspace… untouched; not there now (a drive unplugged), Import package… stays usable
    (the form says it)."""
    monkeypatch.delenv("SHEPHERD_TRANSFER_DIR")
    data = dsp.read_datasets()
    imp, own = dp.import_state(data, None, OPERATOR)
    new, line = bf.new_state(data, None, None, bf.DETAILS, OPERATOR)
    assert not imp["interactive"] and _text(own) == "○ Needs a transfer folder"
    assert 'data-for="shep-ds-import"' in own and new["interactive"] and line == ""
    exp, eline = dp.export_state(data, "demo", None, bf.DETAILS, None, OPERATOR)
    assert not exp["interactive"] and 'data-for="shep-ds-export"' in eline
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(tmp_path / "unplugged"))
    data = dsp.read_datasets()
    assert data["transfer_notice"] is None
    assert dp.import_state(data, None, OPERATOR) == (gr.update(**{}) and
                                                     {"value": pp.IMPORT, "interactive": True}, "")
    assert dp.export_state(data, "demo", None, bf.DETAILS, None, OPERATOR)[0]["interactive"]


def test_export_says_only_its_own_causes_and_use_names_both_for_theirs(world):
    """E.4: Export… locked with its own D8 phrase (Use for training › is no operator control);
    no workspace chosen or one not trainable dims it with nothing more (Use's line says it);
    the data slot's need with "Show it ›" for a package job not drawn; every cause Use
    shares with Export… names both and stands under both, Use's own line then empty
    (`datasets_page.use_lines`; checkpoint B's run: three of the four named neither, and the
    one that named both stood before Export…)."""
    data = dsp.read_datasets()
    exp, line = dp.export_state(data, "demo", None, bf.DETAILS, None, READ_ONLY)
    assert "🔒" in exp["value"] and 'data-for="shep-ds-export"' in line
    assert _text(line).endswith("Operator controls only")
    for name in (None, "missing"):
        exp, line = dp.export_state(data, name, None, bf.DETAILS, None, OPERATOR)
        assert not exp["interactive"] and line == ""
    sick = {**data, "rows": [{**data["rows"][0], "trainable": False}]}
    assert dp.export_state(sick, "demo", None, bf.DETAILS, None, OPERATOR)[1] == ""
    slot = {"kind": "package_export", "noun": "A package export", "job_id": ps.EXPORT_JOB,
            "status": "running"}
    exp, line = dp.export_state(data, "demo", slot, bf.DETAILS, None, OPERATOR)
    assert _text(line) == "○ A package export is running. Show it ›" and not exp["interactive"]
    assert dp.export_state(data, "demo", None, bf.DETAILS, None, OPERATOR) == (
        {"value": pp.EXPORT, "interactive": True}, "")
    notice = {"kind": "neutral", "summary": "No workspaces folder is set.", "key": "workspaces_root"}
    for shared, name in (({"rows": [], "notice": notice}, None), ({"rows": []}, None),
                         (data, None), (sick, "demo")):
        own, under = dsp.use_lines(shared, name)
        assert own == "" and 'data-for="shep-ds-use shep-ds-export"' in under, (shared, name)
    own, under = dsp.use_lines(data, "demo")
    assert dsp.USE_NOTE in own and under == ""
    # Read-only, a shared cause first, then Export…'s own D8 phrase, both under the two (said
    # after Export… in its group, the phrase stood between Use and their cause: checkpoint B's
    # read-only walks at zero and empty); Export… keeps its lock.
    exp, line = dp.export_state({"rows": []}, None, None, bf.DETAILS, None, READ_ONLY)
    assert exp == {"value": f"🔒 {pp.EXPORT}", "interactive": False} and line == ""
    own, under = dsp.use_lines({"rows": [], "notice": notice}, None, allowed=False)
    assert own == "" and under.index('data-for="shep-ds-use shep-ds-export"') \
        < under.index('data-for="shep-ds-export"') and "Operator controls only" in under
    assert dsp.use_lines(data, "demo", allowed=False) == (dsp.use_note_html(data, "demo"), "")


# ---------------------------------------------------------------------------- the import form
def test_the_package_table_says_each_state_by_mark_and_word_and_escapes_every_name(world):
    """E.2 I3, I.12 items 6 and 7: Holds in words, "○ Not read" for a record not read, its
    folder's size or "○ Unknown", the state's mark and word, the chosen row alone
    ``aria-current``; every name escaped."""
    a, b, c = _three(world["root"])
    odd = ps.item(ODD, "unreadable", problem=ODD, size_bytes=None)
    html = dp.table_html([a, b, c, odd], ps.LAB_A)
    text = _text(html)
    assert "Workspace, 1 model, test results, sources" in text
    assert "Workspace, sources" in text
    assert text.count("○ Not read") == 2 and "○ Unknown" in text
    assert "● Complete" in text and "✕ Incomplete" in text and "✕ Newer format" in text
    assert "✕ Not readable" in text
    assert html.count('aria-current="true"') == 1
    assert re.search(r'<tr class="shep-on" data-key="lab-a-disease-20261202"[^>]*aria-current', html)
    assert "<img" not in html and "&lt;img" in html
    assert 'data-help="datasets-package-state"' in html and dp.TABLE_ID in html


def test_one_package_is_preselected_only_when_it_is_alone_and_complete(world, monkeypatch):
    """I.12 item 2: among several none is chosen for the operator; the folder's only package
    is, when it is complete; an incomplete one alone is not."""
    a, b, c = _three(world["root"])
    with ps.answering(monkeypatch, packages_listed=ps.listing([a, b, c]),
                      previews={ps.LAB_A: ps.preview(a)}, facts=ps.folder()) as asked:
        assert dp.read_import(None)["chosen"] is None and asked["previewed"] == []
    with ps.answering(monkeypatch, packages_listed=ps.listing([a]),
                      previews={ps.LAB_A: ps.preview(a)}, facts=ps.folder()) as asked:
        read = dp.read_import(None)
        assert read["chosen"] == ps.LAB_A and asked["previewed"] == [ps.LAB_A]
    with ps.answering(monkeypatch, packages_listed=ps.listing([b]), previews={},
                      facts=ps.folder()):
        assert dp.read_import(None)["chosen"] is None


def test_no_package_to_choose_is_said_by_cause_each_closed_by_look_again(world, monkeypatch,
                                                                       tmp_path):
    """E.2 I1, I2 (I.12 items 3, 4, 15, 29): the folder not there now, its notice with its step
    in words (one action) then Look again; empty on a drive; on the server's own disk, the ▲
    line; folders that are not packages, named as tokens, the rest counted, with where to
    set the folder. Each closed by Look again on a line of its own; Import package hidden."""
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(tmp_path / "unplugged"))
    read = dp.read_import(None)
    out = _draw(dsp.read_datasets(), dp.IMPORT_FORM, read=read)
    text = _text(out["lead"])
    assert "The transfer folder is not there now" in text and text.endswith(pp.LOOK_AGAIN)
    assert "data-shep-go" not in out["lead"] and out["go"]["visible"] is False
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(world["transfer"]))
    cases = {
        "drive": (ps.folder(), ps.listing([]), [pp.EMPTY_DRIVE, pp.EMPTY_DRIVE_NEXT]),
        "own": (ps.folder(own_disk=True), ps.listing([]),
                [pp.EMPTY_OWN_DISK, "▲ " + pp.OWN_DISK_IMPORT, pp.EMPTY_OWN_DISK_NEXT]),
        "not": (ps.folder(), ps.listing([], skipped=7, not_packages=("shepherd", ODD)),
                [pp.EMPTY_DRIVE, "7 folders in it are not packages: shepherd " + ODD
                 + " and 5 more", pp.NOT_PACKAGES_NEXT]),
    }
    for tag, (facts, listed, said) in cases.items():
        with ps.answering(monkeypatch, packages_listed=listed, previews={}, facts=facts):
            out = _draw(dsp.read_datasets(), dp.IMPORT_FORM, read=dp.read_import(None))
        text = _text(out["lead"])
        assert text == " ".join(said + [pp.LOOK_AGAIN]), (tag, text)
        assert "<img" not in out["lead"] and out["lead"].count('data-act="look"') == 1, tag
        assert out["go"]["visible"] is False and out["close"]["visible"] is True, tag


def test_a_chosen_package_keeps_its_row_and_its_preview_follows_its_decisions(world,
                                                                            monkeypatch):
    """I.12 items 17, 18, 24: the chosen package's one row under "Chosen package" with Choose
    another, no list line; What it adds here: the new workspace's name (a field, suggested),
    the results box (unticked by default, Q3), then Dataset (● New beside its fingerprint),
    Models, Trained from (what the missing runs cost, the best-weights ▲ line), Source
    files, To copy (agreeing with the size), Exported (UTC) with its record behind Details,
    and the closing note; Import package usable."""
    a, b, c = _three(world["root"])
    with ps.answering(monkeypatch, packages_listed=ps.listing([a, b, c]),
                      previews={ps.LAB_A: ps.preview(a, root=world["root"])}, facts=ps.folder()):
        read = dp.read_import(ps.LAB_A)
    out = _draw(dsp.read_datasets(), dp.IMPORT_FORM, read=read, values=dp.fresh_values(read))
    lead = _text(out["lead"])
    assert lead.startswith("Chosen package Choose another") and pp.LIST_LINE not in lead
    assert lead.endswith(pp.ADDS_HERE) and out["lead"].count("<tr ") == 1
    assert out["target"]["value"] == "lab-a" and out["target"]["visible"]
    assert out["results"]["value"] is False and out["imp"]["visible"]
    rest = _text(out["rest"])
    order = ["Dataset", "● New", "Models", "Trained from",
             "○ " + pp.not_in_it_words(2),
             # The file and its run named, as the export names them (the owner's D3; the review
             # of ce5406a, RV-9: the run alone was named here).
             "▲ Continuing this model will be refused here: its best weights, last.pt in "
             "disease · GATv2 2026-11-29 09:10, are not here.",
             "Source files 4 to add: 12 MB in the source files folder",
             "To copy 1.5 GB · 230 GB free here", "Exported (UTC)",
             "2026-12-02 07:44", "Revision cfb5de0a1b2c", pp.IMPORT_NOTE_CHOSEN]
    places = [rest.find(words) for words in order]
    assert -1 not in places and places == sorted(places), (places, rest)
    assert r.short_hex(ps.FP_LAB_A) in out["rest"] and out["rest"].count(r.short_hex(ps.FP_LAB_A)) >= 1
    assert out["go"]["visible"] and out["go"]["interactive"] and out["foot"] == ""
    assert out["drawn"]["package"] == ps.LAB_A and out["drawn"]["manifest_sha256"] == ps.MANIFEST_A


def test_the_same_dataset_says_its_relation_and_never_its_fingerprint(world, monkeypatch):
    """E.0, C.2: a package of a dataset `demo` holds says "Same dataset as demo: its models are
    added there.", draws no name field and no fingerprint; a run already here is "○ Already
    here"; To copy says the rest is here already."""
    same = ps.item(ps.SAME, manifest_sha256=ps.MANIFEST_SAME, size_bytes=1_246 * ps.MB)
    with ps.answering(monkeypatch, packages_listed=ps.listing([same]),
                      previews={ps.SAME: ps.same_preview(same, "demo", root=world["root"])},
                      facts=ps.folder()):
        read = dp.read_import(None)
    out = _draw(dsp.read_datasets(), dp.IMPORT_FORM, read=read, values=dp.fresh_values(read))
    assert "Same dataset as demo: its models are added there." in _text(out["lead"])
    assert out["target"]["visible"] is False and out["target_note"] == ""
    rest = _text(out["rest"])
    assert "Dataset" not in rest.split("Models")[0] and ps.FP_LAB_A[:12] not in out["rest"]
    assert "○ Already here" in rest and "● New" in rest
    assert "Source files 3 to add, 1 already kept here: 9 MB in the source files folder" in rest
    assert "212 MB, the rest already here" in rest
    assert out["drawn"]["into"] == "demo"


def test_a_source_kept_here_whose_read_is_refused_is_said_never_counted_to_add(world):
    """**N3 fix round 3** (BACKLOG 122; the probe of wt/n3's head a648cd25): a package's
    source this store keeps, whose read the system refused, was "to add" in the preview; it
    is "not_added" now with the store's words (`ImportPreview.sources_causes`). Source
    files says the others as before, never "All … already kept here" while one is not read,
    and that one by its role in the store's words, the root as "<sources>", as a refusal."""
    from types import SimpleNamespace

    folder = f"{world['sources']}/hpo/{'b' * 64}"
    cause = (f"{folder} cannot be listed (the system could not list it); Ask the administrator "
             "to check the service log for the cause, then try again.")
    said = (f"✕ HPO: <sources>/hpo/{'b' * 64} cannot be listed (the system could not list "
            "it). Ask the administrator to check the service log for the cause, then try again.")
    preview = SimpleNamespace(
        sources=(("mondo", "to_add"), ("hpo", "not_added"), ("phenotype_hpoa", "already_kept"),
                 ("genes_to_phenotype", "to_add")),
        sources_cause=None, sources_causes={"hpo": cause}, sources_bytes=9 * ps.MB)
    drawn = dp.sources_words(preview)
    assert _text(drawn) == f"2 to add, 1 already kept here: 9 MB in the source files folder {said}"
    assert str(world["sources"]) not in drawn
    kept = SimpleNamespace(sources=(("hpo", "not_added"), ("mondo", "already_kept")),
                           sources_cause=None, sources_causes={"hpo": cause}, sources_bytes=0)
    assert _text(dp.sources_words(kept)) == f"1 already kept here {said}"


def test_a_taken_suggestion_is_said_at_once_with_the_field_empty(world, monkeypatch):
    """C.2: the package's workspace name taken here: the field empty and the service's words
    under it at once; Import package dimmed beside "Name the workspace first."."""
    (world["root"] / "lab-a").mkdir()
    a = ps.item(ps.LAB_A)
    with ps.answering(monkeypatch, packages_listed=ps.listing([a]),
                      previews={ps.LAB_A: ps.preview(a, root=world["root"], suggested_taken=True)},
                      facts=ps.folder()):
        read = dp.read_import(None)
    out = _draw(dsp.read_datasets(), dp.IMPORT_FORM, read=read, values=dp.fresh_values(read))
    assert out["target"]["value"] == ""
    # The service's words for the suggested name (C.2's), not for the empty field.
    assert _text(out["target_note"]) == ("✕ A workspace named lab-a holds another dataset "
                                         "here. Choose a new name.")
    assert _text(out["foot"]) == "○ Name the workspace first." and not out["go"]["interactive"]
    # Not taken: the name rule alone.
    with ps.answering(monkeypatch, packages_listed=ps.listing([a]),
                      previews={ps.LAB_A: ps.preview(a, root=world["root"])}, facts=ps.folder()):
        free = dp.read_import(None)
    out = _draw(dsp.read_datasets(), dp.IMPORT_FORM, read=free, values={"target": ""})
    assert _text(out["target_note"]) == pp.NAME_NOTE
    # Typed: a name taken says so once touched; a bad one asks to correct it.
    out = _draw(dsp.read_datasets(), dp.IMPORT_FORM, read=read, values={"target": "lab-a"},
                touched=["target"], fill=False)
    assert "Choose a new name" in _text(out["target_note"])
    assert _text(out["foot"]) == "○ Choose a new name first."
    out = _draw(dsp.read_datasets(), dp.IMPORT_FORM, read=read, values={"target": "Bad Name"},
                touched=["target"], fill=False)
    assert _text(out["foot"]) == "○ Correct the name first."


def test_the_results_box_by_case_unticked_by_default(world, monkeypatch, tmp_path):
    """I.6.3, owner question Q3 (I.12): no usable registry, dimmed and unticked beside its
    phrase; unticked, "○ Left out: …"; ticked with something to add, the ▲ duty line; all
    here; no room, the ▲ line; results not added, their causes behind Details; a record with
    none, no box. Codex's recheck of 36c4f4d (item 1): the box's state is the first line under
    it in every case, the counts and the names after it (it stood under the counts, and fell
    under the form's edge where the footer took more lines). The review of 0b1ce7c: with
    nothing it can add, each result for its own cause (RV-C2), ticked its first line is the ▲
    line of those not added, unticked "○ Left out: …", and no "0 test results to add" (at
    0b1ce7c, ticked, it had no state line at all); unticked, the counts have no verb, never
    "to add" under "Left out" (RV-5)."""
    a = ps.item(ps.LAB_A)
    no_registry = dp.results_box(ps.preview(a), ticked=False,
                                 registry=_setting("SHEPHERD_REGISTRY", None, monkeypatch))
    assert no_registry.shown and not no_registry.interactive
    assert _text(no_registry.html) == "○ Needs a results registry"
    (tmp_path / "reg").mkdir()
    registry = _setting("SHEPHERD_REGISTRY", str(tmp_path / "reg"), monkeypatch)
    off = dp.results_box(ps.preview(a), ticked=False, registry=registry)
    assert _text(off.html) == (f"○ {pp.RESULTS_LEFT_OUT} 4 test results and 2 data versions: "
                               "18 MB in the results registry "
                               + _text(dp.results_named_html(ps.preview(a))))
    on = dp.results_box(ps.preview(a), ticked=True, registry=registry)
    assert _text(on.html).startswith(f"▲ {pp.RESULTS_DUTY_HERE} 4 test results and 2 data "
                                     "versions to add") and on.interactive
    here = dp.results_box(ps.preview(a, results=(("c", "r", "already_here"),) * 4,
                                     results_versions=(("c", "here"),)), ticked=True,
                          registry=registry)
    assert _text(here.html) == "All 4 already here"
    full = dp.results_box(ps.preview(a, results_cause="needs 1.2 GB free in the results "
                                                      "registry, 0.4 GB is free"),
                          ticked=True, registry=registry)
    assert not full.interactive and _text(full.html) == (
        "▲ Not added: needs 1.2 GB free in the results registry, 0.4 GB is free.")
    some = dp.results_box(ps.preview(a, results=(("c", "r1", "to_add"), ("x", "r2", "not_added")),
                                     results_versions=(("c", "to_add"),),
                                     results_causes={"x": ODD}), ticked=True, registry=registry)
    assert _text(some.html).startswith(f"▲ {pp.RESULTS_DUTY_HERE} 1 test result and 1 data "
                                       "version to add")
    assert "▲ 1 test result is not added here." in _text(some.html) and "<img" not in some.html
    left = dp.results_box(ps.preview(a, results=(("c", "r1", "to_add"), ("x", "r2", "not_added")),
                                     results_versions=(("c", "to_add"),),
                                     results_causes={"x": "why"}), ticked=False,
                          registry=registry)
    assert _text(left.html).startswith(f"○ {pp.RESULTS_LEFT_OUT} 1 test result and 1 data "
                                       "version: 18 MB in the results registry")
    # Nothing it can add, each result for its own cause (RV-C2): its state is still its first line.
    none = ps.preview(a, results=(("x", "r1", "not_added"), ("y", "r2", "not_added"),
                                  ("c", "r3", "already_here")), results_versions=(),
                      results_causes={"x": "why x", "y": "why y"})
    ticked = _text(dp.results_box(none, ticked=True, registry=registry).html)
    assert ticked.startswith("▲ 2 test results are not added here. Details › x why x y why y "
                             "1 already here"), ticked
    unticked = _text(dp.results_box(none, ticked=False, registry=registry).html)
    assert unticked.startswith(f"○ {pp.RESULTS_LEFT_OUT} 1 already here ▲ 2 test results are "
                               "not added here."), unticked
    alone = ps.preview(a, results=(("x", "r1", "not_added"),), results_versions=(),
                       results_causes={"x": "why x"})
    assert _text(dp.results_box(alone, ticked=True, registry=registry).html) == (
        "▲ 1 test result is not added here. Details › x why x")
    for words in (ticked, unticked):
        assert "0 test results" not in words and "to add" not in words, words
    assert dp.results_box(none, ticked=True, registry=registry).interactive
    assert dp.results_box(ps.preview(ps.item(ps.LAB_A, results=0), results=()), ticked=False,
                          registry=registry).shown is False


def test_the_results_boxs_state_line_is_tied_to_the_box_in_every_case(monkeypatch,
                                                                        tmp_path):
    """LR3c: the box and its state line are one unit, tied by data (``data-for`` naming the box),
    so the shared cut never parts them at the body's edge (under a footer of several lines the
    box was the body's last line in view and its state under the edge). In every case the box
    is drawn with a state line (unticked, ticked, nothing it can add, no room, no registry), that
    line is the note's first block and it names the box."""
    a = ps.item(ps.LAB_A)
    registry = _setting("SHEPHERD_REGISTRY", str(tmp_path / "reg"), monkeypatch)
    cases = [dp.results_box(ps.preview(a), ticked=False, registry=registry),
             dp.results_box(ps.preview(a), ticked=True, registry=registry),
             dp.results_box(ps.preview(a, results_cause="no room"), ticked=False,
                            registry=registry),
             dp.results_box(ps.preview(a), ticked=False,
                            registry=_setting("SHEPHERD_REGISTRY", None, monkeypatch))]
    for box in cases:
        assert box.shown and box.html, box
        first = re.match(r'\s*<div class="shep-pk-state" data-for="([^"]+)">', box.html)
        assert first and first.group(1) == dp.RESULTS_ID, box.html[:200]


def test_the_results_row_names_which_results_and_data_versions_ticking_it_adds(
        monkeypatch, tmp_path):
    """The owner's D1 of 2026-12-06: the box stays unticked by default, and beside it the row
    names what ticking it would add, not only how many: **Data versions**, the names of the
    versions to add (one here already is not added, so not named); **Test results**, each to
    add under its model (its run's words and its file, one unit) as its test (its data version
    and when it was measured, from its run id), a result here already or not added not named;
    past `RESULTS_SHOWN`, the rest counted and named behind "Details ›"; every name escaped;
    nothing named when nothing would be added. Fails before D1 (counts only). The review of
    ce5406a: a time measured is one unit (RV-6: it broke between its date and its time), and
    the rest is drawn in the shape of the named ones, under "And 3 more" closed by its
    "Details ›" (RV-7: rows keyed by version, under a "Details ›" on a line of its own)."""
    a = ps.item(ps.LAB_A)
    (tmp_path / "reg").mkdir()
    registry = _setting("SHEPHERD_REGISTRY", str(tmp_path / "reg"), monkeypatch)
    off = dp.results_box(ps.preview(a), ticked=False, registry=registry)
    run = "disease-tuned · GATv2 2026-11-30 14:20"
    assert _text(off.html) == (
        f"○ {pp.RESULTS_LEFT_OUT} "
        "4 test results and 2 data versions: 18 MB in the results registry "
        "Data versions lab-a-cohort, lab-a-val "
        f"Test results {run}, last.pt "
        "lab-a-cohort, measured 2026-12-01 08:00 UTC lab-a-cohort, measured 2026-12-01 08:01 UTC "
        "lab-a-val, measured 2026-12-01 08:03 UTC "
        f"{run}, best.pt lab-a-cohort, measured 2026-12-01 08:02 UTC")
    assert '<span class="shep-unit"><code class="shep-tok shep-ident"' in off.html
    assert (', measured <span class="shep-unit"><span class="shep-nowrap">2026-12-01</span> '
            '<span class="shep-nowrap">08:00 UTC</span></span>') in off.html
    on = dp.results_box(ps.preview(a), ticked=True, registry=registry)
    assert _text(on.html).startswith(f"▲ {pp.RESULTS_DUTY_HERE} 4 test results and 2 data "
                                     "versions to add: 18 MB in the results registry Data "
                                     "versions lab-a-cohort, lab-a-val Test results ")
    # Into a workspace here: its version is here, so only the results to add are named; the
    # one here already is not.
    same = ps.same_preview(ps.item(ps.SAME), "demo")
    words = _text(dp.results_box(same, ticked=False, registry=registry).html)
    assert "Data versions" not in words and words.count("demo-cohort, measured") == 3
    assert "08:00 UTC" not in words
    # Past RESULTS_SHOWN: the rest counted, each behind "Details ›"; a label read from the
    # record escaped; a result not added never named.
    many = tuple((ODD if i in (0, 6) else "lab-a-cohort", ps.measured_id(i), "to_add")
                 for i in range(7)) + (("lab-a-val", ps.measured_id(9), "not_added"),)
    html = dp.results_named_html(ps.preview(a, results=many))
    words = _text(html)
    shown, _sep, rest = html.partition("<details")
    assert _text(shown).count(", measured ") == dp.RESULTS_SHOWN
    assert f"{ODD}, measured 2026-12-01 08:00 UTC" in words
    assert re.search(rf'<div class="shep-reason">And {7 - dp.RESULTS_SHOWN} more '
                     r'<details class="shep-more shep-nb-more"[^>]*><summary>Details ›</summary>'
                     r'<div class="shep-pk-res">', html), html
    assert words.endswith(f"And {7 - dp.RESULTS_SHOWN} more Details › {r.UNKNOWN} "
                          "lab-a-cohort, measured 2026-12-01 08:04 UTC lab-a-cohort, measured "
                          f"2026-12-01 08:05 UTC {ODD}, measured 2026-12-01 08:06 UTC")
    assert "<img" not in html and "08:09" not in words
    # Nothing to add: nothing named.
    here = ps.preview(a, results=(("c", ps.measured_id(1), "already_here"),),
                      results_versions=(("c", "here"),))
    assert dp.results_named_html(here) == ""
    assert _text(dp.results_box(here, ticked=False, registry=registry).html) == "All 1 already here"


def _setting(variable, value, monkeypatch):
    from src.config import server_settings

    if value is None:
        monkeypatch.delenv(variable, raising=False)
    else:
        monkeypatch.setenv(variable, value)
    return server_settings.cohort_registry()


def test_the_need_beside_import_package_is_the_first_that_applies(world, monkeypatch):
    """E.2's footer: D8, then the name, another run of its name, a fixture that differs,
    nothing to add, the room, the data slot; each the page's need words."""
    a = ps.item(ps.LAB_A)
    preview = ps.preview(a, root=world["root"], into="demo")
    data = dsp.read_datasets()
    form = {"target": "lab-a"}
    assert "Operator controls only" in _text(dp.import_need(preview, {}, form, access=READ_ONLY,
                                                            slot=None, data=data)[1])
    lines = [
        ({"name": "x Choose a new name.", "runs": "y"}, "○ Choose a new name first."),
        ({"runs": "y", "fixture": "z"}, "○ Another run of this name is here."),
        ({"fixture": "z", "here": "Everything in it is here already."},
         "○ Its gene fixture differs from demo's."),
        ({"here": "Everything in it is here already.", "space": "Needs 2 GB free here."},
         "○ Everything in it is here already."),
        ({"space": "Needs 2.5 GB free here, 0.9 GB is free."},
         "○ Needs 2.5 GB free here, 0.9 GB is free."),
    ]
    for problems, said in lines:
        usable, line = dp.import_need(preview, problems, form, access=OPERATOR, slot=None,
                                      data=data)
        assert not usable and _text(line) == said, (problems, _text(line))
    slot = {"kind": "build", "noun": "A workspace build", "job_id": "b", "status": "running"}
    assert _text(dp.import_need(preview, {}, form, access=OPERATOR, slot=slot, data=data)[1]) \
        == "○ A workspace build is running."
    assert dp.import_need(preview, {}, form, access=OPERATOR, slot=None, data=data) == (True, "")


def _named(line):
    """The controls a line beside dimmed controls names (its ``data-for``); None for a line that
    names none."""
    found = re.match(r'\s*<[a-z]+ class="shep-reason"(?: data-for="([^"]+)")?', line)
    assert found, line[:160]
    return found.group(1).split() if found.group(1) else None


def test_no_control_stands_between_a_foots_act_and_its_words():
    """LR1's A9 and A10 (LR3c's finish, 2026-12-08; PLAN's DR-8): an action foot read in order
    (the order the page draws its blocks in, a screen reader's and the Tab key's) reaches each
    act, then its words (why it is dimmed, what it does, how it went), with no other control
    between them: Close, navigation only, comes after the words, a group of its own. The test
    finds the feet itself: every panel foot on the Datasets page and Models' export aside that
    holds words of the shared kind (``shep-beside``) is listed here with its acts, so a new foot
    is never left unchecked (the finish review's F2: Sources' Save foot, Save, Close, then
    Save's words, was not in a hand-picked list). Fails at `d2998fc`: Close stood between
    Import package or Cancel and its words (the package walk's 8 lines), and between Build,
    Import, Export package and theirs; and at `bef8a5f`, between Save and its words. Fails at
    `9106553` (LR1's A7): Import package… stood between New workspace… and its own line, and a
    cause both share had no place under both."""
    import gradio as gr

    from src.webui.app import create_gradio_app
    from src.webui.components import evaluation_import as ei
    from src.webui.components import model_export as me
    from src.webui.components import sources_view as sv

    order, feet = [], []

    def walk(block, page):
        for child in getattr(block, "children", None) or []:
            order.append(child)
            here = page or (getattr(child, "elem_id", None) == "shep-page-datasets")
            classes = set(getattr(child, "elem_classes", None) or [])
            if "shep-panel-ft" in classes and (here or "shep-mp-aside-ft" in classes):
                feet.append(child)
            walk(child, here)

    def inside(block):
        out = []
        for child in getattr(block, "children", None) or []:
            out += [child, *inside(child)]
        return out

    walk(create_gradio_app(), False)
    ids = [getattr(b, "elem_id", None) for b in order]
    # Each foot's words, by the acts they follow (Go and Cancel are one act's two forms,
    # never drawn together).
    acts_of = {dp.NOTE_ID: (dp.GO_ID, dp.CANCEL_ID), "shep-mp-export-line": (me.GO_ID, me.CANCEL_ID),
               "shep-ds-build-note": (bf.BUILD_ID, bf.CANCEL_ID),
               "shep-ds-ev-import-note": (ei.IMPORT_ID,), "shep-ds-use-note": (dsp.USE_ID,),
               dp.EXPORT_NOTE_ID: (dp.EXPORT_ID,), "shep-ds-src-save-note": (sv.SAVE_ID,),
               "shep-ds-src-note": (sv.GET_ID, sv.CANCEL_ID), "shep-ds-ev-open-why": (ei.OPEN_ID,),
               "shep-ds-ev-test-note": (ei.TEST_ID,),
               # Workspaces' list foot (LR1's A7, LR4p3): each opener's own line after it.
               "shep-ds-new-note": (bf.NEW_ID,), dp.IMPORT_NOTE_ID: (dp.IMPORT_ID,)}
    found = {b.elem_id for foot in feet for b in inside(foot)
             if "shep-beside" in (getattr(b, "elem_classes", None) or [])}
    assert found == set(acts_of), found ^ set(acts_of)
    for words, acts in acts_of.items():
        assert ids.count(words) == 1, words
        for act in acts:
            first, last = sorted((ids.index(act), ids.index(words)))
            between = [b.elem_id for b in order[first + 1:last]
                       if isinstance(b, gr.Button) and b.elem_id not in acts]
            assert between == [], (act, words, between)
    # A cause both openers share is said once, grouped with both (the owner's answer 1 (b),
    # 2026-12-09): the foot's note under the two, after both and their own lines, in their foot.
    assert ids.count(bf.BOTH_NOTE_ID) == 1
    both = ids.index(bf.BOTH_NOTE_ID)
    assert max(ids.index(x) for x in (bf.NEW_ID, dp.IMPORT_ID, "shep-ds-new-note",
                                      dp.IMPORT_NOTE_ID)) < both
    assert [b.elem_id for b in order[ids.index(bf.NEW_ID) + 1:both]
            if isinstance(b, gr.Button)] == [dp.IMPORT_ID]
    assert any(order[both] in inside(foot) and order[ids.index(bf.NEW_ID)] in inside(foot)
               for foot in feet)
    # So is a cause Use for training › and Export… share, in the side foot (checkpoint B's run:
    # said in Use's line, between the two, it came before Export…, the gate's ``adjacency``).
    assert ids.count(dsp.SHARED_NOTE_ID) == 1
    shared = ids.index(dsp.SHARED_NOTE_ID)
    assert max(ids.index(x) for x in (dsp.USE_ID, dp.EXPORT_ID, "shep-ds-use-note",
                                      dp.EXPORT_NOTE_ID)) < shared
    assert [b.elem_id for b in order[ids.index(dsp.USE_ID) + 1:shared]
            if isinstance(b, gr.Button)] == [dp.EXPORT_ID]
    assert any(order[shared] in inside(foot) and order[ids.index(dsp.USE_ID)] in inside(foot)
               for foot in feet)


def test_a_dimmed_package_control_names_the_need_line_beside_it(world, monkeypatch):
    """LR3c (LR1's A8 and A9; the review of the pilot, LR3C-R2): every need line in the page's
    words beside a dimmed package control names that control by data (``data-for``), as a
    phrase does, so the shell describes the control by it and the shared cut keeps them one
    unit. At df0c96d no such line named a control: the
    package walk read Import package dimmed while no package is chosen (A9), and New
    workspace… and Import package… dimmed while a package job runs (A8), with nothing tied
    saying why."""
    from src.api.services import packages

    a, b, c = _three(world["root"])
    with ps.answering(monkeypatch, packages_listed=ps.listing([a, b, c]), previews={},
                      facts=ps.folder()):
        read = dp.read_import(None)
    out = _draw(dsp.read_datasets(), dp.IMPORT_FORM, read=read)
    assert not out["go"]["interactive"] and _text(out["foot"]) == "○ Choose a package first."
    assert _named(out["foot"]) == [dp.GO_ID]
    preview = ps.preview(a, root=world["root"], into="demo")
    data = dsp.read_datasets()
    slot = {"kind": "package_import", "noun": "A package import", "job_id": ps.IMPORT_JOB,
            "status": "running"}
    for problems, at in (({"package": "Its record changed."}, None),
                         ({"name": "x"}, None), ({"runs": "y"}, None), ({"fixture": "z"}, None),
                         ({"space": "Needs 2 GB free here."}, None), ({}, slot)):
        usable, line = dp.import_need(preview, problems, {"target": "lab-a"}, access=OPERATOR,
                                      slot=at, data=data)
        assert not usable and _named(line) == [dp.GO_ID], (problems, line)
    for problems, at in (({packages.NAME: "x"}, None), ({packages.SPACE: "Needs 1 GB."}, None),
                         ({}, slot)):
        usable, line = pp.export_need(problems, access=OPERATOR, slot=at, control="b")
        assert not usable and _named(line) == ["b"], (problems, line)
    # The bar while a package job runs: New workspace…'s line names both it shares (A8), or
    # Import package… names its own when New workspace… is dimmed first for its own folder.
    _new, line = bf.new_state(data, None, slot, bf.PACKAGE_JOB, OPERATOR)
    imp, own = dp.import_state(data, slot, OPERATOR)
    assert not imp["interactive"] and own == ""
    unwrapped = re.sub(r'^<div class="shep-slot-line">', "", line)
    assert _named(unwrapped) == [bf.NEW_ID, dp.IMPORT_ID]
    no_sources = {**data, "sources_notice": {"kind": "neutral", "summary": "x",
                                             "key": "sources_dir"}}
    _imp, own = dp.import_state(no_sources, slot, OPERATOR)
    assert _named(own) == [dp.IMPORT_ID]
    exp, line = dp.export_state(data, "demo", slot, bf.DETAILS, None, OPERATOR)
    assert not exp["interactive"]
    assert _named(re.sub(r'^<div class="shep-slot-line">', "", line)) == [dp.EXPORT_ID]


def test_a_package_that_is_not_complete_leads_with_why_and_one_next_step(world):
    """E.2 I5, I.12 item 27: incomplete, how many of how many, the first five paths behind
    Details then how many more, "Export it again onto the drive…"; newer, "Update this
    server, then import it."; not readable, its record's words (escaped), the same next step
    as a damaged copy."""
    _a, b, c = _three(world["root"])
    text = _text(dp.not_complete_html(b))
    assert text.startswith("✕ Incomplete: 7 of 14 files are missing or shorter than listed. "
                           + pp.DAMAGED_NEXT)
    assert text.count("Missing") == dp.MISSING_SHOWN and "And 2 more" in text
    assert _text(dp.not_complete_html(c)) == ("✕ Newer format: made by a newer version of "
                                              "SHEPHERD. " + dp.NEWER_NEXT)
    odd = dp.not_complete_html(ps.item("x", "unreadable", problem=ODD))
    assert "<img" not in odd and _text(odd) == f"✕ Not readable: {ODD}. {pp.DAMAGED_NEXT}"


# ---------------------------------------------------------------------------- the export form
def test_the_export_form_reads_in_order_and_its_size_follows_the_box(world, monkeypatch):
    """E.5 as I.12 settles it: Holds, the source files box, Size after it, the package's name
    (the service's default), the transfer folder by its drive's and its own names, the
    closing note; the box dimmed with why when the workspace names no source files."""
    with ps.answering(monkeypatch, facts=ps.folder()):
        read = dp.read_export("demo", {})
        out = _draw(dsp.read_datasets(), dp.EXPORT_FORM, read=read, values=dp.fresh_values(read))
    assert _text(out["head"]).startswith(pp.EXPORT_TITLE) and 'data-pkg="export"' in out["head"]
    assert _text(out["lead"]) == "Holds The workspace" and out["exp"]["visible"]
    assert out["sources"]["interactive"] is False and _text(out["sources_note"]) == \
        "○ It names no source files."
    assert _text(out["size"]).startswith("Size ") and "with the source files" not in out["size"]
    assert out["name"]["value"].startswith("demo-") and out["name"]["visible"]
    assert _text(out["rest"]) == ("Transfer folder Drive STICK, folder shepherd · 31.2 GB free "
                                  + pp.EXPORT_NOTE)
    assert out["go"]["value"] == pp.EXPORT_GO and out["go"]["interactive"]
    assert out["drawn"]["workspace"] == "demo" and out["drawn"]["kind"] == dp.EXPORT_FORM
    with ps.answering(monkeypatch, facts=ps.folder()):
        out = _draw(dsp.read_datasets(), dp.EXPORT_FORM, read=read, values={"name": ""},
                    touched=["name"], fill=False)
    assert _text(out["foot"]) == "○ Name the package first." and not out["go"]["interactive"]


# ---------------------------------------------------------------------------- the jobs
def test_settle_shows_a_job_where_it_belongs(world):
    """SPEC F.1's `settle` and `opening_place`: a busy job wins on an opening; a published
    import gives way to its workspace (for the tab that started or watched it); a published
    export stays while shown and comes back for its tab; an unfinished one stays while shown
    and comes back on an opening the day it ended, until closed; a later-ended build keeps
    the place; the forms and the build's places are left alone."""
    running = ps.export_job("running")
    assert dp.settle(bf.DETAILS, running, None, None, opening=True) == (dp.PACKAGE_JOB, None)
    assert dp.settle(bf.DETAILS, running, None, None, opening=False) == (bf.DETAILS, None)
    assert dp.settle(dp.IMPORT_FORM, running, None, None, opening=False) == (dp.IMPORT_FORM, None)
    done = ps.import_job("completed", ended=ps.now_stamp())
    assert dp.settle(dp.PACKAGE_JOB, done, None, None, opening=False) == (bf.DETAILS, "lab-a")
    assert dp.settle(bf.DETAILS, done, ps.IMPORT_JOB, None, opening=False) == (bf.DETAILS, "lab-a")
    assert dp.settle(bf.DETAILS, done, None, None, opening=True) == (bf.DETAILS, None)
    assert dp.settle(dp.PACKAGE_JOB, done, None, pp.closing(None, f"{ps.IMPORT_JOB}:ended"),
                     opening=False) == (bf.DETAILS, None)
    exported = ps.export_job("completed", ended=ps.now_stamp())
    assert dp.settle(dp.PACKAGE_JOB, exported, None, None, opening=False) == (dp.PACKAGE_JOB, None)
    assert dp.settle(bf.DETAILS, exported, ps.EXPORT_JOB, None, opening=True) == (dp.PACKAGE_JOB, None)
    assert dp.settle(bf.DETAILS, exported, None, None, opening=True) == (bf.DETAILS, None)
    failed = ps.export_job("failed", ended=ps.now_stamp())
    assert dp.settle(bf.DETAILS, failed, None, None, opening=True) == (dp.PACKAGE_JOB, None)
    assert dp.settle(bf.DETAILS, failed, None, pp.closing(None, f"{ps.EXPORT_JOB}:ended"),
                     opening=True) == (bf.DETAILS, None)
    # Review UX-7 and P5-R3: what was closed, on this page or Models (one record, by the job and
    # its phase): a run closed holds on an opening, its end still comes back; Show it › (the
    # place the job's) brings a closed run back.
    closed_run = pp.closing(None, f"{ps.EXPORT_JOB}:running")
    assert dp.settle(bf.DETAILS, running, None, closed_run, opening=True) == (bf.DETAILS, None)
    assert dp.settle(dp.PACKAGE_JOB, running, None, closed_run,
                     opening=True) == (dp.PACKAGE_JOB, None)
    assert dp.settle(bf.DETAILS, failed, None, closed_run, opening=True) == (dp.PACKAGE_JOB, None)
    assert dp.settle(dp.PACKAGE_JOB, exported, None, pp.closing(None, f"{ps.EXPORT_JOB}:ended"),
                     opening=False) == (bf.DETAILS, None)
    assert dp.settle(dp.PACKAGE_JOB, exported, None, {ps.EXPORT_JOB: ps.EXPORT_JOB},
                     opening=False) == (dp.PACKAGE_JOB, None)
    # Review RC-N1: another job's Close, on Models or here, leaves this one's standing.
    both = pp.closing(pp.closing(None, f"{ps.EXPORT_JOB}:ended"), f"{ps.IMPORT_JOB}:ended")
    assert dp.settle(bf.DETAILS, failed, None, both, opening=True) == (bf.DETAILS, None)
    assert dp.settle(bf.DETAILS, failed, None, pp.closing(None, "package_export-y:running"),
                     opening=True) == (dp.PACKAGE_JOB, None)
    assert dp.settle(bf.FORM, failed, None, None, opening=True) == (bf.FORM, None)
    old = ps.export_job("failed", ended="2026-11-01T07:00:00Z")
    assert dp.settle(bf.DETAILS, old, None, None, opening=True) == (bf.DETAILS, None)
    assert dp.settle(bf.DETAILS, old, ps.EXPORT_JOB, None, opening=True) == (dp.PACKAGE_JOB, None)
    later = {"ended": "2099-01-01T00:00:00Z", "status": "failed"}
    assert dp.settle(bf.JOB, failed, None, None, opening=True, build_job=later) == (bf.JOB, None)
    assert dp.settle(bf.JOB, failed, None, None, opening=True,
                     build_job={"ended": "2000-01-01T00:00:00Z"}) == (dp.PACKAGE_JOB, None)
    assert dp.settle(dp.PACKAGE_JOB, None, None, None, opening=False) == (bf.DETAILS, None)
    assert dp.settle("nonsense", None, None, None, opening=False) == (bf.DETAILS, None)


def test_the_build_leaves_the_package_places_alone_but_a_running_build_takes_them(world):
    """F.2: `build_form.settle` leaves a place that is not its own as it is; only a build
    running when the page opens takes the details' place (one data slot)."""
    building = {"job_id": "b", "status": "running", "kind": "build"}
    failed = {"job_id": "b", "status": "failed", "kind": "build", "ended": ps.now_stamp()}
    published = {"job_id": "b", "status": "completed", "kind": "build", "inputs": {"name": "x"}}
    for place in bf.PACKAGE_PLACES:
        assert bf.settle(place, None, None, None, opening=True) == (place, None)
        assert bf.settle(place, building, None, None, opening=False) == (place, None)
        assert bf.settle(place, building, None, None, opening=True) == (bf.JOB, None)
        # This tab's build that ended, unbuilt or published, leaves them too: the package
        # panel's own `settle` decides what its place shows.
        assert bf.settle(place, failed, "b", None, opening=True) == (place, None)
        assert bf.settle(place, published, "b", None, opening=False) == (place, None)
    out = bf.draw(bf.VIEW, dsp.read_datasets(), None, None, dp.IMPORT_FORM, bf.fresh_values({}),
                  [], OPERATOR, None, fill=False)
    # The build's answer for a package place leaves its panel as it is; which panel shows is
    # the page's one step from the place (checkpoint B's B1): neither the details nor the
    # build's panel, the package panel.
    assert out[:-1] == [gr.update()] * (bf.DRAWN - 1)
    column = dict(zip(COLUMN, dsp.column_updates(bf.VIEW, dp.IMPORT_FORM, dsp.read_datasets(),
                                                 None, None, None, OPERATOR, "demo"), strict=True))
    assert column["details"] == gr.update(visible=False) and column["build"] == gr.update(
        visible=False)
    assert column["panel"] == gr.update(visible=True)


def test_a_running_job_draws_its_stages_and_cancel_with_its_note(world):
    """E.3, E.6: the job's header (no ⓘ), stages and bytes, Exporting rows; Cancel export
    usable with its note; for a read-only viewer Cancel locked beside D8's phrase."""
    job = ps.export_job("running", progress={"stage": "copying", "done": 312 * ps.MB,
                                             "total": 674 * ps.MB, "unit": "bytes"})
    out = _draw(dsp.read_datasets(), dp.PACKAGE_JOB, job=job, slot=ps.slot_of(job)[0])
    assert _text(out["head"]) == f"{pp.EXPORT_JOB_TITLE} {pp.EXPORT_JOB_SIDE}"
    assert 'data-pkg="job"' in out["head"] and "datasets-package" not in out["head"]
    assert "312 MB of 674 MB" in _text(out["lead"]) and pp.EXPORTING in _text(out["lead"])
    assert out["cancel"]["visible"] and out["cancel"]["interactive"]
    assert out["cancel"]["value"] == pp.CANCEL_EXPORT and _text(out["foot"]) == pp.CANCEL_EXPORT_NOTE
    # The job's one footer, Models' too: Cancel and its words, then Close (the shared action
    # foot, whose layout the walk measures; no page rule of its own).
    assert out["close"]["visible"] is True and out["go"]["visible"] is False
    assert out["drawn"]["job_id"] == ps.EXPORT_JOB
    assert out["drawn"]["shown"] == f"{ps.EXPORT_JOB}:running"
    assert 'data-opener="shep-ds-export"' in out["head"]
    stopping = _draw(dsp.read_datasets(), dp.PACKAGE_JOB, job={**job, "status": "stopping"})
    assert stopping["cancel"]["interactive"] is False and stopping["foot"] == ""
    locked = _draw(dsp.read_datasets(), dp.PACKAGE_JOB, job=job, access=READ_ONLY)
    assert locked["cancel"]["interactive"] is False and "🔒" in locked["cancel"]["value"]
    assert _text(locked["foot"]).endswith("Operator controls only")


def test_an_ended_job_leads_the_form_refilled_and_a_failure_retries_secondary(world,
                                                                             monkeypatch):
    """E.3, E.6, I.12 item 20: a failed export leads with its reason and its next step, the
    form refilled from its record, Export again secondary; a cancelled one's Export again is
    primary; a read-only viewer sees the outcome only, Close, no form."""
    job = ps.export_job("failed", ended=ps.now_stamp(), include_sources=False, progress={
        "stage": "verifying", "items": {"refusal": {"cause": "read_back",
                                                    "reason": "the drive did not keep it."}}})
    values = {"name": "demo-20261202", "sources": False}
    with ps.answering(monkeypatch, facts=ps.folder()):
        read = dp.read_export("demo", values)
        out = _draw(dsp.read_datasets(), dp.PACKAGE_JOB, job=job, read=read, values=values)
    lead = _text(out["lead"])
    assert lead.startswith("✕ Not exported: the drive did not keep it. No package was written. "
                           "Try another drive, then export again.")
    assert "Holds The workspace" in lead and out["exp"]["visible"]
    assert out["go"]["value"] == pp.EXPORT_AGAIN and out["go"]["variant"] == "secondary"
    assert out["name"]["value"] == "demo-20261202" and out["close"]["visible"]
    cancelled = ps.export_job("cancelled", ended=ps.now_stamp())
    with ps.answering(monkeypatch, facts=ps.folder()):
        out = _draw(dsp.read_datasets(), dp.PACKAGE_JOB, job=cancelled, read=read, values=values)
    assert out["go"]["variant"] == "primary"
    out = _draw(dsp.read_datasets(), dp.PACKAGE_JOB, job=job, read=read, values=values,
                access=READ_ONLY)
    assert out["exp"]["visible"] is False and out["go"]["visible"] is False
    assert out["close"]["visible"] and _text(out["lead"]).startswith("✕ Not exported")


def test_an_export_that_wrote_its_package_stays_until_close(world, monkeypatch):
    """E.6, I.12 item 26: "● Exported at … as <name>.", its size as the folder lists it, the
    eject step and the other server's; on the server's own disk, that it stays there."""
    job = ps.export_job("completed", ended=ps.now_stamp())
    listed = ps.listing([ps.item("demo-20261202", contents="workspace", size_bytes=674 * ps.MB)])
    with ps.answering(monkeypatch, packages_listed=listed, facts=ps.folder()):
        out = _draw(dsp.read_datasets(), dp.PACKAGE_JOB, job=job)
    text = _text(out["lead"])
    assert text.startswith("● Exported at ") and "(674 MB, checked)." in text
    assert pp.EJECT in text and pp.NEXT_SERVER_STEP in text and out["close"]["visible"]
    with ps.answering(monkeypatch, packages_listed=listed, facts=ps.folder(own_disk=True)):
        out = _draw(dsp.read_datasets(), dp.PACKAGE_JOB, job=job)
    assert pp.OWN_DISK_DONE in _text(out["lead"]) and pp.EJECT not in _text(out["lead"])


def test_a_published_import_opens_its_workspace_with_its_outcome_and_imported_row(world):
    """E.3, I.12 items 9, 10, 25: the workspace's details lead with the import's outcome and
    "Show it in Models ›"; Imported (UTC) is the first row, the time only (the lead names the
    package), and with its package when no lead does; escaped."""
    data = dsp.read_datasets()
    row = data["rows"][0]
    row["imported"] = {"imported_at": "2026-12-02T08:10:00Z", "package": ODD}
    job = ps.import_job("completed", ended=ps.now_stamp(), name="demo", action="reuse",
                        progress={"items": {"run:gatv2/x": {"level": "added"}}})
    html = dsp.details_html(data, "demo", dsp.fresh_line("demo", pp.import_done_html(job)))
    text = _text(html)
    assert text.index("● Imported from") < text.index("Imported (UTC) 2026-12-02 08:10 Built")
    assert 'data-act="show-models"' in html and pp.SHOW_IN_MODELS in text
    assert f"from {ODD}" not in text
    plain = dsp.details_html(data, "demo")
    assert f"Imported (UTC) 2026-12-02 08:10, from {ODD}" in _text(plain) and "<img" not in plain
    built = dsp.details_html(data, "demo", dsp.fresh_line("demo"))
    assert "● " + bf.NEW_LINE in _text(built)


def test_the_list_drops_its_mark_while_the_import_form_or_a_job_holds_the_place(world):
    """E.4, I.12 item 16: the selected row carries no ``aria-current`` while not marked (the
    import form, a job); the export form keeps it; the page's style unmarks it by what the
    place holds."""
    data = dsp.read_datasets()
    assert 'aria-current="true"' in dsp.table_html(data, None, "demo")
    assert 'aria-current="true"' not in dsp.table_html(data, None, "demo", marked=False)
    assert dp._marked(dp.EXPORT_FORM) and dp._marked(bf.DETAILS)
    assert not dp._marked(dp.IMPORT_FORM) and not dp._marked(dp.PACKAGE_JOB)
    unmark = ('.shep-datasets:has(#shep-ds-pkg-hd [data-pkg="import"], #shep-ds-pkg-hd '
              '[data-pkg="job"]) #shep-ds-table tr.shep-on td')
    assert f"{unmark} {{ background: transparent; }}" in dp.PAGE_CSS
    assert f"{unmark}:first-child {{ box-shadow: none; }}" in dp.PAGE_CSS
    assert dp.PAGE_CSS in dsp.PAGE_CSS


# ---------------------------------------------------------------------------- handlers and D8
@pytest.fixture(scope="module")
def page():
    """The Datasets page built once."""
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        dsp.create_datasets_page(ctx)
    return demo


def _fn(demo, name):
    """The handler `name` of this module's panel (other views have handlers of their names)."""
    found = {fn.fn for fn in demo.fns.values()
             if fn.name == name and getattr(fn.fn, "__module__", None) == dp.__name__}
    assert len(found) == 1, (name, found)
    return found.pop()


class _Evt:
    def __init__(self, data):
        self._data = data


def test_every_package_handler_asks_d8_first_and_a_refused_one_reads_and_starts_nothing(
        world, page, monkeypatch):
    """E.0, E.8: Import package…, Export…, a row chosen, Look again, a field, the start and
    Cancel each ask `operator_access` first; refused, nothing is listed, previewed, planned,
    started or cancelled, and each answers as many updates as it writes. A redraw for a
    refused request never draws a form."""
    from src.api.services import packages, server_lists
    from src.api.services.training_manager import training_manager
    from src.webui.operator_access import operator_access
    from tests.fixtures.operator_access import gradio_request

    called = []
    monkeypatch.setattr(server_lists, "list_packages", lambda **k: called.append("list"))
    monkeypatch.setattr(packages, "preview_import", lambda *a, **k: called.append("preview"))
    monkeypatch.setattr(packages, "plan_export", lambda *a, **k: called.append("plan"))
    monkeypatch.setattr(packages, "start_import", lambda form: called.append("start"))
    monkeypatch.setattr(packages, "start_export", lambda form: called.append("start"))
    monkeypatch.setattr(training_manager, "cancel_job", lambda job_id: called.append("cancel"))
    refused = gradio_request(server=("192.0.2.10", 8264))
    data = dsp.read_datasets()
    nothing = [gr.update()] * (5 + dp.DRAWN)
    for name in ("_on_import_open", "_on_export_open"):
        assert _fn(page, name)(bf.VIEW, data, OPERATOR, "demo", None, request=refused) == nothing
    act = _fn(page, "_on_pkg_act")
    for evt in ({"key": ps.LAB_A}, {"act": "look"}, {"act": "another"}):
        assert act(bf.VIEW, data, dp.IMPORT_FORM, OPERATOR, {}, "demo", _Evt(evt),
                   request=refused) == [gr.update()] * (3 + dp.DRAWN)
    assert _fn(page, "_on_pkg_field")(bf.VIEW, data, dp.IMPORT_FORM, [], {}, OPERATOR, {}, "demo",
                                  "x", True, False, "y", request=refused) == \
        [gr.update()] * (2 + dp.DRAWN)
    said = {"kind": "error", "words": operator_access(refused).refusal}
    assert _fn(page, "_on_pkg_go")({"go": True, "kind": dp.IMPORT_FORM}, "x", True, False, "y",
                               request=refused) == [gr.update()] * 3 + [said]
    assert _fn(page, "_on_pkg_cancel")({"job_id": ps.IMPORT_JOB}, request=refused) == said
    redraw = _fn(page, "_pkg_redraw")
    out = redraw(bf.VIEW, data, dp.IMPORT_FORM, None, None, [], OPERATOR, None, {}, {}, "demo",
                 None, "", False, False, "", request=refused)
    assert out[0] == bf.DETAILS and called == []
    drawn = dict(zip(DRAWN, out[7:], strict=True))
    # No form drawn: the details' place is the workspace's, so the panel is left as it is, and
    # the page's one step for that place (checkpoint B's B1) hides it and locks both openers.
    assert drawn["imp"] == gr.update() and drawn["target"] == gr.update()
    step = next(fn.fn for fn in page.fns.values() if fn.name == "_column")
    column = dict(zip(COLUMN, step(bf.VIEW, out[0], data, "demo", request=refused), strict=True))
    assert column["panel"] == gr.update(visible=False) and column["details"] == gr.update(
        visible=True)
    assert "🔒" in column["import"]["value"] and "🔒" in column["export"]["value"]


def test_the_list_mark_follows_the_place_whichever_act_moved_it(world, page, monkeypatch):
    """I.12 item 16: Export package moves the place from the export form (the row marked) to
    the job (not marked) before the redraw reads it; the redraw writes the table again by the
    mark drawn last, so ``aria-current`` goes with the look; the same place again leaves the
    table; Close gives the row its mark back."""
    from tests.fixtures.operator_access import operator_request

    request = operator_request(monkeypatch)
    redraw = _fn(page, "_pkg_redraw")
    data = dsp.read_datasets()
    running = ps.export_job("running", progress={"stage": "copying", "done": 1, "total": 2,
                                                 "unit": "bytes"})
    with ps.answering(monkeypatch, jobs={"package_export": running},
                      running=ps.slot_of(running), facts=ps.folder()):
        out = redraw(bf.VIEW, data, dp.PACKAGE_JOB, ps.EXPORT_JOB, None, [], OPERATOR, None,
                     {"marked": True}, {}, "demo", None, "", False, False, "", request=request)
        assert out[0] == dp.PACKAGE_JOB and "aria-current" not in out[6]
        drawn = dict(zip(DRAWN, out[7:], strict=True))["drawn"]
        assert drawn["marked"] is False
        again = redraw(bf.VIEW, data, dp.PACKAGE_JOB, ps.EXPORT_JOB, None, [], OPERATOR, None,
                       drawn, {}, "demo", None, "", False, False, "", request=request)
        assert again[6] == gr.update()
    done = ps.export_job("completed", ended=ps.now_stamp())
    with ps.answering(monkeypatch, jobs={"package_export": done}, facts=ps.folder()):
        out = redraw(bf.VIEW, data, bf.DETAILS, ps.EXPORT_JOB, ps.EXPORT_JOB, [], OPERATOR, None,
                     drawn, {}, "demo", None, "", False, False, "", request=request)
    assert out[0] == bf.DETAILS and 'aria-current="true"' in out[6]


def test_import_package_submits_the_form_as_drawn_by_listed_names(world, page, monkeypatch):
    """No package byte passes through the browser: Import package sends the package's listed
    name, the record's digest as previewed, the name typed and the box; started, the tab
    owns the job and the place shows it; refused, the service's words beside the button,
    no server path in them. Export package alike; Cancel sends the drawn job's id."""
    from src.api.services import packages
    from src.api.services.training_manager import training_manager
    from tests.fixtures.operator_access import operator_request

    sent = []
    monkeypatch.setattr(packages, "start_import",
                        lambda form: sent.append(form) or {"success": True, "job_id": "j1"})
    monkeypatch.setattr(packages, "start_export", lambda form: sent.append(form) or {
        "success": False, "error": f"Not writable: {world['transfer']}/x. Nothing was started."})
    monkeypatch.setattr(training_manager, "cancel_job",
                        lambda job_id: sent.append(job_id) or {"success": True})
    request = operator_request(monkeypatch)
    go = _fn(page, "_on_pkg_go")
    drawn = {"go": True, "kind": dp.IMPORT_FORM, "package": ps.LAB_A,
             "manifest_sha256": ps.MANIFEST_A, "into": None}
    assert go(drawn, "lab-a", True, False, "", request=request) == [dp.PACKAGE_JOB, "j1", [],
                                                                    None]
    assert sent[-1] == packages.ImportForm(package=ps.LAB_A, manifest_sha256=ps.MANIFEST_A,
                                           name="lab-a", into=None, include_results=True)
    reuse = {**drawn, "into": "demo"}
    go(reuse, "ignored", False, False, "", request=request)
    assert sent[-1].name is None and sent[-1].into == "demo"
    out = go({"go": True, "kind": dp.EXPORT_FORM, "workspace": "demo"}, "", False, True,
             "demo-20261202", request=request)
    assert sent[-1] == packages.ExportForm(workspace="demo", name="demo-20261202",
                                           include_sources=True)
    assert out[3]["kind"] == "error" and str(world["transfer"]) not in out[3]["words"]
    assert go({"go": False, "kind": dp.IMPORT_FORM}, "", False, False, "",
              request=request) == [gr.update()] * 3 + [None]
    assert _fn(page, "_on_pkg_cancel")({"job_id": ps.IMPORT_JOB}, request=request) is None
    assert sent[-1] == ps.IMPORT_JOB


def test_the_tick_hands_a_package_jobs_change_to_the_panel_on_workspaces_only(world,
                                                                             monkeypatch):
    """F.4: one listener a tick; the base watches' sights come first; the package watch reads
    only while the slot is held or was at the last tick, hands a change once, and nothing
    on another view or page."""
    base_calls = []

    def base(location, shown, *seens):
        base_calls.append(seens)
        return ["b"] * 4

    poll = dp.watch_poll(base)
    job = ps.import_job("running", progress={"stage": "models"})
    with ps.answering(monkeypatch, jobs={"package_import": job}, running=ps.slot_of(job)):
        out = poll("datasets", bf.VIEW, None, None, None)
        assert out[:4] == ["b"] * 4 and isinstance(out[4], dict) and out[5] != gr.update()
        assert poll("datasets", bf.VIEW, None, None, out[4])[4:] == [gr.update()] * 2
        assert poll("datasets", "sources", None, None, None)[4:] == [gr.update()] * 2
        assert poll("models", bf.VIEW, None, None, None)[4:] == [gr.update()] * 2
    with ps.answering(monkeypatch, jobs={}, running=()):
        assert poll("datasets", bf.VIEW, None, None, None)[4:] == [gr.update()] * 2
    assert all(len(seens) == 2 for seens in base_calls)


def test_a_refilled_import_names_and_submits_its_recorded_package_only(world, page,
                                                                        monkeypatch):
    """Review P5-R1: a failed or cancelled import's form, refilled from its record, previews
    and submits the recorded package only. Not listed now beside another complete package:
    nothing is previewed or started, the need says it is not in the folder now (Look again
    reads the folder again, the same rule). Listed but incomplete: its own lead and next step,
    and the need says it is not complete now."""
    from src.api.services import packages
    from tests.fixtures.operator_access import operator_request

    cancelled = ps.import_job("cancelled", ended=ps.now_stamp(), name="lab-a",
                              include_results=False)
    other = ps.item(ps.SAME, manifest_sha256=ps.MANIFEST_SAME)
    sent = []
    monkeypatch.setattr(packages, "start_import",
                        lambda form: sent.append(form) or {"success": True, "job_id": "j2"})
    request = operator_request(monkeypatch)
    redraw, act = _fn(page, "_pkg_redraw"), _fn(page, "_on_pkg_act")
    data = dsp.read_datasets()
    previews = {ps.SAME: ps.preview(other, suggested="lab-b", root=world["root"])}
    with ps.answering(monkeypatch, packages_listed=ps.listing([other]), previews=previews,
                      facts=ps.folder(), jobs={"package_import": cancelled}) as asked:
        assert dp.read_import(ps.LAB_A, keep=True)["chosen"] == ps.LAB_A
        assert dp.read_import(ps.LAB_A)["chosen"] == ps.SAME
        asked["previewed"].clear()
        out = redraw(bf.VIEW, data, dp.PACKAGE_JOB, None, None, [], OPERATOR, None, {}, {},
                     "demo", None, "", False, False, "", request=request)
        looked = act(bf.VIEW, data, dp.PACKAGE_JOB, OPERATOR, out[5], "demo",
                     _Evt({"act": "look"}), request=request)
        assert asked["previewed"] == []
    for drawn in (dict(zip(DRAWN, out[7:], strict=True)), dict(zip(DRAWN, looked[3:],
                                                                    strict=True))):
        assert f"Package {ps.LAB_A}" in _text(drawn["lead"])
        assert pp.ADDS_HERE not in _text(drawn["lead"]) and ps.SAME not in _text(drawn["lead"])
        assert drawn["drawn"]["package"] is None and drawn["drawn"]["go"] is False
        assert drawn["go"]["interactive"] is False and drawn["go"]["value"] == pp.IMPORT_AGAIN
        assert _text(drawn["foot"]).endswith(dp.NOT_LISTED_NOW)
        assert _fn(page, "_on_pkg_go")(drawn["drawn"], "lab-a", False, False, "",
                                       request=request) == [gr.update()] * 3 + [None]
    assert sent == []
    # The drawing itself keeps to the recorded package, whatever read it is given.
    stray = _draw(data, dp.PACKAGE_JOB, job=cancelled, read={
        "kind": dp.IMPORT_FORM, "listing": ps.listing([other]), "chosen": ps.SAME,
        "preview": previews[ps.SAME], "facts": ps.folder()}, values={"target": "lab-a"})
    assert stray["drawn"]["package"] is None and stray["imp"] == gr.update(visible=False)
    assert ps.SAME not in _text(stray["lead"])
    broken = ps.item(ps.LAB_A, "incomplete", missing=("workspace/kg.json",))
    with ps.answering(monkeypatch, packages_listed=ps.listing([broken, other]), previews=previews,
                      facts=ps.folder(), jobs={"package_import": cancelled}):
        out = redraw(bf.VIEW, data, dp.PACKAGE_JOB, None, None, [], OPERATOR, None, {}, {},
                     "demo", None, "", False, False, "", request=request)
    drawn = dict(zip(DRAWN, out[7:], strict=True))
    lead = _text(drawn["lead"])
    assert "✕ Incomplete: 1 of 14 files are missing or shorter than listed." in lead
    assert pp.DAMAGED_NEXT in lead and _text(drawn["foot"]).endswith(dp.NOT_COMPLETE_NOW)
    assert drawn["drawn"]["go"] is False and ps.SAME not in lead


def test_a_refilled_import_says_a_refused_preview_once_and_a_kept_read_chooses_no_other(
        world, page, monkeypatch):
    """Review RC-N4: the recorded package listed and complete but its preview refused, the
    refilled import says the refusal once, beside Import again as its need (where the form
    says the recorded package is not listed or not complete), never again in the lead; after
    Look again too. Review RC-N5 (X1): a read that keeps the recorded package chooses no other
    when the record names none, so the folder's only complete package is never previewed for
    a form that cannot submit it (an ordinary read still chooses it)."""
    from tests.fixtures.operator_access import operator_request

    cancelled = ps.import_job("cancelled", ended=ps.now_stamp(), name="lab-a",
                              include_results=False)
    listed = ps.item(ps.LAB_A)
    request = operator_request(monkeypatch)
    redraw, act = _fn(page, "_pkg_redraw"), _fn(page, "_on_pkg_act")
    data = dsp.read_datasets()
    with ps.answering(monkeypatch, packages_listed=ps.listing([listed]), previews={},
                      facts=ps.folder(), jobs={"package_import": cancelled}) as asked:
        out = redraw(bf.VIEW, data, dp.PACKAGE_JOB, None, None, [], OPERATOR, None, {}, {},
                     "demo", None, "", False, False, "", request=request)
        looked = act(bf.VIEW, data, dp.PACKAGE_JOB, OPERATOR, out[5], "demo",
                     _Evt({"act": "look"}), request=request)
        assert asked["previewed"] == [ps.LAB_A, ps.LAB_A]
    refused = f"no package {ps.LAB_A} in the transfer folder"
    for drawn in (dict(zip(DRAWN, out[7:], strict=True)), dict(zip(DRAWN, looked[3:],
                                                                    strict=True))):
        lead, foot = _text(drawn["lead"]), _text(drawn["foot"])
        assert f"{lead} {foot}".lower().count(refused) == 1, (lead, foot)
        assert foot.lower() == f"○ {refused}." and pp.LOOK_AGAIN in lead
        assert drawn["go"]["interactive"] is False and drawn["drawn"]["package"] is None
    preview = {ps.LAB_A: ps.preview(listed, root=world["root"])}
    with ps.answering(monkeypatch, packages_listed=ps.listing([listed]), previews=preview,
                      facts=ps.folder()) as asked:
        for nothing in ("", None):
            read = dp.read_import(nothing, keep=True)
            assert not read["chosen"] and read["preview"] is None and read["problem"] is None
        assert asked["previewed"] == []
        assert dp.read_import(None)["chosen"] == ps.LAB_A and asked["previewed"] == [ps.LAB_A]


def test_a_chosen_package_whose_preview_is_refused_says_why_once_and_needs_no_other(
        world, monkeypatch):
    """**N3 fix round 6, P6-2 on the form** (BACKLOG 122): a complete package chosen whose
    preview the service refuses (since this round also when whether its dataset is here
    cannot be known: the workspaces root's listing or a workspace's split manifest read
    refused by the system) says the refusal once, under the list, offers no new workspace
    (no field, no "What it adds here"), and its need line beside the dimmed Import package
    said "Choose a complete package first." of the complete package chosen; now "The package
    cannot be previewed now."."""
    from src.api.services import packages
    from src.api.services.server_lists import ServerListRefused

    words = ("Whether this package's dataset is here already cannot be known: the workspaces "
             "root cannot be listed (the server has too many open files). Ask the "
             "administrator to check the open-file limit, then try again.")

    def refused(name, environ=None):
        raise ServerListRefused(words)

    listed = ps.item(ps.LAB_A)
    with ps.answering(monkeypatch, packages_listed=ps.listing([listed]), previews={},
                      facts=ps.folder()):
        monkeypatch.setattr(packages, "preview_import", refused)
        read = dp.read_import(ps.LAB_A)
    assert read["chosen"] == ps.LAB_A and read["preview"] is None and read["problem"] == words
    out = _draw(dsp.read_datasets(), dp.IMPORT_FORM, read=read, values=dp.fresh_values(read))
    lead, foot = _text(out["lead"]), _text(out["foot"])
    assert f"{lead} {foot}".count(words) == 1, (lead, foot)
    assert foot == "○ The package cannot be previewed now.", foot
    assert "complete package" not in foot and pp.ADDS_HERE not in lead
    assert out["imp"]["visible"] is False and out["target"]["visible"] is False
    assert out["go"]["interactive"] is False and out["drawn"]["go"] is False


def test_a_redraw_d8_refuses_reads_no_package_list_preview_or_plan(world, page, monkeypatch):
    """Review P5-R2 and P5-R5 (E.8): a read-only viewer's redraw over a package job, running,
    an export that wrote its package, a failed import or a failed export, reads no package
    list, no preview and no plan (the done state without its size), refills no form; Show it ›
    stays navigation for any viewer."""
    from src.api.services import packages, server_lists
    from tests.fixtures.operator_access import gradio_request

    called = []
    monkeypatch.setattr(server_lists, "list_packages", lambda **k: called.append("list"))
    monkeypatch.setattr(packages, "preview_import", lambda *a, **k: called.append("preview"))
    monkeypatch.setattr(packages, "plan_export", lambda *a, **k: called.append("plan"))
    refused = gradio_request(server=("192.0.2.10", 8264))
    redraw = _fn(page, "_pkg_redraw")
    data = dsp.read_datasets()
    jobs = [ps.export_job("running", progress={"stage": "copying"}),
            ps.export_job("completed", ended=ps.now_stamp()),
            ps.import_job("failed", ended=ps.now_stamp()),
            ps.export_job("failed", ended=ps.now_stamp())]
    from src.api.services.training_manager import training_manager

    for job in jobs:
        monkeypatch.setattr(training_manager, "last_job",
                            lambda kind, job=job: job if kind == job["kind"] else None)
        monkeypatch.setattr(packages, "folder_facts", lambda folder, environ=None: ps.folder())
        out = redraw(bf.VIEW, data, dp.PACKAGE_JOB, None, None, [], READ_ONLY, None, {}, {},
                     "demo", None, "", False, False, "", request=refused)
        drawn = dict(zip(DRAWN, out[7:], strict=True))
        assert out[0] == dp.PACKAGE_JOB and called == [], (job["status"], called)
        assert drawn["imp"] == gr.update(visible=False) and drawn["exp"] == gr.update(visible=False)
        assert drawn["drawn"]["kind"] is None
    assert _fn(page, "_on_pkg_show")(bf.DETAILS, _Evt({"act": "show-package"}),
                                     request=refused) == dp.PACKAGE_JOB


def test_a_dimmed_box_writes_no_tick_and_close_holds_the_job_it_closed(world, page,
                                                                       monkeypatch):
    """Review P5-R5 (D3, D9): a box drawn dimmed writes value False even on a redraw that
    fills nothing (the reader's tick never survives a box that cannot be used); Close records
    the job it drew, by its phase, so a later opening leaves the details' place alone."""
    from tests.fixtures.operator_access import operator_request

    assert dp._box_update(pp.Box(True, False, ""), True, allowed=True, fill=False) == {
        "visible": True, "interactive": False, "value": False}
    assert "value" not in dp._box_update(pp.Box(True, True, ""), True, allowed=True, fill=False)
    assert dp._box_update(pp.Box(True, True, ""), True, allowed=False, fill=True) == {
        "visible": True, "interactive": False, "value": True}
    request = operator_request(monkeypatch)
    failed = ps.export_job("failed", ended=ps.now_stamp())
    close = _fn(page, "_on_pkg_close")
    place, closed, said = close({"job_id": ps.EXPORT_JOB, "shown": pp.shown_key(failed)}, None,
                                request=request)
    assert (place, closed, said) == (bf.DETAILS, {ps.EXPORT_JOB: f"{ps.EXPORT_JOB}:ended"}, None)
    assert dp.settle(bf.DETAILS, failed, ps.EXPORT_JOB, closed, opening=True) == (bf.DETAILS,
                                                                                 None)
    kept = {"package_import-x": "package_import-x:ended"}
    assert close({}, kept, request=request)[1] == kept
    # Review RC-N1: a Close adds this job's entry and keeps the others'.
    assert close({"shown": pp.shown_key(failed)}, kept, request=request)[1] == {**kept, **closed}


def test_the_empty_list_names_both_ways_and_gives_way_to_the_slot_line(world):
    """Review UX-3: a receiving server's empty list names New workspace… and Import package…,
    led by the need; the data slot's line is marked so the page's style drops that step while
    a job holds the slot (both openers dimmed, the slot line saying why)."""
    empty = dsp.table_html({"rows": [], "notice": None, "problem": None}, None, None)
    assert dsp.BUILD_NEXT.startswith("Next, build one with New workspace…")
    assert pp.IMPORT in dsp.BUILD_NEXT and bf.NEW in dsp.BUILD_NEXT
    assert f'<p class="shep-ds-next">{r.e(dsp.BUILD_NEXT)}</p>' in empty
    line = bf.slot_line({"kind": "package_import", "noun": "A package import"}, None,
                        dp.PACKAGE_JOB)
    assert line.startswith('<div class="shep-slot-line">')
    assert _text(line) == "○ A package import is running."
    assert "#shep-ds-ws-main:has(.shep-slot-line) .shep-ds-next { display: none !important; }" \
        in dsp.PAGE_CSS


def test_the_import_header_names_the_folder_it_read(world, monkeypatch):
    """Review UX-4: the import form's header names the drive and folder it read (its facts),
    or the folder's own name from its setting where it cannot be read, never its path."""
    with ps.answering(monkeypatch, packages_listed=ps.listing([]), facts=ps.folder()):
        read = dp.read_import(None)
        out = _draw(dsp.read_datasets(), dp.IMPORT_FORM, read=read)
    assert _text(out["head"]) == f"{pp.IMPORT_TITLE} Drive STICK, folder shepherd"
    assert 'data-opener="shep-ds-import"' in out["head"]
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(world["transfer"].parent / "gone" / "usb"))
    read = dp.read_import(None)
    assert read["missing"] and read["folder"] == "usb"
    out = _draw(dsp.read_datasets(), dp.IMPORT_FORM, read=read)
    head = _text(out["head"])
    assert head == f"{pp.IMPORT_TITLE} Folder usb" and "gone" not in out["head"]


def test_a_source_the_store_does_not_keep_is_absent_with_the_way_to_keep_it(world):
    """Review UX-5: after a package brought a workspace without its source files, each file
    the source store does not list reads "○ Not kept here" (absent, never "Unknown"), and the
    Sources group closes with the one way to keep them; a workspace built here says no such
    step; with no store read, how it was acquired stays unknown."""
    data = dsp.read_datasets()
    row = dict(data["rows"][0])
    sources = (row.get("facts") or {}).get("sources")
    if not sources:
        row["facts"] = {**(row.get("facts") or {}), "sources": [
            {"role": "mondo", "digest": "a" * 64, "declared_version": "2026-11-03"},
            {"role": "phenotype_hpoa", "digest": "b" * 64, "declared_version": None}]}
    rows = {**data, "rows": [row], "source_files": [], "sources_notice": None}
    plain = dsp.sources_group_html(rows, row)
    assert f"○ {r.NOT_KEPT_HERE}" in _text(plain) and "Unknown Acquired" not in _text(plain)
    assert dsp.SOURCES_NOT_KEPT_NEXT not in _text(plain)
    row["imported"] = {"imported_at": "2026-12-02T08:10:00Z", "package": ps.LAB_A}
    imported = dsp.sources_group_html(rows, row)
    assert _text(imported).endswith(dsp.SOURCES_NOT_KEPT_NEXT)
    unread = dsp.sources_group_html({**rows, "sources_notice": {"key": "sources_dir"}}, row)
    assert r.NOT_KEPT_HERE not in _text(unread) and dsp.SOURCES_NOT_KEPT_NEXT not in _text(unread)
    assert r.source_row_html("mondo", "a" * 64, "", "From a package", kept=False).count(
        r.NOT_KEPT_HERE) == 1


def test_a_published_import_hands_its_model_to_show_it_in_models(world, page, monkeypatch):
    """Review UX-2: the import that published hands over, with its workspace and outcome, the
    first model it added (`models_pick`), which "Show it in Models ›" gives Models."""
    from tests.fixtures.operator_access import operator_request

    done = ps.import_job("completed", ended=ps.now_stamp(), name="demo", action="reuse",
                         progress={"items": {"run:gatv2/r1": {"level": "added"}}})
    redraw = _fn(page, "_pkg_redraw")
    # An export's end closed on Models before (review RC-N1): the import's publish adds its own
    # entry and leaves that one standing.
    before = pp.closing(None, f"{ps.EXPORT_JOB}:ended")
    with ps.answering(monkeypatch, jobs={"package_import": done}):
        out = redraw(bf.VIEW, dsp.read_datasets(), dp.PACKAGE_JOB, ps.IMPORT_JOB, before, [],
                     OPERATOR, None, {}, {}, "demo", None, "", False, False, "",
                     request=operator_request(monkeypatch))
    built = out[4]
    assert built["name"] == "demo" and built["models"] == {"workspace": "demo",
                                                           "run": "gatv2/r1"}
    assert out[1] == {**before, ps.IMPORT_JOB: f"{ps.IMPORT_JOB}:ended"}
    assert before == {ps.EXPORT_JOB: f"{ps.EXPORT_JOB}:ended"}
    new = dsp.fresh_line("demo", built["line"], built["models"])
    assert new["models"] == built["models"]


def test_the_new_words_are_short_and_plain():
    """E.12's budgets for this page's words: a lead 20 words or fewer, no semicolon, "please"
    or "invalid"."""
    words = [dp.SAME_WITH_RUNS, dp.SAME_ALREADY, dp.NEWER_NEXT, dp.NOT_LISTED_NOW,
             dp.RESULTS_NOT_ADDED, *(w for _k, w in dp.RUN_WORDS.values())]
    for text in words:
        assert len(text.split()) <= 20 and ";" not in text
        assert "please" not in text.lower() and "invalid" not in text.lower()
    assert dp.RUN_WORDS["conflict"][0] == "error" and dp.RUN_WORDS["already_here"][0] == "neutral"
    assert dp.holds_words(ps.item("x", contents="workspace", runs=2, results=0, sources=0)) == \
        "Workspace, 2 models"


# ---------------------------------------------------------------------------- in a browser
#: What each walked stop shows of the package panel and the footers (the walk's ``extra``).
_PKG_JS = r"""() => {
  const q = (s) => document.querySelector(s);
  const shown = (e) => !!e && e.getClientRects().length > 0 && getComputedStyle(e).display !== 'none';
  const box = (e) => { if (!shown(e)) { return null; } const r = e.getBoundingClientRect();
    return { l: r.left, t: r.top, r: r.right, b: r.bottom }; };
  const words = (s) => [...document.querySelectorAll(s)].filter(shown)
    .map((e) => e.innerText.replace(/\s+/g, ' ').trim()).filter(Boolean).join(' | ');
  const marked = [...document.querySelectorAll('#shep-ds-table tr.shep-on')];
  const row = marked[0] ? marked[0].querySelector('td') : null;
  const plain = document.querySelector('#shep-ds-table tr:not(.shep-on) td');
  return { panel: box(q('#shep-ds-pkg-panel')), kind: (q('#shep-ds-pkg-hd [data-pkg]') || {}).dataset ?
             q('#shep-ds-pkg-hd [data-pkg]').dataset.pkg : null,
           body: box(q('#shep-ds-pkg-body')), go: box(q('#shep-ds-pkg-go')),
           goEnabled: shown(q('#shep-ds-pkg-go')) && !q('#shep-ds-pkg-go').disabled,
           cancel: box(q('#shep-ds-pkg-cancel')), target: box(q('#shep-ds-pkg-target input')),
           // The box's own state line (its ○ or ▲ line), the first line under it (Codex's
           // recheck of 36c4f4d, item 1), never a line of the results it names under it.
           results: box(q('#shep-ds-pkg-results')), duty: box([...document.querySelectorAll(
             '#shep-ds-pkg-results-note p, #shep-ds-pkg-results-note .shep-reason, '
             + '#shep-ds-pkg-results-note dl')].filter((e) => shown(e)
             && !e.parentElement.closest('p, .shep-reason, dl'))[0] || null),
           current: document.querySelectorAll('#shep-ds-table tr[aria-current]').length,
           rowLook: row && shown(row) ? getComputedStyle(row).backgroundColor : null,
           plainLook: plain ? getComputedStyle(plain).backgroundColor : null,
           text: words('#shep-ds-pkg-panel'), details: words('#shep-ds-details'),
           lists: words('#shep-ds-new-note, #shep-ds-import-note, #shep-ds-both-note'),
           export: words('#shep-ds-export-note, #shep-ds-side-note'), height: innerHeight,
           gaps: (__BOX_GAPS__)('#shep-ds-pkg-body') };
}""".replace("__BOX_GAPS__", ps.BOX_GAPS_JS)

#: Words each walked state draws, by tag (the panel's, or the footers' lines): the state is
#: the one it is named for, not a page that failed to reach it.
_PKG_SAYS = {
    "openers": ("lists", ""),
    "transfer-unset": ("lists", "Needs a transfer folder"),
    "import-not-there": ("text", "The transfer folder is not there now"),
    "import-empty": ("text", pp.EMPTY_DRIVE),
    "import-own-disk": ("text", pp.OWN_DISK_IMPORT),
    "import-not-packages": ("text", "1 folder in it is not a package: shepherd"),
    "import-packages": ("text", "Packages (3)"),
    "import-chosen": ("text", pp.CHOSEN),
    "import-many": ("text", "And 3 more Details ›"),
    "import-same": ("text", "Same dataset as demo"),
    "import-incomplete": ("text", "Incomplete: 3 of 14 files"),
    "import-running": ("text", "Copy and check the models"),
    "import-failed": ("text", "was damaged on the way"),
    "export-form": ("text", pp.EXPORT_NOTE),
    "export-sources": ("text", "with the source files"),
    "export-own-disk": ("text", pp.OWN_DISK_EXPORT),
    "export-running": ("text", "312 MB of 674 MB"),
    "export-failed": ("text", "Not exported"),
    "import-done": ("details", f"New: imported from {ps.LAB_A}"),
    "export-done": ("text", "Exported at"),
}


def _publishing(kind, jobs, world, mp):
    """`packages.start_import` / `start_export` answered by a job of `kind` that published at
    once, in `jobs` (the runner's, `package_states.answering`): the import's workspace a copy
    of demo under the name the form submitted."""
    import shutil

    from src.api.services import packages

    def start(form):
        if kind == "import":
            shutil.copytree(world["demo"], world["workspaces"] / form.name)
            job = ps.import_job("completed", name=form.name, ended=ps.now_stamp(), progress={
                "items": {"run:gatv2/x": {"level": "added"}}})
        else:
            job = ps.export_job("completed", workspace=form.workspace, package=form.name,
                                ended=ps.now_stamp())
        jobs[job["kind"]] = {**job, "started": ps.now_stamp()}
        return {"success": True, "job_id": job["job_id"], "status": "completed", "error": None}
    mp.setattr(packages, "start_import" if kind == "import" else "start_export", start)


def _install(state, world, mp):
    """The service in `state` (`package_states.walk_states`) over the Datasets world."""
    jobs = dict(state.get("jobs", {}))
    if state.get("publish"):
        _publishing(state["publish"], jobs, world, mp)
    mp.setenv("SHEPHERD_SOURCES_DIR", str(world["sources"]))
    transfer = state.get("transfer", "set")
    if transfer is None:
        mp.delenv("SHEPHERD_TRANSFER_DIR", raising=False)
    else:
        path = world["transfer"] if transfer == "set" else world["transfer"].parent / "unplugged"
        mp.setenv("SHEPHERD_TRANSFER_DIR", str(path))
    return ps.answering(mp, packages_listed=state.get("listing", ps.listing([])),
                        previews=state.get("previews", {}), facts=state.get("facts", ps.folder()),
                        jobs=jobs, running=state.get("running", ()))


def test_in_a_browser_every_package_state_has_no_finding_and_shows_what_it_is(tmp_path,
                                                                             monkeypatch):
    """SPEC G.4, the skill's §12: every state of the package panel and the footers (the
    mockups' W, I and X states), reached by acting on the real page, at the owner's window
    and the display floor (the import preview also stacked, 960 x 1080), as an operator and,
    for the states a read-only viewer reaches, as one: no shared UI problem, no layout
    finding, no fingerprint said twice; the state's words drawn; no row marked (nor ``aria-current``) while the import form or a job holds the
    place, the export form keeping it; the primary and Cancel inside the window. Screenshots
    in `SHEP_PKG_SHOTS`.

    Codex's recheck of 36c4f4d (item 1): the page's footer was this host's own, so the room
    the forms had, and so this walk's verdict, was the host's (Codex's footer took two lines
    and the box's line fell under the body's edge). The footer is the shared walk's stood-in
    one-issue footer (`conditions.stood_in_app`, LR3c); other footers are walked by
    `test_the_results_box_says_what_it_does_beside_it_under_any_footer_in_a_browser`.

    LR3c (the PLAN's §5.2, LR-S O9): whether the name field, the box and its state line stand
    in the form's first view, and each box's gap to the line above it, are reported for visual
    review with the stop's screenshot (``shape-pin``), never a gate; the box and its state line
    seen together is the results-box test's."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import (
        READ_ONLY_HEADERS,
        UI_RULES_UNFOCUSED,
        focus_measured,
        layout_problems,
        node_with_playwright,
        repeat_problems,
        ui_problems,
        walk_ui,
    )
    from tests.fixtures.conditions import BASELINE_FOOTER, stood_in_app
    from tests.fixtures.datasets_states import build_world, use_state
    from tests.fixtures.review import visual_review
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    shots = Path(os.environ.get("SHEP_PKG_SHOTS") or tmp_path / "shots")
    world = build_world(tmp_path / "world")
    world["transfer"] = tmp_path / "world" / "transfer"
    world["transfer"].mkdir()
    sizes = ((1850, 960), (1280, 720))
    seen = []
    with served(stood_in_app(BASELINE_FOOTER, monkeypatch), **mount_options()) as base, \
            use_state("partial", world), pytest.MonkeyPatch.context() as mp:
        page = base[:-len("gradio_api")]
        for state in ps.walk_states(world):
            walks = [("operator", None)]
            if state.get("read_only"):
                walks.append(("read_only", READ_ONLY_HEADERS))
            for who, headers in walks:
                at = sizes + (((960, 1080),) if state.get("stacked") else ())
                stops = [{"size": list(size), "page": "datasets", "tag": f"{state['tag']}",
                          "who": who, "focus": n == 0 and who == "operator",
                          "act": [{"top": True}, *(state["steps"] if who == "operator"
                                                   else [])] if n == 0 else [{"top": True}]}
                         for n, size in enumerate(at)]
                folder = tmp_path / f"{state['tag']}-{who}"
                folder.mkdir()
                with _install(state, world, mp):
                    found = walk_ui(page, folder, stops, extra_js=_PKG_JS, headers=headers,
                                    shots=shots / who / state["tag"])
                for stop in found:
                    stop["who"] = who
                seen += found
    # Each fingerprint once where the package panel holds the details' place (the workspace's
    # details say the selected row's fingerprint again beside it, as they did before this lane).
    # The focus rules of the stops that walked their focus (each state's first window, as the
    # operator), the others' without them (the recheck of LR1, R2-PROBE-1: asked of a stop that walked
    # no focus, they passed on data never measured).
    problems = (ui_problems([s for s in seen if focus_measured(s)])
                + ui_problems([s for s in seen if not focus_measured(s)], rules=UI_RULES_UNFOCUSED)
                + layout_problems(seen, pages=("datasets",))
                + repeat_problems([s for s in seen if s["tag"] not in ("openers",
                                                                       "transfer-unset",
                                                                       "import-done")]))
    assert not problems, "\n".join(problems)
    findings = []
    for stop in seen:
        tag, who, extra, where = stop["tag"], stop["who"], stop["extra"], \
            f"{stop['tag']} {stop['who']} {stop['size']}"
        place, words = _PKG_SAYS[tag]
        if who == "operator" and words and words not in extra[place]:
            findings.append(f"{where}: {words!r} not in {extra[place]!r}")
        if who == "read_only":
            if extra["kind"] in ("import", "export") and tag not in ("import-failed",
                                                                     "export-failed"):
                findings.append(f"{where}: a form for a read-only viewer")
            if "Operator controls only" not in extra["lists"] + extra["text"] + extra["export"]:
                findings.append(f"{where}: no D8 phrase")
        if extra["goEnabled"]:
            visual_review("shape-pin", where, [
                f"{part} not in the form's first view {extra[part]} {extra['body']}; {stop.get('shot')}"
                for part in ("target", "results", "duty")
                if extra[part] is not None and not (extra[part]["t"] >= extra["body"]["t"] - 0.5
                                                    and extra[part]["b"] <= extra["body"]["b"] + 0.5)])
        # Side by side the frame never scrolls: the primary and Cancel are in the window.
        # Stacked (a window as tall as wide or taller) the page scrolls as a whole, the details'
        # place under the list, as the build's form is.
        width, height = (int(n) for n in stop["size"].split("x"))
        for part in ("go", "cancel") if width > height else ():
            box = extra[part]
            if box is not None and box["b"] > extra["height"] + 0.5:
                findings.append(f"{where}: {part} under the window")
        if extra["kind"] in ("import", "job") and (extra["current"] or (
                extra["rowLook"] and extra["rowLook"] != extra["plainLook"])):
            findings.append(f"{where}: a row is marked beside {extra['kind']}")
        if extra["kind"] == "export" and tag.startswith("export-form") and not extra["current"]:
            findings.append(f"{where}: the export form's row is not marked")
        # Review UX-1: each box opens a group, 16 to 24 px under what is above it (visual review).
        visual_review("shape-pin", where, [
            f"a box {gap} px under the line above it; {stop.get('shot')}"
            for gap in ((extra.get("gaps") or []) if who == "operator" else ())
            if gap is not None and not 15.5 <= gap <= 24.5])
        if tag in ("export-form", "import-chosen") and stop["size"] == "1850x960" \
                and who == "operator" and not extra.get("gaps"):
            findings.append(f"{where}: no box measured")
    assert not findings, "\n".join(findings)


#: **The results box and the lines under it, as a reader meets them** (Codex's recheck of 36c4f4d,
#: item 1; the walk's ``extra``): the box (ticked, dimmed, where it is), the note's lines in order
#: (each block it draws at its top: a ○ or ▲ line, a line, a summary list) and the gap above the
#: box (to the lowest line drawn above it in the body); the box focused as a keyboard focuses it,
#: against the body's view, and what lies over it; each line brought into the body's view by its
#: own scroll, whole, and the box then (in the view, nothing over it), and the body's last line
#: of text at its end; Import package (where it is, enabled, what lies over it). Every scroll put
#: back as it was.
_BOX_JS = r"""async () => {
  const q = (s) => document.querySelector(s);
  const shown = (e) => !!e && e.getClientRects().length > 0 && getComputedStyle(e).display !== 'none';
  const rect = (e) => { const r = e.getBoundingClientRect(); return { t: r.top, b: r.bottom, l: r.left, r: r.right }; };
  const frames = () => new Promise((d) => requestAnimationFrame(() => requestAnimationFrame(d)));
  const body = q('#shep-ds-pkg-body'), box = q('#shep-ds-pkg-results'), note = q('#shep-ds-pkg-results-note');
  const input = box && box.querySelector('input');
  if (!shown(body) || !shown(box) || !input) { return null; }
  const view = () => { const r = body.getBoundingClientRect();
    return { t: r.top + body.clientTop, b: r.top + body.clientTop + body.clientHeight }; };
  // A line's first line, from its words' own boxes (a range over an element also returns the
  // boxes of the elements in it, a column as tall as all its lines).
  const first = (e) => { const rs = [], wk = document.createTreeWalker(e, NodeFilter.SHOW_TEXT);
    for (let n = wk.nextNode(); n; n = wk.nextNode()) {
      if (!n.data.trim()) { continue; }
      const rg = document.createRange(); rg.selectNodeContents(n);
      rs.push(...[...rg.getClientRects()].filter((x) => x.width > 0.5 && x.height > 0.5));
    }
    if (!rs.length) { return rect(e); }
    const top = Math.min(...rs.map((x) => x.top)), row = rs.filter((x) => x.top < top + x.height / 2);
    return { t: Math.min(...row.map((x) => x.top)), b: Math.max(...row.map((x) => x.bottom)),
             l: Math.min(...row.map((x) => x.left)), r: Math.max(...row.map((x) => x.right)) }; };
  const over = (r, el) => { const t = document.elementsFromPoint((r.l + r.r) / 2, (r.t + r.b) / 2)[0];
    return !!t && el.contains(t); };
  const inside = (r, v) => r.t >= v.t - 0.5 && r.b <= v.b + 0.5;
  const words = (e) => e.innerText.replace(/\s+/g, ' ').trim();
  const blocks = shown(note) ? [...note.querySelectorAll('p, .shep-reason, dl')]
    .filter((e) => shown(e) && !e.parentElement.closest('p, .shep-reason, dl')) : [];
  const b0 = rect(box);
  // The view as the act left it (the form's first view): the box, and each line's first line.
  const view0 = view();
  const above = [...body.querySelectorAll('p, label, input, textarea, h3, dl, table, .shep-reason')]
    .filter((e) => shown(e) && !box.contains(e) && !note.contains(e)).map(rect).filter((r) => r.b <= b0.t + 1);
  const out = { checked: input.checked, disabled: input.disabled, box: b0,
                // How far the box's own block scrolls by itself (LR1's S4): its content past it,
                // where the block is a scroll container.
                ownScroll: /(auto|scroll)/.test(getComputedStyle(box).overflowY)
                  ? box.scrollHeight - box.clientHeight : 0,
                firstView: { boxIn: inside(b0, view0), view: view0 },
                lines: blocks.map((e) => ({ words: words(e), ...rect(e),
                                            firstIn: inside(first(e), view0) })),
                aboveGap: above.length ? b0.t - Math.max(...above.map((r) => r.b)) : null };
  const was = body.scrollTop;
  if (!input.disabled) {
    input.focus(); await frames();
    out.focus = { active: document.activeElement === input, boxIn: inside(rect(box), view()),
                  boxOnTop: over(rect(input), box) };
    input.blur(); body.scrollTop = was; await frames();
  }
  out.reach = [];
  for (const e of blocks) {
    e.scrollIntoView({ block: 'nearest' }); await frames();
    const r = rect(e), v = view(), f = first(e), bx = rect(box);
    out.reach.push({ words: words(e).slice(0, 40), whole: inside(r, v) || r.b - r.t > v.b - v.t,
                     firstIn: inside(f, v), firstOnTop: over(f, e),
                     boxIn: inside(bx, v), boxOnTop: over(rect(input), box) });
    body.scrollTop = was; await frames();
  }
  body.scrollTop = body.scrollHeight; await frames();
  const all = [...body.querySelectorAll('p, dt, dd, li, tr, .shep-reason, button')]
    .filter((e) => shown(e) && words(e));
  out.end = { last: Math.max(...all.map((e) => rect(e).b)), foot: view().b };
  body.scrollTop = was; window.scrollTo(0, 0); await frames();
  const go = q('#shep-ds-pkg-go');
  out.go = shown(go) ? { ...rect(go), enabled: !go.disabled, onTop: over(rect(go), go) } : null;
  out.height = innerHeight;
  return out;
}"""

#: What the box's state line says in each case the walk draws: unticked, ticked, and one it
#: cannot add (no room in the results registry).
_BOX_STATES = {"unticked": pp.RESULTS_LEFT_OUT, "ticked": pp.RESULTS_DUTY_HERE,
               "cannot": "Not added: "}


def _box_findings(where, case, got):
    """What a reader could not do with the results box at one stop (`_BOX_JS`), one line each;
    judged against the box, its lines and the body's view, never a pixel figure or a line
    count: the box as the case has it (ticked only when ticked, dimmed only when it cannot add);
    the box's state line the first line under it, nearer to it than the box is to what stands
    above it, and read with it: **the box and its state line one unit** (LR3c: tied by data,
    `datasets_packages._tied`), the box in the view the act left drawn there with its state
    line's first line, under any footer, and the state line brought into the body's view by its
    own scroll with the box in the view too, nothing over either; the box, focused, in the
    body's view with nothing over it; every line under it brought whole into the body's view by
    its own scroll, and the body's last line of text reached at its end; Import package in the
    window, enabled, with nothing over it. Whether the box is in the form's first view at all
    is visual review (LR-S O9), never asked here. The box's own block holds its label without a
    scroll of its own (LR1's S4, 2026-12-08: the ⓘ's hit target reaches past its line by design,
    and Gradio's block scrolled it by a pixel; the shared cut, which keeps a control and its tied
    line together only where the control's block does not scroll, parted them)."""
    if got is None:
        return [f"{where}: no results box drawn"]
    found = []
    if got["ownScroll"] > 0:
        found.append(f"{where}: the box's own block scrolls by itself ({got['ownScroll']} px)")
    if got["checked"] != (case == "ticked") or got["disabled"] != (case == "cannot"):
        found.append(f"{where}: the box is checked={got['checked']} disabled={got['disabled']}")
    lines = got["lines"]
    at = next((n for n, line in enumerate(lines) if _BOX_STATES[case] in line["words"]), None)
    if at != 0:
        found.append(f"{where}: the first line under the box is not its state: "
                     f"{[line['words'][:48] for line in lines[:3]]}")
    elif got["aboveGap"] is not None and not 0 <= lines[0]["t"] - got["box"]["b"] < got["aboveGap"]:
        found.append(f"{where}: its state line is {lines[0]['t'] - got['box']['b']:.1f} px under the "
                     f"box, the box {got['aboveGap']:.1f} px under what is above it")
    shown = got["firstView"]
    if at is not None and shown["boxIn"] and not lines[at]["firstIn"]:
        found.append(f"{where}: the box is in the form's view and its state line is not: "
                     f"{shown} {lines[at]}")
    if at is not None:
        seen = got["reach"][at]
        if not (seen["firstIn"] and seen["firstOnTop"] and seen["boxIn"] and seen["boxOnTop"]):
            found.append(f"{where}: its state line, brought into the body's view, is not seen with "
                         f"the box: {seen}")
    focus = got.get("focus")
    if case != "cannot" and not (focus and focus["active"] and focus["boxIn"]
                                 and focus["boxOnTop"]):
        found.append(f"{where}: the box, focused, is out of the body's view or covered: {focus}")
    for line in got["reach"]:
        if not line["whole"]:
            found.append(f"{where}: {line['words']!r} is not brought whole into the body's view")
    if got["end"]["last"] > got["end"]["foot"] + 0.5:
        found.append(f"{where}: the body's last line is not reached in it: {got['end']}")
    go = got["go"]
    if not go or not (go["enabled"] and go["b"] <= got["height"] + 0.5 and go["onTop"]):
        found.append(f"{where}: Import package is not in the window, enabled and uncovered: {go}")
    return found


def _untied(line):
    """**The broken variant TEST-VARIANT-1**: `datasets_packages._tied` without its tie, the box's
    state line drawn as before but naming no box (no ``data-for``), so the shared cut reads it
    as a line of its own (the review of the pilot, LR3C-R1)."""
    return f'<div class="shep-pk-state">{line}</div>' if line else ""


def _old_order(results_box):
    """**The broken variant**: `datasets_packages.results_box` as 36c4f4d drew it, the counts
    line before the box's state line (the state moved after the first line of the counts)."""
    def drawn(preview, *, ticked, registry):
        box = results_box(preview, ticked=ticked, registry=registry)
        counts = re.search(r'<p class="shep-pk-sub">.*?</p>', box.html)
        if counts is None or not counts.start():
            return box
        html = counts.group(0) + box.html[:counts.start()] + box.html[counts.end():]
        return pp.Box(box.shown, box.interactive, html)
    return drawn


def test_the_results_box_says_what_it_does_beside_it_under_any_footer_in_a_browser(
        tmp_path, monkeypatch):
    """Codex's recheck of 36c4f4d, item 1: with the footer's environment warnings on two lines
    (its host's), the import form's box was in the body's first view at the display floor and
    "○ Left out: …", the line saying whether the results go, was under the body's edge, under
    the counts. The box's state is its first line, the counts and the names after it, and
    (LR3c) the state line is tied to the box by data, so the shared cut never parts them: under
    a footer of several lines the box was the view's last line and its state the first under
    the edge (a waiver until LR3c); now both are in view or both under the edge. Nothing is made
    taller, hidden or held in place, and nothing is asked of the reader before Import package.

    On the real page, at the display floor (1280 x 720, where the room is least), under each
    footer the shared walk stands in (`conditions.stood_in_app`: none, one, two and four issues):
    a package chosen, the box unticked, then ticked, then another package whose results cannot
    be added (no room in the results registry), each judged by `_box_findings` and by the shared
    UI and layout rules (the focus walk included); then Import package pressed in each case, and
    the form the service was sent carries the results exactly when the line said so
    (``include_results``). The owner's window is walked by the package walk above, under the
    one-issue footer. A box with nothing it can add, each result for its own cause (RV-C2), is
    judged by its markup (`test_the_results_box_by_case_unticked_by_default`).

    The broken variants, each with one finding the walk must report, under two issues: the box
    drawn in 36c4f4d's order (`_old_order`): the first line under the box is the counts; and
    the tie taken off (TEST-VARIANT-1, `_untied`, the review of the pilot, LR3C-R1): unticked,
    the box is the body's last line in view and its state line under the edge."""
    from src.api.services import packages
    from src.webui.app import mount_options
    from tests.fixtures.browser import (
        layout_problems,
        node_with_playwright,
        ui_problems,
        walk_ui,
    )
    from tests.fixtures.conditions import stood_in_app
    from tests.fixtures.datasets_states import build_world, use_state
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    world = build_world(tmp_path / "world")
    world["transfer"] = tmp_path / "world" / "transfer"
    world["transfer"].mkdir()
    lab_b = "lab-b-disease-20261203"
    a, b = ps.item(ps.LAB_A), ps.item(lab_b, workspace_name="lab-b")
    state = {"listing": ps.listing([a, b]), "facts": ps.folder(), "previews": {
        ps.LAB_A: ps.preview(a, root=world["workspaces"]),
        lab_b: ps.preview(b, root=world["workspaces"], suggested="lab-b", results_cause=(
            "needs 1.2 GB free in the results registry, 0.4 GB is free"))}}
    sent = []

    def start(form):
        sent.append(form)
        return {"success": False, "error": f"Stood in {len(sent)}: nothing was started."}

    def choose(key):
        row = f'#shep-ds-pkg-table tr[data-key="{key}"]'
        return [{"click": f"{row} td:first-child"}, {"wait": f"{row}.shep-on"}]

    def press(n):
        return [{"click": "#shep-ds-pkg-go"}, {"wait": "#shep-ds-pkg-panel", "text": f"Stood in {n}"}]

    floor = [1280, 720]
    opening = [{"top": True}, {"click": "#shep-ds-import"}, {"wait": "#shep-ds-pkg-hd [data-pkg]"},
               *choose(ps.LAB_A)]
    tick = [{"top": True}, {"click": "#shep-ds-pkg-results input"},
            {"wait": "#shep-ds-pkg-results-note", "text": "Keeping it safe"}]
    other = [{"top": True}, {"click": '#shep-ds-pkg-lead button[data-act="another"]'},
             {"wait": f'#shep-ds-pkg-table tr[data-key="{lab_b}"]'}, *choose(lab_b),
             {"wait": "#shep-ds-pkg-results-note", "text": "Not added"}]
    stops = [{"size": floor, "page": "datasets", "tag": "unticked", "act": opening},
             {"size": floor, "page": "datasets", "tag": "sent", "check": False, "act": press(1)},
             {"size": floor, "page": "datasets", "tag": "ticked", "act": tick},
             {"size": floor, "page": "datasets", "tag": "sent", "check": False, "act": press(2)},
             {"size": floor, "page": "datasets", "tag": "cannot", "act": other},
             {"size": floor, "page": "datasets", "tag": "sent", "check": False, "act": press(3)}]
    unchecked = [{"size": floor, "page": "datasets", "tag": "unticked", "focus": False,
                  "check": False, "act": opening},
                 {"size": floor, "page": "datasets", "tag": "ticked", "focus": False,
                  "check": False, "act": tick}]
    shots = Path(os.environ.get("SHEP_PKG_SHOTS") or tmp_path / "shots") / "results-box"
    findings, problems, broken = [], [], {}

    def walk(issues, folder, walked):
        folder = tmp_path / folder
        folder.mkdir()
        with served(stood_in_app(issues, monkeypatch), **mount_options()) as base, \
                _install(state, world, mp):
            return walk_ui(base[:-len("gradio_api")], folder, walked,
                           extra_js=_BOX_JS, shots=shots / folder.name)

    with use_state("partial", world), pytest.MonkeyPatch.context() as mp:
        mp.setattr(packages, "start_import", start)
        for issues in (0, 1, 2, 4):
            del sent[:]
            seen = walk(issues, f"footer-{issues}", stops)
            measured = [stop for stop in seen if stop.get("tag") != "sent"]
            assert [stop["tag"] for stop in measured] == list(_BOX_STATES), measured
            problems += [f"footer {issues}: {line}" for line in ui_problems(measured)
                         + layout_problems(measured, pages=("datasets",))]
            for stop in measured:
                findings += _box_findings(f"footer {issues} {stop['tag']}", stop["tag"],
                                          stop["extra"])
            assert [form.include_results for form in sent] == [False, True, False], (issues, sent)
            assert [form.package for form in sent] == [ps.LAB_A, ps.LAB_A, lab_b], (issues, sent)
        # The tie taken off, under two issues (TEST-VARIANT-1).
        tied = dp._tied
        mp.setattr(dp, "_tied", _untied)
        broken["untied"] = {stop["tag"]: _box_findings(f"untied {stop['tag']}", stop["tag"],
                                                       stop["extra"])
                            for stop in walk(2, "untied", unchecked)}
        mp.setattr(dp, "_tied", tied)
        # 36c4f4d's order, under two issues.
        mp.setattr(dp, "results_box", _old_order(dp.results_box))
        broken["old order"] = [_box_findings(f"old order {stop['tag']}", stop["tag"],
                                             stop["extra"])
                               for stop in walk(2, "old-order", unchecked)]
    assert not problems, "\n".join(problems)
    assert not findings, "\n".join(findings)
    assert len(broken["old order"]) == 2, broken
    for lines in broken["old order"]:
        assert any("the first line under the box is not its state" in line for line in lines), lines
    assert any("the box is in the form's view and its state line is not" in line
               for line in broken["untied"]["unticked"]), broken["untied"]


#: **What the package forms keep together at a narrow window** (the walk's ``extra``): each size
#: with its unit in the panel's words (a number and "kB", "MB", "GB" or "TB" in one text node)
#: whether both are on one line, each date with its time whether the date is whole on one line,
#: and each of the panel's text lines that ends past the panel's inner edge, but for a table's
#: inside a frame that scrolls sideways (LR-S2: a table may keep its columns in a local sideways
#: scroll; the shared walk's sideways rules judge that frame: its rows' identity in view, its cue).
_NARROW_JS = r"""() => {
  const panel = document.querySelector('#shep-ds-pkg-panel');
  if (!panel || !panel.getClientRects().length) { return null; }
  const pr = panel.getBoundingClientRect(), edge = pr.right - 1;
  const rects = (node, at, end) => { const rg = document.createRange(); rg.setStart(node, at);
    rg.setEnd(node, end); return [...rg.getClientRects()].filter((x) => x.width > 0.5); };
  const sideways = (el) => { for (let a = el; a && a !== panel; a = a.parentElement) {
      if (/(auto|scroll)/.test(getComputedStyle(a).overflowX) && a.scrollWidth > a.clientWidth + 1) { return true; } }
    return false; };
  const out = { sizes: [], dates: [], past: [] };
  const wk = document.createTreeWalker(panel, NodeFilter.SHOW_TEXT);
  for (let n = wk.nextNode(); n; n = wk.nextNode()) {
    const p = n.parentElement;
    if (!p || !n.data.trim() || !p.getClientRects().length || getComputedStyle(p).visibility === 'hidden'
        || p.closest('details:not([open]) > :not(summary)')) { continue; }
    for (const m of n.data.matchAll(/(\d[\d.,]*) (kB|MB|GB|TB)\b/g)) {
      const num = rects(n, m.index, m.index + m[1].length), unit = rects(n, m.index + m[1].length + 1, m.index + m[0].length);
      if (num.length && unit.length) {
        out.sizes.push({ words: m[0], oneLine: Math.abs(num[num.length - 1].top - unit[0].top) < 2 });
      }
    }
    for (const m of n.data.matchAll(/\d{4}-\d{2}-\d{2}/g)) {
      const r = rects(n, m.index, m.index + m[0].length);
      if (r.length) { out.dates.push({ words: m[0], oneLine: new Set(r.map((x) => Math.round(x.top))).size === 1 }); }
    }
    for (const r of sideways(p) ? [] : rects(n, 0, n.data.length)) {
      if (r.right > edge) { out.past.push({ words: n.data.trim().slice(0, 40), right: r.right, edge }); }
    }
  }
  // The chosen row's mark (the accent at its first cell's side), pinned by its frame or not.
  const probe = document.createElement('span');
  probe.style.color = 'var(--shep-accent)'; panel.appendChild(probe);
  const accent = getComputedStyle(probe).color; probe.remove();
  out.chosen = [...panel.querySelectorAll('.shep-tbl tbody tr.shep-on')].filter((tr) => tr.getClientRects().length)
    .map((tr) => ({ words: tr.innerText.trim().slice(0, 40), pinned: !!tr.closest('[data-shep-tbl-pin]'),
                    marked: getComputedStyle(tr.cells[0]).boxShadow.includes(accent) }));
  return out;
}"""


def test_in_a_browser_the_package_forms_reflow_at_320_css_px(tmp_path, monkeypatch):
    """LR3c (the design review of LR2, DR-6 and DR-4's remainder; LR-S2: forms and key-value
    content wrap or stack, nothing past its panel): at 320 x 568 the import form with a package
    chosen and the export form, on the real page, under the shared walk's rules (layout and UI,
    the page never sideways) and the relations a reader needs: every size with its number and its
    unit on one line ("6.2" / "GB free" before), every date whole on a line (a ``nowrap`` date and
    time ran past the panel), and no line of the panel past its edge (the panel's own 10em key
    column). The packages table keeps no column floor of its own: where its columns do not fit
    it scrolls sideways in its frame with its rows' identity in view (the shared walk's
    ``sideways-scroll``, a finding at df0c96d: the name's 9em floor took half the frame and the
    name went out of view), and the chosen row keeps its mark where the frame pins its first
    column (the review of the pilot, LR3C-R3: the pin's hairline replaced it)."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import (
        UI_RULES_UNFOCUSED,
        layout_problems,
        node_with_playwright,
        ui_problems,
        walk_ui,
    )
    from tests.fixtures.conditions import BASELINE_FOOTER, stood_in_app
    from tests.fixtures.datasets_states import build_world, use_state
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    world = build_world(tmp_path / "world")
    world["transfer"] = tmp_path / "world" / "transfer"
    world["transfer"].mkdir()
    states = {state["tag"]: state for state in ps.walk_states(world)}
    shots = Path(os.environ.get("SHEP_PKG_SHOTS") or tmp_path / "shots") / "narrow"
    seen, findings = [], []
    with served(stood_in_app(BASELINE_FOOTER, monkeypatch), **mount_options()) as base, \
            use_state("partial", world), pytest.MonkeyPatch.context() as mp:
        for tag in ("import-chosen", "export-form"):
            state = states[tag]
            folder = tmp_path / tag
            folder.mkdir()
            with _install(state, world, mp):
                seen += walk_ui(base[:-len("gradio_api")], folder, [
                    {"size": [320, 568], "page": "datasets", "tag": tag, "focus": False,
                     "act": [{"top": True}, *state["steps"]]}], extra_js=_NARROW_JS, shots=shots)
    # Walked without the focus walk (one stop per form): the rules that read no focus.
    problems = ui_problems(seen, rules=UI_RULES_UNFOCUSED) + layout_problems(seen, pages=("datasets",))
    measured = [stop["extra"] for stop in seen if stop["extra"]]
    assert sum(len(got["sizes"]) for got in measured) and sum(len(got["dates"]) for got in measured), \
        measured
    for stop in seen:
        got, where = stop["extra"], stop["tag"]
        if got is None:
            findings.append(f"{where}: no package panel drawn")
            continue
        findings += [f"{where}: {size['words']!r} parted from its unit" for size in got["sizes"]
                     if not size["oneLine"]]
        findings += [f"{where}: {date['words']!r} broken inside" for date in got["dates"]
                     if not date["oneLine"]]
        findings += [f"{where}: past the panel's edge: {line}" for line in got["past"]]
        findings += [f"{where}: the chosen row {row['words']!r} lost its mark (pinned "
                     f"{row['pinned']})" for row in got["chosen"] if not row["marked"]]
    # The chosen row in a frame that pins its first column (LR3C-R3: the pin's hairline drew
    # over the chosen row's mark at 320 CSS px).
    assert any(row["pinned"] for got in measured for row in got["chosen"]), measured
    assert not problems, "\n".join(problems)
    assert not findings, "\n".join(findings)


#: An operator's whole round on the real page: Import package…, a package chosen, a name typed,
#: the results box ticked, Import package; the job drawn, then its end handed over by the tick;
#: Show it in Models ›; back to Datasets, Export… for a workspace, its source files ticked,
#: Export package; the job, its end, Close.
_ROUND_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const base = process.argv[2];
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1850, height: 960 } });
  const words = (sel) => page.$eval(sel, (e) => e.innerText.replace(/\s+/g, ' ').trim()).catch(() => '');
  const has = (sel, re) => page.waitForFunction(([s, r]) => { const e = document.querySelector(s);
    return !!e && e.getClientRects().length > 0 && new RegExp(r).test(e.innerText.replace(/\s+/g, ' ')); },
    [sel, re], { timeout: 60000, polling: 250 });
  const out = {};
  await page.goto(base);
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await page.click('#shep-tab-research-button', { force: true });
  await page.click('#shep-page-datasets-button', { force: true });
  await page.waitForSelector('#shep-ds-import:not([disabled])', { timeout: 60000 });
  await page.click('#shep-ds-import');
  await page.waitForSelector('#shep-ds-pkg-table tr[data-key="lab-a-disease-20261202"]');
  out.list = await words('#shep-ds-pkg-lead');
  await page.click('#shep-ds-pkg-table tr[data-key="lab-a-disease-20261202"] td:first-child');
  await page.waitForSelector('#shep-ds-pkg-target input', { state: 'visible' });
  await page.fill('#shep-ds-pkg-target input', 'lab-b');
  await page.click('#shep-ds-pkg-results input');
  await has('#shep-ds-pkg-results-note', 'Keeping it safe here');
  await page.waitForSelector('#shep-ds-pkg-go:not([disabled])');
  out.chosen = await words('#shep-ds-pkg-lead');
  out.current = await page.$$eval('#shep-ds-table tr[aria-current]', (r) => r.length);
  await page.click('#shep-ds-pkg-go');
  await has('#shep-ds-pkg-panel', 'Cancel import');
  out.running = await words('#shep-ds-pkg-panel');
  // The slot's line both list buttons share, said once under both, drawn again on the tick.
  await has('#shep-ds-both-note', 'A package import is running');
  out.importNote = await words('#shep-ds-both-note');
  await has('#shep-ds-details', 'New: imported from');
  out.done = await words('#shep-ds-details');
  out.selected = await page.$eval('#shep-ds-table tr.shep-on', (r) => r.getAttribute('data-key')).catch(() => null);
  await page.click('#shep-ds-details button[data-act="show-models"]');
  await page.waitForSelector('#shep-page-models', { state: 'visible', timeout: 60000 });
  out.models = true;
  await page.click('#shep-page-datasets-button', { force: true });
  await page.waitForSelector('#shep-ds-table tr[data-key="fixture-2026-11"]', { state: 'visible' });
  await page.click('#shep-ds-table tr[data-key="fixture-2026-11"] td:first-child');
  await page.waitForSelector('#shep-ds-export:not([disabled])');
  await page.click('#shep-ds-export');
  await has('#shep-ds-pkg-hd', 'Export workspace');
  await page.click('#shep-ds-pkg-sources input');
  await has('#shep-ds-pkg-size', 'with the source files');
  out.exportCurrent = await page.$$eval('#shep-ds-table tr[aria-current]', (r) => r.length);
  out.exportForm = await words('#shep-ds-pkg-panel');
  await page.waitForSelector('#shep-ds-pkg-go:not([disabled])');
  await page.click('#shep-ds-pkg-go');
  await has('#shep-ds-pkg-panel', 'Cancel export');
  out.exporting = await words('#shep-ds-pkg-panel');
  await has('#shep-ds-pkg-panel', 'Exported at');
  out.exported = await words('#shep-ds-pkg-panel');
  await page.click('#shep-ds-pkg-close');
  await page.waitForSelector('#shep-ds-details', { state: 'visible' });
  out.closed = await page.$eval('#shep-ds-pkg-panel', (e) => e.getClientRects().length).catch(() => 0);
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_in_a_browser_an_import_and_an_export_run_from_the_form_to_their_end(tmp_path):
    """The wiring, through the real page (SPEC E.1 to E.6): the import form's choice, name and
    box reach the service as listed names (`ImportForm`), the started job takes the place,
    New workspace…'s line says the slot is held, the tick hands its end over and the page
    selects the workspace it went into, its details leading with the outcome; Show it in
    Models › opens Models; an export from the selected workspace with its source files box
    (`ExportForm`) runs, its end stays until Close, and Close gives the details back."""
    import shutil as sh
    import threading

    from src.api.services import packages
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.datasets_states import BUILT, build_world, use_state
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    world = build_world(tmp_path / "world")
    transfer = tmp_path / "world" / "transfer"
    transfer.mkdir()
    jobs, running, sent = {}, [], []
    a, b, c = _three(None)
    listed = [a, b, c]

    def finish(kind, job, started):
        # Started now: the newer by its start is the one the panel draws (`pp.read_job`).
        jobs[kind] = {**job, "started": started}
        running.clear()

    def start_import(form):
        sent.append(form)
        started = ps.now_stamp()
        job = {**ps.import_job("running", name=form.name, progress={"stage": "workspace"}),
               "started": started}
        jobs["package_import"] = job
        running[:] = ps.slot_of(job)

        def done():
            sh.copytree(world["demo"], world["workspaces"] / form.name)
            finish("package_import", ps.import_job(
                "completed", name=form.name, ended=ps.now_stamp(), progress={"items": {
                    "run:gatv2/x": {"level": "added"},
                    "results": {"level": "added", "counts": {"added": 4}}}}), started)
        threading.Timer(4.0, done).start()
        return {"success": True, "job_id": job["job_id"], "status": "running", "error": None}

    def start_export(form):
        sent.append(form)
        started = ps.now_stamp()
        job = {**ps.export_job("running", workspace=form.workspace, package=form.name,
                               progress={"stage": "copying", "done": 1, "total": 2,
                                         "unit": "bytes"}), "started": started}
        jobs["package_export"] = job
        running[:] = ps.slot_of(job)

        def done():
            listed.append(ps.item(form.name, contents="workspace", runs=0, results=0,
                                  size_bytes=674 * ps.MB))
            finish("package_export", ps.export_job("completed", workspace=form.workspace,
                                                   package=form.name, ended=ps.now_stamp()),
                   started)
        threading.Timer(4.0, done).start()
        return {"success": True, "job_id": job["job_id"], "status": "running", "error": None}

    with use_state("partial", world), pytest.MonkeyPatch.context() as mp:
        mp.setenv("SHEPHERD_TRANSFER_DIR", str(transfer))
        mp.setenv("SHEPHERD_SOURCES_DIR", str(world["sources"]))
        mp.setattr(packages, "start_import", start_import)
        mp.setattr(packages, "start_export", start_export)
        listing = type("L", (), {"items": property(lambda self: tuple(listed)), "problem": None,
                                 "skipped": 0, "more": 0, "not_packages": ()})()
        with ps.answering(mp, packages_listed=listing,
                          previews={ps.LAB_A: ps.preview(a, root=world["workspaces"])},
                          facts=ps.folder(), jobs=jobs, running=running), \
                served(create_gradio_app(), **mount_options()) as base:
            seen = run_node(_ROUND_JS, tmp_path, base[:-len("gradio_api")], timeout=600)
    assert "Packages (3)" in seen["list"] and pp.LIST_LINE in seen["list"], seen
    assert seen["chosen"].startswith(pp.CHOSEN) and seen["current"] == 0, seen
    assert sent[0] == packages.ImportForm(package=ps.LAB_A, manifest_sha256=ps.MANIFEST_A,
                                          name="lab-b", into=None, include_results=True)
    assert pp.CANCEL_IMPORT in seen["running"] and "A new workspace, lab-b" in seen["running"]
    assert "A package import is running" in seen["importNote"], seen
    assert seen["selected"] == "lab-b", seen
    assert f"● New: imported from {ps.LAB_A}, with 1 model and 4 test results." in seen["done"]
    assert pp.SHOW_IN_MODELS in seen["done"], seen
    assert pp.RESULTS_DUTY_HERE in seen["done"] and seen["models"], seen
    assert seen["exportCurrent"] == 1 and "with the source files" in seen["exportForm"], seen
    assert sent[1].workspace == BUILT and sent[1].include_sources is True
    assert sent[1].name.startswith(BUILT) and pp.CANCEL_EXPORT in seen["exporting"]
    assert "Exported at" in seen["exported"] and pp.EJECT in seen["exported"], seen
    assert seen["closed"] == 0, seen
