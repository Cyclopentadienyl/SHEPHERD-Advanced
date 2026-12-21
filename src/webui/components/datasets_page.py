"""
Research › Prepare › Datasets: the server's workspaces and their evaluation data (M5-2, UI-A).
=============================================================================================
`docs/working/PLAN_TEST_RESULTS.md` §6, "M5's boundaries", and the Datasets
round (`docs/working/datasets-pipeline/INTERFACE_SPEC.md` §2.10, phase 1): one
page, its views chosen by a level-3 segmented control over both panels
(`VIEWS`, ``#shep-ds-view``): **Workspaces** (the default), **Sources** (the
four source files a workspace is built from, and the data job that gets them:
`sources_view.create_sources_view`) and **Evaluation data**
(`evaluation_import.create_evaluation_view`). Every view has one form: a list
on the left, the selected item's details on the right, each panel one scroll
region between its header and its footer, the footer holding its one primary
action.

- **One selection.** The views share the workspace selected (``selected``), and
  every writer of it or of the view shown (the page's opening, a row chosen, the
  Evaluation data's Workspace select, a version chosen, the run bar's change,
  the read after an import) runs in one queued group of one
  (`DATASETS_SELECTION`, ``trigger_mode="multiple"``), so a slow read never
  writes back a selection it started from over one chosen meanwhile (G4).
- **The details' place is drawn in one step** (`column_updates`; the checkpoint B review's
  B1, 2026-12-15): which of Workspaces' right panels shows (the selected workspace's
  details, the build's panel, the package panel; the one ``place``) and the openers' lines
  that depend on it ("Show it ›") are written by one listener, on every change of what they
  are drawn from, each read when it runs. The build's and the package panel's answers draw
  only what their panel holds, for their own place: an answer of the tick read before the
  page's opening moved the place, delivered after the opening's, switched the panels back
  and left none shown.
- **A view asked by another page** (`PageContext.datasets_view`:
  ``{"view", "workspace", "return_to"}``) is taken, and cleared, by the page's
  next opening: Test's "Import a version…" opens Evaluation data on its
  workspace, with "Back to Test ›" for that visit while Test's workspace stays
  chosen (an opening without a request, or another workspace chosen, ends it).

**Workspaces**: the server's workspace list, the same list Training, Test and
Models choose from (`server_lists.list_workspaces`), drawn with the shared
dataset renderer (`renderers.dataset_identity_html` and its pieces).

- **The panel's title** names its content and count, "Workspaces (5)" (never
  the tab's name again), over one line on what the list is.
- **Columns**, one line each at the owner's window: name, built (UTC), dataset
  fingerprint (12 hex in bold monospace, the full value on Copy; its ⓘ says
  what it is), sources (`renderers.sources_html`: "none (synthetic)" for a
  synthetic build, never "—"), train / val samples, in use (its ⓘ says what
  each marker means).
- **Markers:** "serving reads this workspace" (accent, as Test marks it) from
  the status's ``current_data_dir``; "same dataset as served" for another
  listed workspace with the same **full** fingerprint (a relation, plain
  text); "● in your Training run bar" from this browser session's run-bar
  selection (`PageContext.training_workspace`); "not trainable: <why>" (the
  run bar's grey tag, `renderers.not_trainable_chip`) rows stay listed.
- **Details** of the selected row, titled by that relation ("Selected
  workspace", never its name again), with its origin and record in the run
  bar's form (`renderers.dataset_marks_html`): the shared body
  (`renderers.dataset_details_html`: the fingerprint with Copy, the disease
  split and seeds, one fact per row, the manifest's files behind "Manifest
  contents (N files) ›"), how many **data versions** are mapped against it
  (`versions_html`: Evaluation data lists them, once), and how it compares
  with the other listed workspaces ("Same graph build as …, another cut: …";
  "Same dataset as …"). The manifests and the registry are read once per
  refresh (`read_datasets`), not on each selection.
- **Data versions**: the registry's versions mapped against each workspace's
  graph, read by the registry's one listing (`server_lists.list_cohort_versions`)
  and compared by the one comparison Test and Diagnosis use
  (`workspaces.workspace_binding`, `binding_state`). Evaluation data lists
  them and imports one (`evaluation_import`).
- **No absolute path, for any request**: the list is read through the
  dashboard's one workspace reader (`src/webui/components/workspaces.py`): a
  path under the root is cut to the part inside it, any other absolute path (a
  link's target outside the root) becomes "a path outside the workspaces
  root", and a refused root setting is said without its path.
- **"Use for training ›"** selects the workspace in this session's Training run
  bar and opens Training; it changes nothing on the server, the served model
  included (`USE_NOTE`, the one place the page says so; A19). It is queued in the
  group of every writer of that workspace
  (`PageContext.training_workspace_writes`), after any render of Training's run
  bar asked before it.
- **Building a workspace** (the Datasets round, T06): **New workspace…** in the
  list's footer opens the build form in the details' place, and the build it
  starts is drawn there, as its stages (`build_form`); a build this tab started
  selects its new workspace when it is published, its details opening with
  "● New: your build published it." (`build_form.NEW_LINE`). With no workspaces
  folder, the table's place shows the folder's notice
  (`workspaces.setting_notice`, drawn once by `renderers.notice_block`), its
  link to Settings › Data locations the one next step; with a folder that lists
  no workspace, its own empty words and its next step, New workspace… or
  Import package… (`BUILD_NEXT`). The command line stays documented in the deployment guides,
  never shown here (INTERFACE_SPEC §5.5, §5.6).
- **Sources (n)** in the selected workspace's details: the source files its
  dataset record names, each by role, declared version, digest and how it was
  acquired, joined by digest to the source store's receipts
  (`workspaces.record_sources`, `server_lists.list_sources`,
  `renderers.source_row_html`); a file the store does not keep reads "Not kept
  here" (absent), one it keeps with no receipt "Unknown" (INTERFACE_SPEC §3).
- **Laid out by what it holds** (the UI sweep of 2026-11-22): the two panels
  grow from their own bases (`--shep-panel-basis`, `--shep-panel-grow`), the
  table's panel no narrower than the table with its optional columns
  dropped (Built and Sources, `shep-col-opt`; the shell's fit drops them
  while the whole table does not fit, and the selected row's details then
  say them), and an empty list asks for no table's width.

What every request sees is read from small JSON files (the manifest, the
dataset record, the build record, the registry's version manifests, the source
store's receipts), never a checkpoint, so a request D8 refuses sees the same
lists. The acts are gated (D8): a build and its cancel (`build_form`), a
download and the source settings (`sources_view`), an import and the checkpoint
list a KG edge set is taken from (`evaluation_import`); "Use for training ›"
changes only this session's run bar.

Module: src/webui/components/datasets_page.py
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

import gradio as gr

from src.api.services.training_manager import training_manager
from src.webui.components import build_form as bf
from src.webui.components import datasets_packages as dp
from src.webui.components import evaluation_import as ev
from src.webui.components import notify
from src.webui.components import package_panel as pp
from src.webui.components import renderers as r
from src.webui.components import sources_view as sv
from src.webui.components.help import help_button
from src.webui.components.served_status import read_status, serving_workspace
from src.webui.components.workspaces import (
    OUTSIDE_PATH,
    ROOT_REFUSED,
    binding_state,
    manifest_facts,
    read_workspaces,
    redact,
    registry_listing_notice,
    setting_notice,
    version_row,
    workspace_binding,
)
from src.webui.operator_access import operator_access
from src.webui.shell import page_elem_id, picked, plain_html, progress_on
from src.webui.style import (CELL_ROOMY, COL_OPT, FIT, FIT_WANT, FIT_WIDE, NARROW_ATTR, SAYS_NOTHING,
                             SEG_WHOLE, SIDE)

logger = logging.getLogger(__name__)

#: **The page's views**, the level-3 segmented control's options (label, value):
#: Workspaces first, the default, then Sources and Evaluation data.
WORKSPACES, SOURCES, EVALUATION = bf.VIEW, sv.VIEW, ev.VIEW
VIEWS = (("Workspaces", WORKSPACES), ("Sources", SOURCES), ("Evaluation data", EVALUATION))
#: **The one queued group of every writer of the Datasets selection** (the
#: workspace selected, the version chosen, the view shown): one event at a time,
#: first asked first run, each starting from what the one before it wrote (G4:
#: the refresh, a row's choice and the run bar's change each ran in a group of
#: its own, so a slow refresh wrote back the row it read over one clicked
#: meanwhile). The group is the server's, as Test's selection group is.
DATASETS_SELECTION = "shep-ds-selection"
#: The keyword arguments of every writer of the selection.
SELECTION = {"concurrency_id": DATASETS_SELECTION, "concurrency_limit": 1}
#: ...and of every listener among them (a `.then` step takes the group only): with
#: Gradio's default a choice asked while the same listener's event waits is dropped.
EVERY_ONE = {"trigger_mode": "multiple"}


#: A workspaces folder that is set and lists no workspace (its own words; the
#: folder's notice is for a folder not set or not usable).
NO_WORKSPACE_YET = "No workspace in this folder yet."
#: Its next step, both ways to one led by the need (the WebUI skill's §9; review UX-3: a
#: receiving server, empty by definition, comes for Import package…): the buttons below it.
#: Not drawn while a data job holds the slot (`PAGE_CSS`): the slot's line under them says
#: why both are dimmed.
BUILD_NEXT = ("Next, build one with New workspace…, or bring one from another server with "
              "Import package…")
#: What "Use for training ›" does, beside it: the one place the page says what
#: "in your Training run bar" means (the In use ⓘ names the button, B51-h).
USE_NOTE = ("Selects it in your Training run bar, for this browser tab only, and opens "
            "Training.")
#: The In use column's markers, in plain words (its header's ⓘ; the WebUI
#: skill's §7: the markers stay visible text, the bubble explains them).
PAGE_HELP = {
    # A workspace's Sources (n): the Version its build recorded (K01 part 2, fix round 1, F1).
    # K01 part 2, fix round 4 (D2, 2026-12-21): which kind of value each cell holds, the store's
    # receipt now after "Not recorded at build" among them.
    "ds-ws-src-version": (
        "Version",
        "The release each file had at build, as recorded, else what it declares.\n"
        "- (asked): it declares none, and a release Get asked for it\n"
        "- (read now): read from an older receipt's facts, never written\n"
        "- recorded at build, or where it was built: its build record says so\n"
        "- Not recorded at build · kept here as …: this server's receipt now\n"
        "An Unknown mark: no receipt says what was checked.\n"
        "The digest, not this word, says which bytes a workspace used.",
    ),
    "datasets-in-use": (
        "In use",
        "What uses each workspace now, or a dash when nothing does.\n"
        "- Serving reads this workspace: the served model reads its files.\n"
        "- Same dataset as served: another workspace, same full fingerprint.\n"
        "- In your Training run bar: chosen with Use for training ›.\n"
        "- Not trainable: listed, but training refuses it, for the reason given.",
    ),
}


#: The control the line beside "Use for training ›" explains while it is
#: dimmed: with no workspace listed for want of the workspaces folder, its
#: phrase (R-WHY, `renderers.phrase_line`; the notice is the table's, in view
#: of the button), else the page's words led by the need
#: (`renderers.need_words`).
USE_FOR_TRAINING = "Use for training"
#: Its element id, which a reason beside it names (R-WHY's ``data-for``).
USE_ID = "shep-ds-use"
#: **The line a cause Use for training › and Export… share** (SPEC E.4; the owner's answer 1 (b)
#: of 2026-12-09, as the list's footer's `build_form.BOTH_NOTE_ID`): said once, under both, naming
#: both; each one's own line stands right after it (Use's what it does, Export's own causes).
#: Said in Use's line, it stood between Use and Export…, before the one control it explained
#: (checkpoint B's run: the gate's ``adjacency``, the Datasets walks at zero and empty).
SHARED_NOTE_ID = "shep-ds-side-note"


def use_note_html(data: Mapping[str, Any], name: Optional[str]) -> str:
    """What "Use for training ›" does, or, when it is disabled, why, as visible
    text (M5-3: a not-trainable row disabled it with no reason beside it). Every
    such cause dims Export… too (`datasets_packages.export_state`), so its line
    names both (R-WHY's ``data-for``) and stands under both (`use_lines`). With no
    workspace listed for want of a usable workspaces folder, its relation to the
    folder's notice (said once, in the table's place)."""
    rows = data.get("rows") or []
    row = next((x for x in rows if x["name"] == name), None)
    both = f"{USE_ID} {dp.EXPORT_ID}"
    if not rows and data.get("notice"):
        return r.phrase_line(data["notice"], control=both)
    if not rows:
        return r.marked_line("neutral", r.need_words("no workspace is listed yet"), control=both)
    if row is None:
        return r.marked_line("neutral", r.need_words("choose a workspace in the list first"),
                             control=both)
    if not row.get("trainable"):
        why = row.get("not_trainable") or "not trainable"
        words = r.need_words(f"not trainable: {r.not_trainable_words(row)}")
        return (f'<p class="shep-reason" title="{r.e(why)}" data-for="{both}" id="{USE_ID}-why">'
                f'{r.DISABLED_MARK}<span>{r.e(words)}</span></p>')
    return f'<span class="shep-note">{USE_NOTE}</span>'


def use_lines(data: Mapping[str, Any], name: str | None, *,
              allowed: bool = True) -> tuple[str, str]:
    """`use_note_html`'s line in its place: right after Use for training › while it says what
    the button does, else under Use for training › and Export…, the cause both share
    (`SHARED_NOTE_ID`). For a request D8 refuses, Export…'s own D8 phrase follows that cause
    there (`datasets_packages.export_state` then says nothing after Export…): said after
    Export… in its group, it stood between Use for training › and their shared cause, a
    control between a dimmed control and its words (checkpoint B's run, read-only at zero and
    empty). Returns Use's own line and the shared one, one of them empty."""
    row = next((x for x in data.get("rows") or [] if x["name"] == name), None)
    line = use_note_html(data, name)
    if row is not None and row.get("trainable"):
        return line, ""
    if not allowed:
        line += r.phrase_line("d8", control=dp.EXPORT_ID, lock=True)
    return "", line

def read_datasets() -> Dict[str, Any]:
    """The page's data for one session, read once per refresh: the server's
    workspaces as the dashboard shows them (`workspaces.read_workspaces`: every
    reason without an absolute path, each manifest's state), each manifest's
    facts (what it binds, seeds, split counts, the source files its record
    names), the serving workspace's name, and why none is listed; the source
    store's files (`build_form.read_source_files`: the build form's choices and the
    details' Sources, joined by digest). Each name resolves through one listing
    of the root."""
    listed = read_workspaces()
    root, directories = listed["root"], listed["directories"]
    from src.api.services.server_lists import task_readiness

    rows = []
    for row in listed["rows"]:
        facts, problem = (manifest_facts(directories[row["name"]], root)
                          if row["manifest"] == "read" and row["name"] in directories
                          else (None, row["not_trainable"]))
        row["facts"], row["facts_problem"] = facts, problem
        # Fine-tune's own answer, from small JSON files (W3's "Fine-tune tasks").
        row["tasks"] = task_readiness(row["name"]) if row.get("trainable") else None
        rows.append(row)
    status, _problem = read_status()
    serving = (serving_workspace(status, rows, directories=directories)
               if status is not None else None)
    versions, registry_problem, registry_notice = _read_versions(root)
    for row in rows:
        row["versions"] = _bound_versions(row, versions, directories)
    source_files, sources_notice, sources_unread = bf.read_source_files()
    return {"rows": rows, "serving": serving, "problem": listed["problem"],
            "notice": listed["notice"], "status_read": status is not None,
            "versions": versions, "registry_problem": registry_problem,
            "registry_notice": registry_notice, "source_files": source_files,
            "sources_notice": sources_notice, "sources_unread": sources_unread,
            "transfer_notice": dp.transfer_notice()}


def _read_versions(root: Any) -> tuple:
    """The registry's versions as plain data (`workspaces.version_row`, their
    manifests only, no report store), read by the registry's one listing
    (`server_lists.list_cohort_versions`, Test's), why none is listed,
    without a path, and the registry's notice (`workspaces.setting_notice`:
    not set, or set and not usable; chosen by the setting, never by words)."""
    from src.api.services.server_lists import list_cohort_versions
    from src.config.server_settings import cohort_registry

    listing = list_cohort_versions(contents=True)
    problem = redact(listing.problem, root) if listing.problem else None
    # The setting's own notice where the setting is the cause, else the listing's problem in
    # parts (`registry_listing_notice`; the review of LR2b, R2-TR-5: "No registry is listed:
    # …" and "No version is listed: …" were plain sentences after a fixed prefix).
    notice = (setting_notice(cohort_registry()) or registry_listing_notice(problem)
              if problem else None)
    return [version_row(item) for item in listing.items], problem, notice


def _bound_versions(row: Mapping[str, Any], versions: List[Mapping[str, Any]],
                    directories: Mapping[str, Any]) -> Dict[str, Any]:
    """Which registered versions were mapped against `row`'s graph, by the one
    comparison Test and Diagnosis use (`workspace_binding`, `binding_state`):
    the labels bound to it, how many were mapped against another graph or
    cannot be read, and why none could be checked (`problem`, its words
    without a path). A listed row whose directory was not reached (a name
    that resolves outside the root, or cannot be resolved) is not checked for
    the row's own reason, never Test's "no workspace is chosen": on this page
    the row is the chosen one."""
    none = {"bound": [], "another": 0, "changed": 0, "unknown": 0}
    if not versions:
        return {**none, "problem": None}
    directory = directories.get(row["name"])
    if directory is None:
        why = str(row.get("not_trainable") or "the workspace was not reached").rstrip(". ")
        return {**none, "problem": why}
    binding = workspace_binding(directory, row)
    if binding.get("problem"):
        return {**none, "problem": binding["problem"]}
    states: Dict[str, List[str]] = {"bound": [], "another": [], "changed": [], "unknown": []}
    for version in versions:
        states[binding_state(version, binding)[0]].append(str(version.get("label")))
    return {"bound": states["bound"], "another": len(states["another"]),
            "changed": len(states["changed"]), "unknown": len(states["unknown"]),
            "problem": None}


def _marks(row: Mapping[str, Any], data: Mapping[str, Any], run_bar: Optional[str]) -> List[str]:
    """The In use column's facts for `row`, each one mark (the column's role holds each whole
    while the table has the room, `COLUMNS`); a dash alone when nothing uses it."""
    marks = []
    serving_row = next((x for x in data.get("rows") or [] if x["name"] == data.get("serving")),
                       None)
    if row["name"] == data.get("serving"):
        marks.append('<span class="shep-mark shep-mark-serve">serving reads this workspace</span>')
    elif (serving_row is not None and r.is_digest(row.get("dataset_fingerprint"))
          and row.get("dataset_fingerprint") == serving_row.get("dataset_fingerprint")):
        marks.append('<span class="shep-sub">same dataset as served</span>')
    if run_bar and row["name"] == run_bar:
        marks.append(r.status_mark("ok", "in your Training run bar"))
    if not row.get("trainable"):
        marks.append(r.not_trainable_chip(row))
    return marks or [f'<span class="shep-muted">{r.NO_VALUE}</span>']


def _fingerprint_missing(row: Mapping[str, Any]) -> str:
    """Why a workspace has no dataset fingerprint: its split manifest is not
    there ("Not recorded"), or it is there and was not read ("Unknown", its
    reason in the title): never "—"."""
    if row.get("manifest") == "absent":
        return r.status_mark("neutral", r.NOT_RECORDED)
    why = row.get("not_trainable") or "the split manifest was not read"
    return f'<span title="{r.e(why)}">{r.status_mark("neutral", r.UNKNOWN)}</span>'


#: The selected row's mark: a plain table's rows take `aria-current`, never
#: `aria-selected` (the WebUI skill's §8).
CURRENT = ' aria-current="true"'


def empty_html(data: Mapping[str, Any]) -> str:
    """**The table's place with no workspace listed**, on the panel's content
    edge (`shep-ds-empty`), in its own words per cause, each with one next step
    (the WebUI skill's §9): no workspaces folder, or one set and not usable, the
    folder's notice (`renderers.notice_block`, said once on the page), its link
    to Settings › Data locations the step; a folder that lists none,
    `NO_WORKSPACE_YET` and the build's button below (`BUILD_NEXT`); a list that
    could not be read, its reason."""
    notice = data.get("notice")
    if notice:
        inner = r.notice_block(notice)
    elif data.get("problem"):
        inner = f'<p class="shep-empty">{r.status_mark("error", data["problem"])}</p>'
    else:
        inner = (f'<div class="shep-empty"><p>{r.e(NO_WORKSPACE_YET)}</p>'
                 f'<p class="shep-ds-next">{r.e(BUILD_NEXT)}</p></div>')
    return f'<div class="shep-ds-empty">{inner}</div>'


class Column(NamedTuple):
    """**One column of the workspaces table, declared by its role** (K6, roles never strings:
    the owner's decision of 2026-11-24). `role` says how its words hold together, in its header
    and in every cell alike (`ROLES`); `optional`: a narrow table drops it (`style.COL_OPT`);
    `num`: figures, end-aligned; `help`: its header's ⓘ (key, title); `classes`: its cells' own
    classes (the page's style sheet: a column's least width, tabular figures)."""

    head: str
    role: str
    optional: bool = False
    num: bool = False
    help: Optional[Tuple[str, str]] = None
    classes: str = ""


#: **How each role's words hold together**: a name breaks only before its own separators
#: (`renderers.name_pieces_html`); sources are prose that wraps; a fact is short words, each
#: fact read as one while the table has the room and wrapping only where keeping it whole
#: would cost the table a column (`style.CELL_ROOMY`, the layout pass's second measure); a
#: number (figures, a fingerprint and its Copy) is whole always (``shep-nowrap``); a date and
#: its time are one unit that parts only between them (`renderers.bound_html`, the skill's
#: text roles; LR4p3: the Built cell was a ``nowrap`` bar). A fact's, a number's or a date's
#: header is words held whole while the table has the room.
ROLES = ("name", "sources", "fact", "number", "date")
#: **The workspaces table's columns, each by its role** (the header and the cells read them
#: alike; no list of headers decides a mark). The fingerprint and Train / val are numbers:
#: whole always, as their cells were (read as facts, at 1366 x 768 configured the wide form
#: wrapped "20 /" over "5" and the fingerprint's Copy under it); Built is a date.
COLUMNS = (
    Column("Name", "name", classes="shep-ds-name shep-w600"),
    Column("Built (UTC)", "date", optional=True, classes="shep-ds-date"),
    Column("Dataset fingerprint", "number", help=("dataset-fingerprint", "Dataset fingerprint")),
    Column("Sources", "sources", optional=True, classes="shep-ds-src"),
    Column("Train / val", "number", num=True),
    Column("In use", "fact", help=("datasets-in-use", "In use"), classes="shep-ds-use"),
)
#: The roles whose header is words held whole while the table has the room.
_HELD_HEADS = ("fact", "number", "date")


def _classes(column: Column, *, head: bool) -> str:
    """A column's header or cell classes, from its declaration."""
    names = [] if head else column.classes.split()
    names += ["shep-num"] if column.num else []
    names += ["shep-nowrap"] if column.role == "number" and not head else []
    names += [COL_OPT] if column.optional else []
    return f' class="{" ".join(names)}"' if names else ""


def _held(column: Column, inner: Any, *, head: bool = False) -> str:
    """A header's or a cell's content as its role holds it (`ROLES`): a fact's or a number's
    header, and each of a fact column's facts (one, or several marks: In use), whole while
    the table has the room (`style.CELL_ROOMY`), the cell breaking only between them."""
    facts = [inner] if isinstance(inner, str) else list(inner)
    if column.role in (_HELD_HEADS if head else ("fact",)):
        facts = [f'<span class="{CELL_ROOMY}">{fact}</span>' for fact in facts]
    return " ".join(facts)


def head_html(column: Column) -> str:
    """A column's header, by its role (`COLUMNS`)."""
    words = r.e(column.head) + (help_button(*column.help) if column.help else "")
    return f'<th scope="col"{_classes(column, head=True)}>{_held(column, words, head=True)}</th>'


def cell_html(column: Column, inner: Any) -> str:
    """A cell of a column, by its role (`COLUMNS`)."""
    return f"<td{_classes(column, head=False)}>{_held(column, inner)}</td>"


def table_html(data: Mapping[str, Any], run_bar: Optional[str], selected: Optional[str], *,
               marked: bool = True) -> str:
    """The workspaces table; each row selects its details, its header and cells drawn by
    each column's declared role (`COLUMNS`). A fit box (`style.FIT`): while the whole table
    does not fit its panel, its optional columns (Built, Sources) are not drawn
    (`style.NARROW_ATTR`). Not `marked` while the import form or a package job holds the
    details' place (SPEC E.4, I.12 item 16): the selected row is no row beside its details
    then, so it carries no ``aria-current`` (its look is the page's style's, keyed on what
    the place holds)."""
    rows = data.get("rows") or []
    if not rows:
        return empty_html(data)
    digits = r.distinguishing_digits(x.get("dataset_fingerprint") for x in rows)
    body = []
    for row in rows:
        name = row["name"]
        fingerprint = row.get("dataset_fingerprint")
        built = r.built_date(row.get("build"))
        fp_cell = (r.fingerprint_value(fingerprint, what=f"dataset fingerprint of {name}",
                                       digits=digits)
                   if r.is_digest(fingerprint) else _fingerprint_missing(row))
        on = name == selected
        cells = (r.name_pieces_html(name), r.bound_html(built) if built else r.NOT_RECORDED.lower(),
                 fp_cell, r.sources_html(row),
                 r.e(r.pair_text(row.get("train_samples"), row.get("val_samples"))),
                 _marks(row, data, run_bar))
        body.append(
            # A plain table's selected row is `aria-current` (the skill's §8).
            f'<tr class="{"shep-on" if on else ""}" data-key="{r.e(name)}" tabindex="0"'
            f'{CURRENT if on and marked else ""}>'
            + "".join(cell_html(column, inner) for column, inner in zip(COLUMNS, cells))
            + "</tr>")
    return (
        f'<div class="shep-tbl-wrap {FIT}"><table class="shep-tbl shep-dstbl {FIT_WIDE}" '
        'aria-label="Workspaces">'
        f'<thead><tr>{"".join(head_html(column) for column in COLUMNS)}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div>')


#: The first panel's one-line description, under its title.
INTRO = "On the server: the same list Training, Test and Models choose from."


def header_html(data: Mapping[str, Any]) -> str:
    """The panel's title by its content and count, "Workspaces (5)" (R-30:
    never the selected tab's name again; never "read-only", which names the
    role D8 refuses), and its one-line description, which defines nothing (the
    fingerprint's ⓘ is on its column, R-34)."""
    count = len(data.get("rows") or [])
    return (f'<div class="shep-panel-hd"><h2>Workspaces <span class="shep-muted">({count})'
            f'</span></h2></div><p class="shep-intro">{INTRO}</p>')


#: The bound files two workspaces share when they come from one graph build
#: (by their names in `workspaces.BOUND_ROLES`).
_GRAPH_BUILD = ("Graph", "Node features", "Edge index", "Node counts", "Dataset record")


def _names(names: List[str], limit: int = 3) -> str:
    shown = ", ".join(f"<b>{r.e(n)}</b>" for n in names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


def comparison_html(row: Mapping[str, Any], rows: List[Mapping[str, Any]]) -> str:
    """How the selected workspace compares with the other listed ones, on the
    full digests its manifest binds: "Same dataset as …" (the same full
    fingerprint), "Same graph build as … (graph, tensors and record
    identical), another cut: … differ"."""
    fingerprint, facts = row.get("dataset_fingerprint"), row.get("facts")
    if not r.is_digest(fingerprint) or not facts:
        return ""
    bound = dict(facts["bound"])
    same_dataset, cuts = [], {}
    for other in rows:
        if other is row or not other.get("facts"):
            continue
        if other.get("dataset_fingerprint") == fingerprint:
            same_dataset.append(other["name"])
            continue
        theirs = dict(other["facts"]["bound"])
        if not all(r.is_digest(bound.get(k)) and bound.get(k) == theirs.get(k)
                   for k in _GRAPH_BUILD):
            continue
        differ = []
        if other["facts"].get("allocation_seed") != facts.get("allocation_seed"):
            differ.append("the allocation seed")
        if (other.get("train_samples"), other.get("val_samples")) != (
                row.get("train_samples"), row.get("val_samples")):
            differ.append("the sample counts")
        cuts.setdefault(tuple(differ), []).append(other["name"])
    parts = []
    if same_dataset:
        parts.append(f"Same dataset as {_names(same_dataset)}: the same full fingerprint, so "
                     "the same recorded build.")
    for differ, names in cuts.items():
        verb = "differs" if len(differ) == 1 else "differ"
        what = (" and ".join(differ) + f" {verb}, so the samples and the dataset fingerprints "
                "differ") if differ else "the samples differ, so the dataset fingerprints differ"
        parts.append(f"Same graph build as {_names(names)} (graph, tensors and record "
                     f"identical), another cut: {what}.")
    return "".join(f'<p class="shep-compare">{p}</p>' for p in parts)


#: The details panel's title: the row it shows by its relation (B51-h: the
#: selected row beside it names it; the title never says the name again).
DETAILS_TITLE = "Selected workspace"
#: The details with no row chosen: a row to select, or, with none listed, what
#: will appear (the list's own place says why none is listed and what to do).
DETAILS_SELECT = "Select a dataset to see what its manifest binds."
DETAILS_NONE = "A workspace’s details show here once the list holds one."


def fresh_line(name: Optional[str], line: Optional[str] = None,
               models: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """**What a job of this tab published, for the details' first lines** (`details_html`'s
    `fresh`): the workspace's name and its lines (HTML its renderers built): a build's
    "● New: your build published it." (`build_form.NEW_LINE`, B5) unless `line` is given (a
    package import's outcome, `package_panel.import_done_html`, which names its package:
    ``imported``, and what its "Show it in Models ›" hands over, ``models``,
    `datasets_packages.models_pick`); None for no name."""
    if not name:
        return None
    if line:
        return {"name": name, "line": line, "imported": True,
                "models": dict(models) if isinstance(models, Mapping) else None}
    return {"name": name, "line": f'<p class="shep-ds-lead">{r.status_mark("ok", bf.NEW_LINE)}</p>',
            "imported": False}


#: The details' row of the newest package import into the workspace (SPEC E.3, I.12 item 10).
IMPORTED_TITLE = "Imported (UTC)"


def imported_html(row: Mapping[str, Any], *, said: bool) -> str:
    """**Imported (UTC)**, the details' first row, from the newest package import into the
    workspace (`WorkspaceItem.imported`): its time, and the package it came from unless the
    lines above it name it already (`said`: the import's own outcome, I.12 item 10); "" for
    a workspace no package was imported into."""
    imported = row.get("imported")
    if not isinstance(imported, Mapping) or not imported.get("imported_at"):
        return ""
    when = str(imported["imported_at"])
    when = when[:16].replace("T", " ") if len(when) >= 16 else when
    value = r.bound_html(when)
    if not said and imported.get("package"):
        value += r.e(", from ") + r.name_pieces_html(imported["package"])
    return r.summary_list([(IMPORTED_TITLE, value)])


def details_html(data: Mapping[str, Any], name: Optional[str],
                 fresh: Optional[Mapping[str, Any]] = None, *, allowed: bool = False) -> str:
    """The selected workspace's details: titled by its relation
    (`DETAILS_TITLE`), with its origin and record in the run bar's form
    (`renderers.dataset_marks_html`; the table shows neither); first, when a
    job of this tab published it (`fresh`, `fresh_line`), its lines: a build's
    "● New: your build published it." (`build_form.NEW_LINE`, B5), a package
    import's outcome (SPEC E.3, I.12 items 9, 25); then **Imported (UTC)**
    (`imported_html`) for a workspace a package was imported into; the shared details body
    (`renderers.dataset_details_html`, as Training's popover shows it, less what
    the selected row shows), the source files it was built from
    (`sources_group_html`), its data versions and how it compares with the
    other listed workspaces. `allowed`: D8's answer for this request, for the group's operator
    control (Build from these sources…, KG K01 commit 6)."""
    rows = data.get("rows") or []
    row = next((x for x in rows if x["name"] == name), None)
    if row is None:
        said = (DETAILS_SELECT if rows else DETAILS_NONE)
        return (f'<div class="shep-panel-hd"><h2>{DETAILS_TITLE}</h2></div>'
                f'<div class="shep-panel-bd"><p class="shep-empty">{said}</p></div>')
    head = (f'<div class="shep-panel-hd"><h2>{DETAILS_TITLE}</h2>'
            f'{r.dataset_marks_html(row)}</div>')
    body = r.dataset_details_html(row, row.get("facts"), problem=row.get("facts_problem"))
    # Named by the workspace (`renderers.keep_as`): its manifest's and its
    # versions' disclosures are never drawn open for another one selected.
    new = (str(fresh.get("line") or "") if isinstance(fresh, Mapping)
           and fresh.get("name") == row["name"] else "")
    group = sources_group_html(data, row, allowed=allowed)
    return (head + f'<div class="shep-panel-bd"{r.keep_as(row["name"])}>' + new
            + imported_html(row, said=bool(new) and bool(fresh.get("imported")))
            + optional_html(row, grouped=bool(group)) + body + tasks_html(row) + group
            + versions_html(data, row) + comparison_html(row, list(rows)) + "</div>")


#: The details' row naming which tasks a trainable workspace can be fine-tuned for.
TASKS_TITLE = "Fine-tune tasks"


def tasks_html(row: Mapping[str, Any]) -> str:
    """**Fine-tune tasks** (the mockup W3; H04): which tasks this workspace is ready for
    and why the others are not, in Fine-tune's words ("Disease is ready. Gene and
    Patients-like-me are not ready: no functional fixture.";
    `server_lists.task_readiness`, `renderers.tasks_readiness_words`). Nothing for a
    workspace that is not trainable, which its details already say. *A20 (T08,
    2026-11-30): the details had no task row, so a build's tasks were seen only on
    Fine-tune.*"""
    readiness = row.get("tasks")
    if not row.get("trainable") or not isinstance(readiness, Mapping):
        return ""
    said = r.tasks_readiness_words(readiness)
    return r.summary_list([(TASKS_TITLE, r.e(said))]) if said else ""


#: The Sources group's title and its table's accessible name.
SOURCES_TITLE = "Sources"
#: Under it, for a workspace a package brought whose source files this server does not keep
#: (review UX-5): the one way to keep them here.
SOURCES_NOT_KEPT_NEXT = "Import its workspace package with the source files to keep them here."
#: **A file's version as its build recorded it** (KG K01 commit 6, BACKLOG 123; the K01-K03
#: design, D1.11; F14, P2-15; K01 part 2, fix round 1, F1 and PI-3, 2026-12-21): its receipts'
#: facts in the build record's ``sources`` section, here, or where a package's workspace was built
#: (those receipts are the origin's, never joined to this store); a role the build named by path
#: has none (P3-7).
RECORDED_AT_BUILD = "recorded at build"
RECORDED_THERE = "recorded where it was built"
BUILT_BY_PATH = "Built from files named by path: no receipt"
#: A file whose build record holds no release of it and that this store keeps (D2; K01 part 2,
#: fix round 4, 2026-12-21): that first, then this server's receipt now (`KEPT_HERE_AS`).
NOT_RECORDED_AT_BUILD = "Not recorded at build"
KEPT_HERE_AS = "kept here as"
KEPT_HERE = "kept here:"
KEPT_HERE_UNDECLARED = "kept here, not declared"
#: The ⓘ of Sources (n)'s Version, the column's own (K01 part 2, fix round 1, F1: it was Sources'
#: text, "The release a file belongs to, else the version it declares", over cells that read
#: the version each file declares).
VERSION_HELP = "ds-ws-src-version"


#: The build record's HPO trio part of each role it holds (`workspace_build.hpo_trio`).
_TRIO_PART = {"hpo": "ontology", "phenotype_hpoa": "phenotype_hpoa",
              "genes_to_phenotype": "genes_to_phenotype"}


def _recorded_release(section: Mapping[str, Any], role: str,
                      facts: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """The release a file had at build and how it is known, from its build record (K01 part 2,
    fix round 2, P2-1): the HPO trio's part for HPO, phenotype.hpoa and the gene file (the
    release the build parsed, or the one its receipts recorded as asked: `hpo_trio`), whatever
    named the file and whatever its receipts hold; else its receipts' (`facts`). (None, None)
    for none: MONDO named by path or found, whose record holds the version it declared only
    (the dataset record's, which today's words say)."""
    trio = section.get("hpo_trio")
    part = trio.get(_TRIO_PART.get(role, "")) if isinstance(trio, Mapping) else None
    if isinstance(part, Mapping) and isinstance(part.get("release"), str) and part["release"]:
        return part["release"], str(part.get("basis") or "")
    if facts.get("release"):
        return str(facts["release"]), str(facts.get("basis") or "")
    return None, None


def recorded_version_html(row: Mapping[str, Any], role: Any, digest: Any, *,
                          kept: bool = False, item: Mapping[str, Any] | None = None) -> str | None:
    """**The release a file had at build, as its build record says it** (D1.11), from the
    workspace's build record (`WorkspaceItem.build`'s ``sources``,
    `artifacts.BUILD_SOURCES_RULE`; read as written, never looked up in this store by its
    receipts' names), in Sources' words for the same facts (`sources_view.file_release`,
    `SHORT_BASIS`): the release, with how it is known ("2026-08-01 (asked)", "2026-11-03 (read
    now)"), "▲ Receipts disagree", else the version its newest receipt declared ("○ Not
    declared" for none). ", recorded where it was built" after it for a workspace a package
    brought (this server got its files again, with none of those facts), ", recorded at build"
    for a file this store no longer keeps (`kept`). "Built from files named by path: no
    receipt" for an annotation file not kept here that the build named by path (or found by
    itself), after its release where the record says one. None where the record says nothing of
    this file (a workspace built before K01, a section not read, another digest, a file named by
    path with no release recorded and not kept here, or kept with no listing item given): today's
    words then, the version the store's receipts say it declares. *K01 part 2, fix round 1 (F1, PI-3, 2026-12-21): it was read only
    for an annotation file not kept here, and said the version it declared, so a kept file read
    its declared version under Sources' ⓘ, which says the release, and the release a Get asked
    for reached no page of a server that imported the workspace.* *K01 part 2, fix round 2
    (P2-1, 2026-12-21): it read the receipts' facts only, so a file named by path and kept
    here, and one built from receipts written before K01, read the version they declared
    ("Disease annotations 2026-09-02") while the record's HPO trio held the release the build
    parsed (2026-09-01, 2026-08-01); every K01-built file now reads the record's release
    (`_recorded_release`), whatever named it and whatever its receipts hold.* *K01 part 2, fix
    round 3 (the third probe's D, 2026-12-21): a file the record holds neither a release nor
    receipts of (named by path or found: the gene file, MONDO) that this store keeps (`item`, its
    listing item) reads as Datasets › Sources reads it (`sources_view.release_html`); it read the
    version it declares alone, "○ Not declared" for a gene file kept with a receipt asked
    2026-09-01, where Sources and the build form said "2026-09-01 (asked)" and "2026-09-01".*
    *K01 part 2, fix round 4 (the fourth probe's D2, 2026-12-21; revises fix round 3): the cell
    reads the build record alone. A file it holds no release of that this store keeps says that
    first, then the store's value as this server's receipt now: "○ Not recorded at build · kept
    here as 2026-09-01 (asked)" (the gene file named by path or found), never the store's value
    alone, which read as if the build had recorded it (a receipt asked after the build too). An
    ontology named by path or found reads the release its dataset record's declaration (the
    version it declared, recorded at build) gives by the release rule, as the build's HPO trio
    reads HPO's, kept here or not ("2026-11-03", ", recorded at build" once it is not kept); a
    declaration the rule does not read as a release is said as one
    (`sources_view.declared_html`).*"""
    from src.config.kg_sources import ONTOLOGY_ROLES, release_of

    section = (row.get("build") or {}).get("sources")
    roles = section.get("roles") if isinstance(section, Mapping) else None
    entry = roles.get(role) if isinstance(roles, Mapping) else None
    if not isinstance(entry, Mapping) or entry.get("sha256") != digest:
        return None
    store_named = entry.get("named_by") == "store"
    receipts = ([x for x in entry.get("receipts") or () if isinstance(x, Mapping)]
                if store_named else [])
    imported = isinstance(row.get("imported"), Mapping) and bool(row["imported"].get("imported_at"))
    where = RECORDED_THERE if imported else None if kept else RECORDED_AT_BUILD
    tail = f", {where}" if where else ""
    facts = (sv.file_release(str(role), {"receipts": receipts}) if receipts
             else {"basis": None, "release": None, "declared": None})
    if facts["basis"] == "disagree":
        return r.status_mark("warn", f"{sv.RECEIPTS_DISAGREE}{tail}")
    by_path = (r.status_mark("neutral", BUILT_BY_PATH)
               if not store_named and not kept and role in r.ANNOTATION_ROLES else "")
    release, basis = _recorded_release(section, str(role), facts)
    declared = facts["declared"]
    if release is None and not receipts and role in ONTOLOGY_ROLES:
        # Named by path or found: the release the version it declared gives by the release rule,
        # as its dataset record holds that version (fix round 4, D2), as the trio reads HPO's.
        declared = _recorded_declaration(row, str(role), digest)
        if declared is not None:
            release, basis = release_of(str(role), declared)
    if release:
        short = sv.SHORT_BASIS.get(str(basis), "")
        said = (r.bound_html(f"{release}{tail}") if not short
                else r.bound_html(release) + f' <span class="shep-muted">{r.e(short)}</span>'
                + r.e(tail))
        return f"{said} {by_path}" if by_path else said
    if isinstance(declared, str) and declared:
        # A declaration the release rule does not read as a release: said as one (fix round 4, D).
        return sv.declared_html(declared) + r.e(tail)
    if not receipts:
        # The record holds nothing of its release (named by path or found: the gene file). Kept
        # here: that first, then this server's receipt now (fix round 4, D2), never the store's
        # value alone, as if the build had recorded it.
        if by_path or item is None:
            return by_path or None
        now = sv.file_release(str(role), item)
        if now["release"]:
            kept_now = f"{r.e(KEPT_HERE_AS)} {sv.release_html(str(role), item)}"
        elif now["basis"] != "disagree" and not now["declared"]:
            kept_now = r.e(KEPT_HERE_UNDECLARED)
        else:
            kept_now = f"{r.e(KEPT_HERE)} {sv.release_html(str(role), item)}"
        return r.status_mark("neutral", NOT_RECORDED_AT_BUILD) + r.SEP + kept_now
    return r.status_mark("neutral", f"{r.NOT_DECLARED}{tail}")


def _recorded_declaration(row: Mapping[str, Any], role: str, digest: Any) -> str | None:
    """The version `role`'s file with `digest` declared, as the workspace's dataset record holds
    it (``facts.sources``: `workspaces.record_sources`), recorded at build; None for none."""
    for entry in (row.get("facts") or {}).get("sources") or ():
        if (isinstance(entry, Mapping) and entry.get("role") == role
                and entry.get("digest") == digest):
            declared = entry.get("declared_version")
            return declared if isinstance(declared, str) and declared else None
    return None


def sources_group_html(data: Mapping[str, Any], row: Mapping[str, Any], *,
                       allowed: bool = False) -> str:
    """**Sources (n)**: each source file the workspace's dataset record names
    (`workspaces.record_sources`), by role in the order a build reads them, its
    declared version, its 12-hex digest and how it was acquired, joined by digest
    to the source store's receipts (`renderers.source_row_html`, INTERFACE_SPEC
    §2.6). A file the store keeps with a receipt reads the receipt's version and
    method; an ontology the store does not keep reads the release its record
    declares, an annotation file (whose release no record declares) "Unknown"
    (§3), and how either was acquired "○ Not kept here" (`renderers.NOT_KEPT_HERE`,
    review UX-5: absent, not unknown), with, for a workspace a package brought,
    the one way to keep them (`SOURCES_NOT_KEPT_NEXT`). Nothing for a synthetic
    build, which names none (its table cell says so), or a record not verified
    (its state is the header's). **A file whose role's folder the system refused**
    (`data["sources_unread"]`, `build_form.read_source_files`; N3 fix round 2, N2,
    2026-12-20) reads "✕ Cannot be read" (`renderers.FOLDER_UNREAD`), and after the table
    that folder's stage, class and the administrator's step, as Datasets › Sources says
    them: whether it is kept is not known, so never "Not kept here" and no package import
    offered for it. **A kept file whose own read the system refused** (its ``unread``,
    `build_form.read_source_files`; N3 fix round 3, 2026-12-20: it read "○ Unknown") reads
    the same, with its own words after the table. **A file its build record describes** reads
    the release it had at build, as that record says it (`recorded_version_html`; KG K01 commit
    6, D1.11, an annotation file the store no longer keeps; K01 part 2, fix round 1, F1 and
    PI-3, 2026-12-21: every file the record describes, kept here or not, under the column's own
    ⓘ, `VERSION_HELP`), a workspace built before K01 as before. **Build from these sources…**
    closes the
    group (`build_form.build_from_html`, D1.10; operator only: `allowed`, D8's answer for this
    request), its words saying which files are not ready here, so for an operator they say
    the one way to keep a package's files too, and `SOURCES_NOT_KEPT_NEXT` is not said again."""
    entries = ((row.get("facts") or {}).get("sources")) or []
    if not entries:
        return ""
    store = {(f.get("role"), f.get("sha256")): f for f in data.get("source_files") or []}
    # The store read (its folder usable): a file it does not list is not kept here (absent),
    # never "Unknown" (review UX-5).
    store_read = data.get("sources_notice") is None and "source_files" in data
    unread_roles = data.get("sources_unread") or {}
    order = {role: place for place, role in enumerate(r.SOURCE_ROLE_NAMES)}
    body = []
    absent = 0
    why: list[str] = []
    for entry in sorted(entries, key=lambda x: order.get(x.get("role"), len(order))):
        role, digest = entry.get("role"), entry.get("digest")
        receipts = (store.get((role, digest)) or {}).get("receipts") or ()
        # Its role's folder, or its own read, the system refused (N2; fix round 3).
        said = (unread_roles.get(role) if (role, digest) not in store
                else (store.get((role, digest)) or {}).get("unread"))
        unread = store_read and bool(said)
        if unread and said not in why:
            why.append(said)
        kept = not store_read or (role, digest) in store or unread
        absent += not kept
        # The release its build recorded, kept here or not (K01 part 2, fix round 1, F1, PI-3).
        recorded = recorded_version_html(row, role, digest, kept=kept and bool(receipts),
                                         item=store.get((role, digest)) if receipts else None)
        if recorded is not None:
            version = recorded
        elif receipts:
            version = r.source_version_html(store[(role, digest)].get("declared_version"))
        elif role in r.ANNOTATION_ROLES:
            version = r.source_version_html(None, known=False)
        else:
            version = r.source_version_html(entry.get("declared_version"))
        body.append(r.source_row_html(role, digest, version, r.acquired_words(receipts),
                                      kept=kept, unread=unread, wrap=recorded is not None))
    # A workspace a package brought without its source files: the one way to keep them here.
    imported = isinstance(row.get("imported"), Mapping) and bool(row["imported"].get("imported_at"))
    after = (f'<p class="shep-ds-src-next">{r.e(SOURCES_NOT_KEPT_NEXT)}</p>'
             if absent and imported and not allowed else "")
    after += "".join(r.marked_line("error", words) for words in why)
    after += bf.build_from_html(data, row, allowed=allowed)
    title = (f'<h3 class="shep-ds-vt shep-ds-src-gt">{SOURCES_TITLE} '
             f'<span class="shep-muted">({len(body)})</span></h3>')
    head = ('<thead><tr><th scope="col">Role</th>'
            '<th scope="col" class="shep-nowrap">Version'
            f'{help_button(VERSION_HELP, "Version")}</th>'
            '<th scope="col">Digest</th><th scope="col">Acquired</th></tr></thead>')
    return (f'<div class="shep-ds-versions">{title}<div class="shep-tbl-wrap">'
            f'<table class="shep-tbl shep-ds-srctbl" aria-label="{SOURCES_TITLE}">{head}'
            f'<tbody>{"".join(body)}</tbody></table></div>{after}</div>')


def optional_html(row: Mapping[str, Any], *, grouped: bool = False) -> str:
    """The selected row's facts of the columns a narrow table drops (Built,
    Sources: `table_html`'s optional columns), drawn only while the table
    drops them (`PAGE_CSS`): each fact is said once on the screen, in the
    row while it shows the column, else here, first (what the row said
    first). Sources only where the details draw no Sources group (`grouped`:
    `sources_group_html`, which lists each release with its file): with it, the
    row said the releases a second time just above the group (the fix stage's
    D2, 2026-11-29)."""
    built = r.built_date(row.get("build"))
    rows = [("Built (UTC)", r.bound_html(built) if built else r.NOT_RECORDED.lower())]
    if not grouped:
        rows.append(("Sources", r.sources_html(row)))
    return '<div class="shep-ds-optkv">' + r.summary_list(rows) + "</div>"


#: Where the workspace's data versions are listed and imported: the Evaluation
#: data view, by its name (one list of versions on the page, G11).
VERSIONS_THERE = "Evaluation data lists them."
NO_VERSION_YET = ("No data version is mapped against this workspace’s graph yet. Import one in "
                  "Evaluation data.")


def versions_html(data: Mapping[str, Any], row: Mapping[str, Any]) -> str:
    """**How many registered data versions are mapped against the workspace's graph**
    (the module docstring), and where they are listed: Evaluation data lists each
    one (`evaluation_import`), so this view says the count, never the list again
    (each fact once, G11); under it how many others the registry holds; or, in its
    own words, why none is shown (no registry, the workspace not checked, none mapped
    against it yet). No usable registry is the registry's notice
    (`renderers.notice_block`, said once on the screen, here), its link to Settings
    › Data locations only when the page shows no other notice (the workspaces
    folder's, whose link goes there too)."""
    versions = {str(v.get("label")): v for v in data.get("versions") or []}
    mine = row.get("versions") or {}
    bound = [versions[label] for label in mine.get("bound") or [] if label in versions]
    title = (f'<div class="shep-ds-vt">Data versions <span class="shep-muted">'
             f'({len(bound)})</span></div>')
    if data.get("registry_problem") and data.get("registry_notice"):
        said = r.notice_block(data["registry_notice"], go=not data.get("notice"))
        return f'<div class="shep-ds-versions">{title}{said}</div>'
    if mine.get("problem"):
        return (f'<div class="shep-ds-versions">{title}<div class="shep-reason">Not checked '
                f"against the registry: {r.e(mine['problem'])}.</div></div>")
    others = []
    if mine.get("another"):
        n = mine["another"]
        others.append(f"{n} version{'' if n == 1 else 's'} mapped against another graph")
    if mine.get("changed"):
        n = mine["changed"]
        others.append(f"{n} whose files changed after the import")
    if mine.get("unknown"):
        n = mine["unknown"]
        others.append(f"{n} that cannot be read or checked now")
    tail = (f'<p class="shep-sub">Not listed here: {r.e(", ".join(others))}.</p>'
            if others else "")
    if not bound:
        return (f'<div class="shep-ds-versions">{title}<p class="shep-ds-what">'
                f"{r.e(NO_VERSION_YET)}</p>{tail}</div>")
    n = len(bound)
    said = (f"{n} version{'' if n == 1 else 's'} {'is' if n == 1 else 'are'} mapped against this "
            f"workspace’s graph. {VERSIONS_THERE}")
    return (f'<div class="shep-ds-versions">{title}<p class="shep-ds-what">{r.e(said)}</p>'
            f"{tail}</div>")


#: Row clicks (and Enter on a focused row) become the table's click event.
_ROWS_JS = r"""
element.addEventListener('click', function (e) {
  if (e.target.closest && e.target.closest('button')) { return; }
  var row = e.target.closest ? e.target.closest('tr[data-key]') : null;
  if (row) { trigger('click', {key: row.getAttribute('data-key')}); }
});
element.addEventListener('keydown', function (e) {
  var row = e.target.closest ? e.target.closest('tr[data-key]') : null;
  if (row && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); trigger('click', {key: row.getAttribute('data-key')}); }
});
"""


def view_updates(view: Any, form_open: Any) -> list[Any]:
    """The panels the view shows (Workspaces' list; Evaluation data's list and its details
    or its form), in `create_datasets_page`'s ``panels`` order. Workspaces' details' place is
    `column_updates`' alone."""
    workspaces, evaluation = view not in (SOURCES, EVALUATION), view == EVALUATION
    return [gr.update(visible=workspaces), gr.update(visible=evaluation),
            gr.update(visible=evaluation and not form_open),
            gr.update(visible=evaluation and bool(form_open))]


def column_updates(view: Any, place: Any, data: Mapping[str, Any],
                   build_job: Mapping[str, Any] | None,
                   package_job: Mapping[str, Any] | None, slot: Mapping[str, Any] | None,
                   access: Mapping[str, Any], selected: Any) -> list[Any]:
    """**What the details' place decides, drawn in one step from the latest state** (the
    checkpoint B review's B1), in ``column`` order: which of Workspaces' right panels shows
    (the selected workspace's details, the build's panel for its form or job, the package
    panel for its form or job, `datasets_packages.shows`; none on another view), then the
    openers and their lines, whose "Show it ›" depends on the place: New workspace… with its
    line or the line it shares with Import package… (`build_form.new_lines`), Import
    package… (`datasets_packages.import_state`), Export… (`datasets_packages.export_state`).
    The build's and the package panel's own answers draw only what their panel holds: an
    answer read before the place changed and delivered after it (the tick's, while the page
    opened) switched the panels back and left none drawn."""
    data, access = data or {}, access or {}
    workspaces = view not in (SOURCES, EVALUATION)
    build = place in (bf.FORM, bf.JOB)
    package = place in bf.PACKAGE_PLACES and dp.shows(place, package_job, access)
    new_update, new_line, shared = bf.new_lines(data, build_job, slot, place, access)
    import_update, import_line = dp.import_state(data, slot, access)
    export_update, export_line = dp.export_state(data, selected, slot, place, package_job, access)
    return [gr.update(visible=workspaces and not (build or package)),
            gr.update(visible=workspaces and build), gr.update(visible=workspaces and package),
            gr.update(**new_update), "" if shared else new_line, new_line if shared else "",
            gr.update(**import_update), import_line, gr.update(**export_update), export_line]


def sources_updates(view: Any) -> List[Any]:
    """Sources' list and details shown with its view (its source form closed: a page
    opening or a view chosen starts from the details; the drafts stay), in
    ``source_panels`` order, with the form's open state."""
    shown = view == SOURCES
    return [gr.update(visible=shown), gr.update(visible=shown), gr.update(visible=False), False]


#: **The page's data jobs, as a toast names them** (PLAN §6, the skill's §9a): a source download
#: (Sources' Get), a workspace build (it publishes the workspace), a package's import and export.
JOB_SUBJECTS = {sv.JOB_KIND: "The source download", bf.JOB_KIND: "The workspace build",
                pp.IMPORT_KIND: "The package import", pp.EXPORT_KIND: "The package export"}
#: The page's job marks (`notify.away_notices`), the hidden box its tick writes on every page.
JOB_MARKS_ID = "shep-ds-job-marks"
#: What a data job's change of state says while the reader is on another page: the job by its
#: kind (the mark's key is ``kind:job id``), and Datasets to see it, where its view shows its
#: state, cause and actions.
JOB_EVENT = notify.job_event(lambda key: JOB_SUBJECTS.get(key.split(":", 1)[0], "A data job"),
                             "Datasets")


def data_job_marks() -> str:
    """**The page's data jobs' marks** (`notify.job_marks`): each kind's latest job and its
    record's state, read under the runner's lock alone (`job_state`, no file), so the shell's
    fast tick reads them whichever page is shown and a job that ends while the reader is
    elsewhere is a toast; its view's job state holds the rest (LR4p3)."""
    states = {}
    for kind in JOB_SUBJECTS:
        job, state, _child = training_manager.job_state(kind)
        if job:
            states[f"{kind}:{job}"] = state
    return notify.job_marks(states)


def with_job_marks(poll: Any) -> Any:
    """The page's one tick (`poll`, its views' hand-offs) with the data jobs' marks after its
    outputs, written on every page (`data_job_marks`)."""
    def _page_tick(*args: Any) -> List[Any]:
        return [*poll(*args), data_job_marks()]
    return _page_tick


def handed_view(handed: Any, view: Any, name: Any) -> Tuple[Any, Any, Any]:
    """**The view another page asked for** (`PageContext.datasets_view`), taken as
    the page opens: its view, its workspace while it is a name, its return; with
    none, the view and workspace as they were, and no return. A return belongs to
    the visit another page opened (Test's "Import a version…" asks for "Back to Test
    ›"), so the page opened again any other way has none: kept, it handed a version
    without its workspace to a Test page that never asked for it (IE-8)."""
    if not isinstance(handed, Mapping):
        return view, name, None
    view = handed.get("view") if handed.get("view") in (WORKSPACES, SOURCES, EVALUATION) else view
    name = handed.get("workspace") or name
    return view, name, handed.get("return_to")


def create_datasets_page(ctx: Any) -> None:
    """Build Research › Prepare › Datasets (the page contract: `src/webui/shell.py`)."""
    ctx.help.topics(PAGE_HELP)
    data_state = gr.State({"rows": [], "serving": None, "problem": None})
    selected = gr.State(None)
    access = gr.State({"allowed": False, "reason": None})
    return_to = gr.State(None)
    # The workspace this tab's build published (`build_form.NEW_LINE` in its details).
    fresh = gr.State(None)
    with gr.Column(elem_classes=["shep-ds-frame"], elem_id="shep-ds-frame"):
        with gr.Row(elem_classes=["shep-bar", "shep-ds-viewbar"], elem_id="shep-ds-viewbar"):
            view = gr.Radio(choices=list(VIEWS), value=WORKSPACES, label="Datasets view",
                            show_label=False, container=False, elem_id="shep-ds-view",
                            elem_classes=["shep-seg", SEG_WHOLE])
        with gr.Row(elem_classes=["shep-page", "shep-datasets"], equal_height=False):
            # Sized by what each holds (`PAGE_CSS`, the shared `shep-sized`), not by
            # shares fitted to one window.
            with gr.Column(elem_classes=["shep-panel", "shep-sized", "shep-ds-main"],
                           elem_id="shep-ds-ws-main") as ws_main:
                header = plain_html(header_html({"rows": []}), elem_id="shep-ds-header")
                with gr.Column(elem_classes=["shep-ds-scroll"], elem_id="shep-ds-ws-body"):
                    table = plain_html('<p class="shep-ds-empty shep-empty">Reading the server’s '
                                       'workspace list…</p>', elem_id="shep-ds-table",
                                       js_on_load=_ROWS_JS)
                with gr.Row(elem_classes=["shep-panel-ft", "shep-bar"]):
                    # New workspace… (`build_form`) and Import package… (`datasets_packages`),
                    # each form opening in the details' place: two groups of the shared bar,
                    # each opener's own line right after it (``shep-beside``), and a cause both
                    # share said once, the bar's note under both (`build_form.BOTH_NOTE_ID`;
                    # the owner's answer 1 (b), 2026-12-09; LR1's A7).
                    with gr.Row(elem_classes=["shep-grp"]):
                        new_button = gr.Button(bf.NEW, variant="secondary", interactive=False,
                                               elem_id=bf.NEW_ID, scale=0)
                        new_note = plain_html("", elem_id="shep-ds-new-note",
                                              elem_classes=["shep-beside"], js_on_load=bf.SHOW_JS)
                    with gr.Row(elem_classes=["shep-grp"]):
                        import_button = gr.Button(pp.IMPORT, variant="secondary",
                                                  interactive=False, elem_id=dp.IMPORT_ID, scale=0)
                        import_note = plain_html("", elem_id=dp.IMPORT_NOTE_ID,
                                                 elem_classes=["shep-beside"])
                    both_note = plain_html("", elem_id=bf.BOTH_NOTE_ID,
                                           elem_classes=["shep-bar-note"], js_on_load=bf.SHOW_JS)
            with gr.Column(elem_classes=["shep-panel", "shep-sized", "shep-ds-details"],
                           elem_id="shep-ds-ws-side") as ws_side:
                details = plain_html(details_html({}, None), elem_id="shep-ds-details",
                                     elem_classes=["shep-ds-scroll"], js_on_load=bf.SHOW_JS)
                # Two groups of the shared bar, each control's words after it
                # (``shep-beside``): Use for training and what it does, then Export… (its form
                # opens in the details' place, `datasets_packages`) and its own causes; a
                # cause both share said once under both (`SHARED_NOTE_ID`, `use_lines`).
                own, shared = use_lines({}, None)
                with gr.Row(elem_classes=["shep-panel-ft", "shep-bar"]):
                    with gr.Row(elem_classes=["shep-grp"]):
                        use = gr.Button("Use for training ›", variant="primary",
                                        interactive=False, elem_id=USE_ID, scale=0)
                        use_note = plain_html(own, elem_id="shep-ds-use-note",
                                              elem_classes=["shep-beside"])
                    with gr.Row(elem_classes=["shep-grp"]):
                        export_button = gr.Button(pp.EXPORT, variant="secondary",
                                                  interactive=False, elem_id=dp.EXPORT_ID, scale=0)
                        export_note = plain_html("", elem_id=dp.EXPORT_NOTE_ID,
                                                 elem_classes=["shep-beside"], js_on_load=bf.SHOW_JS)
                    shared_note = plain_html(shared, elem_id=SHARED_NOTE_ID,
                                             elem_classes=["shep-bar-note"])
            build = bf.create_build_view(ctx, bf.BuildHost(
                access=access, view=view, data=data_state, selection=SELECTION,
                new_button=new_button, new_note=new_note, both_note=both_note,
                details=details, selected=selected))
            packages_view = dp.create_package_panel(ctx, dp.PackageHost(
                access=access, view=view, data=data_state, selection=SELECTION,
                place=build.place, selected=selected, import_button=import_button,
                import_note=import_note, export_button=export_button, export_note=export_note,
                new_note=new_note, both_note=both_note, table=table, table_html=table_html,
                run_bar=ctx.training_workspace))
            sources = sv.create_sources_view(ctx, sv.SourcesHost(
                access=access, view=view, selection=SELECTION))
            evaluation = ev.create_evaluation_view(ctx, ev.EvaluationHost(
                data=data_state, workspace=selected, access=access, return_to=return_to,
                selection=SELECTION, read=read_datasets, view=view))
    # One tick for the page's data jobs (Sources' downloads, Workspaces' builds and package
    # jobs): the shell's fast timer, off the queue, the runner's memory only, a change handed
    # to the view shown (`datasets_packages.watch_poll` adds the package jobs' watch), and on
    # every page the jobs' marks: a job that ends while the reader is elsewhere is a toast
    # (`notify.away_notices`; PLAN §6), its view's state the rest.
    marks = notify.away_notices(page=sv.PAGE, location=ctx.location, describe=JOB_EVENT,
                                elem_id=JOB_MARKS_ID)
    ctx.timer_fast.tick(with_job_marks(dp.watch_poll(sv.data_job_poll({sv.VIEW: sv.JOB_KIND,
                                                                       bf.VIEW: bf.JOB_KIND}))),
                        inputs=[ctx.location, view, sources.seen, build.seen, packages_view.seen],
                        outputs=[sources.seen, sources.handoff, build.seen, build.handoff,
                                 packages_view.seen, packages_view.handoff, marks],
                        queue=False, show_progress="hidden")
    # **The details' place, drawn in one step from the latest state** (`column_updates`; the
    # checkpoint B review's B1): which right panel shows and the openers' lines, redrawn on
    # every change of what they are drawn from (the place, the view, the page's data, D8's
    # answer, the selection, a job's sight after a redraw, the tick's hand-offs), each read
    # when the step runs, so a late answer of another step neither switches the panels nor
    # leaves none shown. One listener ("always_last"): the page sends its next drawing only
    # once the one before is answered, so drawings land in the order they read (Models'
    # one drawing, `model_list`'s G07 note). No other answer writes these components.
    column = [ws_side, build.panel, packages_view.panel, new_button, new_note, both_note,
              import_button, import_note, export_button, export_note]

    def _column(shown, place, data, name, request: gr.Request):
        decision = operator_access(request)
        return column_updates(shown, place, data, bf.read_job(), pp.read_job(), sv.data_slot(),
                              {"allowed": decision.allowed, "reason": decision.reason}, name)

    gr.on([build.place.change, view.change, data_state.change, access.change, selected.change,
           build.seen.change, packages_view.seen.change, build.handoff.change,
           packages_view.handoff.change],
          _column, inputs=[view, build.place, data_state, selected], outputs=column,
          show_progress="hidden", trigger_mode="always_last", **SELECTION)
    panels = [ws_main, evaluation.main, evaluation.side, evaluation.form]
    source_panels = [sources.main, sources.side, sources.form, sources.form_open]
    workspaces_outputs = [header, table, details, use, use_note, shared_note]

    def _workspaces(data, name, run_bar, allowed, new=None, place=bf.DETAILS):
        marked = place not in (bf.IMPORT_FORM, bf.PACKAGE_JOB)
        return [header_html(data), table_html(data, run_bar, name, marked=marked),
                details_html(data, name, new, allowed=bool((allowed or {}).get("allowed"))),
                _use_update(data, name),
                *use_lines(data, name, allowed=bool((allowed or {}).get("allowed")))]

    def _refresh(current, run_bar, shown, label, handed, form_open, request: gr.Request,
                 place=bf.DETAILS, new=None):
        """The page shown: everything read again (`read_datasets`) and D8's answer for
        this request; a view another page asked for taken and cleared, its return
        with it (`handed_view`)."""
        data = read_datasets()
        shown, current, back = handed_view(handed, shown, current)
        names = [x["name"] for x in data["rows"]]
        chosen = current if current in names else (names[0] if names else None)
        decision = operator_access(request)
        allowed = {"allowed": decision.allowed, "reason": decision.reason}
        opened = bool(form_open) and shown == EVALUATION
        return [data, chosen, allowed, back, None, shown, *view_updates(shown, opened),
                *_workspaces(data, chosen, run_bar, allowed, new, place),
                *evaluation.draw(data, chosen, label, allowed, back), *sources_updates(shown)]

    refresh_outputs = [data_state, selected, access, return_to, ctx.datasets_view, view, *panels,
                       *workspaces_outputs, *evaluation.outputs, *source_panels]
    # Sources reads its own data once the view and D8's answer are written (its source
    # files, the runner's latest sources job: a reopening reattaches to the same job, A08).
    # So does the build (the runner's latest build: a running one takes the details' place).
    ctx.on_page_open("datasets", {
        "fn": _refresh,
        "inputs": [selected, ctx.training_workspace, view, evaluation.version,
                   ctx.datasets_view, evaluation.form_open, build.place, fresh],
        "outputs": refresh_outputs, "show_progress": "hidden", **SELECTION}) \
        .then(**sources.refresh).then(**build.refresh).then(**packages_view.refresh)

    def _chosen(data, name, current, run_bar, label, allowed, back, new=None):
        """A workspace chosen in the page (a row, the Workspace select): the selection
        and everything drawn from it. Another workspace than the one chosen ends a
        return to Test: "Back to Test ›" hands a version only, for Test's own
        workspace, so with another one chosen the version goes with its workspace
        ("Open in Test ›", IE-8)."""
        names = [x["name"] for x in data.get("rows") or []]
        if name not in names:
            return [gr.update()] * (2 + len(workspaces_outputs) + len(evaluation.outputs))
        back = back if name == current else None
        return [name, back, *_workspaces(data, name, run_bar, allowed, new),
                *evaluation.draw(data, name, label, allowed, back)]

    def _select(_shown, data, current, run_bar, label, allowed, back, evt: gr.EventData,
                new=None):
        """A row chosen: its workspace's details in the details' place (the form or
        a build there gives way; a running build is offered again beside New
        workspace…, `build_form`): the place only, whose change draws the panels in
        one step for the view then shown (`column_updates`; a row clicked on the list
        still drawn while another view's switch waited showed the details in that view,
        the fix stage's F2)."""
        raw = getattr(evt, "_data", None)
        key = raw.get("key") if isinstance(raw, Mapping) else None
        chosen = _chosen(data, key, current, run_bar, label, allowed, back, new)
        if key not in [x["name"] for x in data.get("rows") or []]:
            return chosen + [gr.update()]
        return chosen + [bf.DETAILS]

    select_outputs = [selected, return_to, *workspaces_outputs, *evaluation.outputs]
    table.click(_select, inputs=[view, data_state, selected, ctx.training_workspace,
                                 evaluation.version, access, return_to, fresh],
                outputs=[*select_outputs, build.place],
                show_progress="hidden", **SELECTION, **EVERY_ONE) \
        .then(**build.redraw).then(**packages_view.redraw)

    def _pick_workspace(data, name, current, run_bar, label, allowed, back, new=None):
        """Evaluation data's Workspace select: the shared selection, as a row's choice."""
        return _chosen(data, name, current, run_bar, label, allowed, back, new)

    picked(evaluation.workspace_select)(
        _pick_workspace, inputs=[data_state, evaluation.workspace_select, selected,
                                 ctx.training_workspace, evaluation.version, access, return_to,
                                 fresh],
        outputs=select_outputs, show_progress="hidden", **SELECTION, **EVERY_ONE)

    def _switch(data, name, run_bar, shown, label, allowed, back, form_open, place=bf.DETAILS,
                new=None):
        """A view chosen: its panels, each drawn from the data read (a read after an
        import included), the selection kept (Workspaces' details' place: `column_updates`,
        on the view's change)."""
        return [*view_updates(shown, form_open),
                *_workspaces(data, name, run_bar, allowed, new, place),
                *evaluation.draw(data, name, label, allowed, back), *sources_updates(shown)]

    view.input(_switch, inputs=[data_state, selected, ctx.training_workspace, view,
                                evaluation.version, access, return_to, evaluation.form_open,
                                build.place, fresh],
               outputs=[*panels, *workspaces_outputs, *evaluation.outputs, *source_panels],
               show_progress="hidden", **SELECTION, **EVERY_ONE) \
        .then(**sources.refresh).then(**build.refresh).then(**packages_view.refresh)

    def _built(built, run_bar, label, allowed, back):
        """**A job of this tab published a workspace** (`build_form`'s `built`, a build;
        `datasets_packages`' `built`, a package import, with its outcome's lines): the list
        read again, that workspace selected and its details opening with "● New: your build
        published it." (B5) or the import's outcome (SPEC E.3). Nothing served or in the run
        bar changes (A19)."""
        if not isinstance(built, Mapping) or not built.get("name"):
            return [gr.update()] * (3 + len(workspaces_outputs) + len(evaluation.outputs))
        data = read_datasets()
        names = [x["name"] for x in data["rows"]]
        name = built["name"] if built["name"] in names else (names[0] if names else None)
        new = fresh_line(built["name"], built.get("line"), built.get("models"))
        return [data, name, new, *_workspaces(data, name, run_bar, allowed, new),
                *evaluation.draw(data, name, label, allowed, back)]

    for done in (build.built, packages_view.built):
        done.change(_built, inputs=[done, ctx.training_workspace, evaluation.version, access,
                                    return_to],
                    outputs=[data_state, selected, fresh, *workspaces_outputs,
                             *evaluation.outputs],
                    show_progress="hidden", **SELECTION).then(**packages_view.redraw)

    def _show_models(new, evt: gr.EventData):
        """**Show it in Models ›** in an import's outcome (SPEC I.12 item 25; review UX-2):
        Models opened with the workspace the import went into and the first model it added
        handed to it (`PageContext.models_pick`, as Use for training › and Open in Test ›
        hand theirs), which Models selects, its run unfolded and its row focused. Navigation
        only."""
        raw = getattr(evt, "_data", None)
        if isinstance(raw, Mapping) and raw.get("act") == "show-models":
            handed = new.get("models") if isinstance(new, Mapping) else None
            return (handed if isinstance(handed, Mapping) else None, *ctx.go("models"))
        return (gr.update(), *ctx.no_nav())

    details.click(_show_models, inputs=[fresh], outputs=[ctx.models_pick, *ctx.nav_outputs],
                  show_progress="hidden")

    def _use(data, name):
        # Its own line (`use_note`) is declared and kept as drawn: an unexpected error draws
        # `notify.unexpected_html` there (PLAN §6, "Unexpected errors, as built"; LR3c).
        row = next((x for x in data.get("rows") or [] if x["name"] == name), None)
        if row is None or not row.get("trainable"):
            return (gr.update(), gr.update(), *ctx.no_nav())
        return (name, gr.update(), *ctx.go("training"))

    use.click(_use, inputs=[data_state, selected],
              outputs=[ctx.training_workspace, use_note, *ctx.nav_outputs],
              **progress_on(use_note), **ctx.training_workspace_writes)

    def _to_test(data, name, label, back):
        """**Open in Test ›** or **Back to Test ›**: the version (and, unless Test
        opened this view, the workspace) handed to Test (`evaluation_import
        .test_hand_off`), Test opened; the return used once."""
        handed = ev.test_hand_off(data, name, label, back)
        if handed is None:
            return (gr.update(), gr.update(), *ctx.no_nav())
        return (handed, None, *ctx.go("test"))

    evaluation.test_button.click(_to_test, inputs=[data_state, selected, evaluation.version, return_to],
                          outputs=[ctx.test_model, return_to, *ctx.nav_outputs],
                          show_progress="hidden", **SELECTION)

    def _run_bar_changed(data, name, run_bar, place=bf.DETAILS):
        return table_html(data, run_bar, name,
                          marked=place not in (bf.IMPORT_FORM, bf.PACKAGE_JOB))

    ctx.training_workspace.change(_run_bar_changed,
                                  inputs=[data_state, selected, ctx.training_workspace,
                                          build.place],
                                  outputs=[table], show_progress="hidden", **SELECTION)


def _use_update(data: Mapping[str, Any], name: Optional[str]) -> Any:
    row = next((x for x in data.get("rows") or [] if x["name"] == name), None)
    return gr.update(interactive=bool(row and row.get("trainable")))


_PAGE = "#" + page_elem_id("datasets")

#: This page's style sheet (the page contract: listed in `src/webui/app.py`'s
#: ``PAGE_CSS``). A long name or source list wraps in its cell at every size,
#: so the "In use" column stays in view.
PAGE_CSS = f"""
/* One content edge (the panel's inset): the empty list's words start where the title and the
   intro do. */
{_PAGE} .shep-ds-empty {{ padding: var(--shep-space-2) var(--shep-inset) var(--shep-space-3); }}
{_PAGE} .shep-ds-empty .shep-empty > p + p {{ margin-top: var(--shep-space-para); }}
/* The empty list's next step names the two openers: while a data job holds the slot both are
   dimmed and the slot's line under them says why, so the step is not drawn (review UX-3). */
{_PAGE} #shep-ds-ws-main:has(.shep-slot-line) .shep-ds-next {{ display: none !important; }}
{_PAGE} #shep-ds-table .shep-tbl-wrap {{ margin: 10px var(--shep-inset); }}
/* A name breaks only before its own separators (`renderers.name_pieces_html`): its column is as
   narrow as its longest piece, never an em floor (11.5em held 173 px for "demo" and wrapped In use
   and the headers at 1850 x 960; the sweep's L7, SW-LK3). A source list wraps anywhere. */
{_PAGE} .shep-dstbl td.shep-ds-src {{ overflow-wrap: anywhere; min-width: 7em; }}
{_PAGE} .shep-dstbl td.shep-ds-use {{ min-width: 11em; }}
/* The build date in tabular figures: every date is one width, so the table's narrowest width
   (and the panel minimum below) does not move with the minute a workspace was built. */
{_PAGE} .shep-dstbl td.shep-ds-date {{ font-variant-numeric: tabular-nums; }}
/* One line a row at the owner's window, at most 40 px (R-36): the 28 px Copy
   keeps its size and target, its 2 px above and below the text's line laid
   into the cell's padding. */
{_PAGE} .shep-dstbl td {{ padding-top: 7px; padding-bottom: 7px; }}
{_PAGE} .shep-dstbl button.shep-copy {{ margin: -2px 0; }}
{_PAGE} .shep-dstbl th .shep-i {{ margin-left: 4px; }}
{_PAGE} .shep-compare {{ margin: 0; font-size: var(--shep-body-size); color: var(--shep-text-2); overflow-wrap: anywhere; }}
{_PAGE} .shep-ds-versions {{ display: flex; flex-direction: column; gap: 6px; }}
{_PAGE} .shep-ds-vt {{ font-size: var(--shep-body-size); font-weight: 600; }}
{_PAGE} .shep-ds-versions .shep-sub {{ margin: 0; }}
{_PAGE} .shep-ds-versions .shep-tbl-wrap {{ margin: 0; }}
{_PAGE} .shep-ds-versions .shep-ds-src-next {{
  margin: 0; font-size: var(--shep-key-size); color: var(--shep-text-2);
  max-width: var(--shep-measure);
}}
{_PAGE} .shep-dsvtbl td {{ overflow-wrap: break-word; }}
{_PAGE} .shep-dsvtbl .shep-more p {{ margin: 4px 0 0; font-size: var(--shep-key-size); color: var(--shep-text-2); }}
/* The selected row's Built and Sources, said by its details only while the table drops those
   columns (the shell's fit marks the table's box, `{NARROW_ATTR}`): each fact once on the screen. */
{_PAGE}:not(:has(#shep-ds-table [{NARROW_ATTR}])) .shep-ds-optkv {{ display: none !important; }}
/* While the details' place shows the build (New workspace, a build running or ended unpublished:
   the build's panel, mounted only then), no row is marked as the one beside its details: the
   selection stays the page's (Evaluation data and Use for training read it) and its mark comes
   back with its details (the fix stage's D4; the CP0 mockups B1, B3 mark none). */
{_PAGE} .shep-datasets:has(#shep-ds-build-panel) #shep-ds-table tr.shep-on td {{ background: transparent; }}
{_PAGE} .shep-datasets:has(#shep-ds-build-panel) #shep-ds-table tr.shep-on td:first-child {{ box-shadow: none; }}
/* The details' summary lists share one key column, so their values start on one edge. */
{_PAGE} #shep-ds-details .shep-panel-bd > .shep-kv,
{_PAGE} #shep-ds-details .shep-ds-optkv > .shep-kv {{ grid-template-columns: 10em minmax(0, 1fr); }}
/* **The two panels, sized by what they hold** (M4, the shared `shep-sized`): each grows from its
   basis, the list three times as fast; the details keep their digest grid's four columns (31rem); the
   list keeps the table with its optional columns dropped (Name, the fingerprint, Train / val and
   In use at their narrowest, in the dashboard's type: 548 px with the demo's two rows, 589 px
   with a workspace whose counts are not recorded, plus the wrap's margins and edges, when Name
   held an 11.5em floor; 435 px since a name is as narrow as its longest piece, the sweep's L7;
   40rem leaves room for longer names, wider counts and more digits; wider still, the table
   scrolls in its own box), and with
   no table only the measure of its words (32rem). The shell's layout rule reads these minimums
   (`src/webui/shell.py`): side by side from about 1190 px of window with a table, 1060 without. */
{_PAGE} .shep-panel.shep-ds-main {{ --shep-panel-basis: 40rem; --shep-panel-grow: 3; --shep-panel-min: 32rem; }}
{_PAGE} .shep-panel.shep-ds-main:has(table.shep-dstbl) {{ --shep-panel-min: 40rem; }}
{_PAGE} .shep-panel.shep-ds-details {{ --shep-panel-basis: 31rem; --shep-panel-grow: 1; --shep-panel-min: 31rem; }}
/* Side by side, the list's panel is at least as wide as its table's wide form needs (the layout
   pass's `style.FIT_WANT`) wherever the details beside it keep their minimum: bound whole, the
   serving mark made the table 5 px too wide for the list's share at 1366 x 768, and its narrow
   form moved Built and Sources into the details, which then scrolled (the sweep's L7 check, K3). */
{SIDE} {{
  {_PAGE} .shep-panel.shep-ds-main {{ min-width: max(var(--shep-panel-min), var({FIT_WANT}, 0px)) !important; }}
  {_PAGE} #shep-ds-table .shep-tbl-wrap {{ overflow: visible; }}
}}
/* **The view switch** (level 3, `.shep-seg`), over both panels on the page's ground, and the
   frame under it: side by side the panels take the rest of the height, each panel one scroll
   region (`.shep-ds-scroll`) between its header and its footer (the skill's §1, §2; the CP0
   mockups' proposed sheet, `docs/working/datasets-pipeline/mockups/src/mockup.css`). */
{_PAGE} .shep-ds-viewbar {{
  padding: 0 0 var(--shep-space-3) !important; margin: 0 !important; background: none !important;
  border: 0 !important; box-shadow: none !important; flex: none !important;
}}
{_PAGE} .shep-ds-viewbar > fieldset.shep-seg {{ padding: 0 !important; flex: none !important; }}
{SIDE} {{
  {_PAGE} .column.shep-ds-frame {{
    height: 100%; min-height: 0; display: flex; flex-direction: column; gap: 0 !important;
  }}
  {_PAGE} .shep-ds-frame > .shep-page {{ flex: 1 1 auto; height: auto; min-height: 0; }}
  {_PAGE} .shep-ds-scroll {{ flex: 1 1 auto !important; min-height: 0; overflow: auto !important; }}
}}
/* A panel's scroll region is a column of its blocks at their own heights: it scrolls, they
   never shrink. */
{_PAGE} .shep-ds-scroll {{ gap: 0 !important; }}
{_PAGE} .shep-ds-scroll > * {{ flex: none !important; }}
/* The details panels of both views share one size (the old `.shep-ds-details`). */
{_PAGE} .shep-panel.shep-ds-details-panel {{
  --shep-panel-basis: 31rem; --shep-panel-grow: 1; --shep-panel-min: 31rem;
}}
{_PAGE} .shep-panel.shep-ds-main.shep-ds-ev-main {{ --shep-panel-min: 32rem; }}
/* Panel bodies (a footer's words are the shared ``shep-beside``'s, `style.py`). */
{_PAGE} .shep-ds-bd {{ gap: var(--shep-space-3); }}
{_PAGE} .shep-ds-bd > .shep-kv {{ grid-template-columns: 11em minmax(0, 1fr); }}
{_PAGE} .shep-ds-what {{ margin: 0; color: var(--shep-text-2); }}
/* Forms in the details' place: a column of Gradio blocks on the panel's one content edge. */
{_PAGE} .shep-ds-form {{
  padding: var(--shep-space-2) var(--shep-inset) var(--shep-space-4) !important; gap: var(--shep-space-2) !important;
}}
{_PAGE} .shep-ds-form > .block.padded,
{_PAGE} .shep-ds-form > .row > .block.padded,
{_PAGE} .shep-ds-form > fieldset.block {{ padding-inline: 0 !important; }}
{_PAGE} .shep-ds-form > .row {{ gap: var(--shep-space-2) var(--shep-space-4) !important; flex-wrap: wrap !important; justify-content: flex-start !important; }}
{_PAGE} .shep-ds-form .block {{ margin-inline: 0 !important; }}
/* A field pads no block of its own above or below it: the form's one gap (8 px) spaces its fields,
   a field's note sits that gap under its control, and a group's title keeps its margin above
   (the skill's §2: 8 px inside a group, a heading closer to its content than to the group above).
   Gradio's 10 px over and under each field put a note 23 px under its field, nearly as far as the
   next title, the import folder's pick 34 px under the From choice above it (retired 2026-12-02
   with the browser upload), and Add 11 px below the select's box it acts on (the fix stage's D5,
   D6 and D7, 2026-11-29). */
{_PAGE} .shep-ds-form .block.padded {{ padding-block: 0 !important; }}
/* Gradio wraps a row's fields in one `.form` box: it takes the row and wraps them, each at its
   own width (the CP0 mockups draw the fields without it). */
{_PAGE} .shep-ds-form > .row > .form {{
  flex: 1 1 100% !important; flex-wrap: wrap !important; gap: var(--shep-space-2) var(--shep-space-4) !important;
}}
{_PAGE} .shep-ds-picks > .form > .block {{ flex: 1 1 15rem !important; min-width: min(15rem, 100%) !important; }}
/* A note with nothing to say and a pair with no field shown take no gap of the form's column; a
   note an act runs on shows its running mark (`style.SAYS_NOTHING`; 2026-12-01, the R12
   recheck's R3-N1: Kind's note was hidden while Kind ran). */
{_PAGE} .shep-ds-form > .block.shep-html{SAYS_NOTHING},
{_PAGE} .shep-ds-form > .row:not(:has(.block)) {{ display: none !important; }}
{_PAGE} .shep-ds-row > .form > .block.shep-w-name {{ flex: 0 1 20rem !important; }}
{_PAGE} .shep-ds-row > .form > .block.shep-w-num2 {{ flex: 0 1 11rem !important; }}
/* Evaluation data's own rules, a view of this page (`evaluation_import.PAGE_CSS`). */
{ev.PAGE_CSS}
/* Sources' own rules, a view of this page (`sources_view.PAGE_CSS`). */
{sv.PAGE_CSS}
/* The selected workspace's sources and its first line after this tab's build. */
{_PAGE} .shep-ds-srctbl td {{ padding-top: 7px; padding-bottom: 7px; }}
{_PAGE} .shep-ds-srctbl th .shep-i {{ margin-left: 4px; }}
{_PAGE} .shep-ds-lead {{ margin: 0; font-size: var(--shep-body-size); }}
/* The build's own rules, in the Workspaces view's details' place (`build_form.PAGE_CSS`). */
{bf.PAGE_CSS}
/* The package panel's and the footers' own rules (`datasets_packages.PAGE_CSS`). */
{dp.PAGE_CSS}"""


__all__ = [
    "BUILD_NEXT",
    "DETAILS_NONE",
    "DETAILS_SELECT",
    "DATASETS_SELECTION",
    "DETAILS_TITLE",
    "INTRO",
    "JOB_EVENT",
    "JOB_MARKS_ID",
    "JOB_SUBJECTS",
    "NO_VERSION_YET",
    "NO_WORKSPACE_YET",
    "OUTSIDE_PATH",
    "PAGE_CSS",
    "PAGE_HELP",
    "ROOT_REFUSED",
    "SHARED_NOTE_ID",
    "SOURCES",
    "USE_NOTE",
    "USE_FOR_TRAINING",
    "VIEWS",
    "column_updates",
    "comparison_html",
    "create_datasets_page",
    "data_job_marks",
    "details_html",
    "empty_html",
    "fresh_line",
    "header_html",
    "imported_html",
    "optional_html",
    "read_datasets",
    "redact",
    "sources_updates",
    "table_html",
    "use_lines",
    "use_note_html",
    "view_updates",
    "with_job_marks",
    "versions_html",
]
