"""
Research › Prepare › Datasets › Workspaces: Import package…, Export…, and the package jobs
=========================================================================================
`docs/working/packages/SPEC.md` §E (E.1 to E.9) as amended by §I.6 and settled by §I.12
(lane P5-D, 2026-12-02). A **package** is a folder in the server's transfer folder, usually
a USB drive's: **Export…** in the selected workspace's footer writes one, **Import
package…** in the list's footer reads one. Neither is a view of its own: each form, and the
job it starts, takes the **details' place** (E.0), as the build's does (`build_form`), one
place at a time (the shared ``place``: `build_form.PACKAGE_PLACES`).

**What the place shows** (`settle`): the export form (`EXPORT_FORM`), the import form
(`IMPORT_FORM`) or the latest package job of either kind (`PACKAGE_JOB`,
`package_panel.read_job`, whichever page started it: Models' **Export with its workspace…**
too). A running job is drawn on every opening and kept while shown; one that ended
unpublished comes back on an opening the day it ended, or when this tab started it, until
**Close**; an export that wrote its package stays until **Close** (the eject step must be
read); an import that published gives way to the details of the workspace it went into,
which is selected, its first lines the import's outcome (`package_panel.import_done_html`,
"Show it in Models ›").

**The import form** (E.2 I0 to I5, I.6.3, I.12 items 1 to 6, 15, 17, 18, 23, 24, 29): the
packages in the transfer folder (`server_lists.list_packages`: each judged by its record and
stats only) as a single-select table (Package, Holds, Size, State), one preselected only
when the folder lists exactly one and it is complete; with none listed, why, by cause (the
folder not there now: its notice; empty on a drive, on the server's own disk, or holding
folders that are not packages, each named), then **Look again** on a line of its own. A
complete package chosen keeps its one table row under "Chosen package" with **Choose
another**, and **What it adds here** follows in the order of its decisions
(`packages.preview_import`): the new workspace's name (a field), the test results box
(unticked by default, owner question Q3), then what it carries and what it costs, and the
record behind "Details ›". One that is not complete says why in one lead with its one next
step. **Import package** submits the package by its listed name, the record's digest as
previewed, the name or the workspace it goes into and the box (`packages.ImportForm`); one
function decides its problems (`packages.check_import`), and the first one's need stands
beside it (`import_need`).

**The export form** (E.5, I.12 items 5, 21, 30 and its open points): what always goes
(Holds), **Include the source files**, the Size for the box as it is, **Package name**
(the service's default, §B.4), the transfer folder by its drive's and its own names
(PKM-07), and the closing note; **Export package** submits the workspace, the name and the
box (`packages.ExportForm`), its problems `packages.check_export`'s, the first one's need
beside it (`package_panel.export_need`). Its rows are `package_panel`'s, as Models' are.

**The jobs** (E.3, E.6): their stages, bytes and bar, **Cancel import** / **Cancel export**
carrying the exact id of the job drawn, and their ends, all `package_panel`'s builders; an
ended job that did not publish leads the form refilled from its record, with **Import
again** / **Export again** (primary only for a passing cause, `package_panel.retry_primary`).

**The openers** (E.1, E.4, I.12 item 22): **Import package…** beside New workspace…, its line
the first cause that applies (D8, the workspaces folder and the data slot are one line
naming both, New workspace…'s, `build_form.new_state`; the transfer folder unset or not
usable its own phrase); **Export…** beside Use for training ›, its own causes only (D8, the
transfer folder, the data slot with "Show it ›"); the causes Use shares are one line under
both (`datasets_page.SHARED_NOTE_ID`).

**D8.** Every handler that reads the transfer folder or acts calls `operator_access(request)`
first, and a redraw asks it again before any listing or preview is read: a read-only viewer
sees both openers locked with "Operator controls only", no form, and a running or ended
package job drawn from its record, its Cancel locked. **No package byte passes through the
browser**: a form names a package and a workspace by their listed names, and the service
resolves them; no server path is drawn (`workspaces.server_words`, `package_panel.job_roots`).

Module: src/webui/components/datasets_packages.py
"""
from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import gradio as gr

from src.api.services import packages, server_lists
from src.api.services.server_lists import ServerListRefused
from src.api.services.training_manager import training_manager
from src.config import server_settings
from src.kg.package_format import FORMAT
from src.utils.file_modes import size_words
from src.webui.components import build_form as bf
from src.webui.components import package_panel as pp
from src.webui.components import renderers as r
from src.webui.components import sources_view as sv
from src.webui.components.chips import gated
from src.webui.components.help import help_button
from src.webui.components.workspaces import path_roots, server_words, setting_notice
from src.webui.operator_access import operator_access
from src.webui.shell import page_elem_id, plain_html
from src.webui.style import CELL_ROOMY, COL_OPT, FIT, FIT_WIDE, SAYS_NOTHING

# ---------------------------------------------------------------------------
# The places and the element ids (SPEC E.1 to E.6)
# ---------------------------------------------------------------------------
EXPORT_FORM, IMPORT_FORM, PACKAGE_JOB = bf.EXPORT_FORM, bf.IMPORT_FORM, bf.PACKAGE_JOB
PLACES = bf.PACKAGE_PLACES
#: The openers and their lines.
IMPORT_ID, IMPORT_NOTE_ID = bf.IMPORT_ID, "shep-ds-import-note"
EXPORT_ID, EXPORT_NOTE_ID = "shep-ds-export", "shep-ds-export-note"
#: The panel and its controls.
PANEL_ID = "shep-ds-pkg-panel"
BODY_ID = "shep-ds-pkg-body"
TABLE_ID = "shep-ds-pkg-table"
GO_ID, CLOSE_ID, CANCEL_ID, NOTE_ID = ("shep-ds-pkg-go", "shep-ds-pkg-close", "shep-ds-pkg-cancel",
                                       "shep-ds-pkg-note")
#: The import's fields: the new workspace's name and the test results box (I.6.3).
TARGET_ID, RESULTS_ID = "shep-ds-pkg-target", "shep-ds-pkg-results"
#: The export's fields: the source files box and the package's name (E.5).
SOURCES_ID, NAME_ID = "shep-ds-pkg-sources", "shep-ds-pkg-name"
#: The tick's hand-off (`build_form.HANDOFF_ID`'s precedent): a hidden component, never drawn.
HANDOFF_ID = "shep-ds-pkg-handoff"
#: The import's fields and the export's, by name, in their order on the screen.
IMPORT_FIELDS = ("target", "results")
EXPORT_FIELDS = ("sources", "name")
FIELDS = IMPORT_FIELDS + EXPORT_FIELDS

# ---------------------------------------------------------------------------
# Words this page adds to `package_panel`'s (SPEC E.2, C.2, I.6.3)
# ---------------------------------------------------------------------------
#: A run the package carries, by what it is here (C.2).
RUN_WORDS = {"new": ("ok", "New"), "already_here": ("neutral", "Already here"),
             "conflict": ("error", "Another run of this name is here"),
             "fixture_differs": ("error", "Its gene fixture differs from {into}'s")}
#: The workspace a package goes into when its dataset is here already (C.2).
SAME_WITH_RUNS = "Same dataset as {into}: its models are added there."
SAME_ALREADY = "Same dataset as {into}: already here."
#: The package's record, behind its Exported (UTC) row's "Details ›" (E.2).
LOCAL_CHANGES = ", with local changes"
#: The lead of a package that is not complete (E.2 I5) and its one next step (I.12 item 27).
NEWER_NEXT = "Update this server, then import it."
#: The most missing files a lead's Details › names (E.2 I5).
MISSING_SHOWN = 5
#: A results box's line when no result can be added at all for want of room (I.6.3).
RESULTS_NOT_ADDED = "Not added: {cause}."
#: **Which test results and data versions the import would add** (the owner's D1 of 2026-12-06:
#: named, not only counted): the rows' keys, and how many results are named before the rest
#: are counted, each of them behind "Details ›".
VERSIONS_KEY = "Data versions"
RESULTS_KEY = "Test results"
RESULTS_SHOWN = 4
#: The package's row of a form refilled after a failed import (I.12 item 17), and the need
#: when that package is not listed in the transfer folder now.
PACKAGE_ROW = "Package"
NOT_LISTED_NOW = "The package is not in the transfer folder now."
NOT_COMPLETE_NOW = "The package is not complete now."
#: Beside a dimmed Import package: a complete package chosen whose preview the service refused,
#: its words under the list (one cause: whether its dataset is here cannot be known; N3 fix
#: round 6, P6-2, 2026-12-20).
PREVIEW_REFUSED = "The package cannot be previewed now."


def holds_words(item: Any) -> str:
    """**What a listed package holds** (E.2's Holds, I.6.3): "Workspace", "Workspace,
    sources", "Workspace, 2 models, test results, sources"; "" for one whose record was not
    read (its cell says `NOT_READ`)."""
    if getattr(item, "contents", None) is None:
        return ""
    parts = ["Workspace"]
    runs = int(getattr(item, "runs", 0) or 0)
    if runs:
        parts.append(f"{runs} model{'' if runs == 1 else 's'}")
    if int(getattr(item, "results", 0) or 0):
        parts.append("test results")
    if int(getattr(item, "sources", 0) or 0):
        parts.append("sources")
    return ", ".join(parts)


def _plural(count: int, one: str) -> str:
    return f"{count} {one if count == 1 else one + 's'}"


def _pk(inner: str) -> str:
    """HTML in the package pieces' wrapper (``.shep-pk``, `style.SHELL_CSS`), as
    `package_panel`'s builders return theirs."""
    return f'<div class="shep-pk">{inner}</div>' if inner else ""


# ---------------------------------------------------------------------------
# What is read (each drawing reads the job and the slot again; the folder and a preview are
# read when the form opens, a package is chosen or Look again is pressed)
# ---------------------------------------------------------------------------
#: **The transfer folder's notice where it dims an opener** (E.1, E.4, E.7):
#: `package_panel.transfer_notice`, the one rule Models' opener follows too. The Datasets
#: page reads it with its data (`datasets_page.read_datasets`).
transfer_notice = pp.transfer_notice


def _folder_facts() -> Any:
    """The transfer folder's facts now (`packages.folder_facts`), None when it is not usable."""
    setting = server_settings.transfer_directory()
    if not setting.available:
        return None
    try:
        return packages.folder_facts(Path(setting.value))
    except OSError:
        return None


def read_import(chosen: Optional[str], *, keep: bool = False) -> Dict[str, Any]:
    """**What the import form draws, read now** (D8 checked by the caller): the transfer
    folder's setting state (`missing`, its notice), the packages listed there
    (`server_lists.list_packages`), the folder's facts (whether it is the server's own disk),
    the package chosen (kept while it is listed; the folder's only package when it is
    complete, I.12 item 2) and its preview (`packages.preview_import`, for a complete one),
    or why none could be read. `keep`: the package asked for is the only one this read may
    choose (a form refilled from a job's record names its package, review P5-R1): one not
    listed now is chosen still, with no preview, never replaced by the folder's only one; a
    record naming none chooses none (review RC-N5: the folder's only package was previewed
    for a form that cannot submit it)."""
    setting = server_settings.transfer_directory()
    read: Dict[str, Any] = {"kind": IMPORT_FORM, "notice": None, "missing": False,
                            "listing": None, "facts": None, "chosen": None, "preview": None,
                            "problem": None, "folder": None}
    # The folder's own name, for the header where its facts cannot be read (never a path): its
    # value in effect, else what is set (a drive unplugged keeps its setting).
    raw = setting.value or getattr(server_settings.configured(setting.variable), "raw", None)
    if isinstance(raw, (str, Path)) and str(raw).strip():
        read["folder"] = Path(str(raw).strip()).name or None
    if not setting.available:
        read["missing"] = bool(getattr(setting, "missing", False))
        read["notice"] = setting_notice(setting)
        return read
    listing = server_lists.list_packages()
    read["listing"] = listing
    read["facts"] = _folder_facts()
    items = list(listing.items)
    names = [item.name for item in items]
    if chosen not in names and not keep:
        chosen = items[0].name if len(items) == 1 and items[0].state == "complete" else None
    read["chosen"] = chosen
    item = next((entry for entry in items if entry.name == chosen), None)
    if item is not None and item.state == "complete":
        try:
            read["preview"] = packages.preview_import(chosen)
        except ServerListRefused as exc:
            read["problem"] = server_words(str(exc), path_roots())
    return read


def read_export(workspace: Optional[str], values: Mapping[str, Any]) -> Dict[str, Any]:
    """**What the export form draws, read now**: the plan of an export of `workspace`
    (`packages.plan_export`: its bytes, its sources, the default name, the transfer folder's
    facts), or why none can be made (the workspace not listed)."""
    read: Dict[str, Any] = {"kind": EXPORT_FORM, "workspace": workspace, "plan": None,
                            "problem": None}
    form = packages.ExportForm(workspace=str(workspace or ""), name=str(values.get("name") or ""),
                               include_sources=bool(values.get("sources")))
    try:
        read["plan"] = packages.plan_export(form)
    except ServerListRefused as exc:
        read["problem"] = server_words(str(exc), path_roots())
    return read


def import_form(drawn: Mapping[str, Any], values: Mapping[str, Any]) -> packages.ImportForm:
    """**The import form as drawn**, as the service takes it: the package by its listed name,
    the record's digest as previewed, a new workspace's name as typed (none for a package
    going into a workspace here) and the box."""
    into = drawn.get("into")
    name = None if into else str(values.get("target") or "")
    return packages.ImportForm(package=str(drawn.get("package") or ""),
                               manifest_sha256=str(drawn.get("manifest_sha256") or ""),
                               name=name, into=into,
                               include_results=bool(values.get("results")))


def export_form(drawn: Mapping[str, Any], values: Mapping[str, Any]) -> packages.ExportForm:
    """**The export form as drawn**: the workspace by its listed name, the package's name as
    typed and the box."""
    return packages.ExportForm(workspace=str(drawn.get("workspace") or ""),
                               name=str(values.get("name") or ""),
                               include_sources=bool(values.get("sources")))


# ---------------------------------------------------------------------------
# The openers (E.1, E.4; I.12 item 22)
# ---------------------------------------------------------------------------
def import_state(data: Mapping[str, Any], slot: Optional[Mapping[str, Any]],
                 access: Mapping[str, Any]) -> Tuple[Dict[str, Any], str]:
    """**Import package…** in the list's footer and its line, the first cause that applies
    (E.1): D8, the workspaces folder and, while no earlier cause dims it, the data slot are
    causes New workspace… shares, said once by its line naming both (`build_form.new_state`),
    so this line says nothing then, unless New workspace… is dimmed first for want of a
    source files folder (then the slot's line is this one's); the transfer folder unset or
    not usable, its phrase. A transfer folder not there now does not dim it: the form says
    it."""
    if not access.get("allowed"):
        return gated(pp.IMPORT, False), ""
    if data.get("notice"):
        return gated(pp.IMPORT, True, interactive=False), ""
    if data.get("transfer_notice"):
        return (gated(pp.IMPORT, True, interactive=False),
                r.phrase_line(data["transfer_notice"], control=IMPORT_ID))
    if slot:
        line = pp.slot_need(slot) if data.get("sources_notice") else ""
        return gated(pp.IMPORT, True, interactive=False), (
            r.marked_line("neutral", line, control=IMPORT_ID) if line else "")
    return gated(pp.IMPORT, True), ""


def export_state(data: Mapping[str, Any], name: Optional[str], slot: Optional[Mapping[str, Any]],
                 place: Any, job: Optional[Mapping[str, Any]],
                 access: Mapping[str, Any]) -> Tuple[Dict[str, Any], str]:
    """**Export…** in the selected workspace's footer and its line (E.4), its own causes only:
    a cause Use for training › shares (no workspace chosen, none listed, the workspaces
    folder, not trainable) dims it with nothing more, the line under both saying it once
    (`datasets_page.use_lines`, naming both; for a request D8 refuses, Export…'s D8 phrase
    after it there, the lock on Export… as ever); D8's lock and phrase; the transfer folder
    unset or not usable, its phrase; the data slot's need, with "Show it ›" where its job is
    drawn in this place (`build_form.slot_line`)."""
    allowed = bool(access.get("allowed"))
    row = next((x for x in data.get("rows") or [] if x.get("name") == name), None)
    if row is None or not row.get("trainable"):
        return gated(pp.EXPORT, allowed, interactive=False), ""
    if not allowed:
        return gated(pp.EXPORT, False), r.phrase_line("d8", control=EXPORT_ID, lock=True)
    if data.get("transfer_notice"):
        return (gated(pp.EXPORT, True, interactive=False),
                r.phrase_line(data["transfer_notice"], control=EXPORT_ID))
    if slot:
        return gated(pp.EXPORT, True, interactive=False), bf.slot_line(slot, job, place,
                                                                       control=EXPORT_ID)
    return gated(pp.EXPORT, True), ""


# ---------------------------------------------------------------------------
# The import form (E.2, I.6.3, I.12)
# ---------------------------------------------------------------------------
def head_html(title: str, side: str, kind: str, *, helped: bool = True,
              side_html: bool = False, opener: str = "") -> str:
    """The panel's header: its title (with the ⓘ ``datasets-package`` on the forms), the words
    at its right (`side_html`: HTML its renderers built, the import's drive and folder,
    `package_panel.import_side`), what the place holds (``data-pkg``: ``import``, ``export``
    or ``job``), which the page's style keys the list's mark on (I.12 item 16), and the
    opener Close gives the focus back to (``data-opener``, `CLOSE_TO_JS`: `IMPORT_ID` or
    `EXPORT_ID`, by the import or export the place holds)."""
    help_ = help_button("datasets-package", pp.TOPIC_HELP["datasets-package"][0]) if helped else ""
    back = f' data-opener="{r.e(opener)}"' if opener else ""
    return (f'<div class="shep-panel-hd" data-pkg="{r.e(kind)}"{back}><h2>{r.e(title)}{help_}'
            f'</h2><span class="shep-panel-right">{side if side_html else r.e(side)}</span></div>')


def _link(words: str, act: str) -> str:
    return (f'<button type="button" class="shep-link shep-pk-link" data-act="{r.e(act)}">'
            f"{r.e(words)}</button>")


#: **Look again** on a line of its own (I.12 item 29).
LOOK_AGAIN_LINE = f'<p class="shep-pk-next">{_link(pp.LOOK_AGAIN, "look")}</p>'


def empty_html(read: Mapping[str, Any]) -> str:
    """**No package to choose, by cause** (E.2 I1, I2; I.12 items 3, 4, 15, 29): the folder
    not there now, its notice (`TRANSFER_DIR_MISSING_NOTICE`, its step in words: the page
    has one action); unset or not usable (the form was opened before), its notice; not
    listed, its words; empty on a drive, "No package is in this drive's transfer folder.";
    on the server's own disk, "No package is in the transfer folder." with the ▲ own-disk
    line; folders that are not packages, named (each a token, relative to the transfer
    folder, never a path), with where to set the folder. Then **Look again** on a line of
    its own."""
    if read.get("notice"):
        return r.notice_block(read["notice"], go=not read.get("missing")) + (
            LOOK_AGAIN_LINE if read.get("missing") else "")
    listing = read.get("listing")
    if listing is not None and listing.problem:
        return (r.marked_line("error", server_words(listing.problem, path_roots()))
                + LOOK_AGAIN_LINE)
    facts = read.get("facts")
    own = bool(getattr(facts, "own_disk", False))
    lines = [f"<p>{r.e(pp.EMPTY_OWN_DISK if own else pp.EMPTY_DRIVE)}</p>"]
    if own:
        lines.append(r.marked_line("warn", pp.OWN_DISK_IMPORT))
    names = tuple(getattr(listing, "not_packages", ()) or ())
    skipped = int(getattr(listing, "skipped", 0) or 0)
    if names:
        tokens = " ".join(r.token_html(name) for name in names)
        rest = skipped - len(names)
        more = f" and {rest} more" if rest > 0 else ""
        lines.append(f"<p>{r.e(pp.not_packages_words(skipped))} {tokens}{r.e(more)}</p>")
        lines.append(f"<p>{pp.place_words(pp.NOT_PACKAGES_NEXT, server_settings.DATA_LOCATIONS)}</p>")
    else:
        lines.append(f"<p>{r.e(pp.EMPTY_OWN_DISK_NEXT if own else pp.EMPTY_DRIVE_NEXT)}</p>")
    return f'<div class="shep-empty shep-pk-empty">{"".join(lines)}{LOOK_AGAIN_LINE}</div>'


def table_html(items: Sequence[Any], chosen: Optional[str]) -> str:
    """**The packages, a single-select table** (E.2 I3; I.12 items 6, 7): Package (a name in its
    own pieces, one line while the table has the room), Holds (`holds_words`, "○ Not read"
    for a record not read), Size (dropped first where the table does not fit), State (its
    mark and word, `package_panel.STATE_WORDS`, with its ⓘ); each row keyed by the package's
    listed name (the `datasets_page` row pattern: click, Enter, Space), the chosen one
    marked (``aria-current``)."""
    state_help = help_button("datasets-package-state", pp.TOPIC_HELP["datasets-package-state"][0])
    head = ('<thead><tr><th scope="col">Package</th><th scope="col">Holds</th>'
            f'<th scope="col" class="shep-num {COL_OPT}">Size</th>'
            f'<th scope="col" class="shep-nowrap">State{state_help}</th></tr></thead>')
    body = []
    for item in items:
        on = item.name == chosen
        kind, words = pp.STATE_WORDS.get(item.state, ("error", r.UNKNOWN))
        holds = holds_words(item)
        size = (r.e(size_words(item.size_bytes)) if isinstance(item.size_bytes, int)
                else r.status_mark("neutral", r.UNKNOWN))
        body.append(
            f'<tr class="{"shep-on" if on else ""}" data-key="{r.e(item.name)}" tabindex="0"'
            f'{" aria-current=\"true\"" if on else ""}>'
            f'<td class="shep-pk-name shep-w600"><span class="{CELL_ROOMY}">'
            f"{r.name_pieces_html(item.name)}</span></td>"
            f'<td class="shep-pk-holds">{r.e(holds) if holds else r.status_mark("neutral", pp.NOT_READ)}</td>'
            f'<td class="shep-num shep-nowrap {COL_OPT}">{size}</td>'
            f'<td class="shep-nowrap">{r.status_mark(kind, words)}</td></tr>')
    return (f'<div class="shep-tbl-wrap {FIT}"><table class="shep-tbl shep-pk-tbl {FIT_WIDE}" '
            f'id="{TABLE_ID}" aria-label="Packages">{head}<tbody>{"".join(body)}</tbody></table>'
            "</div>")


def list_html(read: Mapping[str, Any]) -> str:
    """**The packages listed, then the chosen one** (E.2 I3; I.12 items 1, 2, 17, 18): "Packages
    (n)" with **Look again** at the title row's end, the list's line while none is chosen,
    and the table; a complete package chosen among several keeps its one row, under "Chosen
    package" with **Choose another**."""
    items = list(read["listing"].items)
    chosen = read.get("chosen")
    item = next((entry for entry in items if entry.name == chosen), None)
    if item is not None and item.state == "complete" and len(items) > 1:
        title = (f'<div class="shep-pk-listhd"><h3 class="shep-ds-vt">{r.e(pp.CHOSEN)}</h3>'
                 f'{_link(pp.CHOOSE_ANOTHER, "another")}</div>')
        shown = [item]
    else:
        title = (f'<div class="shep-pk-listhd"><h3 class="shep-ds-vt">{r.e(pp.PACKAGES_TITLE)} '
                 f'<span class="shep-muted">({len(items)})</span></h3>'
                 f'{_link(pp.LOOK_AGAIN, "look")}</div>')
        shown = items
    line = "" if item is not None else f'<p class="shep-ds-what">{r.e(pp.LIST_LINE)}</p>'
    return title + line + table_html(shown, chosen)


def not_complete_html(item: Any) -> str:
    """**A package chosen that is not complete** (E.2 I5; I.12 item 27): one lead with its one
    next step: incomplete, how many of its files are missing or short, their paths behind
    "Details ›" (at most five, then how many more); not readable, the record's words;
    newer, that a newer SHEPHERD made it."""
    if item.state == "incomplete":
        missing = list(item.missing or ())
        total = item.files if isinstance(item.files, int) else len(missing)
        rows = [("Missing", r.token_html(path)) for path in missing[:MISSING_SHOWN]]
        if len(missing) > MISSING_SHOWN:
            rows.append(("And", r.e(f"{len(missing) - MISSING_SHOWN} more")))
        lead = (f"{pp.STATE_WORDS['incomplete'][1]}: {len(missing)} of {total} files are missing "
                "or shorter than listed.")
        return r.job_state_html("failed", lead, then=pp.DAMAGED_NEXT, rows=rows,
                                keep=f"pkg-{item.name}")
    if item.state == "newer":
        return r.job_state_html("failed", f"{pp.STATE_WORDS['newer'][1]}: made by a newer "
                                          "version of SHEPHERD.", then=NEWER_NEXT)
    problem = str(item.problem or r.UNKNOWN).rstrip(".")
    return r.job_state_html("failed", f"{pp.STATE_WORDS['unreadable'][1]}: {problem}.",
                            then=pp.DAMAGED_NEXT)


def _run_html(layout: str, run: str, state: str, into: Optional[str]) -> str:
    kind, words = RUN_WORDS.get(state, ("error", r.UNKNOWN))
    return (f'<div class="shep-pk-run"><span>{r.run_words_html(layout, run)}</span>'
            f'<span>{r.status_mark(kind, words.format(into=into or ""))}</span></div>')


def sources_words(preview: Any) -> str:
    """**Source files** (E.2): "4 to add: 6.3 kB in the source files folder", "3 to add, 1
    already kept here: …", "All 4 already kept here", "○ Not added: no source files folder is
    set." (or "…cannot be used."), "None in this package". The bytes to add are said here,
    where they go, as the test results' are in the registry: To copy counts the workspaces'
    disk alone (*2026-12-02, the integration's F5*). **A source kept here whose read the
    system refused** (`ImportPreview.sources_causes`; N3 fix round 3, 2026-12-20: it read "to
    add") is counted in neither, and said after them by its role in the store's words, the
    source files folder as "<sources>" (`build_form.form_roots`), as a refusal."""
    states = [state for _role, state in preview.sources]
    if not states:
        return "None in this package"
    if preview.sources_cause:
        return r.status_mark("neutral", f"Not added: {preview.sources_cause}.")
    add, kept = states.count("to_add"), states.count("already_kept")
    causes = dict(getattr(preview, "sources_causes", None) or {})
    refused = "".join(r.marked_line("error", server_words(
        f"{r.SOURCE_ROLE_NAMES.get(role, role)}: {words}", bf.form_roots()))
        for role, words in causes.items())
    if not add:
        said = f"{kept} already kept here" if causes else f"All {kept} already kept here"
        return (r.e(said) if kept or not causes else "") + refused
    words = f"{add} to add" + (f", {kept} already kept here" if kept else "")
    if preview.sources_bytes:
        words += f": {size_words(preview.sources_bytes)} in the source files folder"
    return r.bound_html(words) + refused


def copy_words(preview: Any) -> str:
    """**To copy** (E.2; I.12 item 23): the bytes the import copies where the workspaces are,
    and the free space there; "…, the rest already here" where a run or the fixture is here
    already; "" when nothing is copied."""
    if not preview.need_bytes:
        return ""
    words = size_words(preview.need_bytes)
    item = preview.item
    if preview.into and isinstance(item.size_bytes, int) and preview.need_bytes < item.size_bytes:
        words += ", the rest already here"
    # Each size and its unit one piece, the line free to wrap after it (`renderers.bound_html`;
    # DR-6: plain words parted "18" / "MB", and a ``nowrap`` phrase ran past the panel at 320).
    if isinstance(preview.free_bytes, int):
        return r.bound_html(words) + r.SEP + r.bound_html(f"{size_words(preview.free_bytes)} free here")
    return r.bound_html(words)


def exported_html(preview: Any) -> str:
    """**Exported (UTC)** (E.2): the record's time, then "Details ›" with its digest, the code
    that wrote it ("Revision 88bbccd4a1b2", "…, with local changes", "Not recorded"), the
    format and, where several workspaces here hold its dataset, the others."""
    item = preview.item
    when = str(item.created_at or "")
    when = when[:16].replace("T", " ") if len(when) >= 16 else r.NOT_RECORDED
    if item.revision:
        by = r.e(f"Revision {str(item.revision)[:12]}" + (LOCAL_CHANGES if item.dirty else ""))
    else:
        by = r.e(r.NOT_RECORDED)
    rows = [("Package record", r.fingerprint_value(item.manifest_sha256,
                                                   what="package record digest")),
            ("Exported by", by), ("Format", r.e(FORMAT))]
    if len(preview.same_as) > 1:
        rows.append(("Also here as", r.e(", ".join(preview.same_as[1:]))))
    # The date and its time one unit that parts only between them (`renderers.bound_html`): a
    # ``nowrap`` time ran past the panel at 320.
    return (f'<span class="shep-pk-exported">{r.bound_html(when)} '
            f"{r.details_list(rows, of=f'pkg-{item.name}')}</span>")


def _measured(label: Any, run_id: Any) -> str:
    """A test result's test as the import form names it: its data version, then when it was
    measured ("lab-a-cohort, measured 2026-12-01 08:00 UTC", its run id's time), the date and
    time one unit that never breaks inside (`renderers.bound_html`, the review of ce5406a: as a
    run's start time, SPEC I.12 item 33)."""
    when = r.run_time(run_id)
    return r.name_pieces_html(label) + r.bound_html(f", measured {when}" if when else "")


def _model_html(model: Optional[Tuple[str, str, str]]) -> str:
    """A test result's model: its run's words and its file, the file one unit."""
    if not model:
        return r.e(r.UNKNOWN)
    layout, run, file = model
    # The run's words close with the comma after them (`renderers.closed_html`).
    return r.closed_html(r.run_words_html(layout, run), ", ", r.ident_html(file))


def _results_groups(results: Sequence[Tuple[Any, Any]], models: Mapping[str, Any]) -> str:
    """Test results drawn as the import form names them: under each model (its run's words and
    its file) once, each result as its test (`_measured`)."""
    groups: Dict[Any, List[str]] = {}
    for label, run_id in results:
        groups.setdefault(models.get(f"{label}/{run_id}"), []).append(
            f'<p class="shep-pk-sub">{_measured(label, run_id)}</p>')
    return "".join(f'<div class="shep-pk-res"><div>{_model_html(model)}</div>'
                   f'{"".join(tests)}</div>' for model, tests in groups.items())


def results_named_html(preview: Any) -> str:
    """**Which test results and data versions the import would add** (the owner's D1 of
    2026-12-06: the box stays unticked, and beside it the form names what ticking it adds, not
    only how many): a summary list, **Data versions** the names of those to add, **Test
    results** each result to add under its model (its run's words and file,
    `ImportPreview.results_models`) as its test (its data version and when it was measured);
    the first `RESULTS_SHOWN` named, then "And 3 more" closed by its "Details ›", the rest
    drawn in the same shape under it (`renderers.more_line`; the review of ce5406a: the rest
    were rows of another shape, under a "Details ›" of their own line). "" when none would be
    added."""
    versions = [label for label, state in preview.results_versions if state == "to_add"]
    adding = [(label, run_id) for label, run_id, state in preview.results if state == "to_add"]
    rows: List[Tuple[str, str]] = []
    if versions:
        rows.append((VERSIONS_KEY, ", ".join(r.name_pieces_html(label) for label in versions)))
    if adding:
        models = dict(preview.results_models or {})
        value = _results_groups(adding[:RESULTS_SHOWN], models)
        rest = adding[RESULTS_SHOWN:]
        if rest:
            value += r.more_line(f"And {len(rest)} more", _results_groups(rest, models),
                                 keep=f"pkg-results-{preview.item.name}")
        rows.append((RESULTS_KEY, value))
    return r.summary_list(rows, classes="shep-pk-kv") if rows else ""


def _tied(line: str) -> str:
    """The results box's state line tied to the box by data (``data-for``: the skill's §2, words
    and their control tied by data, never by a position), so the shared cut and the walk read
    them as one unit (`shell`'s ``units``)."""
    return f'<div class="shep-pk-state" data-for="{RESULTS_ID}">{line}</div>' if line else ""


def results_box(preview: Any, *, ticked: bool, registry: Any) -> pp.Box:
    """**Add its test results and test data** (I.6.3; owner question Q3: unticked by default):
    drawn only for a record that carries test results; with no usable results registry,
    unticked and dimmed, beside the registry notice's phrase; without the room its check
    needs, unticked and dimmed with the ▲ line saying so; otherwise, first, what the box does
    as it stands (ticked with something to add, the ▲ duty line; unticked, "○ Left out: the
    model is imported without them."), then its info (what it adds and where), a ▲ line for
    results that cannot be added, their causes behind "Details ›", and then which results and
    data versions it would add (`results_named_html`, the owner's D1 of 2026-12-06).

    **The box and its state line are one unit** (LR3c; Codex's recheck of 36c4f4d, item 1:
    under a footer of several lines the box was the body's last line in view and the line
    saying whether the results go under its edge): the state line is the first under the box
    and names it (``data-for``, `_tied`), so the shared cut never parts them at the body's top
    (both in view, or both under its edge) and a scroll that brings either brings the other;
    the counts and the named list follow, which the body scrolls to.

    The review of 0b1ce7c (RV-C2, RV-5): a box with nothing it can add (each result not added
    here for its own cause, no cause of the registry's) says so first too: ticked, its ▲ line
    of the results not added, with their causes; unticked, "○ Left out: …"; and no "0 test
    results to add" under it. Unticked, the counts have no verb ("4 test results and 2 data
    versions: 18 MB in the results registry"), never "… to add" under "Left out"."""
    results = list(preview.results)
    if not results and not int(getattr(preview.item, "results", 0) or 0):
        return pp.Box(False, False, "")
    notice = setting_notice(registry) if registry is not None and not registry.available else None
    if notice is not None:
        return pp.Box(True, False, _tied(r.phrase_line(notice, control=RESULTS_ID)))
    if preview.results_cause:
        return pp.Box(True, False, _tied(r.marked_line(
            "warn", RESULTS_NOT_ADDED.format(cause=str(preview.results_cause).rstrip(".")))))
    states = [state for _label, _run, state in results]
    add, here, off = states.count("to_add"), states.count("already_here"), states.count("not_added")
    vadd = sum(1 for _label, state in preview.results_versions if state == "to_add")
    vhere = sum(1 for _label, state in preview.results_versions if state == "here")
    # Ticked, what it adds; unticked, the same counts with no verb, under "○ Left out: …" (RV-5:
    # "to add" right under "Left out" read as if they were added). No longer than the ticked
    # line, so the counts take no more room unticked than ticked.
    verb = " to add" if ticked else ""
    if not add:
        info = f"All {here} already here" if not off else (f"{here} already here" if here else "")
    elif vadd:
        info = f"{_plural(add, 'test result')} and {_plural(vadd, 'data version')}{verb}"
    else:
        info = f"{_plural(add, 'test result')}{verb}"
        if here:
            info += f", {here} already here"
        if vhere:
            info += f", on {_plural(vhere, 'data version')} already here"
    if add and preview.results_bytes:
        info += f": {size_words(preview.results_bytes)} in the results registry"
    not_added = ""
    if off:
        causes = dict(preview.results_causes or {})
        rows = [(str(label), r.e(str(why))) for label, why in sorted(causes.items())]
        not_added = r.marked_line("warn", f"{_plural(off, 'test result')} "
                                          f"{'is' if off == 1 else 'are'} not added here.",
                                  rows=rows)
    # The box's state first, the line under the box (the counts under it, then which they are):
    # ticked, the ▲ duty line, or, with nothing it can add, the ▲ line of those not added.
    lines = ""
    if ticked and add:
        lines += _tied(r.marked_line("warn", pp.RESULTS_DUTY_HERE))
    elif ticked and off:
        lines, not_added = _tied(not_added), ""
    elif not ticked and (add or off):
        lines += _tied(r.marked_line("neutral", pp.RESULTS_LEFT_OUT))
    lines += (f'<p class="shep-pk-sub">{r.bound_html(info)}</p>' if info else "") + not_added
    return pp.Box(True, True, lines + results_named_html(preview))


def carried_html(preview: Any) -> str:
    """**What the package carries, as it is here** (E.2 I4, I.6.3; I.12 items 17, 24): Dataset
    (a new one: its fingerprint, ● New; the same dataset says its relation in the Workspace
    row instead, so each fact is said once), Models (each run: its words and its mark), Gene
    fixture ("● Added to demo", only then), Trained from (the generations it does not carry,
    and where a continued model's best weights are)."""
    rows: List[Tuple[str, str]] = []
    if not preview.into:
        rows.append(("Dataset", r.fingerprint_value(preview.item.fingerprint,
                                                    what="dataset fingerprint")
                     + " " + r.status_mark("ok", "New")))
    if preview.runs:
        rows.append(("Models", "".join(_run_html(layout, run, state, preview.into)
                                       for layout, run, state in preview.runs)))
    if preview.into and preview.fixture == "added":
        rows.append(("Gene fixture", r.status_mark("ok", f"Added to {preview.into}")))
    trained = ""
    if preview.lineage_grey:
        trained += r.marked_line("neutral", pp.not_in_it_words(int(preview.lineage_grey)))
    if preview.best_weights_in:
        trained += pp.best_weights_line(preview.best_weights_in,
                                        getattr(preview, "best_weights_file", None), here=True)
    if trained:
        rows.append(("Trained from", trained))
    return r.summary_list(rows, classes="shep-pk-kv") if rows else ""


def costs_html(preview: Any) -> str:
    """**What it costs and its record** (E.2 I4): Source files, To copy, Exported (UTC)."""
    rows = [("Source files", sources_words(preview))]
    copy = copy_words(preview)
    if copy:
        rows.append(("To copy", copy))
    rows.append(("Exported (UTC)", exported_html(preview)))
    return r.summary_list(rows, classes="shep-pk-kv")


def target_note_html(preview: Any, values: Mapping[str, Any], problems: Mapping[str, str],
                     touched: Sequence[str], *, taken: str = "") -> str:
    """Under **Workspace name** (a new dataset's, E.2): the build's name rule; once the reader
    changed it, the service's words for a name it refuses; a suggested name taken here, the
    service's words for that name at once, the field empty (C.2: "A workspace named demo
    holds another dataset here. Choose a new name."; `taken`, `taken_words`)."""
    words = problems.get(packages.NAME)
    if words and "target" in touched:
        return r.marked_line("error", words)
    if taken:
        return r.marked_line("error", taken)
    return f'<p class="shep-pk-sub">{r.e(pp.NAME_NOTE)}</p>'


def taken_words(preview: Any, form: packages.ImportForm, values: Mapping[str, Any]) -> str:
    """The service's words for the package's suggested name, taken here (C.2), while the field
    is empty: what `check_import` says of that name (`server_words`); "" otherwise."""
    if not (preview.suggested_taken and preview.suggested) or str(values.get("target") or ""):
        return ""
    words = packages.check_import(dataclasses.replace(form, name=preview.suggested),
                                  preview).get(packages.NAME)
    return server_words(words, path_roots()) if words else ""

def import_need(preview: Any, problems: Mapping[str, str], values: Mapping[str, Any], *,
                access: Mapping[str, Any], slot: Optional[Mapping[str, Any]],
                data: Mapping[str, Any]) -> Tuple[bool, str]:
    """**Whether Import package can be pressed, and the line beside it** (E.2's footer, I.6.3),
    the first that applies: D8's lock and phrase; the workspaces folder's phrase; the record
    changed since it was shown; the name ("Name the workspace first." / "Choose a new name
    first." / "Correct the name first."); another run of its name here; a fixture that
    differs; nothing to add; the room where the workspaces are; the data slot's need."""
    def need(words: str) -> Tuple[bool, str]:
        """Dimmed, its need line beside it naming it (``data-for``)."""
        return False, r.marked_line("neutral", words, control=GO_ID)

    if not access.get("allowed"):
        return False, r.phrase_line("d8", control=GO_ID, lock=True)
    if problems.get(packages.WORKSPACES_ROOT) and data.get("notice"):
        return False, r.phrase_line(data["notice"], control=GO_ID)
    if problems.get(packages.PACKAGE):
        return need(r.need_words(problems[packages.PACKAGE]))
    if problems.get(packages.NAME):
        name = str(values.get("target") or "")
        words = ("name the workspace first" if not name
                 else "choose a new name first" if "Choose a new name" in problems[packages.NAME]
                 else "correct the name first")
        return need(r.need_words(words))
    if problems.get(packages.RUNS):
        return need(r.need_words("another run of this name is here"))
    if problems.get(packages.FIXTURE):
        return need(r.need_words(
            f"its gene fixture differs from {preview.into}'s"))
    for key in (packages.HERE, packages.SPACE, packages.TRANSFER):
        if problems.get(key):
            return need(r.need_words(problems[key]))
    if slot:
        return need(pp.slot_need(slot))
    if problems:
        return need(r.need_words(next(iter(problems.values()))))
    return True, ""


# ---------------------------------------------------------------------------
# Where the place is (`settle`) and what a published import selects
# ---------------------------------------------------------------------------
def _workspace_of(job: Mapping[str, Any]) -> Optional[str]:
    inputs = job.get("inputs") if isinstance(job.get("inputs"), Mapping) else {}
    workspace = inputs.get("workspace")
    if job.get("kind") == pp.IMPORT_KIND:
        workspace = workspace.get("name") if isinstance(workspace, Mapping) else None
    return str(workspace) if isinstance(workspace, str) and workspace else None


def models_pick(job: Optional[Mapping[str, Any]]) -> Optional[Dict[str, str]]:
    """**What "Show it in Models ›" hands to Models** (review UX-2; `PageContext.models_pick`):
    the workspace a published import went into and the first run it added (its listed
    identity, ``layout/run``), which Models selects, its run unfolded and its row focused;
    None for an import that added no model."""
    runs = pp.added_runs(job)
    workspace = _workspace_of(job or {})
    if not runs or not workspace:
        return None
    return {"workspace": workspace, "run": runs[0]}


def settle(place: Any, job: Optional[Mapping[str, Any]], mine: Any, closed: Any, *,
           opening: bool, build_job: Optional[Mapping[str, Any]] = None
           ) -> Tuple[str, Optional[str]]:
    """**What the details' place shows now, and the workspace a published import went into**
    (its name, to select; None) (E.3, E.6; SPEC F.1's `opening_place`): a running package
    job is shown on an opening (a data job holds the one slot: a build cannot run beside it)
    unless the reader closed it while it ran, and kept while shown; an import that published
    while this tab started it or watched it gives way to its workspace; an export that did is
    kept while shown, and comes back on an opening for the tab that started it, until closed;
    one that ended unpublished stays while shown, and comes back on an opening the day it
    ended (or when this tab started it) until closed, unless a build that ended later holds
    the place (the later-ended job wins, `build_job`). `closed` is the tab's one record of
    what was closed, on this page or Models, each job's own entry (`package_panel.dismissed`,
    reviews UX-7 and RC-N1). The forms and the build's places are left as they are otherwise."""
    place = place if place in (bf.DETAILS, bf.FORM, bf.JOB, *PLACES) else bf.DETAILS
    if job is None:
        return (bf.DETAILS if place == PACKAGE_JOB else place), None
    job_id = job.get("job_id")
    gone = pp.dismissed(job, closed)
    if pp.busy(job):
        return (PACKAGE_JOB if place == PACKAGE_JOB or (opening and not gone) else place), None
    forms = (bf.FORM, EXPORT_FORM, IMPORT_FORM)
    if pp.published(job) and not gone:
        if job.get("kind") == pp.IMPORT_KIND:
            if place == PACKAGE_JOB or job_id == mine:
                return bf.DETAILS, _workspace_of(job)
        elif place == PACKAGE_JOB or (opening and job_id == mine and place not in forms):
            return PACKAGE_JOB, None
    if pp.unfinished(job) and not gone:
        later_build = (place == bf.JOB and build_job is not None
                       and str(build_job.get("ended") or build_job.get("started") or "")
                       > str(job.get("ended") or ""))
        if place == PACKAGE_JOB or (opening and place not in forms and not later_build
                                    and (job_id == mine or r.ended_today(job))):
            return PACKAGE_JOB, None
    return (bf.DETAILS if place == PACKAGE_JOB else place), None


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
class Drawn(NamedTuple):
    """What `draw` decided, kept for the acts that follow (`gr.State`): what the place drew
    (``import``, ``export`` or None), the job drawn (Cancel carries its id), whether the
    form's primary may be pressed now, the package chosen with its record's digest and the
    workspace it goes into (the import), the workspace exported (the export), the fields'
    values as drawn (a field the reader changed since is touched), and whether the list marks
    its selected row beside this place (`_marked`: the table is written again when the place
    an act left differs, whichever act changed it)."""

    kind: Optional[str]
    job_id: Optional[str]
    go: bool
    package: Optional[str]
    manifest_sha256: Optional[str]
    into: Optional[str]
    workspace: Optional[str]
    values: Dict[str, Any]
    marked: bool
    shown: Optional[str] = None


def _box_update(box: pp.Box, value: Any, *, allowed: bool, fill: bool) -> Dict[str, Any]:
    update: Dict[str, Any] = {"visible": box.shown, "interactive": bool(allowed and box.interactive)}
    if fill or not box.interactive:
        update["value"] = bool(value) and box.interactive
    return update


def _ended_values(job: Mapping[str, Any]) -> Dict[str, Any]:
    """The form an ended package job recorded, as this form's values (Import again, Export
    again after a refresh: `ImportForm.from_inputs`, `ExportForm.from_inputs`)."""
    inputs = job.get("inputs") if isinstance(job.get("inputs"), Mapping) else {}
    if job.get("kind") == pp.IMPORT_KIND:
        form = packages.ImportForm.from_inputs(inputs)
        return {"target": form.name or "", "results": form.include_results, "sources": False,
                "name": ""}
    form = packages.ExportForm.from_inputs(inputs)
    return {"target": "", "results": False, "sources": form.include_sources, "name": form.name}


def draw(view: Any, data: Mapping[str, Any], place: Any, job: Optional[Mapping[str, Any]],
         slot: Optional[Mapping[str, Any]], read: Optional[Mapping[str, Any]],
         values: Mapping[str, Any], touched: Sequence[str], access: Mapping[str, Any],
         said: Optional[Mapping[str, Any]], selected: Any, *, fill: bool) -> List[Any]:
    """**What the panel holds**, in `DRAWN`'s order, from what was read: the header, the lead
    (an ended job's outcome, the packages or what always goes), the import's fields and their
    notes, the export's, what follows them, the footer's buttons and line, and what was drawn
    (`Drawn`). A field's value is written only when `fill` (a fresh form or a record's);
    otherwise only whether it can change. Written only while the Workspaces view is shown and
    its place is the panel's: an answer for another place leaves the panel as it is (an
    answer that arrives after the place changed must not clear what a newer one drew, the
    checkpoint B review's B1). Which panel shows (`shows`) and the two openers with their
    lines (`import_state`, `export_state`) are not this answer's: the page draws them in one
    step from the latest place (`datasets_page.column_updates`)."""
    data = data or {}
    access = access or {}
    allowed = bool(access.get("allowed"))
    values = dict(values or {})
    read = read or {}
    head = lead = rest = ""
    target_note = results_note = sources_note = size = name_note = ""
    imp = exp = False
    target_box = results_box_ = pp.Box(False, False, "")
    sources_box = pp.Box(False, False, "")
    go = {"visible": False}
    cancel: Dict[str, Any] = {"visible": False}
    close = False
    foot = ""
    kind: Optional[str] = None
    package = manifest = into = workspace = None
    usable = False
    running = place == PACKAGE_JOB and pp.busy(job)
    ended = place == PACKAGE_JOB and (pp.unfinished(job) or (
        pp.published(job) and (job or {}).get("kind") != pp.IMPORT_KIND))
    if running:
        export = job.get("kind") != pp.IMPORT_KIND
        head = head_html(pp.EXPORT_JOB_TITLE if export else pp.IMPORT_JOB_TITLE,
                         pp.EXPORT_JOB_SIDE if export else pp.IMPORT_JOB_SIDE, "job", helped=False,
                         opener=EXPORT_ID if export else IMPORT_ID)
        lead = pp.running_html(job)
        # The job's one footer, Models' too: Cancel, Close, Cancel's note under them (UX-12).
        cancel, foot = pp.job_foot(job, allowed=allowed, control=CANCEL_ID)
        close = True
    elif ended and pp.published(job):
        # An export that wrote its package (an import that published gave way, `settle`).
        head = head_html(pp.EXPORT_JOB_TITLE, pp.EXPORT_JOB_SIDE, "job", helped=False,
                         opener=EXPORT_ID)
        # A read-only viewer reads no package list (E.8, review P5-R2): the size is not said.
        lead = pp.export_done_html(job, **pp.done_facts(job, listed=allowed))
        close = True
    elif ended:
        importing = job.get("kind") == pp.IMPORT_KIND
        head = head_html(pp.IMPORT_JOB_TITLE if importing else pp.EXPORT_JOB_TITLE,
                         pp.IMPORT_JOB_SIDE if importing else pp.EXPORT_JOB_SIDE,
                         "import" if importing else "export", helped=False,
                         opener=IMPORT_ID if importing else EXPORT_ID)
        lead = (pp.import_ended_html(job) if importing else pp.export_ended_html(job))
        close = True
        if allowed:
            kind = IMPORT_FORM if importing else EXPORT_FORM
    elif place in (IMPORT_FORM, EXPORT_FORM) and allowed:
        kind = place
        head = (head_html(pp.IMPORT_TITLE,
                          pp.import_side(read.get("facts"), read.get("folder")),
                          "import", side_html=True, opener=IMPORT_ID) if place == IMPORT_FORM
                else head_html(pp.EXPORT_TITLE, pp.EXPORT_SIDE, "export", opener=EXPORT_ID))
        close = True
    if kind == IMPORT_FORM:
        again = ended
        chosen_item = None
        preview = read.get("preview") if read.get("kind") == IMPORT_FORM else None
        if again:
            inputs = job.get("inputs") if isinstance(job.get("inputs"), Mapping) else {}
            recorded = str(inputs.get("package") or "")
            lead += r.summary_list([(PACKAGE_ROW, r.name_pieces_html(recorded))],
                                   classes="shep-pk-kv")
            # The form names the recorded package: only its preview is drawn and submitted,
            # never another the folder holds (review P5-R1); listed but not complete, why.
            if preview is not None and preview.item.name != recorded:
                preview = None
            listing = read.get("listing")
            if listing is not None and not listing.problem:
                chosen_item = next((x for x in listing.items if x.name == recorded), None)
            if chosen_item is not None and chosen_item.state != "complete":
                lead += f'<div class="shep-pk-lead">{not_complete_html(chosen_item)}</div>'
        elif read.get("listing") is None or read["listing"].problem or not read["listing"].items:
            lead += empty_html(read)
        else:
            lead += list_html(read)
            chosen_item = next((x for x in read["listing"].items
                                if x.name == read.get("chosen")), None)
            if chosen_item is not None and chosen_item.state != "complete":
                lead += f'<div class="shep-pk-lead">{not_complete_html(chosen_item)}</div>'
        # The import form says a refused preview under its list; the refilled form says it
        # once, beside Import again, as it says the recorded package is not listed or not
        # complete (review RC-N4).
        if read.get("problem") and not again:
            lead += r.marked_line("error", read["problem"])
        listed = bool(read.get("listing") is not None and not read["listing"].problem
                      and read["listing"].items) or again
        if preview is not None and preview.item.state == "complete":
            imp = True
            package, manifest, into = (preview.item.name, preview.item.manifest_sha256,
                                       preview.into)
            lead += f'<h3 class="shep-ds-vt shep-ds-gt">{r.e(pp.ADDS_HERE)}</h3>'
            if into:
                said_into = (SAME_WITH_RUNS if preview.runs else SAME_ALREADY).format(into=into)
                lead += r.summary_list([("Workspace", r.e(said_into))], classes="shep-pk-kv")
            form = import_form({"package": package, "manifest_sha256": manifest, "into": into},
                               values)
            problems = {key: server_words(words, path_roots())
                        for key, words in packages.check_import(form, preview).items()}
            target_box = pp.Box(not into, True, "")
            target_note = (target_note_html(preview, values, problems, touched,
                                            taken=taken_words(preview, form, values))
                           if not into else "")
            results_box_ = results_box(preview, ticked=bool(values.get("results")),
                                       registry=server_settings.cohort_registry())
            results_note = results_box_.html
            rest = (carried_html(preview) + costs_html(preview)
                    + f'<p class="shep-pk-sub shep-pk-note">{r.e(pp.IMPORT_NOTE_CHOSEN)}</p>')
            usable, foot = import_need(preview, problems, values, access=access, slot=slot,
                                       data=data)
        elif listed:
            # A complete package chosen whose preview was refused (said under the list) is not
            # one to choose again (N3 fix round 6, P6-2: "Choose a complete package first.").
            refused = chosen_item is not None and chosen_item.state == "complete" \
                and bool(read.get("problem"))
            first = ("choose a package first" if chosen_item is None
                     else PREVIEW_REFUSED if refused else "choose a complete package first")
            if again:
                first = (NOT_LISTED_NOW if chosen_item is None
                         else NOT_COMPLETE_NOW if chosen_item.state != "complete"
                         else read.get("problem") or NOT_LISTED_NOW)
                lead += LOOK_AGAIN_LINE
            foot = (r.phrase_line("d8", control=GO_ID, lock=True) if not allowed
                    else r.marked_line("neutral", r.need_words(first), control=GO_ID))
        go = {"visible": listed, "variant": "secondary" if again and not pp.retry_primary(job)
              else "primary",
              **gated(pp.IMPORT_AGAIN if again else pp.IMPORT_GO, allowed, interactive=usable)}
    elif kind == EXPORT_FORM:
        again = ended
        if again:
            workspace = _workspace_of(job)
        else:
            workspace = read.get("workspace") if read.get("kind") == EXPORT_FORM else selected
        plan = read.get("plan") if read.get("kind") == EXPORT_FORM else None
        if plan is None:
            lead += r.marked_line("error", read.get("problem") or r.need_words(
                "choose a workspace in the list first"))
        else:
            exp = True
            lead += pp.what_goes_html(plan, str(workspace or ""), model=False)
            sources_box = pp.sources_box(plan, control=SOURCES_ID)
            sources_note = sources_box.html
            ticked = bool(values.get("sources")) and sources_box.interactive
            size = _pk(r.summary_list([pp.size_row(plan, sources=ticked)], classes="shep-pk-kv"))
            form = packages.ExportForm(workspace=str(workspace or ""),
                                       name=str(values.get("name") or ""), include_sources=ticked)
            problems = {key: server_words(words, path_roots())
                        for key, words in packages.check_export(form, plan).items()}
            name_note = pp.name_note_html(problems, "name" in touched)
            rest = _pk(r.summary_list([pp.transfer_row(plan)], classes="shep-pk-kv")
                       + f'<p class="shep-pk-sub shep-pk-note">{r.e(pp.EXPORT_NOTE)}</p>')
            usable, foot = pp.export_need(problems, access=access, slot=slot, control=GO_ID,
                                          name=str(values.get("name") or ""))
        go = {"visible": True, "variant": "secondary" if again and not pp.retry_primary(job)
              else "primary",
              **gated(pp.EXPORT_AGAIN if again else pp.EXPORT_GO, allowed, interactive=usable)}
    if said and said.get("words") and (kind or running):
        foot = r.marked_line(said.get("kind") or "error", said["words"])
    if place == PACKAGE_JOB and not running and not close:
        close = True
    drawn = Drawn(kind=kind, job_id=(job or {}).get("job_id") if place == PACKAGE_JOB else None,
                  go=bool(usable and kind), package=package, manifest_sha256=manifest, into=into,
                  workspace=str(workspace) if exp and workspace else None, values=dict(values),
                  marked=_marked(place),
                  shown=pp.shown_key(job) if place == PACKAGE_JOB else None)
    if view != bf.VIEW or place not in PLACES:
        return [gr.update()] * (DRAWN - 1) + [drawn._asdict()]
    return [
        head,
        lead,
        gr.update(visible=imp),
        gr.update(**_text_update(values.get("target"), visible=target_box.shown, allowed=allowed,
                                 fill=fill)),
        target_note,
        gr.update(**_box_update(results_box_, values.get("results"), allowed=allowed, fill=fill)),
        results_note,
        gr.update(visible=exp),
        gr.update(**_box_update(sources_box, values.get("sources"), allowed=allowed, fill=fill)),
        sources_note,
        size,
        gr.update(**_text_update(values.get("name"), visible=exp, allowed=allowed, fill=fill)),
        name_note,
        rest,
        gr.update(**go),
        gr.update(**cancel),
        gr.update(visible=close),
        foot,
        drawn._asdict(),
    ]


def _text_update(value: Any, *, visible: bool, allowed: bool, fill: bool) -> Dict[str, Any]:
    update: Dict[str, Any] = {"visible": visible, "interactive": allowed}
    if fill:
        update["value"] = str(value or "")
    return update


#: How many components `draw` writes.
DRAWN = 19


def shows(place: Any, job: Mapping[str, Any] | None, access: Mapping[str, Any]) -> bool:
    """**Whether the panel holds something in the details' place** (`draw`'s cases): a package
    job running, or ended and drawn (one that did not publish, or an export that wrote its
    package), or a form an operator may fill. A package place with none of these shows the
    selected workspace's details instead."""
    if place == PACKAGE_JOB:
        return bool(pp.busy(job) or pp.unfinished(job) or (
            pp.published(job) and (job or {}).get("kind") != pp.IMPORT_KIND))
    return place in (IMPORT_FORM, EXPORT_FORM) and bool((access or {}).get("allowed"))


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------
def _event_data(evt: Any) -> Dict[str, Any]:
    raw = getattr(evt, "_data", None)
    return dict(raw) if isinstance(raw, Mapping) else {}


def values_of(fields: Sequence[Any]) -> Dict[str, Any]:
    """The form's components' values, by field (`FIELDS`' order)."""
    return dict(zip(FIELDS, fields, strict=True))


def fresh_values(read: Mapping[str, Any]) -> Dict[str, Any]:
    """A fresh form's values: the import's suggested name (the field empty while it is taken
    here, C.2) and the results box unticked (owner question Q3); the export's default name
    (§B.4) and the source files box unticked."""
    preview = read.get("preview")
    plan = read.get("plan")
    target = ""
    if preview is not None and preview.suggested and not preview.suggested_taken:
        target = preview.suggested
    return {"target": target, "results": False, "sources": False,
            "name": plan.default_name if plan is not None else ""}


def _touched(drawn: Mapping[str, Any], values: Mapping[str, Any],
             touched: Sequence[str]) -> List[str]:
    before = (drawn or {}).get("values") or {}
    changed = [key for key in FIELDS if key in before and values.get(key) != before.get(key)]
    return sorted(set(touched or ()) | set(changed), key=FIELDS.index)


class PackageHost(NamedTuple):
    """What the Datasets page gives the package panel: D8's answer for the session, the view
    switch, the page's data (`datasets_page.read_datasets`, with ``transfer_notice``), the
    keyword arguments of the page's one selection group, the shared place
    (`build_form.BuildView.place`), the workspace selected, the two openers and their lines
    (the page draws them and which panel shows, `datasets_page.column_updates`; the panel
    opens its forms and offers its job from them), New workspace…'s line (its "Show it ›"
    for a package job), and the workspaces table with the function that draws it (the row
    unmarked while the import form or a job holds the place, I.12 item 16) and this tab's
    Training run bar."""

    access: Any
    view: Any
    data: Any
    selection: Dict[str, Any]
    place: Any
    selected: Any
    import_button: Any
    import_note: Any
    export_button: Any
    export_note: Any
    new_note: Any
    both_note: Any
    table: Any
    table_html: Callable[..., str]
    run_bar: Any


class PackageView(NamedTuple):
    """The package panel as the Datasets page shows it: its panel, the workspace a published
    import of this tab went into (`gr.State`: ``{"name", "line", "at"}``, which the page
    selects), the events that draw it from a fresh read (`refresh` on an opening or a view
    chosen, `redraw` otherwise), and the tick's sight and hand-off."""

    panel: Any
    built: Any
    refresh: Dict[str, Any]
    redraw: Dict[str, Any]
    seen: Any
    handoff: Any


def _marked(place: Any) -> bool:
    """Whether the list marks its selected row (E.4, I.12 item 16): not while the import form
    or a package job holds the place; the export form keeps it."""
    return place not in (IMPORT_FORM, PACKAGE_JOB)


def create_package_panel(ctx: Any, host: PackageHost) -> PackageView:
    """Build the package panel inside the Datasets page's row, after the build's panel, wire
    its events and the openers', and return what the page switches (`PackageView`)."""
    # The box's ⓘ: the topic's text under the box's own label (a field's help is titled as
    # its component is labelled).
    ctx.help.field(RESULTS_ID, pp.IMPORT_RESULTS_LABEL, pp.TOPIC_HELP["datasets-import-results"][1])
    mine = gr.State(None)
    # What the reader closed, shared with Models' export aside (review UX-7).
    closed = ctx.package_closed if ctx.package_closed is not None else gr.State(None)
    touched = gr.State([])
    said = gr.State(None)
    drawn = gr.State({})
    read = gr.State({})
    seen = gr.State(None)
    built = gr.State(None)

    with gr.Column(visible=False, elem_classes=["shep-panel", "shep-sized", "shep-ds-details-panel"],
                   elem_id=PANEL_ID) as panel:
        handoff = gr.JSON(value=None, visible=False, elem_id=HANDOFF_ID)
        head = plain_html("", elem_id="shep-ds-pkg-hd")
        with gr.Column(elem_classes=["shep-ds-scroll", "shep-ds-form", "shep-pk-form"],
                       elem_id=BODY_ID):
            lead = plain_html("", elem_id="shep-ds-pkg-lead", js_on_load=ACTS_JS)
            with gr.Column(visible=False, elem_classes=["shep-pk-fields"],
                           elem_id="shep-ds-pkg-import") as import_fields:
                target = gr.Textbox(label=pp.TARGET_LABEL, max_lines=1, elem_id=TARGET_ID,
                                    elem_classes=["shep-w-name"])
                target_note = plain_html("", elem_id=f"{TARGET_ID}-note")
                results = gr.Checkbox(label=pp.IMPORT_RESULTS_LABEL, value=False,
                                      elem_id=RESULTS_ID, elem_classes=["shep-pk-box"])
                results_note = plain_html("", elem_id=f"{RESULTS_ID}-note")
            with gr.Column(visible=False, elem_classes=["shep-pk-fields"],
                           elem_id="shep-ds-pkg-export") as export_fields:
                sources = gr.Checkbox(label=pp.SOURCES_LABEL, value=False, elem_id=SOURCES_ID,
                                      elem_classes=["shep-pk-box"])
                sources_note = plain_html("", elem_id=f"{SOURCES_ID}-note")
                size = plain_html("", elem_id="shep-ds-pkg-size", elem_classes=["shep-pk-group"])
                name = gr.Textbox(label=pp.NAME_LABEL, max_lines=1, elem_id=NAME_ID,
                                  elem_classes=["shep-w-name", "shep-pk-group"])
                name_note = plain_html("", elem_id=f"{NAME_ID}-note")
            rest = plain_html("", elem_id="shep-ds-pkg-rest", js_on_load=ACTS_JS,
                              elem_classes=["shep-pk-group"])
        # The shared action foot (`style.py`'s ``shep-beside``, PLAN's DR-8): Go or Cancel and
        # its words one group, Close, navigation only, a group of its own after it.
        with gr.Row(elem_classes=["shep-panel-ft", "shep-bar"]):
            with gr.Row(elem_classes=["shep-grp"]):
                go = gr.Button(pp.IMPORT_GO, variant="primary", visible=False, interactive=False,
                               elem_id=GO_ID, scale=0)
                cancel = gr.Button(pp.CANCEL_IMPORT, variant="secondary", visible=False,
                                   elem_id=CANCEL_ID, scale=0)
                foot = plain_html("", elem_id=NOTE_ID, elem_classes=["shep-beside"])
            with gr.Row(elem_classes=["shep-grp"]):
                close = gr.Button(pp.CLOSE, variant="secondary", visible=False, elem_id=CLOSE_ID,
                                  scale=0)

    fields = [target, results, sources, name]
    drawn_outputs = [head, lead, import_fields, target, target_note, results, results_note,
                     export_fields, sources, sources_note, size, name, name_note, rest, go, cancel,
                     close, foot, drawn]
    assert len(drawn_outputs) == DRAWN

    def _table(view, data, place_, selected, run_bar):
        """The workspaces table as the place now marks its row (I.12 item 16), drawn in the
        same answer as the place it marks for."""
        if view != bf.VIEW:
            return gr.update()
        return host.table_html(data, run_bar, selected, marked=_marked(place_))

    def _pkg_redraw(view, data, place_, mine_, closed_, touched_, access, said_, drawn_, read_,
                selected, run_bar, target, results, sources, name, request: gr.Request,
                opening=False):
        """The panel drawn from a fresh read of the latest package job and the data slot (an
        opening, a switch to the view, a tick's hand-off, the read after an act), in the
        Datasets selection group; nothing while another view is shown. D8 is asked again for
        this request: a form is never drawn, and no package listed, for a request it refuses.
        An import that published gives way to its workspace (`built`); a job that ended
        unpublished, shown for the first time, fills its form from its record once (and
        reads the package or the workspace again for it)."""
        if view != bf.VIEW:
            return [gr.update()] * (7 + DRAWN)
        decision = operator_access(request)
        access = {"allowed": decision.allowed, "reason": decision.reason}
        job = pp.read_job()
        slot = sv.data_slot()
        build_job = bf.read_job() if place_ == bf.JOB else None
        new_place, published = settle(place_, job, mine_, closed_, opening=opening,
                                      build_job=build_job)
        if new_place in (IMPORT_FORM, EXPORT_FORM) and not decision.allowed:
            new_place = bf.DETAILS
        current = values_of([target, results, sources, name])
        fill = False
        if opening and new_place == IMPORT_FORM:
            read_ = read_import((read_ or {}).get("chosen"))
        elif opening and new_place == EXPORT_FORM:
            read_ = read_export((read_ or {}).get("workspace"), current)
        if new_place == PACKAGE_JOB and pp.unfinished(job) and decision.allowed \
                and (drawn_ or {}).get("job_id") != job.get("job_id"):
            current, fill, touched_ = _ended_values(job), True, list(FIELDS)
            inputs = job.get("inputs") if isinstance(job.get("inputs"), Mapping) else {}
            read_ = (read_import(str(inputs.get("package") or ""), keep=True)
                     if job.get("kind") == pp.IMPORT_KIND
                     else read_export(_workspace_of(job), current))
        done = gr.update()
        if published:
            done = {"name": published, "line": pp.import_done_html(job), "at": time.monotonic_ns(),
                    "models": models_pick(job)}
            closed_ = pp.closing(closed_, pp.shown_key(job))
        # The list's mark follows the place whatever act moved it (Export package, Close):
        # the table is written again when the mark this place takes differs from the drawn one.
        was = (drawn_ or {}).get("marked")
        table = (host.table_html(data, run_bar, selected, marked=_marked(new_place))
                 if opening or was is None or _marked(new_place) != was else gr.update())
        return [new_place, closed_, touched_, sv.signature(job, slot), done, read_, table,
                *draw(view, data, new_place, job, slot, read_, current, touched_, access, said_,
                      selected, fill=fill)]

    def _pkg_opening(view, data, place_, mine_, closed_, touched_, access, said_, drawn_, read_,
                 selected, run_bar, target, results, sources, name, request: gr.Request):
        return _pkg_redraw(view, data, place_, mine_, closed_, touched_, access, said_, drawn_,
                       read_, selected, run_bar, target, results, sources, name, request,
                       opening=True)

    redraw_inputs = [host.view, host.data, host.place, mine, closed, touched, host.access, said,
                     drawn, read, host.selected, host.run_bar, *fields]
    redraw_outputs = [host.place, closed, touched, seen, built, read, host.table, *drawn_outputs]
    refresh = {"fn": _pkg_opening, "inputs": redraw_inputs, "outputs": redraw_outputs,
               "show_progress": "hidden", **host.selection}
    redraw = {"fn": _pkg_redraw, "inputs": redraw_inputs, "outputs": redraw_outputs,
              "show_progress": "hidden", **host.selection}

    def _on_import_open(view, data, access_, selected, run_bar, request: gr.Request):
        """**Import package…** (D8 first): the import form in the details' place, the transfer
        folder read now (its packages, the one complete package chosen when it is the only
        one, and its preview), a fresh form, nothing touched. Starts nothing."""
        decision = operator_access(request)
        if not decision.allowed:
            return [gr.update()] * (5 + DRAWN)
        read_ = read_import(None)
        values = fresh_values(read_)
        return [IMPORT_FORM, [], None, read_, _table(view, data, IMPORT_FORM, selected, run_bar),
                *draw(view, data, IMPORT_FORM, pp.read_job(), sv.data_slot(), read_, values, [],
                      access_, None, selected, fill=True)]

    def _on_export_open(view, data, access_, selected, run_bar, request: gr.Request):
        """**Export…** (D8 first): the export form for the selected workspace in the details'
        place (its row stays marked), its plan read now and the service's default name, a
        fresh form, nothing touched. Starts nothing."""
        decision = operator_access(request)
        if not decision.allowed:
            return [gr.update()] * (5 + DRAWN)
        read_ = read_export(selected, {})
        values = fresh_values(read_)
        return [EXPORT_FORM, [], None, read_, _table(view, data, EXPORT_FORM, selected, run_bar),
                *draw(view, data, EXPORT_FORM, pp.read_job(), sv.data_slot(), read_, values, [],
                      access_, None, selected, fill=True)]

    open_outputs = [host.place, touched, said, read, host.table, *drawn_outputs]
    open_inputs = [host.view, host.data, host.access, host.selected, host.run_bar]
    host.import_button.click(_on_import_open, inputs=open_inputs, outputs=open_outputs,
                             show_progress="hidden", **host.selection) \
        .then(**ctx.chip_refresh)
    host.export_button.click(_on_export_open, inputs=open_inputs, outputs=open_outputs,
                             show_progress="hidden", **host.selection) \
        .then(**ctx.chip_refresh)

    def _on_pkg_act(view, data, place_, access_, read_, selected, evt: gr.EventData,
                request: gr.Request):
        """**A package row chosen, Look again or Choose another** in the import form (D8 first:
        each reads the transfer folder): the package chosen (its preview read) and a fresh
        form for it; Look again reads the folder and the chosen package again; Choose
        another brings every package back, none chosen."""
        decision = operator_access(request)
        found = _event_data(evt)
        nothing = [gr.update()] * (3 + DRAWN)
        refilled = place_ == PACKAGE_JOB and found.get("act") == "look"
        if not decision.allowed or not (place_ == IMPORT_FORM or refilled):
            return nothing
        job = pp.read_job()
        chosen = (read_ or {}).get("chosen")
        if refilled:
            inputs = (job or {}).get("inputs")
            chosen = str(inputs.get("package") or "") if isinstance(inputs, Mapping) else None
        elif found.get("key") is not None:
            if str(found["key"]) == chosen:
                return nothing
            chosen = str(found["key"])
        elif found.get("act") == "another":
            chosen = None
        elif found.get("act") != "look":
            return nothing
        fresh = read_import(chosen, keep=refilled)
        if found.get("act") == "another":
            fresh["chosen"], fresh["preview"] = None, None
        values = fresh_values(fresh) if not refilled else _ended_values(job or {})
        return [[], None, fresh,
                *draw(view, data, place_, job, sv.data_slot(), fresh, values,
                      list(FIELDS) if refilled else [], access_, None, selected, fill=True)]

    act_outputs = [touched, said, read, *drawn_outputs]
    for html in (lead, rest):
        html.click(_on_pkg_act, inputs=[host.view, host.data, host.place, host.access, read,
                                    host.selected],
                   outputs=act_outputs, show_progress="hidden", **host.selection)

    def _on_pkg_field(view, data, place_, touched_, drawn_, access_, read_, selected, target,
                  results, sources, name, request: gr.Request):
        """**A field changed** (D8 first): it is touched, and the notes, the primary and the
        line beside it are drawn again from the service's one check (`check_import`,
        `check_export`) on what was read. Reads no folder; starts nothing."""
        decision = operator_access(request)
        if not decision.allowed or place_ not in (*PLACES,):
            return [gr.update()] * (2 + DRAWN)
        current = values_of([target, results, sources, name])
        touched_ = _touched(drawn_, current, touched_)
        return [touched_, None, *draw(view, data, place_, pp.read_job(), sv.data_slot(), read_,
                                      current, touched_, access_, None, selected, fill=False)]

    field_inputs = [host.view, host.data, host.place, touched, drawn, host.access, read,
                    host.selected, *fields]
    for field in fields:
        field.input(_on_pkg_field, inputs=field_inputs, outputs=[touched, said, *drawn_outputs],
                    show_progress="hidden", trigger_mode="always_last", **host.selection)

    def _on_pkg_go(drawn_, target, results, sources, name, request: gr.Request):
        """**Import package** / **Export package** (and Import again, Export again; D8 first):
        the form exactly as the screen holds it, by listed names only (`import_form`,
        `export_form`), to `packages.start_import` or `start_export`, which check it again.
        Started, this tab owns the job (``mine``) and the place shows it; refused, the
        service's words beside the button."""
        decision = operator_access(request)
        if not decision.allowed:
            return [gr.update(), gr.update(), gr.update(),
                    {"kind": "error", "words": decision.refusal}]
        drawn_ = drawn_ or {}
        if not drawn_.get("go"):
            return [gr.update(), gr.update(), gr.update(), None]
        current = values_of([target, results, sources, name])
        if drawn_.get("kind") == IMPORT_FORM:
            result = packages.start_import(import_form(drawn_, current))
        else:
            result = packages.start_export(export_form(drawn_, current))
        if not result.get("success"):
            words = server_words(result.get("error") or "Nothing was started.", path_roots())
            return [gr.update(), gr.update(), list(FIELDS), {"kind": "error", "words": words}]
        return [PACKAGE_JOB, result.get("job_id"), [], None]

    go.click(_on_pkg_go, inputs=[drawn, *fields], outputs=[host.place, mine, touched, said],
             show_progress="minimal", show_progress_on=[],
             concurrency_id=sv.ACT_CONCURRENCY, concurrency_limit=1) \
        .then(**redraw).then(**ctx.chip_refresh)

    def _pkg_cancelling(drawn_):
        """Cancel pressed: dimmed at once while the stop runs (reads nothing)."""
        return gr.update(interactive=False)

    def _on_pkg_cancel(drawn_, request: gr.Request):
        """**Cancel import** / **Cancel export** (D8 first): exactly the job the screen drew
        (`Drawn.job_id`, A08), never whatever runs now (`TrainingManager.cancel_job`);
        refused, the runner's words beside it."""
        decision = operator_access(request)
        if not decision.allowed:
            return {"kind": "error", "words": decision.refusal}
        job_id = (drawn_ or {}).get("job_id")
        if not job_id:
            return None
        result = training_manager.cancel_job(job_id)
        if result.get("success"):
            return None
        return {"kind": "error", "words": server_words(result.get("error") or "Nothing was "
                                                       "cancelled.", path_roots())}

    cancel.click(_pkg_cancelling, inputs=[drawn], outputs=[cancel], show_progress="hidden",
                 queue=False) \
        .then(_on_pkg_cancel, inputs=[drawn], outputs=[said], show_progress="minimal",
              show_progress_on=[], concurrency_id=sv.ACT_CONCURRENCY, concurrency_limit=1) \
        .then(**redraw).then(**ctx.chip_refresh)

    def _on_pkg_close(drawn_, closed_, request: gr.Request):
        """**Close**: the selected workspace's details again; a job's outcome drawn is closed
        for this tab (an opening does not bring it back), the other jobs' Close kept
        (`package_panel.closing`, review RC-N1). Navigation only: D8 is asked, and a read-only
        viewer may close a job's outcome too."""
        operator_access(request)
        return [bf.DETAILS, pp.closing(closed_, (drawn_ or {}).get("shown")), None]

    close.click(None, js=CLOSE_FROM_JS, queue=False) \
        .then(_on_pkg_close, inputs=[drawn, closed], outputs=[host.place, closed, said],
              show_progress="hidden", **host.selection).then(**redraw) \
        .then(None, js=CLOSE_TO_JS, queue=False)

    def _on_pkg_show(place_, evt: gr.EventData, request: gr.Request):
        """**Show it ›** beside a dimmed opener while a data job runs: a package job in the
        details' place again (``show-package``), or the build (``show``). Navigation only."""
        operator_access(request)
        act = _event_data(evt).get("act")
        if act == "show-package":
            return PACKAGE_JOB
        if act == "show":
            return bf.JOB
        return gr.update()

    for note in (host.new_note, host.both_note, host.export_note):
        note.click(_on_pkg_show, inputs=[host.place], outputs=[host.place], show_progress="hidden",
                   **host.selection).then(**redraw)
    handoff.change(**redraw)
    return PackageView(panel=panel, built=built, refresh=refresh, redraw=redraw, seen=seen,
                       handoff=handoff)


def watch_poll(base: Callable[..., List[Any]]) -> Callable[..., List[Any]]:
    """**The page's one tick, with the package jobs' watch added** (SPEC F.4: one listener, one
    request a tick): `base` is `sources_view.data_job_poll`'s (Sources' downloads,
    Workspaces' builds), whose sights and hand-offs come first; then, while Workspaces is
    shown, who holds the data slot (memory only) and, while a job holds it or held it at the
    last tick, the latest package job of either kind (`package_panel.read_job`): a change
    from what the last tick saw (`sources_view.signature`) is handed to the panel's one
    redraw. Nothing for another view or page."""

    def _poll(location: Any, shown: Any, *seens: Any) -> List[Any]:
        *own, seen = seens
        out = list(base(location, shown, *own)) + [gr.update(), gr.update()]
        if location != sv.PAGE or shown != bf.VIEW:
            return out
        seen = seen or {}
        slot = sv.data_slot()
        if slot is None and not seen.get("busy"):
            return out
        now = sv.signature(pp.read_job(), slot)
        if now == {key: seen.get(key) for key in now}:
            return out
        out[-2:] = [now, {"at": time.monotonic_ns()}]
        return out
    return _poll


#: A package row chosen (a click, Enter or Space on a row), and the link-styled buttons of the
#: lead and what follows the fields (Look again, Choose another), become the HTML's click
#: event: ``{"key"}`` or ``{"act"}``. **The focus stays where the act was** (review UX-8: the
#: answer draws the list again, and the focus fell to the page's body, the next Tab starting
#: from the top): once the answer is drawn, the chosen row, or the link acted on (Look
#: again), or else the list's first row takes it, unless the reader moved it meanwhile. Waits
#: for the drawing, never a fixed time, and gives up after five seconds.
ACTS_JS = r"""
var wanted = null;
var keep = function (found) { wanted = found; wanted.at = Date.now(); };
var settle = function () {
  if (!wanted) { return; }
  if (Date.now() - wanted.at > 5000) { wanted = null; return; }
  var active = document.activeElement;
  if (active && active !== document.body && active.isConnected && active.getClientRects().length) {
    return;
  }
  var target = null;
  if (wanted.key) {
    target = Array.prototype.find.call(element.querySelectorAll('tr[data-key]'),
      function (r) { return r.getAttribute('data-key') === wanted.key; }) || null;
  }
  if (!target && wanted.act) {
    target = element.querySelector('button[data-act="' + wanted.act + '"]');
  }
  if (!target) { target = element.querySelector('tr[data-key]'); }
  if (!target || !target.getClientRects().length) { return; }
  wanted = null;
  target.focus({preventScroll: true});
};
new MutationObserver(settle).observe(element, {childList: true, subtree: true});
element.addEventListener('click', function (e) {
  var b = e.target.closest ? e.target.closest('button[data-act]') : null;
  if (b) {
    if (!b.disabled) {
      keep({act: b.getAttribute('data-act')});
      trigger('click', {act: b.getAttribute('data-act')});
    }
    return;
  }
  if (e.target.closest && e.target.closest('button, a, summary, details')) { return; }
  var row = e.target.closest ? e.target.closest('tr[data-key]') : null;
  if (row) {
    keep({key: row.getAttribute('data-key')});
    trigger('click', {key: row.getAttribute('data-key')});
  }
});
element.addEventListener('keydown', function (e) {
  var row = e.target.closest ? e.target.closest('tr[data-key]') : null;
  if (row && e.target === row && (e.key === 'Enter' || e.key === ' ')) {
    e.preventDefault(); keep({key: row.getAttribute('data-key')});
    trigger('click', {key: row.getAttribute('data-key')});
  }
});
"""

#: **Close gives the focus back to what opened the place** (review UX-8: it fell to the page's
#: body): the opener the panel's header names (``data-opener``: Import package… or Export…),
#: noted as Close is pressed (`CLOSE_FROM_JS`), once the details are drawn again; a dimmed
#: opener cannot take it (a job still holds the data slot), so its line's "Show it ›" does, else
#: the list's selected row. The details come back in the page's next drawing of the place
#: (`datasets_page.column_updates`, after this chain's redraw): the focus waits for the panel
#: to leave, a frame at a time, never a fixed time, and gives up after five seconds.
CLOSE_FROM_JS = """() => {
  var hd = document.querySelector('#shep-ds-pkg-hd [data-opener]');
  window.shepPkgOpener = hd ? hd.getAttribute('data-opener') : null;
}"""
CLOSE_TO_JS = """() => {
  var id = window.shepPkgOpener; window.shepPkgOpener = null;
  var from = Date.now();
  var go = function () {
    var panel = document.getElementById('shep-ds-pkg-panel');
    if (panel && panel.getClientRects().length && Date.now() - from < 5000) {
      requestAnimationFrame(go); return;
    }
    var b = id ? document.getElementById(id) : null;
    var target = (b && !b.disabled && b.getClientRects().length) ? b : null;
    if (!target) {
      target = Array.prototype.find.call(document.querySelectorAll(
        '#shep-ds-ws-main [data-act="show-package"], #shep-ds-ws-side [data-act="show-package"]'),
        function (x) { return x.getClientRects().length > 0; })
        || document.querySelector('#shep-ds-table tr.shep-on') || null;
    }
    if (target) { target.focus({preventScroll: true}); }
  };
  requestAnimationFrame(function () { requestAnimationFrame(go); });
}"""


_PAGE = "#" + page_elem_id("datasets")

#: The package panel's style sheet (`datasets_page.PAGE_CSS` appends it): the mockups'
#: proposed sheet (`docs/working/packages/mockups/src/mockup.css`), the Datasets part that is
#: not the shared sheet's (`style.SHELL_CSS`' ``.shep-pk-*``). Tokens only, no new colour.
PAGE_CSS = f"""
/* While the import form or a package job holds the details' place, no row is marked as the one
   beside its details (the build's rule, keyed on what the place holds, `data-pkg`); the export
   form keeps its row marked (SPEC E.4, I.12 item 16). The row's `aria-current` goes with the
   mark (`datasets_page.table_html`'s `marked`). */
{_PAGE} .shep-datasets:has(#shep-ds-pkg-hd [data-pkg="import"], #shep-ds-pkg-hd [data-pkg="job"]) #shep-ds-table tr.shep-on td {{ background: transparent; }}
{_PAGE} .shep-datasets:has(#shep-ds-pkg-hd [data-pkg="import"], #shep-ds-pkg-hd [data-pkg="job"]) #shep-ds-table tr.shep-on td:first-child {{ box-shadow: none; }}
/* The panel's form: a column of blocks on the panel's one content edge; each group of fields a
   column of its own (the import's, the export's), its notes close under its control. */
{_PAGE} .shep-ds-form.shep-pk-form {{ gap: var(--shep-space-2) !important; }}
{_PAGE} .shep-pk-fields {{ gap: var(--shep-space-2) !important; }}
{_PAGE} .shep-pk-fields > * {{ flex: none !important; }}
{_PAGE} .shep-pk-fields .block {{ margin-inline: 0 !important; }}
{_PAGE} .shep-pk-fields .block.padded {{ padding-inline: 0 !important; padding-block: 0 !important; }}
{_PAGE} .shep-pk-fields .block.shep-w-name {{ max-width: 20rem; }}
{_PAGE} .shep-pk-fields .block.shep-html{SAYS_NOTHING} {{ display: none !important; }}
{_PAGE} .shep-pk-form .shep-reason {{ margin: 0; }}
{_PAGE} .shep-pk-form .shep-ds-gt {{ margin-top: var(--shep-space-3); }}
{_PAGE} .shep-pk-form .shep-pk-sub, {_PAGE} #shep-ds-pkg-note .shep-pk-sub {{
  display: block; font-size: var(--shep-key-size); color: var(--shep-text-2);
  line-height: var(--shep-lh-prose); max-width: var(--shep-measure);
}}
{_PAGE} .shep-pk-form .shep-kv.shep-pk-kv + .shep-kv.shep-pk-kv {{ margin-top: var(--shep-space-3); }}
{_PAGE} .shep-pk-form .shep-pk-lead {{ margin-top: var(--shep-space-2); }}
{_PAGE} .shep-pk-form :is(.shep-nb, .shep-pk) + :is(.shep-kv, .shep-pk-listhd) {{ margin-top: var(--shep-space-3); }}
/* The packages: a title with Look again (or Choose another) at its row's end, then the
   single-select table (the workspaces table's row pattern), on the form's one content edge. Its
   columns keep no floor of their own (LR3c): the shared frame (`FIT`) drops Size first and the
   name and Holds wrap; where they still do not fit (320 CSS px) the table scrolls sideways in its
   frame with its rows' names pinned. */
.shep-pk-listhd {{ display: flex; align-items: baseline; justify-content: space-between; gap: var(--shep-space-3); }}
.shep-pk-listhd > h3 {{ margin: 0; }}
{_PAGE} .shep-pk-form .shep-tbl-wrap {{ margin: var(--shep-space-2) 0 0; }}
.shep-pk-tbl td {{ padding-top: 7px; padding-bottom: 7px; vertical-align: top; }}
.shep-pk-tbl th .shep-i {{ margin-left: 4px; }}
.shep-pk-tbl tr[data-key] {{ cursor: pointer; }}
.shep-pk-empty > p + p, .shep-pk-empty > .shep-reason + p, .shep-pk-empty > p + .shep-reason {{ margin-top: var(--shep-space-para); }}
/* The record's "Details ›" closes its Exported (UTC) value's line; its rows open under it. */
.shep-pk-exported .shep-more {{ display: inline; }}
.shep-pk-exported .shep-more > summary {{ display: inline-block; }}
.shep-pk-exported .shep-more[open] {{ display: block; margin-top: var(--shep-space-1); }}
/* A box keeps the focus token's ring while ticked too (the theme's focus border gives way to the
   ticked one's). */
.shep-pk-box input[type="checkbox"]:focus-visible {{ outline: 2px solid var(--shep-focus-ring); outline-offset: 2px; }}
/* A run's words, then its state's mark, each a unit: the mark moves to the next line whole. */
.shep-pk-run {{ display: flex; flex-wrap: wrap; column-gap: var(--shep-space-1); }}
/* The test results the import would add (the owner's D1): each model's group, its tests under
   it, a group apart from the next. */
.shep-pk-res + .shep-pk-res {{ margin-top: var(--shep-space-1); }}
"""


__all__ = [
    "ACTS_JS", "CANCEL_ID", "CLOSE_ID", "DRAWN", "Drawn", "EXPORT_FORM", "EXPORT_ID",
    "EXPORT_NOTE_ID", "GO_ID", "HANDOFF_ID", "IMPORT_FORM", "IMPORT_ID", "IMPORT_NOTE_ID",
    "NAME_ID", "PACKAGE_JOB", "PAGE_CSS", "PANEL_ID", "PLACES", "PackageHost", "PackageView",
    "RESULTS_ID", "RESULTS_KEY", "RESULTS_SHOWN", "RUN_WORDS", "SOURCES_ID", "TABLE_ID",
    "TARGET_ID", "VERSIONS_KEY", "carried_html", "copy_words", "costs_html",
    "create_package_panel", "draw", "empty_html", "export_form", "export_state", "exported_html",
    "fresh_values", "holds_words", "import_form", "import_need", "import_state", "list_html",
    "models_pick", "not_complete_html", "read_export", "read_import", "results_box",
    "results_named_html", "settle", "sources_words", "table_html", "taken_words",
    "target_note_html", "transfer_notice", "watch_poll",
]
