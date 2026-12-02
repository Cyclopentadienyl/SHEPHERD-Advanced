#!/usr/bin/env python3
"""
The package mockups (GUI lane P5, before it is built): static pages of the real shell
=====================================================================================
Each state is one static HTML file: the running service's own body (header, chips,
page tabs, footer, and the page as it drew it, captured by ``capture.cjs`` from five
base views: Datasets › Workspaces as an operator and as a read-only viewer, Models'
list, By family and the Results segment), with the parts the package round adds
replaced by the state's: Gradio's own style sheets (captured), and the dashboard's
head as the code builds it (``src.webui.app.dashboard_head()``: HELP_CSS, SHELL_CSS,
every page's PAGE_CSS and the shell's scripts, so the layout pass, the fit, the
scroll cue and the help bubble run on the static page as in the app).

What is new is ``mockup.css`` (the proposed additions to `datasets_page.PAGE_CSS`
and `models_page.PAGE_CSS`, tokens only, no new hex) and the HTML below, written
with the real renderers (`renderers.status_mark`, `notice_block`, `summary_list`,
`fingerprint_value`, `phrase_line`, `need_words`, `job_state_html`, `run_words`,
`name_pieces_html`; `datasets_page.details_html`; `results_segment.protocol_table_html`)
and Gradio's widget markup as the running pages draw it. Words come from the code
where it has them (`renderers.REASONS`, `server_settings` notices,
`data_locations.OWN_DISK`, `build_form.NAME_NOTE`); the
words the code does not have yet are SPEC E.12 and I.6.6's, kept in `W` below and
marked there as proposals.

Usage (the repository's Python; `data` is the world `seed_world.py` wrote):
    python build.py <capture dir> <out dir> <data dir>
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]  # docs/working/packages/mockups/src/
sys.path.insert(0, str(REPO))

from src.config.server_settings import (  # noqa: E402
    TRANSFER_DIR_MISSING_NOTICE, TRANSFER_DIR_NOTICE)
from src.utils.file_modes import size_words  # noqa: E402
from src.webui.app import dashboard_head  # noqa: E402
from src.webui.components import build_form as bf  # noqa: E402
from src.webui.components import data_locations as dl  # noqa: E402
from src.webui.components import renderers as r  # noqa: E402
from src.webui.components.help import help_button  # noqa: E402
from src.webui.components.workspaces import notice_view  # noqa: E402

e = r.e
HERE = Path(__file__).resolve().parent
GB, MB = 10 ** 9, 10 ** 6

# =============================================================================
# Words. From the code where it has them; the rest SPEC E.12 and I.6.6's words
# (`package_panel.py`'s constants as proposed), each a proposal until P5 pins it.
# =============================================================================
OWN_DISK = dl.OWN_DISK                    # data_locations, lane P4
NAME_NOTE = bf.NAME_NOTE                  # the build's name note, E.2 and E.5 reuse it
W = {  # SPEC E.12 and I.6.6 (proposals: no constant in the code yet)
    "IMPORT": "Import package…", "EXPORT": "Export…", "EXPORT_MODEL": "Export with its workspace…",
    "IMPORT_TITLE": "Import package", "EXPORT_TITLE": "Export workspace",
    "EXPORT_MODEL_TITLE": "Export with its workspace", "IMPORT_JOB_TITLE": "Package import",
    "EXPORT_JOB_TITLE": "Package export", "IMPORT_GO": "Import package",
    "EXPORT_GO": "Export package", "IMPORT_AGAIN": "Import again", "EXPORT_AGAIN": "Export again",
    "CANCEL_IMPORT": "Cancel import", "CANCEL_EXPORT": "Cancel export", "CLOSE": "Close",
    "LOOK_AGAIN": "Look again", "SOURCES_LABEL": "Include the source files",
    "NAME_LABEL": "Package name", "TARGET_LABEL": "Workspace name", "ADDS_HERE": "What it adds here",
    "EJECT": "Eject the drive on the server's desktop before unplugging it.",
    "ANCESTORS_LABEL": "Include the runs it was trained from",
    "RESULTS_LABEL": "Include its test results and test data",
    "IMPORT_RESULTS_LABEL": "Add its test results and test data",
    "ANCESTORS_LEFT_OUT": "Left out: the other server cannot fine-tune, continue or branch from them.",
    "BEST_WEIGHTS_LEFT_OUT": "Continue of this model will be refused there: its best weights are in {run}.",
    "RESULTS_DUTY": ("Its test data may hold patient-level cases. Keeping it safe is the hospital's "
                     "and your responsibility."),
    "RESULTS_DUTY_HERE": ("Its test data may hold patient-level cases. Keeping it safe here is the "
                          "hospital's and your responsibility."),
    "RESULTS_OFF": "They stay on this server.",
    "RESULTS_LEFT_OUT": "Left out: the model is imported without them.",
    "NOT_HERE": "Not on this server", "MEASURED_ELSEWHERE": "Measured on another server",
}
STATE_WORDS = {"complete": ("ok", "Complete"), "incomplete": ("error", "Incomplete"),
               "unreadable": ("error", "Not readable"), "newer": ("error", "Newer format")}
IMPORT_NOTE = "Every file is checked again on this server before anything is added."
EXPORT_NOTE = "Each file is copied, read back and checked. No evaluation data or patient data goes in."
MODEL_NOTE = "A model always travels with the workspace it was trained on."
IMPORT_RUNNING = ("It runs on the server: leaving or refreshing this page does not stop it. Keep the "
                  "drive plugged in until it ends.")
EXPORT_RUNNING = ("It runs on the server: leaving or refreshing this page does not stop it. The "
                  "package appears in the folder only once it is whole.")

# The helps this round adds (E.10 and I.6.2, each within `help.TEXT_BUDGET` per I.6.2); the
# one bubble reads them by id (`help.py`).
HELPS = {
    "datasets-package": ("Package",
                         "A folder the server writes or reads to move a workspace, its models and source files.\n"
                         "- Every file is checked again on the server that imports it.\n"
                         "- Test results and test data go only when ticked on Models.\n"
                         "- Eject the drive on the server's desktop before unplugging it.\n"
                         "Ref: shepherd-package/1, SHEPHERD_TRANSFER_DIR"),
    "datasets-package-state": ("State",
                               "Whether the package in the folder is whole, judged without opening its files.\n"
                               "Complete: every file it lists is there, at its size.\n"
                               "Incomplete: a file is missing or short. Copy the package again.\n"
                               "Not readable: its record or one of its files cannot be taken.\n"
                               "Newer format: made by a newer version of SHEPHERD."),
    "models-export-ancestors": ("Runs it was trained from",
                                "Unticked, the runs it was trained from stay here, and show grey there.\n"
                                "- The other server cannot fine-tune, continue or branch from a run left out.\n"
                                "- Continue of this model is refused there if its best weights are in one.\n"
                                "- Ticked, each of those runs travels whole, and the package is larger."),
    "models-export-results": ("Test results and test data",
                              "Ticked, test data that may hold patient-level cases leaves this server.\n"
                              "- Once exported, keeping it safe is the hospital's and your responsibility.\n"
                              "- Its test results go with it, with the rank of each case.\n"
                              "- Its reports also name the folders on this server where they were measured.\n"
                              "- Without a results registry there, the rest is imported without them.\n"
                              "Ref: SHEPHERD_REGISTRY"),
    "datasets-import-results": ("Test results and test data",
                                "Ticked, its test results and test data are added to the results registry here.\n"
                                "- Its test data may hold patient-level cases.\n"
                                "- Keeping it safe here is the hospital's and your responsibility.\n"
                                "- Unticked, the model is imported without them and they stay on the drive.\n"
                                "Ref: SHEPHERD_REGISTRY"),
    "models-not-here": ("Not on this server",
                        "A run this model was trained from, recorded by the package it came in.\n"
                        "- Its files are not on this server, so it cannot be chosen or loaded.\n"
                        "- Its link to the run under it is checked against that run's own file.\n"
                        "- Runs the package did not carry are as the exporting server recorded them."),
}


def help_texts() -> str:
    return "".join(f'<span id="shep-help-text-{k}" hidden>{e(t)}</span>' for k, (_, t) in HELPS.items())


def hbtn(key: str, field: bool = False) -> str:
    out = help_button(key, HELPS[key][0])
    return out.replace('class="shep-i"', 'class="shep-i shep-i-field"') if field else out


# =============================================================================
# Gradio's widgets, as the running pages draw them (the Datasets mockups' helpers)
# =============================================================================
BTN = '<button class="{size} {kind} {extra} svelte-xzq5jh"{attrs} style="flex-grow: 0; width: fit-content;"> {label}</button>'
LOCK = "🔒 "


def btn(label: str, kind: str = "secondary", *, eid: str = "", disabled: bool = False,
        size: str = "lg", extra: str = "", lock: bool = False) -> str:
    attrs = (f' id="{e(eid)}"' if eid else "") + (" disabled" if disabled else "")
    return BTN.format(size=size, kind=kind, extra=extra, attrs=attrs,
                      label=(LOCK if lock else "") + e(label))


def block(content: str, eid: str = "", classes: str = "") -> str:
    """A gr.HTML block (`shell.plain_html`)."""
    idattr = f'id="{e(eid)}" ' if eid else ""
    return (f'<div {idattr}class="block shep-html {classes} svelte-1plpy97 hide-container auto-margin" '
            f'dir="ltr" style="border-style: solid; overflow: visible; min-width: min(0px, 100%);">'
            f'<div class="html-container svelte-1jts93g"><div class="shep-html svelte-26mp0t">{content}'
            f"</div></div></div>")


def row(inner: str, classes: str = "", eid: str = "") -> str:
    idattr = f' id="{e(eid)}"' if eid else ""
    return f'<div{idattr} class="row {classes} svelte-7xavid unequal-height">{inner}</div>'


def column(inner: str, classes: str = "", eid: str = "", attrs: str = "") -> str:
    return (f'<div id="{e(eid)}" class="column {classes} svelte-siq5d6"{attrs} '
            f'style="flex-grow: 1; min-width: min(320px, 100%);">{inner}</div>')


def textbox(eid: str, label: str, value: str = "", *, info: str = "", width: str = "shep-w-name",
            disabled: bool = False, invalid: bool = False) -> str:
    dis = " disabled" if disabled else ""
    bad = ' aria-invalid="true"' if invalid else ""
    return (f'<div id="{e(eid)}" class="block {width} svelte-1plpy97 padded auto-margin" dir="ltr" '
            f'style="border-style: solid; overflow: hidden; min-width: min(160px, 100%);">'
            f'<label class="svelte-1hguek3 container show_textbox_border" for="shep-in-{e(eid)}">'
            f'<span data-testid="block-info" dir="ltr" class="svelte-jdcl7l" id="shep-lbl-{e(eid)}">'
            f'{e(label)}</span><div class="input-container svelte-1hguek3">'
            f'<input data-testid="textbox" type="text" class="scroll-hide svelte-1hguek3" dir="ltr" '
            f'value="{e(value)}" id="shep-in-{e(eid)}"{dis}{bad}></div></label></div>'
            + (block(info, classes="shep-ds-words") if info else ""))


def checkbox(eid: str, label: str, checked: bool, *, help_key: str = "", disabled: bool = False) -> str:
    """A gr.Checkbox (Gradio 6.30's markup, as Diagnosis draws Explanations): its label, the
    ⓘ beside it, the box; its notes are blocks of their own under it, as the build's are."""
    hb = hbtn(help_key, field=True) if help_key else ""
    return (f'<div id="{e(eid)}" class="block shep-pk-box svelte-1plpy97 padded auto-margin" dir="ltr" '
            f'style="border-style: solid; overflow: auto; min-width: min(0px, 100%);">'
            f'<label class="checkbox-container svelte-1q8xtp9" for="shep-in-{e(eid)}"> '
            f'<span class="label-text svelte-1q8xtp9" id="shep-lbl-{e(eid)}">{e(label)}</span>{hb}'
            f'<input type="checkbox" data-testid="checkbox" class="svelte-1q8xtp9" '
            f'aria-labelledby="shep-lbl-{e(eid)}" id="shep-in-{e(eid)}"'
            f'{" checked" if checked else ""}{" disabled" if disabled else ""}></label></div>')


def _element(h: str, start: int) -> int:
    """The end of the element whose start tag begins at `start`."""
    tag = re.match(r"<(\w+)", h[start:]).group(1)
    depth = 0
    for m in re.finditer(r"<(/?)(\w+)\b[^>]*?(/?)>", h[start:]):
        if m.group(2) != tag:
            continue
        if m.group(1):
            depth -= 1
        elif not m.group(3) and tag not in ("input", "br", "img"):
            depth += 1
        if depth == 0:
            return start + m.end()
    raise ValueError("unclosed element")


def _formed(body: str) -> str:
    """A form's content as Gradio draws it: each widget a block of its own, the words between
    them gr.HTML blocks (the Datasets mockups' rule)."""
    out, pos = [], 0
    for m in re.finditer(r'<(?:div|fieldset) id="shep-(?:ds|mp)-[\w-]+" class="block (?!shep-html)|'
                         r'<div class="block shep-html shep-ds-words', body):
        start = m.start()
        if start < pos:
            continue
        if body[pos:start].strip():
            out.append(block(body[pos:start], classes="shep-ds-words"))
        end = _element(body, start)
        out.append(body[start:end])
        pos = end
    if body[pos:].strip():
        out.append(block(body[pos:], classes="shep-ds-words"))
    return "".join(out)


def _span(h: str, needle: str, back: str = "<") -> tuple:
    """The start and end of the element around `needle` (its start tag found backwards)."""
    i = h.find(needle)
    if i < 0:
        raise ValueError(f"not in the capture: {needle}")
    s = h.rfind(back, 0, i + len(back))
    return s, _element(h, s)


def replace_outer(h: str, needle: str, html: str, back: str = "<") -> str:
    s, end = _span(h, needle, back)
    return h[:s] + html + h[end:]


def replace_inner(h: str, eid: str, inner: str) -> str:
    s, end = _span(h, f'id="{eid}"')
    open_end = h.index(">", s) + 1
    tag = re.match(r"<(\w+)", h[s:]).group(1)
    return h[:open_end] + inner + f"</{tag}>" + h[end:]


def empty_by_id(h: str, eid: str) -> str:
    i = h.find(f'id="{eid}"')
    if i < 0:
        return h
    return replace_inner(h, eid, "")


def html_block_inner(content: str) -> str:
    return f'<div class="html-container svelte-1jts93g"><div class="shep-html svelte-26mp0t">{content}</div></div>'


# =============================================================================
# Shared pieces
# =============================================================================
def ok(w: str) -> str:
    return r.status_mark("ok", w)


def grey(w: str) -> str:
    return r.status_mark("neutral", w)


def warn(w: str) -> str:
    return r.status_mark("warn", w)


def err(w: str) -> str:
    return r.status_mark("error", w)


def line(kind: str, words: str, after: str = "") -> str:
    return r.marked_line(kind, words, after=after)


def need(words: str) -> str:
    return r.marked_line("neutral", r.need_words(words))


def sub(words: str) -> str:
    return f'<p class="shep-ds-sub2">{e(words)}</p>'


def link(words: str, eid: str = "") -> str:
    idattr = f' id="{e(eid)}"' if eid else ""
    return f'<button type="button" class="shep-link"{idattr}>{e(words)}</button>'


def kv(rows) -> str:
    """A summary list of the form, a gr.HTML block of its own (so a group starts with it)."""
    return block(r.summary_list(rows, classes="shep-pk-kv"), classes="shep-ds-words shep-pk-kvb")


def more(rows, *, open_: bool = False, label: str = "Details ›") -> str:
    return (f'<details class="shep-more shep-pk-more"{" open" if open_ else ""}><summary>{e(label)}'
            f"</summary>{r.summary_list(rows)}</details>")


def head(title: str, side: str, help_key: str = "datasets-package") -> str:
    hb = hbtn(help_key) if help_key else ""
    return (f'<div class="shep-panel-hd"><h2>{e(title)}{hb}</h2>'
            f'<span class="shep-panel-right">{e(side)}</span></div>')


def bar(done: int, total: int) -> str:
    share = max(0.0, min(100.0, 100.0 * done / total))
    return (f'<span class="shep-ds-prog" role="presentation"><span style="width: {share:.1f}%">'
            f"</span></span>")


def stages(names, done: int, *, current: str = "running", progress: str = "") -> str:
    """A job's stages as the build draws them (`build_form.stages_html`'s markup; E.3 moves it
    to `renderers.stage_list_html`): each done ●, the current one's mark, the rest plain on
    the marks' word edge; under the current one its bytes and their bar."""
    items = []
    for i, words in enumerate(names):
        if i < done:
            mark = r.status_mark("ok", words)
        elif i == done:
            mark = r.status_mark(current, words) + (progress if progress else "")
        else:
            mark = f'<span class="shep-ds-wait">{e(words)}</span>'
        items.append(f"<li>{mark}</li>")
    return f'<ol class="shep-ds-stages shep-pk-stages" aria-label="Stages">{"".join(items)}</ol>'


def progress(done: int, total: int) -> str:
    return (f'<div class="shep-pk-prog">{bar(done, total)}<span class="shep-ds-sub2">'
            f"{e(size_words(done))} of {e(size_words(total))}</span></div>")


# =============================================================================
# The world: what the transfer folder holds, and the models
# =============================================================================
TODAY = "2026-12-02"
FP_LAB_A = "7f3e2a91c04d58b3e6a0d9c2f17b44e8a9235c0d6e1f7a28b4c93d05e6f1a2b3"
MANIFEST_A = "9e8d7c6b5a493f2a1b0c9d8e7f6a5b4c3d2e1f0a9b8c7d6e5f4a3b2c1d0e9f8a"
REV = "cfb5de0a1b2c"
BASE_RUN, FT1_RUN, FT2_RUN = ("20261128-101500_base_ab12cd", "20261129-091000_disease_cd34ef",
                              "20261130-142000_disease-tuned_ef56ab")
BASE_W = r.run_words("gatv2", BASE_RUN, fit=False)
FT1_W = r.run_words("gatv2", FT1_RUN, fit=False)
FT2_W = r.run_words("gatv2", FT2_RUN, fit=False)
LONG_W = r.run_words("gatv2", "20261201-160500_disease-long_aa77bb", fit=False)
PACKAGES = [  # name, holds, bytes, state
    ("lab-a-disease-20261202", "Workspace, 1 model, test results, sources", 1_612_000_000, "complete"),
    ("demo-20261128", "Workspace, sources", 674_000_000, "incomplete"),
    ("lab-c-20261201", None, None, "newer"),
]
SAME_DATASET_PACKAGE = ("demo-disease-20261201", "Workspace, 2 models, test results, sources",
                        1_246_000_000, "complete")


def pkg_table(rows, chosen: str = "") -> str:
    head_ = ('<thead><tr><th scope="col">Package</th><th scope="col">Holds</th>'
             '<th scope="col" class="shep-num shep-col-opt">Size</th>'
             f'<th scope="col">State{hbtn("datasets-package-state")}</th></tr></thead>')
    body = []
    for name, holds, size, state in rows:
        on = name == chosen
        kind, words = STATE_WORDS[state]
        body.append(
            f'<tr class="{"shep-on" if on else ""}" data-key="{e(name)}" tabindex="0"'
            f'{" aria-current=\"true\"" if on else ""}>'
            f'<td class="shep-w600">{r.name_pieces_html(name)}</td>'
            f'<td>{e(holds) if holds else grey(r.UNKNOWN)}</td>'
            f'<td class="shep-num shep-nowrap shep-col-opt">{e(size_words(size)) if size else grey(r.UNKNOWN)}</td>'
            f'<td class="shep-nowrap">{r.status_mark(kind, words)}</td></tr>')
    return (f'<div class="shep-tbl-wrap shep-fit"><table class="shep-tbl shep-pk-tbl shep-fit-wide" id="shep-ds-pkg-table" '
            f'aria-label="Packages">{head_}<tbody>{"".join(body)}</tbody></table></div>')


def pkg_list(rows, chosen: str = "") -> str:
    return (f'<div class="shep-pk-listhd"><h3 class="shep-ds-vt">Packages <span class="shep-muted">'
            f'({len(rows)})</span></h3>{link(W["LOOK_AGAIN"], "shep-ds-pkg-look")}</div>'
            '<p class="shep-ds-what">Choose one to see what it adds here. Nothing is copied until you '
            "import.</p>" + pkg_table(rows, chosen))


# =============================================================================
# Datasets › Workspaces
# =============================================================================
def list_foot(*, import_disabled: bool = False, new_disabled: bool = False, note: str = "",
              lock: bool = False) -> str:
    """E.1: [New workspace…] [Import package…], then one line per cause under them."""
    out = (btn(bf.NEW, eid="shep-ds-new", disabled=new_disabled or lock, lock=lock)
           + btn(W["IMPORT"], eid="shep-ds-import", disabled=import_disabled or lock, lock=lock))
    if note:
        out += block(note, "shep-ds-import-note", "shep-ds-ftnote shep-pk-ftline")
    return row(out, "shep-panel-ft shep-pk-ft")


def details_foot(*, export_disabled: bool = False, export_note: str = "", lock: bool = False) -> str:
    """E.4: [Use for training ›] [Export…], Use's line, then Export…'s own line."""
    out = (btn("Use for training ›", "primary", eid="shep-ds-use")
           + btn(W["EXPORT"], eid="shep-ds-export", disabled=export_disabled or lock, lock=lock)
           + block(f'<span class="shep-note">{e(DATA["use_note"])}</span>', "shep-ds-use-note",
                   "shep-ds-ftnote shep-pk-ftline"))
    if export_note:
        out += block(export_note, "shep-ds-export-note", "shep-ds-ftnote shep-pk-ftline")
    return row(out, "shep-panel-ft shep-pk-ft")


def details_side(foot: str, details: str = "") -> str:
    return column(block(details or DATA["details"], "shep-ds-details", "shep-ds-scroll") + foot,
                  "shep-panel shep-sized shep-ds-details", "shep-ds-ws-side")


def pkg_panel(kind: str, title: str, side: str, body: str, foot: str, *, help_key: str = "datasets-package"
              ) -> str:
    """The package panel in the details' place (E.0: as the build's panel takes it): a header,
    one scroll region (`#shep-ds-pkg-body`, a column of Gradio blocks) and a footer."""
    return column(block(head(title, side, help_key), "shep-ds-pkg-hd")
                  + column(_formed(body), "shep-ds-scroll shep-ds-form shep-pk-form", "shep-ds-pkg-body")
                  + foot, "shep-panel shep-sized shep-ds-details-panel", "shep-ds-pkg-panel",
                  attrs=f' data-pkg="{kind}"')


def pkg_foot(buttons: str, note: str = "") -> str:
    return row(buttons + (block(note, "shep-ds-pkg-note", "shep-ds-ftnote shep-pk-ftline") if note else ""),
               "shep-panel-ft shep-pk-ft")


def ds(body_kind: str, *, left_foot: str, side: str) -> tuple:
    return (body_kind, {"left_foot": left_foot, "side": side})


# ---- W: the openers ----------------------------------------------------------
def w1():
    return ds("ds", left_foot=list_foot(), side=details_side(details_foot()))


def w2():
    phrase_new = r.phrase_line(notice_view(TRANSFER_DIR_NOTICE), control="shep-ds-import")
    phrase_exp = r.phrase_line(notice_view(TRANSFER_DIR_NOTICE), control="shep-ds-export")
    return ds("ds", left_foot=list_foot(import_disabled=True, note=phrase_new),
              side=details_side(details_foot(export_disabled=True, export_note=phrase_exp)))


# ---- I: the import form --------------------------------------------------------
def import_panel(body: str, foot: str) -> str:
    return pkg_panel("import", W["IMPORT_TITLE"], "from the transfer folder", body, foot)


CLOSE_ONLY = pkg_foot(btn(W["CLOSE"], eid="shep-ds-pkg-close"))


def i1():
    notice = r.notice_block(notice_view(TRANSFER_DIR_MISSING_NOTICE), go=False)
    body = notice + f'<p class="shep-pk-next">{link(W["LOOK_AGAIN"], "shep-ds-pkg-look")}</p>'
    return ds("ds", left_foot=list_foot(), side=import_panel(body, CLOSE_ONLY))


def i2(own_disk: bool = False):
    lines = ['<p>No package is in the transfer folder.</p>']
    if own_disk:
        lines.append(line("warn", OWN_DISK))
        lines.append(f'<p>Plug in the drive, then look again. {link(W["LOOK_AGAIN"], "shep-ds-pkg-look")}</p>')
    else:
        lines.append("<p>Export one on the other server, then plug its drive in here. "
                     f'{link(W["LOOK_AGAIN"], "shep-ds-pkg-look")}</p>')
    body = f'<div class="shep-empty shep-pk-empty">{"".join(lines)}</div>'
    return ds("ds", left_foot=list_foot(), side=import_panel(body, CLOSE_ONLY))


def import_foot(*, go: bool = True, note: str = "", again: bool = False) -> str:
    label = W["IMPORT_AGAIN"] if again else W["IMPORT_GO"]
    kind = "secondary" if again else "primary"
    return pkg_foot(btn(label, kind, eid="shep-ds-pkg-go", disabled=not go)
                    + btn(W["CLOSE"], eid="shep-ds-pkg-close"), note)


def i3():
    body = pkg_list(PACKAGES)
    return ds("ds", left_foot=list_foot(), side=import_panel(
        body, import_foot(go=False, note=need("choose a package first"))))


def exported_row(manifest: str, *, revision: str = REV) -> tuple:
    return ("Exported (UTC)", "2026-12-02 07:44 " + more([
        ("Package record", r.fingerprint_value(manifest, what="package record digest")),
        ("Exported by", f"Revision {e(revision)}"),
        ("Format", "shepherd-package/1")]))


def results_box(info: str, *, checked: bool = True, duty: bool = True) -> str:
    out = checkbox("shep-ds-pkg-results", W["IMPORT_RESULTS_LABEL"], checked,
                   help_key="datasets-import-results") + sub(info)
    if checked and duty:
        out += line("warn", W["RESULTS_DUTY_HERE"])
    if not checked:
        out += line("neutral", W["RESULTS_LEFT_OUT"])
    return out


def i4_body(chosen_rows=None) -> str:
    adds = (kv([("Workspace", "New to this server, under the name below."),
                ("Dataset", r.fingerprint_value(FP_LAB_A, what="dataset fingerprint")),
                ("Models", f'<div class="shep-pk-run">{e(FT2_W)} {ok("New")}</div>'),
                ("Trained from", grey("2 earlier runs are not in it: Models shows them grey."))])
            + results_box("4 test results and 2 data versions to add: 18 MB in the results registry")
            + kv([("Source files", "4 to add"),
                  ("To copy", f"{e(size_words(1_534_000_000))} · 230 GB free here"),
                  exported_row(MANIFEST_A)]))
    return (pkg_list(chosen_rows or PACKAGES, "lab-a-disease-20261202")
            + f'<h3 class="shep-ds-vt shep-ds-gt">{W["ADDS_HERE"]}</h3>' + adds
            + textbox("shep-ds-pkg-name", W["TARGET_LABEL"], "lab-a", info=sub(NAME_NOTE))
            + f'<p class="shep-ds-what shep-pk-note">{e(IMPORT_NOTE)}</p>')


def i4():
    return ds("ds", left_foot=list_foot(), side=import_panel(i4_body(), import_foot()))


def i4b():
    adds = (kv([("Workspace", "Same dataset as demo: its models are added there."),
                ("Models", f'<div class="shep-pk-run">{e(FT1_W)} {grey("Already here")}</div>'
                           f'<div class="shep-pk-run">{e(LONG_W)} {ok("New")}</div>')])
            + results_box("3 test results to add, 1 already here, on 1 data version already here")
            + kv([("Source files", "3 to add, 1 already kept here"),
                  ("To copy", f"{e(size_words(212_000_000))} · 230 GB free here"),
                  exported_row("4c1e9a7b3d2f" + MANIFEST_A[12:])]))
    body = (pkg_list([SAME_DATASET_PACKAGE], SAME_DATASET_PACKAGE[0])
            + f'<h3 class="shep-ds-vt shep-ds-gt">{W["ADDS_HERE"]}</h3>' + adds
            + f'<p class="shep-ds-what shep-pk-note">{e(IMPORT_NOTE)}</p>')
    return ds("ds", left_foot=list_foot(), side=import_panel(body, import_foot()))


def i5():
    missing = [("Missing", r.token_html(p)) for p in (
        "workspace/kg.json", "workspace/node_features.pt", "sources/mondo.obo")]
    lead = r.job_state_html("failed", "Incomplete: 3 of 14 files are missing or shorter than listed.",
                            then="Copy the package onto the drive again.", rows=missing)
    body = pkg_list(PACKAGES, "demo-20261128") + f'<div class="shep-pk-lead">{lead}</div>'
    return ds("ds", left_foot=list_foot(), side=import_panel(
        body, import_foot(go=False, note=need("choose a complete package first"))))


IMPORT_STAGES = ("Read the package", "Copy and check the workspace", "Copy and check the models",
                 "Check the test results", "Add the source files", "Publish")
JOB_IMPORT = "package_import-20261202-080400-c3d4e5"
JOB_EXPORT = "package_export-20261202-074000-ab12cd"
SLOT_IMPORT = need("a package import is running")
SLOT_EXPORT = need("a package export is running")


def i6():
    body = (stages(IMPORT_STAGES, 2, progress=progress(312_000_000, 1_210_000_000))
            + sub(IMPORT_RUNNING)
            + '<h3 class="shep-ds-vt shep-ds-gt">Importing</h3>'
            + kv([("Package", e("lab-a-disease-20261202")), ("Into", "A new workspace, lab-a"),
                  ("Started (UTC)", "2026-12-02 08:04")]))
    foot = pkg_foot(btn(W["CANCEL_IMPORT"], eid="shep-ds-pkg-cancel"),
                    '<span class="shep-note">Removes its unfinished files. What is already added stays.</span>')
    return ds("ds", left_foot=list_foot(import_disabled=True, new_disabled=True, note=SLOT_IMPORT),
              side=pkg_panel("job", W["IMPORT_JOB_TITLE"], "the latest import", body, foot, help_key=""))


def i7():
    lead = (f'<p class="shep-ds-lead">{ok("Imported from demo-disease-20261201: 1 model, 3 source files and 3 test results added.")}</p>'
            + line("warn", W["RESULTS_DUTY_HERE"]))
    details = re.sub(r'(<div class="shep-panel-bd"[^>]*>)', lambda m: m.group(1) + lead, DATA["details_i7"],
                     count=1)
    first = details.index('<dt class="shep-k">Dataset fingerprint')
    details = (details[:first] + '<dt class="shep-k">Imported (UTC)</dt><dd class="shep-v">2026-12-02 08:10, '
               "from demo-disease-20261201</dd>" + details[first:])
    return ds("ds", left_foot=list_foot(), side=details_side(details_foot(), details))


def i8():
    sentence = "workspace/kg.json does not match the package: its checksum (SHA-256) differs."
    lead = r.job_state_html(
        "failed", f"Not imported: {sentence}",
        then="Nothing was added. Copy the package onto the drive again, or export it again on the server it came from.",
        rows=[("Stage", "Read the package"), ("Why", e(sentence[:1].upper() + sentence[1:])),
              ("Job", r.token_html(JOB_IMPORT))])
    body = f'<div class="shep-pk-lead">{lead}</div>' + i4_body()
    return ds("ds", left_foot=list_foot(), side=pkg_panel(
        "import", W["IMPORT_JOB_TITLE"], "the latest import", body, import_foot(again=True)))


# ---- X: the export form ---------------------------------------------------------
def transfer_row(*, own_disk: bool = False) -> tuple:
    value = "31.2 GB free"
    if own_disk:
        value = f'{value}{line("warn", OWN_DISK)}'
    return ("Transfer folder", value)


def export_form(*, sources: bool, own_disk: bool = False, name: str = "demo-20261202") -> str:
    size = 262_000_000 + (412_000_000 if sources else 0)
    size_text = size_words(size) + (", with the source files" if sources else "")
    return (kv([("Holds", "The workspace"), ("Size", e(size_text))])
            + checkbox("shep-ds-pkg-sources", W["SOURCES_LABEL"], sources)
            + sub("The 4 files it was built from, as kept here: 412 MB.")
            + textbox("shep-ds-pkg-name", W["NAME_LABEL"], name, info=sub(NAME_NOTE))
            + kv([transfer_row(own_disk=own_disk)])
            + f'<p class="shep-ds-what shep-pk-note">{e(EXPORT_NOTE)}</p>')


def export_foot(*, again: bool = False, go: bool = True, note: str = "") -> str:
    return pkg_foot(btn(W["EXPORT_AGAIN"] if again else W["EXPORT_GO"], "primary", eid="shep-ds-pkg-go",
                        disabled=not go) + btn(W["CLOSE"], eid="shep-ds-pkg-close"), note)


def export_panel(body: str, foot: str) -> str:
    return pkg_panel("export", W["EXPORT_TITLE"], "the selected one", body, foot)


def x1():
    return w1()


def x2():
    return ds("ds", left_foot=list_foot(), side=export_panel(export_form(sources=False), export_foot()))


def x3():
    return ds("ds", left_foot=list_foot(), side=export_panel(export_form(sources=True), export_foot()))


def x4():
    return ds("ds", left_foot=list_foot(), side=export_panel(
        export_form(sources=True, own_disk=True), export_foot()))


EXPORT_STAGES = ("Check what is exported", "Copy the files", "Read them back", "Finish the package")


def export_job_body(holds: str, name: str, total: int) -> str:
    return (stages(EXPORT_STAGES, 1, progress=progress(312_000_000, total)) + sub(EXPORT_RUNNING)
            + '<h3 class="shep-ds-vt shep-ds-gt">Exporting</h3>'
            + kv([("Package", e(name)), ("Holds", e(holds)), ("Started (UTC)", "2026-12-02 07:40")]))


CANCEL_EXPORT_FOOT = lambda eid="shep-ds-pkg-cancel": pkg_foot(  # noqa: E731
    btn(W["CANCEL_EXPORT"], eid=eid), '<span class="shep-note">Removes its unfinished files. No package is written.</span>')


def x5():
    body = export_job_body("The workspace and its source files", "demo-20261202", 674_000_000)
    return ds("ds", left_foot=list_foot(import_disabled=True, new_disabled=True, note=SLOT_EXPORT),
              side=pkg_panel("job", W["EXPORT_JOB_TITLE"], "the latest export", body,
                             CANCEL_EXPORT_FOOT(), help_key=""))


def export_done(name: str, size: int, extra: str = "") -> str:
    return r.job_state_html("completed", f"Exported at 07:44 UTC as {name}.",
                            then=f"{size_words(size)}, each file read back and checked. {W['EJECT']}") + extra


def x6():
    body = export_done("demo-20261202", 674_000_000)
    return ds("ds", left_foot=list_foot(), side=pkg_panel(
        "job", W["EXPORT_JOB_TITLE"], "the latest export", body,
        pkg_foot(btn(W["CLOSE"], eid="shep-ds-pkg-close")), help_key=""))


def x7():
    sentence = "the drive did not keep kg.json as written."
    lead = r.job_state_html(
        "failed", f"Not exported: {sentence}", then="No package was written. The form keeps its values.",
        rows=[("Stage", "Read them back"),
              ("Why", "kg.json read back from the drive has another checksum (SHA-256) than the file "
                      "written."), ("Job", r.token_html(JOB_EXPORT))])
    body = f'<div class="shep-pk-lead">{lead}</div>' + export_form(sources=True)
    return ds("ds", left_foot=list_foot(), side=pkg_panel(
        "export", W["EXPORT_JOB_TITLE"], "the latest export", body, export_foot(again=True)))


def r1():
    phrase_both = r.phrase_line("d8", control="shep-ds-new shep-ds-import", lock=True)
    phrase_exp = r.phrase_line("d8", control="shep-ds-export", lock=True)
    return ("ds_ro", {"left_foot": list_foot(lock=True, note=phrase_both),
                      "side": details_side(details_foot(lock=True, export_note=phrase_exp))})


# =============================================================================
# Models
# =============================================================================
def m_foot_extra(h: str, note: str = "") -> str:
    """M1: Export with its workspace… beside Load (E.7's foot grid), its line under Load's."""
    h = replace_outer(h, 'id="shep-models-research-load"',
                      _span_text(h, 'id="shep-models-research-load"')
                      + btn(W["EXPORT_MODEL"], eid="shep-mp-export"))
    if note:
        s, end = _span(h, 'id="shep-models-research-note"')
        h = h[:end] + block(note, "shep-mp-export-note") + h[end:]
    return h


def _span_text(h: str, needle: str, back: str = "<") -> str:
    s, end = _span(h, needle, back)
    return h[s:end]


def aside(body: str, foot: str, *, job: bool = False) -> str:
    hd = (head(W["EXPORT_JOB_TITLE"], "the latest export", "") if job
          else head(W["EXPORT_MODEL_TITLE"], "the selected model"))
    return ('<div id="shep-mp-export-panel" class="column shep-model-aside svelte-siq5d6">'
            + block(hd, "shep-mp-export-hd")
            + column(_formed(body), "shep-mp-aside-bd shep-pk-form", "shep-mp-export-body")
            + row(foot, "shep-panel-ft shep-pk-ft shep-mp-aside-ft") + "</div>")


def m_form(*, ancestors: bool, results: bool) -> str:
    total = 140_000_000 + 262_000_000 + (180_000_000 if ancestors else 0) + (18_000_000 if results else 0)
    out = kv([("Model", "Its whole run: 2 saved files and its training logs"), ("Workspace", "Its workspace")])
    out += checkbox("shep-mp-export-ancestors", W["ANCESTORS_LABEL"], ancestors,
                    help_key="models-export-ancestors")
    out += sub("2 earlier runs: 5 saved files, 180 MB")
    if not ancestors:
        out += line("warn", W["ANCESTORS_LEFT_OUT"])
        out += line("warn", W["BEST_WEIGHTS_LEFT_OUT"].format(run=FT1_W))
    out += checkbox("shep-mp-export-results", W["RESULTS_LABEL"], results, help_key="models-export-results")
    if results:
        out += sub("4 test results, measured on 2 data versions: 18 MB")
        out += sub("1 more has no kept report and stays here.")
        out += line("warn", W["RESULTS_DUTY"])
    else:
        out += sub(W["RESULTS_OFF"])
    out += checkbox("shep-mp-export-sources", W["SOURCES_LABEL"], False)
    out += sub("The 4 files it was built from, as kept here: 412 MB.")
    out += kv([("Size", e(size_words(total)))])
    out += textbox("shep-mp-export-name", W["NAME_LABEL"], "demo-disease-20261202", info=sub(NAME_NOTE))
    out += kv([transfer_row()])
    out += f'<p class="shep-ds-what shep-pk-note">{e(MODEL_NOTE)}</p>'
    return out


def m_aside_foot() -> str:
    return (btn(W["EXPORT_GO"], "primary", eid="shep-mp-export-go")
            + btn(W["CLOSE"], eid="shep-mp-export-close"))


def m1():
    return ("mp", {"models": "foot"})


def m2():
    return ("mp", {"models": "aside", "aside": aside(m_form(ancestors=True, results=False), m_aside_foot())})


def m3():
    return ("mp", {"models": "aside", "aside": aside(m_form(ancestors=False, results=True), m_aside_foot())})


def m4():
    stayed = line("warn", "1 test result stayed here: it does not pass its checks.")
    body = export_done("demo-disease-20261202", 838_000_000, stayed)
    return ("mp", {"models": "aside", "aside": aside(body, btn(W["CLOSE"], eid="shep-mp-export-close"), job=True)})


# ---- G: the lineage on the target ---------------------------------------------
def grey_node(run_w: str, task: str) -> str:
    return (f'<div class="shep-fam-node shep-fam-gone">'
            f'<span class="shep-fam-ln">{grey(W["NOT_HERE"])}</span>'
            f'<span class="shep-fam-ln shep-fam-gone-name">{e(run_w)}</span>'
            f'<span class="shep-fam-ln">{e(task)}</span></div>')


def grey_tree(lit_li: str) -> str:
    return ('<ul class="shep-fam-tree" aria-label="Family from base">'
            f'<li class="shep-fam-li shep-fam-gli">{grey_node(BASE_W, "Base model")}'
            f'<ul class="shep-fam-kids"><li class="shep-fam-li shep-fam-gli">{grey_node(FT1_W, "Disease model")}'
            f'<ul class="shep-fam-kids">{lit_li}</ul></li></ul></li></ul>')


def parent_value(open_: bool) -> str:
    rows = [("Task", "Disease model"), ("Dataset", "Same as this workspace's"),
            ("Files", "2 saved files<div>"
                      + r.fingerprint_value("4cd9fa4f35021a7c" + "0" * 48, what="recorded file digest")
                      + " last.pt</div>"),
            ("Checked here", "No: as the package recorded it"),
            ("Earlier", f'{e(BASE_W)} '
                        + r.fingerprint_value("31e1667d9e79" + "1" * 52, what="recorded file digest")),
            ("Recorded by", "package demo-disease-20261202, imported 2026-12-02 08:10 UTC")]
    return (f'<div>{grey(W["NOT_HERE"] + ": " + FT1_W)}{hbtn("models-not-here")} '
            + more(rows, open_=open_) + "</div>")


def g(open_: bool):
    return ("mp_family", {"models": "family", "open": open_})


# ---- T: a result measured on another server ------------------------------------
def t1():
    return ("mp_results", {"models": "results"})


def results_html() -> tuple:
    from src.webui.components import results_segment as rs

    fixture = json.loads((REPO / "tests/fixtures/compare_four_results.json").read_text())
    rows = [copy.deepcopy(fixture["rows"][0]), copy.deepcopy(fixture["rows"][2])]
    sha = DATA["ft2_sha"]
    for i, row_ in enumerate(rows):
        row_["model"]["checkpoint_sha256"] = sha
        row_["model"]["family_id"] = BASE_RUN
        row_["model"]["locations"] = [{"source": "deployment", "workspace": "demo",
                                       "checkpoint": f"gatv2/{FT2_RUN}/last.pt"}]
        row_["data"]["label"] = ["demo-cohort", "lab-a-cohort"][i]
        row_["data"]["role"] = "test"
        row_["data"]["dataset_origin"] = "files"
        row_["run_id"] = ["20261202T061500Z-", "20261201T074400Z-"][i] + sha[:12] + ["-a1b2c3d4", "-0f1e2d3c"][i]
    rows[0]["model"] = copy.deepcopy(rows[1]["model"])  # both the one model: disease-tuned
    rows[1]["measured"] = {"where": "another_server", "package": "demo-disease-20261202",
                           "imported_at": "2026-12-02T08:10:00Z"}
    original = rs._state_cell

    def state_cell(row_):  # I.5: one plain line under the registration line
        cell = original(row_)
        if (row_.get("measured") or {}).get("where") == "another_server":
            cell += f'<div class="shep-pk-measured shep-nowrap">{e(W["MEASURED_ELSEWHERE"])}</div>'
        return cell

    rs._state_cell = state_cell
    try:
        scope = {"scope": rs.FAMILY, "workspace": "demo", "family": BASE_RUN, "note": None}
        names = rs.row_names(rows)
        tables = rs.protocol_table_html(rows[0]["protocol"], rows, scope, names=names)
    finally:
        rs._state_cell = original
    status = (f'<p class="shep-mp-p">Results of {e(rs.scope_words(scope))}: 2 shown of 2 '
              f'<span class="shep-muted">(read 2026-12-02 08:20 UTC)</span>'
              f'{help_button("models-results", "Results")}</p>')
    return status, tables


# =============================================================================
# The states
# =============================================================================
STATES = {
    "W1_list_footer": ("Workspaces", w1, "Both openers: New workspace… and Import package… in the list's footer; Use for training › and Export… in the details' footer."),
    "W2_transfer_unset": ("Workspaces", w2, "No transfer folder: Import package… and Export… dimmed, each with its phrase “Needs a transfer folder”."),
    "I1_folder_not_there": ("Workspaces", i1, "Import package with the transfer folder not there now: the setting's own notice, its step in words, and Look again."),
    "I2_empty": ("Workspaces", i2, "The transfer folder holds no package: what will appear and Look again."),
    "I2b_empty_own_disk": ("Workspaces", lambda: i2(True), "The same on the server's own disk: the own-disk warning line (OWN_DISK)."),
    "I3_packages": ("Workspaces", i3, "Three packages (complete, incomplete, newer format), none chosen; Import package dimmed with its need line."),
    "I4_chosen_new": ("Workspaces", i4, "A complete model package chosen, new to this server: What it adds here, the grey lineage row, the results box ticked with its duty line, the name field."),
    "I4b_chosen_same": ("Workspaces", i4b, "The only package in the folder, preselected: the same dataset as demo; a model already here and one new; sources and results partly here."),
    "I5_incomplete": ("Workspaces", i5, "An incomplete package chosen: its lead, the next step, the missing files under Details ›."),
    "I6_import_running": ("Workspaces", i6, "The import running: its stages, the bytes of the current one, Cancel import."),
    "I7_import_done": ("Workspaces", i7, "The import done: the workspace's details with “● Imported from …”, the duty line and the Imported (UTC) row."),
    "I8_import_failed": ("Workspaces", i8, "The import failed on a checksum: the file and the check named, the next step, the form refilled with Import again."),
    "X1_details_footer": ("Workspaces", x1, "The details' footer: Use for training › and Export…, Use's line under them."),
    "X2_export_form": ("Workspaces", x2, "Export workspace, the source files box unticked."),
    "X3_export_sources": ("Workspaces", x3, "Export workspace with Include the source files ticked: the size says so."),
    "X4_export_own_disk": ("Workspaces", x4, "The transfer folder on the server's own disk: warned under its row, never refused."),
    "X5_export_running": ("Workspaces", x5, "The export running: four stages, the copy's bytes, Cancel export; the openers wait."),
    "X6_export_done": ("Workspaces", x6, "The export done on a drive: what was checked and the eject step; Close."),
    "X7_export_failed": ("Workspaces", x7, "The export failed at its read-back: the reason under Details ›, the form refilled with Export again."),
    "M1_models_export": ("Models", m1, "Models, a fine-tune selected: Load this model and Export with its workspace…"),
    "M2_models_aside": ("Models", m2, "The export aside with both new boxes at their defaults (runs it was trained from ticked, test results unticked)."),
    "M3_models_aside_choices": ("Models", m3, "Ancestors unticked (▲ left-out and best-weights lines), test results ticked (counts and the ▲ duty line)."),
    "M4_models_done": ("Models", m4, "The model export done, with what stayed here."),
    "G1_family_grey": ("Models", lambda: g(False), "By family on the target: the lit model under two grey “Not on this server” generations."),
    "G2_parent_details": ("Models", lambda: g(True), "Its details: the Parent row “○ Not on this server: …” with Details › open."),
    "T1_results_measured": ("Models", t1, "Models › Results: one result marked “Measured on another server”."),
    "R1_readonly": ("Workspaces", r1, "A read-only viewer: Import package…, New workspace… and Export… locked, one shared line in the list's footer."),
}
STACKED = ("I4_chosen_new", "M3_models_aside_choices", "G1_family_grey")
#: What a state is about, brought into view inside its scroll region before it is shot (the
#: reader's own scroll; nothing else moves).
SHOW = {"T1_results_measured": ".shep-pk-measured"}
DATA: dict = {}


# =============================================================================
# Assembly
# =============================================================================
def clean(body: str) -> str:
    body = re.sub(r"<!---->", "", body)
    return body.replace("--start-top: 0px; --start-left: 0px; --start-width: 0px; --start-height: 0px; ", "")


def compose(capture: dict, kind: str, parts: dict) -> str:
    body = clean(capture["body"])
    keep = "shep-page-datasets" if kind.startswith("ds") else "shep-page-models"
    for eid in ("shep-page-datasets", "shep-page-training", "shep-page-finetune", "shep-page-test",
                "shep-page-models", "shep-tab-clinical", "shep-tab-settings"):
        if eid != keep:
            body = empty_by_id(body, eid)
    if kind.startswith("ds"):
        body = replace_outer(body, 'id="shep-ds-new"', parts["left_foot"], back='<div class="row shep-panel-ft')
        body = replace_outer(body, 'id="shep-ds-ws-side"', parts["side"])
        if 'data-pkg="import"' in parts["side"] or 'data-pkg="job"' in parts["side"]:
            body = body.replace('class="shep-page shep-datasets', 'class="shep-page shep-datasets shep-pk-unmark', 1)
    else:
        mode = parts["models"]
        if mode == "foot":
            body = m_foot_extra(body)
        elif mode == "aside":
            s, end = _span(body, 'class="row shep-model-foot', back='<div class="row shep-model-foot')
            body = body[:end] + parts["aside"] + body[end:]
        elif mode == "family":
            lit = _span_text(body, f'data-run="gatv2/{FT2_RUN}"', back='<li class="shep-fam-li"')
            fs, fe = _span(body, 'class="shep-fam-forest"', back='<div class="shep-fam-forest"')
            open_ = body.index(">", fs) + 1
            body = body[:open_] + grey_tree(lit) + "</div>" + body[fe:]
            body = body.replace("Checkpoints (7 in 3 runs)", "Checkpoints (2 in 1 run)")
            body = body.replace("1 family, 3 runs, 7 saved files", "1 family, 1 run, 2 saved files")
            ps = body.index('<dt class="shep-k">Parent</dt>')
            dd_s = body.index("<dd", ps)
            dd_e = _element(body, dd_s)
            body = body[:dd_s] + f'<dd class="shep-v">{parent_value(parts["open"])}</dd>' + body[dd_e:]
            body = m_foot_extra(body)
        elif mode == "results":
            status, tables = DATA["results"]
            body = replace_inner(body, "shep-rs-status", html_block_inner(status))
            body = replace_inner(body, "shep-rs-tables", html_block_inner(tables))
            body = m_foot_extra(body)
    # The helps this round adds, where the one bubble finds them.
    body = body.replace("</body>", f'<div hidden id="shep-pk-helps">{help_texts()}</div></body>')
    return body


def assemble(body: str, title: str) -> str:
    scripts = re.sub(r"^<style>.*?</style>", "", dashboard_head(), count=1, flags=re.S)
    links = "".join(f'<link rel="stylesheet" href="assets/{n}">' for n in
                    ("gradio-pre.css", "dashboard.css", "gradio-post.css", "mockup.css"))
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{e(title)}</title>{links}{scripts}</head>\n{body}\n</html>\n")


def write_assets(capture: dict, out: Path) -> None:
    """The style sheets every state links, in the app's cascade order (the Datasets mockups'
    rule): Gradio's own sheets before the dashboard's head, the dashboard's (from the code),
    Gradio's sheets loaded after it, then this round's proposal."""
    assets = out / "assets"
    assets.mkdir(exist_ok=True)
    pre, post, seen = [], [], False
    for sheet in capture["sheets"]:
        if sheet["dashboard"]:
            seen = True
            continue
        (post if seen else pre).append(sheet["text"])
    dash = re.match(r"^<style>(.*?)</style>", dashboard_head(), flags=re.S).group(1)
    (assets / "gradio-pre.css").write_text("\n".join(pre).replace("/static/fonts/", "../fonts/"))
    (assets / "dashboard.css").write_text(dash.replace("/static/fonts/", "../fonts/"))
    (assets / "gradio-post.css").write_text("\n".join(post).replace("/static/fonts/", "../fonts/"))
    shutil.copy2(HERE / "mockup.css", assets / "mockup.css")


def read_world(data: Path) -> None:
    """The demo workspace's details as the page draws them (`datasets_page.details_html`
    on `read_datasets()`, with the folders `run_service.sh` sets), and the same after the
    import of I7 (its two data versions mapped)."""
    for v in [k for k in os.environ if k.startswith("SHEPHERD_")]:
        del os.environ[v]
    os.environ.update(SHEPHERD_WORKSPACES_ROOT=str(data / "workspaces"), SHEPHERD_REGISTRY=str(data / "registry"),
                      SHEPHERD_SOURCES_DIR=str(data / "sources"), SHEPHERD_TRANSFER_DIR=str(data / "transfer"),
                      SHEPHERD_INTAKE_DIR=str(data / "import"))
    from src.utils.fingerprint import file_sha256
    from src.webui.components import datasets_page as dp

    world = dp.read_datasets()
    DATA["use_note"] = dp.USE_NOTE
    DATA["details"] = dp.details_html(world, "demo")
    after = copy.deepcopy(world)
    after["versions"] = [{"label": "demo-cohort"}, {"label": "lab-a-cohort"}]
    for row_ in after["rows"]:
        if row_["name"] == "demo":
            row_["versions"] = {"bound": ["demo-cohort", "lab-a-cohort"]}
    DATA["details_i7"] = dp.details_html(after, "demo")
    # E.11: a source added by a package reads "From a package" (three of the four, I4b).
    acquired = r.ACQUIRED_WORDS["server_file"]
    DATA["details_i7"] = DATA["details_i7"].replace(f"<td>{acquired}</td>", "<td>From a package</td>", 3)
    DATA["ft2_sha"] = file_sha256(data / "workspaces/demo/runs/gatv2" / FT2_RUN / "checkpoints/last.pt")
    DATA["results"] = results_html()


def main() -> None:
    captures, out, data = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    read_world(data)
    fonts = out / "fonts"
    fonts.mkdir(exist_ok=True)
    for f in (REPO / "src/webui/static/fonts").glob("*.woff2"):
        shutil.copy2(f, fonts / f.name)
    caps = {k: json.loads((captures / f"capture_{k}.json").read_text())
            for k in ("ds", "ds_ro", "mp", "mp_family", "mp_results")}
    write_assets(caps["ds"], out)
    listed = []
    for state, (page_name, fn, what) in STATES.items():
        kind, parts = fn()
        html = assemble(compose(caps[kind], kind, parts), f"Package mockup: {state}")
        (out / f"{state}.html").write_text(html)
        listed.append({"state": state, "page": page_name, "what": what, "stacked": state in STACKED,
                       **({"show": SHOW[state]} if state in SHOW else {})})
    (out / "states.json").write_text(json.dumps(listed, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(STATES)} states written to {out}")


if __name__ == "__main__":
    main()
