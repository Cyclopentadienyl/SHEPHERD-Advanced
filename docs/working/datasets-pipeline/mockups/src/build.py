#!/usr/bin/env python3
"""
The Datasets mockups (T00 step 4): static pages of the real shell
==================================================================
Each state is one static HTML file in ``mockups/``: the running service's own
body (header, chips, page tabs, footer; captured once by ``capture.cjs``) with
the Datasets page's content replaced by the state's, Gradio's own style
sheets (captured), and the dashboard's head as the code builds it
(``src.webui.app.dashboard_head()``: HELP_CSS, SHELL_CSS, every page's
PAGE_CSS and the shell's scripts, so the layout pass, the fit, the scroll cue
and the help bubble run on the static page as they run in the app). What is
new for this round is ``mockup.css`` (the proposed additions to
``datasets_page.PAGE_CSS``, tokens only, no new hex) and the HTML below,
written with the real renderers (`renderers.status_mark`, `notice_block`,
`summary_list`, `fingerprint_value`, `phrase_line`, `need_words`) and the
Gradio widget markup copied from the running pages.

Usage (with the repository's virtual environment):
    python build.py <capture dir> <out dir>
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]  # docs/working/datasets-pipeline/mockups/src/
sys.path.insert(0, str(REPO))

from src.config.server_settings import (  # noqa: E402
    INTAKE_DIR_NOTICE, REGISTRY_NOTICE, SOURCES_DIR_NOTICE, WORKSPACES_ROOT_NOTICE)
from src.webui.app import dashboard_head  # noqa: E402
from src.webui.components import renderers as r  # noqa: E402
from src.webui.components.help import copy_button, help_button  # noqa: E402
from src.webui.components.workspaces import notice_view  # noqa: E402

e = r.e
HERE = Path(__file__).resolve().parent

# =============================================================================
# The sources folder's notice is the settings lane's (`server_settings.SOURCES_DIR_NOTICE`,
# 2026-11-29: the words this mockup proposed at CP0), its phrase `renderers.REASONS`'
# "sources_dir" ("Needs a source files folder"), drawn as every notice is.
# =============================================================================


def notice(n, **kw) -> str:
    return r.notice_block(notice_view(n), **kw)


def phrase(n, control: str) -> str:
    """R-WHY: a dimmed control's phrase, keyed to its notice (`renderers.REASONS`)."""
    return r.phrase_line(notice_view(n), control=control)


def state_notice(kind: str, summary: str, *, then: str = "", rows=None) -> str:
    """A state said in the one notice form (`renderers.notice_block`): its mark, the lead, what
    it means here, and its rows behind the one "Details ›" (R-DETAILS)."""
    more = r.summary_list(rows) if rows else ""
    return r.notice_block({"key": "", "kind": kind, "summary": summary, "short": summary, "action": "",
                           "target": "", "details": (), "ref": ()}, consequence=then or None, more=more)


def need(words: str) -> str:
    return r.marked_line("neutral", r.need_words(words))


# =============================================================================
# Gradio's widgets, as the running pages draw them (Gradio 6.30's markup and
# its scoped classes, copied from Fine-tune, Models and Test)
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
    return (f'<div id="{e(eid)}" class="block shep-html {classes} svelte-1plpy97 hide-container auto-margin" '
            f'dir="ltr" style="border-style: solid; overflow: visible; min-width: min(0px, 100%);">'
            f'<div class="html-container svelte-1jts93g"><div class="shep-html svelte-26mp0t">{content}'
            f"</div></div></div>")


def row(inner: str, classes: str = "", eid: str = "") -> str:
    idattr = f' id="{e(eid)}"' if eid else ""
    return f'<div{idattr} class="row {classes} svelte-7xavid unequal-height">{inner}</div>'


def column(inner: str, classes: str = "", eid: str = "", grow: int = 1) -> str:
    return (f'<div id="{e(eid)}" class="column {classes} svelte-siq5d6" '
            f'style="flex-grow: {grow}; min-width: min(0px, 100%);">{inner}</div>')


def _label(eid: str, label: str, info: str = "", help_key: str = "") -> str:
    lab = (f'<span data-testid="block-info" dir="ltr" class="svelte-jdcl7l{" has-info" if info else ""}" '
           f'id="shep-lbl-{e(eid)}">{e(label)}</span>')
    if help_key:
        lab += help_button(help_key, label).replace('class="shep-i"', 'class="shep-i shep-i-field"')
    if info:
        lab += f' <div class="info-text svelte-9hc4ua">{info}</div>'
    return lab


def textbox(eid: str, label: str, value: str = "", *, placeholder: str = "", info: str = "",
            width: str = "shep-w-name", disabled: bool = False) -> str:
    dis = " disabled" if disabled else ""
    return (f'<div id="{e(eid)}" class="block {width} svelte-1plpy97 padded auto-margin" dir="ltr" '
            f'style="border-style: solid; overflow: hidden; min-width: min(160px, 100%);">'
            f'<label class="svelte-1hguek3 container show_textbox_border" for="shep-in-{e(eid)}">'
            f'{_label(eid, label, info)}<div class="input-container svelte-1hguek3">'
            f'<input data-testid="textbox" type="text" class="scroll-hide svelte-1hguek3" dir="ltr" '
            f'placeholder="{e(placeholder)}" value="{e(value)}" id="shep-in-{e(eid)}"{dis}></div>'
            f"</label></div>")


def number(eid: str, label: str, value: str, *, info: str = "", disabled: bool = False) -> str:
    dis = " disabled" if disabled else ""
    return (f'<div id="{e(eid)}" class="block shep-w-num svelte-1plpy97 padded auto-margin" dir="ltr" '
            f'style="border-style: solid; overflow: hidden; min-width: min(160px, 100%);">'
            f'<label class="block svelte-16ty2ow container" for="shep-in-{e(eid)}">{_label(eid, label, info)}'
            f'<input type="number" aria-label="{e(label)}" class="svelte-16ty2ow" value="{e(value)}" '
            f'id="shep-in-{e(eid)}"{dis}></label></div>')


def dropdown(eid: str, label: str, value: str, *, info: str = "", placeholder: str = "",
             disabled: bool = False, width: str = "") -> str:
    dis = " disabled" if disabled else ""
    return (f'<div id="{e(eid)}" class="block {width} svelte-1plpy97 padded auto-margin" dir="ltr" '
            f'style="border-style: solid; overflow: hidden; min-width: min(160px, 100%);">'
            f'<div class="svelte-1xfsv4t container">{_label(eid, label, info)}'
            f'<div class="wrap svelte-1xfsv4t"><div class="wrap-inner svelte-1xfsv4t">'
            f'<div class="secondary-wrap svelte-1xfsv4t"><input role="combobox" autocomplete="off" '
            f'aria-expanded="false" aria-label="{e(label)}" class="border-none svelte-1xfsv4t" '
            f'value="{e(value)}" placeholder="{e(placeholder)}"{dis}> <div class="icon-wrap svelte-1xfsv4t">'
            f'<svg class="dropdown-arrow svelte-loyhyk" xmlns="http://www.w3.org/2000/svg" width="100%" '
            f'height="100%" viewBox="0 0 18 18"><path d="M5 8l4 4 4-4z"></path></svg></div></div></div>'
            f'<div class="reference"></div></div></div></div>')


def segmented(eid: str, label: str, options, value: str, *, show_label: bool = False,
              classes: str = "", disabled: bool = False) -> str:
    labels = "".join(
        f'<label data-testid="{e(o)}-radio-label" class="svelte-19qdtil{" selected" if o == value else ""}">'
        f'<input type="radio" class="svelte-19qdtil" name="{e(eid)}" aria-checked="{str(o == value).lower()}"'
        f'{" checked" if o == value else ""}{" disabled" if disabled else ""} value="{e(o)}"> '
        f'<span class="svelte-19qdtil">{e(o)}</span></label>' for o in options)
    lab = (f'<span data-testid="block-info" dir="ltr" class="svelte-jdcl7l{"" if show_label else " hide sr-only"}">'
           f"{e(label)}</span>")
    return (f'<fieldset id="{e(eid)}" class="block shep-seg {classes} svelte-1plpy97 padded hide-container auto-margin" '
            f'dir="ltr" style="border-style: solid; overflow: auto; min-width: min(160px, 100%);">'
            f'{lab}<div class="wrap svelte-e4x47i">{labels}</div></fieldset>')


def radios(eid: str, label: str, options, value: str, *, info: str = "", disabled=()) -> str:
    labels = "".join(
        f'<label data-testid="{e(o)}-radio-label" class="svelte-19qdtil{" selected" if o == value else ""}'
        f'{" disabled" if o in disabled else ""}">'
        f'<input type="radio" class="svelte-19qdtil" name="{e(eid)}" aria-checked="{str(o == value).lower()}"'
        f'{" checked" if o == value else ""}{" disabled" if o in disabled else ""} value="{e(o)}"> '
        f'<span class="svelte-19qdtil">{e(o)}</span></label>' for o in options)
    return (f'<fieldset id="{e(eid)}" class="block svelte-1plpy97 padded auto-margin" dir="ltr" '
            f'style="border-style: solid; overflow: auto; min-width: min(160px, 100%);">'
            f'{_label(eid, label, info)} <div class="wrap svelte-e4x47i">{labels}</div></fieldset>')


def checkbox(name: str, label: str, checked: bool, disabled: bool = False) -> str:
    """One checkbox of a table row (the plain control: its row names it)."""
    return (f'<input type="checkbox" data-testid="checkbox" class="shep-ds-check svelte-1q8xtp9" aria-label="{e(label)}"'
            f'{" checked" if checked else ""}{" disabled" if disabled else ""} name="{e(name)}">')


# =============================================================================
# The content: workspaces, source files, evaluation versions (fictional, plain)
# =============================================================================
FP = {
    "demo": "50bef1bf5f9f70b600292b69838b5494e1018f4f1d79c9d0de819d21cae87610",
    "hpo-2026-11": "7f3e2a91c04d58b3e6a0d9c2f17b44e8a9235c0d6e1f7a28b4c93d05e6f1a2b3",
    "hpo-2026-09": "2b8c71e04f9a3d6c58e1b2a7f09d34c6e8a1b5f2c7d903e4a6b8c1d2e3f40516",
}
def _hex(name: str, lead: str) -> str:
    """A 64-hex digest for the mockup: `lead` (the 12 hex shown), then a digest of `name`."""
    import hashlib
    return (lead + hashlib.sha256(name.encode()).hexdigest())[:64]


SHA = {
    "hpo": "3c9a1f0e2b7d6a4c8e5f1b9d0a2c7e3f4b6d8a1c9e2f5b7d3a0c6e8f1b4d2a9c",
    "mondo": "4f1c2e9a07bd3e6f8a1c5d9b2e7f0a4c6d8b1e3f5a7c9d2b4e6f8a0c1d3e5f7a",
    "mondo-x": "e2d1a9c4b7f03e6d8a2c5f1b9e4d7a0c3f6b8e1d5a9c2f7b4e0d3a6c8f1b5e9d",
    "hpoa": _hex("hpoa", "a1b2c3d4e5f6"),
    "hpoa-old": _hex("hpoa-old", "77e0c1d2aa90"),
    "g2p": _hex("g2p", "8d21f0aa9c33"),
    "cases": _hex("cases", "5d0e3b7a19c2"),
    "manifest": _hex("manifest", "9e8d7c6b5a49"),
}
ROLES = [  # key, name, file, what it is
    ("hpo", "HPO", "hp.obo", "The phenotype ontology: every HP term and how terms relate."),
    ("mondo", "MONDO", "mondo.obo", "The disease ontology: maps OMIM and ORPHA to MONDO diseases."),
    ("phenotype_hpoa", "Disease annotations", "phenotype.hpoa", "Which phenotypes each disease shows."),
    ("genes_to_phenotype", "Gene annotations", "genes_to_phenotype.txt",
     "Which phenotypes each gene is linked to."),
]
URL = {
    "hpo": "https://purl.obolibrary.org/obo/hp.obo",
    "mondo": "https://purl.obolibrary.org/obo/mondo.obo",
    "phenotype_hpoa": "https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa",
    "genes_to_phenotype": "https://purl.obolibrary.org/obo/hp/hpoa/genes_to_phenotype.txt",
}
URL2 = {"hpo": "…/hp.owl", "mondo": "…/mondo.owl"}

# The helps this mockup adds (the one bubble reads them by id, `help.py`).
HELPS = {
    "ds-check": ("Check", "How far a file was checked before it was kept.\n"
                 "- Received: every byte arrived, its digest taken\n"
                 "- Format checked: the right kind of file, not a web page\n"
                 "- Ready to build: it reads as its role, as the build reads it\n"
                 "Only a file ready to build is offered to a build."),
    "ds-version": ("Declared version", "The release the file names inside itself.\n"
                   "- Not declared: the file names none\n"
                   "The digest, not this word, says which bytes a workspace used."),
}


def help_texts() -> str:
    return "".join(f'<span id="shep-help-text-{k}" hidden>{e(t)}</span>' for k, (_, t) in HELPS.items())


def hbtn(key: str) -> str:
    return help_button(key, HELPS[key][0])


def fpv(digest: str, what: str, copy: bool = True) -> str:
    return r.fingerprint_value(digest, what=what, copy=copy)


def ok(words: str) -> str:
    return r.status_mark("ok", words)


def grey(words: str) -> str:
    return r.status_mark("neutral", words)


def warn(words: str) -> str:
    return r.status_mark("warn", words)


def err(words: str) -> str:
    return r.status_mark("error", words)


def running(words: str) -> str:
    return r.status_mark("running", words)


def bar(done: float) -> str:
    """A quantity with its number beside it (the skill's §4): the bar only where the total is
    known."""
    return (f'<span class="shep-ds-prog" role="presentation"><span style="width: {done:.1f}%">'
            f"</span></span>")


def panel_hd(title: str, right: str = "", marks: str = "") -> str:
    side = f'<span class="shep-panel-right">{right}</span>' if right else ""
    return f'<div class="shep-panel-hd"><h2>{title}</h2>{marks}{side}</div>'


def ft(inner: str, eid: str = "") -> str:
    return row(inner, "shep-panel-ft", eid)


def note(words: str) -> str:
    return block(f'<span class="shep-note">{e(words)}</span>', classes="shep-ds-ftnote")


def ft_note(html_: str) -> str:
    return block(html_, classes="shep-ds-ftnote")


# =============================================================================
# The view switch (level 3, `.shep-seg`) and the page frame
# =============================================================================
VIEWS = ("Workspaces", "Sources", "Evaluation data")


def page(view: str, left: str, right: str, *, left_cls: str = "", right_cls: str = "") -> str:
    if view == "Sources":
        left_cls += " shep-ds-narrow"
    switch = segmented("shep-ds-view", "Datasets view", VIEWS, view, classes="shep-seg-whole")
    bar_ = row(switch, "shep-bar shep-ds-viewbar", "shep-ds-viewbar")
    rows = row(column(left, f"shep-panel shep-sized shep-ds-main {left_cls}", "shep-ds-left")
               + column(right, f"shep-panel shep-sized shep-ds-details-panel {right_cls}", "shep-ds-right"),
               "shep-page shep-datasets")
    return (f'<div id="" class="column shep-ds-frame svelte-siq5d6" style="min-width: min(0px, 100%);">'
            f"{bar_}{rows}{block(help_texts(), 'shep-ds-helps')}</div>")


def scroll(content: str, eid: str) -> str:
    """The panel's one scroll region (side by side; `PAGE_CSS`): a body block."""
    return block(f'<div class="shep-panel-bd shep-ds-bd">{content}</div>', eid, "shep-ds-scroll")


# =============================================================================
# Workspaces
# =============================================================================
INTRO = "On the server: the same list Training, Test and Models choose from."


def ws_table(rows_: list, selected: str) -> str:
    head = ("<thead><tr><th scope=\"col\">Name</th><th scope=\"col\" class=\"shep-col-opt\">Built (UTC)</th>"
            f"<th scope=\"col\">Dataset fingerprint{help_button('dataset-fingerprint', 'Dataset fingerprint')}</th>"
            "<th scope=\"col\" class=\"shep-col-opt\">Sources</th><th scope=\"col\" class=\"shep-num\">Train / val</th>"
            f"<th scope=\"col\">In use{help_button('datasets-in-use', 'In use')}</th></tr></thead>")
    body = []
    for name, built, src, tv, use in rows_:
        on = name == selected
        body.append(
            f'<tr class="{"shep-on" if on else ""}" data-key="{e(name)}" tabindex="0"'
            f'{" aria-current=\"true\"" if on else ""}><td class="shep-ds-name shep-w600">{r.name_pieces_html(name)}</td>'
            f'<td class="shep-ds-date shep-nowrap shep-col-opt">{e(built)}</td>'
            f'<td class="shep-nowrap">{fpv(FP[name], f"dataset fingerprint of {name}")}</td>'
            f'<td class="shep-ds-src shep-col-opt">{src}</td><td class="shep-num shep-nowrap">{e(tv)}</td>'
            f'<td class="shep-ds-use">{use}</td></tr>')
    return (f'<div class="shep-tbl-wrap shep-fit"><table class="shep-tbl shep-dstbl shep-fit-wide" '
            f'aria-label="Workspaces">{head}<tbody>{"".join(body)}</tbody></table></div>')


WS_ROWS = [
    ("hpo-2026-11", "2026-11-29 07:58", "HPO 2026-09-01, MONDO 2026-11-03", "2,400 / 600", e("—")),
    ("demo", "2026-11-29 07:42", "none (synthetic)", "200 / 50", ok("in your Training run bar")),
]


def ws_left(content: str, *, count: int, new_ws: str) -> str:
    return (block(panel_hd(f'Workspaces <span class="shep-muted">({count})</span>')
                  + f'<p class="shep-intro">{INTRO}</p>', "shep-ds-header")
            + block(content, "shep-ds-table")
            + ft(new_ws))


def ws_sources_table(rows_) -> str:
    body = "".join(
        f'<tr><td class="shep-w600">{e(role)}</td><td>{ver}</td><td class="shep-nowrap">{fpv(sha, f"{role} digest", False)}</td>'
        f"<td>{how}</td></tr>" for role, ver, sha, how in rows_)
    return ('<div class="shep-tbl-wrap"><table class="shep-tbl shep-ds-srctbl" aria-label="Sources">'
            '<thead><tr><th scope="col">Role</th>'
            f'<th scope="col">Version{hbtn("ds-version")}</th><th scope="col">Digest</th>'
            f'<th scope="col">Acquired</th></tr></thead><tbody>{body}</tbody></table></div>')


WS_SOURCES = [
    ("HPO", "2026-09-01", SHA["hpo"], "Downloaded"),
    ("MONDO", "2026-11-03", SHA["mondo"], "Downloaded"),
    ("Disease annotations", "2026-09-02", SHA["hpoa"], "Downloaded"),
    ("Gene annotations", grey("Not declared"), SHA["g2p"], "From the import folder"),
]


def ws_details(*, new: bool = False) -> str:
    marks = r.dataset_marks_html({"dataset_record": {"origin": "files", "binding": "verified"}})
    top = (f'<p class="shep-ds-lead">{ok("New: your build published it.")}</p>' if new else "")
    kv = r.summary_list([
        ("Dataset fingerprint", fpv(FP["hpo-2026-11"], "dataset fingerprint of hpo-2026-11")),
        ("Diseases (train / val)", "1,912 / 337"),
        ("Allocation seed", "42"),
        ("Feature seed", "20260909"),
        ("Fine-tune tasks", 'Disease<span class="shep-ds-sub2">Gene and Patients-like-me need a '
                            "functional fixture.</span>"),
    ])
    sources = (f'<div class="shep-ds-versions"><div class="shep-ds-vt">Sources '
               f'<span class="shep-muted">(4)</span></div>{ws_sources_table(WS_SOURCES)}</div>')
    manifest = ('<details class="shep-more shep-ds-manifest"><summary>Manifest contents (7 files) ›'
                "</summary></details>")
    versions = ('<div class="shep-ds-versions"><div class="shep-ds-vt">Data versions '
                '<span class="shep-muted">(0)</span></div><div class="shep-reason"><span>No data version '
                "is mapped against this workspace’s graph yet. Import one in Evaluation data.</span></div></div>")
    head = block(panel_hd("Selected workspace", marks=marks), "shep-ds-details-hd")
    body = scroll(top + kv + manifest + sources + versions, "shep-ds-details")
    foot = ft(btn("Use for training ›", "primary", eid="shep-ds-use")
              + note("Selects it in your Training run bar, for this browser tab only, and opens Training."))
    return head + body + foot


def state_ws_zero() -> str:
    left = ws_left(f'<div class="shep-ds-empty">{notice(WORKSPACES_ROOT_NOTICE)}</div>', count=0,
                   new_ws=btn("New workspace…", eid="shep-ds-new", disabled=True)
                   + ft_note(phrase(WORKSPACES_ROOT_NOTICE, "shep-ds-new")))
    right = (block(panel_hd("Selected workspace"), "shep-ds-details-hd")
             + scroll('<p class="shep-empty">A workspace’s details show here once the list holds one.</p>',
                      "shep-ds-details")
             + ft(btn("Use for training ›", "primary", eid="shep-ds-use", disabled=True)
                  + ft_note(phrase(WORKSPACES_ROOT_NOTICE, "shep-ds-use"))))
    return page("Workspaces", left, right)


def state_ws_empty() -> str:
    empty = ('<div class="shep-ds-empty"><div class="shep-empty"><p>No workspace in this folder yet.</p>'
             "<p>Next, build one from the four source files with New workspace.</p></div></div>")
    left = ws_left(empty, count=0, new_ws=btn("New workspace…", eid="shep-ds-new"))
    right = (block(panel_hd("Selected workspace"), "shep-ds-details-hd")
             + scroll('<p class="shep-empty">A workspace’s details show here once the list holds one.</p>',
                      "shep-ds-details")
             + ft(btn("Use for training ›", "primary", eid="shep-ds-use", disabled=True)
                  + ft_note(need("no workspace is listed yet"))))
    return page("Workspaces", left, right)


def state_ws_list() -> str:
    left = ws_left(ws_table(WS_ROWS, "hpo-2026-11"), count=2, new_ws=btn("New workspace…", eid="shep-ds-new"))
    return page("Workspaces", left, ws_details())


# ---- the build form, in the details' place ----------------------------------
def source_pick(key: str, label: str, value: str, *, placeholder: str = "", info: str = "") -> str:
    return dropdown(f"shep-ds-pick-{key}", label, value, placeholder=placeholder, info=info,
                    width="shep-ds-pick")


def build_form(*, name: str = "hpo-2026-11", name_info: str = "", mondo: str = "",
               disabled: bool = False) -> str:
    picks = "".join([
        source_pick("hpo", "HPO", "2026-09-01 · 3c9a1f0e2b7d"),
        source_pick("mondo", "MONDO", mondo, placeholder="Choose one of 2 files",
                    info="" if mondo else "Two files are ready: choose one. A build never picks for you."),
        source_pick("phenotype_hpoa", "Disease annotations", "2026-09-02 · a1b2c3d4e5f6"),
        source_pick("genes_to_phenotype", "Gene annotations", "Not declared · 8d21f0aa9c33"),
    ])
    nums = "".join([
        number("shep-ds-train", "Train samples", "2400"),
        number("shep-ds-val", "Val samples", "600"),
        number("shep-ds-frac", "Val diseases", "0.15"),
        number("shep-ds-seed", "Sample seed", "42"),
        number("shep-ds-dim", "Feature size", "128"),
    ])
    name_box = textbox("shep-ds-name", "Name", name, info=name_info or
                       "A new name: letters, digits, “-” and “_”. Nothing is replaced.")
    return (
        name_box
        + f'<div class="shep-ds-vt shep-ds-gt">Source files</div>'
        + row(picks, "shep-ds-picks shep-fields")
        + f'<div class="shep-ds-vt shep-ds-gt">Samples</div>'
        + row(nums, "shep-ds-nums shep-fields")
        + '<p class="shep-ds-sub2 shep-ds-gnote">Checked by the same rules as the command line. '
          "How many the graph can hold is known once it is built.</p>")


def form_panel(body: str, foot: str, *, title: str = "New workspace", right: str = "from four source files"
               ) -> str:
    # A form's region is a column of Gradio blocks, as Gradio draws a form (its widgets are blocks
    # of their own; the words between them are gr.HTML blocks).
    return (block(panel_hd(title, right), "shep-ds-details-hd")
            + column(_formed(body), "shep-ds-scroll shep-ds-form shep-form-dense", "shep-ds-details")
            + foot)


def _formed(body: str) -> str:
    """The form's content as Gradio draws it: each widget a block of its own, the words between
    them gr.HTML blocks."""
    out, pos = [], 0
    for m in re.finditer(r'<(?:div|fieldset) id="shep-ds-[\w-]+" class="block (?!shep-html)|<div class="row ', body):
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


def state_ws_form() -> str:
    left = ws_left(ws_table(WS_ROWS, ""), count=2, new_ws=btn("New workspace…", eid="shep-ds-new"))
    foot = ft(btn("Build workspace", "primary", eid="shep-ds-build", disabled=True)
              + btn("Close", eid="shep-ds-close")
              + ft_note(need("choose a MONDO file first")))
    return page("Workspaces", left, form_panel(build_form(), foot))


def state_ws_form_refused() -> str:
    left = ws_left(ws_table(WS_ROWS, ""), count=2, new_ws=btn("New workspace…", eid="shep-ds-new"))
    body = build_form(name="demo", mondo="2026-11-03 · 4f1c2e9a07bd",
                      name_info=err("A workspace named demo exists. Choose a new name.").replace(
                          "shep-st ", "shep-st shep-ds-fielderr "))
    foot = ft(btn("Build workspace", "primary", eid="shep-ds-build", disabled=True)
              + btn("Close", eid="shep-ds-close")
              + ft_note(need("choose a new name")))
    return page("Workspaces", left, form_panel(body, foot))


STAGES = ["Load MONDO", "Load HPO", "Read the annotations", "Build the graph", "Write the files",
          "Check the workspace", "Publish"]


def stages(done: int, current: str = "running", why: str = "") -> str:
    items = []
    for i, s in enumerate(STAGES):
        if i < done:
            mark = ok(s)
        elif i == done:
            mark = {"running": running(s), "failed": err(s), "cancelled": grey(s)}[current]
        else:
            mark = f'<span class="shep-ds-wait">{e(s)}</span>'
        items.append(f"<li>{mark}</li>")
    return f'<ol class="shep-ds-stages" aria-label="Build stages">{"".join(items)}</ol>'


def build_inputs() -> str:
    return r.summary_list([
        ("Name", "hpo-2026-11"),
        ("Started (UTC)", "2026-11-29 07:52"),
        ("HPO", f'2026-09-01 {fpv(SHA["hpo"], "", False)}'),
        ("MONDO", f'2026-11-03 {fpv(SHA["mondo"], "", False)}'),
        ("Disease annotations", f'2026-09-02 {fpv(SHA["hpoa"], "", False)}'),
        ("Gene annotations", f'{grey("Not declared")} {fpv(SHA["g2p"], "", False)}'),
        ("Samples (train / val)", "2,400 / 600"),
    ])


def state_ws_running() -> str:
    left = ws_left(ws_table(WS_ROWS, ""), count=2, new_ws=btn("New workspace…", eid="shep-ds-new", disabled=True)
                   + ft_note(need("a workspace build is running")))
    body = (stages(2)
            + '<p class="shep-ds-sub2">It runs on the server: leaving or refreshing this page does not '
              "stop it. Nothing is listed until it is checked and published.</p>"
            + '<div class="shep-ds-vt shep-ds-gt">Built from</div>' + build_inputs())
    foot = ft(btn("Cancel build", eid="shep-ds-cancel") + note("Removes its unfinished files. Nothing is listed."))
    return page("Workspaces", left, form_panel(body, foot, title="Workspace build", right="the latest build"))


LONG_BUILD_ERROR = ("The graph holds 1,912 training diseases, and 2,400 train samples need at least "
                    "2,914 under the allocation rule.")


def state_ws_failed() -> str:
    left = ws_left(ws_table(WS_ROWS, ""), count=2, new_ws=btn("New workspace…", eid="shep-ds-new"))
    body = (state_notice("error", "Not built: too few training diseases for 2,400 samples.",
                         then="Nothing was published. Lower the train samples, then build again.",
                         rows=[("Stage", "Write the files: the sample allocation"),
                               ("Why", e(LONG_BUILD_ERROR)),
                               ("Rule", "the allocation rule the command line applies"),
                               ("Log", '<button type="button" class="shep-link">Open the build log ›</button>')])
            + build_form(mondo="2026-11-03 · 4f1c2e9a07bd").replace(
                'value="2400"', 'value="2400" aria-invalid="true"'))
    foot = ft(btn("Build again", "primary", eid="shep-ds-build") + btn("Close", eid="shep-ds-close"))
    return page("Workspaces", left, form_panel(body, foot, title="Workspace build", right="the latest build"))


def state_ws_interrupted() -> str:
    left = ws_left(ws_table(WS_ROWS, ""), count=2, new_ws=btn("New workspace…", eid="shep-ds-new"))
    body = (state_notice("neutral", "Interrupted when the service stopped.",
                         then="Nothing was published. The form keeps its values.")
            + build_form(mondo="2026-11-03 · 4f1c2e9a07bd"))
    foot = ft(btn("Build again", "primary", eid="shep-ds-build") + btn("Close", eid="shep-ds-close"))
    return page("Workspaces", left, form_panel(body, foot, title="Workspace build", right="the latest build"))


def state_ws_done() -> str:
    rows_ = [WS_ROWS[0], WS_ROWS[1]]
    left = ws_left(ws_table(rows_, "hpo-2026-11"), count=2, new_ws=btn("New workspace…", eid="shep-ds-new"))
    return page("Workspaces", left, ws_details(new=True))


# =============================================================================
# Sources
# =============================================================================
def src_left(content: str, foot: str, *, count: str = "") -> str:
    return (block(panel_hd("Source files", "kept once by their content")
                  + '<p class="shep-intro">The four files a workspace is built from, on the server.</p>',
                  "shep-ds-header")
            + block(content, "shep-ds-table") + foot)


def src_table(rows_: list, selected: str, *, disabled: bool = False) -> str:
    head = ('<thead><tr><th scope="col" class="shep-ds-ck">Get</th><th scope="col">Role</th>'
            f'<th scope="col">Ready to build{hbtn("ds-check")}</th>'
            f'<th scope="col">Version{hbtn("ds-version")}</th></tr></thead>')
    body = []
    for key, name, fname, _ in ROLES:
        checked, ready, newest = rows_[key]
        on = key == selected
        body.append(
            f'<tr class="{"shep-on" if on else ""}" data-key="{key}" tabindex="0"{" aria-current=\"true\"" if on else ""}>'
            f'<td class="shep-ds-ck">{checkbox(key, f"Get {name}", checked, disabled)}</td>'
            f'<td><span class="shep-w600">{e(name)}</span> <span class="shep-muted shep-ds-file">{e(fname)}</span></td>'
            f'<td>{ready}</td><td class="shep-nowrap">{newest}</td></tr>')
    return (f'<div class="shep-tbl-wrap"><table class="shep-tbl shep-ds-roles" aria-label="Source files">'
            f'{head}<tbody>{"".join(body)}</tbody></table></div>')


ACQUIRED = {
    "hpo": (False, ok("1 file"), "2026-09-01"),
    "mondo": (False, ok("1 file") + ' <span class="shep-muted shep-nowrap">+1 not checked</span>', "2026-11-03"),
    "phenotype_hpoa": (False, ok("2 files"), "2026-09-02"),
    "genes_to_phenotype": (False, ok("1 file"), grey("Not declared")),
}


def _whole_date(words: str) -> str:
    """A date kept whole at the end of its words ("Downloaded 2026-11-29")."""
    return re.sub(r"(\d{4}-\d{2}-\d{2})", r'<span class="shep-nowrap">\1</span>', words)


def files_table(rows_) -> str:
    body = "".join(
        f'<tr><td class="shep-nowrap">{fpv(sha, "file digest")}</td><td class="shep-nowrap">{ver}</td>'
        f'<td class="shep-nowrap">{check}</td><td>{_whole_date(how)}</td></tr>' for sha, ver, check, how in rows_)
    return ('<div class="shep-tbl-wrap"><table class="shep-tbl shep-ds-files" aria-label="Files">'
            '<thead><tr><th scope="col">Digest</th>'
            f'<th scope="col" class="shep-nowrap">Version{hbtn("ds-version")}</th><th scope="col" class="shep-nowrap">Check{hbtn("ds-check")}</th>'
            f'<th scope="col">Acquired</th></tr></thead><tbody>{body}</tbody></table></div>')


def add_group(*, source: str = "This computer", disabled: bool = False, lock: bool = False,
              sending: str = "", role: str = "MONDO") -> str:
    seg = segmented("shep-ds-from", "From", ("This computer", "Import folder"), source, show_label=True,
                    disabled=disabled, classes="shep-seg-whole")
    if source == "This computer":
        pick = btn("Choose a file…", eid="shep-ds-choose", disabled=disabled or bool(sending), lock=lock)
        info = f"Up to {'1 GB' if role == 'MONDO' else '250 MB'}. Checked as {role} before it is kept."
    else:
        pick = (dropdown("shep-ds-intake", "File in the import folder", "mondo-2026-11-03.obo · 53.4 MB",
                         disabled=disabled, width="shep-ds-pick")
                + btn("Add", eid="shep-ds-add", disabled=disabled, lock=lock))
        info = f"Copied, never moved. Checked as {role} before it is kept."
    out = (f'<div class="shep-ds-vt shep-ds-gt">Add a file</div>'
           + row(seg + pick, "shep-bar shep-ds-addbar")
           + f'<p class="shep-ds-sub2">{e(info)}</p>')
    if sending:
        out += sending
    return out


def src_details(key: str, files: list, *, add: str = "", lock: bool = False, empty: str = "") -> str:
    name = next(n for k, n, _, _ in ROLES if k == key)
    what = next(w for k, _, _, w in ROLES if k == key)
    fname = next(f for k, _, f, _ in ROLES if k == key)
    change = ('<button type="button" class="shep-link"' + (" disabled" if lock else "")
              + f'>{"🔒 " if lock else ""}Change source…</button>')
    src = r.summary_list([
        ("Configured source", f"{r.token_html(URL[key])}"
                              + (f'<span class="shep-ds-sub2">then {e(URL2[key])} if that fails. '
                                 f"Built-in. {change}</span>" if key in URL2 else
                                 f'<span class="shep-ds-sub2">Built-in. {change}</span>')),
    ])
    files_html = (f'<div class="shep-ds-versions"><div class="shep-ds-vt">Files '
                  f'<span class="shep-muted">({len(files)})</span></div>'
                  + (files_table(files) if files else f'<p class="shep-empty">{e(empty)}</p>') + "</div>")
    head = block(panel_hd("Selected source"), "shep-ds-details-hd")
    body = scroll(f'<p class="shep-ds-what">{e(what)}</p>' + src + files_html + add, "shep-ds-details")
    return head + body


MONDO_FILES = [
    (SHA["mondo"], "2026-11-03", ok("Ready to build"), "Downloaded 2026-11-29"),
    (SHA["mondo-x"], r.status_mark("neutral", r.UNKNOWN),
     grey("Not checked") + " " + btn("Check", size="sm", eid="shep-ds-adopt"), grey("Origin unknown")),
]


def src_foot(*, n: int, disabled: bool = False, reason: str = "", lock: bool = False, extra: str = "",
             label: str = "") -> str:
    words = label or ("Get" if n == 0 else f"Get {n} file{'' if n == 1 else 's'}")
    return ft(btn(words, "primary", eid="shep-ds-download", disabled=disabled, lock=lock) + extra
              + (ft_note(reason) if reason else ""))


def state_src_zero() -> str:
    left = src_left(f'<div class="shep-ds-empty">{notice(SOURCES_DIR_NOTICE)}</div>',
                    src_foot(n=0, disabled=True, reason=phrase(SOURCES_DIR_NOTICE, "shep-ds-download")))
    right = (block(panel_hd("Selected source"), "shep-ds-details-hd")
             + scroll('<p class="shep-empty">A source’s files and where it comes from show here.</p>',
                      "shep-ds-details"))
    return page("Sources", left, right)


def state_src_empty() -> str:
    rows_ = {k: (True, grey("None yet"), e("—")) for k, *_ in ROLES}
    left = src_left(src_table(rows_, "mondo"), src_foot(
        n=4, reason='<span class="shep-note">From each configured source, one after another.</span>'))
    right = src_details("mondo", [], add=add_group(), empty="None yet. Get it, or add one below.")
    return page("Sources", left, right)


def state_src_acquired() -> str:
    left = src_left(src_table(ACQUIRED, "mondo"), src_foot(
        n=0, disabled=True, reason=need("tick a file to get")))
    right = src_details("mondo", MONDO_FILES, add=add_group(source="Import folder"))
    return page("Sources", left, right)


def state_src_done() -> str:
    left = src_left(src_table(ACQUIRED, "phenotype_hpoa"), src_foot(
        n=0, disabled=True, extra=ft_note(ok("Downloaded 2 files at 07:44 UTC."))))
    right = src_details("phenotype_hpoa", [
        (SHA["hpoa"], "2026-09-02", ok("Ready to build"), "Downloaded 2026-11-29"),
        (SHA["hpoa-old"], "2026-06-01", ok("Ready to build"), "From this computer 2026-10-30"),
    ], add=add_group(role="Disease annotations"))
    return page("Sources", left, right)


def state_src_running(unknown_total: bool = False) -> str:
    if unknown_total:
        rows_ = dict(ACQUIRED)
        rows_["mondo"] = (True, ok("1 file") + ' <span class="shep-muted">new, 07:46 UTC</span>', "2026-11-03")
        rows_["genes_to_phenotype"] = (True, running("12.1 MB received"), e("—"))
        sel, job = "genes_to_phenotype", running("Downloading 2 of 2: Gene annotations")
        files = []
        empty = "None yet: the download is under way."
    else:
        rows_ = dict(ACQUIRED)
        rows_["mondo"] = (True, running("23.4 of 53.4 MB") + bar(43.8), e("—"))
        rows_["genes_to_phenotype"] = (True, '<span class="shep-ds-wait">Waiting</span>', e("—"))
        sel, job = "mondo", running("Downloading 1 of 2: MONDO")
        files, empty = [], "None yet: the download is under way."
    left = src_left(src_table(rows_, sel, disabled=True), ft(
        btn("Get", "primary", eid="shep-ds-download", disabled=True)
        + btn("Cancel download", eid="shep-ds-cancel")
        + ft_note(f'<span class="shep-ds-job">{job}</span>')))
    if unknown_total:
        right = src_details("genes_to_phenotype", [], empty=empty,
                            add=add_group(disabled=True, role="Gene annotations")
                            + ft_note(need("a source download is running")))
    else:
        right = src_details("mondo", files, empty=empty,
                            add=add_group(disabled=True) + ft_note(need("a source download is running")))
    return page("Sources", left, right)


LONG_SRC_ERROR = ("The server answered 200 with an HTML page of 35.8 MB, not an ontology file: the "
                  "address may point to a sign-in or error page.")


def state_src_failed() -> str:
    rows_ = dict(ACQUIRED)
    rows_["mondo"] = (True, err("Not kept"), e("—"))
    rows_["genes_to_phenotype"] = (False, ok("1 file") + ' <span class="shep-muted">new, 07:47 UTC</span>',
                                   grey("Not declared"))
    left = src_left(src_table(rows_, "mondo"), ft(
        btn("Retry MONDO", "primary", eid="shep-ds-download")
        + ft_note(f'<span class="shep-ds-job">{err("Download ended: 1 of 2 files not kept.")}</span>')))
    fail = state_notice(
        "error", "Not kept: the file is an HTML page, not an ontology.",
        then="Retry, change the source, or add the file from this computer.",
        rows=[("Reached", "Received, every byte: 35.8 MB"), ("Refused at", "Format checked"),
              ("Why", e(LONG_SRC_ERROR)), ("Asked", r.token_html(URL["mondo"])),
              ("Answered by", r.token_html("https://github.com/monarch-initiative/mondo/releases/download/"
                                           "v2026-11-03/mondo.obo")),
              ("Then", "Not tried: the first address answered with a whole file, and a file that "
                       "fails its check is not followed by the next address.")])
    right = src_details("mondo", [], add=fail + add_group(), empty="None yet.")
    return page("Sources", left, right)


def state_src_cancelled() -> str:
    rows_ = dict(ACQUIRED)
    rows_["mondo"] = (True, grey("Cancelled at 23.4 MB"), e("—"))
    left = src_left(src_table(rows_, "mondo"), src_foot(
        n=1, extra=ft_note(f'<span class="shep-ds-job">{grey("Cancelled at 07:45 UTC. Nothing was kept.")}</span>')))
    right = src_details("mondo", [MONDO_FILES[0]], add=add_group())
    return page("Sources", left, right)


def state_src_interrupted() -> str:
    rows_ = dict(ACQUIRED)
    rows_["mondo"] = (True, grey("Interrupted at 1.2 MB"), e("—"))
    left = src_left(src_table(rows_, "mondo"), src_foot(
        n=1, extra=ft_note(f'<span class="shep-ds-job">'
                           f'{grey("Interrupted when the service stopped. Nothing was kept.")}</span>')))
    right = src_details("mondo", [MONDO_FILES[0]], add=add_group())
    return page("Sources", left, right)


SENT_ERROR = "The file holds no MONDO term: it reads as another ontology, not MONDO."


def state_src_sent_failed() -> str:
    rows_ = dict(ACQUIRED)
    rows_["mondo"] = (False, f'<div class="shep-ds-cell">{ok("1 file")}</div>'
                             f'<div class="shep-ds-cell">{err("Not kept")}</div>', "2026-11-03")
    left = src_left(src_table(rows_, "mondo"), ft(
        btn("Get", "primary", eid="shep-ds-download", disabled=True)
        + ft_note(need("tick a file to get"))
        + ft_note(f'<span class="shep-ds-job">{err("Get ended: 1 of 1 file not kept.")}</span>')))
    fail = state_notice(
        "error", "Not kept. The file holds no MONDO term.",
        then="Send the file again from this computer.",
        rows=[("Reached", "Format checked: 12.0 MB"), ("Why", e(SENT_ERROR))])
    right = src_details("mondo", [MONDO_FILES[0]], add=fail + add_group())
    return page("Sources", left, right)


def state_src_upload() -> str:
    left = src_left(src_table(ACQUIRED, "mondo"), src_foot(
        n=0, disabled=True, reason=need("tick a file to get")))
    # 2026-11-29 (GUI lane, G4): the words the built control draws (`file_intake`): the lead
    # naming the file, the bar with its figures, "Keep this page open until the file is sent."
    # and Cancel sending; that a sent file is checked by Get is said by its row once it is sent.
    sending = (f'<p class="shep-ds-lead shep-ds-send">{running("Sending mondo-2026-11-03.obo")}</p>'
               f'<p class="shep-ds-sub2">{bar(58.4)} 31.2 of 53.4 MB</p>'
               + '<p class="shep-ds-sub2">Keep this page open until the file is sent.</p>'
               + row(btn("Cancel sending", eid="shep-ds-cancel-send"), "shep-bar"))
    right = src_details("mondo", MONDO_FILES, add=add_group(sending=sending))
    return page("Sources", left, right)


def state_src_readonly() -> str:
    left = src_left(src_table(ACQUIRED, "mondo", disabled=True), src_foot(
        n=0, disabled=True, lock=True,
        reason=f'<p class="shep-reason shep-why-line"><span aria-hidden="true">🔒</span>'
               f'<span class="shep-nb-text">{r.reason_phrase("d8", control="shep-ds-download")}</span></p>'))
    files = [(SHA["mondo"], "2026-11-03", ok("Ready to build"), "Downloaded 2026-11-29"),
             (SHA["mondo-x"], r.status_mark("neutral", r.UNKNOWN), grey("Not checked"), grey("Origin unknown"))]
    right = src_details("mondo", files, lock=True, add=add_group(disabled=True, lock=True))
    return page("Sources", left, right)


# =============================================================================
# Evaluation data
# =============================================================================
VERSIONS = [
    ("mygene2-2026-10", "Supplied cohort version", "research_selection", "398 cases", "2026-11-20"),
    ("hpo-2026-11-val", "Generated split", "val", "600 cases", "2026-11-29"),
    ("kg-edges-test-1", "KG edge set", "test", "11,872 edges", "2026-11-29"),
]


def ev_table(selected: str, rows_=VERSIONS, ws: str = "hpo-2026-11") -> str:
    if not rows_:
        return (f'<div class="shep-ds-empty"><p class="shep-empty">No version is mapped against {e(ws)}’s '
                "graph yet. Import one with Import version.</p></div>")
    body = "".join(
        f'<tr class="{"shep-on" if v == selected else ""}" data-key="{e(v)}" tabindex="0"'
        f'{" aria-current=\"true\"" if v == selected else ""}><td class="shep-w600 shep-nowrap">{e(v)}</td>'
        f"<td class=\"shep-nowrap\">{e(k)}</td><td>{r.ident_html(role)}</td><td class=\"shep-num shep-nowrap\">{e(n)}</td>"
        f'<td class="shep-nowrap shep-col-opt">{e(d)}</td></tr>' for v, k, role, n, d in rows_)
    return ('<div class="shep-tbl-wrap shep-fit"><table class="shep-tbl shep-ds-evtbl shep-fit-wide" '
            'aria-label="Data versions"><thead><tr><th scope="col">Version</th><th scope="col">Kind</th>'
            '<th scope="col">Role</th><th scope="col" class="shep-num">Size</th>'
            f'<th scope="col" class="shep-col-opt">Imported (UTC)</th></tr></thead><tbody>{body}</tbody></table></div>')


def ev_left(content: str, *, count: int, import_btn: str, ws: str = "hpo-2026-11") -> str:
    pick = dropdown("shep-ds-ev-ws", "Workspace", ws, width="shep-w-name")
    return (block(panel_hd(f'Data versions <span class="shep-muted">({count})</span>', "in the results registry")
                  , "shep-ds-header")
            + row(pick, "shep-ds-evws shep-fields")
            + block(f'<p class="shep-intro shep-ds-evintro">dataset fingerprint '
                    f'{r.fingerprint_value(FP[ws], what="dataset fingerprint", copy=False)}. '
                    "The versions mapped against its graph: Test measures a model on one of them.</p>"
                    + content, "shep-ds-table")
            + ft(import_btn))


def ev_details(version: str, *, back: bool = False, new: bool = False) -> str:
    v = next(x for x in VERSIONS if x[0] == version)
    kv = r.summary_list([
        ("Kind", e(v[1])),
        ("Role", r.ident_html(v[2])),
        ("Cases", "398 kept of 412 read"),
        ("Manifest", fpv(SHA["manifest"], "manifest digest")),
        ("Workspace", "hpo-2026-11, the one chosen on the left"),
        ("Source file", r.ident_html("mygene2-2026-10.json")),
        ("Measures", "Disease ranking"),
    ])
    top = f'<p class="shep-ds-lead">{ok("Imported at 08:03 UTC.")}</p>' if new else ""
    head = block(panel_hd("Selected version"), "shep-ds-details-hd")
    body = scroll(top + kv + '<details class="shep-more"><summary>Rejected cases (14) ›</summary></details>',
                  "shep-ds-details")
    if back:
        foot = ft(btn("Back to Test ›", "primary", eid="shep-ds-back")
                  + note("Returns to Test with this version chosen."))
    else:
        foot = ft(btn("Open in Test ›", "primary", eid="shep-ds-open")
                  + note("Opens Test with this workspace and version chosen."))
    return head + body + foot


def state_ev_zero() -> str:
    left = (block(panel_hd('Data versions <span class="shep-muted">(0)</span>'), "shep-ds-header")
            + block(f'<div class="shep-ds-empty">{notice(REGISTRY_NOTICE)}</div>', "shep-ds-table")
            + ft(btn("Import version…", eid="shep-ds-import", disabled=True)
                 + ft_note(phrase(REGISTRY_NOTICE, "shep-ds-import"))))
    right = (block(panel_hd("Selected version"), "shep-ds-details-hd")
             + scroll('<p class="shep-empty">A version’s details show here once the registry lists one.</p>',
                      "shep-ds-details"))
    return page("Evaluation data", left, right)


def state_ev_list() -> str:
    left = ev_left(ev_table("mygene2-2026-10"), count=3, import_btn=btn("Import version…", eid="shep-ds-import"))
    return page("Evaluation data", left, ev_details("mygene2-2026-10"))


def import_form(kind: str, *, preview: str = "", label: str = "mygene2-2026-10", role: str = "research_selection",
                checkpoint: str = "") -> str:
    seg = segmented("shep-ds-kind", "Kind", ("Supplied cohort version", "Generated split", "KG edge set"), kind,
                    show_label=True, classes="shep-seg-whole")
    if kind == "Supplied cohort version":
        fields = (row(segmented("shep-ds-cfrom", "Case file from", ("Import folder", "This computer"),
                                "Import folder", show_label=True)
                      + dropdown("shep-ds-cfile", "Case file", "mygene2-2026-10.json · 1.2 MB",
                                 width="shep-ds-pick"), "shep-fields shep-ds-row")
                  + row(dropdown("shep-ds-role", "Role", role, width="shep-w-name",
                                 info="Its declared purpose, for example research_selection.")
                        + dropdown("shep-ds-policy", "Lost terms", "keep case", width="shep-w-num2"),
                        "shep-fields shep-ds-row"))
    elif kind == "Generated split":
        fields = row(radios("shep-ds-split", "Split", ("train", "val"), "val",
                            info="The workspace’s own samples. A test split is not generated: "
                                 "supply one, or take a KG edge set."),
                     "shep-fields shep-ds-row")
    else:
        fields = (row(dropdown("shep-ds-ckpt", "Checkpoint", checkpoint, disabled=not checkpoint,
                               placeholder="No checkpoint in this workspace", width="shep-ds-pick")
                      , "shep-fields shep-ds-row")
                  + (need("train a base on Research › Training first") if not checkpoint else "")
                  + row(radios("shep-ds-erole", "Role", ("val", "test"), "test"), "shep-fields shep-ds-row"))
    return (seg + fields + textbox("shep-ds-label", "Version label", label,
                                   info="A new label. The registry never replaces one.")
            + row(btn("Preview", eid="shep-ds-preview", disabled=(kind == "KG edge set" and not checkpoint)),
                  "shep-bar")
            + preview)


def preview_block(stale: bool = False) -> str:
    kv = r.summary_list([
        ("Workspace", f'hpo-2026-11 {fpv(FP["hpo-2026-11"], "", False)}'),
        ("Kind and role", f'Supplied cohort version, {r.ident_html("research_selection")}'),
        ("Source", f'{r.ident_html("mygene2-2026-10.json")} {fpv(SHA["cases"], "", False)}'),
        ("Cases", "412 read, 398 kept"),
        ("Rejected", '14 <details class="shep-more shep-ds-inline"><summary>Which and why ›</summary></details>'),
        ("Unmapped terms", '37 in 21 cases, kept as lost terms '
                           '<details class="shep-more shep-ds-inline"><summary>Which ›</summary></details>'),
    ])
    warn_ = (state_notice("warn", "This preview no longer matches the form. The workspace was changed to "
                               "demo after it was made, so its cases would bind to another graph.")
             if stale else "")
    return (f'<div class="shep-ds-preview"><div class="shep-ds-vt shep-ds-gt">Preview</div>{warn_}{kv}</div>')


def ev_form_panel(body: str, foot: str) -> str:
    return form_panel(body, foot, title="Import a version", right="into the results registry")


def state_ev_form() -> str:
    left = ev_left(ev_table(""), count=3, import_btn=btn("Import version…", eid="shep-ds-import"))
    foot = ft(btn("Import", "primary", eid="shep-ds-commit", disabled=True) + btn("Close", eid="shep-ds-close")
              + ft_note(need("preview first")))
    return page("Evaluation data", left, ev_form_panel(import_form("Supplied cohort version"), foot))


def state_ev_preview() -> str:
    left = ev_left(ev_table(""), count=3, import_btn=btn("Import version…", eid="shep-ds-import"))
    foot = ft(btn("Import", "primary", eid="shep-ds-commit") + btn("Close", eid="shep-ds-close")
              + ft_note('<span class="shep-note">Writes this preview’s 398 cases as '
                        '<span class="shep-nowrap">mygene2-2026-10</span>. Nothing is written before.</span>'))
    return page("Evaluation data", left, ev_form_panel(import_form("Supplied cohort version", preview=preview_block()), foot))


def state_ev_stale() -> str:
    left = ev_left(ev_table("", rows_=[], ws="demo"), count=0, ws="demo",
                   import_btn=btn("Import version…", eid="shep-ds-import"))
    left = left.replace("Mapped against this workspace’s graph. Test measures a model on one of them.",
                        "Mapped against this workspace’s graph. Test measures a model on one of them.")
    foot = ft(btn("Import", "primary", eid="shep-ds-commit", disabled=True) + btn("Close", eid="shep-ds-close")
              + ft_note(need("preview again first")))
    return page("Evaluation data", left,
                ev_form_panel(import_form("Supplied cohort version", preview=preview_block(stale=True)), foot))


def state_ev_edges() -> str:
    left = ev_left(ev_table(""), count=3, import_btn=btn("Import version…", eid="shep-ds-import"))
    foot = ft(btn("Import", "primary", eid="shep-ds-commit", disabled=True) + btn("Close", eid="shep-ds-close")
              + ft_note(need("preview first")))
    body = import_form("KG edge set", label="kg-edges-test-2", checkpoint="")
    return page("Evaluation data", left, ev_form_panel(body, foot))


def state_ev_generated() -> str:
    left = ev_left(ev_table(""), count=3, import_btn=btn("Import version…", eid="shep-ds-import"))
    foot = ft(btn("Import", "primary", eid="shep-ds-commit", disabled=True) + btn("Close", eid="shep-ds-close")
              + ft_note(need("preview first")))
    return page("Evaluation data", left, ev_form_panel(import_form("Generated split", label="hpo-2026-11-val2"),
                                                       foot))


def state_ev_done() -> str:
    left = ev_left(ev_table("mygene2-2026-10"), count=3, import_btn=btn("Import version…", eid="shep-ds-import"))
    return page("Evaluation data", left, ev_details("mygene2-2026-10", back=True, new=True))


# =============================================================================
# The states: id -> (captured body, builder, what it shows)
# =============================================================================
STATES = {
    "W1_workspaces_zero": ("first", state_ws_zero),
    "W2_workspaces_empty": ("cfg", state_ws_empty),
    "W3_workspaces_list": ("cfg", state_ws_list),
    "B1_build_form": ("cfg", state_ws_form),
    "B2_build_refused": ("cfg", state_ws_form_refused),
    "B3_build_running": ("cfg", state_ws_running),
    "B4_build_failed_long": ("cfg", state_ws_failed),
    "B5_build_done": ("cfg", state_ws_done),
    "B6_build_interrupted": ("cfg", state_ws_interrupted),
    "S1_sources_zero": ("first", state_src_zero),
    "S2_sources_empty": ("cfg", state_src_empty),
    "S3_sources_acquired": ("cfg", state_src_acquired),
    "S4_sources_running_known": ("cfg", state_src_running),
    "S5_sources_running_unknown": ("cfg", lambda: state_src_running(True)),
    "S6_sources_failed_long": ("cfg", state_src_failed),
    "S7_sources_cancelled": ("cfg", state_src_cancelled),
    "S8_sources_done": ("cfg", state_src_done),
    "S9_sources_sending": ("cfg", state_src_upload),
    "S10_sources_readonly": ("ro", state_src_readonly),
    "S11_sources_interrupted": ("cfg", state_src_interrupted),
    "S12_sources_sent_failed": ("cfg", state_src_sent_failed),
    "E1_eval_zero": ("first", state_ev_zero),
    "E2_eval_list": ("cfg", state_ev_list),
    "E3_eval_form": ("cfg", state_ev_form),
    "E4_eval_preview": ("cfg", state_ev_preview),
    "E5_eval_stale_two_line": ("cfg", state_ev_stale),
    "E6_eval_edges_no_checkpoint": ("cfg", state_ev_edges),
    "E7_eval_generated": ("cfg", state_ev_generated),
    "E8_eval_done_back_to_test": ("cfg", state_ev_done),
}


# =============================================================================
# Assembly
# =============================================================================
def _element(h: str, start: int) -> int:
    """The end of the element whose start tag begins at `start`."""
    tag = re.match(r"<(\w+)", h[start:]).group(1)
    depth = 0
    for m in re.finditer(r"<(/?)(\w+)\b[^>]*?(/?)>", h[start:]):
        if m.group(2) != tag:
            continue
        if m.group(1):
            depth -= 1
        elif not m.group(3):
            depth += 1
        if depth == 0:
            return start + m.end()
    raise ValueError("unclosed element")


def _empty_by_id(h: str, eid: str) -> str:
    """The element of id `eid` kept, its content dropped (another page: hidden, and not part of
    the mockup)."""
    i = h.find(f'id="{eid}"')
    if i < 0:
        return h
    s = h.rfind("<", 0, i)
    end = _element(h, s)
    open_end = h.index(">", s) + 1
    tag = re.match(r"<(\w+)", h[s:]).group(1)
    return h[:open_end] + f"</{tag}>" + h[end:]


def _replace_inner(h: str, eid: str, inner: str) -> str:
    i = h.find(f'id="{eid}"')
    s = h.rfind("<", 0, i)
    end = _element(h, s)
    open_end = h.index(">", s) + 1
    tag = re.match(r"<(\w+)", h[s:]).group(1)
    return h[:open_end] + inner + f"</{tag}>" + h[end:]


def assemble(capture: dict, content: str, title: str) -> str:
    """One state's static page: the captured body with the Datasets page's content replaced, the
    shared style sheets linked (written once by `write_assets`), the dashboard's head scripts
    inline, as the app's head has them."""
    body = re.sub(r"<!---->", "", capture["body"])
    for eid in ("shep-page-training", "shep-page-finetune", "shep-page-test", "shep-page-models",
                "shep-tab-clinical", "shep-tab-settings"):
        body = _empty_by_id(body, eid)
    body = _replace_inner(body, "shep-page-datasets", content)
    scripts = re.sub(r"^<style>.*?</style>", "", dashboard_head(), count=1, flags=re.S)
    links = "".join(f'<link rel="stylesheet" href="assets/{n}">' for n in
                    ("gradio-pre.css", "dashboard.css", "gradio-post.css", "mockup.css"))
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{e(title)}</title>{links}{scripts}</head>\n{body}\n</html>\n")


def write_assets(capture: dict, out: Path) -> None:
    """The style sheets every state links, in the app's cascade order: Gradio's own sheets before
    the dashboard's head, the dashboard's (HELP_CSS, SHELL_CSS, the tab groups' and every page's
    PAGE_CSS, from the code), Gradio's sheets loaded after it, then this round's proposal."""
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


def main() -> None:
    captures, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fonts = out / "fonts"
    fonts.mkdir(exist_ok=True)
    for f in (REPO / "src/webui/static/fonts").glob("*.woff2"):
        shutil.copy2(f, fonts / f.name)
    caps = {k: json.loads((captures / f"capture_{k}.json").read_text()) for k in ("cfg", "first", "ro")}
    write_assets(caps["cfg"], out)
    for state, (cap, fn) in STATES.items():
        page_html = assemble(caps[cap], fn(), f"Datasets mockup: {state}")
        (out / f"{state}.html").write_text(page_html)
    (out / "states.json").write_text(json.dumps(list(STATES)))
    print(f"{len(STATES)} states written to {out}")


if __name__ == "__main__":
    main()
