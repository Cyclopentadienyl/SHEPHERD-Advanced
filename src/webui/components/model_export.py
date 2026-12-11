"""
Research › Evaluate › Models: Export with its workspace…, and the export it starts
==================================================================================
`docs/working/packages/SPEC.md` E.6 and E.7, as amended by I.6.1 and settled by
I.12 (lane P5-M, 2026-12-02). **Export with its workspace…** stands beside Load
in the detail's foot (E.7's foot grid, `models_page.PAGE_CSS`); it opens the
**export aside** in the foot's place (the shared list's ``aside`` column,
`model_list.create_model_list`), the foot hidden while it is shown, as the
confirmation's box is drawn over it. No third panel, no drawer.

**The form** (E.7, I.6.1; I.12 items 5, 23, 30): what always goes (**Model**, its
whole run's files; **Workspace**, "demo, always included",
`package_panel.what_goes_html`); then the three boxes, each a `gr.Checkbox` on the
form's edge with its info and its ▲ lines under it (`package_panel.Box`):
**Include the runs it was trained from** (ticked; its ▲ left-out line unticked and
the ▲ best-weights line when the chosen file's best weights stay here, the owner's
default I.10 Q1: allowed, said; no box for a base, its row's value instead),
**Include its test results and test data** (unticked; its ▲ duty line once
something goes; dimmed with its notice's phrase with no usable results registry)
and **Include the source files**; then **Size** for the boxes as they are,
**Package name** with its rule, and **Transfer folder** by its drive's name and its
own (owner question PKM-07's default, `package_panel.folder_words`), never a path.
Every row is `package_panel`'s builder, from the service's one plan
(`packages.plan_export`) and one check (`packages.check_export`); the first
problem's need, or its phrase, stands beside the dimmed **Export package**
(`package_panel.export_need`, D8 first).

**The job, drawn in the same aside** (E.6, I.12 item 11: the export job's own
header): its stages with the bytes copied and their bar, that it runs on the
server, what it exports, and **Cancel export** with what a cancel removes, which
carries the exact id of the job drawn (`TrainingManager.cancel_job`). Done, "●
Exported at … as …", what was checked, the eject step and "Then, on the other
server: Datasets › Import package…", the ▲ duty line when test results went and
each that stayed by its cause (`package_panel.export_done_html`), until **Close**.
Ended without its package, its lead and next step by the refusal's recorded
reason (`package_panel.export_ended_html`), then the form refilled from the job's
record once, with **Export again** (primary only for a passing cause,
`package_panel.retry_primary`), the form naming the model that record names under
"Export again retries the previous export": its run's words and its file, its
fingerprint, its workspace, and its whole run as what goes, or, where its plan cannot be
read here now, the record's words and that its whole run cannot be verified here now,
why under the dimmed button (`package_panel.retry_html`, BACKLOG 98), never the
selection beside it. The aside is read from the runner's latest export
at every drawing (`package_panel.read_export_job`): a refresh, another page and
back or a restart reattach to the same job (A08), a running export taking the
aside's place on an opening.

**The foot's line** (E.7): what dims **Export with its workspace…** that Load does
not share, its record ("Its record cannot be read here."), its dataset, its run
being trained, the transfer folder's phrase (R-WHY), a data job holding the slot
("A package export is running." and **Show it ›**); the causes it shares with Load
(no model chosen, D8) are said once, by Load's line, which names both
(`model_list.load_reason_html`'s ``also``). Bases can be exported.

**Polling** (E.7): one listener on the shell's slow timer, as Fine-tune and Test
poll their jobs: it works only while Models is shown and the data slot is busy or
was busy at the last tick (memory only, `sources_view.data_slot`), and hands a
change to the aside's one redraw through a hidden component.

**An answer that comes late never draws an older state** (G07; the reviews of aadf4a8,
PK-R1, and of ce5406a): each drawing and the opening take the list's clock's mark before
their reads and are judged by it once they are done (`model_list.ListClock.still_selected`);
one for a selection no longer committed, or begun before a later change of the selection (A,
B, then A again) or a later act on the aside (every handler that writes its state counts
itself, `ListClock.acted`: Close, a box, Export package), writes nothing, the later one's own
drawing following. Every drawing writes the model it shows where the page holds it
(`SHOWN_ID`); **Export package** starts only that model, the one the aside drew and the
selection committed now, and **Export again** the model its ended export recorded, the one
the aside drew, whatever is selected; else nothing starts (`FORM_CHANGED`).

**D8 first in every handler** (`operator_access`), drawn with `chips.gated`; a
read-only viewer gets no aside (E.8: no list, the button locked beside Load's D8
line). **No package byte passes through the browser**: the form names the model by
its listed key and the workspace by its listed name, the service resolves them.

Module: src/webui/components/model_export.py
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

import gradio as gr

from src.api.services import packages
from src.api.services.server_lists import ServerListRefused
from src.api.services.training_manager import training_manager
from src.webui.components import model_list as ml
from src.webui.components import package_panel as pp
from src.webui.components import renderers as r
from src.webui.components import sources_view as sv
from src.webui.components.chips import gated
from src.webui.components.help import help_button
from src.webui.components.workspaces import path_roots, server_words
from src.webui.operator_access import operator_access
from src.webui.shell import plain_html

#: The element ids (SPEC E.7), the page's style sheet and the tests name them.
EXPORT_ID = "shep-mp-export"
NOTE_ID = "shep-mp-export-note"
GO_ID = "shep-mp-export-go"
CLOSE_ID = "shep-mp-export-close"
CANCEL_ID = "shep-mp-export-cancel"
ANCESTORS_ID = "shep-mp-export-ancestors"
RESULTS_ID = "shep-mp-export-results"
SOURCES_ID = "shep-mp-export-sources"
NAME_ID = "shep-mp-export-name"
HANDOFF_ID = "shep-mp-export-handoff"
#: The model the aside shows, as the page holds it: every drawing writes it, and Export
#: package's request carries it (review PK-R1).
SHOWN_ID = "shep-mp-export-model"
#: What the aside shows: nothing (the foot), the form, or the latest export.
CLOSED, FORM, JOB = "closed", "form", "job"
#: Beside the dimmed button while an export runs and the aside shows something else.
SHOW_IT = "Show it ›"
#: Export package's or Export again's refusal when the form it was pressed in is not the one
#: the aside drew, or, Export package's, not for the model the page has selected now (review
#: PK-R1): nothing is started. True once the aside is drawn again after it (the review of
#: ce5406a: "not for the model selected now" stood under the selected model's form).
FORM_CHANGED = "Nothing was started: the form changed as it was sent. Check it, then export again."
SHOW_ACT = "show"
LOOK_ACT = "look"
#: The page the slow tick works for (`shell`'s page id).
PAGE = "models"
#: **Close gives the focus back to the opener** (review UX-8: it fell to the page's body), once
#: the foot is drawn again: Export with its workspace…, or, dimmed (a job holds the data slot),
#: its line's "Show it ›", else Load.
CLOSE_TO_JS = """() => {
  var go = function () {
    var shown = function (x) { return x && !x.disabled && x.getClientRects().length > 0; };
    var opener = document.getElementById('shep-mp-export');
    var show = document.querySelector('#shep-mp-export-note [data-act="show"]');
    var load = document.getElementById('shep-models-research-load');
    var target = shown(opener) ? opener : shown(show) ? show : shown(load) ? load : null;
    if (target) { target.focus({preventScroll: true}); }
  };
  requestAnimationFrame(function () { requestAnimationFrame(go); });
}"""


# =============================================================================
# The foot: Export with its workspace… and its line
# =============================================================================
def _live(item: Mapping[str, Any]) -> bool:
    """Whether a training of this service writes the item's run now (the runner's
    run directories, memory only): its workspace, layout and run by name."""
    try:
        dirs = training_manager.writing_run_dirs()
    except Exception:  # noqa: BLE001 - the start refuses it whatever the foot says
        return False
    return any(d.name == item.get("run") and d.parent.name == item.get("architecture")
               and d.parent.parent.parent.name == item.get("workspace") for d in dirs)


def foot_state(listing: Mapping[str, Any], item: Optional[Mapping[str, Any]], *,
               allowed: bool, slot: Optional[Mapping[str, Any]], place: str
               ) -> Tuple[Dict[str, Any], str]:
    """**Export with its workspace…, as the gated button's fields, and its line**
    (E.7): locked while D8 refuses, with D8's phrase after it, its own (Load's
    is before it: checkpoint A's question 1, the owner's (b) of 2026-12-09, a
    phrase from elsewhere in the bar is not next to it); dimmed with nothing of
    its own while no model is chosen (that cause, Load's too, said once under both
    by the list, `model_list.create_model_list`'s ``shared_with``); else dimmed by its
    own first cause: a record that cannot be read here,
    another dataset than the workspace's, its run being trained now, the transfer
    folder's phrase (not set, or set and not usable: its notice's, keyed to the button;
    a drive only unplugged dims nothing, `package_panel.transfer_notice`), a data job
    holding the slot (with "Show it ›" while that is a package
    export the aside does not show); usable otherwise. A base can be exported."""
    if listing.get("refused") or not allowed:
        return gated(pp.EXPORT_MODEL, False), r.phrase_line("d8", control=EXPORT_ID, lock=True)
    if item is None:
        return gated(pp.EXPORT_MODEL, True, interactive=False), ""
    cause = None
    if item.get("record") != "model":
        cause = packages.NOT_A_MODEL
    elif item.get("trained_on_this_dataset") is False:
        cause = packages.OTHER_DATASET
    elif _live(item):
        cause = packages.LIVE_RUN
    if cause is not None:
        return (gated(pp.EXPORT_MODEL, True, interactive=False),
                r.marked_line("neutral", cause, control=EXPORT_ID))
    # The opener's own rule, Datasets' Export…'s too: a drive only unplugged dims nothing (the
    # aside says it with Look again, review P5-R4).
    notice = pp.transfer_notice()
    if notice is not None:
        return (gated(pp.EXPORT_MODEL, True, interactive=False),
                r.phrase_line(notice, control=EXPORT_ID))
    if slot:
        show = ""
        if slot.get("kind") == pp.EXPORT_KIND and place != JOB:
            show = (f'<button type="button" class="shep-link shep-pk-link" '
                    f'data-act="{SHOW_ACT}">{r.e(SHOW_IT)}</button>')
        return (gated(pp.EXPORT_MODEL, True, interactive=False),
                r.marked_line("neutral", pp.slot_need(slot), after=show, control=EXPORT_ID))
    return gated(pp.EXPORT_MODEL, True), ""


# =============================================================================
# The aside
# =============================================================================
def head_html(title: str, side: str, *, help_key: Optional[str] = None) -> str:
    """The aside's header: its title (with the ⓘ `datasets-package` on the form, I.12
    item 14) and the words at its right."""
    i = help_button(help_key, pp.TOPIC_HELP[help_key][0]) if help_key else ""
    return (f'<div class="shep-panel-hd"><h2>{r.e(title)}{i}</h2>'
            f'<span class="shep-panel-right">{r.e(side)}</span></div>')


def settle(place: Any, job: Optional[Mapping[str, Any]], mine: Any, closed: Any, *,
           allowed: bool, opening: bool) -> str:
    """**What the aside shows now** (E.6, E.7, A08): nothing for a request D8 refuses;
    a running export on an opening (the page shown, the workspace chosen, a model
    picked) and while shown, unless the reader closed it while it ran (review
    P5-R3: Close holds, "Show it ›" brings it back); an ended one while shown, until
    Close, and on an opening when this tab started it; the form while it is open;
    else nothing. `closed` is the tab's one record of what was closed, here or on
    Datasets, each job's own entry (`package_panel.dismissed`, reviews UX-7 and RC-N1)."""
    place = place if place in (CLOSED, FORM, JOB) else CLOSED
    if not allowed:
        return CLOSED
    if job is None:
        return FORM if place == FORM else CLOSED
    job_id = job.get("job_id")
    gone = pp.dismissed(job, closed)
    if pp.busy(job):
        return JOB if place == JOB or (opening and not gone) else place
    if place == JOB and not gone:
        return JOB
    if opening and job_id == mine and not gone:
        return JOB
    return CLOSED if place == JOB else place


def form_of(model: Optional[Mapping[str, Any]], values: Mapping[str, Any]) -> packages.ExportForm:
    """The form exactly as the aside holds it: the model by its workspace's listed name
    and its listed key, the name and the three boxes. A model an export recorded
    (`job_model`, which always names its ``sha256``) keeps that fingerprint, "" when its
    record names none (`ModelChoice.sha256`: Export again retries that model and no other,
    whatever the file at its key holds now); a selected model names none."""
    model = model or {}
    workspace = str(model.get("workspace") or "")
    recorded = model.get("sha256") if isinstance(model.get("sha256"), str) else ""
    return packages.ExportForm(
        workspace=workspace, name=str(values.get("name") or "").strip(),
        include_sources=values.get("sources") is True,
        model=packages.ModelChoice(workspace, str(model.get("key") or ""),
                                   recorded if "sha256" in model else None),
        include_ancestors=values.get("ancestors") is not False,
        include_results=values.get("results") is True)


def plan_for(model: Mapping[str, Any], values: Mapping[str, Any], cached: Any
             ) -> Tuple[Dict[str, Any], Optional[packages.ExportPlan], Optional[str]]:
    """**The service's one plan for the model**, read again only for another model, or
    when the results box asks for test results the plan did not read (the plan holds
    no choice of its own, I.2.1): ``(cache, plan, why)``, `why` the service's words
    when the model or its workspace is not listed (no server path). The model is its
    workspace, its key and the fingerprint Export again keeps (`form_of`), so a retry's plan is
    never a new export's."""
    choice = form_of(model, values).model
    want = (choice.workspace, choice.key, choice.sha256)
    cached = cached if isinstance(cached, Mapping) else {}
    results = values.get("results") is True
    if tuple(cached.get("model") or ()) == want and (cached.get("results") or not results) \
            and (cached.get("plan") is not None or cached.get("why")):
        return dict(cached), cached.get("plan"), cached.get("why")
    try:
        plan = packages.plan_export(form_of(model, {**values, "results": results}))
        why = None
    except ServerListRefused as exc:
        plan, why = None, server_words(str(exc), path_roots())
    return {"model": list(want), "results": results, "plan": plan, "why": why}, plan, why


class Drawn(NamedTuple):
    """What one drawing of the aside says, as updates in `OUTPUTS`' order."""

    updates: Dict[str, Any]
    state: Dict[str, Any]


def _wrap(inner: str) -> str:
    """A row's HTML in the package pieces' wrapper (``.shep-pk``, `style.SHELL_CSS`)."""
    return f'<div class="shep-pk">{inner}</div>' if inner else ""


def _box(shown: bool, interactive: bool, value: Any = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"visible": shown, "interactive": interactive}
    if not interactive:
        out["value"] = False
    elif value is not None:
        out["value"] = value
    return out


def form_parts(model: Mapping[str, Any], plan: Optional[packages.ExportPlan],
               why: Optional[str], values: Mapping[str, Any], *, allowed: bool,
               slot: Optional[Mapping[str, Any]], touched: bool, said: Optional[str],
               again: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """**The form's parts, for one model and the values the aside holds** (E.7,
    I.6.1, I.12): each as the fields of its ``gr.update`` (a box's visibility,
    whether it can be ticked and its value when it cannot; the HTML of each row and
    line), and Export package's with the line beside or under it. `again`: an
    ended export's job, whose retry the button is (Export again, primary only for a
    passing cause); `model` is then the model that job recorded (`job_model`), which the form
    names under "Export again retries the previous export" (`package_panel.retry_html`,
    BACKLOG 98), whatever the page has selected. Without a plan (the model or its workspace not
    listed here now), the service's words of why are the line under the dimmed button."""
    out: Dict[str, Any] = {}
    if plan is None:
        # Export again's form still names the model its export recorded, and that its whole run
        # cannot be verified here now (BACKLOG 98). Why, the service's words, is the line under
        # the dimmed button, as every other cause that dims it is (R-WHY; the review of 0b1ce7c,
        # RV-2: it stood above the form's rows, nothing beside or under the button).
        out["goes"] = pp.retry_html(model) if again is not None else ""
        for name in ("anc", "res", "src"):
            out[name] = {"visible": False}
        for name in ("anc_lines", "res_lines", "src_lines", "size", "name_note", "transfer"):
            out[name] = ""
        out["name"] = {"visible": False}
        out["go"] = {**gated(pp.EXPORT_AGAIN if again else pp.EXPORT_GO, allowed,
                             interactive=False), "visible": True}
        out["line"] = r.marked_line("error", why or r.UNKNOWN, control=GO_ID)
        return out
    workspace = str(model.get("workspace") or "")
    ancestors = values.get("ancestors") is not False
    out["goes"] = pp.what_goes_html(plan, workspace, model=True,
                                    retry=model if again is not None else None)
    box = pp.ancestors_box(plan, ticked=ancestors)
    out["anc"] = _box(box.shown, box.interactive)
    out["anc_lines"] = (box.html if box.shown else
                        r.summary_list([("Trained from", box.html)], classes="shep-pk-kv"))
    if not box.shown:
        ancestors = True
    res = pp.results_box(plan, ancestors=ancestors, ticked=values.get("results") is True,
                         control=RESULTS_ID)
    out["res"] = _box(res.shown, res.interactive)
    results = values.get("results") is True and res.interactive
    out["res_lines"] = res.html
    src = pp.sources_box(plan, control=SOURCES_ID)
    out["src"] = _box(src.shown, src.interactive)
    sources = values.get("sources") is True and src.interactive
    out["src_lines"] = src.html
    out["size"] = _wrap(r.summary_list(
        [pp.size_row(plan, sources=sources, ancestors=ancestors, results=results)],
        classes="shep-pk-kv"))
    form = form_of(model, {**values, "ancestors": ancestors, "results": results,
                           "sources": sources})
    problems = packages.check_export(form, plan)
    out["name"] = {"visible": True}
    out["name_note"] = pp.name_note_html(problems, touched)
    out["transfer"] = _wrap(r.summary_list([pp.transfer_row(plan)], classes="shep-pk-kv"))
    usable, line = pp.export_need(problems, access={"allowed": allowed}, slot=slot,
                                  control=GO_ID, name=form.name)
    label = pp.EXPORT_AGAIN if again else pp.EXPORT_GO
    variant = ("primary" if again is None or pp.retry_primary(again) else "secondary")
    out["go"] = {**gated(label, allowed, interactive=usable), "visible": True,
                 "variant": variant}
    # Export package's words, beside it while one line holds both, else under its group (the
    # shared ``shep-beside``, measured by the layout pass, never guessed here).
    out["line"] = r.marked_line("error", said, control=GO_ID) if said else line
    return out


def job_model(job: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The model an export job recorded (``inputs.model``): its workspace and key, what Export
    again sends, and its layout, run, file and fingerprint (``sha256``) as the record names
    them, by which the form names it (`package_panel.retry_html`, BACKLOG 98): one read of the
    job's record, never the page's selection."""
    model = (job.get("inputs") or {}).get("model") if isinstance(job.get("inputs"), Mapping) \
        else None
    if not isinstance(model, Mapping):
        return None
    return {"workspace": model.get("workspace"), "key": model.get("key"),
            **{part: model.get(part) for part in ("layout", "run", "file", "sha256")}}


def recorded_values(job: Mapping[str, Any]) -> Dict[str, Any]:
    """An ended export's form as it was submitted (`ExportForm.from_inputs`), for
    Export again."""
    form = packages.ExportForm.from_inputs(job.get("inputs") or {})
    return {"name": form.name, "ancestors": form.include_ancestors,
            "results": form.include_results, "sources": form.include_sources}


#: The aside's parts every drawing writes, in this order (`create_model_export`).
PARTS = ("panel", "hd", "lead", "goes", "anc", "anc_lines", "res", "res_lines", "src",
         "src_lines", "size", "name", "name_note", "transfer", "go", "cancel", "close",
         "line", "shown")


def draw(place: str, listing: Mapping[str, Any], selected: Any, job: Optional[Mapping[str, Any]],
         slot: Optional[Mapping[str, Any]], values: Mapping[str, Any], cached: Any, *,
         allowed: bool, touched: bool, said: Optional[str], drawn: Any) -> Drawn:
    """**The aside as it is now** (E.6, E.7): hidden while closed; the form for the
    selected model; the latest export's job: running (its stages, Cancel export with
    its note), done (until Close), or ended without its package (its lead, then the
    form refilled once from its record, with Export again). Returns every part's
    update and the state the drawing keeps (the plan read, what was drawn: the job
    and the model, so Cancel sends the exact job drawn and a refill happens once)."""
    drawn = drawn if isinstance(drawn, Mapping) else {}
    out: Dict[str, Any] = {name: gr.update() for name in PARTS}
    state: Dict[str, Any] = {"cache": cached, "drawn": dict(drawn), "values": None}
    if place == CLOSED:
        out["panel"] = gr.update(visible=False)
        out["shown"] = None
        state["drawn"] = {}
        return Drawn(out, state)
    out["panel"] = gr.update(visible=True)
    model: Optional[Mapping[str, Any]] = None
    again: Optional[Mapping[str, Any]] = None
    lead = ""
    running = place == JOB and job is not None and pp.busy(job)
    if place == JOB and job is not None:
        job_id = job.get("job_id")
        if running:
            out["hd"] = head_html(pp.EXPORT_JOB_TITLE, pp.EXPORT_JOB_SIDE)
            lead = pp.running_html(job)
        elif pp.published(job):
            out["hd"] = head_html(pp.EXPORT_JOB_TITLE, pp.EXPORT_JOB_SIDE)
            lead = pp.export_done_html(job, **pp.done_facts(job, listed=allowed))
        else:
            out["hd"] = head_html(pp.EXPORT_JOB_TITLE, pp.EXPORT_JOB_SIDE)
            lead = pp.export_ended_html(job)
            model, again = job_model(job), job
            # Refilled once, when this job is first drawn ended (one watched while it ran
            # ends here too): later drawings keep what the reader changed since.
            if drawn.get("job_id") != job_id or not drawn.get("ended"):
                values = recorded_values(job)
                state["values"] = dict(values)
        state["drawn"] = {"job_id": job_id, "model": model,
                          "ended": not running and not pp.published(job),
                          "shown": pp.shown_key(job)}
    else:
        item = ml.find_item(listing, selected)
        model = ({"workspace": listing.get("workspace"), "key": selected}
                 if item is not None else None)
        out["hd"] = head_html(pp.EXPORT_MODEL_TITLE, pp.EXPORT_MODEL_SIDE,
                              help_key="datasets-package")
        state["drawn"] = {"job_id": None, "model": model}
    out["lead"] = lead
    # The model this drawing shows, as the page will hold it: Export package's request carries
    # it back (`_export_go`).
    out["shown"] = ({"workspace": model.get("workspace"), "key": model.get("key")}
                    if model is not None else None)
    if model is not None:
        cache, plan, why = plan_for(model, values, cached)
        state["cache"] = cache
        parts = form_parts(model, plan, why, values, allowed=allowed, slot=slot,
                           touched=touched, said=said, again=again)
        for name, value in parts.items():
            out[name] = gr.update(**value) if isinstance(value, dict) else value
        if state["values"] is not None:
            for box, key in (("anc", "ancestors"), ("res", "results"), ("src", "sources")):
                if parts[box].get("interactive", True) and parts[box].get("visible", True):
                    out[box] = gr.update(**{**parts[box], "value": bool(values.get(key))})
            # The name as it was sent, the field shown as the form has it: hidden where the plan
            # could not be read (the review of 0b1ce7c, RV-2: it stood between why and the
            # dimmed Export again).
            out["name"] = gr.update(**{**parts["name"], "value": values.get("name") or ""})
    else:
        for name in ("anc", "res", "src", "name"):
            out[name] = gr.update(visible=False)
        for name in ("goes", "anc_lines", "res_lines", "src_lines", "size", "name_note",
                     "transfer", "line"):
            out[name] = ""
        out["go"] = gr.update(visible=False)
    if running:
        # The job's one footer, Datasets' too: Cancel and its words, then Close.
        cancel, out["line"] = pp.job_foot(job, allowed=allowed, control=CANCEL_ID)
        out["cancel"] = gr.update(**cancel)
    else:
        out["cancel"] = gr.update(visible=False)
    out["close"] = gr.update(visible=True)
    return Drawn(out, state)


# =============================================================================
# The components and their events
# =============================================================================
class ModelExportHost(NamedTuple):
    """What the Models page gives the export: the shared list's handle (its listing,
    its selection and the aside column it built, `model_list.ModelList.aside`), the
    foot's Export with its workspace… and its line, and the aside's components the
    page's ``aside`` builder made (`build_aside`)."""

    handle: Any
    button: Any
    note: Any
    parts: Mapping[str, Any]


class ModelExportView(NamedTuple):
    """The export as the Models page wires it: the aside column, the poll's last sight
    and hand-off, and the redraw (keyword arguments for ``.then``)."""

    panel: Any
    seen: Any
    handoff: Any
    redraw: Dict[str, Any]


def build_aside() -> Dict[str, Any]:
    """**The aside's components, inside the shared list's aside column** (called by
    `model_list.create_model_list` as its ``aside`` builder): a header, one scroll
    region (the job's lead, what always goes, the three boxes each with its lines,
    Size, Package name and its rule, Transfer folder) and a footer, the shared action foot
    (Export package or Cancel export and its words, then Close in a group of its own)."""
    parts: Dict[str, Any] = {}
    parts["handoff"] = gr.JSON(value=None, visible=False, elem_id=HANDOFF_ID)
    parts["shown"] = gr.JSON(value=None, visible=False, elem_id=SHOWN_ID)
    parts["hd"] = plain_html(head_html(pp.EXPORT_MODEL_TITLE, pp.EXPORT_MODEL_SIDE,
                                       help_key="datasets-package"),
                             elem_id="shep-mp-export-hd")
    with gr.Column(elem_id="shep-mp-export-body",
                   elem_classes=["shep-mp-aside-bd", "shep-pk-form"]):
        parts["lead"] = plain_html("", elem_id="shep-mp-export-lead")
        parts["goes"] = plain_html("", elem_id="shep-mp-export-goes",
                                   elem_classes=["shep-pk-kvb"])
        parts["anc"] = gr.Checkbox(label=pp.ANCESTORS_LABEL, value=True, elem_id=ANCESTORS_ID,
                                   elem_classes=["shep-pk-box"])
        parts["anc_lines"] = plain_html("", elem_id=f"{ANCESTORS_ID}-lines")
        parts["res"] = gr.Checkbox(label=pp.RESULTS_LABEL, value=False, elem_id=RESULTS_ID,
                                   elem_classes=["shep-pk-box"])
        parts["res_lines"] = plain_html("", elem_id=f"{RESULTS_ID}-lines")
        parts["src"] = gr.Checkbox(label=pp.SOURCES_LABEL, value=False, elem_id=SOURCES_ID,
                                   elem_classes=["shep-pk-box"])
        parts["src_lines"] = plain_html("", elem_id=f"{SOURCES_ID}-lines")
        parts["size"] = plain_html("", elem_id="shep-mp-export-size",
                                   elem_classes=["shep-pk-kvb", "shep-pk-group"])
        parts["name"] = gr.Textbox(label=pp.NAME_LABEL, max_lines=1, elem_id=NAME_ID,
                                   elem_classes=["shep-w-name", "shep-pk-group"])
        parts["name_note"] = plain_html("", elem_id=f"{NAME_ID}-note")
        parts["transfer"] = plain_html("", elem_id="shep-mp-export-transfer",
                                       elem_classes=["shep-pk-kvb", "shep-pk-group"],
                                       js_on_load=r.TRIGGER_JS)
    with gr.Row(elem_classes=["shep-panel-ft", "shep-bar", "shep-mp-aside-ft"]):
        with gr.Row(elem_classes=["shep-grp"]):
            parts["go"] = gr.Button(pp.EXPORT_GO, variant="primary", interactive=False,
                                    elem_id=GO_ID, scale=0)
            parts["cancel"] = gr.Button(pp.CANCEL_EXPORT, visible=False, elem_id=CANCEL_ID,
                                        scale=0)
            parts["line"] = plain_html("", elem_id="shep-mp-export-line",
                                       elem_classes=["shep-beside"])
        with gr.Row(elem_classes=["shep-grp"]):
            parts["close"] = gr.Button(pp.CLOSE, elem_id=CLOSE_ID, scale=0)
    return parts


def _export_poll(location: Any, seen: Any, request: gr.Request) -> List[Any]:
    """**The slow tick** (E.7): nothing off Models, for a request D8 refuses (it is
    never shown the aside), nor while the data slot is free and was free at the last
    sight (memory only); else the latest export and the slot compared with the last
    sight (`sources_view.signature`), a change handed to the aside's redraw. The last
    sight is the last tick's or the aside's last drawing's, whichever came later (review
    RC-N2: an export the start drew running and that ended before this tick is a change)."""
    if location != PAGE or not operator_access(request).allowed:
        return [gr.update(), gr.update()]
    seen = seen if isinstance(seen, Mapping) else {}
    slot = sv.data_slot()
    if slot is None and not seen.get("busy"):
        return [gr.update(), gr.update()]
    now = sv.signature(training_manager.last_job(pp.EXPORT_KIND), slot)
    if now == {key: seen.get(key) for key in now}:
        return [gr.update(), gr.update()]
    return [now, {"at": time.monotonic_ns()}]


def _values(anc: Any, res: Any, src: Any, name: Any) -> Dict[str, Any]:
    return {"ancestors": anc is not False, "results": res is True, "sources": src is True,
            "name": name if isinstance(name, str) else ""}


def _clock(clock: Any, listing: Any, selected: Any) -> ml.ListClock:
    """The session's list clock, or, for a handler called without one (a test, a direct
    call), one holding what its inputs say (`ListClock.seeded`)."""
    return clock if isinstance(clock, ml.ListClock) else ml.ListClock.seeded(listing, selected)


def _acted(clock: Any) -> None:
    """An act that writes the aside's state, counted on the session's list clock
    (`ListClock.acted`): a drawing begun before it writes nothing (the review of ce5406a)."""
    if isinstance(clock, ml.ListClock):
        clock.acted()


def _the_model(shown: Any, model: Mapping[str, Any]) -> bool:
    """Whether `shown`, the model a request says the page shows the form for, is `model`
    (its workspace and key)."""
    return (isinstance(shown, Mapping) and shown.get("workspace") == model.get("workspace")
            and shown.get("key") == model.get("key"))


def create_model_export(ctx: Any, host: ModelExportHost) -> ModelExportView:
    """Wire the export: its opener, the aside's form and job, the foot's line, the
    poll; every handler asks D8 first."""
    handle, parts = host.handle, host.parts
    # The two Models boxes' ⓘ beside their labels: the shared texts (`package_panel.TOPIC_HELP`,
    # registered once by the shell as topics), attached to the boxes by their element ids under
    # the boxes' own labels (a field's help is titled as its field is labelled).
    for elem_id, label, key in ((ANCESTORS_ID, pp.ANCESTORS_LABEL, "models-export-ancestors"),
                                (RESULTS_ID, pp.RESULTS_LABEL, "models-export-results")):
        ctx.help.field(elem_id, label, pp.TOPIC_HELP[key][1])
    place = gr.State(CLOSED)
    mine = gr.State(None)
    # What the reader closed, shared with Datasets' package panel (review UX-7).
    closed = ctx.package_closed if ctx.package_closed is not None else gr.State(None)
    touched = gr.State(False)
    said = gr.State(None)
    drawn = gr.State({})
    cache = gr.State({})
    seen = gr.State(None)
    panel = handle.aside
    boxes = [parts["anc"], parts["res"], parts["src"], parts["name"]]

    # The poll's last sight is written by every drawing too (review RC-N2, as Datasets' redraw
    # does): an export started and ended between two ticks is then a change the next tick hands
    # over, where a sight written by the tick alone (the slot free at both) never was.
    outputs = [place, cache, drawn, seen, *(panel if n == "panel" else parts[n] for n in PARTS),
               host.button, host.note]

    # **Every answer that draws the aside is tied to the state it was computed from**
    # (reviews PK-R1 and of ce5406a): a drawing reads the plan, the job and the slot, which can
    # wait (a plan with test results reads the registry), and meanwhile another model can be
    # chosen (and the first again), or the form closed, and that drawn. Its answer is then
    # judged by the list's clock, as a commit of the list's is
    # (`model_list.ListClock.still_selected`, with the mark taken before its reads), once its
    # reads are done and before anything is written: one for a selection no longer committed,
    # or begun before a later change of it or a later act on the aside, draws nothing, so a
    # late answer never reopens a form; the later one's own drawing (`_export_moved`'s opening,
    # or the act's) draws the aside as it is.
    def _export_redraw(listing, selected, place_, mine_, closed_, cache_, touched_, said_,
                       drawn_, anc, res, src, name, request: gr.Request, clock=None,
                       opening=False):
        listing = listing if isinstance(listing, Mapping) else {}
        clock = _clock(clock, listing, selected)
        since = clock.mark()
        allowed = operator_access(request).allowed and not listing.get("refused")
        job = pp.read_export_job()
        slot = sv.data_slot()
        new_place = settle(place_, job, mine_, closed_, allowed=allowed, opening=opening)
        drawing = draw(new_place, listing, selected, job, slot, _values(anc, res, src, name),
                       cache_, allowed=allowed, touched=bool(touched_), said=said_,
                       drawn=drawn_)
        button, note = foot_state(listing, ml.find_item(listing, selected), allowed=allowed,
                                  slot=slot, place=new_place)
        if not clock.still_selected(listing, selected, since):
            return [gr.update()] * len(outputs)
        return [new_place, drawing.state["cache"], drawing.state["drawn"],
                sv.signature(job, slot), *(drawing.updates[n] for n in PARTS),
                gr.update(**button), note]

    def _export_opening(listing, selected, place_, mine_, closed_, cache_, touched_, said_,
                        drawn_, anc, res, src, name, request: gr.Request, clock=None):
        return _export_redraw(listing, selected, place_, mine_, closed_, cache_, touched_,
                              said_, drawn_, anc, res, src, name, request, clock, opening=True)

    # The list's clock last (the handlers' last argument, after the request).
    inputs = [handle.listing, handle.selected, place, mine, closed, cache, touched, said, drawn,
              *boxes, handle.clock]
    redraw = {"fn": _export_redraw, "inputs": inputs, "outputs": outputs, "show_progress": "hidden"}

    def _export_open(listing, selected, request: gr.Request, clock=None):
        """**Export with its workspace…** (D8 first): the form for the selected model,
        its values fresh (the ancestors box ticked, the others not, the service's
        default name); nothing for a selection no longer committed once the plan is
        read, or changed meanwhile (review PK-R1); an act on the aside, counted."""
        if not operator_access(request).allowed or not isinstance(listing, Mapping) \
                or ml.find_item(listing, selected) is None:
            return [gr.update()] * 8
        clock = _clock(clock, listing, selected)
        since = clock.mark()
        model = {"workspace": listing.get("workspace"), "key": selected}
        values = {"ancestors": True, "results": False, "sources": False, "name": ""}
        state, plan, _why = plan_for(model, values, None)
        if not clock.still_selected(listing, selected, since):
            return [gr.update()] * 8
        clock.acted()
        default = plan.default_name if plan is not None else ""
        return [FORM, state, False, None, gr.update(value=True), gr.update(value=False),
                gr.update(value=False), gr.update(value=default)]

    host.button.click(_export_open, inputs=[handle.listing, handle.selected, handle.clock],
                      outputs=[place, cache, touched, said, *boxes],
                      show_progress="hidden").then(**redraw)

    def _export_changed(touched_, request: gr.Request, clock=None):
        """A box or the name changed (D8 first): the line and every row drawn again
        from the service's one check; a start's refusal said before is gone. Counted
        (`ListClock.acted`)."""
        if not operator_access(request).allowed:
            return [gr.update(), gr.update()]
        _acted(clock)
        return [touched_, None]

    def _export_named(request: gr.Request, clock=None):
        if not operator_access(request).allowed:
            return [gr.update(), gr.update()]
        _acted(clock)
        return [True, None]

    for box in boxes[:3]:
        box.input(_export_changed, inputs=[touched, handle.clock], outputs=[touched, said],
                  show_progress="hidden", trigger_mode="always_last").then(**redraw)
    parts["name"].input(_export_named, inputs=[handle.clock], outputs=[touched, said],
                        show_progress="hidden", trigger_mode="always_last").then(**redraw)

    def _export_go(listing, selected, drawn_, anc, res, src, name, request: gr.Request,
                   shown=None, clock=None):
        """**Export package** or **Export again** (D8 first): the form exactly as the
        aside holds it, for the model it drew (`packages.start_export`, which plans and
        checks again). **Only for the model the form shows** (review PK-R1): the request
        carries the model the page shows the form for (`shown`, written by the drawing,
        `SHOWN_ID`); it must be the one the aside drew. Export package's must also be the
        selection the list's clock has committed now, in the listing's workspace; Export
        again's is the model its ended export recorded, whatever is selected (the review
        of ce5406a: it was refused with no model selected). Otherwise nothing is started,
        said under the buttons (`FORM_CHANGED`). Started, this tab owns the job and the
        aside shows it; refused, the service's words under the buttons, no server path in
        them. Either way an act on the aside, counted (`ListClock.acted`)."""
        if not operator_access(request).allowed:
            return [gr.update(), gr.update(), gr.update()]
        drawn_ = drawn_ if isinstance(drawn_, Mapping) else {}
        model = drawn_.get("model")
        if not isinstance(model, Mapping) or not model.get("key"):
            return [gr.update(), gr.update(), gr.update()]
        clock = _clock(clock, listing, selected)
        clock.acted()
        # An ended export's form (Export again) is its job's, not the selection's.
        again = drawn_.get("job_id") is not None
        if not _the_model(shown, model) or (not again and (
                not isinstance(listing, Mapping)
                or model.get("workspace") != listing.get("workspace")
                or not clock.still_selected(listing, model.get("key")))):
            return [gr.update(), gr.update(), FORM_CHANGED]
        result = packages.start_export(form_of(model, _values(anc, res, src, name)))
        if not result.get("success"):
            return [gr.update(), gr.update(),
                    server_words(result.get("error") or "Nothing was started.", path_roots())]
        return [JOB, result.get("job_id"), None]

    parts["go"].click(_export_go, inputs=[handle.listing, handle.selected, drawn, *boxes,
                                          parts["shown"], handle.clock],
                      outputs=[place, mine, said], show_progress="minimal",
                      show_progress_on=[], concurrency_id=sv.ACT_CONCURRENCY,
                      concurrency_limit=1).then(**redraw).then(**ctx.chip_refresh)

    def _export_cancelling(request: gr.Request):
        if not operator_access(request).allowed:
            return gr.update()
        return gr.update(interactive=False)

    def _export_cancel(drawn_, request: gr.Request, clock=None):
        """**Cancel export** (D8 first): exactly the job the aside drew (A08), never
        "whatever runs now"; refused, the runner's words. Counted (`ListClock.acted`)."""
        if not operator_access(request).allowed:
            return gr.update()
        _acted(clock)
        job_id = (drawn_ or {}).get("job_id") if isinstance(drawn_, Mapping) else None
        if not job_id:
            return None
        result = training_manager.cancel_job(job_id)
        if result.get("success"):
            return None
        return server_words(result.get("error") or "Nothing was cancelled.", path_roots())

    parts["cancel"].click(_export_cancelling, outputs=[parts["cancel"]], show_progress="hidden",
                          queue=False) \
        .then(_export_cancel, inputs=[drawn, handle.clock], outputs=[said],
              show_progress="minimal",
              show_progress_on=[], concurrency_id=sv.ACT_CONCURRENCY, concurrency_limit=1) \
        .then(**redraw).then(**ctx.chip_refresh)

    def _export_close(drawn_, closed_, request: gr.Request, clock=None):
        """**Close** (D8 first): the foot again; the export shown is closed for this tab,
        here and on Datasets (`package_panel.shown_key`: its run while it runs, its end
        after), so no opening and no pick brings it back; the other jobs' Close is kept
        (`package_panel.closing`, review RC-N1). Navigation only. Counted
        (`ListClock.acted`): a drawing begun before it, held where it read the plan, no
        longer draws the form again over it (the review of ce5406a)."""
        if not operator_access(request).allowed:
            return [gr.update()] * 3
        _acted(clock)
        shown = (drawn_ or {}).get("shown") if isinstance(drawn_, Mapping) else None
        return [CLOSED, pp.closing(closed_, shown), None]

    parts["close"].click(_export_close, inputs=[drawn, closed, handle.clock],
                         outputs=[place, closed, said],
                         show_progress="hidden").then(**redraw) \
        .then(None, js=CLOSE_TO_JS, queue=False)

    def _export_show(evt: gr.EventData, request: gr.Request, clock=None):
        """**Show it ›** beside the dimmed button (D8 first): the running export in the
        aside. Counted (`ListClock.acted`)."""
        if not operator_access(request).allowed or r.event_act(evt) != SHOW_ACT:
            return gr.update()
        _acted(clock)
        return JOB

    host.note.click(_export_show, inputs=[handle.clock], outputs=[place],
                    show_progress="hidden").then(**redraw)

    def _export_look(evt: gr.EventData, request: gr.Request, clock=None):
        """**Look again** under a transfer folder not there now (D8 first): the plan read
        again. Counted (`ListClock.acted`)."""
        if r.event_act(evt) != LOOK_ACT or not operator_access(request).allowed:
            return gr.update()
        _acted(clock)
        return {}

    parts["transfer"].click(_export_look, inputs=[handle.clock], outputs=[cache],
                            show_progress="hidden").then(**redraw)

    def _export_moved(place_, drawn_, selected, request: gr.Request):
        """Another model chosen, or another workspace (D8 first): the form for the model
        it drew closes (E.7); a job shown stays."""
        if not operator_access(request).allowed:
            return gr.update()
        model = (drawn_ or {}).get("model") if isinstance(drawn_, Mapping) else None
        if place_ == FORM and (not isinstance(model, Mapping) or model.get("key") != selected):
            return CLOSED
        return gr.update()

    gr.on([handle.selected.change, handle.listing.change], _export_moved,
          inputs=[place, drawn, handle.selected], outputs=[place], show_progress="hidden",
          queue=False).then(**{**redraw, "fn": _export_opening})

    ctx.timer_slow.tick(_export_poll, inputs=[ctx.location, seen], outputs=[seen, parts["handoff"]],
                        queue=False, show_progress="hidden")
    parts["handoff"].change(**redraw)
    return ModelExportView(panel=panel, seen=seen, handoff=parts["handoff"], redraw=redraw)


__all__ = [
    "ANCESTORS_ID", "CANCEL_ID", "CLOSED", "CLOSE_ID", "EXPORT_ID", "FORM", "FORM_CHANGED",
    "GO_ID", "HANDOFF_ID", "JOB", "ModelExportHost", "ModelExportView", "NAME_ID",
    "NOTE_ID", "PARTS", "RESULTS_ID", "SHOWN_ID", "SHOW_IT", "SOURCES_ID",
    "build_aside", "create_model_export", "draw",
    "foot_state", "form_of", "form_parts", "head_html", "job_model", "plan_for",
    "recorded_values", "settle",
]
