"""
Research › Evaluate › Models: the research preset of the shared model list (M5-2, UI-D).
========================================================================================
`docs/working/PLAN_TEST_RESULTS.md` §6, "M5's boundaries" (Model Management on
the shared model list, Trainer validation and each version's recorded results
kept apart; a result is named by its version's kind and role, never "test" for
another role), D5 (every run's record, each with its run; runs under one condition
group that differ are described) and D8 (the list is an operator control). D4's
ordering by test score retired in K8-6d, with its role list, its Mode C rule and
its one record per checkpoint: no order ranks a model by a test score.

**One list, one Load.** The page places the research preset of the shared list
(`ctx.create_model_list("research")`, `src/webui/components/model_list.py`): the
workspace select (its options are the names; the chosen workspace's dataset
identity is said once, under it, by the shared list's line,
`model_list.workspace_line_html`), the tree (each run by the one run words,
its task, operation, epochs completed and saved files; each file by what it
is, how far it trained and its model fingerprint's 12 hex digits, the dataset
only as an exception mark where it is not the workspace's current one,
`renderers.dataset_exception`; the Trainer's validation figure and the
recorded tests are the detail's),
"In use (Diagnosis)" on the served row, and the one gated Load with its
confirmation. This module never
lists a checkpoint, never reloads and never writes a usage history entry itself:
it shapes the list through the handle's ``view`` (a task filter, its rows and
groups, the note beside Load).

**Task and order (README §8: "Models with the family and a task filter").**
The Task select (All, Base, Disease, Gene, Patients-like-me) is the
shared list's one filter vocabulary (`model_list.TASK_FILTERS`); a file whose
record was refused or not read is listed under All only. Every row says what
its file is (the shared list's first line, `renderers.model_kind_text`: the
frozen-backbone control reads "Disease · frozen graph backbone"), under every
order. The Order switch offers Newest first and By family; both are the
shared list's one tree (D04: search, folds and a selection kept,
`model_list`). Newest first draws it as a table, every run a summary row, its
files folded under it. By family draws it as the family graph
(`model_list._graph_html`, G1-G9, I1-I10): the families of the listing's
family view (`model_list.family_views`, from the one listing, `family_view`),
each run a node under the run of the exact parent file its files record,
joined by the edges the view gives, however deep (a task's base kept as a
context run; a parent in another workspace or not available a boundary);
a node's body selects its run (the checkpoint already selected when it is one
of the run's, else its latest save: the Run → Checkpoint choice,
`model_list.run_choice`), and its arrow only folds or unfolds the runs under
it; the detail then shows that checkpoint with its run's other saved files
the list draws, each picked from there (`saved_files_html`); under All the
records not read and the records not readable (a file without a model spec among them) follow, as
the table draws them. Every record is shown in the detail with its own metrics, as
recorded (`RECORD_COLUMNS` names the two a Results table shows for a measurement this
build describes).
Load is refused for a base or a record not readable before
anything is read (`model_list.load_refusal`), its reason under the button.

**The detail** of the selected checkpoint, one summary list (`identity_html`):
its model fingerprint (12 hex, Copy), its dataset by its relation to the
workspace's ("the selected workspace's current dataset", or which one it is),
what it is (kind, operation, parent, family, encoder and its relation to the
paper, README §5 axis 2: "matches the reference recipe" or the fields that
differ), the Trainer's validation figure as a row (a selection metric on val,
never beside a test result, never a box of its own), By family its run's
saved files where it holds several, its run directory, file, whole
fingerprint and its parent's whole fingerprint one "Details ›" away; Model
Facts' warnings by the shared mark, and three
in-page segments: "Recorded results" (every record its ledger holds, grouped
by mode in the order first shown, each mode's label once, as the API's record
view shows a record by **one display for every mode** (R2, K8-6e.2), **each
record drawn by the one record rendering the Test page draws a kept report by**
(`renderers.record_html`, R-82; `record_block_html`): its heading (data
version, `registered #N` or how its group compares: "runs under these
conditions differ", neutral, amber with "— investigate" only for a group that
records deterministic algorithms on, or "comparison incomplete", never
agreeing by default) with the group's investigation notes (B40), then a
task's figures as tiles, its rows one fact each (coverage, figures by mode, a
KG link prediction's in plain names with their units, B72-C2; score
semantics; relations; R10 as states, *unverifiable* a word and never 0, or
the kind's lines; environment, device, determinism, native build;
registration with its run, or "not recorded" for a record merged before each
run had its own record, and a possible overlap with a named run) and every
metric as recorded one click away; the dataset said once by its relation to
the selected workspace (R-66); never hiding or ordering out a record; a
record for these weights that cannot be read as a result is listed apart, by
its index, registration and report with its reason, and never counted as one,
K8-6e.1; with none, its cause and the next step, `records_empty_html`, R-68)
"Usage history" (the entries of every listed cohort version's usage history
that name this checkpoint, newest first, each shown as it was recorded), and
"Results" (research comparison Stage 8b, `results_segment`: every result of
this model's family or this workspace from the one results service, one table
per protocol newest first, up to five compared side by side with differences
only, and the chosen or shown rows exported as CSV or JSON; its own handlers
each ask D8 first).

**Read-only (D8).** Listing opens checkpoint files (SPEC_4 C3), so a request D8
refuses gets no list: the page says why (the three conditions of an operator
request) and shows "Recorded results of the model in use", read by the
API's own read-only route function (`get_loaded_model_evaluations`): the ledger
beside the served checkpoint, filtered by the served digest, **opening no
checkpoint**, with each record's run and group description as that route
answers them (the one implementation, `record_states.contest_states`; never
computed again here, so this view and an API client cannot disagree). Its
reasons name no server path.

**Per browser session:** the page's data, its controls and the selection are
`gr.State` or component values; nothing here is module state. The list ticks
for nothing: it is read when the page is opened (`ctx.on_page_open`), when the
workspace changes and after every Load; only the export's aside polls, on the
shell's slow timer while a package export holds the data slot
(`model_export`, `docs/working/packages/SPEC.md` E.7). Its opening reads the
list and its own data first, then commits the list's state, then writes what it
read and what the commit kept
(the review of bd5e678, SL-R3c), so a pick or a workspace chosen while it read
is never set back. A Load marks the page's data stale ("Reload with …"
clicked) and the page reads it again once the Load has finished, even when the
listing the shared refresh reads afterwards is unchanged (a refused reload, the
model in use reloaded): what changed meanwhile is then shown. The shared
refresh keeps a selection still listed in the same workspace (a row picked after
the Load stays picked, M5-3 review UI-3); one it did not keep is selected again
after a Load while its row is shown, so Close returns to its detail. One listener
(`_sync`) answers a new listing, a selection and the controls, so its answers
for one session never overlap; each shapes the list from the controls as they
read, whichever of them asked (UI-05), and never writes a control back unless
it cannot apply as it reads. From a change of Order or Task until the rows are
drawn for it, "Applying …" is said beside the switch (`PENDING_JS`); a failed
answer says what was not applied.

**Packages** (`docs/working/packages/SPEC.md` E.7, I.4 to I.6): **Export with
its workspace…** beside Load opens the export aside in the foot's place
(`model_export`); a parent a package import recorded is drawn grey in By family
and said in the Parent and Family rows (`recorded_parent_html`, `family_html`);
each record's block says where it was measured (`measured_of_view`).

**Stacked** (the shell's one layout decision, ``data-shep-layout``), choosing a
row scrolls to its detail, which has a "Back to the list" button (`SCROLL_JS`).

Module: src/webui/components/models_page.py
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from datetime import datetime
from typing import Any, Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import gradio as gr

from src.api.services.record_states import CohortVersions, key_text, record_measured

# Each mode's label and note, R10's and the relations' words: rendered, never reworded.
from src.evaluation.caveats import (
    TASK_NAMES,
    metric_text,
    mode_label,
    mode_note,
    recorded_value_text,
    version_words,
)
from src.webui.components import model_list as ml
from src.webui.components import renderers as r
from src.webui.components.chips import LOCK
from src.webui.components.help import copy_button, help_button
from src.webui.components.served_status import read_status, served_checkpoint_sha
from src.webui.operator_access import operator_access
from src.webui.shell import page_elem_id, picked, plain_html, progress_on
from src.webui.style import FIT_LEAST, SAYS_NOTHING, SIDE, STACK

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------
#: The two metrics a record of a measurement this build describes shows in their
#: own columns (an MRR and a top-10 figure), by its mode: its pooled MRR (README
#: §2.6 E1) and, for genes and patients-like-me, the macro recall@10 reported
#: beside it (E2); the disease task's pooled top-10 (one truth per case). A record
#: of any other mode shows every metric as recorded in one column instead.
RECORD_COLUMNS: Dict[str, Tuple[str, str]] = {
    "disease": ("pooled_mrr", "pooled_top10"),
    "gene": ("pooled_mrr", "macro_recall@10"),
    "patients_like_me": ("pooled_mrr", "macro_recall@10"),
}

NEWEST, BY_FAMILY = "newest", "family"
ORDER_CHOICES = [("Newest first", NEWEST), ("By family", BY_FAMILY)]
#: The Task select's options: the shared list's filters a page offers, in the
#: list's own words (`model_list.FILTER_WORDS`); "all" first, short, so the
#: workspace select beside it keeps the room its value needs.
TASK_CHOICES = [(ml.FILTER_WORDS[name][0], name)
                for name in ("all", "base", *TASK_NAMES)]
ALL_TASKS = "all"
#: The detail's segments: this checkpoint's recorded results, its usage
#: history, and the results of its family or workspace (Stage 8b,
#: `results_segment`).
RECORDS, USAGE, RESULTS = "records", "usage", "results"

FAMILY_NOT_READ = "the family view was not read with this list"
#: A branch that changed no setting of its parent (`parent_changes` `{}`;
#: ops-wiring round, decisions B1, B4): a new run from its parent's weights.
SAME_SETTINGS = "Same settings as its parent"
#: A grey generation's dataset when it is the selected workspace's (I.6.4).
SAME_DATASET_HERE = "Same as this workspace's"
#: Beside the shown file among its run's saved files (`saved_files_html`).
SHOWN_FILE = "selected"
#: A model whose family is its own run (the family's root).
OWN_FAMILY = "its own run (the family's root)"
#: A model whose family is its parent's run, which the Parent row names
#: (rule 1.2: the run is said once; the browser check of B3 found it twice).
PARENT_FAMILY = "its parent's run (the family's root)"
#: The reference recipe as README §5 axis 2 has it read, never "identical to upstream".
REFERENCE_ANCHOR = ("The reference recipe is anchored on e95433a, with corrections "
                    "(Ref: README §2.4).")

#: The note beside Load, shown only for a selected row Load can serve
#: (`model_list.note_html`, R-78): what Load does, in one plain sentence (the owner's D1 of
#: 2026-11-24). That results already made keep their model is the confirmation's to say, where
#: the change is confirmed (`model_list.REPLACES_NOTE`), never a second time here.
LOAD_NOTE = "Serves this model for diagnosis once you confirm."

READONLY_TITLE = "Recorded results of the model in use"
READONLY_WHERE = "registered beside the checkpoint in use · no checkpoint is opened"
#: **A read-only request's list, refused** (the message shape, the text
#: brief's §1): after the lock, one lead, why there is no list and who may
#: list it; this request's own condition is said once, beside Load
#: (`chips.operator_only`), and by the header chip; D8's conditions, as the
#: D8 chip's ⓘ says them (`chips.D8_HOW`), and the codes one click away
#: under "Details ›" (`renderers.details_list`).
LIST_NOT_SHOWN = ("The checkpoint list is not shown: listing it opens the checkpoint files, "
                  "which is an operator control.")
D8_CONDITIONS = ("Operator controls need a service started on this machine and a request "
                 "that arrives on its loopback, directly or through an SSH forward, with no "
                 "forwarding header.")
LIST_REFUSED_REF = "D8, SPEC_4 C3 (checkpoint inspection), deployment mode M1 (SHEPHERD_DEPLOYMENT_MODE)"
#: The read-only view's validation line: its own fact only; who may Load is said by the
#: phrase beside 🔒 Load (R-WHY), never again here (the owner's D6 and D1, round L8).
NO_LOAD_HERE = "No validation figures here: they need the checkpoint files."
RECORDS_MODEL_CHANGED = ("The model in use changed while its recorded results were read. Open "
                         "the page again.")

#: The Details panel's empty state, per cause (`detail_parts`): a list to
#: select from, or none listed yet (the list's own empty state says why).
DETAIL_SELECT = ("Select a model to see its fingerprints, its validation figure and its "
                 "recorded results.")
DETAIL_NOTHING = "Nothing to select yet: no checkpoint is listed."

#: The help texts this page's ⓘ name (registered through `ctx.help`).
PAGE_HELP = {
    "models-ordering": (
        "Order",
        "How the list is ordered, of the rows the Task select chooses.\n"
        "- Newest first: the latest run first\n"
        "- By family: a graph of families, each run under the checkpoint it came from\n"
        "- A run in the graph: a click selects it\n"
        "- Its arrow: only folds or unfolds the runs under it",
    ),
    "models-contested": (
        "Runs differ",
        "Runs kept under this record's conditions in the version's report store differ.\n"
        "- Each run: kept as recorded, and each can be registered\n"
        "- Flagged: only with deterministic algorithms on, as runs can differ without\n"
        "- To investigate: compare the environment facts first\n"
        "- Test page notes: record what was found and change nothing",
    ),
    "models-usage": (
        "Usage history",
        "Each cohort version keeps an append-only usage history in its report store.\n"
        "- Lists: every test run and registration, from here or the command line\n"
        "- Older model loads: from a list once ordered by test score, as recorded\n"
        "Ref: reports/usage.jsonl",
    ),
}

#: How many usage history entries of one checkpoint the detail shows.
USAGE_SHOWN = 200

#: In the detail's header, shown only narrow (`SCROLL_JS`): back to the selected row.
BACK_BUTTON = ('<button type="button" class="shep-btn shep-mp-back">↑ Back to the list'
               '</button>')

#: Narrow (the layout rule's stacked sizes), the detail is below the whole list:
#: choosing a row (click, Enter or Space, as the shared list's own script takes
#: them) scrolls to the detail and moves the focus to its title (a family graph
#: node's body does not: that would move the graph from under the pointer,
#: `model_list.FAMILY_JS`); "Back to the list" scrolls to the selected row, or
#: By family's selected run, and focuses it. It waits until the detail's
#: title names the chosen row (its ``data-key``, `detail_parts`; the title changes
#: more than once before the server's answer is drawn), and places the detail
#: again while the rest of it is drawn (the page grows under it), unless the
#: person has scrolled since. Document-level delegation, attached once per page
#: load (the page's HTML may mount again).
SCROLL_JS = r"""
if (!window.__shepModelsScroll) {
  window.__shepModelsScroll = true;
  var pick = function (e) {
    var rows = document.getElementById('shep-models-research-rows');
    if (document.documentElement.getAttribute('data-shep-layout') === 'side' || !rows || !e.target.closest || !rows.contains(e.target)) { return; }
    if (e.target.closest('button, a')) { return; }
    var row = e.target.closest('tr[data-key]');
    if (!row) { return; }
    if (e.type === 'keydown' && (e.target !== row || (e.key !== 'Enter' && e.key !== ' '))) { return; }
    var key = row.getAttribute('data-key'), detail = document.getElementById('shep-mp-detail');
    if (!detail) { return; }
    var done = false, placedAt = null;
    var title = function () {
      var h = detail.querySelector('#shep-mp-detail-hd h2[data-key]');
      return h && h.getAttribute('data-key') === key ? h : null;
    };
    var place = function () { detail.scrollIntoView({block: 'start'}); placedAt = window.scrollY; };
    var step = function () {
      var h = title();
      if (!h) { return; }
      if (!done) {
        done = true;
        place();
        h.focus({preventScroll: true});
        return;
      }
      /* The rest of the detail drawn after its title: place it again while the
         person has not scrolled since; give the focus back if it was lost. */
      if (window.scrollY === placedAt && detail.getBoundingClientRect().top > 1) { place(); }
      if (!document.activeElement || document.activeElement === document.body) {
        h.focus({preventScroll: true});
      }
    };
    var observer = new MutationObserver(step);
    observer.observe(detail, {childList: true, subtree: true, characterData: true,
                              attributes: true, attributeFilter: ['class', 'style', 'hidden']});
    setTimeout(function () { observer.disconnect(); }, 5000);
    step();   /* the row already shown: at once */
  };
  document.addEventListener('click', pick);
  document.addEventListener('keydown', pick);
  document.addEventListener('click', function (e) {
    var back = e.target.closest ? e.target.closest('#shep-mp-detail-hd button.shep-mp-back') : null;
    if (!back) { return; }
    var rows = document.getElementById('shep-models-research-rows');
    /* The selected row, or By family's selected run (the folded node that
       holds it while its branch is folded). */
    var body = rows ? Array.prototype.find.call(rows.querySelectorAll(
      '.shep-fam-node.shep-sel > .shep-fam-body, .shep-fam-node.shep-fam-holds > .shep-fam-body'),
      function (b) { return b.getClientRects().length > 0; }) : null;
    var row = rows ? (rows.querySelector('tr.shep-on') || body || rows) : null;
    if (!row) { return; }
    row.scrollIntoView({block: 'center'});
    if (row.tagName === 'TR' || row.tagName === 'BUTTON') { row.focus({preventScroll: true}); }
  });
}
"""


#: **The row of a model another page handed over, focused once drawn** (review UX-2, UX-8:
#: Datasets' "Show it in Models ›" left the focus on the page's body): the opening writes
#: ``{"key", "at"}`` to a hidden component (`create_models_page`), and this waits for the
#: list to draw that model selected (its row, or By family's selected node), brings it into
#: view and focuses it; a reader who moved the focus meanwhile keeps it. Waits for the
#: drawing, never a fixed time, and gives up after ten seconds.
HANDED_JS = r"""(handed) => {
  if (!handed || !handed.key) { return; }
  var key = String(handed.key), done = false;
  var find = function () {
    var rows = document.getElementById('shep-models-research-rows');
    if (!rows || !rows.getClientRects().length) { return null; }
    var row = Array.prototype.find.call(rows.querySelectorAll('tr.shep-on[data-key]'),
      function (r) { return r.getAttribute('data-key') === key && r.getClientRects().length > 0; });
    return row || rows.querySelector('.shep-fam-node.shep-sel > .shep-fam-body');
  };
  var observer = null;
  var step = function () {
    if (done) { return; }
    var row = find();
    if (!row) { return; }
    done = true;
    if (observer) { observer.disconnect(); }
    var at = document.activeElement;
    if (at && at !== document.body && at.getClientRects().length > 0 && !row.contains(at)) {
      return;
    }
    row.scrollIntoView({block: 'nearest'});
    row.focus({preventScroll: true});
  };
  observer = new MutationObserver(step);
  observer.observe(document.body, {childList: true, subtree: true, attributes: true,
                                   attributeFilter: ['class', 'data-key']});
  setTimeout(function () { if (observer) { observer.disconnect(); } }, 10000);
  step();
}"""


#: **A saved file picked in the details' "Saved files"** (`saved_files_html`;
#: on the details' top, after `renderers.TRIGGER_JS`, which sends the pick):
#: the button picked is drawn again as the file shown, so the focus, which it
#: took, goes to that line once it names the file picked (``aria-current``,
#: ``data-key``), without scrolling; the graph is not moved (the selection
#: stays in the run it located). Waits for the drawing, never a fixed time.
PICKED_JS = r"""
var wanted = null;
element.addEventListener('click', function (e) {
  var b = e.target.closest ? e.target.closest('.shep-mp-files button[data-key]') : null;
  if (b) { wanted = b.getAttribute('data-key'); }
});
new MutationObserver(function () {
  if (wanted === null) { return; }
  var shown = element.querySelector('.shep-mp-files [aria-current="true"]');
  if (!shown || shown.getAttribute('data-key') !== wanted) { return; }
  wanted = null;
  if (!document.activeElement || document.activeElement === document.body) {
    shown.focus({preventScroll: true});
  }
}).observe(element, {childList: true, subtree: true, attributes: true,
                     attributeFilter: ['aria-current', 'data-key']});
"""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _get(value: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def fmt_metric(name: str, value: Any) -> str:
    """A described measurement's value in its column or its words: four
    decimals. Every value is also shown unrounded, as recorded
    (`recorded_metric_html`), and a differing run's value only so
    (`contested_value_text`)."""
    if not _number(value):
        return "not reported"
    return f"{value:.4f}"


def metric_label(name: Any, mode: str) -> str:
    """A metric of a record of `mode` as named on this page (`caveats.metric_text`):
    the mode is always named, never assumed."""
    return metric_text(mode, str(name))


def _utc_text(raw: Any) -> str:
    """"2026-10-17 15:31 UTC" from a recorded ISO time, or the text as given."""
    if not isinstance(raw, str):
        return "not reported"
    try:
        moment = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return raw
    if moment.tzinfo is None:
        return raw
    return moment.strftime("%Y-%m-%d %H:%M UTC")


def listing_key(listing: Mapping[str, Any]) -> str:
    """What one listing is, as one comparable value (the page re-reads its own
    data only for a listing it has not read yet): the listing itself, compared
    whole. It already carries each checkpoint's digest from the one listing
    (WP1's), so nothing here hashes again (`tests/unit/test_provenance_pins.py`)."""
    return json.dumps(listing, sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# Reading (server side): versions, ledgers, the report store, usage histories
# ---------------------------------------------------------------------------
def read_versions(environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """WP1's cohort version list as the page needs it (the usage history reads
    each version it lists): each version's label, manifest digest and role, or
    why the registry offers none."""
    from src.api.services.server_lists import list_cohort_versions

    listing = list_cohort_versions(environ=environ)
    versions = []
    for item in listing.items:
        versions.append({
            "label": item.label, "sha256": item.manifest_sha256, "role": item.role,
            "problem": item.problem,
        })
    return {"versions": versions, "problem": listing.problem}


def usage_entries(versions: Sequence[Mapping[str, Any]], resolver: CohortVersions,
                  shas: Iterable[str]) -> Dict[str, Any]:
    """The entries of every listed cohort version's usage history that name one
    of these checkpoints, by checkpoint digest, newest first, each with its
    version's label; and what could not be read (a listed version that cannot
    be read, or a line that is not an entry, is named, never skipped silently)."""
    from src.evaluation.report_store import read_usage_history

    wanted = {s for s in shas if r.is_digest(s)}
    by_sha: Dict[str, List[Dict[str, Any]]] = {}
    problems: List[str] = []
    read_from: List[str] = []
    if not wanted:
        return {"entries": {}, "problems": [], "read_from": []}
    for listed in versions:
        if listed.get("problem"):
            problems.append(f"{listed.get('label')}: not read: "
                            f"{' '.join(str(listed['problem']).split())}")
            continue
        if not r.is_digest(listed.get("sha256")):
            continue
        version, why = resolver.by_digest(listed["sha256"])
        if version is None:
            problems.append(f"{listed['label']}: {why}")
            continue
        try:
            entries, found = read_usage_history(version)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"usage.jsonl of {listed['label']} could not be read "
                            f"({type(exc).__name__})")
            continue
        read_from.append(listed["label"])
        for problem in found:
            problems.append(re.sub(r"^\S*usage\.jsonl", f"usage.jsonl of {listed['label']}",
                                   problem))
        for entry in entries:
            sha = entry.get("checkpoint_sha256")
            if sha in wanted:
                by_sha.setdefault(sha, []).append({**entry, "version": listed["label"]})
    for entries in by_sha.values():
        entries.sort(key=lambda e: str(e.get("at") or ""), reverse=True)
    return {"entries": by_sha, "problems": problems, "read_from": read_from}


def read_page(listing: Mapping[str, Any], *, environ: Optional[Mapping[str, str]] = None
              ) -> Dict[str, Any]:
    """The page's data for one operator listing, read once per listing: the
    cohort versions (WP1's list) and the usage history entries that name a
    listed checkpoint; each listed checkpoint's ledger records (with each
    record's run) and every record group's description come from the listing,
    which read them for its rows.
    Plain data for a `gr.State`."""
    data: Dict[str, Any] = {"listing_key": listing_key(listing), "readonly": False}
    try:
        data.update(read_versions(environ))
    except Exception:  # noqa: BLE001 - the list still shows; the usage history says why
        logger.exception("The cohort versions could not be listed")
        data.update({"versions": [], "problem": "the cohort versions could not be listed"})
    items = list(listing.get("items") or [])
    # The ledgers beside the listed checkpoints and their records' group
    # descriptions, as the shared listing read them once for its own rows
    # (`model_list.list_models`): never read a second time here.
    data["ledgers"] = dict(listing.get("ledgers") or {})
    data["contest"] = dict(listing.get("contest") or {})
    resolver = CohortVersions(data["versions"], environ)
    data["usage"] = usage_entries(data["versions"], resolver,
                                  (i.get("sha256") for i in items if ml.loadable(i)))
    return data


def _route_records() -> Dict[str, Any]:
    """The API's read-only route for the served model's recorded results
    (`get_loaded_model_evaluations`), called in this process on an event loop
    of its own: the ledger beside the served checkpoint, filtered by the served
    digest, opening no checkpoint, each record with its run and group description. The handler
    takes the served identity before its one ``await``, which reads the files
    in the threadpool, and runs to completion here."""
    from fastapi.encoders import jsonable_encoder

    from src.api.routes import evaluations

    return jsonable_encoder(asyncio.run(evaluations.get_loaded_model_evaluations()))


def read_readonly() -> Dict[str, Any]:
    """The read-only view's data: the status (for the served digest and the
    time it was read), the route's answer for the served model, and each of its
    records' group descriptions **as the route answered them** (with no problem text: no
    server path reaches a read-only request), read with the service's own
    settings."""
    data: Dict[str, Any] = {"readonly": True, "listing_key": None}
    status, problem = read_status()
    data["status_at"] = r.clock_utc(datetime.now())
    data["status_problem"] = problem
    data["served_sha"] = served_checkpoint_sha(status) if status is not None else None
    try:
        answer = _route_records()
    except Exception:  # noqa: BLE001 - a state, never a traceback
        logger.exception("The recorded results of the model in use could not be read")
        answer = {"state": "unavailable"}
    data["answer"] = answer
    data["contest"] = route_contest(answer)
    return data


def route_contest(answer: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """**Each record's group description as the route answered it**
    (`record_states.contest_states`, the one implementation), never computed
    a second time here, so this view and an API client cannot disagree
    (BACKLOG 36), by the record's key text. A record without one reads
    "comparison incomplete" where it is shown (`contest_html`), never
    agreeing. The route gives null for every value that is not a finite
    number, so it is passed on as NaN and shown "not a finite number", never
    "not reported": the report may hold NaN or text. The group's
    investigation notes as the route answered them (B40), and "cannot all be
    read" with no words, which an open answer never carries."""
    records = answer.get("records") if isinstance(answer.get("records"), list) else []
    contest: Dict[str, Dict[str, Any]] = {}
    for record in records:
        key = route_record_key(record, answer.get("checkpoint_sha256"))
        state = record.get("contest") if isinstance(record, Mapping) else None
        if key is None or not isinstance(state, Mapping):
            continue
        runs = [{**run, "values": {name: (math.nan if value is None else value)
                                   for name, value in (run.get("values") or {}).items()}}
                for run in state.get("runs") or [] if isinstance(run, Mapping)]
        contest[key_text(key)] = {**state, "runs": runs, "problems": [],
                                  "notes": [n for n in state.get("notes") or []
                                            if isinstance(n, Mapping)],
                                  "notes_problems": [] if state.get("notes_readable", True)
                                  else [""]}
    return contest


def route_record_key(record: Mapping[str, Any], checkpoint_sha: Any
                     ) -> Optional[Tuple[str, ...]]:
    """The ledger key (`KEY_FIELDS`' order) of a record as the API's record
    view shows it: the digest the route filtered by, the cohort's role and
    version digest, the measurement semantics digest."""
    key = (checkpoint_sha, _get(record, "cohort", "role"),
           _get(record, "cohort", "version_manifest_sha256"),
           record.get("measurement_semantics_digest"))
    return key if all(isinstance(part, str) and part for part in key) else None


# ---------------------------------------------------------------------------
# One record, as a person reads it
# ---------------------------------------------------------------------------
def record_view(record: Mapping[str, Any], reading: Optional[Sequence[Any]] = None, *,
                ledger: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """A ledger record as the API's record view (`RecordView`: aggregates and
    digests only, every field checked; its run and possible overlaps), plus what
    the page needs beside it: the condition group, the device and whether
    deterministic algorithms were on. `reading` is the record's
    ``[run_id, historical, problem, overlaps]`` as its ledger's boundary reads it
    (`record_views.ledger_records`). The listing gives this only the records the
    shared check already read as results (`record_views.read_records`, which
    lists every other one with its reason), so None, for a record that does
    not have the shape registration writes or whose run identity cannot be
    read (never shown half-read, never shown as historical), is a defensive
    case here; the server's log then says why in the listing's one bounded
    line (`unreadable_reason`, never an input value), naming `ledger` (the
    file it was read from) when given."""
    from src.api.services.record_views import _record_view, recorded_settings, unreadable_reason
    from src.evaluation.sidecar import RecordIdentity, record_key

    identity, overlaps = None, ()
    if reading is not None:
        run_id, historical, problem, found = reading
        identity, overlaps = RecordIdentity(run_id, bool(historical), problem), tuple(found)
    try:
        view = _record_view(dict(record), identity, overlaps).model_dump(mode="json")
        key = record_key(dict(record))
    except ValueError as exc:
        logger.warning("A ledger record%s is not shown: %s",
                       f" in {ledger}" if ledger else "", unreadable_reason(exc))
        return None
    # The record's settings as the one reader reads them (`recorded_settings`:
    # a value no answer can carry is not read, review fix RC-R1).
    regime = recorded_settings(record)["regime"]
    flag = regime.get("deterministic_algorithms")
    view["key"] = list(key)
    view["deterministic"] = flag if type(flag) is bool else None
    view["device"] = regime.get("device") if isinstance(regime.get("device"), str) else None
    view["source"] = record.get("source_artifact_digest")
    dataset = record.get("dataset_record")
    view["dataset_sha256"] = dataset.get("sha256") if isinstance(dataset, Mapping) else None
    return view


def view_from_route(record: Mapping[str, Any], checkpoint_sha: Any) -> Dict[str, Any]:
    """A record view the read-only route answered, with the same extras."""
    from src.evaluation.sidecar import ENVIRONMENT_CLASSES

    view = dict(record)
    key = route_record_key(record, checkpoint_sha)
    view["key"] = list(key) if key else None
    klass = record.get("environment_class")
    # The record's own setting, which the route reads from the ledger (no
    # checkpoint opened), so read-only shows what an operator sees; the CUDA
    # classes carry it too, a CPU run's class does not (M5-3).
    flag = record.get("deterministic_algorithms")
    view["deterministic"] = (flag if type(flag) is bool else
                             True if klass == ENVIRONMENT_CLASSES[0] else
                             False if klass == ENVIRONMENT_CLASSES[1] else None)
    view["device"] = ("cuda" if klass in ENVIRONMENT_CLASSES[:2] else
                      "cpu" if klass == ENVIRONMENT_CLASSES[2] else None)
    view["source"] = record.get("source_artifact_digest")
    return view


def regime_text(device: Any, deterministic: Any) -> str:
    """"CUDA · deterministic" from a record's regime."""
    kind = (device.split(":", 1)[0].upper() if isinstance(device, str) and device
            else "device not read")
    determinism = ("deterministic" if deterministic is True else "non-deterministic"
                   if deterministic is False else "determinism not read")
    return f"{kind} · {determinism}"


def role_text(view: Mapping[str, Any]) -> Optional[str]:
    """A version of another kind than a supplied cohort as the record's
    heading names it, by its kind and role ("A KG edge set (test)", "A
    generated split (val)", `caveats.version_words`); None for a supplied
    cohort, whose heading says "role <role>" as it always did. Never "cohort"
    for the others."""
    kind = r.record_kind(view)
    if kind == "supplied":
        return None
    words = version_words(kind, _get(view, "cohort", "role"))
    return words[:1].upper() + words[1:]


def contested_value_text(value: Any) -> str:
    """A differing run's value as `contest_html` shows it, whatever the mode:
    a finite number as recorded, unrounded (`caveats.recorded_value_text`), so
    two runs that differ never read as equal; null is "not reported"; a value
    that is not a finite number (NaN, infinity, text, an object, an integer
    too large for a float: a hand edit) is "not a finite number", never
    formatted as one."""
    if value is None:
        return "not reported"
    try:
        finite = _number(value) and math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        finite = False
    if not finite:
        return "not a finite number"
    return recorded_value_text(value)


def contest_html(state: Optional[Mapping[str, Any]], *, mode: Optional[str],
                 deterministic: Optional[bool]) -> str:
    """How a record's condition group compares, beside it: "runs under these
    conditions differ" (with what differs, each metric named in the record's
    `mode` and each run's value as recorded, `contested_value_text`) or
    "comparison incomplete"; nothing when the runs agree. Every
    caller gives the mode and whether the group records deterministic
    algorithms on (`deterministic`, from the record's regime: every run of the
    group shares it); neither is assumed. Only a deterministic group's runs
    were expected to agree, so only there is the difference amber, with ▲ and
    "— investigate"; otherwise, and when it is not known (None), it is neutral.
    A description: it hides and refuses nothing."""
    if state is None:
        return ('<div class="shep-mp-delta shep-muted">comparison incomplete: it was '
                'not read</div>')
    kind = state.get("state")
    if kind == "uncontested":
        return ""
    if kind == "contested":
        values = []
        names = state.get("differing") or []
        for name in names:
            per_run = [f"{contested_value_text(run['values'][name])} (run "
                       f"{r.run_time(run['run']) or run['run']})"
                       for run in state.get("runs") or [] if name in (run.get("values") or {})]
            if per_run:
                values.append(f"{metric_label(name, mode)} " + " vs ".join(per_run))
        # The runs' values when they are given, else the fields' names alone
        # (an API answer that could not show them), else nothing more.
        shown, fields = ", ".join(values), ", ".join(str(n) for n in names)
        if deterministic is True:
            what = shown or fields
            said = f": {what}" if what else ""
            return ('<div class="shep-mp-delta">' + r.status_mark(
                "warn", f"runs under these conditions differ — investigate{said}. "
                        "Deterministic algorithms were on, so they were expected to agree.")
                    + "</div>")
        detail = f": {shown}" if shown else f" on: {fields}" if fields else ""
        return (f'<div class="shep-mp-delta shep-muted">runs under these conditions differ'
                f'{r.e(detail)}</div>')
    # Several problems one a line (the owner's decision of 2026-11-23: never
    # glued with a semicolon); one stays on the line it explains.
    problems = [r.e(" ".join(str(p).split())) for p in state.get("problems") or []
                if str(p).strip()]
    said = (f": {problems[0]}" if len(problems) == 1 else
            ":" + "".join(f"<div>{p}</div>" for p in problems) if problems else "")
    return f'<div class="shep-mp-delta shep-muted">comparison incomplete{said}</div>'


def merged_text(view: Mapping[str, Any]) -> Optional[str]:
    """A record's merged reports, shown only when there are any: "N reports
    merged into this record before each run had its own record" (K8-6r.2)."""
    n = view.get("n_corroborating")
    if not _number(n) or not n:
        return None
    return (f"{n} report{'s' if n != 1 else ''} merged into this record before each run had "
            "its own record")


def overlap_text(view: Mapping[str, Any]) -> Optional[str]:
    """"possible overlap with record N (not recorded)": the records this one
    may be one execution with (`RecordView.historical_overlap`), never
    confirmed; None when there are none."""
    found = [n for n in view.get("historical_overlap") or [] if _number(n)]
    if not found:
        return None
    many = len(found) != 1
    return (f"possible overlap with record{'s' if many else ''} "
            f"{', '.join(str(n) for n in found)} (not recorded)")


def run_text(view: Mapping[str, Any]) -> str:
    """The run a record was registered from, or "not recorded" for a record
    merged before each run had its own record."""
    run_id = view.get("run_id")
    return f"run {run_id}" if isinstance(run_id, str) and run_id else "run not recorded"


def record_heading_html(view: Mapping[str, Any], state: Optional[Mapping[str, Any]]) -> str:
    """A record's heading on Models: its data version by its label, role (a
    version of another kind by its kind and role, `role_text`) and version
    fingerprint (one " · "), and its state as a chip: "registered #N", or
    "runs differ #N" for a group whose runs differ (neutral, amber with ▲ for
    a group that records deterministic algorithms on, which asks for
    attention and blocks nothing), with its ⓘ."""
    cohort = view.get("cohort") if isinstance(view.get("cohort"), Mapping) else {}
    sequence = _get(view, "registration", "sequence")
    kind = (state or {}).get("state")
    deterministic = view.get("deterministic") if type(view.get("deterministic")) is bool else None
    if kind == "contested":
        chip = (r.warn_chip(f"runs differ #{sequence}") if deterministic is True
                else r.chip(f"runs differ #{sequence}", "grey"))
        chip += help_button("models-contested", "Runs differ")
    else:
        chip = r.chip(f"registered #{sequence}", "ok" if kind == "uncontested" else "grey")
    role_line = role_text(view)
    role = r.e(role_line) if role_line else f"role {r.ident_html(cohort.get('role'))}"
    version = r.fingerprint_value(cohort.get("version_manifest_sha256"),
                                  what="version fingerprint", copy=False)
    return (f'<div class="shep-mp-rec-hd"><b>{r.e(cohort.get("label"))}</b> '
            f'<span class="shep-sub">{role} · version {version}</span> {chip}</div>')


def registration_html(view: Mapping[str, Any]) -> str:
    """A ledger record's Registration row (`renderers.record_rows`): when it
    was registered (its sequence is its heading's chip, `record_heading_html`,
    said once), then the run it was registered from and its report's
    fingerprint, each on a line of its own (never a chain of " · "), and its
    merged reports and a possible overlap with another record, when there
    are any."""
    sub = [f"from {r.e(run_text(view))}",
           "report " + r.fingerprint_value(view.get("source"), what="report fingerprint",
                                           copy=False)]
    sub += [r.e(text) for text in (merged_text(view), overlap_text(view)) if text]
    return (r.e(_utc_text(_get(view, "registration", "registered_at")))
            + "".join(f'<div class="shep-sub">{line}</div>' for line in sub))


def measured_of_view(view: Mapping[str, Any], state: Optional[Mapping[str, Any]]
                     ) -> Dict[str, Any]:
    """Where one record's result was measured (SPEC I.5): the loaded-model route's
    answer when the view is the route's (``where_measured``, the read-only view),
    else the record's run in its group's ``measured``
    (`record_states.record_measured`, the one read of one record: a run the group
    does not hold cannot be verified, a record naming no run was measured here)."""
    if "where_measured" in view:
        found = view.get("where_measured")
        return dict(found) if isinstance(found, Mapping) else {}
    run_id = view.get("run_id")
    return record_measured(state, run_id if isinstance(run_id, str) else None)


def record_block_html(view: Mapping[str, Any], state: Optional[Mapping[str, Any]], *,
                      dataset: Optional[str] = None) -> str:
    """**One ledger record on Models**, the operator's and the read-only
    view's alike: its heading (`record_heading_html`), how its condition
    group compares (`contest_html`) with the group's investigation notes
    (B40, `renderers.investigation_notes_html`), then the record itself **by
    the one record renderer the Test page draws a report by**
    (`renderers.record_html`, R-82): its tiles, its rows (its metrics,
    environment, dataset where `dataset` says it, and registration each a row
    of their own, never a chain of " · ") and its metrics as recorded one
    click away. Where it was measured is one plain line under its heading
    (`docs/working/packages/SPEC.md` I.5, by the one builder,
    `renderers.measured_html`: "Measured on another server · package …", "○
    Where measured: cannot be verified", nothing when here): the route's
    ``where_measured`` for the read-only view, else the record's run in its
    group's ``measured`` (`record_states.record_measured`)."""
    deterministic = view.get("deterministic") if type(view.get("deterministic")) is bool else None
    metrics = view.get("metrics") if isinstance(view.get("metrics"), Mapping) else {}
    group = contest_html(state, mode=r.record_mode(view), deterministic=deterministic)
    # Why the notes cannot all be read, with no absolute server path: the
    # dashboard's one redaction, as the Test page says the same problem.
    from src.webui.components.workspaces import path_roots, redact_server

    problems = (state or {}).get("notes_problems") or []
    roots = path_roots() if any(problems) else []
    notes = r.investigation_notes_html(
        (state or {}).get("notes") or [], problems=[redact_server(p, roots) for p in problems],
        expected=(state or {}).get("state") in ("contested", "cannot_be_checked"))
    label = r.e(_get(view, "cohort", "label"))
    # Named by its registration and report (`renderers.keep_as`): a Details
    # opened in one record is never drawn open in another model's.
    named = r.keep_as(f'{_get(view, "registration", "sequence")} {view.get("source")}')
    return (f'<section class="shep-mp-rec"{named} aria-label="Recorded result on {label}">'
            f'{record_heading_html(view, state)}{group}{notes}'
            + r.measured_html(measured_of_view(view, state), package=True)
            + r.record_html(view, metrics, registration=registration_html(view),
                            dataset=dataset)
            + "</section>")


def _by_mode(views: Sequence[Mapping[str, Any]]
             ) -> List[Tuple[Optional[str], List[Mapping[str, Any]]]]:
    """The records shown, grouped by mode, the groups in the order their modes
    are first shown and each group in the order given: no mode is put first or
    last by its name."""
    groups: Dict[Optional[str], List[Mapping[str, Any]]] = {}
    for view in views:
        groups.setdefault(r.record_mode(view), []).append(view)
    return list(groups.items())


#: The records' dataset, said once above them where every record measured
#: the selected workspace's dataset record (R-66, NEW-models-results-3): the
#: workspace line under the select says its origin, once.
RECORDS_WORKSPACE_DATASET = "Every record below measured the selected workspace's dataset."


def records_block_html(views: Sequence[Mapping[str, Any]], contest: Mapping[str, Any], *,
                       unreadable: Sequence[Mapping[str, Any]] = (),
                       workspace_dataset: Optional[str] = None) -> str:
    """The records, **grouped by mode, never mixed**, the groups in the order
    their modes are first shown, each mode's label (and a described
    measurement's note) once above its records, each record by
    `record_block_html`; then the records that cannot be read as results
    (`unreadable_html`). The same for the operator's detail and the read-only
    view.

    **The dataset is said once, by its relation** (the skill's §1.2): where
    every record measured the dataset record `workspace_dataset` names (the
    selected workspace's, whose origin the workspace line says), the block
    says so in words and no record repeats it; else, where the records share
    one origin, it is said once above them; only records whose origins differ
    each say their own."""
    parts = []
    if views:
        origins = {v.get("dataset_origin") for v in views}
        shared = len(origins) == 1 and next(iter(origins)) in r.ORIGIN_MEANING
        if r.is_digest(workspace_dataset) and all(
                v.get("dataset_sha256") == workspace_dataset for v in views):
            parts.append(f'<p class="shep-mp-p">{r.e(RECORDS_WORKSPACE_DATASET)}</p>')
            shared = True
        elif shared:
            parts.append('<p class="shep-mp-p">Dataset of every record below: '
                         f'{r.dataset_origin_html(next(iter(origins)))}.</p>')
        for mode, group in _by_mode(views):
            note = mode_note(mode)
            parts.append(f'<p class="shep-mp-p"><b>{r.e(mode_label(mode))}.</b>'
                         + (f" {r.e(note)}" if note else "") + "</p>")
            for view in group:
                key = view.get("key")
                state = contest.get(key_text(key)) if key else None
                parts.append(record_block_html(
                    view, state,
                    dataset=None if shared else r.dataset_origin_html(view.get("dataset_origin"))))
        parts.append('<p class="shep-note">The Trainer validation figure is not among these '
                     "records' metrics.</p>")
    parts.append(unreadable_html(unreadable))
    return "".join(parts)


def unreadable_html(items: Sequence[Mapping[str, Any]]) -> str:
    """The records for these weights that cannot be read as results, as the
    readers' one listing gives them (`record_views.read_records`; the API's
    ``unreadable_records``, K8-6e.1): one sentence in amber with ▲ (needs
    attention, blocks nothing; skill §6), then a small table, Index ·
    Registration · Report · Reason, every value escaped. A sequence or report
    digest the record does not carry readably is "not readable", never a
    dash. The reason is the listing's one line (`unreadable_reason`), which
    names each refused field by its path in the ledger record and never its
    value; a key the record itself carries inside an object (a metric's
    name, an exclusion reason) is named as written, as a readable record's
    metric names are shown. Nothing when there is none."""
    if not items:
        return ""
    many = len(items) != 1
    rows = []
    for item in items:
        sequence = item.get("sequence")
        digest = item.get("source_artifact_digest")
        registration = (f"#{sequence}" if _number(sequence) else
                        '<span class="shep-muted">not readable</span>')
        report = r.fingerprint_value(digest, what="report fingerprint", copy=False,
                                     missing="not readable")
        rows.append(f'<tr><td class="shep-num">{r.e(item.get("index"))}</td>'
                    f'<td class="shep-nowrap">{registration}</td><td>{report}</td>'
                    f'<td>{r.e(item.get("reason"))}</td></tr>')
    return ('<p class="shep-mp-p shep-mp-unread-p">' + r.status_mark(
                "warn", f'{len(items)} record{"s" if many else ""} for these weights cannot be read '
                        f'as {"results" if many else "a result"}. '
                        f'{"They are" if many else "It is"} kept as written.') + '</p>'
            '<div class="shep-tbl-wrap shep-mp-recwrap shep-mp-unreadwrap"><table '
            'class="shep-tbl shep-mp-unread" '
            'aria-label="Records that cannot be read"><thead><tr>'
            '<th scope="col" class="shep-num">Index</th><th scope="col">Registration</th>'
            '<th scope="col">Report</th><th scope="col">Reason</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


# ---------------------------------------------------------------------------
# The controls, the order and the view (pure)
# ---------------------------------------------------------------------------
def controls(data: Mapping[str, Any], order: Any, task: Any) -> Dict[str, Any]:
    """The page's controls as they can apply now: a task filter of the Task
    select (else all) and the order, "By family" for an operator's list (else
    newest first)."""
    chosen_task = task if task in {value for _label, value in TASK_CHOICES} else ALL_TASKS
    readonly = bool(data.get("readonly"))
    mode = BY_FAMILY if order == BY_FAMILY and not readonly else NEWEST
    return {"task": chosen_task, "order": mode}


def parent_html(item: Mapping[str, Any], row: Optional[Mapping[str, Any]],
                words: Optional[Tuple[str, str]] = None) -> str:
    """**The exact parent file a model's record names** (G03), "none: a new
    run" for a file with no parent: listed here, the file by the words of its
    Run → Checkpoint pair (`words`, `model_list.pair_words`: what it is and
    how far it trained, then "of run" and its run's option words, each a line
    with one " · "), so two files of one parent run are never one parent;
    not listed here, its run as the record names it (`renderers.run_words`,
    `fit` False: no layout); then its fingerprint by the one digest value
    with an icon Copy of the whole value (`renderers.fingerprint_value`), and
    where it is, from the family view's row: listed here, in another listed
    workspace, or not available and why; a parent a package import recorded
    (``recorded``), the grey generation instead (`recorded_parent_html`). The
    operation is the row above it (`identity_html`)."""
    sha = item.get("parent_sha256")
    if not r.is_digest(sha):
        return "none: a new run"
    fingerprint = r.fingerprint_value(sha, what="parent fingerprint")
    if words is not None:
        named = (f'<div>{r.e(words[1])}</div>'
                 f'<div class="shep-sub">of run {r.e(words[0])}</div>')
    else:
        named = (f'<div>run {r.e(r.run_words(None, item.get("parent_run"), fit=False))}'
                 '</div>')
    state = (row or {}).get("parent_state")
    lineage = [g for g in (row or {}).get("lineage") or () if isinstance(g, Mapping)]
    if state == "recorded" and lineage:
        return recorded_parent_html(item, lineage)
    if state == "listed":
        where = r.SEP + "listed here"
    elif state == "elsewhere":
        where = f'{r.SEP}in workspace <b>{r.e(row.get("parent_workspace"))}</b>'
    elif state == "unavailable":
        # Its first sentence, whole (LR2b: no character cut); the rest, with the whole
        # reason, one "Details ›" away (`identity_html`).
        reason = r.first_sentence(row.get("parent_problem") or "not found")[0]
        where = "<div>" + r.status_mark("warn", "parent unavailable: " + reason) + "</div>"
    else:
        where = ""
    if where.startswith(r.SEP):
        return f'{named}<div>{fingerprint}{where}</div>'
    return f'{named}<div>{fingerprint}</div>{where}'


def _recorded_files(generation: Mapping[str, Any]) -> str:
    """A grey generation's files: how many it saved, then each it recorded, its
    12 hex with Copy and its file name, a line each."""
    files = generation.get("files")
    count = (r.e(f"{files} saved file{'' if files == 1 else 's'}")
             if isinstance(files, int) and not isinstance(files, bool)
             else r.status_mark("neutral", r.UNKNOWN))
    lines = "".join(
        f'<div>{r.fingerprint_value(c.get("sha256"), what="recorded file digest")} '
        f'{r.ident_html(c.get("file"))}</div>'
        for c in generation.get("checkpoints") or () if isinstance(c, Mapping))
    return count + lines


def _run_unit_html(layout: Any, run: Any) -> str:
    """A run's words in a line of other words, its architecture and start time one unit
    after the one separator the shell hides at a line's end (`renderers.SEP`): "disease ·
    GATv2 2026-11-29 09:10" breaks before "GATv2", never inside that fact."""
    head, sep, rest = r.run_words(layout, run, fit=False).partition(" · ")
    return r.e(head) + (r.SEP + f'<span class="shep-nowrap">{r.e(rest)}</span>' if sep else "")


def recorded_parent_html(item: Mapping[str, Any], lineage: Sequence[Mapping[str, Any]]) -> str:
    """**A parent not on this server, as a package import recorded it** (the
    Parent row's ``recorded`` state, `docs/working/packages/SPEC.md` I.4, I.6.4;
    I.12 items 32 and 33): "○ Not on this server: disease · GATv2 2026-11-29
    09:10" (its run words, the date and time one unit), the ⓘ ``models-not-here``,
    and its record one "Details ›" away: **Task** (`package_panel.task_words`),
    **Dataset** ("Same as this workspace's", or its fingerprint where it is
    another), **Files** (how many it saved, each recorded file's 12 hex with
    Copy), **Checked here** ("● When it was imported" for a run this server read
    at import, `CHECKED_CARRIED`; "○ Not checked: as the package recorded it"
    otherwise), **Earlier** (each generation above it, its run words and its
    first recorded file's 12 hex, only when there are any) and **Recorded by**
    (the package by its name's own pieces, and when it was imported). Never a
    run here: no pick, no load. Every value read from the record is escaped."""
    from src.webui.components import package_panel as pp

    nearest = lineage[0]
    said = r.e(pp.NOT_HERE + ": ") + _run_unit_html(nearest.get("layout"), nearest.get("run"))
    dataset = nearest.get("dataset_fingerprint")
    if not r.is_digest(dataset):
        dataset_value = r.status_mark("neutral", r.NOT_RECORDED)
    elif dataset == item.get("dataset_fingerprint") and not r.dataset_exception(item):
        dataset_value = r.e(SAME_DATASET_HERE)
    else:
        dataset_value = r.fingerprint_value(dataset, what="dataset fingerprint")
    checked = (r.status_mark("ok", pp.CHECKED_CARRIED) if nearest.get("carried") is True
               else r.status_mark("neutral", pp.CHECKED_RECORDED))
    rows = [("Task", r.e(pp.task_words(nearest.get("stage"), nearest.get("task")))),
            ("Dataset", dataset_value),
            ("Files", _recorded_files(nearest)),
            ("Checked here", checked)]
    earlier = []
    for generation in lineage[1:]:
        first = next((c for c in generation.get("checkpoints") or ()
                      if isinstance(c, Mapping)), {})
        earlier.append(f'<div>{_run_unit_html(generation.get("layout"), generation.get("run"))}'
                       '</div>'
                       + (f'<div>{r.fingerprint_value(first.get("sha256"), what="recorded file digest")}'
                          '</div>' if r.is_digest(first.get("sha256")) else ""))
    if earlier:
        rows.append(("Earlier", "".join(earlier)))
    package = nearest.get("package")
    when = _utc_text(nearest.get("imported_at"))
    imported = when.endswith(" UTC")
    # The package's unit closes with the comma after it (`renderers.closed_html`), and the
    # date and its time are one unit (`renderers.bound_html`).
    rows.append(("Recorded by", r.closed_html(
        r.package_html(package) if isinstance(package, str) and package else "a package",
        f", imported {when}" if imported else "")))
    # Its record one "Details ›" away, on a line of its own under the state (the mockups' G2):
    # the state's line ends with its ⓘ, so the run's words stay one fact.
    more = (f'<details class="shep-more"{r.keep_as("recorded:" + str(item.get("sha256")))}>'
            f'<summary>{r.e(r.DETAILS_WORD)}</summary>{r.summary_list(rows)}</details>')
    return (r.marked_line("neutral", said, words_html=True,
                          after=help_button("models-not-here", pp.NOT_HERE))
            + f"<div>{more}</div>")


def changes_html(changes: Any) -> str:
    """What a branch changed from its parent, from its listed record
    (`parent_changes`, decision B4): `SAME_SETTINGS` for ``{}``; else each
    setting changed, by its words (`renderers.field_words`), with its
    parent's value and its own (`renderers.change_value`: the one
    value-words rule, never Python's repr); "not read" when the list holds
    none."""
    if not isinstance(changes, Mapping):
        return '<span class="shep-muted">not read</span>'
    if not changes:
        return r.e(SAME_SETTINGS)
    names = sorted(str(name) for name in changes)
    # One setting a line (the owner's decision of 2026-11-23).
    return "".join(f"<div>{r.e(r.field_words(name))} {r.change_value(name, changes[name])}</div>"
                   for name in names)


def family_view(listing: Mapping[str, Any], task: str) -> Optional[Dict[str, Any]]:
    """**By family's graph for the Task filter** (D04; G1-G9), from the
    listing's family view (`model_list.family_views`, one listing, nothing
    read again): ``groups``, one per family in the view's order, each with its
    runs in lineage order (a parent run before its children; how deep each
    is, its ``edges``); under
    All the files whose record was not read and those whose record is not
    readable, each group under its own `record_kind_text` word (its
    ``title``; a family's is its root node, so it has none). **Each run sits
    under the exact parent file its files record** (the family view's parent
    keys, matched by SHA-256 on the server, never by a name; another file of
    the same run is not its parent): ``edges``, one per run under a listed
    parent, ``{"from": <the exact parent file's key>, "to": <the run>}``, so
    two runs from two files of one parent run are two edges from two files;
    ``bounds``, per run whose topmost file's parent is not listed here, where
    that parent is as the family view says it (``state`` "elsewhere" with its
    ``workspace``, "unavailable" with its ``problem``, the reader's words,
    redacted, or "recorded" with its grey ``lineage``, the generations a
    package import recorded, nearest first: `docs/working/packages/SPEC.md`
    I.4) with the digest and run its record names: a boundary or grey
    generations, never a parent guessed. A run's place is its first file's (the family view lists
    each parent before its children, and every file of a run records one
    parent: a continuation writes a new run). ``keys`` are the rows (context
    rows included), ``context`` the rows kept only because a shown row
    descends from them, ``parents`` each row's exact parent file (a search
    keeps a match's ancestors by them). None when the listing carries no
    family view."""
    views = listing.get("family")
    if not isinstance(views, Mapping) or "all" not in views:
        return None
    rows = views.get(task) or []
    items = {ml.item_key(i): i for i in listing.get("items") or []}
    groups: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
    run_of = {key: ml.item_run_key(item) for key, item in items.items()}
    depth: Dict[str, int] = {}
    parents: Dict[str, str] = {}
    context: List[str] = []
    edges: List[Dict[str, str]] = []
    bounds: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        key = row.get("key")
        if key not in items:
            continue
        kind = row.get("group")
        name = (row.get("family_id") if kind == "family"
                # The server groups every file without a usable record as
                # "refused", and a record never read and a record refused say
                # different things (skill §6), each under its own word.
                else r.record_kind_text(items[key]))
        group = groups.setdefault((kind, name), {"keys": [], "runs": {}})
        group["keys"].append(key)
        if row.get("context"):
            context.append(key)
        parent = row.get("parent")
        if parent in items:
            parents[key] = parent
        run = run_of[key]
        if run not in group["runs"]:
            # A run sits under the run of its first file's exact parent file
            # (the family view lists each parent before its children).
            parent_run = run_of.get(parent) if parent in items else None
            level = depth.get(parent_run, -1) + 1 if parent_run and parent_run != run else 0
            depth[run] = level
            group["runs"][run] = {"run": run}
            if level:
                edges.append({"from": parent, "to": run})
            elif row.get("parent_state") in ("elsewhere", "unavailable", "recorded"):
                item = items[key]
                bounds[run] = {"state": row.get("parent_state"),
                               "workspace": row.get("parent_workspace"),
                               "problem": row.get("parent_problem"),
                               "sha256": item.get("parent_sha256"),
                               "run": item.get("parent_run"),
                               # A parent a package import recorded: its grey chain,
                               # nearest first (SPEC I.4), drawn by the graph.
                               "lineage": list(row.get("lineage") or ())}
    ordered = [{"node": ml.group_node(name), "title": "" if kind == "family" else name,
                "family": kind == "family", "keys": group["keys"],
                "runs": list(group["runs"].values())}
               for (kind, name), group in groups.items()]
    return {"keys": [key for group in ordered for key in group["keys"]], "groups": ordered,
            "context": context, "parents": parents, "edges": edges, "bounds": bounds}


def family_row(listing: Mapping[str, Any], key: str) -> Optional[Mapping[str, Any]]:
    """A checkpoint's row in the listing's whole family view, or None."""
    views = listing.get("family")
    rows = views.get("all") if isinstance(views, Mapping) else None
    return next((row for row in rows or [] if row.get("key") == key), None)


def shape(listing: Mapping[str, Any], data: Mapping[str, Any], ctl: Mapping[str, Any]
          ) -> Dict[str, Any]:
    """The shared list's ``view`` for these controls.

    Newest first: the Task filter and the Load note; the shared list draws
    every run, latest first, its files folded. By family: the families' tree
    (`family_view`) and the workspace its keys were read from; without a
    family view, newest first and why (``refused``)."""
    if data.get("readonly"):
        return {"note": ""}
    task = ctl.get("task") or ALL_TASKS
    newest: Dict[str, Any] = {"task": task, "note": LOAD_NOTE, "shaped_for": shaped_for(ctl)}
    if ctl.get("order") == BY_FAMILY:
        family = family_view(listing, task)
        if family is None:
            return {**newest, "refused": FAMILY_NOT_READ}
        # Its keys are this workspace's (`model_list.view_for_listing`).
        return {"task": task, **family, "workspace": listing.get("workspace"),
                "note": LOAD_NOTE, "shaped_for": shaped_for(ctl)}
    return newest


def shaped_for(ctl: Mapping[str, Any]) -> str:
    """The controls a view was shaped for, as its rows say it
    (`model_list.view_marker`) and the "Applying …" line compares
    (`PENDING_JS`): ``"<order>|<task>"``."""
    return f"{ctl.get('order') or NEWEST}|{ctl.get('task') or ALL_TASKS}"


def same_view(current: Any, view: Mapping[str, Any]) -> bool:
    """Whether the shared list already holds `view`: the redraw token one
    answer adds (`_sync`, a selection made again) means nothing else."""
    if not isinstance(current, Mapping):
        return False
    return {k: v for k, v in current.items() if k != "redraw"} == dict(view)


# ---------------------------------------------------------------------------
# The page's HTML (pure)
# ---------------------------------------------------------------------------
def list_title(listing: Mapping[str, Any]) -> str:
    """**The list panel's title, by its content and count** (R-30: it was
    "Models", the selected tab's name above it): "Checkpoints (20 in 10
    runs)", the saved files the workspace's listing holds and the runs they
    are in (an entry it could not list is not a file, `renderers.entry_place`,
    and the count line says it apart); "Checkpoints" before a list is read or
    where none is (a read-only request, an empty workspace). The count line
    under it says what the list shows of them (a filter, a search), so the two
    can differ."""
    files = [i for i in listing.get("items") or [] if r.entry_place(i) is None]
    if listing.get("refused") or not files:
        return "Checkpoints"
    runs = len({ml.item_run_key(i) for i in files})
    return f"Checkpoints ({len(files)} in {runs} run{'s' if runs != 1 else ''})"


def left_header_html(listing: Mapping[str, Any], data: Mapping[str, Any],
                     condition: Optional[str] = None) -> str:
    """The list panel's header, titled by its content (`list_title`); for a
    read-only request, why there is no list instead: after the lock, one lead
    (`LIST_NOT_SHOWN`), then D8's conditions and the codes under "Details ›"
    (`D8_CONDITIONS`, `LIST_REFUSED_REF`). The request's own condition
    (`condition`, "Operator controls only: forwarded by a proxy.") is not
    said again here: the gated Load beside the details says it, as every
    page says a control D8 refuses (`chips.operator_only`), and the header
    chip names it. An operator's header is its title alone (R-75: "operator
    controls only" is said only where D8 refuses)."""
    title = f"<h2>{r.e(list_title(listing))}</h2>"
    if listing.get("refused"):
        return (f'<div class="shep-panel-hd">{title}</div>'
                f'<div class="shep-mp-ro" role="status">'
                f'<div class="shep-reason"><span aria-hidden="true">{LOCK}</span>'
                f'<span>{r.e(LIST_NOT_SHOWN)}</span></div>'
                + r.details_list([("Who can act", r.e(D8_CONDITIONS)),
                                  ("Ref", r.literal_html(LIST_REFUSED_REF))])
                + "</div>")
    # An operator's list says nothing of operator controls: the header chip
    # says who may act, and a lock is drawn only where D8 refuses (R-75).
    return f'<div class="shep-panel-hd">{title}</div>'


def options_html(data: Mapping[str, Any], refused: Optional[str] = None,
                 listing: Optional[Mapping[str, Any]] = None) -> str:
    """Under the order options (the tools bar's note): when the order asked
    could not be applied (`refused`, the view's: By family without a family
    view), that the list stays newest first and why; nothing while `listing`
    lists no file (first use, an empty workspace: there is no list to order,
    and the list's own empty state says why)."""
    if data.get("readonly") or not refused:
        return ""
    if listing is not None and not listing.get("items"):
        return ""
    return (f'<div class="shep-reason shep-amber-t">Not ordered, so the list stays newest '
            f'first: {r.e(" ".join(str(refused).split()))}</div>')


#: Each control value in the words its option shows.
_ORDER_WORDS = {value: label for label, value in ORDER_CHOICES}
_TASK_WORDS = {value: label for label, value in TASK_CHOICES}


def controls_words(ctl: Mapping[str, Any]) -> str:
    """The controls as their options read: "By family", "By family, Task:
    Disease" (the task named when it is not every task)."""
    words = _ORDER_WORDS.get(ctl.get("order"), str(ctl.get("order")))
    task = ctl.get("task") or ALL_TASKS
    return words if task == ALL_TASKS else f"{words}, Task: {_TASK_WORDS.get(task, task)}"


#: Under the order options when the page's answer failed: what was not
#: applied and why (the error's kind, never its message, which can name a
#: server path); the list keeps what it showed.
NOT_APPLIED = ("Not applied: {wanted}. The page could not shape the list ({error}), so it "
               "still shows what it showed before.")


def failed_html(ctl: Mapping[str, Any], error: BaseException) -> str:
    """The failure line for the controls `ctl` (its ``data-failed-for`` is
    what `PENDING_JS` compares, as the rows' `shaped_for`)."""
    words = NOT_APPLIED.format(wanted=controls_words(ctl), error=type(error).__name__)
    return (f'<div class="shep-mp-failed" data-failed-for="{r.e(shaped_for(ctl))}">'
            f'{r.status_mark("error", words)}</div>')


#: The "Applying …" line under the order options (the owner's decision D05):
#: the running mark and its words, filled by `PENDING_JS`, never by the server.
PENDING_HTML = (f'<div class="shep-mp-pending" role="status" aria-live="polite">'
                f'{r.status_mark("running", "")}</div>')

#: **The "Applying …" line**: shown from the moment the operator changes Order
#: or Task until the rows drawn say they answer the controls as they read now
#: (the rows' `model_list.view_marker`, the view's `shaped_for`), so the
#: switch, the count line and the rows never disagree without a word. A
#: failed answer for the controls shown says why instead (`failed_html`). It
#: compares what the page shows (the checked Order, the Task select's option)
#: on every change of the page (a mutation observer and the controls' own
#: events); while a Task is typed into its filter, the last option chosen
#: counts. Nothing is shown before any rows are drawn (the page not yet
#: read); rows the shared list drew before the page first shaped its view
#: carry no marker and are its own order, newest first, every task. Attached
#: once per page load.
PENDING_JS = r"""
if (!window.__shepModelsPending) {
  window.__shepModelsPending = true;
  var ORDERS = __ORDERS__, TASKS = __TASKS__, UNSHAPED = __UNSHAPED__;
  var seen = false, lastTask = 'all', queued = false;
  var check = function () {
    queued = false;
    var line = document.getElementById('shep-mp-pending');
    if (!line) { return; }
    var box = line.querySelector('.shep-mp-pending'), words = line.querySelector('.shep-st-w');
    if (!box || !words) { return; }
    var radio = document.querySelector('#shep-mp-order input[type=radio]:checked');
    var taskInput = document.querySelector('#shep-mp-task input');
    var marker = document.querySelector('#shep-models-research-rows .shep-view-for');
    // Rows the shared list drew before the page first shaped its view carry
    // no marker: they are its own order, newest first, every task
    // (`UNSHAPED`), so a switch made then is announced (V-RB2-5).
    var rows = document.querySelector('#shep-models-research-rows tr[data-key]');
    var failed = document.querySelector('#shep-mp-options [data-failed-for]');
    if (taskInput && Object.prototype.hasOwnProperty.call(TASKS, taskInput.value)) {
      lastTask = TASKS[taskInput.value];
    }
    var order = radio ? radio.value : null;
    var wanted = order + '|' + lastTask;
    var drawn = marker ? marker.getAttribute('data-for') : (rows ? UNSHAPED : null);
    if (drawn) { seen = true; }
    var pending = seen && order !== null && drawn !== wanted
      && !(failed && failed.getAttribute('data-failed-for') === wanted);
    var text = '';
    if (pending) {
      var parts = drawn ? drawn.split('|') : [null, null];
      var named = [];
      if (!drawn || parts[0] !== order) { named.push(ORDERS[order] || order); }
      if ((drawn && parts[1] !== lastTask) || (!drawn && lastTask !== 'all')) {
        var label = Object.keys(TASKS).find(function (k) { return TASKS[k] === lastTask; });
        named.push('Task: ' + (label || lastTask));
      }
      text = 'Applying ' + named.join(', ') + '…';
    }
    if (words.textContent !== text) { words.textContent = text; }
    box.classList.toggle('shep-on', pending);
  };
  var soon = function () {
    if (!queued) { queued = true; window.requestAnimationFrame(check); }
  };
  new MutationObserver(soon).observe(document.body, {
    childList: true, subtree: true, attributes: true,
    attributeFilter: ['class', 'data-for', 'data-failed-for']});
  ['click', 'input', 'change', 'keyup', 'focusout'].forEach(function (kind) {
    document.addEventListener(kind, soon, true);
  });
  soon();
}
""".replace("__ORDERS__", json.dumps(_ORDER_WORDS)).replace(
    "__TASKS__", json.dumps({label: value for label, value in TASK_CHOICES})).replace(
    "__UNSHAPED__", json.dumps(f"{NEWEST}|{ALL_TASKS}"))


def _served_line(listing: Mapping[str, Any]) -> str:
    """What is served for diagnosis, as the listing's status read says it; "not
    read yet" before any read (the page as built, before its first listing),
    never "nothing is in use" (M5-3 review UI-4)."""
    if not listing.get("status_read"):
        return "in use for diagnosis: not read yet"
    served = listing.get("served_sha")
    if served:
        return ("in use for diagnosis: model "
                + r.fingerprint_value(served, what="model fingerprint", copy=False))
    if listing.get("status_problem"):
        return "in use for diagnosis: not read"
    return "nothing is in use for diagnosis"


def saved_files_html(item: Mapping[str, Any], files: Sequence[Tuple[str, str]], *,
                     in_use: Collection[str] = (), generation: Optional[int] = None) -> str:
    """**The selected checkpoint's run's saved files** (By family's details:
    the graph's node is a run, so the files it holds are said here; G2, G3):
    each by its Run → Checkpoint words (`files`, `model_list.checkpoint_choices`:
    what it is and how far it trained, in the list's order), the one shown
    said so in words and ``aria-current`` (never by colour alone), each other
    one a button that picks it by the list's one selection
    (`model_list.PICK_ACT` through `renderers.TRIGGER_JS`, as a row's click
    does: `create_models_page` gives this region to the list's ``picks``),
    and another one served for diagnosis (`in_use`, its key) with the chip the
    graph's node has (the shown one's is the header's, said once). The list
    says the `generation` of the listing it was drawn from (``data-gen``), sent
    with each pick, as the list's rows send theirs (`model_list.ListClock`).
    Everything escaped."""
    shown = ml.item_key(item)
    chip = r.chip(ml.PRESETS["research"].in_use_label, "accent")
    rows = []
    for label, key in files:
        if key == shown:
            rows.append(f'<li aria-current="true" tabindex="-1" data-key="{r.e(key)}">{r.e(label)}'
                        f' <span class="shep-muted">({r.e(SHOWN_FILE)})</span></li>')
        else:
            rows.append(f'<li><button type="button" class="shep-link" data-act="{ml.PICK_ACT}" '
                        f'data-key="{r.e(key)}">{r.e(label)}</button>'
                        f'{chip if key in in_use else ""}</li>')
    gen = f' data-gen="{int(generation)}"' if generation is not None else ""
    return f'<ul class="shep-mp-files"{gen}>{"".join(rows)}</ul>'


def family_html(item: Mapping[str, Any], row: Optional[Mapping[str, Any]]) -> str:
    """**The Family row**: its own run where it is the family's root, its parent's
    run where the Parent row names that run, else the run by name; a root a
    package import recorded and this server does not hold is marked so, "○ Not on
    this server: run base · 2026-11-28 10:15" (`docs/working/packages/SPEC.md`
    I.12 item 32), the run's date and time one unit, unless that root is the
    parent the Parent row marks so already: then its relation, as where the
    parent is here (each fact once, review UX-11)."""
    from src.webui.components import package_panel as pp

    family = item.get("family_id")
    recorded = (row or {}).get("parent_state") == "recorded" and any(
        isinstance(g, Mapping) and g.get("run") == family for g in (row or {}).get("lineage") or ())
    if recorded and family == item.get("parent_run"):
        return r.e(PARENT_FAMILY)
    if recorded:
        said = r.e(pp.NOT_HERE + ": run ") + _run_unit_html(None, family)
        return r.status_mark("neutral", said, words_html=True)
    return r.e(OWN_FAMILY if family == item.get("run")
               else PARENT_FAMILY if family == item.get("parent_run")
               and r.is_digest(item.get("parent_sha256"))
               else f'run {r.run_words(None, family, fit=False)}')


def identity_html(item: Mapping[str, Any], row: Optional[Mapping[str, Any]], *,
                  workspaces: Sequence[Mapping[str, Any]] = (),
                  parent_words: Optional[Tuple[str, str]] = None,
                  files: Sequence[Tuple[str, str]] = (), in_use: Collection[str] = (),
                  generation: Optional[int] = None) -> str:
    """**The selected checkpoint's details, as one summary list** (the
    skill's §4, README §5): its model fingerprint (12 hex with its Copy: the
    table shows each row's, this is the chosen one's to copy) and its file
    (the title names its run, which two files of one run share); its dataset by
    its relation to the workspace chosen above, whose identity that line says
    once (`renderers.dataset_relation_html`: "the selected workspace's
    current dataset", or which dataset, its fingerprint and "synthetic" where
    it is another); its kind
    (`renderers.model_kind_text`: a task model with a frozen graph backbone
    says so); for a model record its operation, the exact parent file (by
    `parent_words`, its Run → Checkpoint pair, where it is listed here), its
    whole fingerprint one Copy away and where it is (`parent_html`), for a branch the settings it changed from its
    parent, each with both values, or that it kept them all (`changes_html`),
    its family (its own run where it is the family's root, its parent's
    where the Parent row names that run, else the run by name), its encoder and
    its relation to the paper (axis 2: "matches the reference recipe" with
    what that recipe is, or the fields that differ); and the Trainer's
    validation figure, a row like every details list's (`renderers.validation_value`),
    never a box of its own. With `files` (By family, the run's files the list
    draws, more than one: `detail_parts`), its run's saved files under the
    file, each other one picked from there, the one in use said
    (`saved_files_html`, `in_use`). Its family, encoder and relation to the
    paper (its lineage and recipe, so the records' line and "Test this model ›"
    stay in view under the list: the owner's D1), its run directory, its whole
    fingerprint and its parent's are one "Details ›" away (the skill's §5: the full
    provenance one click away; G3: the exact parent's digest read whole, not
    only copied), and so is why the parent is unavailable where the Parent row
    says only its first sentence (`renderers.first_sentence`). Model Facts' Task and Configuration
    rows say the kind and axis 1 elsewhere; neither is repeated here."""
    sha = item.get("sha256")
    architecture, run, filename = (item.get("architecture"), item.get("run"),
                                   item.get("filename"))
    unknown = r.status_mark("neutral", r.UNKNOWN)
    rows = [("Fingerprint", r.fingerprint_value(sha, what="model fingerprint")),
            ("File", r.ident_html(filename) if filename else unknown),
            *([("Saved files", saved_files_html(item, files, in_use=in_use,
                                                generation=generation))]
              if len(files) > 1 else []),
            ("Dataset", r.dataset_relation_html(item, workspaces)),
            ("Kind", r.e(r.model_kind_text(item)))]
    if item.get("record") == "model":
        operation = item.get("operation")
        differences = item.get("differences")
        if differences:
            relation = "differs in: " + ", ".join(
                f'<span title="{r.e(d)}">{r.e(r.field_path_words(d))}</span>'
                for d in differences)
        elif differences is not None:
            relation = (f'matches the reference recipe<div class="shep-sub">'
                        f'{r.e(REFERENCE_ANCHOR)}</div>')
        else:
            relation = r.status_mark("neutral", r.UNKNOWN)
        # The tree's own words for its run (`renderers.operation_words`: a
        # fine-tune full, frozen or partly frozen), one spelling on the screen.
        rows += [("Operation", r.e(r.operation_words(item))),
                 ("Parent", parent_html(item, row, parent_words)),
                 *([("Settings changed", changes_html(item.get("parent_changes")))]
                   if operation == "branch" else [])]
        # Its lineage and recipe one "Details ›" away (the owner's D1, LR3b's DR-1): the
        # family follows from the Parent row, the encoder is the title's architecture, and the
        # relation to the paper's recipe can run to several lines; drawn in the list they put
        # the records' line and "Test this model ›" under the region's edge at 1550 x 830.
        lineage = [("Family", family_html(item, row)),
                   ("Encoder", r.e(r.architecture_label(item.get("encoder")))),
                   ("Relation to the paper", relation)]
    else:
        lineage = []
    rows.append(("Validation", r.e(r.validation_value(r.validation_figure(item),
                                                      read=r.record_read(item)))))
    provenance = [*lineage,
                  ("Run directory", r.ident_html(f"{architecture}/{run}") if architecture and run
                   else unknown),
                  ("Whole fingerprint", r.fingerprint_value(sha, full=True, copy=False))]
    if item.get("record") == "model" and r.is_digest(item.get("parent_sha256")):
        provenance.append(("Parent fingerprint",
                           r.fingerprint_value(item.get("parent_sha256"), full=True, copy=False)))
        problem = " ".join(str((row or {}).get("parent_problem") or "").split())
        if (row or {}).get("parent_state") == "unavailable" and r.first_sentence(problem)[1]:
            provenance.append(("Parent unavailable", r.e(problem)))
    return (r.summary_list(rows, classes="shep-mp-ident",
                           helps={"Fingerprint": ("model-fingerprint", "Model fingerprint"),
                                  "Validation": ("validation-trainer", "Validation (Trainer)")})
            + r.details_list(provenance, of=ml.item_key(item)))


def detail_parts(listing: Mapping[str, Any], data: Mapping[str, Any], key: Any,
                 ctl: Mapping[str, Any], *, search: Any = "") -> Dict[str, Any]:
    """The detail of the selected checkpoint (operator), or the read-only view,
    for the controls `ctl` and the list's `search`. Returns ``header``,
    ``top``, ``records``, ``usage`` (HTML) and ``seg`` (the segment labels, or
    None when the segments are not shown; Results' content is its own
    handlers', `results_segment`)."""
    if data.get("readonly"):
        return readonly_parts(data)
    item = ml.find_item(listing, key)
    if item is None:
        # Its empty state by cause (the skill's §9): nothing listed to select
        # (first use, an empty folder or workspace: the list says why, once),
        # else what selecting a row shows.
        nothing = listing.get("status_read") and not listing.get("items")
        return {"header": ('<div class="shep-panel-hd"><h2>Details</h2>'
                           f'<span class="shep-panel-right">{_served_line(listing)}</span></div>'),
                "top": f'<p class="shep-empty">{r.e(DETAIL_NOTHING if nothing else DETAIL_SELECT)}</p>',
                "records": "", "usage": "", "seg": None}
    in_use = bool(listing.get("served_sha")) and item.get("sha256") == listing.get("served_sha")
    # In use: its tag says so, and what is served is this model, said once;
    # not in use: the model that is, by its own fingerprint (another fact).
    tag = r.chip("In use (Diagnosis)", "accent") if in_use else r.chip("not in use", "grey")
    # Which model is served, only where it is another one (R-67): with none
    # served, "not in use" says all there is, once.
    served = ("" if in_use or (listing.get("status_read") and not listing.get("served_sha")
                               and not listing.get("status_problem"))
              else f'<span class="shep-panel-right">{_served_line(listing)}</span>')
    # The title names the row (`SCROLL_JS` waits for it) and takes the focus.
    # The model in use and Back to the list (drawn stacked) are one end group: they stay together
    # at the header's end, on the title's line or wrapped under it as one.
    end = f'<span class="shep-mp-hd-end">{served}{BACK_BUTTON}</span>' if served else BACK_BUTTON
    header = (f'<div class="shep-panel-hd"><h2 tabindex="-1" data-key="{r.e(ml.item_key(item))}">'
              f'{r.model_name_html(item)}</h2>{tag}{end}</div>')
    workspaces = listing.get("workspaces") or []
    if not ml.loadable(item):
        # Its state and why in visible words (never a hover title alone,
        # NEW-models-results-4), as its row in the list says them, and the
        # loader's reference whole under them.
        state = r.unreadable_words(item)
        why = item.get("problem") or "its digest was not read"
        lead, _sep, ref = str(why).partition("; Ref: ")
        top = r.summary_list([
            ("File", r.ident_html(item.get("filename"))),
            ("State", r.status_mark("warn", state[:1].upper() + state[1:] + ": cannot be loaded")),
            ("Reason", r.e(" ".join(lead.split()))
             + (f'<div class="shep-sub">Ref: {r.e(ref)}</div>' if ref else "")),
        ], classes="shep-mp-ident")
        return {"header": header, "top": top, "records": "", "usage": "", "seg": None}
    # Model Facts' warnings for a listed file (`listed`: no synthetic banner,
    # which speaks of "the served workspace"; the workspace line and the
    # Dataset row say synthetic for this checkpoint).
    facts = r.facts_from_checkpoint(item, workspaces, listed=True)
    warnings = "".join(r.warning_html(h, d) for h, d in facts.warnings)
    row = family_row(listing, ml.item_key(item))
    parent = (row or {}).get("parent")
    listed = {ml.item_key(i): i for i in listing.get("items") or []}
    parent_words = (ml.pair_words(listed).get(parent)
                    if row and row.get("parent_state") == "listed" else None)
    # The family graph draws a run as one node: its saved files are said
    # here, the ones the list draws (`model_list.drawn_files`: a Task filter
    # keeps a shown run's parent file only, a search its matches), each a pick
    # the list's one selection accepts and draws, so a pick here changes
    # nothing the list shows but the file selected; none for a selection the
    # list does not draw (it says so above the graph). Each by its words among
    # all its run's files, as the Checkpoint select names it. Newest first
    # names each in its rows.
    files: List[Tuple[str, str]] = []
    view = shape(listing, data, ctl) if ctl.get("order") == BY_FAMILY else {}
    if isinstance(view.get("edges"), (list, tuple)):
        run = ml.item_run_key(item)
        drawn = ml.drawn_files(listing, view, ml.PRESETS["research"], run, search=search)
        if ml.item_key(item) in drawn:
            files = [(label, k) for label, k in
                     ml.checkpoint_choices(listed, ml.runs_of(listed).get(run, []))
                     if k in drawn]
    served_sha = listing.get("served_sha")
    top = (identity_html(item, row, workspaces=workspaces, parent_words=parent_words,
                         files=files,
                         in_use={k for _label, k in files
                                 if served_sha and listed[k].get("sha256") == served_sha},
                         generation=ml.list_generation(listing))
           + warnings)
    ledger = (data.get("ledgers") or {}).get(ml.item_key(item))
    chosen = next((w for w in workspaces if w.get("name") == listing.get("workspace")), {})
    records, count, contested, unreadable = _records_for_item(
        ledger, data, workspace_dataset=_get(chosen, "dataset_record", "sha256"))
    usage, n_usage = usage_html(item, data)
    # The results, then the rest named apart: one " · " (skill §5); a count
    # only where there is something to count (R-68: never "· 0").
    notes = [f"{unreadable} not readable"] if unreadable else []
    if contested:
        notes.append(f"{contested} where runs differ")
    seg_records = "Recorded results" + (f" · {count}" if count else "") + (
        f" ({', '.join(notes)})" if notes else "")
    return {"header": header, "top": top, "records": records, "usage": usage,
            "seg": [(seg_records, RECORDS),
                    ("Usage history" + (f" · {n_usage}" if n_usage else ""), USAGE),
                    ("Results", RESULTS)]}


#: **What the records segment says when it holds no result, per cause**
#: (R-68, the skill's §9; the owner's D1 of 2026-11-24, R-LOAD): one state
#: line, its "Details ›" and one action. The state is an absence (the grey
#: mark, the skill's §6), said as the one notice says a state
#: (`renderers.notice_block`: R-DETAILS puts "Details ›" on the state's
#: line); why it is empty and how a result gets here are its term rows, one
#: click away; never a file's name, never "ledger". An absence is never read
#: as "never evaluated" (`caveats.RECORD_ABSENCE`'s meaning, said in these
#: words, `RECORDS_NOT_EVALUATED`, kept verbatim in the "Why" row). The
#: operator's next step is one action, "Test this model ›", in view under the
#: line: the Test page with this checkpoint chosen (`ctx.test_model`,
#: `ctx.go`; wired in `create_models_page`).
RECORDS_NEXT = ("Start a test of it with Register when the run ends checked. Its result then "
                "appears here.")
#: The action's label and its act (`renderers.TRIGGER_JS`).
TEST_THIS = "Test this model ›"
TEST_ACT = "test"
RECORDS_NOT_EVALUATED = ("That does not mean these weights were never evaluated: a result "
                         "registered beside another copy of them is not shown here.")
#: Per cause: the state, and why the segment holds no result (its "Why" row, before
#: `RECORDS_NOT_EVALUATED`).
RECORDS_EMPTY = {
    "no_ledger": ("No recorded result yet", "No result is registered beside this checkpoint."),
    "none": ("No recorded result for these weights",
             "The results registered beside this checkpoint are of other weights."),
}
#: The read-only view's next step: recording a result is an operator control.
RECORDS_NEXT_READONLY = ("Recording a result is an operator control: an operator tests the "
                         "model on the Test page.")


def records_empty_html(cause: str, *, readonly: bool = False) -> str:
    """The records segment with no result, for one cause (`RECORDS_EMPTY`):
    its state on one line with its "Details ›" (why it is empty, its caveat
    kept verbatim, and, for an operator, how a result gets here), then one
    next step in view: for an operator the action "Test this model ›" (the
    Test page with this checkpoint chosen), for a read-only request who can
    act, with no action."""
    title, why = RECORDS_EMPTY[cause]
    rows = [f"Why: {why} {RECORDS_NOT_EVALUATED}"]
    if readonly:
        step = f'<p class="shep-mp-p">{r.e(RECORDS_NEXT_READONLY)}</p>'
    else:
        rows.append(f"Next: {RECORDS_NEXT}")
        step = (f'<p class="shep-mp-act"><button type="button" class="shep-link" '
                f'data-act="{TEST_ACT}">{r.e(TEST_THIS)}</button></p>')
    state = r.notice_block({"kind": "neutral", "summary": title, "details": tuple(rows)})
    return f'<div class="shep-mp-empty">{state}{step}</div>'


def _records_for_item(ledger: Optional[Mapping[str, Any]], data: Mapping[str, Any], *,
                      workspace_dataset: Optional[str] = None) -> Tuple[str, int, int, int]:
    """The ledger entry's block, how many records read as results, how many of
    them are in a group whose runs differ, and how many records cannot be read
    as results: the listing classified them once (`record_views.ledger_records`, the
    readers' one listing), so a record is never counted as both. A segment with
    no result says why, per cause (`records_empty_html`); `workspace_dataset`
    is the selected workspace's dataset record, which the records' dataset is
    said by (`records_block_html`)."""
    if ledger is None:
        return ('<p class="shep-mp-p shep-muted">The recorded results beside this checkpoint '
                'were not read with this list. They are read again when the page is shown.</p>',
                0, 0, 0)
    if ledger["state"] == "not_read":
        return ('<p class="shep-mp-p">' + r.status_mark(
                    "warn", "The recorded results beside this checkpoint cannot be read, so none "
                            "is shown: " + str(ledger.get("problem") or "no reason given"))
                + "</p>", 0, 0, 0)
    if ledger["state"] in RECORDS_EMPTY:
        return records_empty_html(ledger["state"]), 0, 0, 0
    views = []
    readings = ledger.get("readings") or [None] * len(ledger["records"])
    for record, reading in zip(ledger["records"], readings):
        view = record_view(record, reading, ledger=ledger.get("ledger"))
        if view is not None:  # read as a result by the listing; the view adds the page's extras
            views.append(view)
    views.sort(key=lambda v: -(_get(v, "registration", "sequence") or 0))
    unreadable = [item for item in ledger.get("unreadable") or [] if isinstance(item, Mapping)]
    contest = data.get("contest") or {}
    contested = sum(1 for v in views
                    if (contest.get(key_text(v["key"])) or {}).get("state") == "contested")
    return (records_block_html(views, contest, unreadable=unreadable,
                               workspace_dataset=workspace_dataset),
            len(views), contested, len(unreadable))


def usage_entry_html(entry: Mapping[str, Any]) -> str:
    kind = entry.get("kind")
    when = _utc_text(entry.get("at"))
    version = r.e(entry.get("version"))
    if kind == "test_run":
        from src.evaluation.report_store import entry_mode

        recorded = entry.get("metrics")
        metrics = recorded if isinstance(recorded, Mapping) else {}
        # Named in the entry's own mode, which the figure's label carries; an
        # entry that records none reads "Measurement mode not recorded".
        mode = entry_mode(entry)
        what = "Test run"
        columns = RECORD_COLUMNS.get(mode)
        n_ranked = entry.get("n_ranked")
        counted = type(n_ranked) is int
        if columns is None:
            # What n_ranked counts: a KG link-prediction run's pairs, any
            # other mode's cases.
            unit = "pairs" if mode == "kg_link_prediction" else "cases"
            figure = (f"{mode_label(mode)}, "
                      + (f"{n_ranked} {unit}" if counted else f"{unit[:-1]} count not recorded"))
        else:
            value = f"{metric_label(columns[0], mode)} {fmt_metric(columns[0], metrics.get(columns[0]))}"
            figure = (f"{value} over {n_ranked} ranked cases" if counted
                      else f"{value}, case count not recorded")
        # One " · " per line (the skill's §5): the figure, then how it ran,
        # then every metric the entry records, as recorded, one click away.
        how = (regime_text(entry.get("device"), entry.get("deterministic"))
               + (", registration asked" if entry.get("record_requested") else ""))
        listed = (r.recorded_metrics_fold(metrics)
                  if recorded is None or isinstance(recorded, Mapping) else
                  '<span class="shep-mp-ln shep-muted">metrics not readable as recorded'
                  '</span>')
        detail = f"run {entry.get('run_id')}"
        return (f'<tr><td class="shep-nowrap">{r.e(when)}</td><td>{version}</td>'
                f'<td><div class="shep-w600">{r.e(what)}</div><div class="shep-sub">'
                f'{r.e(detail)}</div></td><td><div>{r.e(figure)}</div>'
                f'<div class="shep-sub">{r.e(how)}</div>{listed}</td></tr>')
    elif kind == "registered":
        what = "Registered"
        result = f"#{entry.get('sequence')} · {entry.get('outcome')}"
        detail = f"report of run {entry.get('run_id')}"
    elif kind == "imported":
        # A report a package import published here (SPEC I.5): the event, kept
        # beside the mark the scan reads; the usage history decides nothing.
        what = "Imported"
        result = (f"from package {entry.get('package')}" if entry.get("package")
                  else "from a package")
        detail = f"run {entry.get('run_id')}"
    elif kind == "model_load":
        # Kept as written: no Load writes one since By test score retired
        # (K8-6d). Its metric is said as recorded, never given a mode it does
        # not record.
        what = "Model load from an ordered list"
        loaded = entry.get("loaded")
        result = ("loaded" if loaded is True else
                  f"not loaded: {entry.get('why') or 'no reason recorded'}")
        detail = (f"ordered by {entry.get('metric') or 'a metric not recorded'} · scoring "
                  f"semantics {r.short_hex(entry.get('scoring_semantics_digest'))}")
    else:
        what, result, detail = str(kind or "entry"), "", ""
    return (f'<tr><td class="shep-nowrap">{r.e(when)}</td><td>{version}</td>'
            f'<td><div class="shep-w600">{r.e(what)}</div><div class="shep-sub">{r.e(detail)}'
            f'</div></td><td>{r.e(result)}</td></tr>')


def usage_html(item: Mapping[str, Any], data: Mapping[str, Any]) -> Tuple[str, int]:
    """The usage history entries naming this checkpoint, newest first; with no
    cohort version read, why (the registry's own reason, when it gave one)."""
    usage = data.get("usage") or {}
    entries = (usage.get("entries") or {}).get(item.get("sha256")) or []
    read_from = usage.get("read_from") or []
    unread = "no cohort version was read" + (
        f" ({' '.join(str(data['problem']).split())})" if data.get("problem") else "")
    parts = [f'<p class="shep-mp-p">Entries naming this checkpoint in the usage history of '
             f'every listed cohort version{help_button("models-usage", "Usage history")}: '
             f'{r.e(", ".join(read_from) if read_from else unread)}.</p>']
    if entries:
        shown = entries[:USAGE_SHOWN]
        more = (f'<p class="shep-note">The latest {USAGE_SHOWN} of {len(entries)} entries are '
                'shown.</p>' if len(entries) > USAGE_SHOWN else "")
        parts.append('<div class="shep-tbl-wrap shep-mp-recwrap"><table class="shep-tbl '
                     'shep-mp-usage" aria-label="Usage history"><thead><tr><th scope="col">When'
                     '</th><th scope="col">Cohort version</th><th scope="col">What</th>'
                     '<th scope="col">Result</th></tr></thead><tbody>'
                     + "".join(usage_entry_html(e) for e in shown) + "</tbody></table></div>"
                     + more)
    else:
        parts.append('<p class="shep-mp-p shep-muted">No usage history entry names this '
                     'checkpoint.</p>')
    for problem in usage.get("problems") or []:
        parts.append(f'<p class="shep-mp-p shep-amber-t">{r.e(problem)}</p>')
    return "".join(parts), len(entries)


def readonly_parts(data: Mapping[str, Any]) -> Dict[str, Any]:
    """"Recorded results of the model in use": the served digest (from
    the status), then the route's records for it, each with its run and its
    group's description. Nothing here opened a checkpoint."""
    header = (f'<div class="shep-panel-hd"><h2>{r.e(READONLY_TITLE)}</h2>'
              f'<span class="shep-panel-right">{r.e(READONLY_WHERE)}</span></div>')
    answer = data.get("answer") or {}
    served = data.get("served_sha")
    state = answer.get("state")
    note = f'<p class="shep-note">{r.e(NO_LOAD_HERE)}</p>'
    if data.get("status_problem"):
        top = (f'<p class="shep-mp-p shep-muted">What is served cannot be read now '
               f'({r.e(data["status_problem"])}), so no recorded result is shown.</p>')
        return {"header": header, "top": top, "records": note, "usage": "", "seg": None}
    if served:
        top = (f'<div class="shep-digest"><span class="shep-dl">Model in use: model fingerprint '
               f'(checkpoint sha256, the status read {r.e(data.get("status_at"))}) · records are '
               f'found by this digest</span><code class="shep-full">{r.e(served)}</code>'
               f'{copy_button(served, "the full model fingerprint of the model in use")}</div>')
    else:
        top = ""
    if state == "unavailable" or state not in ("no_model", "no_ledger", "ledger_not_read",
                                               "no_records", "records"):
        body = '<p class="shep-mp-p shep-amber-t">The recorded results could not be read.</p>'
    elif answer.get("checkpoint_sha256") != served:
        body = f'<p class="shep-mp-p shep-amber-t">{r.e(RECORDS_MODEL_CHANGED)}</p>'
    elif state == "no_model":
        body = ('<p class="shep-mp-p">No model is loaded, so there are no recorded results to '
                'look up.</p>')
    elif state in ("no_ledger", "no_records"):
        body = records_empty_html("no_ledger" if state == "no_ledger" else "none",
                                  readonly=True)
    elif state == "ledger_not_read":
        body = ('<p class="shep-mp-p">' + r.status_mark(
                    "warn", "The recorded results beside the model in use cannot be read, so "
                            "none is shown: " + str(_get(answer, "ledger", "problem")
                                                    or "no reason given")) + "</p>")
    else:
        views = [view_from_route(rec, answer.get("checkpoint_sha256"))
                 for rec in answer.get("records") or [] if isinstance(rec, Mapping)]
        views.sort(key=lambda v: -(_get(v, "registration", "sequence") or 0))
        body = records_block_html(views, data.get("contest") or {},
                                  unreadable=[item for item in
                                              answer.get("unreadable_records") or []
                                              if isinstance(item, Mapping)])
    return {"header": header, "top": top, "records": body + note, "usage": "", "seg": None}


# ---------------------------------------------------------------------------
# The component
# ---------------------------------------------------------------------------
def create_models_page(ctx: Any) -> None:
    """Build Research › Evaluate › Models (the page contract: `src/webui/shell.py`)."""
    # The Results segment's module reads this one's words and renderers, so it
    # is imported here, never at the top (no import cycle); so is the export's.
    from src.webui.components import model_export as me
    from src.webui.components import package_panel as pp
    from src.webui.components import results_segment as rs

    ctx.help.topics(PAGE_HELP)
    ctx.help.topics(rs.SEGMENT_HELP)
    data_state = gr.State({"readonly": False, "listing_key": None, "versions": [], "ledgers": {},
                           "contest": {}, "usage": {}})
    #: True from "Reload with …" until the page reads its data after that Load.
    stale_state = gr.State(False)
    #: The last checkpoint selected, ``{"workspace", "key"}``: selected again after a Load.
    last_state = gr.State(None)
    parts: Dict[str, Any] = {}

    def head() -> Dict[str, Any]:
        parts["lhd"] = plain_html(left_header_html({}, {}), elem_id="shep-mp-hd")
        parts["wsline"] = plain_html("", elem_id="shep-mp-wsline")
        parts["task"] = gr.Dropdown(label="Task", choices=TASK_CHOICES, value=ALL_TASKS,
                                    interactive=True, elem_id="shep-mp-task")
        return parts

    def tools() -> None:
        # The Order group in the list's tools bar, after the search group
        # (`model_list.create_model_list`'s `tools`): one line while both fit,
        # Order under Search, whole, when they do not (B-03: the note beside
        # it squeezed the search box to 22 px). What the order could not do
        # and the "Applying …" line are the bar's notes, rows of their own.
        with gr.Row(elem_id="shep-mp-controls", elem_classes=["shep-grp", "shep-mp-controls",
                                                             "shep-mp-order-row"]):
            plain_html('<span class="shep-bar-lbl">Order</span>', elem_id="shep-mp-order-lbl")
            parts["order"] = gr.Radio(choices=ORDER_CHOICES, value=NEWEST, label="Order",
                                      show_label=False, interactive=False,
                                      elem_id="shep-mp-order", elem_classes=["shep-seg"],
                                      container=False)
            plain_html(help_button("models-ordering", "Order"), elem_id="shep-mp-order-i")
        parts["options"] = plain_html("", elem_id="shep-mp-options",
                                      elem_classes=["shep-bar-note"])
        plain_html(PENDING_HTML, elem_id="shep-mp-pending", js_on_load=PENDING_JS,
                   elem_classes=["shep-bar-note"])

    def foot() -> Any:
        with gr.Column(elem_id="shep-mp-detail", elem_classes=["shep-mp-detail", "shep-edge"]) \
                as column:
            parts["detail_hd"] = plain_html(detail_parts({}, {}, None, {})["header"],
                                            elem_id="shep-mp-detail-hd", js_on_load=SCROLL_JS)
            with gr.Column(elem_id="shep-mp-detail-bd", elem_classes=["shep-mp-detail-bd"]):
                parts["detail_top"] = plain_html(detail_parts({}, {}, None, {})["top"],
                                                 elem_id="shep-mp-detail-top",
                                                 js_on_load=r.TRIGGER_JS + PICKED_JS)
                parts["seg"] = gr.Radio(choices=[("Recorded results", RECORDS),
                                                 ("Usage history", USAGE),
                                                 ("Results", RESULTS)], value=RECORDS,
                                        show_label=False, label="Shown", visible=False,
                                        elem_id="shep-mp-seg", elem_classes=["shep-seg"],
                                        container=False)
                parts["records"] = plain_html("", elem_id="shep-mp-records",
                                              js_on_load=r.TRIGGER_JS)
                parts["usage"] = plain_html("", elem_id="shep-mp-usage", visible=False)
                parts["results"] = rs.create_results_segment()
        # Export with its workspace… beside Load; its own phrase beside it on the buttons' row
        # while that row holds it on one line, else (and a longer line always) under Load's
        # reason, from Export's edge (SPEC E.7's foot grid, `PAGE_CSS`: the shell's
        # ``shep-beside-cell`` measure); the causes it shares with Load are Load's line's.
        parts["export"] = gr.Button(pp.EXPORT_MODEL, interactive=False, elem_id=me.EXPORT_ID,
                                    scale=0)
        parts["export_note"] = plain_html("", elem_id=me.NOTE_ID, js_on_load=r.TRIGGER_JS,
                                          elem_classes=["shep-beside-cell"])
        return column

    def aside() -> Dict[str, Any]:
        parts["aside"] = me.build_aside()
        return parts["aside"]

    with gr.Row(elem_classes=["shep-page", "shep-models"], equal_height=False):
        # The details' "Saved files" pick through the list's one selection.
        handle = ctx.create_model_list("research", head=head, tools=tools, foot=foot,
                                       picks=lambda: [parts["detail_top"]], aside=aside,
                                       also_described=(me.EXPORT_ID,))

    control_inputs = [parts["order"], parts["task"]]
    page_outputs = [data_state, handle.view, parts["task"], parts["order"], parts["options"],
                    parts["lhd"], parts["wsline"], parts["detail_hd"], parts["detail_top"],
                    parts["seg"], parts["records"], parts["usage"],
                    parts["results"]["column"]]

    def detail_updates(listing, data, selected, ctl, seg_value, query) -> Tuple[Any, ...]:
        """The detail's header, top, segments, records, usage history and the
        Results segment's column (its content is its own handlers'); the
        segment shown is kept across selections. `query` is the list's search
        (By family's "Saved files" offers what the list draws)."""
        detail = detail_parts(listing, data, selected, ctl, search=query)
        seg_shown = detail["seg"] is not None
        seg = seg_value if seg_value in (RECORDS, USAGE, RESULTS) else RECORDS
        return (detail["header"], detail["top"],
                (gr.update(choices=detail["seg"], value=seg, visible=True) if seg_shown
                 else gr.update(visible=False)),
                gr.update(value=detail["records"], visible=(not seg_shown) or seg == RECORDS),
                gr.update(value=detail["usage"], visible=seg_shown and seg == USAGE),
                gr.update(visible=seg_shown and seg == RESULTS))

    def outputs_for(listing, data, ctl_values, selected, seg_value, condition, query, *,
                    new_data: bool) -> Tuple[Any, ...]:
        ctl = controls(data, *ctl_values)
        view = shape(listing, data, ctl)
        order, task = ctl_values
        return (
            data if new_data else gr.update(),
            view,
            # A control's value is written only where it cannot apply as it
            # reads (an unknown task; By family for a read-only request): an
            # answer that ends after the operator changed it again must not
            # set it back (UI-05).
            gr.update(value=ctl["task"]) if ctl["task"] != task else gr.update(),
            # Always offered to an operator; off for a read-only request.
            gr.update(interactive=not data.get("readonly"),
                      **({"value": ctl["order"]} if ctl["order"] != order else {})),
            options_html(data, view.get("refused"), listing),
            left_header_html(listing, data, condition),
            ml.workspace_line_html(listing),
            *detail_updates(listing, data, selected, ctl, seg_value, query),
        )

    def read_for(listing) -> Dict[str, Any]:
        if listing.get("refused"):
            return read_readonly()
        return read_page(listing)

    # The list's clock last among the opening's inputs (`_open`'s last argument).
    refresh_inputs = [i for i in handle.refresh["inputs"] if i is not handle.clock]
    # A model another page handed over (`ctx.models_pick`, Datasets' "Show it in Models ›"):
    # taken and cleared by the opening; the row it selects is focused once drawn (`HANDED_JS`,
    # through a hidden component the page reads: a `gr.State` never reaches the page).
    handed_state = ctx.models_pick if ctx.models_pick is not None else gr.State(None)
    focus_row = gr.JSON(value=None, visible=False, elem_id="shep-mp-handed")
    open_outputs = [*handle.refresh["outputs"], stale_state, *page_outputs, handed_state,
                    focus_row]

    def _handed_pick(handed, listing, view, fold, older, clock) -> Optional[str]:
        """**The model another page handed over, selected** (review UX-2): the run it names
        as a Run → Checkpoint choice chooses it (`model_list.run_choice`: its latest save,
        whatever a search hides, D04), committed through the list's clock as a pick
        (`ListClock.commit_pick`) with its run unfolded; None when the listing committed is
        not of its workspace, or does not list that run."""
        if not isinstance(handed, Mapping) or listing.get("workspace") != handed.get("workspace"):
            return None
        run = str(handed.get("run") or "")
        pick = ml.run_choice(listing, view, handle.preset, run, None, search="",
                             show_older=bool(older))
        if pick is None or not isinstance(clock, ml.ListClock):
            return pick
        fold = fold if isinstance(fold, dict) else {}
        return pick if clock.commit_pick(listing, None, pick, fold, {ml.run_node(run): True}) \
            else None

    def _open(name, older, current_view, previous, key, query, fold, order, task, seg_value,
              phase, request: gr.Request, clock=None, handed=None):
        # **Read, then commit, then build** (the review of bd5e678, SL-R3c:
        # the page's own data was read after the list's re-read had committed,
        # and a pick or another workspace committed during that read was set
        # back by the outputs captured at the commit). Every read first: the
        # list (`ModelList.read_list`), this page's data for that listing (the
        # cohort versions and usage histories, `read_page`; or the read-only
        # view's) and D8's condition; then the commit through the list's clock
        # (`ModelList.commit_list`); then the outputs, from what was read and
        # what the commit kept only (the selection committed last), with no
        # read and no wait after it (`model_list.ListClock`).
        handed = handed if isinstance(handed, Mapping) and handed.get("workspace") else None
        if handed is not None:
            name = handed["workspace"]
        read = handle.read_list(name, older, current_view, previous, key, request, query, fold,
                                clock)
        data = read_for(read.listing)
        condition = operator_access(request).condition
        shared = handle.commit_list(read)
        if shared is None:
            # Another workspace's listing was committed while this read (the
            # review of dcaed68, SL-R3): it changes nothing, and neither does
            # the page; that listing's change draws the page (`_sync`).
            return (gr.update(),) * len(open_outputs)
        listing = shared[0]
        # The page's data is of the listing committed, which carries its
        # generation (`model_list.GENERATION`): its key is that listing's, so
        # the listing's change does not read it again (`_sync`).
        if not data.get("readonly"):
            data = {**data, "listing_key": listing_key(listing)}
        # Read now; a Load still running reads again once it has finished.
        stale = False if phase != "loading" else gr.update()
        # A model handed over is selected as a pick is (its workspace read above).
        focus = gr.update()
        pick = _handed_pick(handed, listing, read.view, read.fold, shared[3], read.session) \
            if handed is not None else None
        if pick is not None:
            shared = (shared[0], pick, *shared[2:])
            focus = {"key": pick, "at": time.monotonic_ns()}
        # The detail of the selection the refresh committed (D04: a refresh
        # keeps a still-valid selection; one picked while it read is the one
        # kept, `model_list.ListClock`), the list drawing the same, never the
        # selection the opening began with.
        return (*shared, stale, *outputs_for(listing, data, (order, task), shared[1], seg_value,
                                             condition, query, new_data=True),
                None if handed is not None else gr.update(), focus)

    ctx.on_page_open("models", {
        "fn": _open,
        "inputs": [*refresh_inputs, *control_inputs, parts["seg"], handle.phase, handle.clock,
                   handed_state],
        "outputs": open_outputs,
        # Shown where the shared list shows its read, its count line (the
        # shell's page contract: one component).
        **progress_on(*handle.refresh["show_progress_on"])})

    focus_row.change(None, inputs=[focus_row], js=HANDED_JS, queue=False,
                     show_progress="hidden")

    def _load_started():
        return True

    # Beside the shared Load's own chain (its reload, then its refresh): the
    # page's data is stale from here until it is read after the Load.
    handle.reload_button.click(_load_started, inputs=None, outputs=[stale_state], queue=False,
                               show_progress="hidden")

    def _answer(listing, data, stale, last, phase, order, task, selected, seg_value, current,
                query, request, clock):
        ctl_values = (order, task)
        settled = phase != "loading"
        after_load = bool(stale) and settled
        fresh = (not isinstance(data, Mapping) or bool(listing.get("refused"))
                 or data.get("listing_key") != listing_key(listing) or after_load)
        if fresh:
            data = read_for(listing)
        key, again = selected, None
        if key is None and after_load and isinstance(last, Mapping) \
                and last.get("workspace") == listing.get("workspace"):
            # Selected again while it is listed, whatever the controls show
            # (D04: a filter never changes what is selected; the list says
            # when it does not show it), through the list's clock: a pick
            # made meanwhile, or another workspace's listing, stays
            # (`model_list.ListClock.reselect`).
            if ml.find_item(listing, last.get("key")) is not None and clock.reselect(
                    listing, last["key"]):
                key = again = last["key"]
        states = (False if fresh and settled else gr.update(),
                  ({"workspace": listing.get("workspace"), "key": key} if key is not None
                   else gr.update()),
                  again if again is not None else gr.update())
        ctl = controls(data, *ctl_values)
        view = shape(listing, data, ctl)
        # The list is shaped by the controls as they read now, whichever
        # trigger asked: Gradio 6.30 runs a deferred call ("always_last") again
        # with the values gathered then but the first trigger's id, so a
        # control changed while another answer ran must not be judged by who
        # fired (UI-05).
        if not (fresh or again is not None or not same_view(current, view)):
            # The line under the options too: a failure said there is gone
            # once an answer applies the controls.
            return (*states, *(gr.update() for _ in page_outputs[:4]),
                    options_html(data, view.get("refused"), listing),
                    *(gr.update() for _ in page_outputs[5:-6]),
                    *detail_updates(listing, data, key, ctl, seg_value, query))
        condition = operator_access(request).condition
        out = list(outputs_for(listing, data, ctl_values, key, seg_value, condition, query,
                               new_data=fresh))
        if again is not None:
            # A new view value, so the shared list draws its rows again with
            # the selection (and enables Load); the token means nothing else.
            out[1] = {**out[1], "redraw": ml.draw_token()}
        return (*states, *out)

    def _sync(listing, data, stale, last, phase, order, task, selected, seg_value, current,
              query, request: gr.Request, clock=None):
        """A new listing (a workspace chosen, the refresh after a Load), a
        selection, a control or the list's search changed (By family's "Saved
        files" offers the files the list draws). The page reads its own data
        again for a listing it has not read, and once after a Load has finished (the
        listing may be unchanged); after a Load it selects the last checkpoint
        again while its row is shown, when the shared refresh did not keep it.
        The list's view is shaped from the controls as they read now and is
        written when it is not the one the list holds (`current`). An answer
        that fails changes nothing and says, under the options, what was not
        applied (a deferred call is dropped by Gradio after a failed one, so
        the failure must not escape)."""
        clock = clock if isinstance(clock, ml.ListClock) else ml.ListClock.seeded(
            listing, selected)
        try:
            return _answer(listing, data, stale, last, phase, order, task, selected, seg_value,
                           current, query, request, clock)
        except Exception as exc:  # noqa: BLE001 - the page says it and keeps what it shows
            logger.exception("The Models page could not answer")
            ctl = controls(data if isinstance(data, Mapping) else {}, order, task)
            return (gr.update(), gr.update(), gr.update(),
                    *(gr.update() for _ in page_outputs[:4]), failed_html(ctl, exc),
                    *(gr.update() for _ in page_outputs[5:]))

    # The list's search is followed on its search token, never on the box's
    # change, which the list's search alone listens to (`ModelList.searched`).
    gr.on([handle.listing.change, handle.selected.change, handle.searched.change,
           *(picked(c) for c in control_inputs)],
          _sync, inputs=[handle.listing, data_state, stale_state, last_state, handle.phase,
                         *control_inputs, handle.selected, parts["seg"], handle.view,
                         handle.search, handle.clock],
          outputs=[stale_state, last_state, handle.selected, *page_outputs],
          show_progress="hidden", trigger_mode="always_last")

    def _segment(value):
        return (gr.update(visible=value == RECORDS), gr.update(visible=value == USAGE),
                gr.update(visible=value == RESULTS))

    parts["seg"].input(_segment, inputs=[parts["seg"]],
                       outputs=[parts["records"], parts["usage"], parts["results"]["column"]],
                       queue=False, show_progress="hidden")

    def _to_test(listing, selected, evt: gr.EventData):
        """The empty records state's "Test this model ›" (R-68): the Test page
        opened with the selected checkpoint handed to it (`ctx.test_model`,
        which its opening chooses and clears). Queued, so the hand-off is the
        session's before the page's opening reads it."""
        if r.event_act(evt) != TEST_ACT or not isinstance(listing, Mapping) \
                or selected is None or ml.find_item(listing, selected) is None:
            return (gr.update(), *ctx.no_nav())
        return ({"workspace": listing.get("workspace"), "key": selected}, *ctx.go("test"))

    parts["records"].click(_to_test, inputs=[handle.listing, handle.selected],
                           outputs=[ctx.test_model, *ctx.nav_outputs], show_progress="hidden")
    # Models › Results (research comparison Stage 8b): its own gated handlers.
    rs.wire_results_segment(parts["results"], seg=parts["seg"], listing=handle.listing,
                            selected=handle.selected)
    # Export with its workspace… and its aside (SPEC E.7): its own gated handlers and
    # its poll on the shell's slow timer.
    me.create_model_export(ctx, me.ModelExportHost(handle=handle, button=parts["export"],
                                                   note=parts["export_note"],
                                                   parts=parts["aside"]))


_PAGE = "#" + page_elem_id("models")
_LIST = "#shep-models-research"

#: This page's style sheet (the page contract: listed in `src/webui/app.py`'s
#: ``PAGE_CSS``). The shared list's column is laid out as the mockup draws the
#: page: the list panel (its header, the workspace and task selects, the
#: order controls, the count and the table) on the left; the selected model's
#: detail with the Load footer on the right, the confirmation drawn over them
#: while it is open. The research preset's Model Facts are not shown here: the
#: detail shows the same identity and warnings with the recorded results.
PAGE_CSS = f"""
{_PAGE} .shep-models {{ gap: 0 !important; }}
{_PAGE} {_LIST} {{
  display: grid !important; gap: 0 16px !important; width: 100%;
  grid-template-columns: minmax(0, 46fr) minmax(0, 54fr);
  grid-template-rows: minmax(0, 1fr);
  grid-template-areas: "main foot";
  padding: 0 !important; border: 0 !important; background: none !important;
}}
/* The list panel: its header (the workspace and task selects, the
   order controls, the count) and the table, in one column (M5-3 review UI-1:
   a header capped in its own scroll region cut off the independence note and
   hid the order controls under a second scrollbar). */
{_PAGE} {_LIST} > .shep-model-main {{
  grid-area: main; min-height: 0; min-width: 0; display: flex !important;
  flex-direction: column; flex-wrap: nowrap !important; gap: 0 !important;
  background: var(--shep-panel); border: 1px solid var(--shep-border); border-radius: 10px;
  padding: 0 !important; margin: 0 !important;
}}
/* The list panel's header: its title the panel's width, then Workspace and Task on one
   line, each a select of at least the select floor's width while the line holds both (Task,
   whose longest option is "Patients-like-me", no wider than that floor; L0's §7: it was
   170 px, 9.8 of its "0"s), Task under Workspace, whole, when it does not; the workspace's
   line under them (its fingerprint and "synthetic", once). A row of fields, not a grid of
   areas: nothing here is sized for one window. */
{_PAGE} {_LIST} > .shep-model-main > .shep-model-head {{
  flex: none; display: flex !important; flex-wrap: wrap !important; align-items: flex-end !important;
  gap: var(--shep-space-2) var(--shep-gap-between) !important;
  background: none; border: 0; padding: 0 16px 8px !important; margin: 0 !important;
}}
{_PAGE} {_LIST} > .shep-model-main > .shep-model-head > :not(.form) {{ min-width: 0 !important; }}
{_PAGE} #shep-mp-hd {{ order: 0; flex: 0 0 calc(100% + 32px) !important; margin: 0 -16px; max-width: none; }}
{_PAGE} {_LIST} .shep-model-head > .form:has(#shep-models-research-workspace) {{
  order: 1; flex: 1 1 var(--shep-select-floor) !important; min-width: min(var(--shep-select-floor), 100%) !important;
}}
{_PAGE} {_LIST} .shep-model-head > .form:has(#shep-mp-task) {{
  order: 2; flex: 0 1 var(--shep-select-floor) !important; min-width: min(var(--shep-select-floor), 100%) !important;
}}
{_PAGE} #shep-mp-wsline {{ order: 3; flex: 1 1 100% !important; margin-top: -4px; }}
/* A value too long for its select ends in "…" before the chevron, never under it (the
   titled ellipsis is the shell's rule for every select). */
{_PAGE} #shep-models-research-workspace input, {_PAGE} #shep-mp-task input {{
  padding-right: 24px !important;
}}
/* **The list's tools: one bar** (`model_list.create_model_list`'s `tools`; the shared
   ``.shep-bar``): the search group (Search, its box, Clear) grows from its basis and never
   puts its box under the box's floor; Order is a group beside it while the line holds both,
   under it, whole, when it does not (B-03, GB10-UI-03: the note "Not ordered…" widened a grid
   track and squeezed the box to 22 px, Clear over it). What the order could not do, the
   "Applying …" line and the count are the bar's notes, each a row of its own under the
   groups (a message never shares a row with a control). */
{_PAGE} {_LIST} > .shep-model-main > .shep-model-tools {{
  flex: none; background: none; border: 0; padding: 0 16px 8px !important; margin: 0 !important;
}}
{_PAGE} #shep-models-research-searchrow {{ --shep-grp-basis: 16rem; --shep-grp-min: 16rem; }}
/* The "Applying …" line takes no room while nothing is pending (`PENDING_JS`). */
{_PAGE} #shep-mp-pending:not(:has(.shep-mp-pending.shep-on)) {{ display: none !important; }}
{_PAGE} .shep-mp-pending {{ font-size: var(--shep-key-size); }}
{_PAGE} #shep-models-research-count {{ font-size: var(--shep-key-size); color: var(--shep-text-2); }}
{_PAGE} {_LIST} > .shep-model-main > .shep-model-body {{
  min-height: 0; background: none; border: 0; border-radius: 0 0 10px 10px;
  padding: 0 16px 12px !important; margin: 0 !important; flex-wrap: nowrap !important;
}}
{_PAGE} #shep-models-research-rows {{ flex: 1 1 auto !important; min-width: 0; }}
/* By family keeps a node still under the pointer by its own rule (`model_list.FAMILY_JS`):
   the browser's scroll anchoring would scroll the rows by what a pick takes away above it. */
{_PAGE} #shep-models-research-rows:has(.shep-fam) {{ overflow-anchor: none; }}
{_PAGE} #shep-models-research-facts {{ display: none !important; }}
/* The detail's foot: Load, then why it is off (`model_list.load_reason_html`) on a row of its
   own under it, then what Load does (the view's note, two sentences), each from the panel's
   edge, at every width: a reason beside its button is one line or none (the layout rules'
   "beside"), and Load's reasons ("disabled: choose a model in the list first.", a read-only
   viewer's) need more than the line a detail column leaves beside Load (the sweep's L7: two
   lines beside it at 1550, 1366 and 1280; V-RB2-4: never a squeezed column). */
{_PAGE} {_LIST} > .shep-model-foot {{
  grid-area: foot; min-height: 0; display: grid !important; margin: 0 !important;
  grid-template-columns: max-content max-content minmax(0, 1fr);
  grid-template-rows: minmax(0, 1fr) auto auto auto auto;
  grid-template-areas: "detail detail detail" "load export xbeside" "reason reason reason"
                       ". xreason xreason" "note note note";
  align-items: center; gap: 0 !important; padding: 0 0 12px !important;
  background: var(--shep-panel); border: 1px solid var(--shep-border); border-radius: 10px;
}}
/* The foot's last line, whichever it is (Load, its reason or the note), keeps the panel's padding
   from the bottom border: the foot pads its end, its lines only their tops (the sweep's L7 LOOK3:
   the reason line sat 3-6 px from the border, the note alone padded under itself). */
{_PAGE} {_LIST} > .shep-model-foot > #shep-mp-detail {{ grid-area: detail; align-self: stretch; min-height: 0; gap: 0 !important; }}
{_PAGE} {_LIST} > .shep-model-foot > #shep-models-research-load {{ grid-area: load; justify-self: start; margin: 12px 0 0 16px; }}
{_PAGE} {_LIST} > .shep-model-foot > #shep-models-research-reason {{ grid-area: reason; padding: 0 16px; }}
{_PAGE} {_LIST} > .shep-model-foot > #shep-models-research-reason:has(.shep-reason) {{ padding-top: 8px; }}
{_PAGE} {_LIST} > .shep-model-foot > #shep-models-research-note {{ grid-area: note; padding: 0 16px; }}
/* Export with its workspace… beside Load (SPEC E.7), as wide as its words; its own line names it
   alone (a cause Load shares is said once, by Load's line), so it is drawn by Export, never from
   Load's edge (review UX-9): its reason's short phrase beside it, on the buttons' row, as
   Datasets' footers draw theirs, while that row holds it on one line; else, as a longer line
   always is, under Load's reason, from Export's edge, so Load's reason stays right under Load
   (the shell's ``shep-beside-cell`` measure marks the phrase that would run past the foot:
   ``data-shep-own-line``). *The integration's FS-1 and its review, 2026-12-02: in the cell
   beside the buttons, "Needs a transfer folder" ran 56 to 76 px past the page's edge at 1550,
   1366 and 1280 wide; drawn under Export instead, a line of Export's pushed Load's reason 30 to
   50 px below Load, and the export row, 12 px wider than its cell, ran past the foot's edge.* */
{_PAGE} {_LIST} > .shep-model-foot > #shep-mp-export {{ grid-area: export; justify-self: start; margin: 12px 0 0 12px; }}
{_PAGE} {_LIST} > .shep-model-foot > #shep-mp-export-note {{
  grid-area: xreason; padding: 0 16px 0 12px;
}}
{_PAGE} {_LIST} > .shep-model-foot > #shep-mp-export-note:has(.shep-reason) {{ padding-top: 8px; }}
{_PAGE} {_LIST} > .shep-model-foot > #shep-mp-export-note:has(.shep-why-line):not([data-shep-own-line]) {{
  grid-area: xbeside; align-self: center; padding: 12px 16px 0 12px;
}}
{_PAGE} #shep-mp-export-note .shep-link {{ border: 0; background: none; padding: 0; min-height: 24px; color: var(--shep-accent-text); font: inherit; cursor: pointer; white-space: nowrap; }}
{_PAGE} {_LIST} > .shep-model-foot > #shep-models-research-note:has(.shep-note) {{ padding-top: 4px; }}
{_PAGE} #shep-models-research-note .shep-note {{ display: block; max-width: var(--shep-measure); font-size: var(--shep-key-size); }}
{_PAGE} {_LIST} > .shep-model-foot::after {{
  content: ""; grid-row: 2; grid-column: 1 / -1; border-top: 1px solid var(--shep-border);
  align-self: start; pointer-events: none;
}}
/* **The export aside** (SPEC E.7, `model_export`): in the foot's place while it is shown, the foot
   hidden, as the confirmation's box is drawn over it; a header, one scroll region and a footer. Its
   boxes stand on the form's edge, each box's info and lines close under it (8 px in a group, 16 px
   between groups). Gradio keeps a hidden column in the page with its own class. */
{_PAGE} {_LIST}:has(> .shep-model-aside:not(.hide):not(.hidden)) > .shep-model-foot {{ display: none !important; }}
{_PAGE} {_LIST} > .shep-model-aside {{
  grid-area: foot; min-height: 0; display: flex !important; flex-direction: column; flex-wrap: nowrap !important;
  margin: 0 !important; gap: 0 !important; padding: 0 !important; overflow: hidden;
  background: var(--shep-panel); border: 1px solid var(--shep-border); border-radius: 10px;
}}
{_PAGE} {_LIST} > .shep-model-aside.hide, {_PAGE} {_LIST} > .shep-model-aside.hidden {{ display: none !important; }}
{_PAGE} .shep-model-aside > .block {{ flex: none; }}
{_PAGE} .shep-mp-aside-bd {{
  flex: 1 1 auto !important; min-height: 0; overflow: auto !important; flex-wrap: nowrap !important;
  padding: var(--shep-space-3) var(--shep-inset) var(--shep-space-4) !important; gap: var(--shep-space-2) !important;
}}
{_PAGE} .shep-mp-aside-bd > * {{ flex: none !important; }}
{_PAGE} .shep-mp-aside-bd > .block {{ margin-inline: 0 !important; }}
{_PAGE} .shep-mp-aside-bd .block.padded {{ padding-inline: 0 !important; padding-block: 0 !important; }}
{_PAGE} .shep-mp-aside-bd > .form {{ background: none !important; border: 0 !important; box-shadow: none !important;
  gap: var(--shep-space-2) !important; margin-inline: 0 !important; margin-bottom: 0 !important; }}
{_PAGE} .shep-mp-aside-bd .block {{ margin-inline: 0 !important; border: 0 !important; box-shadow: none !important; }}
{_PAGE} .shep-mp-aside-bd .block.shep-w-name {{ max-width: 20rem; }}
{_PAGE} .shep-mp-aside-bd .shep-reason {{ margin: 0; }}
{_PAGE} .shep-mp-aside-bd .shep-nb + .shep-reason {{ margin-top: var(--shep-space-2) !important; }}
{_PAGE} .shep-mp-aside-bd .block.shep-html{SAYS_NOTHING} {{ display: none !important; }}
{_PAGE} .shep-mp-aside-bd .shep-ds-words {{ min-width: 0 !important; }}
{_PAGE} .shep-pk-box input[type="checkbox"] {{ order: -1; width: 18px; height: 18px; margin: 0; accent-color: var(--shep-accent); }}
{_PAGE} .shep-pk-box input[type="checkbox"]:disabled {{ accent-color: var(--shep-grey-500); }}
{_PAGE} .shep-mp-aside-ft {{ flex: none !important; padding: 12px 16px !important; border-top: 1px solid var(--shep-border); gap: 12px !important; }}
{_PAGE} .shep-mp-aside-ft .block.shep-html{SAYS_NOTHING} {{ display: none !important; }}
{_PAGE} {_LIST} > .shep-model-confirm-box {{
  grid-area: foot; z-index: 3; min-height: 0; overflow: auto; margin: 0 !important;
  background: var(--shep-panel); border: 1px solid var(--shep-accent-100); border-radius: 10px;
  padding: 14px 16px !important;
}}
{_PAGE} #shep-mp-detail-bd {{ padding: 12px 16px !important; gap: 12px !important; min-height: 0; flex-wrap: nowrap !important; }}
{_PAGE} #shep-mp-detail-bd > * {{ flex-shrink: 0 !important; }}
{_PAGE} #shep-mp-seg {{ overflow: visible !important; }}
{_PAGE} #shep-mp-detail-hd .shep-panel-hd h2, {_PAGE} #shep-mp-hd .shep-panel-hd h2 {{ overflow-wrap: anywhere; }}
{_PAGE} #shep-mp-controls.shep-mp-order-row {{ align-items: center !important; gap: 8px !important; flex-wrap: nowrap !important; }}
{_PAGE} .shep-mp-order-row > * {{ flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; }}
{_PAGE} .shep-mp-back {{ display: none; }}
{_PAGE} .shep-mp-hd-end {{ margin-left: auto; display: inline-flex; flex-wrap: wrap; justify-content: flex-end;
  align-items: center; gap: 10px; }}
{_PAGE} .shep-mp-hd-end > .shep-panel-right {{ margin-left: 0; }}
{_PAGE} .shep-mp-p {{ margin: 0; font-size: var(--shep-body-size); color: var(--shep-text-2); line-height: 1.45; }}
{_PAGE} .shep-mp-p.shep-amber-t {{ color: var(--shep-amber-800); }}
{_PAGE} .shep-mp-recwrap {{ margin: 0 !important; }}
{_PAGE} .shep-mp-recwrap + .shep-mp-p {{ margin-top: 16px; }}
{_PAGE} .shep-note + .shep-mp-unread-p {{ margin-top: 16px; }}
{_PAGE} .shep-mp-unread-p + .shep-mp-recwrap {{ margin-top: 8px !important; }}
{_PAGE} .shep-mp-unreadwrap + .shep-note {{ margin-top: 16px; }}
{_PAGE} .shep-mp-usage td, {_PAGE} .shep-mp-unread td {{ overflow-wrap: anywhere; }}
{_PAGE} .shep-mp-ln {{ display: block; line-height: 1.45; }}
/* One ledger record (`record_block_html`): its heading, its group's state and
   notes, then the one record rendering (`renderers.record_html`, style.py);
   records set apart by a rule, no box of their own (the skill's §2). */
{_PAGE} .shep-mp-rec {{ display: flex; flex-direction: column; gap: 8px; min-width: 0; }}
{_PAGE} .shep-mp-rec + .shep-mp-rec {{ border-top: 1px solid var(--shep-border); padding-top: 12px; }}
{_PAGE} .shep-mp-rec-hd {{ font-size: var(--shep-body-size); display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 8px; }}
/* A segment with no result (`records_empty_html`, R-68, the owner's D1): its state's line with
   its "Details ›" (the one notice's form), then its one next step under it. */
{_PAGE} .shep-mp-empty {{ display: flex; flex-direction: column; gap: 4px; }}
{_PAGE} .shep-mp-empty .shep-link {{ border: 0; background: none; padding: 0; min-height: 24px; color: var(--shep-accent-text); font: inherit; cursor: pointer; white-space: nowrap; }}
{_PAGE} .shep-mp-empty .shep-link:hover {{ text-decoration: underline; }}
/* Models › Results (Stage 8b): its controls in rows that wrap, its tables
   scrolling sideways inside their own wrapper, Compare's groups as row
   headers. A wrapper not scrolled to its end shades its right edge, so a
   column cut there reads as more to the right: a shade fixed at the edge
   (`scroll`) under a cover that moves with the table (`local`) and covers it
   at the table's end (a table that fits is at its end); it shows through
   every cell without a background of its own. A protocol table's words
   break only where they must: with
   `break-word` a column is never sized narrower than its longest word, so a
   word, a 12-hex fingerprint or a raw value stays whole (with `anywhere`
   every character was a break point when the columns were sized, and the
   other columns were squeezed around the one-line result name); a result's
   name wraps only after its " · " (`results_segment._name_html`).
   Compare's prose, JSON and reasons may break anywhere, so its long values
   never set its columns' widths; a number never breaks (a raw value split
   mid-digit read as two numbers), nor does a run id between its hyphens
   (`results_segment._run_id_html`). Five columns of raw values can be wider
   than the panel: the table then scrolls sideways inside its own wrapper,
   never the page, its Field column pinned at the left with the words of its
   group and sub-heading rows (`shep-rs-pin`). A nested entry's row, named by
   its own words, sits one step in under the sub-heading that says its path
   (a plain cell styled as a heading, `results_segment.compare_html`). */
{_PAGE} .shep-rs {{ gap: 12px !important; }}
{_PAGE} .shep-rs-row {{ align-items: flex-end !important; gap: 8px var(--shep-gap-between) !important; flex-wrap: wrap !important; }}
/* Its rows are rows of fields (``shep-field-row``, the shared D03 rule): an action (Read again,
   Export) as wide as its words, as tall as a box, on the boxes' bottom line beside the fields it
   acts on; Export's two choices as wide as their options, so Export follows them (the
   2026-11-22 check: a 318 px Export at the row's far end, under the choices' line). */
{_PAGE} .shep-rs-row > .form:has(> fieldset.block) {{ flex: 0 1 auto !important; width: auto !important; }}
{_PAGE} .shep-rs-wrap {{ margin: 0 !important; overflow-x: auto;
  background: linear-gradient(to left, var(--shep-panel) 14px, transparent) right / 28px 100% no-repeat local,
    linear-gradient(to left, rgba(20, 24, 40, .12), transparent) right / 14px 100% no-repeat scroll,
    var(--shep-panel); }}
{_PAGE} .shep-rs-wrap + .shep-mp-p {{ margin-top: 16px; }}
/* An empty Results segment (`results_segment.tables_html`): its paragraphs a paragraph apart,
   the command in a muted Ref line. */
{_PAGE} .shep-rs-empty > p + p {{ margin-top: var(--shep-space-para); }}
{_PAGE} .shep-rs-empty > p.shep-rs-ref {{ font-size: var(--shep-key-size); color: var(--shep-muted); }}
/* A table's units, said once under it (B72-C2: a KG link prediction's), close to
   its table; the next table's title 16 px below. */
{_PAGE} .shep-rs-wrap + .shep-rs-units-h {{ margin-top: 8px; font-size: var(--shep-key-size); font-weight: 600; }}
{_PAGE} .shep-rs-units {{ font-size: var(--shep-key-size); color: var(--shep-text-2); }}
{_PAGE} .shep-rs-units + .shep-mp-p {{ margin-top: 16px; }}
{_PAGE} .shep-rs-tbl td {{ overflow-wrap: break-word; vertical-align: top; }}
{_PAGE} .shep-rs-unread td {{ overflow-wrap: anywhere; vertical-align: top; }}
/* Compare's cells break at a value's spaces and its tokens' own separators
   only (B72-C4: `results_segment._breakable` puts a <wbr> after each), never
   inside a token; a long value is one folded line until opened (`_fold`). */
{_PAGE} .shep-rs-cmp td {{ overflow-wrap: normal; word-break: normal; vertical-align: top; }}
/* Compare is read row by row: 32 px rows (the skill's §8 floor), its Field column wide
   enough for a setting's label on one line. */
{_PAGE} .shep-rs-cmp td, {_PAGE} .shep-rs-cmp tbody th[scope="row"] {{ padding-top: 6px; padding-bottom: 6px; }}
{_PAGE} .shep-rs-cmp tbody th[scope="row"] {{ min-width: 12em; }}
{_PAGE} .shep-rs-cmp td.shep-rs-same {{ color: var(--shep-text-2); }}
{_PAGE} .shep-rs-fold > summary {{ cursor: pointer; min-height: 24px; line-height: 24px; color: var(--shep-text-2); }}
{_PAGE} .shep-rs-fold[open] > summary {{ margin-bottom: 2px; }}
{_PAGE} .shep-rs-cmp td.shep-num {{ white-space: nowrap; overflow-wrap: normal; }}
{_PAGE} .shep-rs-cmp tbody th {{ position: static; }}
{_PAGE} .shep-rs-cmp tbody th[scope="row"], {_PAGE} .shep-rs-cmp thead th:first-child {{ position: sticky; left: 0; box-shadow: inset -1px 0 0 var(--shep-border); }}
{_PAGE} .shep-rs-cmp tbody th[scope="row"] {{ top: auto; z-index: 1; }}
{_PAGE} .shep-rs-cmp thead th:first-child {{ z-index: 2; }}
{_PAGE} .shep-rs-cmp th[scope="row"] {{ text-align: left; font-weight: 400; color: var(--shep-text-2); background: var(--shep-panel); }}
{_PAGE} .shep-rs-cmp tr.shep-rs-entry th[scope="row"] {{ padding-left: 22px; }}
{_PAGE} .shep-rs-cmp tr.shep-rs-grp th {{ text-align: left; font-weight: 600; background: var(--shep-panel-2); padding-top: 6px; padding-bottom: 6px; }}
/* Compare's key rows first (NEW-models-results-2): a group's other rows
   (`shep-rs-rest`) are hidden while its header's fold is closed; the fold's
   summary is the group's name, then how many rows it holds, as a link. */
{_PAGE} .shep-rs-cmp tbody:has(> tr.shep-rs-grp details.shep-rs-gfold:not([open])) > tr.shep-rs-rest {{ display: none; }}
{_PAGE} .shep-rs-cmp details.shep-rs-gfold > summary {{ cursor: pointer; list-style: none; min-height: 24px; line-height: 24px; }}
{_PAGE} .shep-rs-cmp details.shep-rs-gfold > summary::-webkit-details-marker {{ display: none; }}
{_PAGE} .shep-rs-cmp .shep-rs-gmore {{ font-weight: 400; color: var(--shep-accent-text); }}
{_PAGE} .shep-rs-cmp details.shep-rs-gfold > summary:hover .shep-rs-gmore {{ text-decoration: underline; }}
{_PAGE} .shep-rs-cmp tr.shep-rs-sub td {{ text-align: left; font-size: var(--shep-key-size); font-weight: 600; color: var(--shep-text-2); line-height: inherit; padding: 12px 10px 4px; border-bottom: 0; }}
{_PAGE} .shep-rs-cmp .shep-rs-pin {{ position: sticky; left: 10px; display: inline-block; }}
/* Compare's sideways scroll cue at its top (`results_segment.SCROLL_CUE`): a line
   and a bar of the table's width that scrolls with it, as the foot's scrollbar
   does, shown only while the table is wider than the panel. */
{_PAGE} .shep-rs-cue {{ display: flex; flex-direction: column; gap: 2px; margin: 0 0 2px; }}
{_PAGE} .shep-rs-cue[hidden] {{ display: none; }}
{_PAGE} .shep-rs-top {{ overflow-x: auto; overflow-y: hidden; }}
{_PAGE} .shep-rs-top-w {{ height: 1px; }}
{_PAGE} .shep-rs-cmp col.shep-rs-cfield {{ width: 14em; }}
/* Compare in a box no taller than the region it is read in (B72-C3: 12,342 px tall, its sideways
   scrollbar sat at its foot, out of reach mid-table): the table scrolls both ways inside it, its
   sideways scrollbar at the box's foot in view whenever the box is, its header row (the shared
   table's sticky header) on top. Side by side the box is as tall as the detail's body (a size
   container); stacked, the window. */
{_PAGE} .shep-rs-wrap:has(> .shep-rs-cmp) {{ overflow: auto; max-height: calc(100vh - 32px); }}
/* A closed native disclosure in a Results cell, its summary a 24 px target that shows the
   keyboard focus (skill §10; the ring is the shell's, style.py). */
{_PAGE} .shep-mp-fold > summary {{ cursor: pointer; min-height: 24px; line-height: 24px; width: max-content; max-width: 100%; }}
{_PAGE} .shep-mp-fold[open] > summary {{ margin-bottom: 2px; }}
{_PAGE} .shep-mp-delta {{ font-size: var(--shep-key-size); margin-top: 4px; }}
/* A read-only request's reason (`left_header_html`): the lock and its one lead, then Details ›. */
{_PAGE} .shep-mp-ro {{ padding: 0 16px 8px; }}
{_PAGE} #shep-mp-hd .shep-mp-ro {{ display: flex; flex-direction: column; gap: var(--shep-space-para); padding-top: 12px; }}
{_PAGE} .shep-mtbl td.shep-num .shep-sub {{ text-align: right; }}
{_PAGE} .shep-mp-ident {{ font-size: var(--shep-body-size); }}
/* By family's "Saved files" (`saved_files_html`): one file a line, the shown one in words,
   each other one a link-like button that picks it; each line as wide as its words, so the
   shown one's focus ring hugs them as a button's does. */
{_PAGE} .shep-mp-files {{ list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 2px; }}
{_PAGE} .shep-mp-files > li {{ width: fit-content; min-height: 24px; display: flex; align-items: center; flex-wrap: wrap; column-gap: 4px; }}
{_PAGE} .shep-mp-files .shep-link {{ border: 0; background: none; padding: 0; min-height: 24px; color: var(--shep-accent-text); font: inherit; text-align: left; cursor: pointer; }}
{_PAGE} .shep-mp-files .shep-link:hover {{ text-decoration: underline; }}
{_PAGE} .shep-mp-files .shep-link:focus-visible, {_PAGE} .shep-mp-files > li:focus-visible {{ outline: 2px solid var(--shep-focus-ring); outline-offset: 2px; }}
/* Read-only: no list, no workspace, no order; the reason is the header's. */
{_PAGE} {_LIST}:has(.shep-mp-ro) .shep-model-head > .form,
{_PAGE} {_LIST}:has(.shep-mp-ro) #shep-mp-wsline,
{_PAGE} {_LIST}:has(.shep-mp-ro) > .shep-model-main > .shep-model-tools,
{_PAGE} {_LIST}:has(.shep-mp-ro) > .shep-model-main > .shep-model-body {{ display: none !important; }}
{_PAGE} {_LIST}:has(.shep-mp-ro) {{ grid-template-columns: minmax(0, 30fr) minmax(0, 70fr); }}
/* The list's and the detail's minimum widths (the layout rule's measure, `src/webui/shell.py`):
   side by side, the grid's columns never go under them, in rem so the browser's text size moves
   them. The list's holds its header on one line (Workspace and Task each at the select floor,
   `--shep-select-floor`) and its table's narrow form: the shared tree drops its optional columns
   (Epochs, Files, Fingerprint: the selected model's details say them) while it does not fit,
   before it scrolls sideways in its own region (`model_list.OPTIONAL_COLUMNS`; the UI sweep's M6),
   so Model, Task and Operation stay whole beside a run name of about 52 characters, which never
   breaks at its own hyphens (D8), with Task and Operation each one unit (`style.CELL_WHOLE`:
   "Record not readable", "Fine-tune, full"): that narrow form is 704 px at its narrowest, plus
   the frame's insets (46.5rem; 39rem left the rows scrolling sideways at 1550 and 1366, the
   sweep's L7, SW-LK4). It was 617 px, the whole table of one world: a longer name scrolled the
   rows sideways at every laptop size. By family's graph takes the width it is given (left to
   right where it fits, else top to bottom, `model_list.FAMILY_JS`).
   **The list is the page's main region** (the skill's §2): side by side it grows twice as fast
   as the details (a 46 / 54 share gave the empty details 973 px and the list 829 at 1850 x 960,
   so the tree dropped its Epochs, Files and Fingerprint there); each keeps its minimum.
   **Once a row is chosen its details are what the page shows** and take their reading width
   (``--shep-mp-detail-read``: the title on one line and each summary value on one line where the
   world's fit), as far as the list's minimum leaves; the list keeps the rest, its whole tree
   where that still fits (the sweep's L7 check, D1: at 1850 x 960 and 1550 x 830 the chosen
   model's details kept the empty panel's share, about 500 to 600 px, and their recorded results
   and next step fell under the region's edge, where d3040ca drew them whole). The list's minimum
   there is the larger of its own and what its table's narrow form needs as drawn (the layout
   pass's `style.FIT_LEAST`): the fixed one was 2.6 px under the narrow form beside a
   52-character run name, and with a row chosen the rows scrolled sideways at 1366 x 768 and
   1280 x 720 (the sweep's L7 check, K2); the details still never go under theirs. By family keeps
   its shares: a body pick never re-orients the graph (the skill's §13), and a narrower region
   would. */
{_PAGE} {_LIST} {{ --shep-mp-list-min: 46.5rem; --shep-mp-detail-min: 30rem; --shep-mp-detail-read: 47rem; }}
{_PAGE} {_LIST} > .shep-model-main {{ --shep-panel-min: var(--shep-mp-list-min); }}
{_PAGE} {_LIST} > .shep-model-foot {{ --shep-panel-min: var(--shep-mp-detail-min); }}
{SIDE} {{
  {_PAGE} {_LIST} {{ grid-template-columns: minmax(var(--shep-mp-list-min), 2fr) minmax(var(--shep-mp-detail-min), 1fr); }}
  {_PAGE} {_LIST}:has(#shep-mp-detail-hd h2[data-key]):not(:has(.shep-mp-ro)):not(:has(.shep-fam)) {{
    grid-template-columns: minmax(var(--shep-mp-list-min), 2fr)
      minmax(max(var(--shep-mp-detail-min), min(var(--shep-mp-detail-read),
        100% - max(var(--shep-mp-list-min), var({FIT_LEAST}, 0px)) - 16px)), 1fr);
  }}
  {_PAGE} > .column {{ height: 100%; }}
  {_PAGE} .shep-models {{ height: 100%; min-height: 0; }}
  {_PAGE} {_LIST} {{ height: 100%; min-height: 0; }}
  /* The panel is held to the grid's height (an overflow other than visible makes its minimum 0), so
     its rows' region is the one that scrolls; at and above the display floor its header always fits,
     so the panel itself never scrolls. */
  {_PAGE} {_LIST} > .shep-model-main {{ height: 100%; overflow-y: auto; }}
  {_PAGE} #shep-mp-detail {{ overflow: hidden; display: flex !important; flex-direction: column; flex-wrap: nowrap !important; }}
  {_PAGE} #shep-mp-detail-bd {{ flex: 1 1 auto !important; overflow: auto !important; container-type: size; }}
  {_PAGE} .shep-rs-wrap:has(> .shep-rs-cmp) {{ max-height: calc(100cqh - 24px); }}
  /* The table's header sticks to the top of the region the rows scroll in. */
  {_PAGE} #shep-models-research-rows .shep-tbl-wrap {{ overflow: visible; }}
  /* The confirmation: its table scrolls inside, its buttons stay in view
     under it however short the window. */
  {_PAGE} {_LIST} > .shep-model-confirm-box {{
    display: flex !important; flex-direction: column; flex-wrap: nowrap !important; overflow: hidden;
  }}
  {_PAGE} {_LIST} > .shep-model-confirm-box > #shep-models-research-confirm {{ flex: 1 1 auto; min-height: 0; overflow: auto !important; }}
  {_PAGE} {_LIST} > .shep-model-confirm-box > .row {{ flex: none; }}
  /* **One scroll region** (the skill's §2): the header and the tools bar are in flow and the
     rows' region, the panel's last grid row, is the one thing that scrolls, its table's header
     sticking to its own top; nothing sticky covers a row (the closing check: a sticky title
     over the panel's scroll region hid three to six rows below 1000 px tall). The rows take
     what the header and the bar leave (``minmax(0, 1fr)``): a floor of 160 px made the panel
     scroll around the rows' own region below about 660 px of window, two scroll regions in one
     panel (1366 x 620, 1280 x 600); only a header taller than the panel scrolls the panel, its
     title with it. The header and the bar are boxes of their own (a row of fields, a bar of
     groups), never flattened into the panel's grid. */
  {_PAGE} {_LIST} > .shep-model-main {{
    display: grid !important; align-items: start; align-content: start; gap: 0 !important;
    grid-template-columns: minmax(0, 1fr);
    grid-template-rows: max-content max-content minmax(0, 1fr);
  }}
  {_PAGE} {_LIST} > .shep-model-main > .shep-model-body {{
    padding: 0 16px 12px !important;
    align-self: stretch; min-height: 0; overflow: hidden; display: flex !important;
  }}
  {_PAGE} #shep-models-research-rows {{ overflow: auto !important; min-height: 0; max-height: 100%; }}
  {_PAGE} {_LIST}:has(.shep-mp-ro) > .shep-model-main {{ row-gap: 0 !important; }}
}}
{STACK} {{
  {_PAGE} {_LIST} {{
    grid-template-columns: minmax(0, 1fr); grid-template-rows: auto;
    grid-template-areas: "main" "foot" "confirm"; row-gap: 0 !important;
  }}
  {_PAGE} {_LIST}:has(.shep-mp-ro) {{ grid-template-columns: minmax(0, 1fr); }}
  {_PAGE} {_LIST} > .shep-model-main {{ margin-bottom: 16px !important; }}
  {_PAGE} {_LIST} > .shep-model-confirm-box {{ grid-area: confirm; margin-top: 16px !important; overflow: visible; }}
  /* By family's graph left to right, a subtree unfolded past the column: panned to in its
     rows, never the page sideways (side by side the rows' region scrolls both ways). */
  {_PAGE} #shep-models-research-rows:has(.shep-fam) {{ overflow-x: auto !important; }}
  /* Back to the list stays on the title's first line when the title wraps (centred on a title of
     three lines it stood between them, apart from the words it follows). */
  {_PAGE} .shep-mp-back {{ display: inline-flex; align-items: center; margin-left: auto; align-self: flex-start; }}
  /* With the model in use beside it, Back is the end of one group (`shep-mp-hd-end`), which keeps the
     title's first line or wraps under it whole, at the end: two pushed ends split the line's room, and
     on a wrapped header's second line the model in use stood mid-line, on no edge. */
  {_PAGE} .shep-mp-hd-end {{ align-self: flex-start; }}
  {_PAGE} .shep-mp-hd-end > .shep-mp-back {{ margin-left: 0; align-self: auto; }}
}}
"""


__all__ = [
    "ALL_TASKS",
    "BY_FAMILY",
    "D8_CONDITIONS",
    "LIST_NOT_SHOWN",
    "LIST_REFUSED_REF",
    "LOAD_NOTE",
    "NEWEST",
    "ORDER_CHOICES",
    "PAGE_CSS",
    "PAGE_HELP",
    "READONLY_TITLE",
    "RECORD_COLUMNS",
    "TASK_CHOICES",
    "controls",
    "create_models_page",
    "detail_parts",
    "family_view",
    "identity_html",
    "left_header_html",
    "list_title",
    "listing_key",
    "options_html",
    "parent_html",
    "read_page",
    "read_readonly",
    "read_versions",
    "readonly_parts",
    "record_view",
    "records_block_html",
    "shape",
    "usage_entries",
]
