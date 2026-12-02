"""
Research › Prepare › Datasets › Sources: the four source files, kept once by content
===================================================================================
The Datasets round (`docs/working/datasets-pipeline/INTERFACE_SPEC.md` §2.10,
§4.4, §5.6, §5.6.1; the CP0 mockups S1-S10). The second view of the Datasets
page's level-3 switch (Workspaces · **Sources** · Evaluation data): a list on
the left, the selected role's details on the right, each panel one scroll
region between its header and its footer.

**The list** holds the four roles a workspace is built from
(`kg_sources.SOURCE_ROLES`, in the order a Get runs them, so a running job
fills the rows from the top), each by its name and file (HPO hp.obo, MONDO
mondo.obo, Disease annotations phenotype.hpoa, Gene annotations
genes_to_phenotype.txt), its **Ready to build** state (how many kept files a
build may use, "+1 not checked" for a digest-named file with no receipt) and
the **Version** its newest ready file declares ("Not declared" when it names
none, never "—"). The **Get** column ticks the roles of the next batch: by
default those with no ready file.

**The one primary**, in the list's footer: **Get N files**, one batch over the
ticked roles (`source_acquisition.start`), its line saying where from ("From
each configured source, one after another."); after a failed batch, while the
reader has changed nothing, **Retry MONDO** or **Retry N files**
(`source_acquisition.retry`: a new job from the failed job's record). A file
sent from this computer is not retried: its words say "Send the file again".
Get first waits for the choices asked before it (a tick, Check, Add), so it
starts the batch the reader made, never the one drawn before their last choice.

**The job is drawn where its items are** (§2.10 as the mockups changed it):
its progress in the role rows it fills (real bytes only: "23.4 of 53.4 MB"
with a bar only while the server declared the total, "12.1 MB received"
without one; no percent and no time estimate), "Waiting" for a role not
reached yet, and one job line in the footer ("Downloading 1 of 2: MONDO",
"Downloaded 2 files at 07:44 UTC.", "Download ended: 1 of 2 files not kept.",
"Cancelled at 07:45 UTC. Nothing was kept.", "Interrupted when the service
stopped. …") with **Cancel download**, which carries the exact id of the job
it draws (`TrainingManager.cancel_job`). Every opening, switch and redraw reads
the runner's latest sources job again (`last_job`), so a refresh, another page
and back, or a restart reattaches to the same job id: the browser holds no job
(A08). While Datasets shows this view the shell's fast timer asks whether the
data slot or the job moved (`data_job_poll`: the page's one tick for its data
views, one cheap read, `queue=False`) and hands a change to one redraw in the
Datasets selection group.

**While a data job runs only what waits on the data slot dims** (A09): Get and
its ticks, with the job line or "A workspace build is running." beside it.
Selecting a role, its details, Change source… and Add stay usable: they start
nothing.

**The details** of the selected role: what it is, its configured source with
its fallback and where that comes from, and **Change source…**, which opens
the source form in the details' place (`data_locations.save_source_urls`, the
one settings writer; `source_settings_view` reads what a new job would take):
one address a line, each checked as it is typed by the rule the save applies
(`kg_sources.check_source_url`), a draft per role kept while another role is
chosen and saved (A03). Then **Files (n)**, each kept file's digest (12 hex
with Copy), declared version, check state and how it was acquired, its
receipt's facts behind its "Details ›"; a file with no receipt has **Check**,
which makes re-checking it that role's part of the next Get. Then a failure
of the latest job for this role ("✕ Not kept. …", why and the addresses tried
behind "Details ›"), and **Add a file**, from one of two places ("From"):
**Import folder**, a pick, then **Add**; or **This computer**, **Choose a
file…**, the one control that sends a file to the server's receiver
(`file_intake`, its sending state S9 its own: "Sending <name>", the bar with
its figures, "Keep this page open until the file is sent." and Cancel
sending). Either makes its file the role's part of the next Get and starts
nothing (§5.6.1 item 2): a pick by its import-folder name, a sent file by the
upload id the receiver gave it, both said in the role's row ("Picked, not
checked yet", "Sent, not checked yet"). Each role's size limit is said next to
its file control, on the line under it (the import folder's under the pick and
Add, this computer's under Choose a file…, where the CP0 mockups S3 and S9 draw
it), in §4.2's decimal words ("Up to 1 GB." for MONDO, "Up to 250 MB." for the
others: `source_store.SIZE_LIMITS`, the limit every way in holds, which the
receiver's `UPLOAD_LIMITS` is).

**A file sent from this computer** (`_add_group`, `_on_sent`). Each role has
its own control, of that role's kind, shown while that role is selected and
"This computer" chosen, hidden by a class otherwise (never unmounted: a send
goes on while another role is shown, and its answer is that role's). The
control's answer is taken by the step Evaluation data's case file shares
(`file_intake.take_sent`): D8 asked again, the id resolved by the receiver, so
the name and size shown are the server's. **The file a role holds** (the
phase B review's B-R2, as Evaluation data keeps it) stays that role's choice
and stays said while another role is chosen, and beside a later send that the
browser refuses, that fails or that is cancelled; a later file taken by the
receiver replaces it, and the one replaced is removed. A Check, an
import-folder pick or "Use the configured source" also takes its place and
removes it; Get gives it to its job. An answer the receiver refuses leaves the
role holding no sent file. **A send uses no data slot**, so nothing waits for
it: Get submits the batch drawn, and a file still being sent joins it when it
arrives (Get waits in the selection group for an answer asked before it). Get's
own step writes none of the selection: once its job is started, the batch it
submitted is spent from the selection as it is by then (`_spend`, in the
selection group), so an answer, a tick, a Check or an Add drawn while the
service started the job stays the reader's.

**Every write of a panel follows the view shown** (§2.10's one selection group):
Change source… and Close write Sources' details and form in the selection group,
with the view as the press asked it, and only while Sources is the view.

**Zero setup** (no source files folder, or one that cannot be used) shows only
the folder's notice in the list's place, its link to Settings › Data
locations (`workspaces.setting_notice`), and Get dimmed beside its phrase
("Needs a source files folder", `renderers.REASONS`).

**D8.** Every handler that acts calls `operator_access(request)` first: a
tick, Get, Retry, Cancel download, Check, Add, a file sent from this computer,
Change source… and Save. A read-only viewer sees the lists and the details,
every operator control drawn with the lock and "Operator controls only"
beside it (Choose a file… among them, its phrase in its control's ``why``), the
ticks dimmed, no Check, and no
import-folder listing (the import folder is declared patient-level). No
absolute server path is shown to anyone: a server's words name a folder by its
name (`workspaces.redact_server`).

Module: src/webui/components/sources_view.py
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple
from urllib.parse import urlsplit

import gradio as gr

from src.api.services import data_locations as locations
from src.api.services import server_lists, source_acquisition
from src.api.services.training_manager import training_manager
from src.config import server_settings
from src.config.kg_sources import MAX_URLS_PER_ROLE, SOURCE_ROLES, check_source_url
from src.kg.source_store import (CANONICAL_NAMES, KEPT_RECEIPT_UNUSABLE, RECEIPT_IN_THE_WAY,
                                 SIZE_LIMITS, way_forward)
from src.webui.components import file_intake
from src.webui.components import renderers as r
from src.webui.components.chips import gated
from src.webui.components.help import help_button
from src.webui.components.workspaces import (own_sentences, path_roots, server_words,
                                             setting_notice)
from src.webui.operator_access import operator_access
from src.webui.shell import page_elem_id, picked, plain_html, progress_on

#: The view's value in the Datasets page's switch (`datasets_page.VIEWS`).
VIEW = "sources"
#: The page whose shown state the poll reads (`PageContext.location`).
PAGE = "datasets"
#: The runner's job type a Get starts (`source_acquisition.JOB_KIND`).
JOB_KIND = source_acquisition.JOB_KIND
#: The data slot's resource name (`training_manager.DATA`).
DATA_SLOT = "data"
#: The statuses of a job that holds its slot.
_BUSY = ("starting", "running", "stopping")

# ---------------------------------------------------------------------------
# Words (INTERFACE_SPEC §4.4)
# ---------------------------------------------------------------------------
#: Each role by its name in the GUI (§4.4: front-loaded and plain; the file name is secondary):
#: the renderers' one table, which every view of the page reads.
ROLE_NAMES: Dict[str, str] = r.SOURCE_ROLE_NAMES
#: What each role is, the details' first line.
ROLE_WHAT: Dict[str, str] = {
    "mondo": "The disease ontology: maps OMIM and ORPHA to MONDO diseases.",
    "hpo": "The phenotype ontology: every HP term and how terms relate.",
    "phenotype_hpoa": "Which phenotypes each disease shows.",
    "genes_to_phenotype": "Which phenotypes each gene is linked to.",
}
LIST_TITLE = "Source files"
LIST_SIDE = "kept once by their content"
LIST_INTRO = "The four files a workspace is built from, on the server."
DETAILS_TITLE = "Selected source"
DETAILS_NONE = "A source’s files and where it comes from show here."
FORM_TITLE = "Change source"
GET = "Get"
CANCEL_DOWNLOAD = "Cancel download"
CHANGE_SOURCE = "Change source…"
CHECK = "Check"
ADD = "Add"
SAVE = "Save"
CLOSE = "Close"
ADD_TITLE = "Add a file"
#: Where Add a file takes its file from (§4.4): the import folder on the server, or this
#: computer, sent to the server's receiver (`file_intake`).
FROM_LABEL = "From"
FROM_INTAKE, FROM_UPLOAD = "intake", "upload"
FROM_CHOICES = [("Import folder", FROM_INTAKE), ("This computer", FROM_UPLOAD)]
INTAKE_LABEL = "File in the import folder"
URLS_LABEL = "Addresses"
#: The address field's format, said under it at all times, before the check's words.
URLS_FORMAT = f"One address a line, tried in order. At most {MAX_URLS_PER_ROLE}."
#: The where-from line of a batch whose every file comes from its configured source.
FROM_CONFIGURED = "From each configured source, one after another."
FROM_CONFIGURED_ONE = "From its configured source."
#: The need lines beside a dimmed Get (`renderers.need_words`).
TICK_A_FILE = r.need_words("tick a file to get")
BUILD_RUNNING = r.need_words("a workspace build is running")
SLOTS_CLOSED = r.need_words("the service is stopping or restarting")
CHOOSE_A_FILE = r.need_words("choose a file first")
#: A role's row while a file sent from this computer is its part of the next Get (§4.4).
SENT_NOT_CHECKED = "Sent, not checked yet"
#: The details' line for that choice: what it is and what replaces it (B-R2, said in the page).
CHOSEN_SENT = ("Chosen for the next Get: the file sent from this computer. A file sent after it "
               "takes its place.")
#: What the details say with no file kept for the role.
NONE_YET = "None yet. Get it, or add one below."
NONE_YET_RUNNING = "None yet: the download is under way."
#: The next steps after a file was not kept (§5.6.1 item 4: a sent file is sent again).
NEXT_AFTER_FAILURE = "Retry, change the source, or add the file from the import folder."
SEND_AGAIN = f"{source_acquisition.SEND_AGAIN} from this computer."
#: The way forward by the store's cause (`source_store.SourceRefused.cause`) is the store's
#: one table (`source_store.way_forward`, `REMOVE_BY_CAUSE`), which the ``acquire_sources``
#: command reads too (review fixes R12S-4 and R12S-R4, 2026-12-01). **A failure's lead by
#: cause**, where the store's reason holds more than a lead (review fix R12S-R3, 2026-12-01):
#: the reason's own first words, the fact and its consequence, formatted with the kept copy's
#: short digest; the whole reason, each receipt's name and its own why, is under Details › Why.
LEAD_BY_CAUSE = {KEPT_RECEIPT_UNUSABLE: RECEIPT_IN_THE_WAY}
#: §5.6.1 item 1: why the next address was not tried after a whole file failed its check.
NOT_TRIED = ("Not tried: the first address answered with a whole file, and a file that fails "
             "its check is not followed by the next address.")
#: How far a file got (`source_store.LEVELS`, and "none": nothing arrived whole).
LEVEL_WORDS = {"none": "Nothing arrived whole", "received": "Received, every byte",
               "format_ok": "Format checked", "buildable": "Ready to build"}
#: Where a role's addresses come from (`OntologySettings.url_layers`).
LAYER_WORDS = {"settings": "Set in Datasets.", "deployment.yaml": "From the deployment configuration.",
               "config_path": "From a configuration file.", "built-in": "Built-in."}
#: **The setting that admits a host on the server's own network, named only in a trailing
#: Ref** (BACKLOG 83, the owner's decision of 2026-12-01: no GUI control admits a private or
#: loopback host; only the server's own configuration does).
ALLOWED_HOSTS_REF = "ontology.allowed_hosts"
#: The Save note's tail while the addresses saved name a host (BACKLOG 83): Save judges no name,
#: since that needs a lookup; the next Get judges it by the address it resolves to.
NAMES_WHEN_FETCHED = "and checks a name's address when it fetches it"
#: The element ids of the view's controls (R-WHY's ``data-for``).
GET_ID = "shep-ds-src-get"
CANCEL_ID = "shep-ds-src-cancel"
CHANGE_ID = "shep-ds-src-change"
INTAKE_ID = "shep-ds-src-intake"
ADD_ID = "shep-ds-src-add"
URLS_ID = "shep-ds-src-urls"
SAVE_ID = "shep-ds-src-save"
FROM_ID = "shep-ds-src-from"
#: Each role's "This computer" control (`file_intake`): its view is ``<SEND_ID>-<role>``, its
#: Choose a file… ``<SEND_ID>-<role>-choose`` (`send_id`, `choose_id`).
SEND_ID = "shep-ds-src-send"
#: The view's ⓘ texts (the one bubble reads them by key; `help.TEXT_BUDGET`).
TOPIC_HELP = {
    "ds-src-check": (
        "Check",
        "How far a file was checked before it was kept.\n"
        "- Received: every byte arrived, its digest taken\n"
        "- Format checked: the right kind of file, not a web page\n"
        "- Ready to build: it reads as its role, as the build reads it\n"
        "Only a file ready to build is offered to a build.",
    ),
    "ds-src-version": (
        "Declared version",
        "The release the file names inside itself.\n"
        "- Not declared: the file names none\n"
        "- Unknown: no receipt says what was checked\n"
        "The digest, not this word, says which bytes a workspace used.",
    ),
}
#: Where a Get's acts run, one at a time: a start and a cancel never overlap.
ACT_CONCURRENCY = "shep-ds-src-act"


# ---------------------------------------------------------------------------
# Reading (every value plain data, for the view's `gr.State`)
# ---------------------------------------------------------------------------
def _roots(sources_dir: Any) -> List[Tuple[str, str]]:
    """The server folders a shown text may name, the source files folder among them."""
    roots = list(path_roots())
    if sources_dir:
        roots.append((str(sources_dir), "<sources>"))
    return sorted(roots, key=lambda pair: -len(pair[0]))


#: A server's words as a page shows them (`workspaces.server_words`: no absolute path, each
#: message its own sentence), and words of the view's own checks in sentences.
_said = server_words
_sentences = own_sentences


def data_slot() -> Optional[Dict[str, Any]]:
    """Who holds the runner's data slot now: its job (kind, noun, id, status), the slots
    closed (a stop or a restart), or None while it is free (`TrainingManager.running_jobs`,
    `busy_reason`; memory only, no record read). Both data views read it: Sources' Get and
    Workspaces' New workspace… wait on the same slot (A09)."""
    for job in training_manager.running_jobs():
        if job.get("resource") == DATA_SLOT:
            return {"kind": job.get("job_type"), "noun": job.get("noun"),
                    "job_id": job.get("job_id"), "status": job.get("status")}
    why = training_manager.busy_reason(DATA_SLOT)
    return {"kind": None, "noun": None, "job_id": None, "status": "closed"} if why else None


def _intake(role: str, environ: Optional[Mapping[str, str]]) -> Dict[str, Any]:
    """The import folder's files of `role`'s kind (`server_lists.list_intake_files`), with the
    folder's notice when it cannot be used."""
    listing = server_lists.list_intake_files(environ=environ, kind=role)
    notice = (setting_notice(server_settings.intake_directory(environ)) if listing.problem
              else None)
    return {"items": [asdict(i) for i in listing.items], "problem": listing.problem,
            "notice": notice}


def read_sources(*, operator: bool = False,
                 environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """**The view's data, read once per drawing**: the source files folder's notice (None
    while it is usable), the store's files (`server_lists.list_sources`: stats and receipts,
    nothing hashed), each role's addresses as a new job would take them
    (`data_locations.source_settings_view`), the runner's latest sources job
    (`last_job`) and who holds the data slot, and for an operator only (`operator`: D8
    allows this request) the import folder's files of each role's kind. Every server
    path in a shown text is replaced by its folder's name, for every request."""
    setting = server_settings.sources_directory(environ)
    notice = setting_notice(setting)
    roots = _roots(setting.value if setting.available else None)
    files: List[Dict[str, Any]] = []
    problem = None
    if setting.available:
        listing = server_lists.list_sources(environ)
        files = [asdict(item) for item in listing.items]
        for item in files:
            item["problem"] = _said(item["problem"], roots) if item.get("problem") else None
        problem = _said(listing.problem, roots) if listing.problem else None
    sources = {}
    for role, setting_ in locations.source_settings_view().items():
        found = setting_._asdict()
        found["problem"] = _said(found["problem"], roots) if found.get("problem") else None
        sources[role] = found
    raw = training_manager.last_job(JOB_KIND)
    slot = data_slot()
    # What the page's tick compares (`data_job_poll`): the runner's job as it reads it, before
    # its words are made the page's (a reason's "; " a full stop, a path its folder's name).
    # The redraw's sight of the shown words differed from the tick's at every tick after a
    # failure so worded, so each tick redrew the view in full (the fix stage's F6).
    seen = signature(raw, slot)
    job = copy.deepcopy(raw)
    if job is not None:
        job["error_message"] = (_said(job["error_message"], roots) if job.get("error_message")
                                else None)
        items = ((job.get("progress") or {}).get("items") or {}) if isinstance(
            job.get("progress"), Mapping) else {}
        for item in items.values():
            if isinstance(item, dict) and item.get("reason"):
                item["reason"] = _said(item["reason"], roots)
    intake = ({role: _intake(role, environ) for role in SOURCE_ROLES} if operator and
              setting.available else {})
    return {"notice": notice, "problem": problem, "files": files, "sources": sources,
            "job": job, "slot": slot, "intake": intake, "operator": bool(operator),
            "roots": roots, "seen": seen}


# ---------------------------------------------------------------------------
# The job, as the rows and the footer say it
# ---------------------------------------------------------------------------
def _items(job: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The job's items as its record keeps them (each its role and choice), in run order."""
    items = ((job or {}).get("inputs") or {}).get("items") or []
    items = [i for i in items if isinstance(i, Mapping) and i.get("role") in SOURCE_ROLES]
    return sorted(items, key=lambda i: SOURCE_ROLES.index(i["role"]))


def _progress(job: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    progress = (job or {}).get("progress")
    return progress if isinstance(progress, Mapping) else {}


def _reached(job: Optional[Mapping[str, Any]], role: str) -> Optional[Mapping[str, Any]]:
    """What the job's progress says of `role`'s file: its level, reason, digest and size."""
    item = (_progress(job).get("items") or {}).get(role)
    return item if isinstance(item, Mapping) else None


def _kept(item: Optional[Mapping[str, Any]]) -> bool:
    """Kept: checked as buildable and published, which a progress item says with no reason
    (`source_acquisition`'s rule: the level is how far a file got, not whether it was kept)."""
    return bool(item) and item.get("level") == "buildable" and not item.get("reason")


def _running(job: Optional[Mapping[str, Any]]) -> bool:
    return bool(job) and job.get("status") in _BUSY


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _ended_today(job: Optional[Mapping[str, Any]]) -> bool:
    return bool(job) and str(job.get("ended") or "").startswith(_today())


def _choice_kinds(items: Sequence[Mapping[str, Any]]) -> set:
    return {str(i.get("choice") or i.get("method")) for i in items}


def _all_downloads(items: Sequence[Mapping[str, Any]]) -> bool:
    return bool(items) and _choice_kinds(items) <= {"configured", "url"}


def _files_word(n: int) -> str:
    return f"{n} file{'' if n == 1 else 's'}"


def _bar(done: Any, total: Any) -> str:
    """A quantity's bar beside its number (the skill's §4), drawn only for a declared total."""
    if not (isinstance(total, int) and total > 0 and isinstance(done, int)):
        return ""
    share = max(0.0, min(100.0, 100.0 * done / total))
    return (f'<span class="shep-ds-prog" role="presentation"><span style="width: {share:.1f}%">'
            f"</span></span>")


def _verb(choice: Any, stage: Any) -> str:
    if stage == "checking":
        return "Checking"
    return {"configured": "Downloading", "url": "Downloading",
            "server_file": "Copying"}.get(str(choice), "Reading")


def job_line_html(job: Optional[Mapping[str, Any]]) -> str:
    """**The one job line** in the list's footer (§4.4's data job states), from the job as
    the runner reads it: running ("◌ Downloading 1 of 2: MONDO"), stopping, done, failed,
    cancelled and interrupted, each by the one renderer of a data job's state
    (`renderers.job_state_html`: its mark, shape and word); "" before any job."""
    if not job:
        return ""
    items = _items(job)
    n = len(items)
    status = job.get("status")
    noun = "download" if _all_downloads(items) else "batch"
    kept = sum(1 for i in items if _kept(_reached(job, i["role"])))
    when = r.job_time(job.get("ended"))
    after = bool(job.get("after_publish"))
    if status in ("starting", "running"):
        progress = _progress(job)
        role = progress.get("role")
        roles = [i["role"] for i in items]
        if role not in roles:
            words = f"Starting: {_files_word(n)}."
        else:
            choice = items[roles.index(role)].get("choice")
            words = (f"{_verb(choice, progress.get('stage'))} {roles.index(role) + 1} of {n}: "
                     f"{ROLE_NAMES[role]}")
        return r.job_state_html(status, words)
    if status == "stopping":
        return r.job_state_html(status, f"Cancelling the {noun}.")
    at = f" at {when}" if when else ""
    if status == "completed":
        verb = "Downloaded" if noun == "download" else "Kept"
        return r.job_state_html(status, f"{verb} {_files_word(kept)}{at}.")
    kept_words = ("Nothing was kept." if kept == 0 else
                  f"{kept} of {_files_word(n)} {'was' if kept == 1 else 'were'} kept.")
    if status == "cancelled":
        return r.job_state_html(status, f"Cancelled{at}. {kept_words}")
    if status == "interrupted":
        words = (f"Interrupted after every file was kept: the {noun} is complete."
                 if after else f"Interrupted when the service stopped. {kept_words}")
        return r.job_state_html(status, words, after_publish=after)
    # failed (or a status this build does not name): what was not kept, else the job's words.
    # Not kept is the service's rule (`_kept`): once the job reached a file, a role it never
    # reached was not kept either, so the count is the files a Retry gets again (`_retryable`);
    # a job that ended before its first file says why in the runner's words.
    head = "Download ended" if noun == "download" else "Get ended"
    failed = (n - kept) if any(_reached(job, i["role"]) for i in items) else 0
    if failed:
        words = f"{head}: {failed} of {_files_word(n)} not kept."
    else:
        why = r.short_reason(job.get("error_message") or "nothing was kept", 120).rstrip(".")
        words = f"{head}: {why}."
    return r.job_state_html("failed", words)


# ---------------------------------------------------------------------------
# The list: one row a role
# ---------------------------------------------------------------------------
def role_files(data: Mapping[str, Any], role: str) -> List[Dict[str, Any]]:
    """The store's files of `role`, newest acquired first (a file with no receipt last)."""
    files = [f for f in data.get("files") or [] if f.get("role") == role]

    def newest(item: Mapping[str, Any]) -> str:
        receipts = item.get("receipts") or ()
        return str(receipts[-1].get("acquired_at") or "") if receipts else ""
    return sorted(files, key=newest, reverse=True)


def _ready(data: Mapping[str, Any], role: str) -> List[Dict[str, Any]]:
    return [f for f in role_files(data, role) if f.get("buildable") and not f.get("problem")]


def default_ticks(data: Mapping[str, Any]) -> Dict[str, bool]:
    """The Get column by default: each role with no ready file."""
    return {role: not _ready(data, role) for role in SOURCE_ROLES}


def _new_time(data: Mapping[str, Any], job: Mapping[str, Any], role: str) -> Optional[str]:
    """When the job kept `role`'s file: its receipt's time (the receipt the job wrote)."""
    for item in role_files(data, role):
        for receipt in item.get("receipts") or ():
            if receipt.get("job_id") == job.get("job_id"):
                when = r.job_time(receipt.get("acquired_at"))
                return when.split(" on ")[0] if when else None
    return None


def _job_word(data: Mapping[str, Any], role: str) -> str:
    """**What the latest job says of `role` in its row** (the job drawn in the rows it
    fills): its progress while it runs (real bytes; a bar only with a declared total),
    "Waiting" before its turn, "✕ Not kept" once refused, where a cancel or a stop left it,
    and "new" beside the ready count once kept today; "" for a role the job does not name."""
    job = data.get("job")
    roles = [i["role"] for i in _items(job)]
    if not job or role not in roles:
        return ""
    item = _reached(job, role)
    if _kept(item):
        return ""   # said beside the ready count (`ready_cell`)
    if item and item.get("reason"):
        return r.status_mark("error", "Not kept")
    progress = _progress(job)
    here = progress.get("role") == role
    status = job.get("status")
    if _running(job):
        if not here:
            return '<span class="shep-ds-wait">Waiting</span>'
        if progress.get("stage") == "checking":
            size = r.size_words((item or {}).get("size_bytes"))
            return r.status_mark("running", f"Checking {size}" if size else "Checking")
        if progress.get("stage") != "receiving":
            return r.status_mark("running", "Starting")
        done, total = progress.get("done"), progress.get("total")
        return r.status_mark("running", r.progress_words(done, total)) + _bar(done, total)
    if here and status in ("cancelled", "interrupted"):
        word = "Cancelled" if status == "cancelled" else "Interrupted"
        done = progress.get("done")
        at = (f" at {r.size_words(done)}" if progress.get("stage") == "receiving"
              and isinstance(done, int) and done > 0 else "")
        return r.status_mark("neutral", f"{word}{at}")
    return ""


def unfetched_html(urls: Sequence[str]) -> str:
    """**An address the next Get will not fetch, said in one sentence** (BACKLOG 83): its
    host and why, the consequence first, the setting only in the trailing Ref
    (`ALLOWED_HOSTS_REF`); "" for none. `urls`: those the download's own destination rule
    refuses with no lookup (`data_locations.SourceSetting.unfetched`), a loopback, private or
    link-local address the server's configuration does not allow. Said on the role's row and
    in Save's note after a save (`save_outcome_html`)."""
    hosts: List[str] = []
    for url in urls:
        host = urlsplit(str(url)).hostname or str(url)
        if host not in hosts:
            hosts.append(host)
    if not hosts:
        return ""
    one = len(hosts) == 1
    named = hosts[0] if one else ", ".join(hosts[:-1]) + " and " + hosts[-1]
    what = "is not a public address" if one else "are not public addresses"
    words = (f"Will not be fetched: {named} {what}, and the server's configuration does not "
             f"allow {'it' if one else 'them'}.")
    ref = (f'<span class="shep-muted">Ref: {r.token_html(ALLOWED_HOSTS_REF)} '
           "(deployment configuration)</span>")
    return r.marked_line("warn", words, after=ref)


def ready_cell(data: Mapping[str, Any], role: str, choices: Mapping[str, Any]) -> str:
    """A row's **Ready to build** cell: the ready files' count ("● 1 file", "new, 07:46 UTC"
    for one the latest job kept today), the others muted ("+1 not checked", "+1 not usable"),
    "○ None yet" with none; then, on a line of its own, what the latest job says of this
    role (`_job_word`) and a pick from the import folder or a file sent from this computer
    waiting for the next Get ("○ Sent, not checked yet": sending only stages it)."""
    files = role_files(data, role)
    ready = _ready(data, role)
    job = data.get("job")
    unchecked = [f for f in files if not f.get("buildable") and not f.get("problem")]
    broken = [f for f in files if f.get("problem")]
    if ready:
        first = r.status_mark("ok", _files_word(len(ready)))
        if job and _kept(_reached(job, role)) and (_running(job) or _ended_today(job)):
            when = _new_time(data, job, role)
            new = "new" if len(ready) == 1 else "1 new"
            first += (f' <span class="shep-muted shep-nowrap">{new}{", " + when if when else ""}'
                      "</span>")
    else:
        first = ""
    extra = []
    if unchecked:
        extra.append(f"+{len(unchecked)} not checked")
    if broken:
        extra.append(f"+{len(broken)} not usable")
    if extra:
        first += (" " if first else "") + f'<span class="shep-muted shep-nowrap">{r.e(", ".join(extra))}</span>'
    word = _job_word(data, role)
    if not first and not word:
        first = r.status_mark("neutral", "None yet")
    method = (choices.get(role) or {}).get("method")
    pick = (r.status_mark("neutral", "Picked, not checked yet") if method == "server_file" else
            r.status_mark("neutral", SENT_NOT_CHECKED) if method == "upload" else "")
    # An address of the configured source the next Get will not fetch (BACKLOG 83).
    unfetched = unfetched_html(((data.get("sources") or {}).get(role) or {}).get("unfetched") or ())
    lines = [part for part in (first, word, pick, unfetched) if part]
    return "".join(f'<div class="shep-ds-cell">{part}</div>' if len(lines) > 1 else part
                   for part in lines)


def version_cell(data: Mapping[str, Any], role: str) -> str:
    """A row's **Version**: the version its newest ready file declares, "○ Not declared"
    when it names none (never "—"), and the dash's one meaning, no value, with no ready
    file."""
    ready = _ready(data, role)
    if not ready:
        return f'<span class="shep-muted">{r.NO_VALUE}</span>'
    return r.source_version_html(ready[0].get("declared_version"))


def _file_name(data: Mapping[str, Any], role: str) -> str:
    ready = _ready(data, role)
    if ready and ready[0].get("filename"):
        return str(ready[0]["filename"])
    return next(iter(CANONICAL_NAMES[role].values()))


#: The selected row's mark: a plain table's rows take `aria-current`, never `aria-selected`.
CURRENT = ' aria-current="true"'


def roles_table_html(data: Mapping[str, Any], selected: Optional[str], ticks: Mapping[str, bool],
                     choices: Mapping[str, Any], *, ticks_on: bool) -> str:
    """**The list**: one row a role, in the order a Get runs them; the Get column's ticks
    (`ticks`; dimmed unless `ticks_on`: Get could be pressed but for its ticks), the role's
    name and file, its Ready to build cell and its Version. The selected row is
    ``aria-current`` (the skill's §8). With no usable folder, the folder's notice alone;
    with a folder that cannot be listed, why."""
    if data.get("notice"):
        return f'<div class="shep-ds-empty">{r.notice_block(data["notice"])}</div>'
    if data.get("problem"):
        return (f'<div class="shep-ds-empty">{r.marked_line("error", data["problem"])}</div>')
    head = ('<thead><tr><th scope="col" class="shep-ds-ck">Get</th><th scope="col">Role</th>'
            f'<th scope="col">Ready to build{help_button("ds-src-check", "Check")}</th>'
            f'<th scope="col" class="shep-nowrap">Version'
            f'{help_button("ds-src-version", "Declared version")}</th></tr></thead>')
    body = []
    for role in SOURCE_ROLES:
        name = ROLE_NAMES[role]
        on = role == selected
        box = (f'<input type="checkbox" class="shep-ds-check" data-tick="{r.e(role)}" '
               f'aria-label="Get {r.e(name)}"{" checked" if ticks.get(role) else ""}'
               f'{"" if ticks_on else " disabled"}>')
        body.append(
            f'<tr class="{"shep-on" if on else ""}" data-key="{r.e(role)}" tabindex="0"'
            f'{CURRENT if on else ""}>'
            f'<td class="shep-ds-ck">{box}</td>'
            f'<td><span class="shep-w600">{r.e(name)}</span> '
            f'<span class="shep-muted shep-ds-file">{r.e(_file_name(data, role))}</span></td>'
            f"<td>{ready_cell(data, role, choices)}</td>"
            f'<td class="shep-nowrap">{version_cell(data, role)}</td></tr>')
    return (f'<div class="shep-tbl-wrap"><table class="shep-tbl shep-ds-roles" '
            f'aria-label="{LIST_TITLE}">{head}<tbody>{"".join(body)}</tbody></table></div>')


def header_html() -> str:
    """The list's title by its content, its side words and its one-line description."""
    return (f'<div class="shep-panel-hd"><h2>{LIST_TITLE}</h2><span class="shep-panel-right">'
            f'{LIST_SIDE}</span></div><p class="shep-intro">{LIST_INTRO}</p>')


# ---------------------------------------------------------------------------
# The one primary: Get N files, or Retry after a failure
# ---------------------------------------------------------------------------
def _retryable(job: Optional[Mapping[str, Any]]) -> List[str]:
    """The roles a Retry of the failed `job` gets again, by the service's own rule
    (`source_acquisition.retry`): every item that was not kept (`_kept`), one refused and
    one the job never reached alike, a sent file left out (it is sent again). Counting only
    the items with a reason (G1) drew "Retry MONDO" over a press that started all four when
    the child ended before reaching the others (the fix stage's F4, 2026-11-29)."""
    if not job or job.get("status") != "failed":
        return []
    return [i["role"] for i in _items(job)
            if not _kept(_reached(job, i["role"])) and i.get("choice") != "upload"]


def _where_from(items: Sequence[Mapping[str, Any]]) -> str:
    """The line beside Get: where the batch's files come from."""
    methods = [str(i.get("method")) for i in items]
    if all(m == "configured" for m in methods):
        return FROM_CONFIGURED if len(methods) > 1 else FROM_CONFIGURED_ONE
    counts = []
    downloads = sum(1 for m in methods if m in ("configured", "url"))
    sent = sum(1 for m in methods if m == "upload")
    copies = sum(1 for m in methods if m == "server_file")
    checks = sum(1 for m in methods if m == "adopted")
    if downloads:
        counts.append(f"{downloads} downloaded")
    if sent:
        counts.append(f"{sent} sent from this computer")
    if copies:
        counts.append(f"{copies} copied from the import folder")
    if checks:
        counts.append(f"{checks} checked where kept")
    return r.need_words(", ".join(counts))


def plan(data: Mapping[str, Any], override: Mapping[str, bool], choices: Mapping[str, Any],
         access: Mapping[str, Any]) -> Dict[str, Any]:
    """**What the one primary is and does now**, drawn and kept (`drawn`), so a press
    submits exactly what the screen said: ``act`` ``"get"`` with its ``items`` (each ticked
    role with its choice: the configured source, a pick from the import folder, or a kept
    file to check by its digest), ``"retry"`` with the failed job (``retry_id``), or None
    (dimmed);
    its ``label``, whether it can be pressed (``interactive``), its line (``line``: the
    where-from words, a need, or a setting's phrase), the ticks shown (``ticks``) and
    whether they can change (``ticks_on``), and the job drawn (``job_id``, which Cancel
    carries, and ``cancel``: whether that job can still be cancelled)."""
    job = data.get("job")
    running = _running(job)
    allowed = bool(access.get("allowed"))
    slot = data.get("slot")
    shown = {**default_ticks(data), **{k: bool(v) for k, v in (override or {}).items()
                                       if k in SOURCE_ROLES}}
    out: Dict[str, Any] = {"act": None, "label": GET, "interactive": False, "line": "",
                           "ticks": shown, "ticks_on": False, "items": [], "job_id": None,
                           "retry_id": None,
                           "cancel": bool(running and job.get("status") != "stopping")}
    if running:
        out["job_id"] = job.get("job_id")
        out["ticks"] = {role: role in [i["role"] for i in _items(job)] for role in SOURCE_ROLES}
    if data.get("notice"):
        out["line"] = r.phrase_line(data["notice"], control=GET_ID)
        return out
    if data.get("problem"):
        return out   # the list's place says why
    if running:
        return out   # the job line beside Get says it
    if slot:
        out["line"] = r.marked_line("neutral", BUILD_RUNNING if slot.get("kind") == "build"
                                    else SLOTS_CLOSED if slot.get("status") == "closed"
                                    else r.need_words(f"{slot.get('noun') or 'a data job'} is running"))
        return out
    retry = _retryable(job)
    if retry and not override and not choices:
        names = ROLE_NAMES[retry[0]] if len(retry) == 1 else _files_word(len(retry))
        out.update(act="retry", label=f"Retry {names}", interactive=True,
                   retry_id=job.get("job_id"),
                   ticks={role: role in retry for role in SOURCE_ROLES}, ticks_on=True)
    else:
        items = []
        for role in SOURCE_ROLES:
            if not shown.get(role):
                continue
            choice = dict(choices.get(role) or {"method": "configured"})
            items.append({"role": role, **choice})
        out["ticks_on"] = True
        if not items:
            out["line"] = r.marked_line("neutral", TICK_A_FILE)
        else:
            refused = [i["role"] for i in items if i["method"] == "configured"
                       and ((data.get("sources") or {}).get(i["role"]) or {}).get("problem")]
            out.update(act="get", label=f"Get {_files_word(len(items))}", items=items,
                       interactive=not refused)
            out["line"] = (r.marked_line("neutral", r.need_words(
                f"change the source of {ROLE_NAMES[refused[0]]} first")) if refused
                else f'<span class="shep-note">{r.e(_where_from(items))}</span>')
    if not allowed:
        out.update(interactive=False, ticks_on=False,
                   line=r.phrase_line("d8", control=GET_ID, lock=True))
    return out


def foot_note_html(drawn: Mapping[str, Any], data: Mapping[str, Any],
                   said: Optional[Mapping[str, Any]]) -> str:
    """Beside Get and Cancel: the primary's own line (or what the last act was answered),
    then the one job line."""
    first = ""
    if said and said.get("words"):
        first = r.marked_line(said.get("kind") or "error", said["words"])
    elif drawn.get("line"):
        first = drawn["line"]
    job = job_line_html(data.get("job")) if not data.get("notice") else ""
    return "".join(f'<div class="shep-ds-ftline">{part}</div>' for part in (first, job) if part)


# ---------------------------------------------------------------------------
# The details: the selected role's source, its files, a failure, Add a file
# ---------------------------------------------------------------------------
def _shortened(urls: Sequence[str]) -> List[str]:
    """Each fallback address after the first, cut to "…/<its own tail>" where it shares the
    first's folder (the mockups' "then …/mondo.owl")."""
    if not urls:
        return []
    first = str(urls[0])
    base = first.rsplit("/", 1)[0] + "/"
    return [("…/" + u[len(base):]) if str(u).startswith(base) else str(u) for u in urls[1:]]


def source_html(data: Mapping[str, Any], role: str, allowed: bool) -> str:
    """**The configured source**: the first address as a literal token, then its fallbacks
    ("then …/mondo.owl if that fails."), where they come from, and **Change source…**
    (operator only; locked with D8's phrase beside it for anyone else); a saved change not
    yet in effect, and why a job could not use them, each said on its own line."""
    found = (data.get("sources") or {}).get(role) or {}
    urls = [str(u) for u in found.get("urls") or ()]
    change = (f'<button type="button" class="shep-link" data-act="change" id="{CHANGE_ID}">'
              f"{CHANGE_SOURCE}</button>" if allowed else
              f'<button type="button" class="shep-link" data-act="change" id="{CHANGE_ID}" '
              f'disabled>{r.e(gated(CHANGE_SOURCE, False)["value"])}</button> '
              f'{r.reason_phrase("d8", control=CHANGE_ID)}')
    then = _shortened(urls)
    tail = ""
    if then:
        tail = ("then " + ", then ".join(r.e(u) for u in then)
                + (" if that fails. " if len(then) == 1 else " if those fail. "))
    layer = LAYER_WORDS.get(str(found.get("layer")), "")
    value = (r.token_html(urls[0]) if urls else f'<span class="shep-muted">{r.NO_VALUE}</span>')
    value += f'<span class="shep-ds-sub2">{tail}{r.e(layer)} {change}</span>'
    lines = []
    if found.get("pending"):
        lines.append(r.marked_line("warn", "A saved change is not in effect yet."))
    if found.get("problem"):
        lines.append(r.marked_line("error", found["problem"]))
    return r.summary_list([("Configured source", value)]) + "".join(lines)


def _receipt_rows(item: Mapping[str, Any]) -> List[Tuple[str, str]]:
    receipts = list(item.get("receipts") or ())
    rows: List[Tuple[str, str]] = []
    if receipts:
        newest = receipts[-1]
        locator = newest.get("locator")
        rows.append(("From", r.token_html(locator) if locator else r.e(r.UNKNOWN)))
        rows.append(("Size", r.e(r.size_words(item.get("size_bytes")) or r.NOT_RECORDED)))
        counts = newest.get("counts") or {}
        if isinstance(counts.get("rows"), int):
            rows.append(("Rows", r.e(f"{counts['rows']:,}")))
        rows.append(("Job", r.token_html(newest.get("job_id"))))
        if len(receipts) > 1:
            rows.append(("Acquired", r.e(f"{len(receipts)} times, the same bytes")))
    elif item.get("size_bytes") is not None:
        rows.append(("Size", r.e(r.size_words(item.get("size_bytes")))))
    if item.get("problem"):
        rows.append(("Why", r.e(item["problem"])))
    return rows


def _acquired_cell(item: Mapping[str, Any]) -> str:
    receipts = list(item.get("receipts") or ())
    if receipts:
        newest = receipts[-1]
        day = str(newest.get("acquired_at") or "")[:10]
        words = r.acquired_words(receipts)
        said = (f'{r.e(words)} <span class="shep-nowrap">{r.e(day)}</span>' if day
                else r.e(words))
        if newest.get("method") == "adopted":
            said = r.status_mark("neutral", "Origin unknown") + f'<div class="shep-ds-sub2">{said}</div>'
    else:
        said = r.status_mark("neutral", "Origin unknown")
    return said


#: How many columns a file's row has (Digest, Version, Check, Acquired): its details' row spans them.
_FILE_COLUMNS = 4


def _details_row(item: Mapping[str, Any]) -> str:
    """**A file's receipt facts, under its row** (review fix R12S-7, 2026-12-01): one "Details ›"
    on the row's words' edge, its summary list opening across the table's whole width (R-DETAILS;
    the skill's §4: a key-value summary list, its key column 8–12em). Inside the narrow Acquired
    cell the list's key column left its values a few pixels at the display floor (1280 × 720),
    so they were cut, or broken a character a line ("98 / 8 / by / te / s"). "" with no facts."""
    rows = _receipt_rows(item)
    if not rows:
        return ""
    return (f'<tr class="shep-ds-morerow"><td colspan="{_FILE_COLUMNS}">'
            f'<details class="shep-more shep-ds-rcpt"><summary>{r.e(r.DETAILS_WORD)}</summary>'
            f"{r.summary_list(rows)}</details></td></tr>")


def files_table_html(data: Mapping[str, Any], role: str, choices: Mapping[str, Any],
                     allowed: bool) -> str:
    """**Files (n)**: each kept file's digest (12 hex, Copy), declared version, check state
    and how it was acquired, its receipt's facts behind "Details ›" under its row
    (`_details_row`); a file with no receipt
    "○ Not checked" with **Check** (operator only), which makes re-checking it this role's
    part of the next Get, said so once chosen."""
    files = role_files(data, role)
    name = ROLE_NAMES[role]
    chosen = (choices.get(role) or {}).get("sha256")
    body = []
    for item in files:
        receipts = item.get("receipts") or ()
        version_html = r.source_version_html(item.get("declared_version"),
                                             known=bool(receipts))
        # Each state word whole on its line (the Check button may go under it).
        if item.get("problem"):
            check = f'<span class="shep-nowrap">{r.status_mark("error", "Not usable")}</span>'
        elif item.get("buildable"):
            check = f'<span class="shep-nowrap">{r.status_mark("ok", "Ready to build")}</span>'
        else:
            check = f'<span class="shep-nowrap">{r.status_mark("neutral", "Not checked")}</span>'
            if chosen == item.get("sha256"):
                check += '<div class="shep-ds-sub2">Checked by the next Get.</div>'
            elif allowed:
                check += (f' <button type="button" class="shep-btn shep-ds-checkbtn" '
                          f'data-act="check" data-sha="{r.e(item.get("sha256"))}">{CHECK}</button>')
        digest = r.fingerprint_value(item.get("sha256"), what=f"{name} file digest")
        more = _details_row(item)
        joined = ' class="shep-ds-joined"' if more else ""
        body.append(f'<tr{joined}><td class="shep-nowrap">{digest}</td><td class="shep-nowrap">'
                    f'{version_html}</td><td>{check}</td><td>{_acquired_cell(item)}</td></tr>{more}')
    # A group title is a heading, so the shell's scroll cue can see it at a region's edge (R-CUE).
    title = (f'<h3 class="shep-ds-vt shep-ds-src-gt">Files <span class="shep-muted">({len(files)})'
             "</span></h3>")
    if not files:
        job = data.get("job")
        busy = _running(job) and role in [i["role"] for i in _items(job)]
        return (f'<div class="shep-ds-versions">{title}<p class="shep-ds-what">'
                f"{r.e(NONE_YET_RUNNING if busy else NONE_YET)}</p></div>")
    head = ('<thead><tr><th scope="col">Digest</th>'
            f'<th scope="col" class="shep-nowrap">Version{help_button("ds-src-version", "Declared version")}</th>'
            f'<th scope="col" class="shep-nowrap">Check{help_button("ds-src-check", "Check")}</th>'
            '<th scope="col">Acquired</th></tr></thead>')
    return (f'<div class="shep-ds-versions">{title}<div class="shep-tbl-wrap">'
            f'<table class="shep-tbl shep-ds-files" aria-label="Files of {r.e(name)}">'
            f'{head}<tbody>{"".join(body)}</tbody></table></div></div>')


def failure_html(data: Mapping[str, Any], role: str) -> str:
    """**The latest job's failure for this role** (S6, as §5.6.1 changed it): "✕ Not kept."
    and why, then the ways forward ("Send the file again from this computer." for a sent
    file, which is not retried); how far the file got, the full reason, the addresses asked
    and, for a whole file that failed its check with a fallback left, why the next was not
    tried, behind its one "Details ›". **The way forward is chosen by the item's cause**
    where the store named one (`source_store.way_forward`, the table the ``acquire_sources``
    command reads too; review fixes R12S-4 and R12S-R4, 2026-12-01): a copy or a receipt in
    the way is removed first, and the generic ways, which would be refused again, are not
    offered. **The lead is the state and its consequence, whole** (review fix R12S-R3,
    2026-12-01): for a cause whose reason goes on with more than a lead holds
    (`LEAD_BY_CAUSE`: a receipt in the way, then its 60-character name and its own why), the
    lead is the reason's own first words, and the rest is under Details › Why."""
    job = data.get("job")
    item = _reached(job, role)
    if not item or not item.get("reason"):
        return ""
    choice = next((i for i in _items(job) if i["role"] == role), {})
    reason = str(item["reason"])
    cause = item.get("cause")
    short = LEAD_BY_CAUSE.get(cause) if isinstance(cause, str) else None
    sha = item.get("sha256")
    said = (own_sentences(short.format(copy=sha[:12])) if short and isinstance(sha, str) and sha
            else reason)
    lead = r.short_reason(f"Not kept. {said}", 140)
    level = str(item.get("level") or "none")
    size = r.size_words(item.get("size_bytes"))
    rows = [("Reached", r.e(LEVEL_WORDS.get(level, level) + (f": {size}" if size and level != "none" else ""))),
            ("Why", r.e(reason))]
    urls = [str(u) for u in choice.get("urls") or ()]
    if urls:
        rows.append(("Asked", "<br>".join(r.token_html(u) for u in urls)))
    if level != "none" and len(urls) > 1 and choice.get("choice") in ("configured", "url"):
        rows.append(("Then", r.e(NOT_TRIED)))
    sent = choice.get("choice") == "upload"
    then = (way_forward(cause, (SEND_AGAIN[0].lower() + SEND_AGAIN[1:]).rstrip(".") if sent
                        else "retry")
            or (SEND_AGAIN if sent else NEXT_AFTER_FAILURE))
    return r.job_state_html("failed", lead, then=then, rows=rows,
                            keep=f"{job.get('job_id')}:{role}")


def choice_html(data: Mapping[str, Any], role: str, choices: Mapping[str, Any],
                allowed: bool) -> str:
    """The role's part of the next Get when it is not its configured source: the file picked
    in the import folder, a file sent from this computer (its name and size said once, by
    its control: `CHOSEN_SENT`), or a kept file to check, with a link back to the configured
    source."""
    choice = choices.get(role) or {}
    method = choice.get("method")
    if method == "server_file":
        words = f"Chosen for the next Get: {choice.get('intake_name')}, from the import folder."
    elif method == "upload":
        words = CHOSEN_SENT
    elif method == "adopted":
        words = (f"Chosen for the next Get: the kept file "
                 f"{str(choice.get('sha256') or '')[:r.SHORT_HEX]}, checked where it is.")
    else:
        return ""
    back = (' <button type="button" class="shep-link" data-act="configured">'
            "Use the configured source</button>" if allowed else "")
    return f'<p class="shep-ds-what shep-ds-choice">{r.e(words)}{back}</p>'


def details_html(data: Mapping[str, Any], role: Optional[str], choices: Mapping[str, Any],
                 allowed: bool) -> str:
    """**The selected role's details** (the region above Add a file): what it is, its
    configured source, the latest job's failure for it, its files and its part of the next
    Get; with no usable folder, what will show here."""
    if data.get("notice") or data.get("problem") or role not in SOURCE_ROLES:
        return f'<div class="shep-panel-bd"><p class="shep-empty">{DETAILS_NONE}</p></div>'
    return (f'<div class="shep-panel-bd shep-ds-bd"{r.keep_as(role)}>'
            f'<p class="shep-ds-what">{r.e(ROLE_WHAT[role])}</p>'
            + source_html(data, role, allowed)
            + failure_html(data, role)
            + files_table_html(data, role, choices, allowed)
            + choice_html(data, role, choices, allowed) + "</div>")


def size_note(role: str) -> str:
    """The size limit under the role's import-folder pick (T02.3; §4.2's decimal words), with
    what Add does: "Up to 1 GB. Copied, never moved, and checked as MONDO before it is
    kept." (`source_store.SIZE_LIMITS`: the one limit a download, a sent file and an
    import-folder copy hold alike)."""
    return (f"Up to {r.size_words(SIZE_LIMITS[role])}. Copied, never moved, and checked as "
            f"{ROLE_NAMES[role]} before it is kept.")


def intake_choices(data: Mapping[str, Any], role: str) -> List[Tuple[str, str]]:
    """The import folder's files of `role`'s kind, each by its name and size (one separator)."""
    listing = (data.get("intake") or {}).get(role) or {}
    entries = [(str(i["name"]), r.size_words(i.get("size_bytes")), i["name"])
               for i in listing.get("items") or [] if not i.get("problem")]
    return r.fit_options(entries)


def add_state(data: Mapping[str, Any], role: Optional[str], pick: Any,
              access: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """**Add a file › Import folder**: the pick's choices, Add (the gated-button rule), and
    the line under them: the size limit, then why Add is dimmed (D8's phrase, the import
    folder's phrase, or the need)."""
    allowed = bool(access.get("allowed"))
    choices = intake_choices(data, role) if role in SOURCE_ROLES and allowed else []
    values = [value for _label, value in choices]
    value = pick if pick in values else None
    listing = (data.get("intake") or {}).get(role) or {}
    why = ""
    if not allowed:
        why = r.phrase_line("d8", control=ADD_ID, lock=True)
    elif listing.get("notice"):
        why = r.phrase_line(listing["notice"], control=ADD_ID)
    elif listing.get("problem"):
        why = r.marked_line("error", _said(listing["problem"], data.get("roots") or []))
    elif not choices:
        why = r.marked_line("neutral", r.need_words(
            f"place a {ROLE_NAMES.get(role, 'source')} file in the import folder on the server first"))
    elif value is None:
        why = r.marked_line("neutral", CHOOSE_A_FILE)
    pick_update = {"choices": choices, "value": value, "interactive": bool(choices)}
    add_update = gated(ADD, allowed, interactive=value is not None)
    # The reason first, right under the control it dims (R-WHY), then the limit beside the pick.
    note = why + (f'<p class="shep-ds-sub2">{r.e(size_note(role))}</p>' if role in SOURCE_ROLES
                  else "")
    return pick_update, add_update, note


# ---------------------------------------------------------------------------
# Add a file › This computer: each role's control (`file_intake`), the file it holds
# ---------------------------------------------------------------------------
def send_id(role: str) -> str:
    """The element id of `role`'s "This computer" control's view (its Choose a file… is
    `choose_id`)."""
    return f"{SEND_ID}-{role}"


def choose_id(role: str) -> str:
    return f"{send_id(role)}-choose"


def send_then(role: str) -> str:
    """What follows the limit beside Choose a file… (§4.4: "Up to 1 GB. Checked as MONDO
    before it is kept.")."""
    return f"Checked as {ROLE_NAMES[role]} before it is kept."


def held_file(choices: Mapping[str, Any], role: str) -> Optional[Dict[str, Any]]:
    """The file sent from this computer that `role` holds as its part of the next Get (its
    upload id, and its name and size as the receiver gave them), or None."""
    choice = (choices or {}).get(role) or {}
    if choice.get("method") != "upload":
        return None
    return {key: choice.get(key) for key in ("upload_id", "name", "size_bytes")}


def send_view(role: str, held: Optional[Mapping[str, Any]] = None,
              refused: Optional[str] = None) -> str:
    """`role`'s control's view (`file_intake.view_html`, of the role's kind): its limit, the
    file it holds ("● mondo.obo sent, 53.4 MB.") and a refusal under it."""
    return file_intake.view_html(role, sent=held, refused=refused, then=send_then(role),
                                 choose=choose_id(role))


def origin_for(choices: Mapping[str, Any], role: Any, current: Any) -> str:
    """**Where Add a file shows its file from for `role`** as the role is chosen: this
    computer for a role holding a sent file, the import folder for one holding a pick (each
    file said where it was chosen), else where the reader left it."""
    method = ((choices or {}).get(role) or {}).get("method")
    if method == "upload":
        return FROM_UPLOAD
    if method == "server_file":
        return FROM_INTAKE
    return current if current in (FROM_INTAKE, FROM_UPLOAD) else FROM_INTAKE


def add_classes(role: Any, origin: Any) -> List[str]:
    """Add a file's classes: where it takes its file from, and the role shown, by which the
    page's style shows one way and one role's control (`PAGE_CSS`). A class, never
    ``visible``: Gradio 6.30 unmounts what ``visible`` hides, and a send's line, its Cancel
    sending and its request belong to the control that started it."""
    origin = origin if origin in (FROM_INTAKE, FROM_UPLOAD) else FROM_INTAKE
    return ["shep-ds-form", "shep-ds-src-add", f"shep-ds-from-{origin}",
            f"shep-ds-for-{role if role in SOURCE_ROLES else 'none'}"]


def send_why_html(role: Any, access: Mapping[str, Any]) -> str:
    """Beside `role`'s Choose a file… (its control's ``why``): D8's phrase while it is locked
    (R-WHY; the skill's §3, as beside Get and Change source…). Drawn under the controls (G4),
    it stood where the limit now stands, the limit beside the button (the fix stage's D8)."""
    if (access or {}).get("allowed") or role not in SOURCE_ROLES:
        return ""
    return r.phrase_line("d8", control=choose_id(role), lock=True)


def _let_go(before: Mapping[str, Any], after: Mapping[str, Any], *, remove: bool) -> List[Any]:
    """Each role's control's view (`SOURCE_ROLES` order) where the file it held is no longer
    the role's choice (`before` -> `after`): drawn without it, and with `remove` (another
    choice took its place; an operator's act) removed by its receiver; a file Get gave to
    its job is not removed, the job owns it. Unchanged elsewhere."""
    out: List[Any] = []
    for role in SOURCE_ROLES:
        held, kept = held_file(before, role), held_file(after, role)
        if held and (kept or {}).get("upload_id") != held.get("upload_id"):
            if remove:
                file_intake.discard(role, held)
            out.append(gr.update(value=send_view(role)))
        else:
            out.append(gr.update())
    return out


# ---------------------------------------------------------------------------
# Change source…: the role's addresses, checked as typed, saved through the one writer
# ---------------------------------------------------------------------------
def url_lines(text: Any) -> List[str]:
    """The form's addresses: one a line, blank lines left out, each stripped."""
    return [line.strip() for line in str(text or "").splitlines() if line.strip()]


def urls_check_html(text: Any) -> str:
    """**Under the field: its format, then the words the save's own rule gives**
    (`kg_sources.check_source_url`, each line; the count's limit): each refused line named by
    its number and why; empty, which addresses then apply. The format is said here at all
    times (visible text, never a bubble: the skill's §7)."""
    head = f'<p class="shep-ds-sub2">{r.e(URLS_FORMAT)}</p>'
    lines = url_lines(text)
    if not lines:
        return head + r.marked_line("neutral", "Empty: the addresses set outside Datasets apply, "
                                               "else the built-in ones.")
    said = []
    if len(lines) > MAX_URLS_PER_ROLE:
        said.append(r.marked_line("error", f"At most {MAX_URLS_PER_ROLE} addresses. "
                                           f"{len(lines)} are given."))
    for number, line in enumerate(lines, start=1):
        try:
            check_source_url(line)
        except ValueError as exc:
            said.append(r.marked_line("error", _sentences(f"Line {number} is refused: {exc}")))
    return head + "".join(said)


def form_text(data: Mapping[str, Any], role: str, drafts: Mapping[str, str]) -> str:
    """The text the form shows for `role`: its kept draft, else the addresses in effect."""
    if role in (drafts or {}):
        return drafts[role]
    found = (data.get("sources") or {}).get(role) or {}
    return "\n".join(str(u) for u in found.get("urls") or ())


def form_head_html(role: Optional[str]) -> str:
    name = ROLE_NAMES.get(role or "", "")
    return (f'<div class="shep-panel-hd"><h2>{FORM_TITLE}</h2><span class="shep-panel-right">'
            f"for {r.e(name)}</span></div>")


def _unsaved(data: Mapping[str, Any], role: str, text: Any) -> bool:
    found = (data.get("sources") or {}).get(role) or {}
    return url_lines(text) != [str(u) for u in found.get("urls") or ()]


def save_note_html(data: Mapping[str, Any], role: Optional[str], text: Any,
                   said: Optional[Mapping[str, Any]] = None) -> str:
    """Beside Save: what the last Save was answered, else "○ Not saved yet." while the text
    differs from the addresses in effect."""
    if said and said.get("words"):
        return r.marked_line(said.get("kind") or "error", said["words"])
    if role in SOURCE_ROLES and _unsaved(data, role, text):
        return r.marked_line("neutral", "Not saved yet.")
    return ""


# ---------------------------------------------------------------------------
# The view's components and handlers
# ---------------------------------------------------------------------------
class SourcesHost(NamedTuple):
    """What the Datasets page gives the view: D8's answer for the session (`gr.State`), the
    view switch (its value says whether this view is shown), and the keyword arguments of
    the page's one selection group."""

    access: Any
    view: Any
    selection: Dict[str, Any]


class SourcesView(NamedTuple):
    """The view as the Datasets page shows it: its list panel, its details panel and its
    source form (the page switches them), whether the form is open (`gr.State`), and the
    event that draws it from a fresh read (`refresh`: keyword arguments for ``.then``)."""

    main: Any
    side: Any
    form: Any
    form_open: Any
    refresh: Dict[str, Any]
    seen: Any
    handoff: Any


def selected_role(data: Mapping[str, Any], current: Any) -> str:
    """The role shown: the one chosen, else the first a failure of the latest job names,
    else the first with no ready file, else the first."""
    if current in SOURCE_ROLES:
        return current
    failed = [i["role"] for i in _items(data.get("job"))
              if (_reached(data.get("job"), i["role"]) or {}).get("reason")]
    if failed:
        return failed[0]
    return next((role for role in SOURCE_ROLES if not _ready(data, role)), SOURCE_ROLES[0])


def signature(job: Optional[Mapping[str, Any]], slot: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """What the poll compares tick to tick: who holds the data slot, and the latest sources
    job's id, status and progress (stage, role, bytes, each item's level and reason)."""
    progress = _progress(job)
    items = progress.get("items") or {}
    return {"busy": slot is not None,
            "slot": [slot.get("kind"), slot.get("job_id"), slot.get("status")] if slot else None,
            "job": ([job.get("job_id"), job.get("status"), progress.get("stage"),
                     progress.get("role"), progress.get("done"), progress.get("total"),
                     sorted([k, (v or {}).get("level"), (v or {}).get("reason")]
                            for k, v in items.items() if isinstance(v, Mapping))]
                    if job else None)}


#: Row clicks select a role; a tick changes the Get column (`select`); Enter or Space on a
#: focused row selects it.
_TABLE_JS = r"""
element.addEventListener('click', function (e) {
  var t = e.target;
  if (t.closest && t.closest('input, button, a, summary, details')) { return; }
  var row = t.closest ? t.closest('tr[data-key]') : null;
  if (row) { trigger('click', {key: row.getAttribute('data-key')}); }
});
element.addEventListener('change', function (e) {
  var box = e.target;
  if (box && box.matches && box.matches('input[data-tick]')) {
    trigger('select', {tick: box.getAttribute('data-tick'), on: !!box.checked});
  }
});
element.addEventListener('keydown', function (e) {
  var row = e.target.closest ? e.target.closest('tr[data-key]') : null;
  if (row && e.target === row && (e.key === 'Enter' || e.key === ' ')) {
    e.preventDefault(); trigger('click', {key: row.getAttribute('data-key')});
  }
});
"""
#: A details button (Change source…, Check, Use the configured source) becomes the
#: details' click event, naming its act and, for Check, the file's digest.
_DETAILS_JS = r"""
element.addEventListener('click', function (e) {
  var b = e.target.closest ? e.target.closest('button[data-act]') : null;
  if (b && !b.disabled) {
    trigger('click', {act: b.getAttribute('data-act'), sha: b.getAttribute('data-sha') || null});
  }
});
"""


def _event_data(evt: Any) -> Dict[str, Any]:
    raw = getattr(evt, "_data", None)
    return dict(raw) if isinstance(raw, Mapping) else {}


def draw(data: Mapping[str, Any], role: Any, override: Mapping[str, bool],
         choices: Mapping[str, Any], access: Mapping[str, Any],
         said: Optional[Mapping[str, Any]], pick: Any = None, origin: Any = None) -> List[Any]:
    """Every component a redraw writes, in `DRAWN`'s order, from the data read: the list,
    Get, Cancel download, the footer's line, the details, Add a file (shown with a usable
    folder; `origin`, where it takes its file from, and the role shown, by its classes,
    `add_classes`), From, the import folder's pick, Add, its line, each role's Choose a
    file… (the gated-button rule) and the phrase beside it (`send_why_html`), and what the
    primary does (`plan`). A send uses no data slot: nothing here waits for one, and no control's view
    is written (`send_view`: only where the file a role holds changes)."""
    allowed = bool(access.get("allowed"))
    drawn = plan(data, override or {}, choices or {}, access or {})
    usable = not data.get("notice") and not data.get("problem")
    origin = origin if origin in (FROM_INTAKE, FROM_UPLOAD) else FROM_INTAKE
    pick_update, add_update, add_note = add_state(data, role, pick, access or {})
    cancel = {"visible": bool(drawn.get("job_id")), **gated(CANCEL_DOWNLOAD, allowed,
                                                             interactive=drawn["cancel"])}
    chooses = [gr.update(**gated(file_intake.CHOOSE, allowed)) for _role in SOURCE_ROLES]
    whys = [send_why_html(each, access or {}) for each in SOURCE_ROLES]
    return [
        roles_table_html(data, role, drawn["ticks"], choices or {}, ticks_on=drawn["ticks_on"]),
        gr.update(**gated(drawn["label"], allowed, interactive=drawn["interactive"])),
        gr.update(**cancel),
        foot_note_html(drawn, data, said),
        details_html(data, role, choices or {}, allowed),
        gr.update(visible=usable, elem_classes=add_classes(role, origin)),
        gr.update(value=origin),
        gr.update(**pick_update),
        gr.update(**add_update),
        add_note,
        *chooses,
        *whys,
        drawn,
    ]


#: How many components `draw` writes.
DRAWN = 11 + 2 * len(SOURCE_ROLES)


def _on_tick(data: Mapping[str, Any], override: Mapping[str, bool], choices: Mapping[str, Any],
             access: Mapping[str, Any], drawn: Mapping[str, Any], evt: gr.EventData,
             request: gr.Request) -> List[Any]:
    """**A tick in the Get column** (D8 first: the ticks are an operator's batch): the
    column's override, then Get and its line drawn again; the list only where the ticks it
    shows now differ from what the reader's click left drawn (a Retry giving way to Get)."""
    decision = operator_access(request)
    got = _event_data(evt)
    role, on = got.get("tick"), bool(got.get("on"))
    if not decision.allowed or role not in SOURCE_ROLES:
        return [gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()]
    override = {**(override or {}), role: on}
    after = plan(data, override, choices or {}, access or {})
    clicked = {**((drawn or {}).get("ticks") or {}), role: on}
    allowed = bool((access or {}).get("allowed"))
    table = (gr.update() if after["ticks"] == clicked else
             roles_table_html(data, None, after["ticks"], choices or {}, ticks_on=after["ticks_on"]))
    return [override, table, gr.update(**gated(after["label"], allowed,
                                               interactive=after["interactive"])),
            foot_note_html(after, data, None), after, None]


def _on_details_act(view: Any, data: Mapping[str, Any], role: Any,
                    override: Mapping[str, bool], choices: Mapping[str, Any],
                    access: Mapping[str, Any], drafts: Mapping[str, str], origin: Any,
                    evt: gr.EventData, request: gr.Request) -> List[Any]:
    """**A button in the details** (D8 first): **Change source…** opens the source form in
    the details' place, with the role's draft or the addresses in effect; **Check** makes
    re-checking that kept file (by its digest) this role's part of the next Get and ticks
    it; **Use the configured source** takes that back. Starts nothing. A file sent from this
    computer that either replaces is removed, and its control says it no longer holds it
    (`_let_go`). **Change source… opens the form only while this view is shown** (`view`, as
    the click asked: in the selection group, after a view chosen before it): pressed on the
    details still drawn while another view's switch waited, it showed Sources' form in that
    view (the fix stage's F2)."""
    decision = operator_access(request)
    got = _event_data(evt)
    act = got.get("act")
    none = [gr.update()] * (2 + 5 + DRAWN + 1 + len(SOURCE_ROLES))
    if not decision.allowed or role not in SOURCE_ROLES:
        return none
    before = dict(choices or {})
    choices, override = dict(choices or {}), dict(override or {})
    form = [gr.update(), gr.update(), gr.update(), gr.update(), gr.update()]
    if act == "change" and view != VIEW:
        return none
    if act == "change":
        text = form_text(data, role, drafts or {})
        form = [True, gr.update(visible=False), gr.update(visible=True), form_head_html(role),
                gr.update(value=text)]
        return [choices, override, *form, *[gr.update()] * DRAWN,
                urls_check_html(text), *[gr.update()] * len(SOURCE_ROLES)]
    if act == "check":
        sha = got.get("sha")
        files = {f.get("sha256") for f in role_files(data, role)
                 if not f.get("buildable") and not f.get("problem")}
        if sha not in files:
            return none
        choices[role] = {"method": "adopted", "sha256": sha}
        override[role] = True
    elif act == "configured":
        choices.pop(role, None)
    else:
        return none
    return [choices, override, *form, *draw(data, role, override, choices, access, None, None,
                                            origin), gr.update(),
            *_let_go(before, choices, remove=True)]


def _on_pick(data: Mapping[str, Any], role: Any, pick: Any, access: Mapping[str, Any]) -> List[Any]:
    """A file picked in the import folder: Add and its line follow it (reads nothing)."""
    _pick, add_update, note = add_state(data, role, pick, access or {})
    return [gr.update(**add_update), note]


def _on_add(data: Mapping[str, Any], role: Any, pick: Any, override: Mapping[str, bool],
            choices: Mapping[str, Any], access: Mapping[str, Any],
            request: gr.Request) -> List[Any]:
    """**Add** (D8 first): the picked import-folder file becomes this role's part of the next
    Get, ticked; nothing starts (§5.6.1 item 2). Only a file the listing offers is taken. A
    file sent from this computer it replaces is removed (`_let_go`)."""
    decision = operator_access(request)
    offered = [value for _label, value in intake_choices(data, role)] if role in SOURCE_ROLES else []
    if not decision.allowed or pick not in offered:
        return [gr.update(), gr.update(), *[gr.update()] * DRAWN,
                *[gr.update()] * len(SOURCE_ROLES)]
    before = dict(choices or {})
    choices = {**(choices or {}), role: {"method": "server_file", "intake_name": pick}}
    override = {**(override or {}), role: True}
    return [choices, override, *draw(data, role, override, choices, access, None, pick,
                                     FROM_INTAKE), *_let_go(before, choices, remove=True)]


def _on_sent(kind: str, data: Mapping[str, Any], role: Any, override: Mapping[str, bool],
             choices: Mapping[str, Any], access: Mapping[str, Any], pick: Any, origin: Any,
             evt: gr.EventData, request: gr.Request) -> List[Any]:
    """**A file sent from this computer for the role `kind`** (its control's answer, the
    receiver's upload id; one listener a role, so a send that ends while another role is
    shown is still its own role's): D8 on this request, then the answer taken by the step
    Evaluation data's case file shares (`file_intake.take_sent`: the id resolved by the
    receiver for this role's kind, so a forged id or one of another kind is refused in the
    receiver's words, and the name and size drawn are the server's). Taken, the file becomes
    the role's part of the next Get, ticked, exactly as an import-folder pick does
    (§5.6.1 item 2), and replaces the file the role held, which is removed; refused, the
    receiver's words under the control, and the role holds no sent file. Refused by D8, the
    file the role holds stays, said above the refusal. Starts nothing."""
    decision = operator_access(request)
    choices = dict(choices or {})
    held = held_file(choices, kind) if kind in SOURCE_ROLES else None
    nothing = [gr.update(), gr.update(), *[gr.update()] * DRAWN]
    if kind not in SOURCE_ROLES:
        return [*nothing, gr.update()]
    if not decision.allowed:
        return [*nothing, gr.update(value=send_view(kind, held, decision.refusal))]
    taken = file_intake.take_sent(kind, held, evt)
    if taken is None:
        return [*nothing, gr.update()]
    override = dict(override or {})
    if taken.held:
        choices[kind] = {"method": "upload", **taken.held}
        override[kind] = True
    elif held:
        choices.pop(kind, None)
    shown = FROM_UPLOAD if role == kind else origin
    return [choices, override,
            *draw(data or {}, role, override, choices, access or {}, None, pick, shown),
            gr.update(value=send_view(kind, taken.held, taken.refused))]


def _on_from(role: Any, origin: Any) -> Any:
    """**From** chosen (Import folder or This computer): Add a file shows that way for the
    role shown (`add_classes`; reads nothing, acts on nothing)."""
    return gr.update(elem_classes=add_classes(role, origin))


def _request_items(drawn: Mapping[str, Any]) -> List[source_acquisition.RequestItem]:
    """The drawn batch as the service takes it: exactly the items the screen showed."""
    out = []
    for item in drawn.get("items") or []:
        method = item.get("method")
        out.append(source_acquisition.RequestItem(
            role=item["role"], method=method,
            url=item.get("url") if method == "url" else None,
            intake_name=item.get("intake_name") if method == "server_file" else None,
            upload_id=item.get("upload_id") if method == "upload" else None,
            sha256=item.get("sha256") if method == "adopted" else None))
    return out


def _after_the_choices() -> None:
    """**Get's first step**, in the Datasets selection group: it starts only once every choice
    asked before it has been drawn (a tick, Check, Add, a role chosen: each a writer in that
    group, `datasets_page.SELECTION`), so the batch Get then reads (`drawn`) is the one the
    reader made. Get itself runs in the acts' group, apart from the selection's: alone it read
    the batch drawn before a tick or a Check still waiting there, and started that one (A18:
    Get right after a source change). Reads and writes nothing."""
    return None


def _on_get(drawn: Mapping[str, Any], data: Mapping[str, Any], request: gr.Request) -> List[Any]:
    """**Get N files** or **Retry** (D8 first): the batch the screen drew, as drawn
    (`plan`): `source_acquisition.start` with exactly its items (a file sent from this
    computer by its upload id), or `retry` of exactly the failed job it named. Started, what
    it gave its job (``spent``: the items submitted, for `_spend`; a Retry submits none of
    the reader's choices); refused, nothing spent, and the service's words stay beside Get
    until the next act. **It writes none of the selection's states**: it runs in the acts'
    group while the selection group goes on drawing (a tick, a Check, a file's answer), and
    its own copy of them, read as it started, wrote back over a choice drawn while the
    service started the job (the fix stage's F3)."""
    decision = operator_access(request)
    if not decision.allowed:
        return [None, {"kind": "error", "words": decision.refusal}]
    drawn = drawn or {}
    if drawn.get("act") == "retry" and drawn.get("retry_id"):
        result = source_acquisition.retry(drawn["retry_id"])
        spent: List[Dict[str, Any]] = []
    elif drawn.get("act") == "get" and drawn.get("items"):
        result = source_acquisition.start(_request_items(drawn))
        spent = [dict(i) for i in drawn["items"]]
    else:
        return [None, None]
    roots = (data or {}).get("roots") or []
    if not result.get("success"):
        return [None, {"kind": "error",
                       "words": _said(result.get("error") or "Nothing was started.", roots)}]
    again = result.get("not_retried") or {}
    said = ({"kind": "neutral", "words": "Not retried: " + ", ".join(
        f"{ROLE_NAMES.get(role, role)} was sent from this computer, so send the file again"
        for role in sorted(again)) + "."} if again else None)
    return [spent, said]


def _spend(spent: Any, override: Mapping[str, bool], choices: Mapping[str, Any]) -> List[Any]:
    """**The batch Get started, spent from the selection as it is now** (in the Datasets
    selection group, after Get's step: `_on_get`'s ``spent``): each submitted role's tick
    and its choice go, where they still are what was submitted; a choice drawn while the
    service started the job (a tick, a Check, an Add, a file's answer) stays the reader's. A
    sent file Get gave its job is no longer its role's (its control says so, `_let_go`), and
    is not removed: the job owns it. Nothing started: nothing changes."""
    keep = [gr.update()] * len(SOURCE_ROLES)
    if not isinstance(spent, list):
        return [gr.update(), gr.update(), *keep, None]
    before = dict(choices or {})
    override, choices = dict(override or {}), dict(choices or {})
    for item in spent:
        role = item.get("role")
        submitted = {k: v for k, v in item.items() if k != "role"}
        if override.get(role) is not False:
            override.pop(role, None)
        if choices.get(role) == submitted:
            choices.pop(role)
    return [override, choices, *_let_go(before, choices, remove=False), None]


def _cancelling(drawn: Mapping[str, Any]) -> Any:
    """Cancel pressed: dimmed at once while the stop runs (reads nothing)."""
    return gr.update(interactive=False)


def _on_cancel(drawn: Mapping[str, Any], data: Mapping[str, Any], request: gr.Request) -> Any:
    """**Cancel download** (D8 first): exactly the job the screen drew (`drawn["job_id"]`,
    A08), never "whatever runs now" (`TrainingManager.cancel_job`, which waits for its
    end); refused, the runner's words beside Get."""
    decision = operator_access(request)
    if not decision.allowed:
        return {"kind": "error", "words": decision.refusal}
    job_id = (drawn or {}).get("job_id")
    if not job_id:
        return None
    result = training_manager.cancel_job(job_id)
    if result.get("success"):
        return None
    return {"kind": "error", "words": _said(result.get("error") or "Nothing was cancelled.",
                                            (data or {}).get("roots") or [])}


def _on_urls_input(data: Mapping[str, Any], role: Any, text: Any) -> List[Any]:
    """The addresses typed: the save's own rule's words under the field, and whether the
    text is saved (reads nothing)."""
    return [urls_check_html(text), save_note_html(data, role, text)]


def _on_save_source(data: Mapping[str, Any], role: Any, text: Any, drafts: Mapping[str, str],
                    request: gr.Request) -> List[Any]:
    """**Save** in Change source… (D8 first): the role's addresses through the one settings
    writer (`data_locations.save_source_urls`; an empty list removes them, so the next
    layer's apply); the other roles' drafts are kept (A03). Saved, the form says so; refused,
    the writer's words."""
    decision = operator_access(request)
    if not decision.allowed:
        return [gr.update(), r.marked_line("error", decision.refusal), gr.update()]
    if role not in SOURCE_ROLES:
        return [gr.update(), gr.update(), gr.update()]
    outcome = locations.save_source_urls(role, url_lines(text))
    drafts = dict(drafts or {})
    if not outcome.save.saved:
        refusal = next(iter((outcome.save.refusals or {}).values()), None)
        words = _said(refusal or outcome.save.message or "Nothing was saved.", data.get("roots") or [])
        drafts[role] = str(text or "")
        return [drafts, r.marked_line("error", words), gr.update()]
    drafts.pop(role, None)
    stamp = datetime.now(timezone.utc).strftime("%H:%M UTC")
    # What the next Get takes now, judged by its own destination rule with no lookup (BACKLOG
    # 83): Save stores the addresses whatever it finds, and says what will not be fetched.
    found = locations.source_settings_view().get(role)
    return [drafts, save_outcome_html(stamp, found._asdict() if found else {}),
            {"at": time.monotonic_ns()}]


def save_outcome_html(stamp: str, found: Mapping[str, Any]) -> str:
    """**What Save says after a save** (beside Save and Close, or under them): "Saved at …"
    and that the next Get takes the addresses, checking a name's address when it fetches it
    (`NAMES_WHEN_FETCHED`: Save judges no name, which needs a lookup); then, where the
    download's destination rule will refuse an address it judges now, the warning the
    role's row says too (`unfetched_html`: BACKLOG 83). `found`: the role's addresses as the
    next Get takes them (`data_locations.SourceSetting`, as a mapping)."""
    tail = f", {NAMES_WHEN_FETCHED}" if found.get("by_name") else ""
    saved = r.marked_line("ok", f"Saved at {stamp}. The next Get takes them{tail}.")
    warning = unfetched_html(found.get("unfetched") or ())
    # The page's foot note of more than one part, a line each (as beside Get, `foot_note_html`);
    # where it stands is the shared layout's, never a class set here by a guess at its length:
    # beside Save and Close while it is one line, else a line of its own under them (the
    # note's ``shep-beside``, `create_sources_view`).
    return "".join(f'<div class="shep-ds-ftline">{part}</div>' for part in (saved, warning)
                   if part)


#: The hidden component the page's tick hands a change of the Sources view over through
#: (`data_job_poll`), whose ``.change`` runs the view's redraw: not a ``gr.State``, because the
#: answer to a ``queue=False`` request dispatches a component's ``.change``, never a State's
#: (`training_console.CHANGED_ID`). As a State (G1, 7e703f6) the tick's hand-off never ran
#: the redraw: a download started from another tab was not drawn until the reader acted.
HANDOFF_ID = "shep-ds-src-handoff"


def data_job_poll(kinds: Mapping[str, str]) -> Callable[..., List[Any]]:
    """**The shell's fast tick for the Datasets page's data jobs**, one listener for every
    view that draws one (`kinds`: a view of the page -> the job kind it draws; Sources'
    downloads, Workspaces' builds): for the view shown, who holds the data slot (memory
    only), and while a job holds it or held it at the last tick, that view's latest job
    (`last_job`); a change from what the last tick saw (`signature`) is handed to that
    view's one redraw in the Datasets selection group. Takes each view's last sight (`seen`,
    in `kinds`' order) and writes each view's sight and hand-off; nothing for a view not
    shown or another page. One request a tick, however many views poll (each listener a
    tick is a request on every page)."""
    views = list(kinds)

    def _poll(location: Any, shown: Any, *seens: Any) -> List[Any]:
        out: List[Any] = [gr.update()] * (2 * len(views))
        if location != PAGE or shown not in kinds:
            return out
        at = views.index(shown)
        seen = seens[at] or {}
        slot = data_slot()
        if slot is None and not seen.get("busy"):
            return out
        now = signature(training_manager.last_job(kinds[shown]), slot)
        if now == {k: seen.get(k) for k in now}:
            return out
        out[2 * at:2 * at + 2] = [now, {"at": time.monotonic_ns()}]
        return out
    return _poll


class AddGroup(NamedTuple):
    """**Add a file** as the view wires it: its box, **From**, the import folder's pick, Add
    and its line, and each role's "This computer" control (`file_intake.FileIntake`, by
    role, with its reason's place beside Choose a file…)."""

    box: Any
    origin: Any
    pick: Any
    add: Any
    note: Any
    sends: Dict[str, Any]


def _add_group() -> AddGroup:
    """**Add a file**, in the details under the files, from one of two places (**From**,
    §4.4): **Import folder** (a pick, then Add) or **This computer** (`file_intake`: Choose a
    file…, its limit beside it, the sending state S9 and the file sent). One "This computer"
    control a role, of that role's kind (`file_intake.create_file_intake`): the page's style
    shows the selected role's alone (`add_classes`), and hides the others by a class, so a
    send goes on, drawn, while another role is shown, and its answer is its own role's
    (`_on_sent`). Either way's file becomes the role's choice for the next Get (§5.6.1
    item 2)."""
    with gr.Column(elem_classes=add_classes(None, FROM_INTAKE), elem_id="shep-ds-src-addbox",
                   visible=False) as box:
        plain_html(f'<h3 class="shep-ds-vt shep-ds-gt shep-ds-src-gt">{ADD_TITLE}</h3>',
                   elem_id="shep-ds-src-add-title")
        origin = gr.Radio(choices=FROM_CHOICES, value=FROM_INTAKE, label=FROM_LABEL,
                          elem_id=FROM_ID, elem_classes=["shep-seg", "shep-seg-whole"])
        # One bar: the pick and Add as one group (never apart), and the bar's note under it
        # (the skill's §2): why Add is dimmed, then the limit.
        with gr.Row(elem_classes=["shep-bar", "shep-ds-addbar"]):
            with gr.Row(elem_classes=["shep-grp", "shep-grp-grow", "shep-ds-addgrp"]):
                pick = gr.Dropdown(label=INTAKE_LABEL, choices=[], value=None, interactive=False,
                                   elem_id=INTAKE_ID, elem_classes=["shep-ds-pick"])
                add = gr.Button(ADD, variant="secondary", interactive=False, elem_id=ADD_ID,
                                scale=0)
            note = plain_html("", elem_id="shep-ds-src-add-note", elem_classes=["shep-bar-note"])
        sends = {}
        for role in SOURCE_ROLES:
            with gr.Column(elem_classes=["shep-ds-src-send", f"shep-ds-send-{role}"]):
                sends[role] = file_intake.create_file_intake(role, elem_id=send_id(role),
                                                             then=send_then(role))
    return AddGroup(box=box, origin=origin, pick=pick, add=add, note=note, sends=sends)


def create_sources_view(ctx: Any, host: SourcesHost) -> SourcesView:
    """Build Datasets › Sources inside the Datasets page's row (`host`: the page's states),
    wire its events, and return what the page switches and draws (`SourcesView`)."""
    ctx.help.topics(TOPIC_HELP)
    data_state = gr.State({})
    role_state = gr.State(None)
    override = gr.State({})
    choices = gr.State({})
    said = gr.State(None)
    drawn = gr.State({})
    seen = gr.State(None)
    drafts = gr.State({})
    form_open = gr.State(False)
    saved = gr.State(None)
    # What Get gave its job, for the step that spends it from the selection (`_spend`).
    spent = gr.State(None)

    with gr.Column(visible=False, elem_classes=["shep-panel", "shep-sized", "shep-ds-main",
                                                "shep-ds-short"],
                   elem_id="shep-ds-src-main") as main:
        # The tick's hand-off (`HANDOFF_ID`): a hidden component, never drawn.
        handoff = gr.JSON(value=None, visible=False, elem_id=HANDOFF_ID)
        plain_html(header_html(), elem_id="shep-ds-src-header")
        with gr.Column(elem_classes=["shep-ds-scroll"], elem_id="shep-ds-src-body"):
            table = plain_html("", elem_id="shep-ds-src-table", js_on_load=_TABLE_JS)
        with gr.Row(elem_classes=["shep-panel-ft"]):
            get = gr.Button(GET, variant="primary", interactive=False, elem_id=GET_ID, scale=0)
            cancel = gr.Button(CANCEL_DOWNLOAD, variant="secondary", visible=False,
                               elem_id=CANCEL_ID, scale=0)
            note = plain_html("", elem_id="shep-ds-src-note", elem_classes=["shep-ds-ftnote"])
    with gr.Column(visible=False, elem_classes=["shep-panel", "shep-sized", "shep-ds-details-panel"],
                   elem_id="shep-ds-src-side") as side:
        plain_html(f'<div class="shep-panel-hd"><h2>{DETAILS_TITLE}</h2></div>',
                   elem_id="shep-ds-src-side-hd")
        with gr.Column(elem_classes=["shep-ds-scroll", "shep-ds-src-bd"], elem_id="shep-ds-src-side-body"):
            details = plain_html(details_html({}, None, {}, False), elem_id="shep-ds-src-details",
                                 js_on_load=_DETAILS_JS)
            adding = _add_group()
            add_box, pick, add, add_note = adding.box, adding.pick, adding.add, adding.note
    with gr.Column(visible=False, elem_classes=["shep-panel", "shep-sized", "shep-ds-details-panel"],
                   elem_id="shep-ds-src-form") as form:
        form_head = plain_html(form_head_html(None), elem_id="shep-ds-src-form-hd")
        with gr.Column(elem_classes=["shep-ds-scroll", "shep-ds-form"], elem_id="shep-ds-src-fields"):
            urls = gr.Textbox(label=URLS_LABEL, lines=MAX_URLS_PER_ROLE, max_lines=MAX_URLS_PER_ROLE,
                              elem_id=URLS_ID, elem_classes=["shep-w-path"])
            urls_note = plain_html("", elem_id="shep-ds-src-urls-note")
        # What Save was answered stands beside Save and Close only while it is one line, else
        # on a line of its own under them, from the foot's edge (the shared ``shep-beside``
        # row: the layout pass measures it; a warning of BACKLOG 83 is more than a line).
        with gr.Row(elem_classes=["shep-panel-ft", "shep-beside-row"]):
            save = gr.Button(SAVE, variant="secondary", elem_id=SAVE_ID, scale=0)
            close = gr.Button(CLOSE, variant="secondary", elem_id="shep-ds-src-close", scale=0)
            save_note = plain_html("", elem_id="shep-ds-src-save-note",
                                   elem_classes=["shep-beside"])

    origin = adding.origin
    chooses = [adding.sends[role].choose for role in SOURCE_ROLES]
    whys = [adding.sends[role].why for role in SOURCE_ROLES]
    send_views = [adding.sends[role].view for role in SOURCE_ROLES]
    drawn_outputs = [table, get, cancel, note, details, add_box, origin, pick, add, add_note,
                     *chooses, *whys, drawn]
    assert len(drawn_outputs) == DRAWN

    def _redraw(view, role, override_, choices_, access, said_, pick_, origin_=None):
        """The view drawn from a fresh read (an opening, a switch to it, a poll's hand-off,
        the read after an act), in the Datasets selection group; nothing while another view
        is shown. A role the view chooses itself shows Add a file where its choice was made
        (`origin_for`)."""
        if view != VIEW:
            return [gr.update()] * (3 + DRAWN)
        data = read_sources(operator=bool((access or {}).get("allowed")))
        shown = selected_role(data, role)
        origin_ = origin_ if shown == role else origin_for(choices_, shown, origin_)
        return [data, shown, data["seen"],
                *draw(data, shown, override_, choices_, access or {}, said_, pick_, origin_)]

    redraw = {"fn": _redraw,
              "inputs": [host.view, role_state, override, choices, host.access, said, pick,
                         origin],
              "outputs": [data_state, role_state, seen, *drawn_outputs],
              "show_progress": "hidden", **host.selection}

    def _on_row(data, role, override_, choices_, access, said_, opened, text, drafts_, origin_,
                evt: gr.EventData):
        """A role chosen in the list: its details, Add a file where that role's choice was
        made (`origin_for`; its own "This computer" control, a send of another role going on
        apart), and, with the source form open, the form for that role (the draft left kept,
        the role's own draft or addresses shown, A03)."""
        key = _event_data(evt).get("key")
        if key not in SOURCE_ROLES or not data:
            return [gr.update()] * (1 + DRAWN + 4)
        drafts_ = dict(drafts_ or {})
        form_updates = [gr.update(), gr.update(), gr.update(), gr.update()]
        if opened and role in SOURCE_ROLES and key != role:
            if _unsaved(data, role, text):
                drafts_[role] = str(text or "")
            shown = form_text(data, key, drafts_)
            form_updates = [drafts_, form_head_html(key), gr.update(value=shown),
                            urls_check_html(shown)]
        origin_ = origin_ if key == role else origin_for(choices_, key, origin_)
        return [key, *draw(data, key, override_, choices_, access or {}, said_, None, origin_),
                *form_updates]

    table.click(_on_row, inputs=[data_state, role_state, override, choices, host.access, said,
                                 form_open, urls, drafts, origin],
                outputs=[role_state, *drawn_outputs, drafts, form_head, urls, urls_note],
                show_progress="hidden", trigger_mode="multiple", **host.selection) \
        .then(lambda data, role, text: save_note_html(data, role, text),
              inputs=[data_state, role_state, urls], outputs=[save_note], show_progress="hidden")
    table.select(_on_tick, inputs=[data_state, override, choices, host.access, drawn],
                 outputs=[override, table, get, note, drawn, said], show_progress="hidden",
                 trigger_mode="multiple", **host.selection)
    details.click(_on_details_act, inputs=[host.view, data_state, role_state, override, choices,
                                           host.access, drafts, origin],
                  outputs=[choices, override, form_open, side, form, form_head, urls,
                           *drawn_outputs, urls_note, *send_views],
                  show_progress="hidden", trigger_mode="multiple", **host.selection) \
        .then(lambda data, role, text: save_note_html(data, role, text),
              inputs=[data_state, role_state, urls], outputs=[save_note], show_progress="hidden")
    picked(pick)(_on_pick, inputs=[data_state, role_state, pick, host.access],
                 outputs=[add, add_note], show_progress="hidden")
    add.click(_on_add, inputs=[data_state, role_state, pick, override, choices, host.access],
              outputs=[choices, override, *drawn_outputs, *send_views], show_progress="hidden",
              **host.selection).then(**ctx.chip_refresh)
    # From: the way Add a file shows, for the role shown (a class: nothing unmounted).
    origin.input(_on_from, inputs=[role_state, origin], outputs=[add_box], show_progress="hidden",
                 trigger_mode="always_last", **host.selection)
    # Each role's control's answer (its click, `file_intake`): that role's, in the selection
    # group, so a Get pressed after it starts the batch it made (A18).
    for role in SOURCE_ROLES:
        kind = gr.State(role)
        adding.sends[role].view.click(
            _on_sent, inputs=[kind, data_state, role_state, override, choices, host.access, pick,
                              origin],
            outputs=[choices, override, *drawn_outputs, adding.sends[role].view],
            show_progress="hidden", trigger_mode="multiple", **host.selection) \
            .then(**ctx.chip_refresh)
    # Get waits in the selection group for the choices asked before it (`_after_the_choices`),
    # then runs with the other acts, one at a time.
    # Get's own step writes only what it gave its job (`spent`) and its words; the batch is then
    # spent from the selection as it is by then, in the selection group (`_spend`).
    # Get's and Cancel's own steps write States only: their progress is drawn on no component
    # (``show_progress_on=[]``, the shell's page contract); the job line shows the job.
    get.click(_after_the_choices, show_progress="hidden", **host.selection) \
        .then(_on_get, inputs=[drawn, data_state], outputs=[spent, said],
              show_progress="minimal", show_progress_on=[], concurrency_id=ACT_CONCURRENCY,
              concurrency_limit=1) \
        .then(_spend, inputs=[spent, override, choices],
              outputs=[override, choices, *send_views, spent], show_progress="hidden",
              **host.selection) \
        .then(**redraw).then(**ctx.chip_refresh)
    cancel.click(_cancelling, inputs=[drawn], outputs=[cancel], show_progress="hidden",
                 queue=False) \
        .then(_on_cancel, inputs=[drawn, data_state], outputs=[said], show_progress="minimal",
              show_progress_on=[], concurrency_id=ACT_CONCURRENCY, concurrency_limit=1) \
        .then(**redraw).then(**ctx.chip_refresh)
    urls.input(_on_urls_input, inputs=[data_state, role_state, urls],
               outputs=[urls_note, save_note], show_progress="hidden", trigger_mode="always_last")
    save.click(_on_save_source, inputs=[data_state, role_state, urls, drafts],
               outputs=[drafts, save_note, saved], **progress_on(save_note)) \
        .then(**ctx.chip_refresh)

    def _after_save(view, role, override_, choices_, access, said_, pick_, origin_, done):
        """The read after a Save, so the details and the form's 'not saved' say what is in
        effect now."""
        if not done:
            return [gr.update()] * (3 + DRAWN)
        return _redraw(view, role, override_, choices_, access, said_, pick_, origin_)

    saved.change(_after_save, inputs=[host.view, role_state, override, choices, host.access, said,
                                      pick, origin, saved],
                 outputs=[data_state, role_state, seen, *drawn_outputs], show_progress="hidden",
                 **host.selection)

    def _close(view, data, role, text, drafts_):
        """Close: the details again; a draft that differs from what is in effect is kept. In
        the selection group, the panels written only while this view is shown (`view`, as
        the press asked): answered after another view was chosen, Close showed Sources'
        details in that view (the fix stage's F2); the view's own switch draws them when it
        is chosen again (`datasets_page.sources_updates`)."""
        drafts_ = dict(drafts_ or {})
        if role in SOURCE_ROLES and _unsaved(data, role, text):
            drafts_[role] = str(text or "")
        else:
            drafts_.pop(role, None)
        shown = view == VIEW
        return [False, gr.update(visible=True) if shown else gr.update(),
                gr.update(visible=False) if shown else gr.update(), drafts_, ""]

    close.click(_close, inputs=[host.view, data_state, role_state, urls, drafts],
                outputs=[form_open, side, form, drafts, save_note], show_progress="hidden",
                **host.selection)
    # The tick (`data_job_poll`) is the page's, one for every data view: it writes `seen`
    # and `handoff`.
    handoff.change(**redraw)
    return SourcesView(main=main, side=side, form=form, form_open=form_open, refresh=redraw,
                       seen=seen, handoff=handoff)


_PAGE = "#" + page_elem_id("datasets")
#: Each role's "This computer" control hidden while another role is shown (`add_classes`).
_SEND_OFF = ",\n".join(f"{_PAGE} #shep-ds-src-addbox:not(.shep-ds-for-{role}) .shep-ds-send-{role}"
                       for role in SOURCE_ROLES)

#: The view's style sheet (`datasets_page.PAGE_CSS` appends it): the CP0 mockups' proposed
#: sheet (`docs/working/datasets-pipeline/mockups/src/mockup.css`), the Sources part. Tokens
#: only, no new colour.
PAGE_CSS = f"""
/* A view whose list is short (four roles) keeps the list's share smaller: the details hold
   the long content. */
{_PAGE} .shep-panel.shep-ds-main.shep-ds-short {{
  --shep-panel-basis: 34rem; --shep-panel-grow: 2; --shep-panel-min: 32rem;
}}
{_PAGE} #shep-ds-src-table .shep-tbl-wrap {{ margin: 10px var(--shep-inset); }}
{_PAGE} .shep-ds-roles td, {_PAGE} .shep-ds-files td {{ padding-top: 7px; padding-bottom: 7px; vertical-align: top; }}
{_PAGE} .shep-ds-roles :is(th, td).shep-ds-ck {{ width: 1%; text-align: center; padding-right: 4px; }}
{_PAGE} .shep-ds-check {{
  width: 18px; height: 18px; margin: 2px 0 0; vertical-align: top; accent-color: var(--shep-accent);
  appearance: auto; -webkit-appearance: checkbox; cursor: pointer;
}}
{_PAGE} .shep-ds-check:disabled {{ cursor: default; accent-color: var(--shep-grey-500); }}
/* A tick shows the shell's focus ring (`style.SHELL_CSS`'s buttons and links). */
{_PAGE} .shep-ds-check:focus-visible {{ outline: 2px solid var(--shep-focus-ring); outline-offset: 2px; }}
{_PAGE} .shep-ds-file {{ font-size: var(--shep-key-size); font-weight: 400; }}
{_PAGE} .shep-ds-cell + .shep-ds-cell {{ margin-top: 2px; }}
{_PAGE} .shep-ds-roles th .shep-i, {_PAGE} .shep-ds-files th .shep-i {{ margin-left: 4px; }}
/* A quantity with its number (the skill's §4): the bar only where the total is declared. */
{_PAGE} .shep-ds-prog {{
  display: block; width: 100%; max-width: 12rem; height: 4px; margin-top: 6px; border-radius: 2px;
  background: var(--shep-grey-200); overflow: hidden;
}}
{_PAGE} .shep-ds-prog > span {{ display: block; height: 100%; background: var(--shep-accent); }}
{_PAGE} .shep-ds-wait {{ color: var(--shep-text-2); }}
{_PAGE} .shep-ds-job {{ font-size: var(--shep-body-size); }}
{_PAGE} .shep-ds-ftline + .shep-ds-ftline {{ margin-top: var(--shep-space-1); }}
{_PAGE} .shep-ds-sub2 {{
  display: block; margin: 0; font-size: var(--shep-key-size); color: var(--shep-text-2);
  line-height: var(--shep-lh-prose); max-width: var(--shep-measure); font-weight: 400;
}}
{_PAGE} .shep-kv dd > .shep-ds-sub2 {{ margin-top: 2px; }}
{_PAGE} .shep-ds-src-gt {{ margin: 0; font-size: var(--shep-body-size); font-weight: var(--shep-weight-strong); line-height: var(--shep-lh-title); }}
{_PAGE} .shep-ds-gt {{ margin-top: var(--shep-space-2); }}
{_PAGE} .shep-ds-choice {{ max-width: var(--shep-measure); }}
{_PAGE} .shep-ds-src-bd {{ gap: 0 !important; }}
{_PAGE} #shep-ds-src-details .shep-panel-bd {{ padding-bottom: 0; }}
{_PAGE} .shep-ds-src-add {{ padding-top: var(--shep-space-3) !important; }}
{_PAGE} .shep-ds-addbar {{ align-items: flex-end !important; justify-content: flex-start !important; }}
/* The pick and Add one group, the pick as wide as a name (R-WIDTH), on the panel's edge. */
{_PAGE} .shep-ds-addgrp {{ --shep-grp-basis: 24rem; max-width: 36rem; }}
{_PAGE} .shep-ds-addgrp > .form {{ flex: 1 1 auto !important; min-width: 0 !important; }}
{_PAGE} .shep-ds-addbar .block {{ padding-inline: 0 !important; margin-inline: 0 !important; }}
/* Add a file shows one way (From) and, for This computer, the shown role's control alone
   (`add_classes`): by a class, so a hidden control keeps its send, its line and its answer. */
{_PAGE} #shep-ds-src-addbox.shep-ds-from-intake .shep-ds-src-send,
{_PAGE} #shep-ds-src-addbox.shep-ds-from-upload :is(.shep-ds-addbar, #shep-ds-src-add-note) {{
  display: none !important;
}}
{_SEND_OFF} {{ display: none !important; }}
{_PAGE} .shep-ds-files .shep-ds-checkbtn {{ margin-left: var(--shep-space-2); min-height: 24px; padding: 2px 10px; }}
/* A file's "Details ›" is a row of its own under the file's row, spanning the table (R12S-7):
   the two rows read as one item, so no rule between them, and the summary starts on the row's
   words' edge. */
{_PAGE} .shep-ds-files tr.shep-ds-joined > td {{ border-bottom: 0; padding-bottom: 0; }}
{_PAGE} .shep-ds-files tr.shep-ds-morerow > td {{ padding-top: 2px; }}
/* A link-styled button (the rule Fine-tune and Models each define for their page). */
{_PAGE} .shep-ds-src-bd .shep-link, {_PAGE} #shep-ds-src-table .shep-link {{
  border: 0; background: none; padding: 0; min-height: 24px; color: var(--shep-accent-text); font: inherit;
  cursor: pointer; white-space: nowrap;
}}
{_PAGE} .shep-ds-src-bd .shep-link:hover {{ text-decoration: underline; }}
{_PAGE} .shep-ds-src-bd .shep-link:disabled {{ color: var(--shep-disabled-text); cursor: default; text-decoration: none; }}
{_PAGE} .shep-ds-choice .shep-link {{ margin-left: var(--shep-space-2); }}
"""


__all__ = [
    "ADD",
    "ALLOWED_HOSTS_REF",
    "CANCEL_DOWNLOAD",
    "CHANGE_SOURCE",
    "DETAILS_NONE",
    "DETAILS_TITLE",
    "FORM_TITLE",
    "FROM_CONFIGURED",
    "GET",
    "HANDOFF_ID",
    "LIST_TITLE",
    "NOT_TRIED",
    "PAGE_CSS",
    "ROLE_NAMES",
    "SourcesHost",
    "SourcesView",
    "TOPIC_HELP",
    "VIEW",
    "create_sources_view",
    "data_job_poll",
    "data_slot",
    "default_ticks",
    "details_html",
    "draw",
    "failure_html",
    "files_table_html",
    "job_line_html",
    "plan",
    "read_sources",
    "roles_table_html",
    "save_outcome_html",
    "selected_role",
    "signature",
    "size_note",
    "unfetched_html",
    "urls_check_html",
]
