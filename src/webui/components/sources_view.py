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
(`source_acquisition.retry`: a new job from the failed job's record). An item
an older job record holds as a file sent from a browser (the upload path the
owner's rule of 2026-12-01 retired) is not retried: its words say that the
browser upload no longer exists and to add the file from the import folder.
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
behind "Details ›"), and **Add a file** (`_add_group`): a file in the server's
**import folder**, a pick, then **Add**, which makes it the role's part of the
next Get and starts nothing (§5.6.1 item 2), said in the role's row ("Picked,
not checked yet"). The role's size limit is said on the line under the pick and
Add (where the CP0 mockup S3 draws it), in §4.2's decimal words ("Up to 1 GB."
for MONDO, "Up to 250 MB." for the others: `source_store.SIZE_LIMITS`, the
limit a download and an import-folder copy hold alike).

**Releases** (KG K01 commit 5, BACKLOG 123, 2026-12-21; the K01-K03 design, D1.7, D1.12,
P2-3, P2-13, P3-11): a role's **Version** is its newest ready file's release, as its receipts
record it, else read now from an older receipt's declared version ("(read now)", never
written), else the version it declares as before, with "+1 more" while ready files of another
release are kept; never "latest". Each file says its release and how it is known in its
details ("2026-09-01 (declared)", "(asked; the file declares nothing)", "Declares v2026-09-01;
not read as a release", "(read now)", "Not known"), and, under its row, the two marks keyed on
(role, product, release): "▲ Another hp.obo file says release 2026-09-01 too: …" and "○ Also
kept as hp.owl of this release: …". Two receipts of one file recording different releases
read "Receipts disagree"; a receipt that records none is "not recorded". The listing reads no
data file. **Get a release…** (operator only) takes a release and, where the configured source
names no release address, the address, and makes it the role's part of the next Get, as Add
and Check do; the Get line says, with no network read, where it would fetch it now and
whether that release is kept already ("HPO release 2026-09-01 from purl.obolibrary.org; kept
already as 620f4c4f08ec."), or that the configured source names no release address.

**No file is sent from the browser** (the owner's rule of 2026-12-01: the client
sees only the web interface, and every dataset and model exists only on the
server). Until 2026-12-02 Add a file also took a file from **This computer**,
sent to the server's browser receiver; that path is retired, its controls and
route removed. A file reaches the server's import folder by the server's own
means (a copy made on the server, a mounted share), or comes from a download.

Get's own step writes none of the selection: once its job is started, the batch
it submitted is spent from the selection as it is by then (`_spend`, in the
selection group), so a tick, a Check or an Add drawn while the service started
the job stays the reader's.

**Every write of a panel follows the view shown** (§2.10's one selection group):
Change source… and Close write Sources' details and form in the selection group,
with the view as the press asked it, and only while Sources is the view.

**Zero setup** (no source files folder, or one that cannot be used) shows only
the folder's notice in the list's place, its link to Settings › Data
locations (`workspaces.setting_notice`), and Get dimmed beside its phrase
("Needs a source files folder", `renderers.REASONS`).

**D8.** Every handler that acts calls `operator_access(request)` first: a
tick, Get, Retry, Cancel download, Check, Add, Change source… and Save. A
read-only viewer sees the lists and the details, every operator control drawn
with the lock and "Operator controls only" beside it, the ticks dimmed, no
Check, and no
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
from src.config import deployment_settings, server_settings, system_refusals
from src.config.kg_sources import (MAX_URLS_PER_ROLE, SOURCE_ROLES, check_source_url,
                                   strip_credentials)
from src.kg.source_store import (CANONICAL_NAMES, KEPT_RECEIPT_UNUSABLE, READ_REFUSED_LEAD,
                                 RECEIPT_IN_THE_WAY, SIZE_LIMITS, way_forward)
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
#: The class of a group title's own block (a ``shep-ds-gt`` heading over the field it heads:
#: Add a file here, Source files and Samples in the build form): the step under it is the
#: skill's 4 px below a heading, not the column's 8 px gap (`CSS`).
GROUP_TITLE = "shep-ds-gthead"
#: **The import folder's pick's name, for a screen reader only**: Add a file's title heads the
#: pick, so no label is drawn between them (the retirement's recheck, PD-4, 2026-12-02: the
#: two stood as two bold titles, one over the other, once From was retired); the line under
#: the pick says where the folder is (`IMPORT_FOLDER_WHERE`).
INTAKE_LABEL = "File in the import folder"
#: Where the pick's files come from, said under it before the size words, as Evaluation data's
#: case file says it.
IMPORT_FOLDER_WHERE = r.IMPORT_FOLDER_WHERE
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
#: What the details say with no file kept for the role.
NONE_YET = "None yet. Get it, or add one below."
NONE_YET_RUNNING = "None yet: the download is under way."
#: The next steps after a file was not kept (§5.6.1 item 4).
NEXT_AFTER_FAILURE = "Retry, change the source, or add the file from the import folder."
#: **A failed release item's ways forward** where its reason names none (K01 part 2, fix round 2,
#: P3-3): its Retry asks the address its Get recorded, never the source in effect (D1.6), so a
#: changed source does not move it; another address is another Get a release….
NEXT_AFTER_RELEASE_FAILURE = ("Retry asks the same address again. Get a release… with another "
                              "address, or add the file from the import folder.")
#: After a Retry that gets a release item again (K01 part 2, fix round 2, F9): where from, the
#: answer's ``release_addresses`` (`source_acquisition.retry`), by its host as the Get line says it.
RETRIED_FROM = ("{name} is fetched again from the address its Get recorded, on {host}, whatever "
                "its source is now.")
#: Beside a dimmed Get while the deployment configuration cannot be read (K01 part 2, fix round 2,
#: P3-2): every Get reads it first, a release with its own address too, so changing a source
#: cannot help; the step is the read's class's (`system_refusals.NEXT_STEP`), else where it is said.
SETTINGS_UNREAD = r.need_words("the deployment configuration cannot be read, and a Get reads it "
                               "first")
SETTINGS_UNREAD_WHY = "Selected source says why."
#: **The way forward for an item an older job record holds as a file sent from a browser**
#: (`source_acquisition.UPLOAD_RETIRED`): the owner's rule of 2026-12-01 retired that path, so
#: such an item is never retried and never left unsaid. Until 2026-12-02: "Send the file again
#: from this computer."
UPLOAD_RETIRED = source_acquisition.UPLOAD_RETIRED
#: The way forward by the store's cause (`source_store.SourceRefused.cause`) is the store's
#: one table (`source_store.way_forward`, `REMOVE_BY_CAUSE`), which the ``acquire_sources``
#: command reads too (review fixes R12S-4 and R12S-R4, 2026-12-01). **A failure's lead by
#: cause**, where the store's reason holds more than a lead (review fix R12S-R3, 2026-12-01):
#: the reason's own first words, the fact and its consequence, formatted with the kept copy's
#: short digest; the whole reason, each receipt's name and its own why, is under Details › Why.
LEAD_BY_CAUSE = {KEPT_RECEIPT_UNUSABLE: RECEIPT_IN_THE_WAY, **READ_REFUSED_LEAD}
#: **A role's Ready to build cell when the system refused to list or check its folder** (N3
#: fix round 1, F2, 2026-12-20; `server_lists.Listing.unread`): the condition, short (the
#: skill's §6), its stage, class and next step under the role's Files. One role's folder had
#: emptied the whole list, every role's files gone, and named the source files folder.
FOLDER_UNREAD = r.FOLDER_UNREAD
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
#: **A file's release and how it is known** (KG K01 commit 5, BACKLOG 123, 2026-12-21; the
#: K01-K03 design, D1.7, D1.12), in its details' Release row (`release_words`), by basis
#: (`file_release`): declared in the file, asked by a release Get of a file that declares
#: nothing, or read now from an older receipt (never written, so weaker than declared).
RELEASE_WORDS = {"declared": "{release} (declared)",
                 "requested": "{release} (asked; the file declares nothing)",
                 "read_now": "{release} (read now)"}
#: The same, short, after a release in a Version cell ("" for declared).
SHORT_BASIS = {"requested": "(asked)", "read_now": "(read now)"}
#: A declaration the release rule does not read as a release (P2-4), never guessed.
NOT_A_RELEASE = "Declares {declared}; not read as a release"
#: The same in a Version cell, its shortest form (`declared_html`; K01 part 2, fix round 4).
DECLARES = "Declares {declared}"
#: No release: the file declares none and none was asked.
NOT_KNOWN = "Not known"
#: A receipt's release facts this version cannot read (D1.5), or a read the system refused.
NOT_READABLE = "Not readable"
#: Two receipts of one file recording different releases (P3-11: a missing or null fact is
#: "not recorded", never a disagreement).
RECEIPTS_DISAGREE = "Receipts disagree"
#: After a role's release: ready files of other releases are kept too.
MORE_RELEASES = "+{n} more"
#: The two marks, keyed on (role, product, release) (P2-13), each before its digests.
ANOTHER_FILE = "Another {product} file says release {release} too: "
ALSO_KEPT = "Also kept as {product} of this release: "
#: After a digest whose product is its file's own name (import folder, package, Check).
NAMED_BY_FILE = "(named by its file)"
#: **Get a release…** (D1.7): a release, from the configured source's release address
#: (`ontology.settings.release_address`) or, where it names none, an address given; it
#: sets the role's part of the next Get, as Add and Check do, and starts nothing.
GET_RELEASE = "Get a release…"
CHOOSE = "Choose"
RELEASE_LABEL = "Release"
ADDRESS_LABEL = "Release address"
#: The release field's format, said under it at all times (`kg_sources.RELEASE_TEXT`).
RELEASE_FORMAT = ("A release is written YYYY-MM-DD, as 2026-09-01. It is fetched from one address, "
                  "never a fallback.")
REL_OPEN_ID = "shep-ds-src-rel-open"
REL_FIELDS_ID = "shep-ds-src-relfields"
REL_TEXT_ID = "shep-ds-src-rel-text"
REL_URL_ID = "shep-ds-src-rel-url"
REL_CHOOSE_ID = "shep-ds-src-rel-choose"
REL_CLOSE_ID = "shep-ds-src-rel-close"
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
        "Version",
        # K01 part 2, fix round 4 (D, 2026-12-21): the lead says the cell's second kind of value.
        'The release a file belongs to, or "Declares …" for a version not read as one.\n'
        "- (read now): read now from what an older receipt says, never written\n"
        "- (asked): the file declares none; a release Get asked for it\n"
        "- Not declared: the file names no version\n"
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
    path in a shown text is replaced by its folder's name, for every request. The saved
    settings file is read once for the drawing (`deployment_settings.one_reading`; BACKLOG
    120, fix round 1, F3), so the folder's notice and the addresses agree."""
    with deployment_settings.one_reading(environ):
        return _read_sources(operator=operator, environ=environ)


def _read_sources(*, operator: bool, environ: Mapping[str, str] | None) -> dict[str, Any]:
    """`read_sources` from the one reading it holds."""
    setting = server_settings.sources_directory(environ)
    notice = setting_notice(setting)
    roots = _roots(setting.value if setting.available else None)
    files: List[Dict[str, Any]] = []
    problem = None
    unread: dict[str, str] = {}
    if setting.available:
        listing = server_lists.list_sources(environ)
        files = [asdict(item) for item in listing.items]
        for item in files:
            item["problem"] = _said(item["problem"], roots) if item.get("problem") else None
        problem = _said(listing.problem, roots) if listing.problem else None
        # A role whose folder the system refused, by role (N3 fix round 1, F2).
        unread = {role: _said(words, roots) for role, words, _steps in listing.unread}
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
    return {"notice": notice, "problem": problem, "files": files, "unread": unread,
            "sources": sources, "job": job, "slot": slot, "intake": intake,
            "operator": bool(operator), "roots": roots, "seen": seen}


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


def _choice_kinds(items: Sequence[Mapping[str, Any]]) -> set:
    return {str(i.get("choice") or i.get("method")) for i in items}


def _all_downloads(items: Sequence[Mapping[str, Any]]) -> bool:
    return bool(items) and _choice_kinds(items) <= {"configured", "url", "release"}


def _files_word(n: int) -> str:
    return f"{n} file{'' if n == 1 else 's'}"


def _bar(done: Any, total: Any) -> str:
    """A quantity's bar beside its number (the skill's §4), drawn only for a declared total:
    the data jobs' one bar (`renderers.progress_bar_html`)."""
    return r.progress_bar_html(done, total)


def _verb(choice: Any, stage: Any) -> str:
    if stage == "checking":
        return "Checking"
    return {"configured": "Downloading", "url": "Downloading", "release": "Downloading",
            "server_file": "Copying"}.get(str(choice), "Reading")


def job_line_html(job: Optional[Mapping[str, Any]], *, control: Optional[str] = None) -> str:
    """**The one job line** in the list's footer (§4.4's data job states), from the job as
    the runner reads it: running ("◌ Downloading 1 of 2: MONDO"), stopping, done, failed,
    cancelled and interrupted, each by the one renderer of a data job's state
    (`renderers.job_state_html`: its mark, shape and word); "" before any job. While the job
    runs or stops, the line names the `control`s it is for (why Get is dimmed, what Cancel
    stops), tied to them."""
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
        return r.job_state_html(status, words, control=control)
    if status == "stopping":
        return r.job_state_html(status, f"Cancelling the {noun}.", control=control)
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
        # The runner's words' first sentence leads, whole; the rest under its Details › Why.
        whole = " ".join(str(job.get("error_message") or "nothing was kept").split())
        lead, rest = r.first_sentence(whole)
        words = f"{head}: {lead.rstrip('.')}."
        if rest:
            return r.job_state_html("failed", words, rows=[("Why", r.e(whole))])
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
    """The Get column by default: each role with no ready file, never one whose folder the
    system refused (`FOLDER_UNREAD`: whether it holds a ready file is not known; N3 fix
    round 1, F2), which a tick still chooses."""
    unread = data.get("unread") or {}
    return {role: not _ready(data, role) and role not in unread for role in SOURCE_ROLES}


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


def unfetched_html(urls: Sequence[str], *, kind: str = "warn",
                   control: str | None = None) -> str:
    """**An address the next Get will not fetch, said in one sentence** (BACKLOG 83): its
    host and why, the consequence first, the setting only in the trailing Ref
    (`ALLOWED_HOSTS_REF`); "" for none. `urls`: those the download's own destination rule
    refuses with no lookup (`data_locations.SourceSetting.unfetched`), a loopback, private or
    link-local address the server's configuration does not allow. Said on the role's row and
    in Save's note after a save (`save_outcome_html`), a warning (Save stores it all the same);
    and, a refusal (`kind` ``"error"``) beside the control it dims (`control`), for a release
    Get's one address (`release_refusal`; K01 part 2, fix round 1, F2, 2026-12-21)."""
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
    return r.marked_line(kind, words, after=ref, control=control)


def ready_cell(data: Mapping[str, Any], role: str, choices: Mapping[str, Any]) -> str:
    """A row's **Ready to build** cell: the ready files' count ("● 1 file", "new, 07:46 UTC"
    for one the latest job kept today), the others muted ("+1 not checked", "+1 not usable"),
    "○ None yet" with none, "✕ Cannot be read" for a role whose folder the system refused
    (`FOLDER_UNREAD`); then, on a line of its own, what the latest job says of this
    role (`_job_word`) and a pick from the import folder waiting for the next Get ("○ Picked,
    not checked yet": Add only chooses it)."""
    files = role_files(data, role)
    ready = _ready(data, role)
    job = data.get("job")
    unchecked = [f for f in files if not f.get("buildable") and not f.get("problem")]
    broken = [f for f in files if f.get("problem")]
    if ready:
        first = r.status_mark("ok", _files_word(len(ready)))
        if job and _kept(_reached(job, role)) and (_running(job) or r.ended_today(job)):
            when = _new_time(data, job, role)
            new = "new" if len(ready) == 1 else "1 new"
            first += (f' <span class="shep-muted">{r.bound_html(new + (", " + when if when else ""))}'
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
    if (data.get("unread") or {}).get(role):
        first = r.status_mark("error", FOLDER_UNREAD)
    word = _job_word(data, role)
    if not first and not word:
        first = r.status_mark("neutral", "None yet")
    method = (choices.get(role) or {}).get("method")
    pick = r.status_mark("neutral", "Picked, not checked yet") if method == "server_file" else ""
    # An address of the configured source the next Get will not fetch (BACKLOG 83).
    unfetched = unfetched_html(((data.get("sources") or {}).get(role) or {}).get("unfetched") or ())
    lines = [part for part in (first, word, pick, unfetched) if part]
    return "".join(f'<div class="shep-ds-cell">{part}</div>' if len(lines) > 1 else part
                   for part in lines)


def _receipts(item: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [x for x in item.get("receipts") or () if isinstance(x, Mapping)]


def _unreadable_facts(receipt: Mapping[str, Any]) -> bool:
    """Whether a receipt holds release facts this version cannot read (`Receipt.unreadable`,
    which the listing passes as ``unreadable``: D1.5's "not readable")."""
    said = receipt.get("unreadable")
    return isinstance(said, (list, tuple)) and bool({"release", "release_basis"} & set(said))


def file_release(role: str, item: Mapping[str, Any]) -> dict[str, Any]:
    """**A kept file's release, as the page says it** (KG K01 commit 5, BACKLOG 123,
    2026-12-21; the K01-K03 design, D1.7, D1.12, P3-11), from its receipts as the listing
    read them (`server_lists.list_sources`: a fact this version cannot read is None there,
    and named in ``unreadable``); reads no file. ``release`` and ``basis`` (`RELEASE_WORDS`'
    keys): the one release its receipts record (``declared`` or ``requested``, the newest
    receipt's basis); two receipts recording different releases, ``disagree`` (their
    ``releases``), never a missing or null fact, which is "not recorded"; none recorded: a
    fact not readable (``not_readable``, as is a file the system refused to let be read),
    else the newest receipt's own basis (``unreadable``, ``none``), else, for receipts written
    before K01, the release read now (`kg_sources.release_now`, D1.12: HPO and MONDO from the
    declared version, never written, ``read_now``; the gene file declares nothing,
    ``none``), phenotype.hpoa's needing its head, which the listing never reads
    (``not_recorded``). ``products`` maps each product a receipt recorded (P2-13), newest
    last, to whether a download's address named it (False: the file's own name, an
    import-folder, package or Check file); ``declared`` is the newest receipt's declared
    version."""
    from src.config.kg_sources import release_now

    receipts = _receipts(item)
    recorded: dict[str, Any] = {}
    products: dict[str, bool] = {}
    for receipt in receipts:
        release = receipt.get("release")
        if isinstance(release, str) and release:
            recorded.pop(release, None)
            recorded[release] = receipt.get("release_basis")
        product = receipt.get("product")
        if isinstance(product, str) and product:
            by_address = products.pop(product, False) or receipt.get("method") == "download"
            products[product] = by_address
    # The version the file declares as the listing gives it (its newest receipt's).
    declared = (item.get("declared_version") if "declared_version" in item
                else receipts[-1].get("declared_version") if receipts else None)
    out: dict[str, Any] = {"release": None, "basis": None, "releases": sorted(recorded),
                           "products": products, "declared": declared}
    if len(recorded) > 1:
        return {**out, "basis": "disagree"}
    if recorded:
        [(release, basis)] = recorded.items()
        return {**out, "release": release, "basis": basis}
    if not receipts:
        return out
    if item.get("refused") or any(_unreadable_facts(x) for x in receipts):
        return {**out, "basis": "not_readable"}
    told = [x.get("release_basis") for x in receipts if x.get("release_basis") is not None]
    if told:
        return {**out, "basis": told[-1]}
    if role == "phenotype_hpoa":
        return {**out, "basis": "not_recorded"}
    release, basis = release_now(role, declared_version=declared if isinstance(declared, str)
                                 else None)
    return {**out, "release": release, "basis": basis}


def release_html(role: str, item: Mapping[str, Any]) -> str:
    """**A kept file's release in a Version cell** (D1.7): the release, "(asked)" after one
    the file does not declare and "(read now)" after one read now (D1.12: weaker than
    declared, labelled everywhere); "▲ Receipts disagree" for two recorded releases; else the
    version it declares as before (`renderers.source_version_html`), so a store with no
    release facts reads as it did. **A declared version the release rule does not read as a
    release is said as one** (`declared_html`: "Declares 2026-09-02"; K01 part 2, fix round 4,
    the fourth probe's D; BACKLOG 123, 2026-12-21): phenotype.hpoa's ``#version:`` from a
    receipt written before K01, whose release (its ``#hpo-version:``) the listing never reads
    (D1.12), read "2026-09-02" here under an ⓘ that says the release, where the build form and
    Workspaces said its release, 2026-08-01."""
    from src.config.kg_sources import release_of

    facts = file_release(role, item)
    if facts["basis"] == "disagree":
        return r.status_mark("warn", RECEIPTS_DISAGREE)
    if facts["release"]:
        tail = SHORT_BASIS.get(facts["basis"], "")
        return r.bound_html(facts["release"]) + (
            f' <span class="shep-muted">{r.e(tail)}</span>' if tail else "")
    declared = facts["declared"]
    if isinstance(declared, str) and declared and release_of(role, declared)[0] is None:
        return declared_html(declared)
    return r.source_version_html(declared, known=bool(_receipts(item)))


def declared_html(declared: str) -> str:
    """**A declared version the release rule does not read as a release, in a Version cell**
    (K01 part 2, fix round 4, the fourth probe's D; BACKLOG 123, 2026-12-21), never as a
    release: "Declares 2026-09-02", the shortest form of D1.7's row words (`NOT_A_RELEASE`,
    "Declares 2026-09-02; not read as a release") the cell allows, since Sources' Version
    cells keep a value on one line (as "2026-09-01 (read now) +1 more"); those words whole,
    with the declaration as written, are its title, and the Version ⓘ says the kind. Its last
    path part is shown (`renderers.release_words`), as a declared version always was."""
    shown = r.release_words(declared) or declared
    return (f'<span title="{r.e(NOT_A_RELEASE.format(declared=declared))}">'
            f"{r.bound_html(DECLARES.format(declared=shown))}</span>")


def release_words(facts: Mapping[str, Any]) -> tuple[str, str]:
    """**A file's release and how it is known, in words** (D1.7's five, with the states a
    receipt's facts can be in), and its status mark's kind ("" for none): "2026-09-01
    (declared)", "2026-09-01 (asked; the file declares nothing)", "Declares v2026-09-01;
    not read as a release", "2026-09-01 (read now)", "Not known"; "Not recorded",
    "Not readable", and "Receipts disagree: release 2026-09-01 and release 2026-06-01"."""
    basis, release = facts.get("basis"), facts.get("release")
    if basis == "disagree":
        return (f"{RECEIPTS_DISAGREE}: "
                + " and ".join(f"release {x}" for x in facts.get("releases") or ()), "warn")
    if release and basis in RELEASE_WORDS:
        return RELEASE_WORDS[basis].format(release=release), ""
    if basis == "unreadable":
        declared = facts.get("declared")
        return NOT_A_RELEASE.format(declared=declared if declared else "a version"), ""
    return {"not_readable": NOT_READABLE, "not_recorded": r.NOT_RECORDED}.get(
        str(basis), NOT_KNOWN), "neutral"


def _receipt_release(receipt: Mapping[str, Any]) -> str:
    """One receipt's release, in a line of its file's details: what it records, "release
    not recorded" for one written before K01 (never a disagreement, P3-11)."""
    if _unreadable_facts(receipt):
        return f"release {NOT_READABLE.lower()}"
    release, basis = receipt.get("release"), receipt.get("release_basis")
    if isinstance(release, str) and release and basis in RELEASE_WORDS:
        return "release " + RELEASE_WORDS[basis].format(release=release)
    if basis == "unreadable":
        declared = receipt.get("declared_version")
        return NOT_A_RELEASE.format(declared=declared or "a version").lower()
    if basis == "none":
        return f"release {NOT_KNOWN.lower()}"
    return f"release {r.NOT_RECORDED.lower()}"


def _known(role: str, item: Mapping[str, Any]) -> str | None:
    """The release a file is known by for the marks and the list (recorded or read now)."""
    return file_release(role, item)["release"]


def marks_html(data: Mapping[str, Any], role: str, item: Mapping[str, Any]) -> str:
    """**The two marks, keyed on (role, product, release)** (D1.7, P2-13; KG16:80's
    anomaly), under a file's row: another kept file of this role and release recorded as the
    same product, "▲ Another hp.obo file says release 2026-09-01 too: 620f4c4f08ec"
    (warning: other bytes say the same); as another product only, "○ Also kept as hp.owl of
    this release: 8a1f0c2d3e4f" (neutral). A product a file's own name gave (an import-folder,
    package or Check file) says so: "(named by its file)". Only facts a receipt recorded or a
    release read now take part: a file whose receipts record no product (every receipt
    written before K01) has no mark, and no release is guessed. "" for none."""
    mine = file_release(role, item)
    if not mine["release"] or not mine["products"]:
        return ""
    same: dict[str, list[tuple[str, bool]]] = {}
    other: dict[str, list[tuple[str, bool]]] = {}
    for kept in role_files(data, role):
        sha = kept.get("sha256")
        if sha == item.get("sha256"):
            continue
        theirs = file_release(role, kept)
        if theirs["release"] != mine["release"] or not theirs["products"]:
            continue
        shared = [p for p in theirs["products"] if p in mine["products"]]
        for product in shared:
            same.setdefault(product, []).append((str(sha), not theirs["products"][product]))
        if not shared:
            product = list(theirs["products"])[-1]
            other.setdefault(product, []).append((str(sha), not theirs["products"][product]))

    def digests(found: list[tuple[str, bool]]) -> str:
        return ", ".join(r.fingerprint_value(sha, what=f"{ROLE_NAMES[role]} file digest", copy=False)
                         + (f" {r.e(NAMED_BY_FILE)}" if by_file else "") for sha, by_file in found)

    lines = [r.status_mark("warn", r.e(ANOTHER_FILE.format(product=product,
                                                           release=mine["release"]))
                           + digests(found), words_html=True)
             for product, found in same.items()]
    lines += [r.status_mark("neutral", r.e(ALSO_KEPT.format(product=product)) + digests(found),
                            words_html=True)
              for product, found in other.items()]
    return "".join(f'<div class="shep-ds-mark">{line}</div>' for line in lines)


def _release_of(role: str, item: Mapping[str, Any]) -> Any:
    """What a ready file counts as in "+N more": its release (recorded or read now), the
    releases its receipts disagree on, as one (a file of another release, which one not known),
    or None when not known."""
    facts = file_release(role, item)
    if facts["basis"] == "disagree":
        return tuple(facts.get("releases") or ())
    return facts["release"]


def version_cell(data: Mapping[str, Any], role: str) -> str:
    """A row's **Version**: its newest ready file's release (recorded, else read now, else
    the version it declares as before: `release_html`; KG K01 commit 5, D1.7), "+1 more"
    while ready files of another release are kept, "○ Not declared" when it names none
    (never "—"), and the dash's one meaning, no value, with no ready file. A ready file whose
    receipts disagree counts as another release (K01 part 2, fix round 2, F6: it was left out
    of "+N more", as a file of no release, though its receipts record two)."""
    ready = _ready(data, role)
    if not ready:
        return f'<span class="shep-muted">{r.NO_VALUE}</span>'
    shown = _known(role, ready[0])
    more = {_release_of(role, item) for item in ready[1:]} - {None, shown}
    tail = (f' <span class="shep-muted">{r.e(MORE_RELEASES.format(n=len(more)))}</span>'
            if more else "")
    return release_html(role, ready[0]) + tail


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
            f'{help_button("ds-src-version", "Version")}</th></tr></thead>')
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
    one the job never reached alike; an item an older record holds as a file sent from a
    browser is left out (`UPLOAD_RETIRED`: it is added from the import folder). Counting only
    the items with a reason (G1) drew "Retry MONDO" over a press that started all four when
    the child ended before reaching the others (the fix stage's F4, 2026-11-29)."""
    if not job or job.get("status") != "failed":
        return []
    return [i["role"] for i in _items(job)
            if not _kept(_reached(job, i["role"])) and i.get("choice") != "upload"]


def release_address_now(data: Mapping[str, Any], role: str, release: Any,
                        url: Any = None) -> str | None:
    """**The address a release Get of `role` would use now** (D1.6, P2-3), with no network
    read: the one given (`url`), else the release address template of the role's first
    configured address as a new job takes it, read from the settings as they hold it
    (`data_locations.SourceSetting.release_template`, the service's own table), filled with
    `release`; None when the configured source names none, or `release` is not
    ``YYYY-MM-DD``. *K01 part 2, fix round 1 (F3, 2026-12-21): it was looked up from the URL
    the page shows, which a refused URL's credentials are removed from, so the page found a
    release address where the service found none.*"""
    from src.config.kg_sources import RELEASE_TEXT

    if not isinstance(release, str) or not RELEASE_TEXT.fullmatch(release):
        return None
    if isinstance(url, str) and url:
        return url
    template = ((data.get("sources") or {}).get(role) or {}).get("release_template")
    if not isinstance(template, str) or not template:
        return None
    return template.replace("{release}", release)


def refused_address_html(words: str, address: str, *, control: str | None = None) -> str:
    """**A refusal of `address`, its words with the address drawn as one unit**, an error line
    (`renderers.marked_line`): the address as the refusal names it (`strip_credentials`, or its
    first 80 characters for one too long) is an identifier (`renderers.ident_html`, closed by
    the punctuation after it), which wraps at its own separators and, as the last resort,
    anywhere inside its box, never past it (the skill's text roles). *K01 part 2, fix round 2
    (P3-4, 2026-12-21): the words were plain text, so a refused release address with a long
    unbroken path ran 10,724 px past the Selected source panel; Change source…'s line
    refusals draw the same words.* Words that do not name it are drawn as they are."""
    try:
        named = strip_credentials(str(address).strip())
    except ValueError:
        named = ""
    said = _sentences(words)
    for unit in (named, named[:80]):
        if unit and unit in said:
            before, _sep, after = said.partition(unit)
            return r.marked_line("error", r.closed_html(before, r.ident_html(unit), after),
                                 words_html=True, control=control)
    return r.marked_line("error", said, control=control)


def release_refusal(data: Mapping[str, Any], role: str, address: str, *,
                    control: str | None = None) -> str:
    """**Why a release Get would not fetch `address`, beside the control it dims**, or "": the
    URL rule every address passes (`kg_sources.check_source_url`), then the download's own
    destination rule with the server's allowed hosts and no lookup
    (`data_locations.judge_source_urls`, BACKLOG 83), in Change source…'s words
    (`unfetched_html`), a refusal. A name is judged when it is fetched, so it passes here.
    *K01 part 2, fix round 1 (F2, 2026-12-21): only the URL rule was applied, so a loopback or
    private address was previewed as fetched, and the Get's child refused it.*"""
    try:
        check_source_url(address)
    except ValueError as exc:
        return refused_address_html(f"The address is refused: {exc}", address, control=control)
    hosts = ((data.get("sources") or {}).get(role) or {}).get("allowed_hosts") or ()
    refused, _by_name = locations.judge_source_urls([address], tuple(hosts))
    return unfetched_html(refused, kind="error", control=control)


def kept_already(data: Mapping[str, Any], role: str, release: Any) -> str | None:
    """The newest ready file of `role` known as `release` (recorded or read now), or None."""
    return next((str(item.get("sha256")) for item in _ready(data, role)
                 if release and _known(role, item) == release), None)


def release_line(data: Mapping[str, Any], role: str, release: Any, url: Any = None) -> str:
    """**What a release Get of `role` will do, in words** (D1.7's Get line, P2-3): "HPO
    release 2026-09-01 from purl.obolibrary.org; kept already as 620f4c4f08ec." from the
    address it would use now (`release_address_now`), with no network read; where the
    configured source names no release address, that fact and its need instead. HTML."""
    name = ROLE_NAMES[role]
    url = release_address_now(data, role, release, url)
    if url is None:
        return r.e(r.need_words(f"give the address of {name} release {release}: the configured "
                                "source names no release address"))
    host = urlsplit(url).hostname or url
    kept = kept_already(data, role, release)
    said = r.e(f"{name} release {release} from {host}")
    if kept:
        said += r.e("; kept already as ") + r.fingerprint_value(
            kept, what=f"{name} file digest", copy=False)
    return said + "."


def _where_from(items: Sequence[Mapping[str, Any]],
                data: Mapping[str, Any] | None = None) -> str:
    """The line beside Get: where the batch's files come from; a release item's own words
    first (`release_line`; KG K01 commit 5), then the others'. HTML."""
    releases = [i for i in items if i.get("method") == "release"]
    if releases:
        said = " ".join(release_line(data or {}, str(i["role"]), i.get("release"), i.get("url"))
                        for i in releases)
        rest = [i for i in items if i.get("method") != "release"]
        if not rest:
            return said
        if all(str(i.get("method")) == "configured" for i in rest):
            names = ", ".join(ROLE_NAMES[str(i["role"])] for i in rest)
            return f"{said} {r.e(f'{names} from the configured sources.')}"
        return f"{said} {_where_from(rest)}"
    methods = [str(i.get("method")) for i in items]
    if all(m == "configured" for m in methods):
        return r.e(FROM_CONFIGURED if len(methods) > 1 else FROM_CONFIGURED_ONE)
    counts = []
    downloads = sum(1 for m in methods if m in ("configured", "url"))
    copies = sum(1 for m in methods if m == "server_file")
    checks = sum(1 for m in methods if m == "adopted")
    if downloads:
        counts.append(f"{downloads} downloaded")
    if copies:
        counts.append(f"{copies} copied from the import folder")
    if checks:
        counts.append(f"{checks} checked where kept")
    return r.e(r.need_words(", ".join(counts)))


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
                                    else r.need_words(f"{slot.get('noun') or 'a data job'} is running"),
                                    control=GET_ID)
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
            out["line"] = r.marked_line("neutral", TICK_A_FILE, control=GET_ID)
        else:
            # Any item while the source settings cannot be read, which the service refuses at
            # its plan whatever the item, a release with its address given among them (K01 part
            # 2, fix round 1, F3), said by that read's step (fix round 2, P3-2: it said "Change the
            # source of MONDO first.", which cannot help); a configured item whose source is
            # refused.
            settings = data.get("sources") or {}
            unread = [i["role"] for i in items
                      if (settings.get(i["role"]) or {}).get("readable") is False]
            refused = unread or [i["role"] for i in items if i["method"] == "configured"
                                 and (settings.get(i["role"]) or {}).get("problem")]
            # A release item whose configured source names no release address now (P2-3).
            nowhere = [i for i in items if i["method"] == "release" and release_address_now(
                data, i["role"], i.get("release"), i.get("url")) is None]
            # A release item whose one address a Get would not fetch now (K01 part 2, fix
            # round 1, F2): the server's allowed hosts changed since it was chosen.
            unfetched = [said for i in items if i["method"] == "release" and i not in nowhere
                         and (said := release_refusal(data, i["role"], str(release_address_now(
                             data, i["role"], i.get("release"), i.get("url"))), control=GET_ID))]
            out.update(act="get", label=f"Get {_files_word(len(items))}", items=items,
                       interactive=not refused and not nowhere and not unfetched)
            out["line"] = (r.marked_line("neutral", _settings_unread(
                (settings.get(unread[0]) or {}).get("problem")), control=GET_ID) if unread
                else r.marked_line("neutral", r.need_words(
                    f"change the source of {ROLE_NAMES[refused[0]]} first"), control=GET_ID)
                if refused
                else r.marked_line("neutral", release_line(data, nowhere[0]["role"],
                                                           nowhere[0].get("release")),
                                   words_html=True, control=GET_ID) if nowhere
                else unfetched[0] if unfetched
                else f'<span class="shep-note">{_where_from(items, data)}</span>')
    if not allowed:
        out.update(interactive=False, ticks_on=False,
                   line=r.phrase_line("d8", control=GET_ID, lock=True))
    return out


def _settings_unread(problem: Any) -> str:
    """Why Get is dimmed while the deployment configuration cannot be read (`SETTINGS_UNREAD`),
    then the step that applies: the read's class's next step for the administrator, which the
    settings' own problem ends with (`system_refusals.NEXT_STEP`), else where it is said."""
    text = " ".join(str(problem or "").split())
    step = next((step for step in system_refusals.NEXT_STEP.values() if text.endswith(step)),
                SETTINGS_UNREAD_WHY)
    return f"{SETTINGS_UNREAD} {step}"


def foot_note_html(drawn: Mapping[str, Any], data: Mapping[str, Any],
                   said: Optional[Mapping[str, Any]]) -> str:
    """Beside Get and Cancel: the primary's own line (or what the last act was answered),
    then the one job line."""
    first = ""
    if said and said.get("words"):
        first = r.marked_line(said.get("kind") or "error", said["words"])
    elif drawn.get("line"):
        first = drawn["line"]
    # While the job runs, its line is said once for both: why Get is dimmed and what Cancel
    # stops (both named, so neither control stands between the other and the words).
    job = (job_line_html(data.get("job"), control=f"{GET_ID} {CANCEL_ID}")
           if not data.get("notice") else "")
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


def _receipt_rows(item: Mapping[str, Any], role: str | None = None) -> list[tuple[str, str]]:
    """A file's facts behind its "Details ›": its release and how it is known, the product
    its newest receipt recorded and the version it declares as written (KG K01 commit 5,
    D1.7: the row shows the release, the words here say on what it stands), then where it
    came from, its size, rows and job; with two receipts or more, each acquisition with
    what it says of the release (P3-11: one written before K01 says "release not
    recorded")."""
    receipts = list(item.get("receipts") or ())
    rows: List[Tuple[str, str]] = []
    if receipts:
        newest = receipts[-1]
        if role in SOURCE_ROLES:
            facts = file_release(role, item)
            words, kind = release_words(facts)
            rows.append((RELEASE_LABEL, r.status_mark(kind, words) if kind else r.e(words)))
            if facts["products"]:
                product = list(facts["products"])[-1]
                named = "" if facts["products"][product] else f" {NAMED_BY_FILE}"
                rows.append(("Product", r.token_html(product) + r.e(named)))
            if facts["declared"]:
                rows.append(("Declared", r.token_html(facts["declared"])))
        locator = newest.get("locator")
        rows.append(("From", r.token_html(locator) if locator else r.e(r.UNKNOWN)))
        rows.append(("Size", r.e(r.size_words(item.get("size_bytes")) or r.NOT_RECORDED)))
        counts = newest.get("counts") or {}
        if isinstance(counts.get("rows"), int):
            rows.append(("Rows", r.e(f"{counts['rows']:,}")))
        rows.append(("Job", r.token_html(newest.get("job_id"))))
        if len(receipts) > 1:
            each = "".join(
                f'<span class="shep-ds-sub2">{r.bound_html(str(x.get("acquired_at") or "")[:10])} '
                f'{r.e(r.acquired_words([x]) or "")}: {r.e(_receipt_release(x))}</span>'
                for x in reversed(receipts) if isinstance(x, Mapping))
            rows.append(("Acquired", r.e(f"{len(receipts)} times, the same bytes") + each))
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
        said = (f'{r.e(words)} {r.bound_html(day)}' if day else r.e(words))
        if newest.get("method") == "adopted":
            said = r.status_mark("neutral", "Origin unknown") + f'<div class="shep-ds-sub2">{said}</div>'
    else:
        said = r.status_mark("neutral", "Origin unknown")
    return said


#: How many columns a file's row has (Digest, Version, Check, Acquired): its details' row spans them.
_FILE_COLUMNS = 4


def _details_row(item: Mapping[str, Any], role: str | None = None, marks: str = "") -> str:
    """**A file's receipt facts, under its row** (review fix R12S-7, 2026-12-01): one "Details ›"
    on the row's words' edge, its summary list opening across the table's whole width (R-DETAILS;
    the skill's §4: a key-value summary list, its key column 8–12em). Inside the narrow Acquired
    cell the list's key column left its values a few pixels at the display floor (1280 × 720),
    so they were cut, or broken a character a line ("98 / 8 / by / te / s"). "" with no facts.
    **The file's marks** (`marks_html`; KG K01 commit 5) stand before it, in view: a warning
    is never folded."""
    rows = _receipt_rows(item, role)
    if not rows:
        return ""
    return (f'<tr class="shep-ds-morerow"><td colspan="{_FILE_COLUMNS}">{marks}'
            f'<details class="shep-more shep-ds-rcpt"><summary>{r.e(r.DETAILS_WORD)}</summary>'
            f"{r.summary_list(rows)}</details></td></tr>")


def files_table_html(data: Mapping[str, Any], role: str, choices: Mapping[str, Any],
                     allowed: bool) -> str:
    """**Files (n)**: each kept file's digest (12 hex, Copy), release (`release_html`; the
    version it declares where it has none), check state and how it was acquired, its marks
    and its receipt's facts behind "Details ›" under its row (`_details_row`); a file with
    no receipt
    "○ Not checked" with **Check** (operator only), which makes re-checking it this role's
    part of the next Get, said so once chosen. A role whose folder the system refused says
    why, at its stage, with the next step (`Listing.unread`; N3 fix round 1, F2)."""
    files = role_files(data, role)
    name = ROLE_NAMES[role]
    chosen = (choices.get(role) or {}).get("sha256")
    body = []
    for item in files:
        version_html = release_html(role, item)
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
        more = _details_row(item, role, marks_html(data, role, item))
        joined = ' class="shep-ds-joined"' if more else ""
        body.append(f'<tr{joined}><td class="shep-nowrap">{digest}</td><td class="shep-nowrap">'
                    f'{version_html}</td><td>{check}</td><td>{_acquired_cell(item)}</td></tr>{more}')
    # A group title is a heading, so the shell's scroll cue can see it at a region's edge (R-CUE).
    title = (f'<h3 class="shep-ds-vt shep-ds-src-gt">Files <span class="shep-muted">({len(files)})'
             "</span></h3>")
    unread = (data.get("unread") or {}).get(role)
    if unread:
        # Its folder the system refused (N3 fix round 1, F2): why, at its stage, never "None yet".
        return f'<div class="shep-ds-versions">{title}{r.marked_line("error", unread)}</div>'
    if not files:
        job = data.get("job")
        busy = _running(job) and role in [i["role"] for i in _items(job)]
        return (f'<div class="shep-ds-versions">{title}<p class="shep-ds-what">'
                f"{r.e(NONE_YET_RUNNING if busy else NONE_YET)}</p></div>")
    head = ('<thead><tr><th scope="col">Digest</th>'
            f'<th scope="col" class="shep-nowrap">Version{help_button("ds-src-version", "Version")}</th>'
            f'<th scope="col" class="shep-nowrap">Check{help_button("ds-src-check", "Check")}</th>'
            '<th scope="col">Acquired</th></tr></thead>')
    return (f'<div class="shep-ds-versions">{title}<div class="shep-tbl-wrap">'
            f'<table class="shep-tbl shep-ds-files" aria-label="Files of {r.e(name)}">'
            f'{head}<tbody>{"".join(body)}</tbody></table></div></div>')


def failure_html(data: Mapping[str, Any], role: str) -> str:
    """**The latest job's failure for this role** (S6, as §5.6.1 changed it): "✕ Not kept."
    and why, then the ways forward (for an item an older record holds as a file sent from a
    browser, which is not retried, `UPLOAD_RETIRED`: add it from the import folder); how far the file got, the full reason, the addresses asked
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
    # Whole (LR2b: it was cut at 140 characters); a cause whose reason runs long has its
    # own short lead (`LEAD_BY_CAUSE`), the reason itself under Details › Why.
    lead = f"Not kept. {' '.join(str(said).split())}"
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
    # A reason that ends with its own next step says so (its item's ``steps``: a release item
    # whose one address answered, `acquire._as_asked`, `_status_step`), and no generic step is
    # added to it (KG K01 commit 5; K probe 2's R4, 2026-12-21: two steps were said). Any other
    # reason, a release item's among them (nothing listening, a destination refused, a store
    # that refused the write), takes the generic ways forward, as a url item's does (K01 part 2,
    # fix round 1, F4, 2026-12-21: a release item had none).
    # A release item's Retry asks its recorded address again, so its generic ways forward name
    # what changes its next fetch (K01 part 2, fix round 2, P3-3).
    own = bool(item.get("steps"))
    generic = (UPLOAD_RETIRED if sent else "" if own
               else NEXT_AFTER_RELEASE_FAILURE if choice.get("choice") == "release"
               else NEXT_AFTER_FAILURE)
    then = way_forward(cause, "add the file from the import folder" if sent else "retry") or generic
    return r.job_state_html("failed", lead, then=then, rows=rows,
                            keep=f"{job.get('job_id')}:{role}")


def choice_html(data: Mapping[str, Any], role: str, choices: Mapping[str, Any],
                allowed: bool) -> str:
    """The role's part of the next Get when it is not its configured source: the file picked
    in the import folder, or a kept file to check, with a link back to the configured
    source."""
    choice = choices.get(role) or {}
    method = choice.get("method")
    if method == "server_file":
        words = f"Chosen for the next Get: {choice.get('intake_name')}, from the import folder."
    elif method == "adopted":
        words = (f"Chosen for the next Get: the kept file "
                 f"{str(choice.get('sha256') or '')[:r.SHORT_HEX]}, checked where it is.")
    elif method == "release":
        # Where from and whether it is kept already is the Get line's (`release_line`).
        given = ", from the address given" if choice.get("url") else ""
        words = f"Chosen for the next Get: release {choice.get('release')}{given}."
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


def size_note(role: str, *, space: str = " ") -> str:
    """The size limit under the role's import-folder pick (T02.3; §4.2's decimal words), with
    what Add does: "Up to 1 GB. Copied, never moved, and checked as MONDO before it is
    kept." (`source_store.SIZE_LIMITS`: the one limit a download and an import-folder copy
    hold alike). `space` joins the limit's number and unit (`add_note`'s no-break space)."""
    size = r.size_words(SIZE_LIMITS[role]).replace(" ", space)
    return (f"Up to {size}. Copied, never moved, and checked as {ROLE_NAMES[role]} before it "
            f"is kept.")


def add_note(role: str) -> str:
    """**The line under the import folder's pick**: where its files come from, then the size
    limit and what Add does (`size_note`), each said once: "The import folder is on the
    server, set in Settings › Data locations. Up to 1 GB. Copied, never moved, and checked
    as MONDO before it is kept." The pick draws no label (`INTAKE_LABEL`). The limit's
    number and unit are joined by a no-break space: the line no longer starts with them, and
    "1 GB" broke as "1" / "GB" at the measure."""
    return f"{IMPORT_FOLDER_WHERE} {size_note(role, space=chr(0xA0))}"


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
        why = r.marked_line("error", _said(listing["problem"], data.get("roots") or []),
                            control=ADD_ID)
    elif not choices:
        # The line under it says the folder is on the server (`add_note`): each fact once.
        why = r.marked_line("neutral", r.need_words(
            f"place a {ROLE_NAMES.get(role, 'source')} file in the import folder first"),
            control=ADD_ID)
    elif value is None:
        why = r.marked_line("neutral", CHOOSE_A_FILE, control=ADD_ID)
    pick_update = {"choices": choices, "value": value, "interactive": bool(choices)}
    add_update = gated(ADD, allowed, interactive=value is not None)
    # The reason first, right under the control it dims (R-WHY), then where the files come
    # from and the limit.
    note = why + (f'<p class="shep-ds-sub2">{r.e(add_note(role))}</p>' if role in SOURCE_ROLES
                  else "")
    return pick_update, add_update, note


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
            said.append(refused_address_html(f"Line {number} is refused: {exc}", line))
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
         said: Optional[Mapping[str, Any]], pick: Any = None) -> List[Any]:
    """Every component a redraw writes, in `DRAWN`'s order, from the data read: the list,
    Get, Cancel download, the footer's line, the details, Add a file (shown with a usable
    folder), the import folder's pick, Add, its line, and what the primary does (`plan`)."""
    allowed = bool(access.get("allowed"))
    drawn = plan(data, override or {}, choices or {}, access or {})
    usable = not data.get("notice") and not data.get("problem")
    pick_update, add_update, add_note = add_state(data, role, pick, access or {})
    cancel = {"visible": bool(drawn.get("job_id")), **gated(CANCEL_DOWNLOAD, allowed,
                                                             interactive=drawn["cancel"])}
    return [
        roles_table_html(data, role, drawn["ticks"], choices or {}, ticks_on=drawn["ticks_on"]),
        gr.update(**gated(drawn["label"], allowed, interactive=drawn["interactive"])),
        gr.update(**cancel),
        foot_note_html(drawn, data, said),
        details_html(data, role, choices or {}, allowed),
        gr.update(visible=usable),
        gr.update(**pick_update),
        gr.update(**add_update),
        add_note,
        # Get a release… (KG K01 commit 5): shown with a role's details; operator only, its
        # lock and D8's phrase beside it for anyone else (the skill's §3).
        gr.update(visible=usable and role in SOURCE_ROLES),
        gr.update(**gated(GET_RELEASE, allowed)),
        "" if allowed else r.phrase_line("d8", control=REL_OPEN_ID, lock=True),
        drawn,
    ]


#: How many components `draw` writes.
DRAWN = 13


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
                    access: Mapping[str, Any], drafts: Mapping[str, str],
                    evt: gr.EventData, request: gr.Request) -> List[Any]:
    """**A button in the details** (D8 first): **Change source…** opens the source form in
    the details' place, with the role's draft or the addresses in effect; **Check** makes
    re-checking that kept file (by its digest) this role's part of the next Get and ticks
    it; **Use the configured source** takes that back. Starts nothing. **Change source…
    opens the form only while this view is shown** (`view`, as
    the click asked: in the selection group, after a view chosen before it): pressed on the
    details still drawn while another view's switch waited, it showed Sources' form in that
    view (the fix stage's F2)."""
    decision = operator_access(request)
    got = _event_data(evt)
    act = got.get("act")
    none = [gr.update()] * (2 + 5 + DRAWN + 1)
    if not decision.allowed or role not in SOURCE_ROLES:
        return none
    choices, override = dict(choices or {}), dict(override or {})
    form = [gr.update(), gr.update(), gr.update(), gr.update(), gr.update()]
    if act == "change" and view != VIEW:
        return none
    if act == "change":
        text = form_text(data, role, drafts or {})
        form = [True, gr.update(visible=False), gr.update(visible=True), form_head_html(role),
                gr.update(value=text)]
        return [choices, override, *form, *[gr.update()] * DRAWN, urls_check_html(text)]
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
    return [choices, override, *form, *draw(data, role, override, choices, access, None, None),
            gr.update()]


def _on_pick(data: Mapping[str, Any], role: Any, pick: Any, access: Mapping[str, Any]) -> List[Any]:
    """A file picked in the import folder: Add and its line follow it (reads nothing)."""
    _pick, add_update, note = add_state(data, role, pick, access or {})
    return [gr.update(**add_update), note]


def _on_add(data: Mapping[str, Any], role: Any, pick: Any, override: Mapping[str, bool],
            choices: Mapping[str, Any], access: Mapping[str, Any],
            request: gr.Request) -> List[Any]:
    """**Add** (D8 first): the picked import-folder file becomes this role's part of the next
    Get, ticked; nothing starts (§5.6.1 item 2). Only a file the listing offers is taken."""
    decision = operator_access(request)
    offered = [value for _label, value in intake_choices(data, role)] if role in SOURCE_ROLES else []
    if not decision.allowed or pick not in offered:
        return [gr.update(), gr.update(), *[gr.update()] * DRAWN]
    choices = {**(choices or {}), role: {"method": "server_file", "intake_name": pick}}
    override = {**(override or {}), role: True}
    return [choices, override, *draw(data, role, override, choices, access, None, pick)]


#: A release any configured source's release address takes, to ask whether it names one.
_ANY_RELEASE = "2000-01-01"


def needs_address(data: Mapping[str, Any], role: str) -> bool:
    """Whether a release of `role` needs its address given: the configured source names no
    release address (`release_address_now`; P2-3)."""
    return release_address_now(data, role, _ANY_RELEASE) is None


def release_state(data: Mapping[str, Any], role: Any, text: Any, url: Any,
                  access: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """**Get a release…'s fields, as typed**: the line under them (the release's format at all
    times; then what Choose needs, a refusal of what was typed by the rule the service applies,
    or what the Get will do, `release_line`) and Choose's update (the gated-button rule)."""
    from src.config.kg_sources import RELEASE_TEXT

    allowed = bool((access or {}).get("allowed"))
    release, given = str(text or "").strip(), str(url or "").strip()
    head = f'<p class="shep-ds-sub2">{r.e(RELEASE_FORMAT)}</p>'
    if role not in SOURCE_ROLES:
        return head, gated(CHOOSE, allowed, interactive=False)
    need = needs_address(data, role)
    said, ok = "", False
    if not release:
        said = r.marked_line("neutral", r.need_words("write the release to get first"),
                             control=REL_CHOOSE_ID)
    elif not RELEASE_TEXT.fullmatch(release):
        said = r.marked_line("error", "This is not a release: write it as YYYY-MM-DD.",
                             control=REL_CHOOSE_ID)
    elif need and not given:
        said = r.marked_line("neutral", r.need_words(
            "give the release's address: the configured source names no release address"),
            control=REL_CHOOSE_ID)
    else:
        address = release_address_now(data, role, release, given if need else None)
        said = release_refusal(data, role, address, control=REL_CHOOSE_ID) if address else ""
        if not said:
            said = (f'<p class="shep-ds-what shep-ds-relnote">'
                    f'{release_line(data, role, release, given if need else None)}</p>')
            ok = True
    return head + said, gated(CHOOSE, allowed, interactive=ok)


def _on_release_open(view: Any, data: Mapping[str, Any], role: Any, access: Mapping[str, Any],
                     request: gr.Request) -> list[Any]:
    """**Get a release…** (D8 first): its fields under it, empty, with the address field only
    where the configured source names no release address (D1.7); only while this view is
    shown. Starts nothing."""
    decision = operator_access(request)
    if not decision.allowed or view != VIEW or role not in SOURCE_ROLES or not data:
        return [gr.update()] * 5
    note, choose = release_state(data, role, "", "", access)
    return [gr.update(visible=True), gr.update(value=""),
            gr.update(value="", visible=needs_address(data, role)), gr.update(**choose), note]


def _on_release_input(data: Mapping[str, Any], role: Any, text: Any, url: Any,
                      access: Mapping[str, Any]) -> list[Any]:
    """The release or its address typed: the line under them and Choose (reads nothing)."""
    note, choose = release_state(data or {}, role, text, url, access)
    return [note, gr.update(**choose)]


def _on_release_choose(data: Mapping[str, Any], role: Any, text: Any, url: Any,
                       override: Mapping[str, bool], choices: Mapping[str, Any],
                       access: Mapping[str, Any], pick: Any, request: gr.Request) -> list[Any]:
    """**Choose** (D8 first): the release, checked by the service's own rules (``YYYY-MM-DD``,
    and the address the Get would use now), becomes this role's part of the next Get, ticked,
    as Add and Check make theirs; its fields close. Starts nothing: Get sends it to
    `source_acquisition.start`, which plans it again (D1.6)."""
    decision = operator_access(request)
    none = [gr.update(), gr.update(), *[gr.update()] * DRAWN, gr.update()]
    if not decision.allowed or role not in SOURCE_ROLES or not data:
        return none
    _note, choose = release_state(data, role, text, url, access)
    if not choose["interactive"]:
        return none
    choice: dict[str, Any] = {"method": "release", "release": str(text).strip()}
    if needs_address(data, role):
        choice["url"] = check_source_url(str(url).strip())
    choices = {**(choices or {}), role: choice}
    override = {**(override or {}), role: True}
    return [choices, override, *draw(data, role, override, choices, access, None, pick),
            gr.update(visible=False)]


def _on_release_close(view: Any) -> Any:
    """Close: Get a release…'s fields fold back under it (only while this view is shown)."""
    return gr.update(visible=False) if view == VIEW else gr.update()


#: After Choose or Close: the focus back on Get a release… once its fields are gone, so it
#: is never left on a control that is no longer drawn.
RELEASE_CLOSED_JS = """() => {
  var from = Date.now();
  var go = function () {
    var fields = document.getElementById('__FIELDS__');
    if (fields && fields.getClientRects().length && Date.now() - from < 5000) {
      requestAnimationFrame(go); return;
    }
    var b = document.getElementById('__OPENER__');
    if (b && b.getClientRects().length) { b.focus(); }
  };
  go();
}""".replace("__FIELDS__", REL_FIELDS_ID).replace("__OPENER__", REL_OPEN_ID)


def _request_items(drawn: Mapping[str, Any]) -> List[source_acquisition.RequestItem]:
    """The drawn batch as the service takes it: exactly the items the screen showed."""
    out = []
    for item in drawn.get("items") or []:
        method = item.get("method")
        out.append(source_acquisition.RequestItem(
            role=item["role"], method=method,
            url=item.get("url") if method in ("url", "release") else None,
            intake_name=item.get("intake_name") if method == "server_file" else None,
            sha256=item.get("sha256") if method == "adopted" else None,
            release=item.get("release") if method == "release" else None))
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
    (`plan`): `source_acquisition.start` with exactly its items, or `retry` of exactly the
    failed job it named. Started, what
    it gave its job (``spent``: the items submitted, for `_spend`; a Retry submits none of
    the reader's choices); refused, nothing spent, and the service's words stay beside Get
    until the next act. **It writes none of the selection's states**: it runs in the acts'
    group while the selection group goes on drawing (a tick, a Check, an Add), and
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
    words = ["Not retried: " + ", ".join(
        f"{ROLE_NAMES.get(role, role)} was a browser upload, which no longer exists, so add "
        "the file from the import folder"
        for role in sorted(again)) + "."] if again else []
    # A release item is got again from the address its Get recorded (K01 part 2, fix round 2,
    # F9: nothing said so, while the source in effect may have changed since).
    addresses = result.get("release_addresses") or {}
    words += [RETRIED_FROM.format(name=ROLE_NAMES.get(role, role),
                                  host=urlsplit(str(url)).hostname or str(url))
              for role in SOURCE_ROLES for url in [addresses.get(role)] if url]
    said = {"kind": "neutral", "words": " ".join(words)} if words else None
    return [spent, said]


def _spend(spent: Any, override: Mapping[str, bool], choices: Mapping[str, Any]) -> List[Any]:
    """**The batch Get started, spent from the selection as it is now** (in the Datasets
    selection group, after Get's step: `_on_get`'s ``spent``): each submitted role's tick
    and its choice go, where they still are what was submitted; a choice drawn while the
    service started the job (a tick, a Check, an Add) stays the reader's. Nothing started:
    nothing changes."""
    if not isinstance(spent, list):
        return [gr.update(), gr.update(), None]
    override, choices = dict(override or {}), dict(choices or {})
    for item in spent:
        role = item.get("role")
        submitted = {k: v for k, v in item.items() if k != "role"}
        if override.get(role) is not False:
            override.pop(role, None)
        if choices.get(role) == submitted:
            choices.pop(role)
    return [override, choices, None]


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
    """**Add a file** as the view wires it: its box, the import folder's pick, Add and its
    line."""

    box: Any
    pick: Any
    add: Any
    note: Any


def _add_group() -> AddGroup:
    """**Add a file**, in the details under the files: a file in the server's import folder,
    a pick, then Add, which makes it the role's choice for the next Get (§5.6.1 item 2). Its
    title over the pick bar alone: until 2026-12-02 a **From** choice stood between them
    (Import folder or This computer, the browser upload the owner's rule of 2026-12-01
    retired). The title heads the pick, which draws no label of its own: "File in the import
    folder" is its name for a screen reader (`INTAKE_LABEL`), and the line under the bar says
    where the folder is (`add_note`)."""
    with gr.Column(elem_classes=["shep-ds-form", "shep-ds-src-add"], elem_id="shep-ds-src-addbox",
                   visible=False) as box:
        plain_html(f'<h3 class="shep-ds-vt shep-ds-gt shep-ds-src-gt">{ADD_TITLE}</h3>',
                   elem_id="shep-ds-src-add-title", elem_classes=[GROUP_TITLE])
        # One bar: the pick and Add as one group (never apart), and the bar's note under it
        # (the skill's §2): why Add is dimmed, then where the files come from and the limit.
        with gr.Row(elem_classes=["shep-bar", "shep-ds-addbar"]):
            with gr.Row(elem_classes=["shep-grp", "shep-grp-grow", "shep-ds-addgrp"]):
                pick = gr.Dropdown(label=INTAKE_LABEL, show_label=False, choices=[], value=None,
                                   interactive=False, elem_id=INTAKE_ID,
                                   elem_classes=["shep-ds-pick"])
                add = gr.Button(ADD, variant="secondary", interactive=False, elem_id=ADD_ID,
                                scale=0)
            note = plain_html("", elem_id="shep-ds-src-add-note", elem_classes=["shep-bar-note"])
    return AddGroup(box=box, pick=pick, add=add, note=note)


class ReleaseGroup(NamedTuple):
    """**Get a release…** as the view wires it: its box, the opener and its phrase, its
    fields (the release, the address, Choose, Close) and their line."""

    box: Any
    opener: Any
    opener_note: Any
    fields: Any
    text: Any
    url: Any
    choose: Any
    close: Any
    note: Any


def _release_group() -> ReleaseGroup:
    """**Get a release…** (KG K01 commit 5, D1.7), in the details under the files, before Add
    a file: the opener, and under it, once opened, the release (and, where the configured
    source names no release address, the address), Choose and Close in one bar, and the
    bar's line (`release_state`)."""
    with gr.Column(elem_classes=["shep-ds-form", "shep-ds-src-rel"], elem_id="shep-ds-src-relbox",
                   visible=False) as box:
        with gr.Row(elem_classes=["shep-bar", "shep-ds-relopen"]):
            with gr.Row(elem_classes=["shep-grp"]):
                opener = gr.Button(GET_RELEASE, variant="secondary", elem_id=REL_OPEN_ID, scale=0)
                opener_note = plain_html("", elem_id="shep-ds-src-rel-open-note",
                                         elem_classes=["shep-beside"])
        with gr.Column(visible=False, elem_id=REL_FIELDS_ID, elem_classes=["shep-ds-relfields"]) as fields:
            with gr.Row(elem_classes=["shep-bar", "shep-ds-relbar"]):
                with gr.Row(elem_classes=["shep-grp"]):
                    text = gr.Textbox(label=RELEASE_LABEL, max_lines=1, elem_id=REL_TEXT_ID,
                                      elem_classes=["shep-w-name"])
                    url = gr.Textbox(label=ADDRESS_LABEL, max_lines=1, visible=False,
                                     elem_id=REL_URL_ID, elem_classes=["shep-w-path"])
                with gr.Row(elem_classes=["shep-grp", "shep-ds-relacts"]):
                    choose = gr.Button(CHOOSE, variant="secondary", interactive=False,
                                       elem_id=REL_CHOOSE_ID, scale=0)
                    close = gr.Button(CLOSE, variant="secondary", elem_id=REL_CLOSE_ID, scale=0)
            note = plain_html("", elem_id="shep-ds-src-rel-note", elem_classes=["shep-bar-note"])
    return ReleaseGroup(box=box, opener=opener, opener_note=opener_note, fields=fields, text=text,
                        url=url, choose=choose, close=close, note=note)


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
            note = plain_html("", elem_id="shep-ds-src-note", elem_classes=["shep-beside"])
    with gr.Column(visible=False, elem_classes=["shep-panel", "shep-sized", "shep-ds-details-panel"],
                   elem_id="shep-ds-src-side") as side:
        plain_html(f'<div class="shep-panel-hd"><h2>{DETAILS_TITLE}</h2></div>',
                   elem_id="shep-ds-src-side-hd")
        with gr.Column(elem_classes=["shep-ds-scroll", "shep-ds-src-bd"], elem_id="shep-ds-src-side-body"):
            details = plain_html(details_html({}, None, {}, False), elem_id="shep-ds-src-details",
                                 js_on_load=_DETAILS_JS)
            rel = _release_group()
            adding = _add_group()
            add_box, pick, add, add_note = adding.box, adding.pick, adding.add, adding.note
    with gr.Column(visible=False, elem_classes=["shep-panel", "shep-sized", "shep-ds-details-panel"],
                   elem_id="shep-ds-src-form") as form:
        form_head = plain_html(form_head_html(None), elem_id="shep-ds-src-form-hd")
        with gr.Column(elem_classes=["shep-ds-scroll", "shep-ds-form"], elem_id="shep-ds-src-fields"):
            urls = gr.Textbox(label=URLS_LABEL, lines=MAX_URLS_PER_ROLE, max_lines=MAX_URLS_PER_ROLE,
                              elem_id=URLS_ID, elem_classes=["shep-w-path"])
            urls_note = plain_html("", elem_id="shep-ds-src-urls-note")
        # The shared action foot (`style.py`, PLAN's DR-8): Save and what it was answered one
        # group, the words beside Save only while they are one line, else on a line of their
        # own under it (the layout pass measures them; a warning of BACKLOG 83 is more than a
        # line); Close, navigation only, a group of its own after them.
        with gr.Row(elem_classes=["shep-panel-ft", "shep-bar"]):
            with gr.Row(elem_classes=["shep-grp"]):
                save = gr.Button(SAVE, variant="secondary", elem_id=SAVE_ID, scale=0)
                save_note = plain_html("", elem_id="shep-ds-src-save-note",
                                       elem_classes=["shep-beside"])
            with gr.Row(elem_classes=["shep-grp"]):
                close = gr.Button(CLOSE, variant="secondary", elem_id="shep-ds-src-close",
                                  scale=0)

    drawn_outputs = [table, get, cancel, note, details, add_box, pick, add, add_note, rel.box,
                     rel.opener, rel.opener_note, drawn]
    assert len(drawn_outputs) == DRAWN

    def _redraw(view, role, override_, choices_, access, said_, pick_):
        """The view drawn from a fresh read (an opening, a switch to it, a poll's hand-off,
        the read after an act), in the Datasets selection group; nothing while another view
        is shown."""
        if view != VIEW:
            return [gr.update()] * (3 + DRAWN)
        data = read_sources(operator=bool((access or {}).get("allowed")))
        shown = selected_role(data, role)
        return [data, shown, data["seen"],
                *draw(data, shown, override_, choices_, access or {}, said_, pick_)]

    redraw = {"fn": _redraw,
              "inputs": [host.view, role_state, override, choices, host.access, said, pick],
              "outputs": [data_state, role_state, seen, *drawn_outputs],
              "show_progress": "hidden", **host.selection}

    def _on_row(data, role, override_, choices_, access, said_, opened, text, drafts_,
                evt: gr.EventData):
        """A role chosen in the list: its details and its Add a file, and, with the source
        form open, the form for that role (the draft left kept, the role's own draft or
        addresses shown, A03)."""
        key = _event_data(evt).get("key")
        if key not in SOURCE_ROLES or not data:
            return [gr.update()] * (1 + DRAWN + 5)
        drafts_ = dict(drafts_ or {})
        form_updates = [gr.update(), gr.update(), gr.update(), gr.update()]
        if opened and role in SOURCE_ROLES and key != role:
            if _unsaved(data, role, text):
                drafts_[role] = str(text or "")
            shown = form_text(data, key, drafts_)
            form_updates = [drafts_, form_head_html(key), gr.update(value=shown),
                            urls_check_html(shown)]
        # Get a release…'s fields are the role's they were opened for: another role closes them.
        fields = gr.update(visible=False) if key != role else gr.update()
        return [key, fields, *draw(data, key, override_, choices_, access or {}, said_, None),
                *form_updates]

    table.click(_on_row, inputs=[data_state, role_state, override, choices, host.access, said,
                                 form_open, urls, drafts],
                outputs=[role_state, rel.fields, *drawn_outputs, drafts, form_head, urls,
                         urls_note],
                show_progress="hidden", trigger_mode="multiple", **host.selection) \
        .then(lambda data, role, text: save_note_html(data, role, text),
              inputs=[data_state, role_state, urls], outputs=[save_note], show_progress="hidden")
    table.select(_on_tick, inputs=[data_state, override, choices, host.access, drawn],
                 outputs=[override, table, get, note, drawn, said], show_progress="hidden",
                 trigger_mode="multiple", **host.selection)
    details.click(_on_details_act, inputs=[host.view, data_state, role_state, override, choices,
                                           host.access, drafts],
                  outputs=[choices, override, form_open, side, form, form_head, urls,
                           *drawn_outputs, urls_note],
                  show_progress="hidden", trigger_mode="multiple", **host.selection) \
        .then(lambda data, role, text: save_note_html(data, role, text),
              inputs=[data_state, role_state, urls], outputs=[save_note], show_progress="hidden")
    picked(pick)(_on_pick, inputs=[data_state, role_state, pick, host.access],
                 outputs=[add, add_note], show_progress="hidden")
    # Get a release… (KG K01 commit 5): open, type, Choose (the role's part of the next Get), Close.
    rel.opener.click(_on_release_open, inputs=[host.view, data_state, role_state, host.access],
                     outputs=[rel.fields, rel.text, rel.url, rel.choose, rel.note],
                     show_progress="hidden", **host.selection)
    for field in (rel.text, rel.url):
        field.input(_on_release_input, inputs=[data_state, role_state, rel.text, rel.url,
                                               host.access],
                    outputs=[rel.note, rel.choose], show_progress="hidden",
                    trigger_mode="always_last")
    rel.choose.click(_on_release_choose, inputs=[data_state, role_state, rel.text, rel.url,
                                                 override, choices, host.access, pick],
                     outputs=[choices, override, *drawn_outputs, rel.fields],
                     show_progress="hidden", **host.selection) \
        .then(None, js=RELEASE_CLOSED_JS, queue=False)
    rel.close.click(_on_release_close, inputs=[host.view], outputs=[rel.fields],
                    show_progress="hidden", **host.selection) \
        .then(None, js=RELEASE_CLOSED_JS, queue=False)
    add.click(_on_add, inputs=[data_state, role_state, pick, override, choices, host.access],
              outputs=[choices, override, *drawn_outputs], show_progress="hidden",
              **host.selection).then(**ctx.chip_refresh)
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
              outputs=[override, choices, spent], show_progress="hidden",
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

    def _after_save(view, role, override_, choices_, access, said_, pick_, done):
        """The read after a Save, so the details and the form's 'not saved' say what is in
        effect now."""
        if not done:
            return [gr.update()] * (3 + DRAWN)
        return _redraw(view, role, override_, choices_, access, said_, pick_)

    saved.change(_after_save, inputs=[host.view, role_state, override, choices, host.access, said,
                                      pick, saved],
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
/* A quantity with its number (the skill's §4): the bar (`renderers.progress_bar_html`) is the
   shared sheet's ``.shep-ds-prog``. */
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
/* A group title sits 4 px over the field it heads (the skill's §2: below a heading 4 px, 8 px
   or less inside a group): its block gives 4 px of the column's 8 px gap back, so the field's
   label starts 6.5 px under the title's words. (The lane's review PD-4, 2026-12-02: 10.5 px,
   off the scale, Add a file's title right over its pick's label once From was retired, and the
   build form's two titles alike.) Only the block: Gradio gives an HTML's inner box its classes too. */
{_PAGE} .block.{GROUP_TITLE} {{ margin-bottom: calc(var(--shep-space-1) - var(--shep-space-2)) !important; }}
{_PAGE} .shep-ds-choice {{ max-width: var(--shep-measure); }}
{_PAGE} .shep-ds-src-bd {{ gap: 0 !important; }}
{_PAGE} #shep-ds-src-details .shep-panel-bd {{ padding-bottom: 0; }}
{_PAGE} .shep-ds-src-add {{ padding-top: var(--shep-space-3) !important; }}
{_PAGE} .shep-ds-addbar {{ align-items: flex-end !important; justify-content: flex-start !important; }}
/* The pick and Add one group, the pick as wide as a name (R-WIDTH), on the panel's edge. */
{_PAGE} .shep-ds-addgrp {{ --shep-grp-basis: 24rem; max-width: 36rem; }}
{_PAGE} .shep-ds-addgrp > .form {{ flex: 1 1 auto !important; min-width: 0 !important; }}
{_PAGE} .shep-ds-addbar .block {{ padding-inline: 0 !important; margin-inline: 0 !important; }}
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
/* A file's marks (KG K01 commit 5): lines under its row, before its "Details ›", at the measure. */
{_PAGE} .shep-ds-mark {{ max-width: var(--shep-measure); }}
{_PAGE} .shep-ds-mark + .shep-ds-mark {{ margin-top: 2px; }}
/* Get a release…: the opener a group of its own under the files, its fields' bar as Add's. */
{_PAGE} .shep-ds-src-rel {{ padding-top: var(--shep-space-3) !important; }}
{_PAGE} .shep-ds-relbar {{ align-items: flex-end !important; justify-content: flex-start !important; }}
{_PAGE} .shep-ds-relbar .block, {_PAGE} .shep-ds-relopen .block {{
  padding-inline: 0 !important; margin-inline: 0 !important;
}}
"""


__all__ = [
    "ADD",
    "GET_RELEASE",
    "file_release",
    "marks_html",
    "release_html",
    "declared_html",
    "release_line",
    "release_state",
    "ALLOWED_HOSTS_REF",
    "CANCEL_DOWNLOAD",
    "CHANGE_SOURCE",
    "DETAILS_NONE",
    "DETAILS_TITLE",
    "FORM_TITLE",
    "FROM_CONFIGURED",
    "GET",
    "GROUP_TITLE",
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
    "add_note",
    "unfetched_html",
    "urls_check_html",
]
