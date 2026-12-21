"""
Package export and import: the pieces Datasets › Workspaces and Models share
============================================================================
`docs/working/packages/SPEC.md` §E (the UI), as amended by §I.6 and settled by
§I.12 (lane P5-0, 2026-12-02): a **package** is a folder the server writes into
the transfer folder (Datasets' **Export…**, Models' **Export with its
workspace…**) or reads from it (**Import package…**). Both pages draw the same
export form, the same export job and its ends, and Datasets draws the import
job; so their words, their help, how a job is read and how each of them is drawn
are here, once, and the pages only place them.

**What is here**: every word constant of E.12, I.6.6 and I.12 (each pinned by
`tests/unit/test_webui_packages.py`); the help topics (`TOPIC_HELP`, registered
once by the shell beside the shared renderers' own, each within
`help.TEXT_BUDGET`); the job readers (`read_job`, `read_export_job`) and what a
job's record says (its stages, its refusal, its counts); and the pure HTML
builders: the export form's rows and lines (`what_goes_html`, `sources_box`,
`ancestors_box`, `results_box`, `size_row`, `transfer_row`, `name_note_html`,
`export_need`), the jobs as they run (`running_html`, `cancel_words`) and as they
end (`export_done_html`, `export_ended_html`, `import_done_html`,
`import_ended_html`). Each builder reads the service's answers
(`src.api.services.packages`: `ExportPlan`, `FolderFacts`; a job as
`TrainingManager.last_job` gives it), escapes every value it reads, names a
folder by its token (`workspaces.server_words`, ``<transfer>``) and never by its
path, and returns HTML wrapped in ``.shep-pk`` (`style.SHELL_CSS`'s package
pieces), so it reads alike on both pages.

**What is not here**: no Gradio component and no handler. The pages make their
own (a box is their `gr.Checkbox` with `ANCESTORS_LABEL`, a name their
`gr.Textbox`), place these builders between them, and check D8 first in every
handler (`operator_access`, drawn with `chips.gated`). **No package byte passes
through the browser**: a form names a package, a workspace and a model by their
listed names, and the service resolves them.

**How a job is said** (E.3, E.6, I.3.7, I.12 items 20 and 27): its stages by
`renderers.stage_list_html`, the current one's bytes and bar under it; an end
by `renderers.job_state_html`, its lead, the consequence, the next step, and
Stage, Why and Job behind "Details ›". The next step is chosen by the
refusal's reason, which the job records (`package_transfer.REFUSAL_ITEM`,
`record_refusal`), never by its words; a job that recorded none (an older one,
an I/O error) gets the consequence alone. A retry is primary only for a passing
cause (cancelled, interrupted), secondary otherwise (`retry_primary`).

Module: src/webui/components/package_panel.py
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from src.api.services import packages
from src.api.services.training_manager import INPUTS_WORKSPACES_ROOT, training_manager
from src.config import server_settings
from src.config.kg_sources import ROLE_NAMES, SOURCE_ROLES
from src.config.system_refusals import NEXT_STEP
from src.evaluation.caveats import TASK_NAMES
from src.evaluation.package_transfer import REFUSAL_ITEM
from src.kg.package_format import package_name_problem
from src.kg.source_store import READ_REFUSED, way_forward
from src.utils.file_modes import size_words
from src.webui.components import build_form as bf
from src.webui.components import renderers as r
from src.webui.components.chips import gated
from src.webui.components.sources_view import SLOTS_CLOSED
from src.webui.components.workspaces import (
    own_sentences,
    path_roots,
    redact_server,
    server_words,
    setting_notice,
)

# =============================================================================
# Words (E.12, I.6.6, I.12)
# =============================================================================
#: The openers (E.1, E.4, E.7).
IMPORT = "Import package…"
EXPORT = "Export…"
EXPORT_MODEL = "Export with its workspace…"
#: Each panel's title and the words at its header's right (E.2, E.3, E.5, E.6, E.7; I.12
#: item 11: the job in Models' aside takes the export job's header).
IMPORT_TITLE = "Import package"
IMPORT_SIDE = "from the transfer folder"
EXPORT_TITLE = "Export workspace"
EXPORT_SIDE = "the selected one"
EXPORT_MODEL_TITLE = "Export with its workspace"
EXPORT_MODEL_SIDE = "the selected model"
IMPORT_JOB_TITLE = "Package import"
IMPORT_JOB_SIDE = "the latest import"
EXPORT_JOB_TITLE = "Package export"
EXPORT_JOB_SIDE = "the latest export"
#: The buttons.
IMPORT_GO = "Import package"
EXPORT_GO = "Export package"
IMPORT_AGAIN = "Import again"
EXPORT_AGAIN = "Export again"
CANCEL_IMPORT = "Cancel import"
CANCEL_EXPORT = "Cancel export"
CLOSE = "Close"
LOOK_AGAIN = "Look again"
#: A complete package chosen keeps its table row, and this link brings the others back (I.12
#: item 17).
CHOOSE_ANOTHER = "Choose another"
#: An import that added models closes its lead with the way to them (I.12 item 25).
SHOW_IN_MODELS = "Show it in Models ›"
SHOW_THEM_IN_MODELS = "Show them in Models ›"
#: Labels and headings.
SOURCES_LABEL = "Include the source files"
NAME_LABEL = "Package name"
TARGET_LABEL = "Workspace name"
ADDS_HERE = "What it adds here"
PACKAGES_TITLE = "Packages"
CHOSEN = "Chosen package"
EXPORTING = "Exporting"
IMPORTING = "Importing"
ANCESTORS_LABEL = "Include the runs it was trained from"
RESULTS_LABEL = "Include its test results and test data"
IMPORT_RESULTS_LABEL = "Add its test results and test data"
#: The name field's note: the build's, as E.2 and E.5 say (one rule for a name a package or a
#: workspace takes).
NAME_NOTE = bf.NAME_NOTE

#: The fixed sentences of the forms (E.2, E.5; I.12 items 18 and 30: the model form keeps no
#: closing note, its Workspace row says that the workspace always goes).
EXPORT_NOTE = ("Each file is copied, read back and checked. No evaluation data or patient data "
               "goes in.")
IMPORT_NOTE = "Every file is checked again on this server before anything is added."
IMPORT_NOTE_CHOSEN = "Nothing is copied until you import. " + IMPORT_NOTE
#: The package list's line, said only while none is chosen (I.12 item 18).
LIST_LINE = "Choose one to see what it adds here. Nothing is copied until you import."
#: The jobs as they run (E.3, E.6) and Cancel's note (I.12 item 28: the import's by its stage).
IMPORT_RUNNING = ("It runs on the server: leaving or refreshing this page does not stop it. Keep "
                  "the drive plugged in until it ends.")
EXPORT_RUNNING = ("It runs on the server: leaving or refreshing this page does not stop it. The "
                  "package appears in the folder only once it is whole.")
CANCEL_EXPORT_NOTE = "Removes its unfinished files. No package is written."
CANCEL_IMPORT_NOTE = "Removes its unfinished files. Nothing has been added yet."
#: The ends (E.3, E.6; I.12 items 20, 26 and 27).
EJECT = "Eject the drive on the server's desktop before unplugging it."
OWN_DISK_DONE = "It is on this server's own disk."
NEXT_SERVER_LEAD = "Then, on the other server: "
NEXT_SERVER_PLACE = "Datasets › Import package…"
NEXT_SERVER = NEXT_SERVER_LEAD + NEXT_SERVER_PLACE
#: The other server's step as a numbered step after the eject step (review UX-13).
NEXT_SERVER_STEP = "On the other server: " + NEXT_SERVER_PLACE
NO_PACKAGE_WRITTEN = "No package was written."
NOTHING_ADDED = "Nothing was added."
DAMAGED_NEXT = "Export it again onto the drive on the server it came from."
RESULTS_NEXT = "Import it again with its test results left out, or update this server."
LEFT_ON_DRIVE = "A hidden unfinished folder, removed at the next export."
#: Export again's form names the model the ended export recorded, never the selection (BACKLOG
#: 98; Codex's recheck of 36c4f4d, item 4): its heading, and the Model row's last line where that
#: model's plan cannot be read here now (its workspace or its file not listed, or their list not
#: read). The heading says what the button does, never that it is doing it (the review of
#: 0b1ce7c, RV-1: "Retrying the previous export" stood over a cancelled export and over a dimmed
#: Export again); the last line says what cannot be checked, its whole run, as the plan's line
#: says what goes, and the line under Export again says why (RV-2).
RETRYING = "Export again retries the previous export"
RETRY_UNVERIFIED = "Its whole run cannot be verified here now"
#: The own-disk warnings, led by their consequence (I.12 item 21; `data_locations.OWN_DISK`
#: stays Settings' words).
OWN_DISK_EXPORT = "Not on a drive: the package stays on this server's own disk."
OWN_DISK_IMPORT = "Not on a drive: the transfer folder is on this server's own disk."
#: The import form's empty states by cause, each one next step, then Look again on a line of
#: its own (I.12 items 15 and 29).
EMPTY_DRIVE = "No package is in this drive's transfer folder."
EMPTY_DRIVE_NEXT = "On the other server, export into its transfer folder on this drive."
EMPTY_OWN_DISK = "No package is in the transfer folder."
EMPTY_OWN_DISK_NEXT = "Plug in the drive the package is on."
NOT_PACKAGES_NEXT = ("A package may be inside it: set the transfer folder to that folder in "
                     "Settings › Data locations.")
#: The lines of Models' two boxes and the import's box (I.6.1, I.6.3, I.6.6; I.12 items 24 and
#: 30). The status mark is drawn by `renderers.marked_line`, never written into the words.
ANCESTORS_LEFT_OUT = "Left out: the other server cannot fine-tune, continue or branch from them."
#: The chosen file's best weights in a run that does not go (the owner's D3 of 2026-12-06:
#: allowed, said with the file and its run, and what that costs there): the lead, then each
#: continuation of the other server behind its Details › (the review of ce5406a: the skill's
#: message shape). Continue (resume or extend) is refused there, never run from other weights
#: (`run_plan._locate_best_weights` and `train_model.plan_from_parent`, by the file's digest);
#: Branch, and Fine-tune from a base, start from the model's own weights (`read_branch_parent`,
#: `read_finetune_parent`). A fine-tuned model is no Fine-tune's parent on any server
#: (`record.finetune_parent_problem`), so Fine-tune is named for a base alone.
BEST_WEIGHTS_LEFT_OUT = ("Continuing this model will be refused there: its best weights, {file} in "
                         "{run}, stay here.")
BEST_WEIGHTS_CONTINUE = "Refused there: never run from other weights"
BEST_WEIGHTS_OWN = "Not affected: it starts from the model's own weights"
#: The import's line (Datasets' Trained from row), the file and its run named as the export's.
BEST_WEIGHTS_HERE = ("Continuing this model will be refused here: its best weights, {file} in "
                     "{run}, are not here.")
BASE_ELSEWHERE = ("Its base is in workspace {workspace}: the other server cannot fine-tune, "
                  "continue or branch from it.")
BASE_MODEL = "Nothing: it is a base model"
#: The duty line (the owner's D4 of 2026-12-06): what goes is processed test data, which can hold
#: case-level information although a supplied version's case source never goes. Never called
#: anonymised or de-identified: leaving the case source out is not that.
RESULTS_DUTY = ("Its processed test data may hold case-level information. Keeping it safe is the "
                "hospital's and your responsibility.")
RESULTS_DUTY_HERE = ("Its processed test data may hold case-level information. Keeping it safe here "
                     "is the hospital's and your responsibility.")
RESULTS_OFF = "They stay on this server."
RESULTS_LEFT_OUT = "Left out: the model is imported without them."
NO_RESULTS_HERE = "No test results are kept here for the models it carries."
#: A test result that stays here, by its cause (`CarriedResults.staying`, the export's item).
STAYING_WORDS = {"not_kept": "it has no kept report", "unchecked": "it does not pass its checks"}
#: A generation not on this server (I.4, I.6.4; I.12 items 12 and 32).
NOT_HERE = "Not on this server"
CHECKED_CARRIED = "When it was imported"
CHECKED_RECORDED = "Not checked: as the package recorded it"
BASE_TASK = "Base model"
NO_TASK = "Task not recorded"
#: A package's state in the folder (E.2's State column), and a row whose record was not read
#: (I.12 item 6).
STATE_WORDS = {"complete": ("ok", "Complete"), "incomplete": ("error", "Incomplete"),
               "unreadable": ("error", "Not readable"), "newer": ("error", "Newer format")}
NOT_READ = "Not read"
#: **Owner question PKM-07's default** (I.12): the transfer folder is shown by its drive's name
#: and its own, never by a path. A one-line change: False shows its free space alone.
SHOW_FOLDER_NAMES = True


def not_packages_words(count: int) -> str:
    """The import form's line before the names of the folders that are not packages (I.12 item
    15): "1 folder in it is not a package:", "3 folders in it are not packages:"."""
    if count == 1:
        return "1 folder in it is not a package:"
    return f"{count} folders in it are not packages:"


def not_in_it_words(count: int) -> str:
    """The import's Trained from row (I.12 item 24): what the runs the package does not carry
    cost here, the singular's pronoun its own (review UX-10)."""
    if count == 1:
        return "1 earlier run is not in it: it cannot be trained from here."
    return f"{count} earlier runs are not in it: they cannot be trained from here."


def task_words(stage: Any, task: Any) -> str:
    """**A generation's task in words** (I.4, I.12 item 12): "Base model" for a base, "Disease
    model" and so on for a task (`caveats.TASK_NAMES`), "Task not recorded" when the record
    names neither."""
    if task in TASK_NAMES:
        return f"{TASK_NAMES[task]} model"
    return BASE_TASK if stage == "base" else NO_TASK


# =============================================================================
# Help (E.10, I.6.2; I.12 items 14 and 30), each within `help.TEXT_BUDGET`
# =============================================================================
#: ``{key: (title, text)}``, registered once by the shell (`shell.build_shell`, beside
#: `renderers.RENDERER_HELP`): both pages draw their ⓘ by key (`help.help_button`).
TOPIC_HELP: Dict[str, Tuple[str, str]] = {
    "datasets-package": (
        "Package",
        "A folder the server writes or reads to move a workspace, its models and source files.\n"
        "- Every file is checked again on the server that imports it.\n"
        "- Test results go only from Models, when their box is ticked.\n"
        "- Eject the drive on the server's desktop before unplugging it.\n"
        "- Settings › Data locations shows the transfer folder's full path.\n"
        "Ref: shepherd-package/1, SHEPHERD_TRANSFER_DIR"),
    "datasets-package-state": (
        "State",
        "Whether the package in the folder is whole, judged without opening its files.\n"
        "Complete: every file it lists is there, at its size.\n"
        "Incomplete: a file is missing or short. Copy the package again.\n"
        "Not readable: its record or one of its files cannot be taken.\n"
        "Newer format: made by a newer version of SHEPHERD."),
    "datasets-import-results": (
        "Test results and test data",
        "Ticked, its test results and test data are added to the results registry here.\n"
        "- Its processed test data may hold case-level information.\n"
        "- Keeping it safe here is the hospital's and your responsibility.\n"
        "- Unticked, the model is imported without them and they stay on the drive.\n"
        "Ref: SHEPHERD_REGISTRY"),
    "models-export-ancestors": (
        "Runs it was trained from",
        "Unticked, the runs it was trained from stay here, and show grey there.\n"
        "- The other server cannot fine-tune, continue or branch from a run left out.\n"
        "- Continuing this model is refused there if its best weights are in one.\n"
        "- Ticked, each of those runs travels whole, and the package is larger."),
    "models-export-results": (
        "Test results and test data",
        "Ticked, processed test data that may hold case-level information leaves here.\n"
        "- Once exported, keeping it safe is the hospital's and your responsibility.\n"
        "- Its test results go with it, with the rank of each case.\n"
        "- Its reports also name the folders on this server where they were measured.\n"
        "- Without a results registry there, the rest is imported without them.\n"
        "Ref: SHEPHERD_REGISTRY"),
    "models-not-here": (
        "Not on this server",
        "A run this model was trained from, recorded by the package it came in.\n"
        "- Its files are not on this server, so it cannot be chosen or loaded.\n"
        "- Its link to the run under it is checked against that run's own file.\n"
        "- Runs the package did not carry are as the exporting server recorded them."),
}


# =============================================================================
# The jobs as their records say them
# =============================================================================
#: The runner's two package job types.
EXPORT_KIND = packages.EXPORT_KIND
IMPORT_KIND = packages.IMPORT_KIND
KINDS = (EXPORT_KIND, IMPORT_KIND)
#: A job that holds the data slot, and one that ended without its package published.
_BUSY = ("starting", "running", "stopping")
_UNFINISHED = ("failed", "cancelled", "interrupted")


def job_roots(job: Optional[Mapping[str, Any]]) -> List[Tuple[str, str]]:
    """**The server folders a package job's words may name**, longest first: the dashboard's
    (`workspaces.path_roots`) and the ones its record names (the transfer folder, the workspaces
    root, the source files folder and the results registry it was started against), each
    shown by its token (``<transfer>``), never by its path (E.0)."""
    roots = list(path_roots())
    inputs = _inputs(job)
    for key, token in (("transfer_dir", "<transfer>"), (INPUTS_WORKSPACES_ROOT, "<workspaces>"),
                       ("sources_dir", "<sources>"), ("registry", "<registry>")):
        if isinstance(inputs.get(key), str) and inputs[key]:
            roots.append((inputs[key], token))
    return sorted(roots, key=lambda pair: -len(pair[0]))


def _with_roots(job: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if job is None:
        return None
    job = dict(job)
    job["roots"] = job_roots(job)
    return job


def read_export_job() -> Optional[Dict[str, Any]]:
    """**The runner's latest package export** (`TrainingManager.last_job`: memory, else its
    newest record), with the folders its words may name (``roots``); None before any. Models'
    aside draws it; read again at every drawing, so the browser holds no job."""
    return _with_roots(training_manager.last_job(EXPORT_KIND))


def read_job() -> Optional[Dict[str, Any]]:
    """**The latest package job of either kind**, the newer by its start: what Datasets'
    package panel draws, whichever page started it (E.7)."""
    found = [job for job in (training_manager.last_job(kind) for kind in KINDS) if job]
    if not found:
        return None
    return _with_roots(max(found, key=lambda job: (str(job.get("started") or ""),
                                                   str(job.get("job_id") or ""))))


def _inputs(job: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    inputs = (job or {}).get("inputs")
    return inputs if isinstance(inputs, Mapping) else {}


def _progress(job: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    progress = (job or {}).get("progress")
    return progress if isinstance(progress, Mapping) else {}


def _items(job: Optional[Mapping[str, Any]]) -> Mapping[str, Mapping[str, Any]]:
    items = _progress(job).get("items")
    return {str(key): value for key, value in items.items()
            if isinstance(value, Mapping)} if isinstance(items, Mapping) else {}


def busy(job: Optional[Mapping[str, Any]]) -> bool:
    """A job that holds the data slot: starting, running or stopping."""
    return bool(job) and job.get("status") in _BUSY


def published(job: Optional[Mapping[str, Any]]) -> bool:
    """Done: completed, or interrupted after its publish (complete, §4.4)."""
    status = (job or {}).get("status")
    return bool(job) and (status == "completed"
                          or (status == "interrupted" and bool(job.get("after_publish"))))


def unfinished(job: Optional[Mapping[str, Any]]) -> bool:
    """Ended without its package published: failed, cancelled, or interrupted before it."""
    return bool(job) and job.get("status") in _UNFINISHED and not published(job)


def shown_key(job: Optional[Mapping[str, Any]]) -> Optional[str]:
    """**What a Close of the job drawn dismisses**, both pages' one key (review UX-7, P5-R3):
    the job's run while it runs (``"<job id>:running"``), its end once it ended
    (``"<job id>:ended"``); None for no job. A run closed is not its end: the end of a job
    closed while it ran can still come back, so the eject step and a failure are read."""
    job_id = (job or {}).get("job_id")
    if not job_id:
        return None
    return f"{job_id}:{'running' if busy(job) else 'ended'}"


def closing(closed: Any, shown: Any) -> Dict[str, str]:
    """**The tab's Close record with `shown` put away** (a `shown_key`; review RC-N1): one
    entry per job, its id to the phase closed, so a Close or a publish of one job leaves what
    was closed of another standing. Datasets settles the latest package job of either kind and
    Models the latest export: a record of one slot let a Close on one page bring back an end
    the reader had closed on the other. A later phase of a job replaces that job's entry only;
    anything that is no job's display leaves the record as it was. A new record each time (the
    one given is never changed); it grows by one entry per job closed in the tab."""
    record = ({str(key): str(value) for key, value in closed.items()}
              if isinstance(closed, Mapping) else {})
    job_id, colon, phase = shown.rpartition(":") if isinstance(shown, str) else ("", "", "")
    if job_id and colon and phase:
        record[job_id] = shown
    return record


def dismissed(job: Optional[Mapping[str, Any]], closed: Any) -> bool:
    """**Whether the reader closed `job` as it is now** in this browser tab, on either page:
    `closed` is the session's one record of what Close put away (`PageContext.package_closed`,
    written by `closing`: each job's id to its `shown_key`), so Close on Models dismisses that
    end on Datasets too, and an opening, a pick or the tick never brings it back."""
    key = shown_key(job)
    return bool(key) and isinstance(closed, Mapping) \
        and closed.get(str((job or {}).get("job_id"))) == key


def job_foot(job: Mapping[str, Any], *, allowed: bool, control: str) -> Tuple[Dict[str, Any], str]:
    """**The running job's footer, both pages' one** (E.3, E.6 as settled; review UX-12):
    Cancel import or Cancel export (`chips.gated`: locked for a request D8 refuses, dimmed
    while a cancel is under way) and its words, the shared action foot's (beside it while one
    line holds both, else under it; Close, navigation only, after them in a group of its own:
    the job goes on, "Show it ›" brings it back): D8's phrase keyed to Cancel (`control`), or
    what a cancel removes (`cancel_words`)."""
    export = job.get("kind") != IMPORT_KIND
    cancellable = job.get("status") in ("starting", "running")
    cancel = {"visible": True, **gated(CANCEL_EXPORT if export else CANCEL_IMPORT, allowed,
                                       interactive=cancellable)}
    if not allowed:
        return cancel, r.phrase_line("d8", control=control, lock=True)
    return cancel, (f'<p class="shep-note">{r.e(cancel_words(job))}</p>'
                    if cancellable else "")


def retry_primary(job: Optional[Mapping[str, Any]]) -> bool:
    """**Whether Export again or Import again is the primary button** (I.12 item 20): only for
    a passing cause (cancelled, interrupted); a failure's cause is the medium or outside the
    form, its next step said in words, so the retry is secondary."""
    return bool(job) and job.get("status") in ("cancelled", "interrupted")


def refusal(job: Optional[Mapping[str, Any]]) -> Tuple[Optional[str], str]:
    """**Why a package job failed**: its refusal's reason (`TransferRefused.reason`, as the job
    recorded it, `package_transfer.REFUSAL_ITEM`; None when it recorded none) and its words,
    after "Not exported: " or "Not imported: ", no server path in them (`job_roots`): the
    recorded words, else the child's last words (`build_form.build_reason`)."""
    item = _items(job).get(REFUSAL_ITEM) or {}
    cause = item.get("cause") if isinstance(item.get("cause"), str) else None
    words = item.get("reason") if isinstance(item.get("reason"), str) else ""
    if not words:
        words = bf.build_reason((job or {}).get("error_message"))
        for lead in ("Not exported: ", "Not imported: "):
            if words.startswith(lead):
                words = words[len(lead):]
    roots = (job or {}).get("roots") or job_roots(job)
    return cause, redact_server(" ".join(str(words).split()), roots)


def _plural(count: int, one: str, many: Optional[str] = None) -> str:
    return f"{count} {one if count == 1 else (many or one + 's')}"


def _joined(parts: Sequence[str]) -> str:
    """Parts in prose: "a", "a and b", "a, b and c"."""
    parts = [part for part in parts if part]
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _started(stamp: Any) -> str:
    text = str(stamp or "")
    return text[:16].replace("T", " ") if len(text) >= 16 else r.NOT_RECORDED


def _sub(words: str) -> str:
    """A note in the secondary text, at the measure, as a line draws words (`renderers.bound_html`:
    a size and its unit, a date and its time, one unit each; DR-6)."""
    return f'<p class="shep-pk-sub">{r.bound_html(words)}</p>'


def _wrap(inner: str) -> str:
    return f'<div class="shep-pk">{inner}</div>' if inner else ""


# ---------------------------------------------------------------------------
# Stages (E.3, E.6; I.12 item 8: the import's in the order as built)
# ---------------------------------------------------------------------------
#: The export's stages by its progress's stage (`package_transfer.EXPORT_STAGES`).
EXPORT_STAGE_WORDS: Tuple[Tuple[str, str], ...] = (
    ("checking", "Check what is exported"),
    ("copying", "Copy the files"),
    ("verifying", "Read them back"),
    ("publishing", "Finish the package"),
)
#: The import's, in the order the job runs them (`package_transfer.IMPORT_STAGES`, the
#: acquisition's ``receiving`` and ``checking`` said as one, ``sources``).
IMPORT_STAGE_WORDS: Tuple[Tuple[str, str], ...] = (
    ("reading", "Read the package"),
    ("workspace", "Copy and check the workspace"),
    ("models", "Copy and check the models"),
    ("results", "Check the test results"),
    ("sources", "Add the source files"),
    ("publishing", "Publish"),
)
#: The workspace's stage when the package goes into a workspace here (nothing of it is copied).
REUSED_WORKSPACE_STAGE = "Check the workspace"
#: The acquisition's stages, said as the import's ``sources``.
_SOURCE_STAGES = ("receiving", "checking")
#: The stage after the last (`job_progress.PUBLISHED`).
_PUBLISHED = "published"


def _stage_key(job: Optional[Mapping[str, Any]]) -> Optional[str]:
    stage = _progress(job).get("stage")
    if (job or {}).get("kind") == IMPORT_KIND and stage in _SOURCE_STAGES:
        return "sources"
    return stage if isinstance(stage, str) else None


def _stages(job: Optional[Mapping[str, Any]]) -> List[Tuple[str, str]]:
    """The stages that apply to `job`, ``(key, words)`` in order: an export's four; an
    import's reading, the workspace's, the models' when a run is to be added, the test
    results' when a registry was given, the source files' when one is to be added, and the
    publish; any stage the job reached is among them."""
    if (job or {}).get("kind") != IMPORT_KIND:
        return list(EXPORT_STAGE_WORDS)
    inputs = _inputs(job)
    workspace = inputs.get("workspace") if isinstance(inputs.get("workspace"), Mapping) else {}
    runs = [run for run in inputs.get("runs") or () if isinstance(run, Mapping)]
    sources = [source for source in inputs.get("sources") or () if isinstance(source, Mapping)]
    wanted = {"reading", "workspace", "publishing", _stage_key(job)}
    if any(run.get("state") == "new" for run in runs):
        wanted.add("models")
    if inputs.get("registry"):
        wanted.add("results")
    if inputs.get("sources_dir") and any(source.get("state") == "to_add" for source in sources):
        wanted.add("sources")
    found = []
    for key, words in IMPORT_STAGE_WORDS:
        if key in wanted:
            if key == "workspace" and workspace.get("action") == "reuse":
                words = REUSED_WORKSPACE_STAGE
            found.append((key, words))
    return found


def stage_words(job: Optional[Mapping[str, Any]]) -> List[Tuple[str, str]]:
    """**The job's stages as `renderers.stage_list_html` draws them**: ``(words, state)``, each
    before the current one done, the current one running (stopping while it is cancelled),
    the rest waiting; every one done once it published."""
    stages = _stages(job)
    key = _stage_key(job)
    keys = [found for found, _words in stages]
    index = len(stages) if key == _PUBLISHED else (keys.index(key) if key in keys else 0)
    current = "stopping" if (job or {}).get("status") == "stopping" else "running"
    return [(words, "done" if place < index else current if place == index else "waiting")
            for place, (_key, words) in enumerate(stages)]


def stage_name(job: Optional[Mapping[str, Any]]) -> str:
    """The stage a job reached, in its list's words (a failure's **Stage** row)."""
    key = _stage_key(job)
    if key == _PUBLISHED:
        return "Published"
    stages = dict(_stages(job))
    return stages.get(key) or next(iter(stages.values()), r.UNKNOWN)


def _bytes_html(job: Optional[Mapping[str, Any]]) -> str:
    """Under the current stage: "312 MB of 674 MB" and its bar, while the stage counts bytes."""
    progress = _progress(job)
    done, total = progress.get("done"), progress.get("total")
    if progress.get("unit") != "bytes" or not isinstance(total, int) or total <= 0 \
            or not isinstance(done, int):
        return ""
    return (f'<div class="shep-pk-prog">{r.progress_bar_html(done, total)}'
            f'<span class="shep-pk-sub">{r.bound_html(f"{size_words(done)} of {size_words(total)}")}'
            f"</span></div>")


# ---------------------------------------------------------------------------
# A job as it runs (E.3, E.6)
# ---------------------------------------------------------------------------
def export_holds(inputs: Mapping[str, Any]) -> str:
    """**What an export carries, in prose** (E.6's Holds; I.6.1: the parts that travel): "The
    workspace and its source files"; "A model, the runs it was trained from, its workspace,
    test results and source files"."""
    inputs = inputs if isinstance(inputs, Mapping) else {}
    if inputs.get("contents") != "model":
        return "The workspace and its source files" if inputs.get("include_sources") \
            else "The workspace"
    runs = [run for run in inputs.get("runs") or () if isinstance(run, str)]
    parts = ["A model"]
    if inputs.get("include_ancestors") is not False and len(runs) > 1:
        parts.append("the runs it was trained from")
    parts.append("its workspace")
    if inputs.get("include_results") is True:
        parts.append("test results")
    if inputs.get("include_sources") is True:
        parts.append("source files")
    return _joined(parts)


def import_into(inputs: Mapping[str, Any]) -> str:
    """**Where an import goes** (E.3's Into): "A new workspace, lab-a" / "demo, the same
    dataset"."""
    workspace = (inputs or {}).get("workspace")
    workspace = workspace if isinstance(workspace, Mapping) else {}
    name = str(workspace.get("name") or "")
    if workspace.get("action") == "reuse":
        return f"{name}, the same dataset"
    return f"A new workspace, {name}"


def running_html(job: Mapping[str, Any]) -> str:
    """**A package job while it runs** (E.3, E.6): a cancel under way said first, its stages
    with the current one's bytes and bar, that it runs on the server, then **Exporting** or
    **Importing**: the package (by its name's own pieces), what it holds or where it goes, and
    when it started (UTC)."""
    export = job.get("kind") != IMPORT_KIND
    inputs = _inputs(job)
    stopping = (r.job_state_html("stopping", f"Cancelling the {'export' if export else 'import'}.")
                if job.get("status") == "stopping" else "")
    stages = r.stage_list_html(stage_words(job), under=_bytes_html(job),
                               label="Export stages" if export else "Import stages")
    rows = [("Package", r.name_pieces_html(inputs.get("package") or "")),
            ("Holds", r.e(export_holds(inputs))) if export
            else ("Into", r.e(import_into(inputs))),
            ("Started (UTC)", r.e(_started(job.get("started"))))]
    return _wrap(stopping + stages + _sub(EXPORT_RUNNING if export else IMPORT_RUNNING)
                 + f'<h3 class="shep-pk-h">{EXPORTING if export else IMPORTING}</h3>'
                 + r.summary_list(rows, classes="shep-pk-kv"))


def _sources_added(job: Optional[Mapping[str, Any]]) -> int:
    """How many source files an import has kept so far (its acquisition's items, ``buildable``)."""
    return sum(1 for key, item in _items(job).items()
               if key in SOURCE_ROLES and item.get("level") == "buildable")


def cancel_words(job: Mapping[str, Any]) -> str:
    """**Cancel's note, beside Cancel export or Cancel import** (E.3, E.6; I.12 item 28): what
    a cancel removes and what stays, the import's by what it has added so far."""
    if job.get("kind") != IMPORT_KIND:
        return CANCEL_EXPORT_NOTE
    added = _sources_added(job)
    if not added:
        return CANCEL_IMPORT_NOTE
    stays = "stays" if added == 1 else "stay"
    return (f"Removes its unfinished files. The {_plural(added, 'source file')} already added "
            f"{stays}.")


# ---------------------------------------------------------------------------
# A job as it ends (E.3, E.6; I.3.7, I.6.1, I.6.3; I.12 items 9, 20, 25-27, 31)
# ---------------------------------------------------------------------------
#: **An export failure's next step, by its refusal's reason** (I.12 item 20); a reason not here
#: says the consequence alone.
EXPORT_NEXT: Dict[str, str] = {
    "read_back": "Try another drive, then export again.",
    "drive_gone": "Try another drive, then export again.",
    "too_large": "Try another drive, then export again.",
    "no_space": "Free space on the drive, or try another, then export again.",
    "not_writable": "Choose a folder this service can write in Settings › Data locations.",
    "changed": "Export again once it has stopped changing.",
    "kept_source": "Get that source again in Datasets › Sources, then export again.",
    "not_exportable": "Rebuild the workspace, then export again.",
    "name_taken": "Choose a new name, then export again.",
}
#: **An import failure's next step, by its reason** (I.3.7; I.12 item 27: one step for a copy
#: that is damaged, cut short or not readable).
IMPORT_NEXT: Dict[str, str] = {
    "differs": DAMAGED_NEXT,
    "incomplete": DAMAGED_NEXT,
    "unreadable": DAMAGED_NEXT,
    "results": RESULTS_NEXT,
}
#: A member's bytes that are not the ones listed (`package_format`'s words: "<path> does not
#: match the package: <check>"), and the checks that say it was cut short.
_DIFFERS = " does not match the package: "
_SHORT = ("it is smaller than listed",)


#: **The GUI place a next step leads to, by its reason** (the text roles' GUI place: one unit,
#: given by the message's own data, never found in the words by a search): the steps of
#: `EXPORT_NEXT` that name one.
NEXT_PLACES: Dict[str, str] = {"not_writable": server_settings.DATA_LOCATIONS,
                               "kept_source": "Datasets › Sources"}


def next_step(steps: Mapping[str, str], cause: str | None, held: Sequence[str] = ()) -> str:
    """**A failed package job's next step, by its recorded reason**: the job's own
    (`EXPORT_NEXT`, `IMPORT_NEXT`), else, for a step the system refused (its class's code,
    `source_store.READ_REFUSED`; N3 fix round 5, P5-1 and P5-2, 2026-12-20), the class's
    step for the administrator (`source_store.way_forward`), the only one; "" for none. An
    export's kept source whose read was refused had said "Get that source again …" after
    the store's own step. **Reads refused by several classes** (a kept source's two
    receipts) say each of the refusal's own steps once instead (`held`, `refusal_steps`;
    N3 fix round 7, P7-1, 2026-12-21: the first read's class gave the only step)."""
    if cause in steps:
        return steps[str(cause)]
    if cause not in READ_REFUSED.values():
        return ""
    return " ".join(held) if held else (way_forward(cause) or "")


def refusal_steps(job: Mapping[str, Any] | None) -> tuple[str, ...]:
    """**The next steps a package job's refusal recorded with its reason** (the refusal
    item's ``steps``, `package_transfer.record_refusal`: reads refused by several classes; N3
    fix round 7), each once, and only one of the classes' own (`system_refusals.NEXT_STEP`):
    the record is a file, so nothing else it holds is said; () for none."""
    held = (_items(job).get(REFUSAL_ITEM) or {}).get("steps")
    known = set(NEXT_STEP.values())
    if not isinstance(held, (list, tuple)):
        return ()
    return tuple(dict.fromkeys(step for step in held if isinstance(step, str) and step in known))


def place_words(words: str, place: Optional[str] = None) -> str:
    """`words` as a line draws them (`renderers.bound_html`), the GUI `place` its step names (the
    caller's role data: a next step's place, `NEXT_PLACES`, or a notice's target) one unit closed
    by the punctuation after it (`renderers.place_unit`): a line breaks before the place, never
    inside it ("Settings ›" / "Data locations")."""
    head, sep, tail = words.partition(place) if place else (words, "", "")
    if not sep:
        return r.bound_html(words)
    return r.closed_html(head, r.place_unit(place), tail)


def _then(consequence: str, step: str, place: Optional[str] = None) -> str:
    """What a job's end says after its lead: its consequence, then its next step (`place_words`)."""
    parts = [r.bound_html(consequence)] if consequence else []
    if step:
        parts.append(place_words(step, place))
    return " ".join(parts)


def _ended_rows(job: Mapping[str, Any], words: str) -> List[Tuple[str, str]]:
    """A failed job's Details: its stage, why (its words without their trailing reference) and
    the reference on a row of its own, then the job. The words are `refusal`'s, their server
    paths said once already by the job's folders, so Why says them as sentences only (N3 fix
    round 5, P5-1: redacted again with no folders, "<sources>/hpo/…" read "<sources>a server
    path")."""
    plain, ref = _said(words)
    rows = [("Stage", r.e(stage_name(job))), ("Why", r.e(own_sentences(plain) or r.UNKNOWN))]
    if ref:
        rows.append(("Ref", r.literal_html(ref)))
    return rows + [("Job", r.token_html(job.get("job_id")))]


def _said(words: str) -> Tuple[str, str]:
    """**A refusal's plain words and its trailing reference** (the skill's §5: plain words first,
    a code only in a trailing Ref; "…: the file cannot be read as a checkpoint; Ref:
    UnpicklingError", `checkpoint_paths.refusal_line`): the words without it
    (`renderers.reason_lead`, as Models' rows say an unreadable file) and the reference, "" for
    none. The lead says the first; Details' Why and Ref rows say both."""
    plain = r.reason_lead(words)
    ref = " ".join(str(words or "").partition("; Ref: ")[2].split()).rstrip(".")
    return plain, ref


def _lead(verb: str, words: str) -> str:
    """A failed job's lead: "Not exported: <its first sentence, no reference>." (`_said`)."""
    plain = _said(words)[0]
    return f"{verb}: {r.first_sentence(plain)[0].rstrip('.')}." if plain else f"{verb}."


def _why(words: str) -> str:
    """A refusal's words as the Why row says them: each message a sentence (no semicolon)."""
    return server_words(words, ()) if words else ""


def export_done_html(job: Mapping[str, Any], *, size_bytes: Optional[int] = None,
                     own_disk: bool = False) -> str:
    """**An export that wrote its package** (E.6, I.6.1; I.12 items 26 and 31; review UX-13),
    until Close: a lead of its facts, "● Exported at 07:44 UTC as demo-20261202 (674 MB,
    checked)." (the size the transfer folder lists, `size_bytes`; "(checked)" when unknown),
    then the two steps the operator takes, numbered: the eject step and the other server's (on
    the server's own disk, `own_disk`: that it stays there, then the other server's step as a
    sentence); a model's test results that went, the duty line, and each that stayed, by its
    cause. Interrupted after its publish: "● Interrupted after the package was written: it is
    complete." and the same steps."""
    inputs = _inputs(job)
    name = str(inputs.get("package") or "")
    checked = (f"({size_words(size_bytes)}, checked)"
               if isinstance(size_bytes, int) and not isinstance(size_bytes, bool)
               else "(checked)")
    if job.get("status") == "interrupted":
        lead = r.e("Interrupted after the package was written: it is complete.")
    else:
        # A number never parts from its unit (review RC-N3: "(2.9" / "MB, checked)." in the
        # Models aside): the time and the size are each one piece (`renderers.bound_html`).
        when = r.job_time(job.get("ended"))
        lead = (r.bound_html(f"Exported at {when} as ") if when else r.e("Exported as ")) \
            + r.name_pieces_html(name) + r.bound_html(f" {checked}.")
    if own_disk:
        lines = r.job_state_html("completed", lead, then=place_words(
            f"{OWN_DISK_DONE} {NEXT_SERVER}", NEXT_SERVER_PLACE), words_html=True)
    else:
        lines = r.job_state_html("completed", lead, steps=(
            r.e(EJECT), place_words(NEXT_SERVER_STEP, NEXT_SERVER_PLACE)), words_html=True)
    item = _items(job).get("results") or {}
    counts = item.get("counts") if isinstance(item.get("counts"), Mapping) else {}
    if item.get("level") == "carried" and int(counts.get("reports") or 0) > 0:
        lines += r.marked_line("warn", RESULTS_DUTY)
    for cause, said in STAYING_WORDS.items():
        count = int(counts.get(cause) or 0)
        if count:
            what = _plural(count, "test result")
            lines += r.marked_line("warn", f"{what} stayed here: {said}.")
    return _wrap(lines)


def done_facts(job: Mapping[str, Any], *, listed: bool = True) -> Dict[str, Any]:
    """**What an export's Done says of the package it wrote** (E.6), both pages' one read
    (`export_done_html`'s keyword arguments): its size as the transfer folder lists it, read
    only when `listed` (a request D8 allows: a read-only viewer reads no package list, E.8,
    review P5-R2; None when it is not listed now), and whether the folder the job wrote in
    (its recorded ``transfer_dir``) is the server's own disk (`packages.folder_facts`: a stat
    and the kernel's mounts, no package read; not known, False: the eject step is said)."""
    inputs = _inputs(job)
    size = None
    if listed and server_settings.transfer_directory().available:
        from src.api.services.server_lists import list_packages

        try:
            found = next((item for item in list_packages().items
                          if item.name == inputs.get("package")), None)
        except Exception:  # noqa: BLE001 - the done state says what was checked without it
            found = None
        size = found.size_bytes if found is not None else None
    own = False
    folder = inputs.get("transfer_dir")
    if isinstance(folder, str) and folder:
        try:
            own = bool(packages.folder_facts(Path(folder)).own_disk)
        except Exception:  # noqa: BLE001 - not known: the eject step is said
            own = False
    return {"size_bytes": size, "own_disk": own}


def export_ended_html(job: Mapping[str, Any]) -> str:
    """**An export that ended without its package** (E.6; I.12 item 20), the form refilled
    under it by the page: failed, "✕ Not exported: <first sentence>." then "No package was
    written." and the next step by its reason (`EXPORT_NEXT`), Stage, Why and Job behind
    "Details ›" (a drive gone at cleanup adds **Left on the drive**); cancelled, "○ Cancelled
    at 07:45 UTC."; interrupted, "○ Interrupted when the service stopped."."""
    status = job.get("status")
    if status == "cancelled":
        when = r.job_time(job.get("ended"))
        return _wrap(r.job_state_html(status, f"Cancelled at {when}." if when else "Cancelled.",
                                      then=NO_PACKAGE_WRITTEN))
    if status == "interrupted":
        return _wrap(r.job_state_html(status, "Interrupted when the service stopped.",
                                      then=NO_PACKAGE_WRITTEN))
    cause, words = refusal(job)
    lead = _lead("Not exported", words)
    then = _then(NO_PACKAGE_WRITTEN, next_step(EXPORT_NEXT, cause, refusal_steps(job)),
                 NEXT_PLACES.get(cause or ""))
    rows = _ended_rows(job, words)
    if cause == "drive_gone":
        rows.insert(-1, ("Left on the drive", r.e(LEFT_ON_DRIVE)))
    return _wrap(r.job_state_html("failed", r.e(lead), then=then, rows=rows,
                                  keep=str(job.get("job_id") or ""), words_html=True))


def added_runs(job: Optional[Mapping[str, Any]]) -> List[str]:
    """**The runs an import added**, in its record's order, each by its listed identity
    (``layout/run``, the import's ``run:<layout>/<run>`` items whose level is ``added``): what
    "Show it in Models ›" hands to Models (review UX-2)."""
    return [key[len("run:"):] for key, item in _items(job).items()
            if key.startswith("run:") and item.get("level") == "added"]


def _import_counts(job: Mapping[str, Any]) -> Dict[str, Any]:
    """What an import's items say it did: the models (runs) and source files it added, the
    test results added, not added and kept but not registered, with their reasons, each
    source not kept with why, and each source kept here whose read the system refused
    (`unread`: its item's cause the read's class, `source_store.READ_REFUSED`; N3 fix round
    4, P4-5), which is not one not kept."""
    items = _items(job)
    models = len(added_runs(job))
    sources = _sources_added(job)
    refused = set(READ_REFUSED.values())
    left = [(key, item) for key, item in items.items()
            if key in SOURCE_ROLES and item.get("level") not in ("buildable", "already_kept")]
    not_kept = [(key, item) for key, item in left if item.get("cause") not in refused]
    unread = [(key, item) for key, item in left if item.get("cause") in refused]
    results = {"added": 0, "not_added": 0, "not_registered": 0}
    whys: List[Tuple[str, str]] = []
    for key, item in items.items():
        if key != "results" and not key.startswith("results:"):
            continue
        counts = item.get("counts") if isinstance(item.get("counts"), Mapping) else {}
        for state in results:
            results[state] += int(counts.get(state) or 0)
        if item.get("reason"):
            whys.append((key.partition(":")[2] or "Why", str(item["reason"])))
    return {"models": models, "sources": sources, "not_kept": not_kept, "unread": unread,
            "results": results, "whys": whys}


def import_done_html(job: Mapping[str, Any]) -> str:
    """**An import that published, as the first lines of the details of the workspace it went
    into** (E.3, I.6.3; I.12 items 9 and 25): "● Imported from demo-disease-20261201: 1 model,
    3 source files and 3 test results added." (a new workspace: "● New: imported from …, with
    …"), closed by "Show it in Models ›" when it added a model (``data-act="show-models"``, the
    page's to answer); then the duty line when test results were added, and a ▲ line with its
    Details › for each source file not kept, each test result not added (unless the box left
    them out) and each kept but not registered; a ✕ line for each source kept here whose read
    the system refused, by its role in the store's words (N3 fix round 4, P4-5)."""
    inputs = _inputs(job)
    name = str(inputs.get("package") or "")
    workspace = inputs.get("workspace") if isinstance(inputs.get("workspace"), Mapping) else {}
    found = _import_counts(job)
    results = found["results"]
    counts = _joined([_plural(found["models"], "model") if found["models"] else "",
                      _plural(found["sources"], "source file") if found["sources"] else "",
                      _plural(results["added"], "test result") if results["added"] else ""])
    if workspace.get("action") == "reuse":
        said = (r.e("Imported from ") + r.name_pieces_html(name)
                + r.e(f": {counts} added." if counts else "."))
    else:
        said = (r.e("New: imported from ") + r.name_pieces_html(name)
                + r.e(f", with {counts}." if counts else "."))
    show = ""
    if found["models"]:
        words = SHOW_IN_MODELS if found["models"] == 1 else SHOW_THEM_IN_MODELS
        show = (f' <button type="button" class="shep-link shep-pk-link" data-act="show-models">'
                f"{r.e(words)}</button>")
    lines = (f'<p class="shep-pk-lead">{r.status_mark("ok", said, words_html=True)}{show}</p>')
    if results["added"]:
        lines += r.marked_line("warn", RESULTS_DUTY_HERE)
    if found["not_kept"]:
        rows = [(ROLE_NAMES.get(key, key), r.e(_why(str(item.get("reason") or r.UNKNOWN))))
                for key, item in found["not_kept"]]
        count = len(found["not_kept"])
        lines += r.marked_line("warn", f"{_plural(count, 'source file')} "
                                       f"{'was' if count == 1 else 'were'} not kept.", rows=rows)
    # A source kept here whose read the system refused (N3 fix round 4, P4-5): a refusal by its
    # role in the store's words, the source files folder as "<sources>", as the preview says it
    # (`datasets_packages.sources_words`); it had been counted "not kept".
    lines += "".join(r.marked_line("error", server_words(
        f"{ROLE_NAMES.get(key, key)}: {item.get('reason') or r.UNKNOWN}", bf.form_roots()))
        for key, item in found["unread"])
    left_out = inputs.get("results_cause") == packages.RESULTS_LEFT_OUT
    if results["not_added"] and not left_out:
        rows = [(label, r.e(_why(why))) for label, why in found["whys"]]
        lines += r.marked_line("warn", f"{_plural(results['not_added'], 'test result')} "
                                       f"{'was' if results['not_added'] == 1 else 'were'} not "
                                       "added.", rows=rows)
    if results["not_registered"]:
        count = results["not_registered"]
        lines += r.marked_line("warn", f"{_plural(count, 'test result')} "
                                       f"{'was' if count == 1 else 'were'} kept, not registered.")
    return _wrap(lines)


def _damaged_lead(words: str) -> Optional[str]:
    """A member's bytes that are not the ones listed, in plain words (I.12 item 27): "<path>
    was cut short on the way." for a smaller file, "<path> was damaged on the way." for one of
    other bytes; None for any other words."""
    path, sep, check = words.partition(_DIFFERS)
    if not sep or not path or " " in path:
        return None
    short = check.rstrip(".").startswith(_SHORT)
    return f"{path} was {'cut short' if short else 'damaged'} on the way."


def import_ended_html(job: Mapping[str, Any]) -> str:
    """**An import that ended without publishing** (E.3, I.3.7; I.12 items 20 and 27), the
    form refilled under it by the page: failed, "✕ Not imported: <first sentence>." (a member
    of other bytes in plain words: "…workspace/kg.json was damaged on the way."), then what was
    added before it stopped and the next step by its reason (`IMPORT_NEXT`), Stage, Why (the
    check itself) and Job behind "Details ›"; cancelled and interrupted, their grey lead and
    what was added."""
    added = _sources_added(job)
    consequence = (f"Added before it stopped: {_plural(added, 'source file')}." if added
                   else NOTHING_ADDED)
    status = job.get("status")
    if status == "cancelled":
        when = r.job_time(job.get("ended"))
        return _wrap(r.job_state_html(status, f"Cancelled at {when}." if when else "Cancelled.",
                                      then=consequence))
    if status == "interrupted":
        return _wrap(r.job_state_html(status, "Interrupted when the service stopped.",
                                      then=consequence))
    cause, words = refusal(job)
    plain = _damaged_lead(words) if cause == "differs" else None
    if plain is not None:
        lead = f"Not imported: {plain}"
    else:
        lead = _lead("Not imported", words)
    # The child's own words count what it added (a received source of other bytes, Q3-R1).
    if "Added before it stopped" in words or "No source file was added" in words:
        consequence = ""
    then = _then(consequence, next_step(IMPORT_NEXT, cause, refusal_steps(job)))
    return _wrap(r.job_state_html("failed", r.e(lead), then=then,
                                  rows=_ended_rows(job, words),
                                  keep=str(job.get("job_id") or ""), words_html=True))


# =============================================================================
# The export form (E.5, E.7, I.6.1; I.12 items 5, 21, 30): its rows and lines
# =============================================================================
class Box(NamedTuple):
    """**One of the export form's boxes as the page draws it**: whether the box is drawn
    (`shown`; False: the form says its row's value in `html` instead), whether it can be
    ticked (`interactive`: dimmed and unticked otherwise), and the HTML under it (its info,
    its lines and ▲ lines, or the phrase beside it while it is dimmed)."""

    shown: bool
    interactive: bool
    html: str


def recorded_model_html(model: Optional[Mapping[str, Any]]) -> str:
    """**The model an ended export recorded, by its words** (BACKLOG 98; Codex's recheck of
    36c4f4d, item 4): its run's words (`renderers.run_words_html`, whole) and its file (a token,
    one unit), as the import form names a test result's model and the best-weights line names a
    file, from the job's record (``inputs.model``'s ``layout``, ``run`` and ``file``, as
    `model_export.job_model` reads it), never from the page's selection. A record that names
    no run or file says its listed key as recorded; one that names neither, "Not recorded"."""
    model = model if isinstance(model, Mapping) else {}
    layout, run, file = (model.get(part) for part in ("layout", "run", "file"))
    if all(isinstance(part, str) and part for part in (layout, run, file)):
        # The run's words close with the comma after them (`renderers.closed_html`).
        return r.closed_html(r.run_words_html(layout, run), ", ", r.ident_html(file))
    key = model.get("key")
    if isinstance(key, str) and key:
        return r.token_html(key)
    return r.status_mark("neutral", r.NOT_RECORDED)


def retry_html(model: Mapping[str, Any], *, goes: Optional[str] = None,
               fixture: bool = False) -> str:
    """**What Export again exports, after an export that ended without its package** (BACKLOG
    98; Codex's recheck of 36c4f4d, item 4): "Export again retries the previous export"
    (`RETRYING`), then the summary list of the export's own model, never the selection:
    **Model**, the model as its record names it (`recorded_model_html`), its fingerprint as the
    record holds it (``sha256``; the Test page's Model row names a model so, its 12 hex digits
    under its words: the review of 0b1ce7c, RV-7, so a reader matches it with the list's
    Fingerprint column, and a file written again since under its name differs there), and what
    goes (`goes`: its whole run, so no reader takes the file for all that goes); **Workspace**,
    the record's. Where the plan could not be read (`goes` None: its workspace or its model not
    listed here now, or their list not read), what the record says and that its whole run cannot
    be verified here now (`RETRY_UNVERIFIED`); the line under Export again says why."""
    workspace = str(model.get("workspace") or "")
    scope = r.e(goes) if goes is not None else r.status_mark("neutral", RETRY_UNVERIFIED)
    where = (f"{workspace} and its gene fixture, always included" if fixture
             else f"{workspace}, always included") if goes is not None else workspace
    # Its record's digest, no Copy: the model's own details hold the one Copy (the skill's §5).
    fingerprint = r.fingerprint_value(model.get("sha256"), what="model fingerprint", copy=False)
    rows = [("Model", f"<div>{recorded_model_html(model)}</div><div>{fingerprint}</div>"
                      f"<div>{scope}</div>"),
            ("Workspace", r.e(where) if workspace else r.status_mark("neutral", r.NOT_RECORDED))]
    return _wrap(f'<h3 class="shep-pk-h">{r.e(RETRYING)}</h3>'
                 + r.summary_list(rows, classes="shep-pk-kv"))


def what_goes_html(plan: Any, workspace: str, *, model: bool,
                   retry: Optional[Mapping[str, Any]] = None) -> str:
    """**What always goes** (E.5, I.6.1; I.12 item 30), a summary list: the workspace form's
    **Holds** ("The workspace, with its gene fixture"); the model form's **Model** ("Its whole
    run: 5 saved files and its training logs") and **Workspace** ("demo, always included").
    With `retry`, the model an ended export recorded (Export again's form): the same rows
    under "Export again retries the previous export", the Model row naming that model
    (`retry_html`)."""
    fixture = bool(getattr(plan, "fixture", False))
    if not model:
        holds = "The workspace, with its gene fixture" if fixture else "The workspace"
        return _wrap(r.summary_list([("Holds", r.e(holds))], classes="shep-pk-kv"))
    files = max(0, int(plan.run_files) - int(plan.ancestor_files))
    goes = f"Its whole run: {_plural(files, 'saved file')} and its training logs"
    if retry is not None:
        return retry_html({**retry, "workspace": workspace}, goes=goes, fixture=fixture)
    rows = [("Model", r.e(goes)),
            ("Workspace", r.e(f"{workspace} and its gene fixture, always included" if fixture
                              else f"{workspace}, always included"))]
    return _wrap(r.summary_list(rows, classes="shep-pk-kv"))


def size_row(plan: Any, *, sources: bool, ancestors: bool = True,
             results: bool = False) -> Tuple[str, str]:
    """**Size**, after the boxes it depends on (I.12): what the package holds for the boxes as
    they are (`ExportPlan.total_bytes`, without the drive's margin), "674 MB, with the source
    files" while that box is ticked."""
    total = plan.total_bytes(sources, ancestors, results)
    return ("Size", r.bound_html(size_words(total) + (", with the source files" if sources else "")))


def sources_box(plan: Any, *, control: str) -> Box:
    """**Include the source files** (E.5): usable, its info "The 4 files it was built from, as
    kept here: 412 MB."; otherwise dimmed and unticked with why: the phrase of the source files
    folder's notice (R-WHY, keyed to the box's element id `control`), or the plan's words
    ("It names no source files.", "Not all 4 are kept here: HPO, MONDO."). **A kept file whose
    read the system refused** (`ExportPlan.sources_unread`; N3 fix round 3, 2026-12-20) is a
    refusal (✕), in the store's words without a server path (`workspaces.server_words`, the
    source files folder as "<sources>", as Datasets › Sources and the build form say them),
    never an unticked absence: it had read "○ Not all 4 are kept here: HPO.". So is **a read
    of the dataset record or the manifest the system refused** (`ExportPlan.sources_refused`;
    N3 fix round 4, P4-1, 2026-12-20), in that read's words (R2's for the record): it had
    read "○ It names no source files."."""
    cause = getattr(plan, "sources_cause", None)
    if cause is None:
        count = len(plan.sources)
        return Box(True, True, _wrap(_sub(
            f"The {_plural(count, 'file')} it was built from, as kept here: "
            f"{size_words(plan.sources_bytes or 0)}.")))
    if getattr(plan, "sources_unread", ()) or getattr(plan, "sources_refused", False):
        return Box(True, False, _wrap(r.marked_line("error", server_words(cause, bf.form_roots()))))
    notice = setting_notice(server_settings.sources_directory()) if plan.sources else None
    line = (r.phrase_line(notice, control=control) if notice
            else r.marked_line("neutral", cause))
    return Box(True, False, _wrap(line))


def _beyond_lines(plan: Any, *, skip: Optional[str], first: bool = False) -> str:
    """The chain past the workspace, a plain line per place (I.6.1): "And 1 earlier run in
    workspace other-ws: recorded, not carried."; a generation not on this server, "And 2
    earlier runs not on this server: recorded, not carried."; `skip` the workspace a ▲ line
    already names; `first`, the row's first line, without its "And"."""
    places: Dict[Optional[str], int] = {}
    for workspace, _generation in getattr(plan, "beyond", ()) or ():
        if workspace is not None and workspace == skip:
            continue
        places[workspace] = places.get(workspace, 0) + 1
    out = ""
    for workspace, count in places.items():
        where = f"in workspace {workspace}" if workspace is not None else "not on this server"
        said = f"{_plural(count, 'earlier run')} {where}: recorded, not carried."
        out += _sub(said if first and not out else f"And {said}")
    return out


def best_weights_line(run: Tuple[str, str], file: Optional[str], *, stage: Any = None,
                      here: bool = False) -> str:
    """**The ▲ line of best weights a model's Continue needs and does not get** (I.6.1; the
    owner's D3 of 2026-12-06), Models' export and Datasets' import alike: the file by its name
    (a token, one unit) and its run (`renderers.run_words_html`), and that Continue of the
    model will be refused there (`BEST_WEIGHTS_LEFT_OUT`), or here (`here`,
    `BEST_WEIGHTS_HERE`). The export's closes with "Details ›" (the review of ce5406a: the
    message shape), each continuation of the other server a row: Continue refused, never run
    from other weights; Branch, and Fine-tune where the model is a base (`stage`), not
    affected."""
    # The file one unit (`renderers.ident_html`: moved whole where a line holds it, the walk's
    # token-break), the run's words a chain (`renderers.run_words_html`).
    pieces = {"{file}": r.ident_html(file) if file else "a file", "{run}": r.run_words_html(*run)}
    # The template's own words around its places, each place closed by the punctuation after
    # it (`renderers.closed_html`: "{run}, stay here." never starts a line with its comma);
    # split from the template, so a name holding "{run}" or "{file}" is never filled in again.
    lead = r.closed_html(*(pieces.get(part, part) for part in re.split(
        r"(\{file\}|\{run\})", BEST_WEIGHTS_HERE if here else BEST_WEIGHTS_LEFT_OUT)))
    if here:
        return r.marked_line("warn", lead, words_html=True)
    rows = [("Continue", r.e(BEST_WEIGHTS_CONTINUE)), ("Branch", r.e(BEST_WEIGHTS_OWN))]
    if stage == "base":
        rows.append(("Fine-tune", r.e(BEST_WEIGHTS_OWN)))
    return r.marked_line("warn", lead, words_html=True, rows=rows,
                         keep=f"best-weights:{run[0]}/{run[1]}/{file or ''}")


def ancestors_box(plan: Any, *, ticked: bool) -> Box:
    """**Include the runs it was trained from** (I.6.1; I.12 items 24 and 30): with runs it was
    trained from in the workspace, the box (ticked by default), its info ("Its base run: 3 saved
    files, 140 MB" / "2 earlier runs: 7 saved files, 320 MB"), unticked the ▲ left-out line,
    and the ▲ best-weights line when the chosen file's best weights are in a run that does not
    go (the owner's default, I.10 Q1, and D3 of 2026-12-06: allowed, said with the file and its
    run, `best_weights_line`); without any, no box, and the row's value:
    "Nothing: it is a base model" or the ▲ line of a base in another workspace; then the chain
    past the workspace, a plain line per place."""
    ancestors = tuple(getattr(plan, "ancestor_runs", ()) or ())
    best = getattr(plan, "best_weights_in", None)
    best = tuple(best) if best else None
    carried = set(plan.runs) - (set() if ticked else set(ancestors))
    best_line = (best_weights_line(best, getattr(plan, "best_weights_file", None),
                                   stage=getattr(plan, "stage", None))
                 if best and best not in carried else "")
    if not ancestors:
        elsewhere = getattr(plan, "base_elsewhere", None)
        if elsewhere:
            value = r.marked_line("warn", BASE_ELSEWHERE.format(workspace=elsewhere))
        elif getattr(plan, "beyond", ()):
            value = ""
        else:
            value = r.e(BASE_MODEL)
        return Box(False, False, _wrap(value + best_line + _beyond_lines(
            plan, skip=elsewhere, first=not value)))
    beyond = bool(getattr(plan, "beyond", ())) or bool(getattr(plan, "base_elsewhere", None))
    files = _plural(int(plan.ancestor_files), "saved file")
    size = size_words(int(plan.ancestor_bytes))
    info = (f"Its base run: {files}, {size}" if len(ancestors) == 1 and not beyond
            else f"{_plural(len(ancestors), 'earlier run')}: {files}, {size}")
    lines = _sub(info)
    if not ticked:
        lines += r.marked_line("warn", ANCESTORS_LEFT_OUT)
    lines += best_line + _beyond_lines(plan, skip=None)
    return Box(True, True, _wrap(lines))


def _registry_notice() -> Optional[Dict[str, Any]]:
    return setting_notice(server_settings.cohort_registry())


def results_box(plan: Any, *, ancestors: bool, ticked: bool, control: str) -> Box:
    """**Include its test results and test data** (I.6.1, unticked by default): with no usable
    results registry, dimmed and unticked with its notice's phrase ("Needs a results
    registry" / "Results registry not usable", keyed to `control`); unticked, "They stay on this
    server."; ticked, what goes ("4 test results, measured on 2 data versions: 18 MB", or "No
    test results are kept here for the models it carries."), a line per cause of what stays
    ("1 more has no kept report and stays here."), and, when something goes, the ▲ duty line;
    a result that cannot travel, its words in red (the export is then refused by them)."""
    cause = plan.results_cause_for(ancestors)
    notice = _registry_notice() if getattr(plan, "results_cause", None) is not None else None
    if notice is not None:
        return Box(True, False, _wrap(r.phrase_line(notice, control=control)))
    if not ticked:
        return Box(True, True, _wrap(_sub(RESULTS_OFF)))
    if cause is not None:
        return Box(True, True, _wrap(r.marked_line("error", cause)))
    carried = (plan.results or {}).get(bool(ancestors)) if plan.results is not None else None
    if carried is None:
        return Box(True, True, "")
    if not carried.reports:
        lines = _sub(NO_RESULTS_HERE)
    else:
        lines = _sub(f"{_plural(carried.reports, 'test result')}, measured on "
                     f"{_plural(carried.versions, 'data version')}: "
                     f"{size_words(carried.size_bytes)}")
    staying = carried.staying or {}
    count = int(staying.get("not_kept") or 0)
    if count:
        lines += _sub(f"{count} more {'has' if count == 1 else 'have'} no kept report and "
                      f"{'stays' if count == 1 else 'stay'} here.")
    count = int(staying.get("unchecked") or 0)
    if count:
        lines += _sub(f"{count} more {'does' if count == 1 else 'do'} not pass "
                      f"{'its' if count == 1 else 'their'} checks here and "
                      f"{'stays' if count == 1 else 'stay'}.")
    if carried.reports:
        lines += r.marked_line("warn", RESULTS_DUTY)
    return Box(True, True, _wrap(lines))


def folder_names(facts: Any = None, folder: Optional[str] = None) -> str:
    """**The transfer folder by its names, never its path** (owner question PKM-07's default,
    I.12): "Drive STICK, folder shepherd"; the drive's own folder, "Drive STICK"; on the
    server's own disk or with no drive's name, "Folder shepherd"; each name in its own
    unbreakable pieces. With no facts (the folder not there now or not usable), the folder's
    own name from its setting (`folder`, a name, never a path); "" with neither, or while
    `SHOW_FOLDER_NAMES` is off."""
    if not SHOW_FOLDER_NAMES:
        return ""
    drive = getattr(facts, "drive_name", None) if facts is not None else None
    name = getattr(facts, "folder_name", None) if facts is not None else folder
    if drive and name and drive != name:
        return f"Drive {r.name_pieces_html(drive)}, folder {r.name_pieces_html(name)}"
    if drive:
        return f"Drive {r.name_pieces_html(drive)}"
    return f"Folder {r.name_pieces_html(name)}" if name else ""


def folder_words(facts: Any) -> str:
    """**The transfer folder by its names and its free space** (PKM-07's default, I.12):
    "Drive STICK, folder shepherd · 31.2 GB free" (`folder_names`); `SHOW_FOLDER_NAMES` off: the
    free space alone."""
    # The size and its unit one piece (`renderers.bound_html`; DR-6: "6.2" / "GB free" at 320).
    free = r.bound_html(f"{size_words(facts.free_bytes)} free")
    names = folder_names(facts)
    return names + r.SEP + free if names else free


def import_side(facts: Any = None, folder: Optional[str] = None) -> str:
    """**The import form's header, at its right: which drive and folder it read** (review
    UX-4, PKM-07's default), so the operator can confirm the place and see two servers read
    different folders: `folder_names` of the folder's facts, or its own name from the setting
    where it cannot be read; `IMPORT_SIDE` with neither, or with `SHOW_FOLDER_NAMES` off.
    HTML."""
    return folder_names(facts, folder) or r.e(IMPORT_SIDE)


def transfer_row(plan: Any) -> Tuple[str, str]:
    """**Transfer folder** (E.5; I.12 items 21 and PKM-07): its names and free space, and on the
    server's own disk the ▲ line "Not on a drive: the package stays on this server's own disk."
    (never refused); not there now, "○ Not there now." with its notice's step, then **Look
    again** on a line of its own (``data-act="look"``, the page's to answer); one the service
    cannot write, "✕ The service cannot write to it."; any other cause, its words."""
    facts = getattr(plan, "folder", None)
    cause = getattr(plan, "folder_cause", None)
    if facts is None:
        notice = setting_notice(server_settings.transfer_directory())
        if cause == server_settings.TRANSFER_DIR_NOT_THERE:
            missing = server_settings.TRANSFER_DIR_MISSING_NOTICE
            value = (r.marked_line("neutral", place_words(
                f"Not there now. {missing.action}.", server_settings.PLACE_NAMES.get(missing.target)),
                words_html=True)
                     + f'<p class="shep-pk-next"><button type="button" class="shep-link '
                       f'shep-pk-link" data-act="look">{r.e(LOOK_AGAIN)}</button></p>')
        elif notice is not None:
            # Not set, or set and not usable: its notice's own short words (the phrase beside
            # Export package says where to act, `export_need`).
            value = r.marked_line(notice.get("kind") or "neutral", notice["summary"])
        else:
            value = r.marked_line("error", server_words(cause or r.UNKNOWN, path_roots()))
        return ("Transfer folder", _wrap(value))
    # Its names and free space a line of their own, so a ▲ or ✕ line under them is another fact.
    value = f"<div>{folder_words(facts)}</div>"
    if not facts.writable:
        value += r.marked_line("error", "The service cannot write to it.")
    elif facts.own_disk:
        value += r.marked_line("warn", OWN_DISK_EXPORT)
    return ("Transfer folder", _wrap(value))


def name_note_html(problems: Mapping[str, str], touched: bool) -> str:
    """Under **Package name**: its rule (`NAME_NOTE`), or, once the reader changed it, the
    service's words for a name it refuses (A.5's, or "A package named … is in the transfer
    folder. Choose a new name.")."""
    if touched and problems.get(packages.NAME):
        return _wrap(r.marked_line("error", problems[packages.NAME]))
    return _wrap(_sub(NAME_NOTE))


def transfer_notice(environ: Optional[Mapping[str, str]] = None) -> Optional[Dict[str, Any]]:
    """**The transfer folder's notice where it dims an opener**, both pages' one rule (E.1,
    E.4, E.7; review P5-R4): unset, or set and not usable; None while it is usable or only
    not there now (a drive unplugged: the form says it, with Look again, and the opener stays
    usable, so plugging the drive in needs no other act)."""
    setting = server_settings.transfer_directory(environ)
    if setting.available or getattr(setting, "missing", False):
        return None
    return setting_notice(setting)


def slot_need(slot: Optional[Mapping[str, Any]]) -> str:
    """Why an export or import waits on the data slot (A09): the job that holds it ("A
    package export is running."), or the service stopping; "" while it is free."""
    if not slot:
        return ""
    if slot.get("status") == "closed":
        return SLOTS_CLOSED
    return r.need_words(f"{slot.get('noun') or 'a data job'} is running")


def export_need(problems: Mapping[str, str], *, access: Mapping[str, Any],
                slot: Optional[Mapping[str, Any]], control: str,
                name: str = "") -> Tuple[bool, str]:
    """**Whether Export package can be pressed, and the line beside it** (E.5's footer, I.6.1,
    E.7's own causes), from `packages.check_export`'s problems, the first that applies: D8's
    lock and phrase; the transfer folder's phrase (not set, not there now, not usable: its
    notice's, R-WHY, keyed to `control`); the workspace's and the model's own words; the name
    ("Name the package first." / "Choose a new name first." / "Correct the name first."); the
    space ("Needs 674 MB free there, 512 MB is free."); the folder the service cannot write;
    the source files, test results and ancestors' words; the data slot's need. Usable with
    nothing beside it otherwise."""
    def need(words: str) -> Tuple[bool, str]:
        """Dimmed, its need line beside it naming it (``data-for``)."""
        return False, r.marked_line("neutral", words, control=control)

    if not (access or {}).get("allowed"):
        return False, r.phrase_line("d8", control=control, lock=True)
    transfer = problems.get(packages.TRANSFER)
    if transfer and transfer != packages.NOT_WRITABLE:
        notice = setting_notice(server_settings.transfer_directory())
        if notice is not None:
            return False, r.phrase_line(notice, control=control)
    for key in (packages.WORKSPACE, packages.MODEL):
        if problems.get(key):
            return need(r.need_words(problems[key]))
    if problems.get(packages.NAME):
        # A well-formed name the service still refuses is one the transfer folder holds.
        words = ("name the package first" if not name else
                 "choose a new name first" if package_name_problem(name) is None
                 else "correct the name first")
        return need(r.need_words(words))
    for key in (packages.SPACE, packages.TRANSFER, packages.SOURCES, packages.RESULTS,
                packages.ANCESTORS):
        if problems.get(key):
            return need(r.need_words(problems[key]))
    if slot:
        return need(slot_need(slot))
    if problems:
        return need(r.need_words(next(iter(problems.values()))))
    return True, ""


__all__ = [
    "ADDS_HERE", "ANCESTORS_LABEL", "ANCESTORS_LEFT_OUT", "BASE_ELSEWHERE", "BASE_MODEL",
    "BASE_TASK", "BEST_WEIGHTS_CONTINUE", "BEST_WEIGHTS_HERE", "BEST_WEIGHTS_LEFT_OUT",
    "BEST_WEIGHTS_OWN", "Box",
    "CANCEL_EXPORT", "CANCEL_EXPORT_NOTE", "CANCEL_IMPORT", "CANCEL_IMPORT_NOTE", "CHECKED_CARRIED",
    "CHECKED_RECORDED", "CHOOSE_ANOTHER", "CHOSEN", "CLOSE", "DAMAGED_NEXT", "EJECT",
    "EMPTY_DRIVE", "EMPTY_DRIVE_NEXT", "EMPTY_OWN_DISK", "EMPTY_OWN_DISK_NEXT", "EXPORT",
    "EXPORTING", "EXPORT_AGAIN", "EXPORT_GO", "EXPORT_JOB_SIDE", "EXPORT_JOB_TITLE",
    "EXPORT_KIND", "EXPORT_MODEL", "EXPORT_MODEL_SIDE", "EXPORT_MODEL_TITLE", "EXPORT_NEXT",
    "EXPORT_NOTE", "EXPORT_RUNNING", "EXPORT_SIDE", "EXPORT_STAGE_WORDS", "EXPORT_TITLE",
    "IMPORT", "IMPORTING", "IMPORT_AGAIN", "IMPORT_GO", "IMPORT_JOB_SIDE", "IMPORT_JOB_TITLE",
    "IMPORT_KIND", "IMPORT_NEXT", "IMPORT_NOTE", "IMPORT_NOTE_CHOSEN", "IMPORT_RESULTS_LABEL",
    "IMPORT_RUNNING", "IMPORT_SIDE", "IMPORT_STAGE_WORDS", "IMPORT_TITLE", "KINDS",
    "LEFT_ON_DRIVE", "LIST_LINE", "LOOK_AGAIN", "NAME_LABEL", "NAME_NOTE", "NEXT_SERVER",
    "NEXT_SERVER_STEP",
    "NOTHING_ADDED", "NOT_HERE", "NOT_PACKAGES_NEXT", "NOT_READ", "NO_PACKAGE_WRITTEN",
    "NO_RESULTS_HERE", "NO_TASK", "OWN_DISK_DONE", "OWN_DISK_EXPORT", "OWN_DISK_IMPORT",
    "PACKAGES_TITLE", "RESULTS_DUTY", "RESULTS_DUTY_HERE", "RESULTS_LABEL", "RESULTS_LEFT_OUT",
    "RESULTS_NEXT", "RESULTS_OFF", "RETRYING", "RETRY_UNVERIFIED", "REUSED_WORKSPACE_STAGE",
    "SHOW_FOLDER_NAMES",
    "SHOW_IN_MODELS", "SHOW_THEM_IN_MODELS", "SOURCES_LABEL", "STATE_WORDS", "STAYING_WORDS",
    "TARGET_LABEL", "TOPIC_HELP", "added_runs", "ancestors_box", "best_weights_line", "busy",
    "cancel_words",
    "closing", "dismissed",
    "done_facts", "export_done_html",
    "export_ended_html", "export_holds", "export_need", "folder_names", "folder_words",
    "import_done_html", "import_side",
    "import_ended_html", "import_into", "job_foot", "job_roots", "name_note_html", "next_step",
    "not_in_it_words",
    "not_packages_words", "published", "read_export_job", "read_job", "refusal",
    "recorded_model_html", "results_box", "retry_html", "retry_primary", "running_html",
    "shown_key", "size_row", "slot_need",
    "sources_box",
    "stage_name", "stage_words", "task_words", "transfer_notice", "transfer_row", "unfinished",
    "what_goes_html",
]
