"""
Moving a workspace and its models: the service behind the package export and import
====================================================================================
`docs/working/packages/SPEC.md` §B, §C and §D (the package round, 2026-12-01).
A **package** is a plain folder in the transfer folder
(`server_settings.transfer_directory`, usually a USB drive's), written by one
data job and read by another (`src.kg.package_format`,
`src.evaluation.package_transfer`). This module is to them what
`workspace_builds` is to a build: it resolves every folder and file once,
says every problem a form can know before the job starts, and starts the job
in the runner's data slot (`TrainingManager.start_data_job`).

**Names only, resolved by listing.** A form names a workspace, a model by
its listed key (`ModelChoice`, `CheckpointItem.key`) and a package by its
folder name; each is found again in the server's own list
(`server_lists.resolve_workspace`, `list_checkpoints`, `resolve_package`),
never joined onto a path from a request.

**Export** (`plan_export`, `check_export`, `start_export`): what goes, its
size and the drive's room for it. For a model, the run of the chosen file and
its **ancestor chain** in the same workspace, from one listing of the
workspace's checkpoints (`server_lists.list_family`: each child under the
exact file its record names, by digest), which go whole while Models' box
**Include the runs it was trained from** is ticked and travel as the
package's lineage when it is not; past the workspace, the chain goes on as
lineage only, through another listed workspace (`ExportPlan.base_elsewhere`
names where the workspace's chain stops) and through the grey generations a
package import recorded here (`docs/working/packages/SPEC.md` I.2.2). With
the box **Include its test results and test data** ticked, the test results
kept here for the checkpoints that go (`package_results.gather`, read only
then, I.2.3). A run a training of this service writes now
(`TrainingManager.writing_run_dirs`) is refused (§B.3). The source files are
the four the workspace's dataset record names, kept in the store. Before a
start, the staging an earlier export left on a drive pulled while it ran is
removed (`TrainingManager.remove_leftovers`, §C.5).

**Import** (`preview_import`, `check_import`, `start_import`): what the
package adds here, by the relations of §C.2 (the same dataset already here,
a new one under a free name or a taken one; each run new, here already, or
another of its name; the gene fixture; each source kept or to add), read from
this server's files and the package's record only (nothing on the drive is
unpickled but, for a continued model whose run it carries, that one file,
bound to its listed digest, for where its best weights are), with the
generations of its lineage no listed workspace here holds and, when it
carries test results, how this server's results registry would take them
(`package_results.preview`, I.3.8). A start previews again, and refuses a
form that no longer matches what it was shown (§C.3 step 2); it adds the
test results only when the form's box is ticked.

**The drive** (`folder_facts`, §D.2 to §D.4): its device number (bound by
the job, ``--device``), its free space, whether the service can write there,
whether it is the server's own disk (`package_transfer.own_disk`, the one
rule the export says it by too), which is warned of and never refused, and
the names a page shows it by, never its path: the drive's (its mount point's
last part, `_mount_point`) and the folder's own.

**One function decides each form's problems** (`check_export`,
`check_import`), field by field; a start refuses with the same words, and
every folder, file and name of a start comes from one reading of the saved
settings (`training_manager.start_from_one_reading`), so an Apply landing
while they are resolved has the start resolved again (§B.1, §C.3).

Module: src/api/services/packages.py
"""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Collection, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from src.api.services import server_lists
from src.api.services.server_lists import ServerListRefused
from src.api.services.training_manager import (
    INPUTS_WORKSPACES_ROOT,
    refusal_logged,
    start_from_one_reading,
    training_manager,
)
from src.config import server_settings, system_refusals
from src.config.deployment_settings import (
    KEY_REGISTRY,
    KEY_SOURCES_DIR,
    KEY_TRANSFER_DIR,
    KEY_WORKSPACES_ROOT,
)
from src.config.kg_sources import ROLE_NAMES, SOURCE_ROLES
from src.evaluation.package_transfer import (
    DRIVE_MARGIN,
    NO_SOURCES_FOLDER,
    REGISTRY_UNUSABLE,
    SOURCES_FOLDER_UNUSABLE,
    TransferRefused,
    fixture_files,
    lineage_argument,
    own_disk,
    run_here,
)
from src.kg.package_format import (
    LINEAGE_FILES_MAX,
    LINEAGE_MAX,
    MAX_MEMBERS,
    TOPS,
    Generation,
    Manifest,
    package_name_problem,
)
from src.kg.workspace_build import MIN_FREE_BYTES
from src.utils.csv_cells import is_sha256
from src.utils.file_modes import size_words

__all__ = [
    "DRIVE_MARGIN", "EXPORT_KIND", "IMPORT_KIND", "CarriedResults", "ExportForm", "ExportPlan",
    "FolderFacts", "ImportForm", "ImportPreview", "ModelChoice", "check_export",
    "check_import", "default_package_name", "folder_facts", "plan_export", "preview_import",
    "start_export", "start_import",
]

#: A package's folder of source files (A.2).
SOURCES_TOP = TOPS[2]
#: The runner's job types (their `JOB_TYPES` rows).
EXPORT_KIND = "package_export"
IMPORT_KIND = "package_import"
#: The keys of a form's problems (`check_export`, `check_import`): its fields, and the
#: folders and facts it needs.
WORKSPACE, MODEL, NAME, SOURCES, TRANSFER, SPACE = (
    "workspace", "model", "name", "sources", "transfer_dir", "space")
PACKAGE, WORKSPACES_ROOT, RUNS, FIXTURE, HERE = (
    "package", "workspaces_root", "runs", "fixture", "here")
#: Two more of an export's (I.2.1): its test results, and the runs it was
#: trained from (a lineage longer than an export is given, I.2.4).
RESULTS, ANCESTORS = "results", "ancestors"
#: A run a training of this service writes now (§B.3).
LIVE_RUN = "Its run is being trained now. Export it once training ends."
#: A chosen file whose record is not a model's (E.7).
NOT_A_MODEL = "Its record cannot be read here."
#: A chosen file trained on another dataset than the one its workspace holds (E.7, BACKLOG 15).
OTHER_DATASET = "Trained on another dataset than this workspace's."
#: Export again's model whose file no longer holds the model its export recorded (its
#: ``sha256``, `ModelChoice.sha256`; KI-EXPORT-RETRY-IDENTITY).
RETRY_CHANGED = ("Its file no longer holds the model this export recorded. Choose the model "
                 "again and start a new export.")
#: Export again's model whose export recorded no fingerprint to retry it by (a record this
#: service did not write: every export since the first records it).
RETRY_UNRECORDED = ("This export's record names no fingerprint for its model, so it cannot be "
                    "retried. Choose the model again and start a new export.")
#: The service cannot write where the package goes (§D.4).
NOT_WRITABLE = "The service cannot write to the transfer folder."
#: A form that no longer matches what the folder or this server holds (§C.3 step 2).
CHANGED = "What the folder or this server holds changed since it was shown. Look at it again."
#: Why a package's preview is refused when this server cannot tell whether its dataset is
#: here (N3 fix round 6, P6-2, 2026-12-20): said before the refused read's words.
HERE_UNKNOWN = "Whether this package's dataset is here already cannot be known"
#: Nothing the package holds would be added (§C.4).
EVERYTHING_HERE = "Everything in it is here already."
#: Nothing but its test results would be added, and they cannot be (§C.4,
#: I.3.5; review Q5-R2): said with why, after ": ".
NOTHING_ELSE_HERE = ("Everything else in it is here already, and its test results cannot be "
                     "added")
#: An export asked for test results with no results registry set (I.2.1).
NEEDS_REGISTRY = "Needs a results registry."
#: An export whose package would list more files than a record takes (I.2.1, A.4).
TOO_MANY_FILES = (f"The package would list more than {MAX_MEMBERS:,} files. Leave out its test "
                  "results or the runs it was trained from.")
#: Why an import adds none of a package's test results, said after "Test
#: results not added: " (I.3.5): no registry set, one that cannot be used
#: (`package_transfer.REGISTRY_UNUSABLE`, the job's words too), not room for
#: the staging the check needs (`package_results`' sentence, restated
#: without its full stop and pinned), or the import box left unticked. Each
#: is a clause in one form, lowercase and with no full stop of its own, so a
#: page composes each alike (review Q5-RB-5).
NO_REGISTRY_HERE = "no results registry is set here"
RESULTS_NO_SPACE = "needs {need} free in the results registry, {free} is free"
RESULTS_LEFT_OUT = "left out on import"
#: The operations that continue a run, whose best weights an earlier run may
#: hold (`run_plan._locate_best_weights`; `bundle.record.OPERATIONS`).
_CONTINUED = ("resume", "extend")
#: The largest model file a preview reads to say where its best weights are.
_PREVIEW_READ_MAX = 512 * 1024 * 1024
#: Where the kernel lists this process's mounts (proc(5)).
_MOUNTINFO = Path("/proc/self/mountinfo")
#: The task word of a base model in a default package name (§B.4).
BASE_WORD = "base"
#: How long a package name may be (`package_format.package_name_problem`'s rule).
_NAME_MAX = 64
_NOT_NAME_CHAR = re.compile(r"[^a-z0-9_.-]")


def _sentence(text: Any) -> str:
    """A refusal's words as a sentence: its first letter capitalised, ending in a full stop."""
    text = " ".join(str(text).split())
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "?", "!")) else text + "."


def _workspaces_here(environ: Mapping[str, str] | None) -> tuple[Any, ...]:
    """**The listed workspaces, for a reader that decides by what is here** (the export
    plan's workspace item, the import preview's same dataset, the import form's name):
    `server_lists.list_workspaces`' items, or, when it offers none and says why (the
    workspaces root's listing the system refused, R1), that refusal, never an empty list
    taken for "nothing here" (N3 fix round 6, P6-2, 2026-12-20: the preview offered a dataset
    here as a new one, the plan said "it is not listed now").

    Raises:
        ServerListRefused: the workspaces root cannot be listed now (its words).
    """
    listing = server_lists.list_workspaces(environ=environ)
    if listing.problem is not None:
        raise ServerListRefused(listing.problem)
    return listing.items


# =============================================================================
# The drive
# =============================================================================
@dataclass(frozen=True)
class FolderFacts:
    """The transfer folder as it is now (§D.2 to §D.4): its device number
    (which a job binds, ``--device``), its free bytes, whether the service may
    write and enter it, and whether it is on the server's own disk; and the
    names a page shows it by, never its path (owner question PKM-07,
    2026-12-02): the drive's (`drive_name`, its mount point's last part, as a
    desktop names an automounted drive after its volume label; None on the
    server's own disk or when the mounts cannot be read) and the folder's own
    (`folder_name`)."""

    device: int
    free_bytes: int
    writable: bool
    own_disk: bool
    drive_name: Optional[str]
    folder_name: str


def _unescaped(field_text: str) -> str:
    """A mountinfo field as the path it names: the kernel writes a space, a
    tab, a newline and a backslash as three octal digits after a backslash."""
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), field_text)


def _mount_point(folder: Path, mountinfo: Optional[Path] = None) -> Optional[Path]:
    """**The mount point `folder` sits on**, from the mounts the kernel lists
    for this process (``/proc/self/mountinfo``, its fifth field): the longest
    that is the folder or one of its parents. None when the list cannot be
    read (not Linux). A line ends at a newline only: the kernel escapes a
    newline in a field and leaves every other line break as it is (a volume
    label may hold one), so the file is read as bytes, with no newline
    translation, and split there (review Q5-R3).
    The one reader of it (`folder_facts`); `folder` is resolved by the caller."""
    try:
        text = Path(mountinfo or _MOUNTINFO).read_bytes().decode("utf-8", "surrogateescape")
    except OSError:
        return None
    found: Optional[Path] = None
    for line in text.split("\n"):
        fields = line.split(" ")
        if len(fields) < 5:
            continue
        point = Path(_unescaped(fields[4]))
        if (point == folder or point in folder.parents) and (
                found is None or len(point.parts) >= len(found.parts)):
            found = point
    return found


def folder_facts(folder: Path, *, environ: Optional[Mapping[str, str]] = None) -> FolderFacts:
    """**The transfer folder's facts**: one stat for its device, its free
    space, `os.access` for writing and entering it, whether it is on the
    server's own disk, the device of ``/`` or of the workspaces root in effect
    (`package_transfer.own_disk`, the export's own rule), and its names: the
    drive's, its mount point's last part when it is on a mounted drive of its
    own (not the server's own disk, nor ``/``; `_mount_point`), and its own.
    Reads no file but the kernel's list of mounts.

    Raises:
        OSError: the folder cannot be stat-ed (a drive pulled meanwhile).
    """
    folder = Path(folder)
    device = os.stat(folder).st_dev
    free = shutil.disk_usage(folder).free
    root = server_settings.workspaces_root(environ)
    disk = own_disk(folder, Path(root.value) if root.available else None)
    point = None if disk else _mount_point(folder.resolve())
    return FolderFacts(device=device, free_bytes=free,
                       writable=os.access(folder, os.W_OK | os.X_OK), own_disk=disk,
                       drive_name=point.name if point is not None and point.name else None,
                       folder_name=folder.name)


def _transfer(environ: Optional[Mapping[str, str]]
              ) -> Tuple[Optional[Path], Optional[FolderFacts], Optional[str]]:
    """The transfer folder in effect, its facts, and why it cannot be used
    now (None when it can be read): not set, not there now (its drive
    unplugged, `Setting.missing`: the setting's own neutral words,
    `server_settings.TRANSFER_DIR_NOT_THERE`), refused, or unreadable."""
    setting = server_settings.transfer_directory(environ)
    if not setting.available:
        return None, None, setting.problem
    folder = Path(setting.value)
    try:
        return folder, folder_facts(folder, environ=environ), None
    except OSError as exc:
        return folder, None, (f"The transfer folder cannot be read now "
                              f"({exc.strerror or type(exc).__name__}).")


def _taken(folder: Optional[Path]) -> FrozenSet[str]:
    """The names in the transfer folder, every entry's (a package, a folder
    that is not one, a file): a package is never written over any of them."""
    if folder is None:
        return frozenset()
    try:
        return frozenset(entry.name for entry in os.scandir(folder))
    except OSError:
        return frozenset()


def _is_taken(name: str, taken: Collection[str]) -> bool:
    """Whether `name` is among `taken`, compared by `casefold` (FAT and exFAT fold case)."""
    folded = name.casefold()
    return any(str(other).casefold() == folded for other in taken)


# =============================================================================
# The package name (§B.4)
# =============================================================================
def _name_part(text: Any) -> str:
    """A part of a default name: lowercase, each character outside
    ``[a-z0-9_.-]`` turned into ``-``."""
    return _NOT_NAME_CHAR.sub("-", str(text).lower())


def default_package_name(workspace: str, task: Optional[str], taken: Collection[str],
                         today: date) -> str:
    """**The name a package is offered under** (§B.4): ``<workspace>-<YYYYMMDD>``,
    or for a model ``<workspace>-<task>-<YYYYMMDD>`` (`task` the model record's
    task, ``base`` for a base model), lowercase, each character outside
    ``[a-z0-9_.-]`` turned into ``-``, the workspace part cut so the whole stays
    within 64 characters (its leading and trailing ``-``, ``_`` and ``.``
    stripped), and ``-2``, ``-3``, up to ``-99`` appended while the folder
    holds the name (compared by `casefold`). With every one of them taken, the
    last is returned, which the name's check then refuses."""
    tail = "-" + "-".join(part for part in (_name_part(task) if task is not None else None,
                                            today.strftime("%Y%m%d")) if part)
    base = _name_part(workspace).strip("-_.") or "workspace"
    name = ""
    for count in range(1, 100):
        suffix = "" if count == 1 else f"-{count}"
        room = _NAME_MAX - len(tail) - len(suffix)
        head = base[:max(room, 1)].rstrip("-_.") or base[:1]
        name = f"{head}{tail}{suffix}"
        if not _is_taken(name, taken):
            return name
    return name


# =============================================================================
# Export
# =============================================================================
@dataclass(frozen=True)
class ModelChoice:
    """The model Models selected: its workspace's listed name, and its listed
    key (`CheckpointItem.key`, ``architecture/run/file``). `sha256`: None for a
    new export, whose model is whatever the file at that key holds when it is
    planned; for **Export again** the full fingerprint its export recorded
    (`ExportForm.from_inputs`), the one model it retries: `plan_export` refuses
    another file there (`RETRY_CHANGED`, a value not a SHA-256
    `RETRY_UNRECORDED`) and the export's worker is given this fingerprint, so a
    file changed after planning is refused there too (KI-EXPORT-RETRY-IDENTITY)."""

    workspace: str
    key: str
    sha256: Optional[str] = None


@dataclass(frozen=True)
class ExportForm:
    """What the export form says: the workspace's listed name, the package's
    name, whether the source files go too, and for a model package the model
    (`ModelChoice`) and Models' two boxes (I.2.1): whether the runs it was
    trained from go whole (`include_ancestors`, ticked by default) and
    whether its test results and test data go (`include_results`, unticked
    by default). Values are kept as given (`check_export` says what is wrong
    with them)."""

    workspace: str
    name: str
    include_sources: bool
    model: Optional[ModelChoice] = None
    include_ancestors: bool = True
    include_results: bool = False

    @classmethod
    def from_inputs(cls, inputs: Mapping[str, Any]) -> "ExportForm":
        """The form an export job recorded (`start_export`'s ``inputs``), for
        **Export again** after a refresh: the values as submitted, the
        ancestors box ticked unless the job recorded it unticked (a job
        recorded before the box existed carried them), the results box
        ticked only when recorded so, the model with the fingerprint its export
        recorded (`ModelChoice.sha256`; "" for a record that names none, never the
        file's now). Nothing is checked here."""
        inputs = inputs if isinstance(inputs, Mapping) else {}
        model = inputs.get("model")
        choice = (ModelChoice(str(model.get("workspace", "")), str(model.get("key", "")),
                              model["sha256"] if isinstance(model.get("sha256"), str) else "")
                  if isinstance(model, Mapping) else None)
        return cls(workspace=str(inputs.get("workspace") or ""),
                   name=str(inputs.get("package") or ""),
                   include_sources=inputs.get("include_sources") is True, model=choice,
                   include_ancestors=inputs.get("include_ancestors") is not False,
                   include_results=inputs.get("include_results") is True)


@dataclass(frozen=True)
class CarriedResults:
    """The test results an export would carry, for one choice of the
    ancestors box (I.2.3, I.6.1): how many kept reports, on how many data
    versions, their bytes and files in the package, and how many of the
    carried checkpoints' results stay here, by cause
    (`package_results.Gathered.staying`: ``unchecked``, a report or its
    version that does not pass its checks here; ``not_kept``, a ledger record
    whose report the registry does not keep). Read by the service without
    the workspace's binding, so the child's count, said when it ends, is the
    final one (I.2.3)."""

    reports: int
    versions: int
    size_bytes: int
    files: int
    staying: Mapping[str, int]


@dataclass(frozen=True)
class _Found:
    """One `package_results.gather` as the plan counts it: reports, their
    bytes and files, each data version's bytes and files by label, and what
    stays by cause."""

    reports: int
    report_bytes: int
    report_files: int
    versions: Mapping[str, Tuple[int, int]]
    staying: Mapping[str, int]


def _carried(*found: _Found) -> CarriedResults:
    """The results of the runs that go, from their gathers (a version that
    the reports of two gathers were measured on goes once)."""
    versions: Dict[str, Tuple[int, int]] = {}
    staying: Dict[str, int] = {}
    for part in found:
        versions.update(part.versions)
        for cause, count in part.staying.items():
            staying[cause] = staying.get(cause, 0) + count
    return CarriedResults(
        reports=sum(part.reports for part in found), versions=len(versions),
        size_bytes=sum(part.report_bytes for part in found)
        + sum(size for size, _files in versions.values()),
        files=sum(part.report_files for part in found)
        + sum(files for _size, files in versions.values()),
        staying=staying)


@dataclass(frozen=True)
class ExportPlan:
    """What an export of the form would write, from this server's lists
    (`plan_export`). `runs` are ``(layout, run)``, the ancestors' first and
    the chosen model's last; `run_files` and `log_files` count their
    checkpoints and logs; `base_elsewhere` names the workspace holding the
    parent where the chain stops (None: it stops at a base, or the parent is
    in no listed workspace); the bytes of the workspace (with its build record
    and fixture) and of the runs; `fixture` whether the gene fixture goes;
    `sources` the digests the dataset record names by role, `sources_bytes`
    their size when all are kept here, `sources_cause` why they cannot go
    (None: they can), whether or not the form sends them (`total_bytes` and
    `need_bytes` take the form's choice), and `sources_unread` the roles among
    them whose kept file's read the system refused, which that cause says in the
    store's words (N3 fix round 3, 2026-12-20: a refusal, never "not kept here"), and
    `sources_refused` whether that cause is a read the system refused: such a file's, or,
    before any file, the dataset record's or the manifest's (N3 fix round 4, P4-1:
    never "It names no source files."); `default_name` (§B.4) and `taken`,
    the names in the transfer folder; `folder` its facts, `folder_cause` why
    it cannot be used now; `live_run` whether a run that goes is being
    trained now; `record_cause` why the chosen file cannot go (its record,
    its dataset).

    Models' two boxes (I.2.1), whichever way the form has them: the runs it
    was trained from in the workspace (`ancestor_runs`, base first, among
    `runs`), their checkpoint files (`ancestor_files`) and bytes, logs
    included (`ancestor_bytes`), which go whole while the ancestors box is
    ticked and travel as lineage when it is not (`lineage`); `beyond`, the
    runs found past the workspace (I.2.2), base first, each with the listed
    workspace it is in (None: a generation a package import recorded here,
    grey), which travel as lineage only; `best_weights_in`, the run
    ``(layout, run)`` holding the chosen file's best weights when it is not
    the file's own run (Continue of the model there needs it: the form says
    so when it does not go), and `best_weights_file` that file's name in it
    (`CheckpointItem.best_weights_file`; the owner's D3 of 2026-12-06: the
    form names the file and the run), and `stage` the chosen file's learning
    stage as its record says it (the review of ce5406a: which continuations
    of the other server the form names, a fine-tuned model being no
    Fine-tune's parent). `results` the test results that would go, by
    the ancestors box's value (`CarriedResults`), read only for a form whose
    results box is ticked (None otherwise; a value whose results cannot go
    is not a key), and `results_cause` why they cannot go whichever way the
    ancestors box is (no results registry, one refused, or a result of the
    model's own run that cannot travel), said for a model package whatever
    the results box; `results_cause_for` adds, with the ancestors box
    ticked, why the ancestors' cannot (review Q5-R1)."""

    runs: Tuple[Tuple[str, str], ...]
    run_files: int
    log_files: int
    base_elsewhere: Optional[str]
    workspace_bytes: int
    run_bytes: int
    fixture: bool
    sources: Mapping[str, str]
    sources_bytes: Optional[int]
    sources_cause: Optional[str]
    default_name: str
    taken: FrozenSet[str]
    folder: Optional[FolderFacts]
    folder_cause: Optional[str]
    live_run: bool
    record_cause: Optional[str]
    ancestor_runs: Tuple[Tuple[str, str], ...] = ()
    ancestor_files: int = 0
    ancestor_bytes: int = 0
    beyond: Tuple[Tuple[Optional[str], Generation], ...] = ()
    best_weights_in: Optional[Tuple[str, str]] = None
    best_weights_file: Optional[str] = None
    stage: Optional[str] = None
    results: Optional[Mapping[bool, CarriedResults]] = None
    results_cause: Optional[str] = None
    sources_unread: tuple[str, ...] = ()
    sources_refused: bool = False
    #: Internal: what a start needs and a form does not show.
    _workspace_dir: Optional[Path] = field(default=None, repr=False, compare=False)
    _fingerprint: Optional[str] = field(default=None, repr=False, compare=False)
    _model: Optional[Tuple[str, str, str, str]] = field(default=None, repr=False, compare=False)
    _transfer: Optional[Path] = field(default=None, repr=False, compare=False)
    _sources_dir: Optional[Path] = field(default=None, repr=False, compare=False)
    _not_trainable: Optional[str] = field(default=None, repr=False, compare=False)
    _workspace_files: int = field(default=0, repr=False, compare=False)
    _ancestor_logs: int = field(default=0, repr=False, compare=False)
    _ancestor_generations: Tuple[Generation, ...] = field(default=(), repr=False,
                                                          compare=False)
    _registry: Optional[Path] = field(default=None, repr=False, compare=False)
    _ancestors_results_cause: Optional[str] = field(default=None, repr=False, compare=False)

    def results_cause_for(self, include_ancestors: bool) -> Optional[str]:
        """**Why the test results cannot go with the ancestors box as the
        form has it** (I.2.3, review Q5-R1): `results_cause` either way;
        ticked, else why the ancestors' results cannot (a version or report
        only they were measured on that cannot travel, or the registry
        refusing it). Unticked, the ancestors' are not read for the package,
        as the export job gathers only the checkpoints it carries. The
        results box's problem in `check_export`, and a form's words."""
        if self.results_cause is not None or not include_ancestors:
            return self.results_cause
        return self._ancestors_results_cause

    def lineage(self, include_ancestors: bool) -> Tuple[Generation, ...]:
        """**The runs the model was trained from that the package does not
        carry**, base first, the nearest `LINEAGE_MAX` (I.2.2): those found
        past the workspace (`beyond`), then, with the ancestors box
        unticked, the workspace's own (`ancestor_runs`). The export's
        ``--lineage`` (`start_export`, `package_transfer.lineage_argument`)."""
        found = tuple(generation for _workspace, generation in self.beyond)
        if not include_ancestors:
            found += self._ancestor_generations
        return found[-LINEAGE_MAX:]

    def _results_for(self, include_ancestors: bool, include_results: bool
                     ) -> Optional[CarriedResults]:
        if not include_results or self.results is None:
            return None
        return self.results.get(bool(include_ancestors))

    def total_bytes(self, include_sources: bool, include_ancestors: bool = True,
                    include_results: bool = False) -> int:
        """What the package would hold for a form's choices: the workspace,
        the model's run and, with the ancestors box (`include_ancestors`), the
        runs it was trained from, the source files when `include_sources`
        (the form's box) sends them, and the test results when
        `include_results` does (those of the runs that go, as read)."""
        runs = self.run_bytes - (0 if include_ancestors else self.ancestor_bytes)
        sources = (self.sources_bytes or 0) if include_sources else 0
        results = self._results_for(include_ancestors, include_results)
        return (self.workspace_bytes + runs + sources
                + (results.size_bytes if results is not None else 0))

    def margin(self) -> int:
        """The free space kept beyond the package (§D.3): `DRIVE_MARGIN` on a
        drive, `MIN_FREE_BYTES` on the server's own disk."""
        return MIN_FREE_BYTES if self.folder is not None and self.folder.own_disk \
            else DRIVE_MARGIN

    def need_bytes(self, include_sources: bool, include_ancestors: bool = True,
                   include_results: bool = False) -> int:
        """**The free space the transfer folder must have** for the package a
        form with these choices makes (§D.3): `total_bytes` and the
        `margin`. The one need: `check_export` asks it with the form's
        choices (and so `start_export` refuses by it), and a form's need line
        says it for the boxes as they are (review P4-R5, 2026-12-01). The
        plan holds no choice of its own, so a plan made for either choice
        gives the form's need (review NF-1, 2026-12-02; I.2.1)."""
        return self.total_bytes(include_sources, include_ancestors,
                                include_results) + self.margin()

    def _files(self, include_sources: bool, include_ancestors: bool,
               include_results: bool) -> int:
        """How many files the package would list for a form's choices."""
        count = self._workspace_files + self.run_files + self.log_files
        if not include_ancestors:
            count -= self.ancestor_files + self._ancestor_logs
        if include_sources:
            count += len(self.sources)
        results = self._results_for(include_ancestors, include_results)
        return count + (results.files if results is not None else 0)


class _NotListed(ServerListRefused):
    """A form naming what the server does not list: `key` is its field."""

    def __init__(self, key: str, words: str) -> None:
        super().__init__(words)
        self.key = key


def _size(path: Path) -> Optional[int]:
    """A regular file's size by `lstat`, or None (absent, a link, not a file)."""
    import stat

    try:
        info = os.lstat(path)
    except OSError:
        return None
    return info.st_size if stat.S_ISREG(info.st_mode) else None


def _workspace_part(ws: Path, fingerprint: Optional[str]) -> Tuple[int, int, bool]:
    """The bytes and the number of the workspace's files that go (the eight
    bound files, its build record when it has one, its fixture's three files
    when its reader passes, as the export carries it) and whether the
    fixture goes."""
    from src.kg.package_format import workspace_paths
    from src.kg.task_fixture import FIXTURE_RECORD, TaskFixtureError, fixture_dir, \
        read_gene_fixture

    fixture = False
    if fingerprint is not None and os.path.lexists(fixture_dir(ws) / FIXTURE_RECORD):
        try:
            read_gene_fixture(ws, manifest_sha256=fingerprint)
            fixture = True
        except (TaskFixtureError, OSError):
            fixture = False
    build = _size(ws / "workspace_build.json") is not None
    total = 0
    paths = workspace_paths(build_record=build, fixture=fixture)
    for path in paths:
        total += _size(ws / path.split("/", 1)[1]) or 0
    return total, len(paths), fixture


def _named_sources(ws: Path) -> tuple[dict[str, str], str | None]:
    """The source digests the workspace's dataset record names by role (none
    for a synthetic workspace or one whose record is refused for what it holds):
    the one record read through its reader, against the graph digest the manifest
    binds; no graph file is hashed. And, when a read the system refused stops it,
    that read in its words (None otherwise).

    **A read the system refused is no record that names none** (N3 fix round 4,
    P4-1, 2026-12-20): the dataset record's (R2, `DatasetRecordRefused.refused`) in
    its reader's words, logged there; the manifest's at its stage, by its class
    with the administrator's step (`system_refusals`), logged here once. Each had
    been "It names no source files.", the same form's workspace line saying the
    record's refusal."""
    from src.kg.artifacts import (
        MANIFEST_FILENAME,
        DatasetRecordRefused,
        manifest_section,
        read_split_manifest,
        verify_dataset_record,
    )

    try:
        manifest = read_split_manifest(ws)
        artifacts = manifest_section(manifest.manifest, manifest.identity.path, "artifacts")
        record = verify_dataset_record(manifest, artifacts.get("kg"))
    except DatasetRecordRefused as exc:
        return {}, (str(exc) if exc.refused is not None else None)
    except OSError as exc:
        path = ws / MANIFEST_FILENAME
        said, step = refusal_logged(exc, system_refusals.READ,
                                    f"The workspace's manifest {path} could not be read")
        return {}, f"{path} could not be read ({said}). {step}"
    except ValueError:
        return {}, None
    named = {}
    for entry in record.record.get("sources") or []:
        if isinstance(entry, Mapping) and entry.get("role") in SOURCE_ROLES \
                and isinstance(entry.get("digest"), str):
            named[entry["role"]] = entry["digest"]
    return named, None


def _sources_part(named: Mapping[str, str], environ: Optional[Mapping[str, str]]
                  ) -> Tuple[Optional[Path], Optional[int], Optional[str], tuple[str, ...]]:
    """The source files folder, the bytes of the files `named` when every one
    is kept there (`source_store.resolve_entry`: one regular file with a
    receipt saying it was checked as buildable), why they cannot go, and the
    roles whose kept file's read the system refused.

    **A kept file whose read the system refused is no missing one** (N3 fix
    round 3, P3-1, 2026-12-20; the store's refusal carries the read's class,
    `source_store.READ_REFUSED`): its role is said in the store's words (its
    stage, the class) after its name, each class's next step once after them
    all (`system_refusals.said_together`). It had been "Not all 4 are kept
    here: HPO.", which sends the operator to a Get the store refuses too. The
    store's steps are its refusal's field (`SourceRefused.steps`), its facts taken
    by them (`system_refusals.facts_of`; N3 fix round 7, 2026-12-21)."""
    from src.kg import source_store

    if not named:
        return None, None, "It names no source files.", ()
    setting = server_settings.sources_directory(environ)
    if not setting.available:
        return None, None, setting.problem, ()
    root = Path(setting.value)
    total, missing = 0, []
    unread: dict[str, str] = {}
    steps: list[str] = []
    refused_causes = set(source_store.READ_REFUSED.values())
    for role in SOURCE_ROLES:
        if role not in named:
            continue
        try:
            entry = source_store.resolve_entry(root, role, named[role])
        except source_store.SourceRefused as exc:
            if exc.cause in refused_causes:
                # The store's facts, its steps from its field (N3 fix round 7): its words say
                # them after the facts as sentences, which no split of the words tells apart.
                unread[role] = system_refusals.facts_of(str(exc), exc.steps)
                steps += exc.steps
            else:
                missing.append(ROLE_NAMES[role])
            continue
        total += int(entry.size_bytes or 0)
    if unread:
        absent = [f"Not all {len(named)} are kept here: {', '.join(missing)}"] if missing else []
        return root, None, system_refusals.said_together(
            absent + [f"{ROLE_NAMES[role]}: {words}" for role, words in unread.items()] + steps
        ), tuple(unread)
    if missing:
        return root, None, f"Not all {len(named)} are kept here: {', '.join(missing)}.", ()
    return root, total, None, ()


def _run_dirs(ws: Path, runs: Tuple[Tuple[str, str], ...]) -> List[Path]:
    from src.utils.checkpoint_paths import RUNS_DIRNAME

    return [ws / RUNS_DIRNAME / layout / run for layout, run in runs]


def _logs(run_dir: Path) -> List[int]:
    """The sizes of a run's logs the export carries (``logs/progress.json``,
    ``logs/train_*.json``: the names the package format takes), regular files only."""
    from src.kg.package_format import member_path_problem
    from src.utils.checkpoint_paths import RUN_LOGS_DIRNAME, RUNS_DIRNAME

    logs = run_dir / RUN_LOGS_DIRNAME
    try:
        names = sorted(entry.name for entry in os.scandir(logs))
    except OSError:
        return []
    sizes = []
    prefix = f"{RUNS_DIRNAME}/{run_dir.parent.name}/{run_dir.name}/{RUN_LOGS_DIRNAME}/"
    for name in names:
        if member_path_problem(prefix + name) is not None:
            continue
        size = _size(logs / name)
        if size is not None:
            sizes.append(size)
    return sizes


def _generation(run: Sequence[Any], on_chain: Any, named: Collection[str]) -> Generation:
    """**One run the model was trained from, as a package's lineage states
    it** (I.1.2), from its listed files (`run`, `CheckpointItem`s): the
    stage, task, operation, family, dataset and parent of its file on the
    chain (`on_chain`, the one the run under it names), how many files it
    holds, and at most `LINEAGE_FILES_MAX` of them by name and digest, the
    files the run under it names as its parent (`named`, by digest) first,
    then ``last.pt``, then the rest by name; a file whose digest was not
    read is counted, never listed."""
    read = [item for item in run if item.sha256 is not None]
    read.sort(key=lambda item: (item.sha256 not in named, item.filename != "last.pt",
                                item.filename))
    return Generation(
        layout=on_chain.architecture, run=on_chain.run, task=on_chain.task,
        stage=on_chain.learning_stage, operation=on_chain.operation,
        family_id=on_chain.family_id, dataset_fingerprint=on_chain.dataset_fingerprint,
        parent_run=on_chain.parent_run, parent_sha256=on_chain.parent_sha256,
        files=len(run),
        checkpoints=tuple((item.filename, item.sha256) for item in read[:LINEAGE_FILES_MAX]))


def _walk(rows: Mapping[str, Any], start: Any) -> Tuple[List[Any], Any]:
    """The listed files of a family view from `start` up through each
    file's listed parent, nearest first, and the topmost one's row (None
    when `start` has none): a parent already passed ends it."""
    path, row, seen = [start], rows.get(start.key), {start.key}
    while row is not None and row.parent is not None and row.parent not in seen:
        seen.add(row.parent)
        parent = rows.get(row.parent)
        if parent is None:
            break
        row = parent
        path.append(row.item)
    return path, row


def _runs_of(path: Sequence[Any]) -> List[Tuple[Tuple[str, str], Any]]:
    """The runs a walk passes, nearest first, each with its file on the
    chain (the farthest file of it the walk passed)."""
    found: Dict[Tuple[str, str], Any] = {}
    for item in path:
        found[(item.architecture, item.run)] = item
    return list(found.items())


def _generations(runs: Sequence[Tuple[Tuple[str, str], Any]],
                 by_run: Mapping[Tuple[str, str], Sequence[Any]],
                 below: Sequence[Any]) -> List[Generation]:
    """`_runs_of`'s runs (nearest first, `below` the files of the run under
    the first) as generations, nearest first."""
    out = []
    for run, on_chain in runs:
        named = {item.parent_sha256 for item in below
                 if item.parent_run == run[1] and item.parent_sha256 is not None}
        out.append(_generation(by_run.get(run, ()), on_chain, named))
        below = by_run.get(run, ())
    return out


def _by_run(items: Sequence[Any]) -> Dict[Tuple[str, str], List[Any]]:
    out: Dict[Tuple[str, str], List[Any]] = {}
    for item in items:
        out.setdefault((item.architecture, item.run), []).append(item)
    return out


def _recorded(chain: Sequence[Mapping[str, Any]]) -> List[Generation]:
    """A family row's grey chain (`FamilyRow.lineage`, nearest first), as
    generations nearest first: an imported model exported again keeps its
    history, as a claim of the package it came in (I.2.2 step 3)."""
    return [Generation(
        layout=g["layout"], run=g["run"], task=g.get("task"), stage=g.get("stage"),
        operation=g.get("operation"), family_id=g.get("family_id"),
        dataset_fingerprint=g.get("dataset_fingerprint"), parent_run=g.get("parent_run"),
        parent_sha256=g.get("parent_sha256"), files=g["files"],
        checkpoints=tuple((c["file"], c["sha256"]) for c in g["checkpoints"]))
        for g in chain]


@dataclass(frozen=True)
class _Chain:
    """`_chain`'s answer: the chosen file's item; the workspace's runs that
    go with it, base first, the model's last; its listing by run; where the
    workspace's chain stops in another listed workspace; the workspace's
    ancestor runs as generations, base first; and the generations found past
    the workspace, base first, each with the listed workspace it is in (None:
    recorded here, grey)."""

    chosen: Any
    runs: Tuple[Tuple[str, str], ...]
    by_run: Dict[Tuple[str, str], List[Any]]
    elsewhere: Optional[str]
    ancestors: Tuple[Generation, ...]
    beyond: Tuple[Tuple[Optional[str], Generation], ...]


def _chain(form: ExportForm, environ: Optional[Mapping[str, str]]) -> _Chain:
    """**The chosen file's item and the runs it was trained from** (I.2.2),
    from one listing of the workspace's checkpoints and its family view
    (`server_lists.list_family`, each child under the exact file its record
    names). In the workspace, each run the chain passes is an ancestor run
    (it goes whole with the ancestors box). Past it, it goes on as lineage
    only: into another listed workspace (`parent_state` ``elsewhere``),
    listed once each and walked the same way, and through the grey
    generations a package import recorded here (``recorded``), added as
    they are. It stops at a base, at a parent unavailable here (whose link
    stays in the topmost generation's parent), at a run already passed, or
    once `LINEAGE_MAX` generations are found past the workspace (the
    nearest are kept)."""
    listing = server_lists.list_checkpoints(form.model.workspace, environ=environ)
    if not listing.available:
        raise _NotListed(MODEL, _sentence(listing.problem))
    chosen = next((item for item in listing.items if item.key == form.model.key), None)
    if chosen is None:
        raise _NotListed(MODEL, "The model to export is not listed in this workspace now.")
    family = server_lists.list_family(form.model.workspace, listing=listing, environ=environ)
    path, top = _walk({row.item.key: row for row in family.items}, chosen)
    by_run = _by_run(listing.items)
    walked = _runs_of(path)
    seen = {run for run, _item in walked}
    ancestors = _generations(walked[1:], by_run, by_run.get(walked[0][0], ()))
    elsewhere = top.parent_workspace if top is not None and top.parent_state == "elsewhere" \
        else None

    beyond: List[Tuple[Optional[str], Generation]] = []
    listed = {form.model.workspace}
    below = by_run.get(walked[-1][0], ())
    while top is not None and len(beyond) < LINEAGE_MAX:
        if top.parent_state == "recorded":
            for generation in _recorded(top.lineage):
                if (generation.layout, generation.run) in seen:
                    break
                seen.add((generation.layout, generation.run))
                beyond.append((None, generation))
            break
        if top.parent_state != "elsewhere" or top.parent_workspace in listed:
            break
        workspace, item = top.parent_workspace, top.item
        listed.add(workspace)
        other = server_lists.list_checkpoints(workspace, environ=environ)
        start = next((entry for entry in other.items if entry.sha256 == item.parent_sha256
                      and entry.run == item.parent_run), None)
        if start is None:
            break
        rows = server_lists.list_family(workspace, listing=other, environ=environ).items
        there, top = _walk({row.item.key: row for row in rows}, start)
        found = _runs_of(there)
        runs = []
        for run, on_chain in found:
            if run in seen:
                break
            runs.append((run, on_chain))
        if len(runs) < len(found):
            top = None  # a run already passed: the chain ends there
        other_runs = _by_run(other.items)
        beyond += [(workspace, generation)
                   for generation in _generations(runs, other_runs, below)]
        seen.update(run for run, _item in runs)
        if runs:
            below = other_runs.get(runs[-1][0], ())
    return _Chain(chosen=chosen, runs=tuple(run for run, _item in reversed(walked)),
                  by_run=by_run, elsewhere=elsewhere, ancestors=tuple(reversed(ancestors)),
                  beyond=tuple(reversed(beyond[:LINEAGE_MAX])))


def _best_weights_in(chosen: Any, by_run: Mapping[Tuple[str, str], Sequence[Any]]
                     ) -> Optional[Tuple[str, str]]:
    """The run ``(layout, run)`` holding the chosen file's best weights when
    another run does (`CheckpointItem.best_weights_run`), by its listed names
    when the workspace lists it."""
    key = chosen.best_weights_run
    if key is None:
        return None
    for run, items in by_run.items():
        if items and items[0].run_key == key:
            return run
    parts = key.split("/")
    return (parts[0], parts[1]) if len(parts) == 2 and all(parts) else None


def _registry_cause(environ: Optional[Mapping[str, str]]) -> Tuple[Optional[Path], Optional[str]]:
    """The results registry in effect, or why test results cannot go: none
    set (`NEEDS_REGISTRY`) or the setting's own refusal."""
    setting = server_settings.cohort_registry(environ)
    if setting.available:
        return Path(setting.value), None
    return None, NEEDS_REGISTRY if setting.unset else _sentence(setting.problem)


def _results_plan(registry: Path, ws: Path, chain: _Chain
                  ) -> Tuple[Optional[Mapping[bool, CarriedResults]], Optional[str],
                             Optional[str]]:
    """**The test results kept here for the checkpoints that would go**
    (I.2.3), read only when the form's results box is ticked:
    `package_results.gather` over the model's run's checkpoints, and apart
    over its ancestors' in the workspace, so the numbers follow the
    ancestors box; without the workspace's binding (the plan hashes no
    workspace file: the child's count is final). Returns them by the
    ancestors box's value, why none can go (the model's own run's results
    cannot travel, in I.2.5's words, or the registry refused them), and why
    the ancestors' cannot (None when they can): a refusal of the ancestors'
    gather keeps the box unticked free of it, as the export job gathers only
    the checkpoints it carries (review Q5-R1), and leaves ``True`` out of the
    results. **One of the two functions of the service that import
    `package_results`** (I.7.2 item 4)."""
    from src.evaluation import package_results
    from src.utils.checkpoint_paths import RUN_CHECKPOINTS_DIRNAME, RUNS_DIRNAME

    def files(runs: Sequence[Tuple[str, str]]) -> Dict[str, Path]:
        return {item.sha256: ws / RUNS_DIRNAME / layout / run / RUN_CHECKPOINTS_DIRNAME
                / item.filename for layout, run in runs
                for item in chain.by_run.get((layout, run), ()) if item.sha256 is not None}

    def found(checkpoints: Mapping[str, Path]) -> _Found:
        if not checkpoints:
            return _Found(0, 0, 0, {}, {})
        gathered = package_results.gather(registry, checkpoints)
        versions: Dict[str, Tuple[int, int]] = {}
        for copy in gathered.copies:
            if copy.checkpoint_sha256 is None:
                label = copy.path.split("/")[1]
                size, count = versions.get(label, (0, 0))
                versions[label] = (size + copy.size, count + 1)
        reports = gathered.results.reports if gathered.results is not None else ()
        return _Found(len(reports), sum(gathered.bytes_by_checkpoint.values()),
                      sum(1 for copy in gathered.copies if copy.checkpoint_sha256 is not None),
                      versions, dict(gathered.staying))

    def read(runs: Sequence[Tuple[str, str]]) -> Tuple[Optional[_Found], Optional[str]]:
        try:
            return found(files(runs)), None
        except package_results.ResultsRefused as exc:
            return None, _sentence(exc.words)
        except (ValueError, OSError) as exc:  # the registry, or its versions/, refused
            return None, _sentence(f"{REGISTRY_UNUSABLE}: {exc}")

    own, cause = read(chain.runs[-1:])
    if own is None:
        return None, cause, None
    theirs, ancestors_cause = read(chain.runs[:-1])
    results = {False: _carried(own)}
    if theirs is not None:
        results[True] = _carried(own, theirs)
    return results, None, ancestors_cause


def plan_export(form: ExportForm, environ: Optional[Mapping[str, str]] = None) -> ExportPlan:
    """**What an export of `form` would write, and whether it can** (§B.1
    step 1, §E.5, §E.7, I.2.1), from this server's lists and stats: the
    workspace and the model found again by their listed names, the ancestor
    chain and the lineage past the workspace (`_chain`), the bytes of
    everything that goes, the source files the dataset record names and
    whether they are kept here, where the chosen file's best weights are,
    the default name and the names taken in the transfer folder, its facts, a
    run being trained now, the chosen file's record, and, only when the
    form's results box is ticked, the test results kept here for the
    checkpoints that would go (`_results_plan`). Opens the workspace's
    checkpoints once (its listing, SPEC_4 C3; another listed workspace's
    where the chain goes on there) and reads its small JSON files; hashes no
    graph file.

    Raises:
        ServerListRefused: the workspace or the model is not one the server
            lists (no workspaces folder, a name that is not listed).
    """
    root = server_settings.workspaces_root(environ)
    if not root.available:
        raise _NotListed(WORKSPACE, root.problem)
    try:
        ws = server_lists.resolve_workspace(form.workspace, environ=environ)
    except ServerListRefused as exc:
        raise _NotListed(WORKSPACE, _sentence(exc)) from None
    try:
        listed = _workspaces_here(environ)
    except ServerListRefused as exc:
        # The root's listing refused at this second reading (R1): its words, as at the first,
        # never "it is not listed now" (N3 fix round 6, probe 6's P6-3, the same root as P6-2).
        raise _NotListed(WORKSPACE, _sentence(exc)) from None
    item = next((entry for entry in listed if entry.name == form.workspace), None)
    fingerprint = item.dataset_fingerprint if item is not None else None
    not_trainable = (None if item is not None and item.trainable
                     else (item.not_trainable if item is not None else "it is not listed now"))
    workspace_bytes, workspace_files, fixture = _workspace_part(ws, fingerprint)

    runs: Tuple[Tuple[str, str], ...] = ()
    run_files = log_files = run_bytes = 0
    ancestor_files = ancestor_bytes = ancestor_logs = 0
    elsewhere = record_cause = results_cause = None
    chosen_model = None
    task = None
    chain: Optional[_Chain] = None
    registry: Optional[Path] = None
    results = ancestors_cause = None
    if form.model is not None:
        if form.model.workspace != form.workspace:
            raise _NotListed(MODEL, "The model to export is not in this workspace.")
        chain = _chain(form, environ)
        chosen, runs, elsewhere = chain.chosen, chain.runs, chain.elsewhere
        # Export again retries the model its export recorded, never the file's now.
        expected = form.model.sha256
        if expected is not None and not is_sha256(expected):
            record_cause = RETRY_UNRECORDED
        elif expected is not None and chosen.sha256 != expected:
            record_cause = RETRY_CHANGED
        elif chosen.record != "model":
            record_cause = NOT_A_MODEL
        elif chosen.trained_on_this_dataset is False:
            record_cause = OTHER_DATASET
        task = chosen.task or BASE_WORD
        chosen_model = (chosen.architecture, chosen.run, chosen.filename,
                        chosen.sha256 if expected is None else expected)
        for run, run_dir in zip(runs, _run_dirs(ws, runs), strict=True):
            files = chain.by_run.get(run, [])
            sizes = _logs(run_dir)
            size = sum(entry.size_bytes or 0 for entry in files) + sum(sizes)
            run_files += len(files)
            log_files += len(sizes)
            run_bytes += size
            if run != runs[-1]:
                ancestor_files += len(files)
                ancestor_logs += len(sizes)
                ancestor_bytes += size
        registry, results_cause = _registry_cause(environ)
        if form.include_results and results_cause is None:
            results, results_cause, ancestors_cause = _results_plan(registry, ws, chain)
    writing = set(training_manager.writing_run_dirs())
    live = False
    for run_dir in _run_dirs(ws, runs):
        try:
            live = live or run_dir.resolve() in writing
        except (OSError, RuntimeError):
            continue

    named, record_unread = _named_sources(ws)
    sources_dir, sources_bytes, sources_cause, sources_unread = _sources_part(named, environ)
    if record_unread is not None:
        sources_cause = record_unread
    transfer, facts, folder_cause = _transfer(environ)
    taken = _taken(transfer)
    today = datetime.now(timezone.utc).date()
    best_in = _best_weights_in(chain.chosen, chain.by_run) if chain is not None else None
    return ExportPlan(
        runs=runs, run_files=run_files, log_files=log_files, base_elsewhere=elsewhere,
        workspace_bytes=workspace_bytes, run_bytes=run_bytes, fixture=fixture,
        sources=dict(named), sources_bytes=sources_bytes, sources_cause=sources_cause,
        sources_unread=sources_unread,
        sources_refused=bool(sources_unread) or record_unread is not None,
        default_name=default_package_name(form.workspace, task if form.model else None, taken,
                                          today),
        taken=taken, folder=facts, folder_cause=folder_cause, live_run=live,
        record_cause=record_cause,
        ancestor_runs=runs[:-1], ancestor_files=ancestor_files, ancestor_bytes=ancestor_bytes,
        beyond=chain.beyond if chain is not None else (),
        best_weights_in=best_in,
        best_weights_file=chain.chosen.best_weights_file if best_in is not None else None,
        stage=chain.chosen.learning_stage if chain is not None else None,
        results=results, results_cause=results_cause,
        _workspace_dir=ws, _fingerprint=fingerprint, _model=chosen_model, _transfer=transfer,
        _sources_dir=sources_dir, _not_trainable=not_trainable,
        _workspace_files=workspace_files, _ancestor_logs=ancestor_logs,
        _ancestor_generations=chain.ancestors if chain is not None else (),
        _registry=registry, _ancestors_results_cause=ancestors_cause)


def _reads_less(plan: ExportPlan, form: ExportForm) -> bool:
    """Whether `plan` did not read what `form` asks to count: test results
    the plan was made without (I.2.1: a plan reused for a form never
    under-counts, the NF-1 rule)."""
    return (form.model is not None and form.include_results and plan.results is None
            and plan.results_cause is None)


def check_export(form: ExportForm, plan: Optional[ExportPlan] = None,
                 environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """**Every problem of `form` that can be known before the export starts**,
    field -> words; {} when it can start (§B.1 step 2; A14: `start_export`
    refuses with the same words). Keys: ``workspace`` (not listed, not
    trainable), ``model`` (not listed, its record, its dataset, its run being
    trained now), ``name`` (A.5's words, or taken in the transfer folder),
    ``sources`` (with the box ticked: none named, not all kept, no usable
    source files folder), ``results`` (with the results box ticked: no
    results registry, one refused, a result of a run that goes that cannot
    travel, `ExportPlan.results_cause_for` with the form's ancestors box; and
    a package that would list more than `MAX_MEMBERS` files), ``ancestors`` (a
    lineage longer than an export is given, `lineage_argument`),
    ``transfer_dir`` (not set, not there now, refused, not writable) and
    ``space`` (the package and its margin, §D.3:
    `ExportPlan.need_bytes` with the form's three choices). `plan` is
    `plan_export`'s for the form's workspace and model (any name or choice of
    the boxes), read again when not given or when it did not read the test
    results the form asks for (I.2.1)."""
    problems: Dict[str, str] = {}
    if plan is not None and _reads_less(plan, form):
        plan = None
    if plan is None:
        try:
            plan = plan_export(form, environ)
        except _NotListed as exc:
            problems[exc.key] = str(exc)
        except ServerListRefused as exc:
            problems[WORKSPACE] = _sentence(exc)
    if plan is not None and plan._not_trainable is not None:
        problems[WORKSPACE] = _sentence(f"Not trainable: {plan._not_trainable}")
    if plan is not None and form.model is not None:
        if plan.record_cause is not None:
            problems[MODEL] = plan.record_cause
        elif plan.live_run:
            problems[MODEL] = LIVE_RUN
    words = package_name_problem(form.name)
    if words is not None:
        problems[NAME] = words
    elif plan is not None and _is_taken(form.name, plan.taken):
        problems[NAME] = (f"A package named {form.name} is in the transfer folder. Choose a new "
                          "name.")
    if plan is None:
        cause = _transfer(environ)[2]
        if cause is not None:
            problems[TRANSFER] = cause
        return problems
    if form.include_sources and plan.sources_cause is not None:
        problems[SOURCES] = plan.sources_cause
    if form.model is not None:
        cause = plan.results_cause_for(form.include_ancestors)
        if form.include_results and cause is not None:
            problems[RESULTS] = cause
        try:
            lineage_argument(plan.lineage(form.include_ancestors))
        except TransferRefused as exc:
            problems[ANCESTORS] = _sentence(exc.words)
    if plan._files(form.include_sources, form.include_ancestors,
                   form.include_results) > MAX_MEMBERS:
        problems.setdefault(RESULTS, TOO_MANY_FILES)
    if plan.folder_cause is not None:
        problems[TRANSFER] = plan.folder_cause
    elif plan.folder is not None and not plan.folder.writable:
        problems[TRANSFER] = NOT_WRITABLE
    if plan.folder is not None:
        need = plan.need_bytes(form.include_sources, form.include_ancestors,
                               form.include_results)
        if plan.folder.free_bytes < need:
            problems[SPACE] = (f"Needs {size_words(need)} free there, "
                               f"{size_words(plan.folder.free_bytes)} is free.")
    return problems


def _refused(error: str, problems: Mapping[str, str]) -> Dict[str, Any]:
    return {"success": False, "job_id": None, "status": "idle", "error": error,
            "problems": dict(problems)}


def _refused_by(problems: Mapping[str, str]) -> Dict[str, Any]:
    return _refused(" ".join(problems.values()) + " Nothing was started.", problems)


def start_export(form: ExportForm) -> Dict[str, Any]:
    """**Export package** (and **Export again**), §B.1: the write rule's
    comparison of the export's folders first (`_export_kept_apart`; fix round 2,
    F11: a start it refuses removes nothing), then the staging that
    ended exports left on a drive plugged back in removed
    (`TrainingManager.remove_leftovers`), then `form` planned and checked
    (`plan_export`, `check_export`), and the export job started
    (`TrainingManager.start_data_job`), owning its staging
    ``<transfer>/.incoming/<job_id>``. With Models' boxes (I.2.1, I.2.4):
    the model's run and, with the ancestors box, the runs it was trained
    from in the workspace (``--run`` each); the runs it was trained from
    that do not go as ``--lineage`` (`package_transfer.lineage_argument`,
    whose refusal is said before anything starts); with the results box,
    ``--results --registry`` (the registry in effect, resolved once).
    Returns the runner's ``{"success", "job_id", "status", "error"}``; a form
    with a problem starts nothing and answers with ``problems`` (field ->
    words) beside the error. Every folder and file comes from one reading of
    the settings (`start_from_one_reading`)."""
    return start_from_one_reading(lambda: _start_export(form))


def _export_kept_apart(form: ExportForm, job_id: str,
                       environ: Mapping[str, str] | None = None) -> str | None:
    """**The write rule's refusal of an export of `form`, before the sweep**
    (fix round 2 of the write rule, F11, 2026-12-16): the comparison
    `TrainingManager.start_data_job` makes of the folders the job's arguments
    pass and the workspace it reads, with its staging, from the folders' readers
    in this reading (the transfer folder; the source files folder with the
    sources box; the results registry with a model's results box) and the
    workspace the server lists under the form's name. The sweep of ended
    exports' staging (`remove_leftovers`) comes before the plan, which reads the
    free space it gives back (§B.1 step 3), so this is made before it: a start
    the rule refuses removes nothing, whichever of its folders is refused. A
    folder its reader cannot give, or a workspace not listed, is left to the
    form's own check. Reads the settings and the listing only; writes nothing.
    Returns the refusal's sentence, or None."""
    from src.kg.source_store import INCOMING

    transfer = server_settings.transfer_directory(environ)
    if not transfer.available:
        return None
    folders: dict[str, Path | None] = {KEY_TRANSFER_DIR: Path(transfer.value)}
    if form.include_sources:
        sources = server_settings.sources_directory(environ)
        folders[KEY_SOURCES_DIR] = Path(sources.value) if sources.available else None
    if form.model is not None and form.include_results:
        registry = server_settings.cohort_registry(environ)
        folders[KEY_REGISTRY] = Path(registry.value) if registry.available else None
    try:
        workspace: Path | None = server_lists.resolve_workspace(form.workspace,
                                                                environ=environ)
    except ServerListRefused:
        workspace = None
    try:
        server_settings.command_folders_apart(
            folders, flags={}, environ=environ,
            workspace=(workspace, server_settings.IN_EFFECT) if workspace else None,
            writes=[(KEY_TRANSFER_DIR, Path(transfer.value) / INCOMING / job_id,
                     "The job's staging")])
    except server_settings.DirectoryRefused as exc:
        return f"{str(exc)[:1].upper()}{str(exc)[1:]} Nothing was started."
    return None


def _start_export(form: ExportForm) -> Dict[str, Any]:
    """`start_export` from the one reading it holds."""
    job_id = training_manager.new_job_id(EXPORT_KIND)
    refusal = _export_kept_apart(form, job_id)
    if refusal is not None:
        return _refused(refusal, {})
    training_manager.remove_leftovers(EXPORT_KIND)
    try:
        plan = plan_export(form)
    except _NotListed as exc:
        return _refused_by({exc.key: str(exc)})
    problems = check_export(form, plan)
    if problems:
        return _refused_by(problems)
    contents = "model" if form.model is not None else "workspace"
    lineage = plan.lineage(form.include_ancestors) if form.model is not None else ()
    try:
        lineage_text = lineage_argument(lineage) if lineage else None
    except TransferRefused as exc:
        return _refused_by({ANCESTORS: _sentence(exc.words)})
    transfer = plan._transfer
    carried = tuple(run for run in plan.runs
                    if form.include_ancestors or run not in plan.ancestor_runs)
    args = ["--transfer-dir", str(transfer), "--device", str(plan.folder.device),
            "--name", form.name, "--contents", contents,
            "--workspace-dir", str(plan._workspace_dir), "--workspace-name", form.workspace,
            "--fingerprint", str(plan._fingerprint)]
    for layout, run in carried:
        args += ["--run", f"{layout}/{run}"]
    if plan._model is not None:
        layout, run, file, sha256 = plan._model
        args += ["--model", f"{layout}/{run}/{file}={sha256}"]
    sources = dict(plan.sources) if form.include_sources else {}
    if sources:
        args += ["--sources-dir", str(plan._sources_dir)]
        for role in SOURCE_ROLES:
            if role in sources:
                args += ["--source", f"{role}={sources[role]}"]
    if lineage_text is not None:
        args += ["--lineage", lineage_text]
    registry = plan._registry if form.model is not None and form.include_results else None
    if registry is not None:
        args += ["--results", "--registry", str(registry)]
    model = None
    if form.model is not None:
        layout, run, file, sha256 = plan._model
        model = {"workspace": form.model.workspace, "key": form.model.key, "layout": layout,
                 "run": run, "file": file, "sha256": sha256}
    inputs = {"workspace": form.workspace, "package": form.name, "contents": contents,
              "model": model, "runs": [f"{layout}/{run}" for layout, run in carried],
              "include_sources": bool(form.include_sources), "sources": sources,
              "include_ancestors": bool(form.include_ancestors),
              "include_results": registry is not None,
              "registry": str(registry) if registry is not None else None,
              "transfer_dir": str(transfer), "device": plan.folder.device}
    from src.kg.source_store import INCOMING

    # The folders this export's arguments pass, kept apart in this reading (the
    # write rule), with the workspace it reads.
    folders = {KEY_TRANSFER_DIR: transfer,
               KEY_SOURCES_DIR: plan._sources_dir if sources else None,
               KEY_REGISTRY: registry}
    return training_manager.start_data_job(EXPORT_KIND, job_id=job_id, args=args, inputs=inputs,
                                           owned_paths=[transfer / INCOMING / job_id],
                                           folders=folders, workspace=plan._workspace_dir)
# =============================================================================
# Import
# =============================================================================
@dataclass(frozen=True)
class ImportForm:
    """What the import form says: the package by its folder name, the digest
    of the record its preview read, a new workspace's `name` or the
    workspace the package's dataset is already in (`into`), and whether its
    test results and test data are added (`include_results`, the box **Add
    its test results and test data**: unticked unless the operator ticks it,
    the owner question Q3's recommendation of 2026-12-02, so a receiving
    server opts in as the exporting one did; I.6.3)."""

    package: str
    manifest_sha256: str
    name: Optional[str]
    into: Optional[str]
    include_results: bool = False

    @classmethod
    def from_inputs(cls, inputs: Mapping[str, Any]) -> "ImportForm":
        """The form an import job recorded (`start_import`'s ``inputs``), for
        **Import again** after a refresh, the results box ticked only when
        the job recorded it so. Nothing is checked here."""
        inputs = inputs if isinstance(inputs, Mapping) else {}
        workspace = inputs.get("workspace")
        workspace = workspace if isinstance(workspace, Mapping) else {}
        name = workspace.get("name")
        name = str(name) if isinstance(name, str) else None
        reuse = workspace.get("action") == "reuse"
        return cls(package=str(inputs.get("package") or ""),
                   manifest_sha256=str(inputs.get("manifest_sha256") or ""),
                   name=None if reuse else name, into=name if reuse else None,
                   include_results=inputs.get("include_results") is True)


@dataclass(frozen=True)
class ImportPreview:
    """What a package adds here (§C.2), from its record and this server's
    files: `item` the package as listed (`server_lists.PackageItem`; the
    relations below are empty unless it is complete); `same_as` every listed
    workspace holding its dataset, by name, `into` the first of them (the
    one it goes into); for a new dataset `suggested`, the package's workspace
    name when it is a workspace name, and `suggested_taken` when a workspace
    or anything else here has that name; `runs` each run as ``(layout, run,
    state)``, state ``new``, ``already_here``, ``conflict`` (another run of
    its name) or ``fixture_differs`` (a gene or patients-like-me run, when
    the fixture here is not the package's); `fixture` ``added`` (it goes),
    ``already_here``, ``differs`` or ``none``; `sources` each as ``(role,
    state)``, ``to_add``, ``already_kept`` or ``not_added`` (why:
    `sources_cause`, one cause for all; or, for a source this store keeps
    whose read the system refused, its words by role in `sources_causes`: the
    import's acquisition is refused beside that copy, so it adds nothing; N3
    fix round 3, 2026-12-20, where it read "to add"); `need_bytes` the
    workspace and run bytes to copy,
    `free_bytes` the free space where the workspaces are (None: unknown);
    `sources_bytes` the bytes of the source files to add, which go to the
    source files folder, not where the workspaces are (*2026-12-02, the
    integration's F5: the preview said no size for them, so its "To copy"
    read as the package's whole cost less 6.3 kB of sources*); and
    `nothing_to_add`, test results aside (`adds_nothing` takes the form's
    box).

    The lineage (I.3.8): `lineage_grey`, how many generations of the
    record's lineage no listed workspace here holds (Models draws them grey);
    `best_weights_in`, the run ``(layout, run)`` holding a continued model's
    best weights when the import neither carries it nor finds it in the
    workspace it goes into (Continue of the model is then refused here), and
    `best_weights_file` that file's name in it (the owner's D3 of 2026-12-06,
    as the export names it; the review of ce5406a).

    The test results the record carries (I.3.8, I.3.5), when it does:
    `results` each as ``(label, run_id, state)``, ``to_add``,
    ``already_here`` or ``not_added``; `results_versions` each data version
    as ``(label, state)``, ``to_add``, ``here`` or ``not_added``;
    `results_cause`, why none can be added, one cause for all (no results
    registry set, one that cannot be used, or not the room the check needs),
    `results_causes` why a version or run is not added, by label or
    ``label/run_id`` (I.3.4); `results_models` each result's model, by
    ``label/run_id``, as ``(layout, run, file)``: the carried checkpoint
    its report names by digest (I.1.5 check 6), so the form names which
    results it adds (the owner's D1 of 2026-12-06); and `results_bytes`,
    **the bytes the import stages in the registry to check every result it
    carries**, added or not
    (the owner's decision 6, review Q2-R4: each is checked by the registry's
    own readers whether it is added, here already or cannot be kept), on the
    registry's disk: more than the results it adds."""

    item: Any
    same_as: Tuple[str, ...]
    into: Optional[str]
    suggested: Optional[str]
    suggested_taken: bool
    runs: Tuple[Tuple[str, str, str], ...]
    fixture: str
    sources: Tuple[Tuple[str, str], ...]
    sources_cause: Optional[str]
    need_bytes: int
    free_bytes: Optional[int]
    nothing_to_add: bool
    lineage_grey: int = 0
    best_weights_in: Optional[Tuple[str, str]] = None
    best_weights_file: Optional[str] = None
    sources_bytes: int = 0
    sources_causes: Mapping[str, str] = field(default_factory=dict)
    results: Tuple[Tuple[str, str, str], ...] = ()
    results_versions: Tuple[Tuple[str, str], ...] = ()
    results_cause: Optional[str] = None
    results_causes: Mapping[str, str] = field(default_factory=dict)
    results_models: Mapping[str, Tuple[str, str, str]] = field(default_factory=dict)
    results_bytes: int = 0
    #: Internal: what a start needs and a form does not show.
    _package_dir: Optional[Path] = field(default=None, repr=False, compare=False)
    _root: Optional[Path] = field(default=None, repr=False, compare=False)
    _into_dir: Optional[Path] = field(default=None, repr=False, compare=False)
    _sources_dir: Optional[Path] = field(default=None, repr=False, compare=False)
    _device: Optional[int] = field(default=None, repr=False, compare=False)
    _manifest: Optional[Manifest] = field(default=None, repr=False, compare=False)
    _root_cause: Optional[str] = field(default=None, repr=False, compare=False)
    _registry: Optional[Path] = field(default=None, repr=False, compare=False)

    def adds_nothing(self, include_results: bool) -> bool:
        """**Whether an import with the form's results box adds nothing**:
        `nothing_to_add`, and, with the box ticked, no test result to add. A
        package whose runs are all here and whose results are new is
        importable (I.3.8). The one rule `check_import` refuses by and a
        form's need line says."""
        return self.nothing_to_add and not (
            include_results and any(state == "to_add" for _l, _r, state in self.results))


def _members_bytes(manifest: Manifest, prefix: str) -> int:
    return sum(member.size for member in manifest.members if member.path.startswith(prefix))


def _fixture_tasks() -> Tuple[str, ...]:
    from src.kg.task_fixture import FIXTURE_TASKS

    return FIXTURE_TASKS


def _uses_fixture(run: Any) -> bool:
    """Whether a run's checkpoints, by the record's display fields, are of a
    task trained on the gene fixture (gene, patients-like-me)."""
    return any(entry.task in _fixture_tasks() for entry in run.checkpoints)


def _lineage_grey(manifest: Manifest, environ: Optional[Mapping[str, str]]) -> int:
    """How many generations of the record's lineage no listed workspace here
    holds: a run of its name holding one of its files, by digest
    (`server_lists.parent_lookup`, the family view's own lookup: only that
    run of each workspace is read)."""
    if not manifest.lineage:
        return 0
    lookup = server_lists.parent_lookup(None, environ)
    return sum(1 for generation in manifest.lineage
               if not any(lookup(generation.run, sha256)[0] == "found"
                          for _file, sha256 in generation.checkpoints))


def _best_weights_here(manifest: Manifest, package: Path, into: Optional[str],
                       environ: Optional[Mapping[str, str]]) -> Optional[Tuple[str, str, str]]:
    """**The run holding a continued model's best weights, when this import
    leaves it out, and the file's name in it** (mockup change 24, PKM-14; the
    owner's D3 of 2026-12-06): ``(layout, run, file)``, for a model whose record
    says it continued a run (`_CONTINUED`), its file is read from the drive,
    bound to its listed digest before it is parsed, weights only and inside
    the package (`read_checkpoint`), for the one fact the record does not
    hold: where early stopping's best weights are
    (`checkpoint_paths.recorded_best_weights`). That run and file, when the package
    does not carry it and the workspace it goes into does not hold that
    file with that digest; None otherwise, and when the file is larger than
    `_PREVIEW_READ_MAX` or cannot be read as listed (the import's own checks
    say why)."""
    from src.utils.checkpoint_io import read_checkpoint
    from src.utils.checkpoint_paths import (
        RUN_CHECKPOINTS_DIRNAME,
        RUNS_DIRNAME,
        recorded_best_weights,
        recorded_file_run,
    )

    if manifest.model is None:
        return None
    layout, run, file, sha256 = manifest.model
    entry = next((checkpoint for entry_run in manifest.runs
                  if (entry_run.layout, entry_run.name) == (layout, run)
                  for checkpoint in entry_run.checkpoints if checkpoint.file == file), None)
    if entry is None or entry.operation not in _CONTINUED:
        return None
    member = f"{RUNS_DIRNAME}/{layout}/{run}/{RUN_CHECKPOINTS_DIRNAME}/{file}"
    listed = next((m for m in manifest.members if m.path == member), None)
    if listed is None or listed.size > _PREVIEW_READ_MAX:
        return None
    try:
        read = read_checkpoint(package / member, map_location="cpu", weights_only=True,
                               expected_sha256=sha256, within=package)
    except Exception:  # noqa: BLE001 - a file not as listed: the import's checks say why
        return None
    named = recorded_best_weights(read.checkpoint) if isinstance(read.checkpoint, dict) \
        else None
    if named is None:
        return None
    other = recorded_file_run(Path(RUNS_DIRNAME) / layout / run, named[0])
    if other is None or len(other.parts) != 3 or other.parts[0] != RUNS_DIRNAME:
        return None
    found = (other.parts[1], other.parts[2])
    if found in {(entry_run.layout, entry_run.name) for entry_run in manifest.runs}:
        return None
    name = PurePosixPath(named[0]).name
    if into is not None:
        held = server_lists.list_checkpoints(into, found[0], run=found[1],
                                             environ=environ).items
        if any(item.filename == name and item.sha256 == named[1] for item in held):
            return None
    return (*found, name)


def _results_preview(registry: Path, manifest: Manifest) -> Any:
    """The record's test results against this registry
    (`package_results.preview`: each version and run judged as the import
    judges them, and the bytes its check stages). **One of the two functions
    of the service that import `package_results`** (I.7.2 item 4), called
    only when the record holds results."""
    from src.evaluation import package_results

    return package_results.preview(registry, manifest.results,
                                   {member.path: member for member in manifest.members})


def _result_models(manifest: Manifest) -> Dict[str, Tuple[str, str, str]]:
    """**Each carried test result's model**, by ``label/run_id``: ``(layout,
    run, file)`` of the carried checkpoint its report names by digest (a
    record's cross-check makes it one, I.1.5 check 6). The record's words
    alone: nothing is opened."""
    files = {checkpoint.sha256: (run.layout, run.name, checkpoint.file)
             for run in manifest.runs for checkpoint in run.checkpoints}
    return {f"{report.label}/{report.run_id}": files[report.checkpoint_sha256]
            for report in manifest.results.reports if report.checkpoint_sha256 in files}


def _results_part(manifest: Manifest, environ: Optional[Mapping[str, str]]) -> Dict[str, Any]:
    """**What this server would do with the record's test results** (I.3.5,
    I.3.8): with a usable and writable results registry, its judgement
    (`_results_preview`), and when its disk has not the room the check needs
    (the staging and `MIN_FREE_BYTES`), every result to add not added, as
    the job then says; without one, every result not added, with the one
    cause. The registry is kept for the start (``_registry``)."""
    results, cause = manifest.results, None
    setting = server_settings.cohort_registry(environ)
    if not setting.available:
        cause = NO_REGISTRY_HERE if setting.unset else REGISTRY_UNUSABLE
    elif not os.access(setting.value, os.W_OK | os.X_OK):
        cause = REGISTRY_UNUSABLE
    else:
        try:
            found = _results_preview(Path(setting.value), manifest)
        except (ValueError, OSError):
            cause = REGISTRY_UNUSABLE
        else:
            runs, versions, causes = list(found.states), list(found.versions), \
                dict(found.causes)
            if found.free_bytes is not None and \
                    found.free_bytes < found.need_bytes + MIN_FREE_BYTES:
                words = RESULTS_NO_SPACE.format(
                    need=size_words(found.need_bytes + MIN_FREE_BYTES),
                    free=size_words(found.free_bytes))
                cause = words
                runs = [(label, run_id, "not_added" if state == "to_add" else state)
                        for label, run_id, state in runs]
                versions = [(label, "not_added" if state == "to_add" else state)
                            for label, state in versions]
            return {"results": tuple(runs), "results_versions": tuple(versions),
                    "results_cause": cause, "results_causes": causes,
                    "results_models": _result_models(manifest),
                    "results_bytes": found.need_bytes, "_registry": Path(setting.value)}
    return {"results": tuple((report.label, report.run_id, "not_added")
                             for report in results.reports),
            "results_versions": tuple((version.label, "not_added")
                                      for version in results.versions),
            "results_cause": cause, "results_causes": {},
            "results_models": _result_models(manifest), "results_bytes": 0, "_registry": None}


def preview_import(package: str, environ: Optional[Mapping[str, str]] = None) -> ImportPreview:
    """**What the package named `package` adds here** (§C.2): found again in
    the transfer folder's listing (`server_lists.resolve_package`) and judged
    by its record and stats (`scan_package`); then compared with this
    server's listed workspaces (by full fingerprint), the runs of the same
    names in the workspace it would go into (`package_transfer.run_here`,
    which reads only those runs' checkpoints, inside the workspace), that
    workspace's gene fixture (`read_gene_fixture`, by its three digests,
    `package_transfer.fixture_files`), and the source store
    (`source_store.resolve`); the generations of its lineage against the
    listed workspaces (`_lineage_grey`), and its test results against the
    results registry in effect (`_results_part`, I.3.8). Nothing on the
    drive is opened but the record, and, for a model that continued a run,
    its own file, bound to its listed digest, for where its best weights are
    (`_best_weights_here`). Operator-only where a request is handled (D8).

    Raises:
        ServerListRefused: no usable transfer folder, or `package` is not one
            the server lists there; or whether its dataset is here cannot be
            known (`HERE_UNKNOWN`): the workspaces root's listing, or a listed
            workspace's split manifest read or entry's resolve, refused by the
            system (`WorkspaceItem.refused`) while no listed workspace holds it,
            said by that refusal's class and step (N3 fix round 6, P6-2,
            2026-12-20: such a workspace was taken for another dataset, so the
            package was offered as a new one and imported a second time).
    """
    from src.evaluation.cohort import SPLIT_NAME
    from src.kg import source_store
    from src.kg.task_fixture import FIXTURE_DIR, TaskFixtureError, fixture_dir, \
        read_gene_fixture
    from src.utils.checkpoint_paths import RUNS_DIRNAME

    path = server_lists.resolve_package(package, environ=environ)
    item, scan = server_lists.judge_package(path)
    transfer = path.parent
    try:
        device: Optional[int] = os.stat(transfer).st_dev
    except OSError:
        device = None
    empty = ImportPreview(item=item, same_as=(), into=None, suggested=None,
                          suggested_taken=False, runs=(), fixture="none", sources=(),
                          sources_cause=None, need_bytes=0, free_bytes=None,
                          nothing_to_add=False, _package_dir=path, _device=device)
    if scan is None or scan.state != "complete" or scan.manifest is None:
        return empty
    manifest = scan.manifest

    root_setting = server_settings.workspaces_root(environ)
    root = Path(root_setting.value) if root_setting.available else None
    try:
        listed = _workspaces_here(environ) if root is not None else ()
    except ServerListRefused as exc:
        raise ServerListRefused(_sentence(f"{HERE_UNKNOWN}: {exc}")) from None
    same_as = tuple(sorted(entry.name for entry in listed
                           if entry.dataset_fingerprint == manifest.fingerprint))
    unknown = [entry for entry in listed if entry.refused is not None]
    if not same_as and unknown:
        # A workspace whose dataset a read the system refused leaves unknown may hold this
        # one: never offered as new (N3 fix round 6, P6-2), said by that read's class and step.
        raise ServerListRefused(_sentence(f"{HERE_UNKNOWN}: {unknown[0].not_trainable}"))
    into = same_as[0] if same_as else None
    suggested, suggested_taken = None, False
    into_dir: Optional[Path] = None
    runs: List[Tuple[str, str, str]] = []
    fixture = "added" if manifest.gene_fixture else "none"
    need = 0
    if into is None:
        if SPLIT_NAME.fullmatch(manifest.workspace_name):
            suggested = manifest.workspace_name
            suggested_taken = root is not None and (
                any(entry.name == suggested for entry in listed)
                or os.path.lexists(root / suggested))
        runs = [(run.layout, run.name, "new") for run in manifest.runs]
        need = _members_bytes(manifest, "workspace/") + _members_bytes(manifest,
                                                                       f"{RUNS_DIRNAME}/")
    else:
        into_dir = server_lists.resolve_workspace(into, environ=environ)
        if manifest.gene_fixture:
            if not os.path.lexists(fixture_dir(into_dir)):
                fixture = "added"
                need += _members_bytes(manifest, f"workspace/{FIXTURE_DIR.parent.as_posix()}/")
            else:
                listed_digests = {
                    member.path.rsplit("/", 1)[1]: member.sha256 for member in manifest.members
                    if member.path.startswith(f"workspace/{FIXTURE_DIR.as_posix()}/")}
                try:
                    here = fixture_files(read_gene_fixture(
                        into_dir, manifest_sha256=manifest.fingerprint))
                except (TaskFixtureError, OSError):
                    here = None
                fixture = "already_here" if here == listed_digests else "differs"
        for run in manifest.runs:
            state = run_here(into_dir, run, manifest)
            if state == "conflict":
                runs.append((run.layout, run.name, "conflict"))
            elif state == "already_here":
                runs.append((run.layout, run.name, "already_here"))
            elif fixture == "differs" and _uses_fixture(run):
                runs.append((run.layout, run.name, "fixture_differs"))
            else:
                runs.append((run.layout, run.name, "new"))
                need += _members_bytes(manifest, f"{RUNS_DIRNAME}/{run.layout}/{run.name}/")

    sources: List[Tuple[str, str]] = []
    sources_cause, sources_bytes = None, 0
    sources_causes: dict[str, str] = {}
    refused_causes = set(source_store.READ_REFUSED.values())
    sources_setting = server_settings.sources_directory(environ)
    sources_dir = Path(sources_setting.value) if sources_setting.available else None
    for source in sorted(manifest.sources, key=lambda entry: SOURCE_ROLES.index(entry.role)):
        if sources_dir is None:
            sources_cause = NO_SOURCES_FOLDER if sources_setting.unset \
                else SOURCES_FOLDER_UNUSABLE
            sources.append((source.role, "not_added"))
            continue
        try:
            source_store.resolve(sources_dir, source.role, source.sha256)
        except source_store.SourceRefused as exc:
            if exc.cause in refused_causes:
                # Kept here, its read refused (N3 fix round 3): not added, in the store's words.
                sources.append((source.role, "not_added"))
                sources_causes[source.role] = str(exc)
                continue
            sources.append((source.role, "to_add"))
            sources_bytes += sum(member.size for member in manifest.members
                                 if member.path == f"{SOURCES_TOP}/{source.filename}")
        else:
            sources.append((source.role, "already_kept"))
    free = None
    if root is not None:
        try:
            free = shutil.disk_usage(root).free
        except OSError:
            free = None
    nothing = (into is not None and all(state == "already_here" for _l, _r, state in runs)
               and fixture != "added" and all(state != "to_add" for _r, state in sources))
    results = _results_part(manifest, environ) if manifest.results is not None else {}
    best = _best_weights_here(manifest, path, into, environ)
    return ImportPreview(
        item=item, same_as=same_as, into=into, suggested=suggested,
        suggested_taken=suggested_taken, runs=tuple(runs), fixture=fixture,
        sources=tuple(sources), sources_cause=sources_cause, need_bytes=need, free_bytes=free,
        nothing_to_add=nothing, sources_bytes=sources_bytes, sources_causes=sources_causes,
        lineage_grey=_lineage_grey(manifest, environ),
        best_weights_in=best[:2] if best else None, best_weights_file=best[2] if best else None,
        **results,
        _package_dir=path, _root=root, _into_dir=into_dir,
        _sources_dir=sources_dir, _device=device, _manifest=manifest,
        _root_cause=None if root is not None else root_setting.problem)


def _not_complete(item: Any) -> str:
    """Why a listed package that is not complete cannot be imported, as the
    job says it (`package_transfer._read_package`), as a sentence."""
    if item.state == "incomplete":
        count = len(item.missing)
        return (f"The package is incomplete: {count} of its {item.files} files "
                f"{'is' if count == 1 else 'are'} missing or shorter than listed.")
    if item.state == "newer":
        return "The package was made by a newer version of SHEPHERD."
    return _sentence(f"The package is not readable: {item.problem}")


def _adds_nothing_words(preview: ImportPreview, include_results: bool) -> str:
    """**Why an import that adds nothing is refused** (`ImportPreview.adds_nothing`):
    everything in it here already, or, with the results box ticked and a
    test result that cannot be added (no results registry, one that cannot
    be used, not the room its check needs, a version or run of its id here
    that holds other bytes), everything else here and why the results
    cannot be added: the one cause, else that result's own (review Q5-R2).
    Test results not here are never said to be here."""
    if include_results:
        for label, run_id, state in preview.results:
            if state != "not_added":
                continue
            cause = (preview.results_cause or preview.results_causes.get(f"{label}/{run_id}")
                     or preview.results_causes.get(label))
            return _sentence(f"{NOTHING_ELSE_HERE}: {cause}" if cause else NOTHING_ELSE_HERE)
    return EVERYTHING_HERE


def check_import(form: ImportForm, preview: Optional[ImportPreview] = None,
                 environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """**Every problem of `form` that can be known before the import starts**,
    field -> words; {} when it can start (§C.3; `start_import` refuses with
    the same words). Keys: ``transfer_dir`` and ``package`` (no usable
    transfer folder, not listed, not complete, or the record, the mode or the
    target not the ones previewed), ``workspaces_root``, ``name`` (a new
    workspace's: not a workspace name, or taken here), ``runs`` (another run
    of a name is here), ``fixture`` (the fixture here differs, for a gene or
    patients-like-me run), ``here`` (nothing to add, test results included
    while the form's box is ticked: `ImportPreview.adds_nothing`; with the
    box ticked and test results that cannot be added, why not,
    `_adds_nothing_words`) and
    ``space`` (the bytes to copy and `MIN_FREE_BYTES` where the workspaces
    are, §D.3). Test results that cannot be added are no problem: they are
    not added (▲) and the rest is imported (I.3.5). `preview` is
    `preview_import`'s, read again when not given."""
    from src.api.services.workspace_builds import NAME_RULE
    from src.evaluation.cohort import SPLIT_NAME

    problems: Dict[str, str] = {}
    if preview is None:
        try:
            preview = preview_import(form.package, environ)
        except ServerListRefused as exc:
            setting = server_settings.transfer_directory(environ)
            if not setting.available:
                problems[TRANSFER] = setting.problem
            else:
                problems[PACKAGE] = _sentence(exc)
            return problems
    item = preview.item
    if item.state != "complete" or preview._manifest is None:
        problems[PACKAGE] = _not_complete(item)
        return problems
    # The record, the mode and the target the form was shown (§C.3 step 2): a
    # form for a reused workspace names no new one.
    reuse = preview.into is not None
    if form.manifest_sha256 != preview._manifest.sha256 or form.into != preview.into \
            or (reuse and form.name):
        problems[PACKAGE] = CHANGED
    if preview._root is None:
        problems[WORKSPACES_ROOT] = preview._root_cause
    if not reuse and PACKAGE not in problems and preview._root is not None:
        name = form.name if isinstance(form.name, str) else ""
        try:
            listed = {entry.name: entry for entry in _workspaces_here(environ)}
        except ServerListRefused as exc:
            # The root's listing refused (R1): its words, never a name looked up in an empty
            # list (N3 fix round 6, P6-2).
            problems[WORKSPACES_ROOT] = _sentence(exc)
        else:
            if not SPLIT_NAME.fullmatch(name):
                problems[NAME] = f"{name[:80]!r} is not a workspace name. {NAME_RULE}"
            elif name in listed and listed[name].refused is None:
                problems[NAME] = (f"A workspace named {name} holds another dataset here. "
                                  "Choose a new name.")
            elif name in listed or os.path.lexists(preview._root / name):
                # A workspace whose dataset a read the system refused leaves unknown is said
                # by its name, never as another dataset (N3 fix round 6, P6-2).
                problems[NAME] = (f"Something named {name} is in the workspaces folder "
                                  "already. Choose a new name.")
    for _layout, run, state in preview.runs:
        if state == "conflict":
            problems.setdefault(RUNS, f"Another run of this name is here: {run}. Nothing is "
                                      "replaced.")
        elif state == "fixture_differs":
            problems.setdefault(FIXTURE, f"Its gene fixture differs from {preview.into}'s, so "
                                         f"the run {run} cannot be added.")
    if preview.adds_nothing(form.include_results):
        problems[HERE] = _adds_nothing_words(preview, form.include_results)
    if preview.free_bytes is not None and preview.need_bytes \
            and preview.free_bytes < preview.need_bytes + MIN_FREE_BYTES:
        problems[SPACE] = (f"Needs {size_words(preview.need_bytes + MIN_FREE_BYTES)} free here, "
                           f"{size_words(preview.free_bytes)} is free.")
    return problems


def start_import(form: ImportForm) -> Dict[str, Any]:
    """**Import package** (and **Import again**), §C.3: the package previewed
    again (`preview_import`), `form` checked against that preview
    (`check_import`: a record, a mode or a target other than the ones shown
    is refused), and the import job started
    (`TrainingManager.start_data_job`), owning its staging: a new workspace's
    ``<root>/.build-<job_id>``, a reused one's ``<ws>/.incoming/<job_id>``,
    the acquisition's ``<sources>/.incoming/<job_id>`` when source files may
    be added, and the test results' ``<registry>/.incoming/<job_id>`` when
    they may be (I.3.5: ``--registry`` only with the form's box ticked, a
    record holding results, and a results registry that is usable and
    writable). Its ``inputs`` record whether the box was ticked, the registry
    passed, each result's state as previewed and the one cause none can be
    added (``results_cause``: the preview's, or `RESULTS_LEFT_OUT` with the
    box unticked), which a page says, as for sources. Returns the runner's
    answer, or a refusal with ``problems``. Every folder comes from one
    reading of the settings (`start_from_one_reading`)."""
    return start_from_one_reading(lambda: _start_import(form))


def _start_import(form: ImportForm) -> Dict[str, Any]:
    """`start_import` from the one reading it holds."""
    from src.kg.source_store import INCOMING
    from src.kg.workspace_build import STAGING_PREFIX
    from src.utils.checkpoint_paths import RUNS_DIRNAME

    try:
        preview = preview_import(form.package)
    except ServerListRefused as exc:
        return _refused_by(check_import(form) or {PACKAGE: _sentence(exc)})
    problems = check_import(form, preview)
    if problems:
        return _refused_by(problems)
    manifest = preview._manifest
    job_id = training_manager.new_job_id(IMPORT_KIND)
    root = preview._root
    args = ["--package-dir", str(preview._package_dir), "--manifest-sha256", manifest.sha256,
            "--workspaces-root", str(root)]
    if preview._device is not None:
        args += ["--device", str(preview._device)]
    if preview.into is not None:
        args += ["--into", preview.into]
        owned = [preview._into_dir / INCOMING / job_id]
        workspace = {"action": "reuse", "name": preview.into}
    else:
        args += ["--name", str(form.name)]
        owned = [root / f"{STAGING_PREFIX}{job_id}"]
        workspace = {"action": "new", "name": form.name}
    sources_dir = preview._sources_dir if manifest.sources else None
    if sources_dir is not None:
        args += ["--sources-dir", str(sources_dir)]
        owned.append(sources_dir / INCOMING / job_id)
    registry = preview._registry \
        if form.include_results and manifest.results is not None else None
    if registry is not None:
        args += ["--registry", str(registry)]
        owned.append(registry / INCOMING / job_id)
    results_cause = (None if manifest.results is None
                     else RESULTS_LEFT_OUT if not form.include_results
                     else preview.results_cause)
    by_role = {source.role: source.sha256 for source in manifest.sources}
    inputs = {"package": form.package, "manifest_sha256": manifest.sha256,
              INPUTS_WORKSPACES_ROOT: str(root),
              "sources_dir": str(sources_dir) if sources_dir is not None else None,
              "workspace": workspace,
              "runs": [{"layout": layout, "name": run, "state": state}
                       for layout, run, state in preview.runs],
              "sources": [{"role": role, "sha256": by_role[role], "state": state}
                          for role, state in preview.sources],
              "include_results": bool(form.include_results),
              "registry": str(registry) if registry is not None else None,
              "results": [{"label": label, "run_id": run_id, "state": state}
                          for label, run_id, state in preview.results],
              "results_cause": results_cause}
    # The folders this import's arguments pass, kept apart in this reading (the
    # write rule): a new workspace, or one reused, lies inside the workspaces
    # folder, so its place is the folder's own decision. *Fix round 2, F9:* with
    # the places the job writes below them that a folder mounted whole could be
    # at: its stagings (the owned paths), and in a workspace it adds to, each new
    # run's place and the fixture's folder; a role's folder for a source added.
    folders = {KEY_WORKSPACES_ROOT: root, KEY_SOURCES_DIR: sources_dir, KEY_REGISTRY: registry}
    writes: list[tuple[str, Path, str]] = []
    if preview.into is not None:
        from src.kg.task_fixture import fixture_dir

        writes += [(KEY_WORKSPACES_ROOT, preview._into_dir / RUNS_DIRNAME / layout / run,
                    "The run") for layout, run, state in preview.runs if state == "new"]
        if preview.fixture == "added":
            writes.append((KEY_WORKSPACES_ROOT, fixture_dir(preview._into_dir),
                           "The gene fixture"))
    if sources_dir is not None:
        writes += [(KEY_SOURCES_DIR, sources_dir / role, f"The {role} files' folder")
                   for role, state in preview.sources if state == "to_add"]
    return training_manager.start_data_job(IMPORT_KIND, job_id=job_id, args=args, inputs=inputs,
                                           owned_paths=owned, folders=folders, writes=writes)
