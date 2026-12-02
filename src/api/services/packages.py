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
exact file its record names, by digest); the chain stops at a parent in
another workspace, which is said (`ExportPlan.base_elsewhere`). A run a
training of this service writes now (`TrainingManager.writing_run_dirs`) is
refused (§B.3). The source files are the four the workspace's dataset record
names, kept in the store. Before a start, the staging an earlier export left
on a drive pulled while it ran is removed (`TrainingManager.remove_leftovers`,
§C.5).

**Import** (`preview_import`, `check_import`, `start_import`): what the
package adds here, by the relations of §C.2 (the same dataset already here,
a new one under a free name or a taken one; each run new, here already, or
another of its name; the gene fixture; each source kept or to add), read from
this server's files and the package's record only (nothing on the drive is
unpickled). A start previews again, and refuses a form that no longer matches
what it was shown (§C.3 step 2).

**The drive** (`folder_facts`, §D.2 to §D.4): its device number (bound by
the job, ``--device``), its free space, whether the service can write there,
and whether it is the server's own disk (`package_transfer.own_disk`, the one
rule the export says it by too), which is warned of and never refused.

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
from pathlib import Path
from typing import Any, Collection, Dict, FrozenSet, List, Mapping, Optional, Tuple

from src.api.services import server_lists
from src.api.services.server_lists import ServerListRefused
from src.api.services.training_manager import (
    INPUTS_WORKSPACES_ROOT,
    start_from_one_reading,
    training_manager,
)
from src.config import server_settings
from src.config.kg_sources import ROLE_NAMES, SOURCE_ROLES
from src.evaluation.package_transfer import (
    DRIVE_MARGIN,
    NO_SOURCES_FOLDER,
    SOURCES_FOLDER_UNUSABLE,
    fixture_files,
    own_disk,
    run_here,
)
from src.kg.package_format import Manifest, package_name_problem
from src.kg.workspace_build import MIN_FREE_BYTES
from src.utils.file_modes import size_words

__all__ = [
    "DRIVE_MARGIN", "EXPORT_KIND", "IMPORT_KIND", "ExportForm", "ExportPlan", "FolderFacts",
    "ImportForm", "ImportPreview", "ModelChoice", "check_export", "check_import",
    "default_package_name", "folder_facts", "plan_export", "preview_import", "start_export",
    "start_import",
]

#: The runner's job types (their `JOB_TYPES` rows).
EXPORT_KIND = "package_export"
IMPORT_KIND = "package_import"
#: The keys of a form's problems (`check_export`, `check_import`): its fields, and the
#: folders and facts it needs.
WORKSPACE, MODEL, NAME, SOURCES, TRANSFER, SPACE = (
    "workspace", "model", "name", "sources", "transfer_dir", "space")
PACKAGE, WORKSPACES_ROOT, RUNS, FIXTURE, HERE = (
    "package", "workspaces_root", "runs", "fixture", "here")
#: A run a training of this service writes now (§B.3).
LIVE_RUN = "Its run is being trained now. Export it once training ends."
#: A chosen file whose record is not a model's (E.7).
NOT_A_MODEL = "Its record cannot be read here."
#: A chosen file trained on another dataset than the one its workspace holds (E.7, BACKLOG 15).
OTHER_DATASET = "Trained on another dataset than this workspace's."
#: The service cannot write where the package goes (§D.4).
NOT_WRITABLE = "The service cannot write to the transfer folder."
#: A form that no longer matches what the folder or this server holds (§C.3 step 2).
CHANGED = "What the folder or this server holds changed since it was shown. Look at it again."
#: Nothing the package holds would be added (§C.4).
EVERYTHING_HERE = "Everything in it is here already."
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


# =============================================================================
# The drive
# =============================================================================
@dataclass(frozen=True)
class FolderFacts:
    """The transfer folder as it is now (§D.2 to §D.4): its device number
    (which a job binds, ``--device``), its free bytes, whether the service may
    write and enter it, and whether it is on the server's own disk."""

    device: int
    free_bytes: int
    writable: bool
    own_disk: bool


def folder_facts(folder: Path, *, environ: Optional[Mapping[str, str]] = None) -> FolderFacts:
    """**The transfer folder's facts**: one stat for its device, its free
    space, `os.access` for writing and entering it, and whether it is on the
    server's own disk, the device of ``/`` or of the workspaces root in effect
    (`package_transfer.own_disk`, the export's own rule). Reads no file.

    Raises:
        OSError: the folder cannot be stat-ed (a drive pulled meanwhile).
    """
    folder = Path(folder)
    device = os.stat(folder).st_dev
    free = shutil.disk_usage(folder).free
    root = server_settings.workspaces_root(environ)
    return FolderFacts(device=device, free_bytes=free,
                       writable=os.access(folder, os.W_OK | os.X_OK),
                       own_disk=own_disk(folder, Path(root.value) if root.available else None))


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
    key (`CheckpointItem.key`, ``architecture/run/file``)."""

    workspace: str
    key: str


@dataclass(frozen=True)
class ExportForm:
    """What the export form says: the workspace's listed name, the package's
    name, whether the source files go too, and for a model package the model
    (`ModelChoice`). Values are kept as given (`check_export` says what is
    wrong with them)."""

    workspace: str
    name: str
    include_sources: bool
    model: Optional[ModelChoice] = None

    @classmethod
    def from_inputs(cls, inputs: Mapping[str, Any]) -> "ExportForm":
        """The form an export job recorded (`start_export`'s ``inputs``), for
        **Export again** after a refresh: the values as submitted. Nothing is
        checked here."""
        inputs = inputs if isinstance(inputs, Mapping) else {}
        model = inputs.get("model")
        choice = (ModelChoice(str(model.get("workspace", "")), str(model.get("key", "")))
                  if isinstance(model, Mapping) else None)
        return cls(workspace=str(inputs.get("workspace") or ""),
                   name=str(inputs.get("package") or ""),
                   include_sources=inputs.get("include_sources") is True, model=choice)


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
    `need_bytes` take the form's choice); `default_name` (§B.4) and `taken`,
    the names in the transfer folder; `folder` its facts, `folder_cause` why
    it cannot be used now; `live_run` whether a run that goes is being
    trained now; `record_cause` why the chosen file cannot go (its record,
    its dataset)."""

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
    #: Internal: what a start needs and a form does not show.
    _workspace_dir: Optional[Path] = field(default=None, repr=False, compare=False)
    _fingerprint: Optional[str] = field(default=None, repr=False, compare=False)
    _model: Optional[Tuple[str, str, str, str]] = field(default=None, repr=False, compare=False)
    _transfer: Optional[Path] = field(default=None, repr=False, compare=False)
    _sources_dir: Optional[Path] = field(default=None, repr=False, compare=False)
    _not_trainable: Optional[str] = field(default=None, repr=False, compare=False)

    def total_bytes(self, include_sources: bool) -> int:
        """What the package would hold for a form's sources choice: the
        workspace, the runs, and the source files when `include_sources` (the
        form's box) sends them."""
        sources = (self.sources_bytes or 0) if include_sources else 0
        return self.workspace_bytes + self.run_bytes + sources

    def margin(self) -> int:
        """The free space kept beyond the package (§D.3): `DRIVE_MARGIN` on a
        drive, `MIN_FREE_BYTES` on the server's own disk."""
        return MIN_FREE_BYTES if self.folder is not None and self.folder.own_disk \
            else DRIVE_MARGIN

    def need_bytes(self, include_sources: bool) -> int:
        """**The free space the transfer folder must have** for the package a
        form with this sources choice makes (§D.3): `total_bytes` and the
        `margin`. The one need: `check_export` asks it with the form's
        `include_sources` (and so `start_export` refuses by it), and a form's
        need line says it for the box as it is (review P4-R5, 2026-12-01).
        The plan holds no sources choice of its own, so a plan made for either
        choice gives the form's need (review NF-1, 2026-12-02)."""
        return self.total_bytes(include_sources) + self.margin()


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


def _workspace_part(ws: Path, fingerprint: Optional[str]) -> Tuple[int, bool]:
    """The bytes of the workspace's files that go (the eight bound files, its
    build record when it has one, its fixture's three files when its reader
    passes, as the export carries it) and whether the fixture goes."""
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
    for path in workspace_paths(build_record=build, fixture=fixture):
        total += _size(ws / path.split("/", 1)[1]) or 0
    return total, fixture


def _named_sources(ws: Path) -> Dict[str, str]:
    """The source digests the workspace's dataset record names by role (none
    for a synthetic workspace or one whose record cannot be read): the one
    record read through its reader, against the graph digest the manifest
    binds; no graph file is hashed."""
    from src.kg.artifacts import manifest_section, read_split_manifest, verify_dataset_record

    try:
        manifest = read_split_manifest(ws)
        artifacts = manifest_section(manifest.manifest, manifest.identity.path, "artifacts")
        record = verify_dataset_record(manifest, artifacts.get("kg"))
    except (ValueError, OSError):
        return {}
    named = {}
    for entry in record.record.get("sources") or []:
        if isinstance(entry, Mapping) and entry.get("role") in SOURCE_ROLES \
                and isinstance(entry.get("digest"), str):
            named[entry["role"]] = entry["digest"]
    return named


def _sources_part(named: Mapping[str, str], environ: Optional[Mapping[str, str]]
                  ) -> Tuple[Optional[Path], Optional[int], Optional[str]]:
    """The source files folder, the bytes of the files `named` when every one
    is kept there (`source_store.resolve_entry`: one regular file with a
    receipt saying it was checked as buildable), and why they cannot go."""
    from src.kg import source_store

    if not named:
        return None, None, "It names no source files."
    setting = server_settings.sources_directory(environ)
    if not setting.available:
        return None, None, setting.problem
    root = Path(setting.value)
    total, missing = 0, []
    for role in SOURCE_ROLES:
        if role not in named:
            continue
        try:
            entry = source_store.resolve_entry(root, role, named[role])
        except source_store.SourceRefused:
            missing.append(ROLE_NAMES[role])
            continue
        total += int(entry.size_bytes or 0)
    if missing:
        return root, None, f"Not all {len(named)} are kept here: {', '.join(missing)}."
    return root, total, None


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


def _chain(form: ExportForm, environ: Optional[Mapping[str, str]]):
    """The chosen file's item and the runs that go with it: its run and its
    ancestor runs in the same workspace, from one listing of the workspace's
    checkpoints and its family view (`server_lists.list_family`, each child
    under the exact file its record names); the chain stops at a parent the
    workspace does not hold, whose workspace is said when another listed one
    holds it. Returns ``(item, runs, items_by_run, base_elsewhere)``."""
    listing = server_lists.list_checkpoints(form.model.workspace, environ=environ)
    if not listing.available:
        raise _NotListed(MODEL, _sentence(listing.problem))
    chosen = next((item for item in listing.items if item.key == form.model.key), None)
    if chosen is None:
        raise _NotListed(MODEL, "The model chosen is not listed in this workspace now.")
    family = server_lists.list_family(form.model.workspace, listing=listing, environ=environ)
    rows = {row.item.key: row for row in family.items}
    runs: List[Tuple[str, str]] = [(chosen.architecture, chosen.run)]
    elsewhere: Optional[str] = None
    row = rows.get(chosen.key)
    seen = {chosen.key}
    while row is not None:
        if row.parent is None:
            if row.parent_state == "elsewhere":
                elsewhere = row.parent_workspace
            break
        if row.parent in seen:
            break
        seen.add(row.parent)
        row = rows.get(row.parent)
        if row is None:
            break
        run = (row.item.architecture, row.item.run)
        if run not in runs:
            runs.append(run)
    by_run: Dict[Tuple[str, str], List[Any]] = {}
    for item in listing.items:
        by_run.setdefault((item.architecture, item.run), []).append(item)
    return chosen, tuple(reversed(runs)), by_run, elsewhere


def plan_export(form: ExportForm, environ: Optional[Mapping[str, str]] = None) -> ExportPlan:
    """**What an export of `form` would write, and whether it can** (§B.1
    step 1, §E.5, §E.7), from this server's lists and stats: the workspace
    and the model found again by their listed names, the ancestor chain
    (`_chain`), the bytes of everything that goes, the source files the
    dataset record names and whether they are kept here, the default name and
    the names taken in the transfer folder, its facts, a run being trained
    now, and the chosen file's record. Opens the workspace's checkpoints once
    (its listing, SPEC_4 C3) and reads its small JSON files; hashes no graph
    file.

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
    item = next((entry for entry in server_lists.list_workspaces(environ=environ).items
                 if entry.name == form.workspace), None)
    fingerprint = item.dataset_fingerprint if item is not None else None
    not_trainable = (None if item is not None and item.trainable
                     else (item.not_trainable if item is not None else "it is not listed now"))
    workspace_bytes, fixture = _workspace_part(ws, fingerprint)

    runs: Tuple[Tuple[str, str], ...] = ()
    run_files = log_files = run_bytes = 0
    elsewhere = record_cause = None
    chosen_model = None
    task = None
    if form.model is not None:
        if form.model.workspace != form.workspace:
            raise _NotListed(MODEL, "The model chosen is not in this workspace.")
        chosen, runs, by_run, elsewhere = _chain(form, environ)
        if chosen.record != "model":
            record_cause = NOT_A_MODEL
        elif chosen.trained_on_this_dataset is False:
            record_cause = OTHER_DATASET
        task = chosen.task or BASE_WORD
        chosen_model = (chosen.architecture, chosen.run, chosen.filename, chosen.sha256)
        for run in runs:
            files = by_run.get(run, [])
            run_files += len(files)
            run_bytes += sum(entry.size_bytes or 0 for entry in files)
        for run_dir in _run_dirs(ws, runs):
            sizes = _logs(run_dir)
            log_files += len(sizes)
            run_bytes += sum(sizes)
    writing = set(training_manager.writing_run_dirs())
    live = False
    for run_dir in _run_dirs(ws, runs):
        try:
            live = live or run_dir.resolve() in writing
        except (OSError, RuntimeError):
            continue

    named = _named_sources(ws)
    sources_dir, sources_bytes, sources_cause = _sources_part(named, environ)
    transfer, facts, folder_cause = _transfer(environ)
    taken = _taken(transfer)
    today = datetime.now(timezone.utc).date()
    return ExportPlan(
        runs=runs, run_files=run_files, log_files=log_files, base_elsewhere=elsewhere,
        workspace_bytes=workspace_bytes, run_bytes=run_bytes, fixture=fixture,
        sources=dict(named), sources_bytes=sources_bytes, sources_cause=sources_cause,
        default_name=default_package_name(form.workspace, task if form.model else None, taken,
                                          today),
        taken=taken, folder=facts, folder_cause=folder_cause, live_run=live,
        record_cause=record_cause, _workspace_dir=ws, _fingerprint=fingerprint,
        _model=chosen_model, _transfer=transfer, _sources_dir=sources_dir,
        _not_trainable=not_trainable)


def check_export(form: ExportForm, plan: Optional[ExportPlan] = None,
                 environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """**Every problem of `form` that can be known before the export starts**,
    field -> words; {} when it can start (§B.1 step 2; A14: `start_export`
    refuses with the same words). Keys: ``workspace`` (not listed, not
    trainable), ``model`` (not listed, its record, its dataset, its run being
    trained now), ``name`` (A.5's words, or taken in the transfer folder),
    ``sources`` (with the box ticked: none named, not all kept, no usable
    source files folder), ``transfer_dir`` (not set, not there now, refused,
    not writable) and ``space`` (the package and its margin, §D.3:
    `ExportPlan.need_bytes(form.include_sources)`). `plan` is
    `plan_export`'s for the form's workspace and model (any name or sources
    choice), read again when not given."""
    problems: Dict[str, str] = {}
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
    if plan.folder_cause is not None:
        problems[TRANSFER] = plan.folder_cause
    elif plan.folder is not None and not plan.folder.writable:
        problems[TRANSFER] = NOT_WRITABLE
    if plan.folder is not None:
        need = plan.need_bytes(form.include_sources)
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
    """**Export package** (and **Export again**), §B.1: the staging that
    ended exports left on a drive plugged back in removed
    (`TrainingManager.remove_leftovers`), then `form` planned and checked
    (`plan_export`, `check_export`), and the export job started
    (`TrainingManager.start_data_job`), owning its staging
    ``<transfer>/.incoming/<job_id>``. Returns the runner's ``{"success",
    "job_id", "status", "error"}``; a form with a problem starts nothing and
    answers with ``problems`` (field -> words) beside the error. Every folder
    and file comes from one reading of the settings
    (`start_from_one_reading`)."""
    return start_from_one_reading(lambda: _start_export(form))


def _start_export(form: ExportForm) -> Dict[str, Any]:
    """`start_export` from the one reading it holds."""
    training_manager.remove_leftovers(EXPORT_KIND)
    try:
        plan = plan_export(form)
    except _NotListed as exc:
        return _refused_by({exc.key: str(exc)})
    problems = check_export(form, plan)
    if problems:
        return _refused_by(problems)
    contents = "model" if form.model is not None else "workspace"
    job_id = training_manager.new_job_id(EXPORT_KIND)
    transfer = plan._transfer
    args = ["--transfer-dir", str(transfer), "--device", str(plan.folder.device),
            "--name", form.name, "--contents", contents,
            "--workspace-dir", str(plan._workspace_dir), "--workspace-name", form.workspace,
            "--fingerprint", str(plan._fingerprint)]
    for layout, run in plan.runs:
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
    model = None
    if form.model is not None:
        layout, run, file, sha256 = plan._model
        model = {"workspace": form.model.workspace, "key": form.model.key, "layout": layout,
                 "run": run, "file": file, "sha256": sha256}
    inputs = {"workspace": form.workspace, "package": form.name, "contents": contents,
              "model": model, "runs": [f"{layout}/{run}" for layout, run in plan.runs],
              "include_sources": bool(form.include_sources), "sources": sources,
              "transfer_dir": str(transfer), "device": plan.folder.device}
    from src.kg.source_store import INCOMING

    return training_manager.start_data_job(EXPORT_KIND, job_id=job_id, args=args, inputs=inputs,
                                           owned_paths=[transfer / INCOMING / job_id])


# =============================================================================
# Import
# =============================================================================
@dataclass(frozen=True)
class ImportForm:
    """What the import form says: the package by its folder name, the digest
    of the record its preview read, and a new workspace's `name` or the
    workspace the package's dataset is already in (`into`)."""

    package: str
    manifest_sha256: str
    name: Optional[str]
    into: Optional[str]

    @classmethod
    def from_inputs(cls, inputs: Mapping[str, Any]) -> "ImportForm":
        """The form an import job recorded (`start_import`'s ``inputs``), for
        **Import again** after a refresh. Nothing is checked here."""
        inputs = inputs if isinstance(inputs, Mapping) else {}
        workspace = inputs.get("workspace")
        workspace = workspace if isinstance(workspace, Mapping) else {}
        name = workspace.get("name")
        name = str(name) if isinstance(name, str) else None
        reuse = workspace.get("action") == "reuse"
        return cls(package=str(inputs.get("package") or ""),
                   manifest_sha256=str(inputs.get("manifest_sha256") or ""),
                   name=None if reuse else name, into=name if reuse else None)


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
    `sources_cause`); `need_bytes` the workspace and run bytes to copy,
    `free_bytes` the free space where the workspaces are (None: unknown); and
    `nothing_to_add`."""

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
    #: Internal: what a start needs and a form does not show.
    _package_dir: Optional[Path] = field(default=None, repr=False, compare=False)
    _root: Optional[Path] = field(default=None, repr=False, compare=False)
    _into_dir: Optional[Path] = field(default=None, repr=False, compare=False)
    _sources_dir: Optional[Path] = field(default=None, repr=False, compare=False)
    _device: Optional[int] = field(default=None, repr=False, compare=False)
    _manifest: Optional[Manifest] = field(default=None, repr=False, compare=False)
    _root_cause: Optional[str] = field(default=None, repr=False, compare=False)


def _members_bytes(manifest: Manifest, prefix: str) -> int:
    return sum(member.size for member in manifest.members if member.path.startswith(prefix))


def _fixture_tasks() -> Tuple[str, ...]:
    from src.kg.task_fixture import FIXTURE_TASKS

    return FIXTURE_TASKS


def _uses_fixture(run: Any) -> bool:
    """Whether a run's checkpoints, by the record's display fields, are of a
    task trained on the gene fixture (gene, patients-like-me)."""
    return any(entry.task in _fixture_tasks() for entry in run.checkpoints)


def preview_import(package: str, environ: Optional[Mapping[str, str]] = None) -> ImportPreview:
    """**What the package named `package` adds here** (§C.2): found again in
    the transfer folder's listing (`server_lists.resolve_package`) and judged
    by its record and stats (`scan_package`); then compared with this
    server's listed workspaces (by full fingerprint), the runs of the same
    names in the workspace it would go into (`package_transfer.run_here`,
    which reads only those runs' checkpoints, inside the workspace), that
    workspace's gene fixture (`read_gene_fixture`, by its three digests,
    `package_transfer.fixture_files`), and the source store
    (`source_store.resolve`). Nothing on the drive is opened but the record.
    Operator-only where a request is handled (D8).

    Raises:
        ServerListRefused: no usable transfer folder, or `package` is not one
            the server lists there.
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
    listed = server_lists.list_workspaces(environ=environ).items if root is not None else ()
    same_as = tuple(sorted(entry.name for entry in listed
                           if entry.dataset_fingerprint == manifest.fingerprint))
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
    sources_cause = None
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
        except source_store.SourceRefused:
            sources.append((source.role, "to_add"))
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
    return ImportPreview(
        item=item, same_as=same_as, into=into, suggested=suggested,
        suggested_taken=suggested_taken, runs=tuple(runs), fixture=fixture,
        sources=tuple(sources), sources_cause=sources_cause, need_bytes=need, free_bytes=free,
        nothing_to_add=nothing, _package_dir=path, _root=root, _into_dir=into_dir,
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


def check_import(form: ImportForm, preview: Optional[ImportPreview] = None,
                 environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """**Every problem of `form` that can be known before the import starts**,
    field -> words; {} when it can start (§C.3; `start_import` refuses with
    the same words). Keys: ``transfer_dir`` and ``package`` (no usable
    transfer folder, not listed, not complete, or the record, the mode or the
    target not the ones previewed), ``workspaces_root``, ``name`` (a new
    workspace's: not a workspace name, or taken here), ``runs`` (another run
    of a name is here), ``fixture`` (the fixture here differs, for a gene or
    patients-like-me run), ``here`` (nothing to add) and ``space`` (the bytes
    to copy and `MIN_FREE_BYTES` where the workspaces are, §D.3). `preview`
    is `preview_import`'s, read again when not given."""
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
        listed = {entry.name: entry for entry
                  in server_lists.list_workspaces(environ=environ).items}
        if not SPLIT_NAME.fullmatch(name):
            problems[NAME] = f"{name[:80]!r} is not a workspace name. {NAME_RULE}"
        elif name in listed:
            problems[NAME] = (f"A workspace named {name} holds another dataset here. Choose a "
                              "new name.")
        elif os.path.lexists(preview._root / name):
            problems[NAME] = (f"Something named {name} is in the workspaces folder already. "
                              "Choose a new name.")
    for _layout, run, state in preview.runs:
        if state == "conflict":
            problems.setdefault(RUNS, f"Another run of this name is here: {run}. Nothing is "
                                      "replaced.")
        elif state == "fixture_differs":
            problems.setdefault(FIXTURE, f"Its gene fixture differs from {preview.into}'s, so "
                                         f"the run {run} cannot be added.")
    if preview.nothing_to_add:
        problems[HERE] = EVERYTHING_HERE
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
    and the acquisition's ``<sources>/.incoming/<job_id>`` when source files
    may be added. Returns the runner's answer, or a refusal with
    ``problems``. Every folder comes from one reading of the settings
    (`start_from_one_reading`)."""
    return start_from_one_reading(lambda: _start_import(form))


def _start_import(form: ImportForm) -> Dict[str, Any]:
    """`start_import` from the one reading it holds."""
    from src.kg.source_store import INCOMING
    from src.kg.workspace_build import STAGING_PREFIX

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
    by_role = {source.role: source.sha256 for source in manifest.sources}
    inputs = {"package": form.package, "manifest_sha256": manifest.sha256,
              INPUTS_WORKSPACES_ROOT: str(root),
              "sources_dir": str(sources_dir) if sources_dir is not None else None,
              "workspace": workspace,
              "runs": [{"layout": layout, "name": run, "state": state}
                       for layout, run, state in preview.runs],
              "sources": [{"role": role, "sha256": by_role[role], "state": state}
                          for role, state in preview.sources]}
    return training_manager.start_data_job(IMPORT_KIND, job_id=job_id, args=args, inputs=inputs,
                                           owned_paths=owned)
