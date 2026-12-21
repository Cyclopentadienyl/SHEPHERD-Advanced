"""
The server's lists: workspaces, their checkpoints, cohort versions and their reports.
=====================================================================================
`docs/working/PLAN_TEST_RESULTS.md` §6 ("M5's boundaries"), D7 and D8:
"checkpoints and cohorts are chosen from server-side lists, never from a path in a
request". Functions over the server's settings (`src.config.server_settings`,
read at each call, never from a request) and the disk, keeping no state between
calls; the API's routes and the WebUI's handlers (from M5-2) both call them, so
the two cannot list different things.

**Items are identified by name and digest, never by a path.** A workspace is its
directory name under ``SHEPHERD_WORKSPACES_ROOT`` and its dataset fingerprint
(the full SHA-256 of its ``split_manifest.json``; a short form is for display
only and never compared); a checkpoint is its workspace, architecture, run and
file name and the SHA-256 of its bytes; a cohort version is its label and the
digest of its ``cohort.json``. No item carries a server path for a client to
send back: `resolve_workspace` and `resolve_checkpoint` turn a name into a path
only by finding it in the server's list again. (A refusal's text may name a
server path, for the operator.)

**One reader per file, each file read once per call:** ``split_manifest.json``
through `read_split_manifest`, the dataset record through
`verify_dataset_record` (its origin and binding state kept apart), the build
record through `read_workspace_build` (never a modification time), each
checkpoint through `read_run_checkpoints` (`read_checkpoint`, weights only),
each version through `list_versions` (`resolve_version`).

**What "trainable" claims, and no more:** the manifest is readable at the
current schema, the dataset record it binds is verified, and the files it binds
are present. The lists hash no graph file; a training run or a measurement
checks every file on the bytes it reads, and may still refuse.

**What the lists open.** The workspace and cohort lists read small JSON files.
The checkpoint list opens every checkpoint inside the workspace, which SPEC_4
classes as checkpoint inspection (C3): a surface offering it over the network is
gated by D8. A file that resolves outside the workspace is listed with that
reason and never opened. No access check is made here; the gate belongs where a
request is handled.

**One unreadable entry never hides the rest.** A workspace, a version, a run or
a checkpoint that cannot be read or checked (a malformed file, a directory
another account made unreadable to this one) is listed with why; only a list
that cannot be listed at all (its setting missing or refused, its directory
unreadable) offers no item, and says why.

**What a list does not say.** Whether a report was kept and whether it is
registered is read by the registration's one helper, passed in as
`report_state` (`stored_report_state` is that helper for a run directory);
nothing here infers either from which files exist.

**How each run's condition group compares** (`ReportItem.contest`; policy rev
16, a description that decides nothing) comes with the run's state, from one
scan of the version's store (`record_states.run_contest`, the one layer that
turns a scan into a shown description, for records too): the one run listing
that `GET /api/v1/cohorts` and the Test page share, so the two cannot disagree
about a run, and neither compares runs itself. A run whose report cannot be
read is listed with its own reason only; it never marks another run. It is bound to the
bytes the run's state read, so one item never describes two versions of a
report. The open route's listing leaves out the problems' words, which may name
a server path; the Test page's keeps them for the operator. A version whose
runs' states are read is scanned once per call: each kept report read once
more, on an open route (the trade BACKLOG 36 accepted for the loaded-model
view).

**Import sources** (M5-2, the Test page; D7): the files the operator placed
directly in ``SHEPHERD_INTAKE_DIR`` (`list_intake_files`), by file name and by
kind (`INTAKE_SUFFIXES`: a case file is ``*.json``, and since the Datasets
round a source file is its role's suffixes, ``*.obo``/``*.owl`` for an
ontology, ``*.hpoa`` and ``*.txt``/``*.tsv`` for the annotation files); a
request names one and `resolve_intake_file` finds it in that listing again,
refusing any other name and a link that leaves the directory. Nothing is read
from a file to list it (its size and modification time come from the
directory); the importer reads it once when the operator previews or commits,
and a source file is copied, read once while hashed, into a job's own staging
(`src.kg.acquire`), never moved or linked.

**Source files** (the Datasets round, INTERFACE_SPEC §2.6): the store under
the source files folder (`server_settings.sources_directory`), listed by role
and digest with each file's receipts (`list_sources`, over
`src.kg.source_store.list_store`, which hashes nothing), and one stored file
found again by role and digest for a build (`resolve_source`, which needs a
receipt saying it was checked as buildable).
**Packages** (`docs/working/packages/SPEC.md` §C.1; the package round,
2026-12-01, lane P4): the folders in the transfer folder
(`server_settings.transfer_directory`, usually a USB drive's) that hold a
package record, by name, each judged by its record and the stats of its files
only (`judge_package`, `package_format.scan_package`: nothing is hashed but
each record's own bytes), at most `MAX_PACKAGES`; a link entry is listed
unreadable and never opened, a folder without a record is skipped and
counted, and dot entries (an export's ``.incoming``) are never considered
(`list_packages`). A request names one by its folder name and
`resolve_package` finds it in that listing again. A workspace's newest
package import is read from its import records (`WorkspaceItem.imported`).
**One cohort version by its label** (`resolve_cohort_version`,
`cohort_version_item`) and **one run's report** (`resolve_report`) are found the
same way: through the registry's one reader and the version's listed run
directories, never by joining a request's text onto a path.

Module: src/api/services/server_lists.py
"""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from src.api.services.response_models import UNEXPECTED_IN_LOG
from src.config import server_settings, system_refusals

__all__ = [
    "CASES",
    "FAMILY_GROUPS",
    "INTAKE_SUFFIXES",
    "CheckpointItem",
    "CohortVersionItem",
    "FamilyRow",
    "IntakeFileItem",
    "Listing",
    "MAX_NOT_PACKAGES",
    "MAX_PACKAGES",
    "PackageItem",
    "ParentLookup",
    "RecordedIndex",
    "ReleaseNow",
    "ReportItem",
    "ServerListRefused",
    "SourceItem",
    "WorkspaceItem",
    "cohort_version_item",
    "command_workspace",
    "family_rows",
    "kept_contents_item",
    "list_checkpoints",
    "list_cohort_versions",
    "list_family",
    "list_intake_files",
    "list_packages",
    "list_sources",
    "list_workspaces",
    "listed_runs",
    "names_nothing",
    "locate_checkpoint",
    "parent_lookup",
    "record_matches",
    "recorded_generations",
    "resolve_checkpoint",
    "resolve_cohort_version",
    "judge_package",
    "resolve_intake_file",
    "resolve_package",
    "resolve_report",
    "resolve_source",
    "resolve_source_entry",
    "resolve_workspace",
    "resolve_workspaces",
    "source_release_now",
    "stored_report_state",
    "task_readiness",
    "version_item",
]

logger = logging.getLogger(__name__)

#: The import folder's kind of a case file (a ``shepherd-cases/1`` source for
#: Evaluation data's import flow). Its home until 2026-12-02 was the retired
#: browser receiver's (`src.api.services.uploads.CASES`).
CASES = "cases"
#: The files an intake listing offers, by kind (compared in lower case): a
#: case file (shepherd-cases/1) is JSON, and a source file has its role's
#: suffixes (the Datasets round).
INTAKE_SUFFIXES: Dict[str, Tuple[str, ...]] = {
    CASES: (".json",),
    "hpo": (".obo", ".owl"),
    "mondo": (".obo", ".owl"),
    "phenotype_hpoa": (".hpoa",),
    "genes_to_phenotype": (".txt", ".tsv"),
}

#: The sample files a generated workspace's manifest binds beside the graph.
_SAMPLE_FILES: Tuple[str, ...] = ("train_samples.json", "val_samples.json")

#: How much of a name from a request a refusal repeats.
_ECHO_LIMIT = 80

#: Reads what a run kept and whether its report is registered, from disk: the
#: registration's one helper, given the run directory.
ReportStateReader = Callable[[Path], Mapping[str, Any]]


class ServerListRefused(ValueError):
    """A name that is not an item of the server's list, or a list the server
    cannot offer (its setting is missing or refused). **A listing the system
    refused** carries its class (`refused`, `system_refusals.CLASSES`; None for
    every other refusal), so a reader that says no path still says that
    refusal, never that the name is not listed (N3 fix round 5, P4-3,
    2026-12-20; the workspaces root's listing, R1). **A stored file the store
    refused** (`resolve_source_entry`) carries the store's next steps
    (`steps`, `SourceRefused.steps`), which its words end with: a reader says
    the facts (`system_refusals.facts_of`) and then each step, never a full
    stop of its own after them (2026-12-21, after the N3 merge: the build's
    ``--source`` and the Datasets build's check said "…then try again..")."""

    def __init__(self, *args: Any, refused: str | None = None,
                 steps: tuple[str, ...] = ()) -> None:
        super().__init__(*args)
        self.refused = refused
        self.steps = tuple(steps)

    def sentences(self) -> str:
        """The words as sentences: the facts (`system_refusals.facts_of`) with one
        full stop, then each step, its own sentence."""
        facts = system_refusals.facts_of(str(self), self.steps).rstrip().rstrip(".")
        return " ".join([f"{facts}.", *self.steps])


@dataclass(frozen=True)
class Listing:
    """A list as the server offers it now: its items, or why it offers none
    (`problem`, in words an operator can act on). The transfer folder's list
    (`list_packages`) also counts the folders it skipped as not packages
    (`skipped`) and names the first `MAX_NOT_PACKAGES` of them by name
    (`not_packages`, a name that is not text with backslash escapes; the
    rest are `skipped` less those), and counts the packages past its cap,
    never judged (`more`); the source files' list (`list_sources`) names each
    role whose folder the system refused to list or check, with why
    (`unread`: ``(role, problem, steps)``, N3 fix round 1, F2, 2026-12-20; its
    next steps apart since fix round 7, `StoredSource.steps`); every other list
    leaves them 0 and empty."""

    items: Tuple[Any, ...]
    problem: Optional[str] = None
    skipped: int = 0
    more: int = 0
    not_packages: Tuple[str, ...] = ()
    unread: tuple[tuple[str, str, tuple[str, ...]], ...] = ()

    @property
    def available(self) -> bool:
        return self.problem is None

    def as_dict(self, key: str) -> Dict[str, Any]:
        """The list as JSON-ready data: `{key: [item, ...], "problem": ...}`."""
        return {key: [asdict(item) for item in self.items], "problem": self.problem}


@dataclass(frozen=True)
class WorkspaceItem:
    """One workspace under the workspaces root.

    `dataset_record` holds `binding` (verified, mismatch, unrecorded or
    unverifiable; `None` when not read), `origin` (`files` or `synthetic`),
    `sha256` and `problem`: the binding state and the origin are two facts,
    never merged. `build` is `read_workspace_build`'s answer: `state`
    (`recorded` or `not_recorded`), `built_at`, `code_revision` and `reason`.
    `declared_releases` are the dataset record's sources as each declares its
    release (`declared_version`, `None` where a source declares none); empty for
    a synthetic workspace. The counts are the sample counts the manifest records.
    `imported` is the newest package import into it (`imported_at`, ``package``,
    the package's folder name), from its import records
    (`package_format.read_import_records`, the package round, 2026-12-01), None
    when none was; descriptive only, never consulted to skip a check.
    `refused` is the class (`system_refusals.CLASSES`) of a read the system
    refused that leaves its dataset unknown (its entry's resolve, its
    split_manifest.json's read; `not_trainable` says it), None otherwise, so a
    reader that decides by which dataset a workspace holds never takes it for
    another (N3 fix round 6, P6-2, 2026-12-20: the import preview offered a
    dataset here as a new one).
    """

    name: str
    dataset_fingerprint: Optional[str]
    trainable: bool
    not_trainable: Optional[str]
    dataset_record: Dict[str, Any]
    build: Dict[str, Any]
    declared_releases: Tuple[Dict[str, Any], ...] = ()
    train_samples: Optional[int] = None
    val_samples: Optional[int] = None
    imported: Optional[Dict[str, Any]] = None
    refused: str | None = None


@dataclass(frozen=True)
class CheckpointItem:
    """One checkpoint of a workspace, from one read of its file.

    `validation` is the Trainer's validation figure (metric and value, the
    selection metric of the run's stage: a base's LP accuracy, a task model's
    pooled MRR), never a test result.
    `dataset_fingerprint` is the dataset the checkpoint records it was trained
    on; `trained_on_this_dataset` compares it in full with the workspace's
    fingerprint now (`None` when either is unknown). A file that cannot be read
    is listed with `problem`, never dropped; one that resolves outside the
    workspace is listed with `problem` and every field read from a file
    (digest, size, record) `None`, since it was never opened. `workspace` is the
    name the server lists, which `resolve_checkpoint` takes back.
    `completed_epochs` and `end` are the file's progress record (epochs
    completed; how its stage ended), `None` where the file records none (a
    weights-only file, an older format): `epoch` is the record's epoch index,
    never adjusted into a count.

    The model record's summary comes from the same read, through the one
    reader of records (`src.models.bundle.record.listed_record`): `record` is
    "model" or "refused" (with `record_problem`; a file without a model spec
    among them, with the record reader's one phrase); a model adds its learning stage, task, operation,
    family, parent (`parent_sha256`, the exact parent file, and `parent_run`),
    what a branch changed from its parent (`parent_changes`, as recorded: ``{}``
    for a same-settings branch, None for every other operation), encoder kind, the names of its spec's fields that differ from the
    reference recipe (`differences`, sorted; empty for the reference),
    whether there are none (`reference`), its capability description
    (`capabilities`), from which every consumer judges a new measurement of it
    (`src.evaluation.protocols`), and its structure, every value of its spec
    as its record holds it (`spec`, research comparison Stage 8), and its
    weight transfer and loss identity as its record holds them
    (`weight_transfer`, `loss_identity`, research comparison Stage 9b fixes:
    each part trainable or frozen, the frozen parts' forward mode and the
    downstream start's SHA-256, where the record names them; the loss's terms
    and coefficients and the terms without a trainable parameter). All `None`
    for a file that was not read.

    `training_settings` are the file's training settings as it records them
    (`run_plan.recorded_training_settings`: its training rules, its learning
    settings and what took effect, each `None` where the file records none,
    as a weights-only file does, or where it is not plain data an answer can
    carry, its ``unshown`` reason saying why: review fix RC-R1; a number that
    is not finite, which a setting may record, is shown as its text), never
    filled from this build's recipe; `None` for a file that was not read
    (research comparison Stage 8).

    `split_seed` is the seed of the edge split its model record names, the
    split a finetune of it trains on (`listed_record`), `None` where the
    record names none or was not read.

    `selection` is the selection the file records, ``{"monitor", "mode"}``
    (``callbacks.model_checkpoint``: the metric the run's saves were ranked by
    and its direction, a base's ``val_lp_accuracy`` and a task model's
    ``val_pooled_mrr``, both ``max``), `None` where it records none (a
    weights-only file, an older format: "selection not recorded") or none of
    its kind, which hides nothing else of the file; `in_best_k`
    whether a record of its own run names this file, by its name and digest,
    among the run's best-k files (`ListedCheckpoint.in_best_k`), `None` where
    no file of its run records a best-k list. Both are read from the files'
    records in the same scan, never from a file's name; a page names the best
    save from them and `validation` (`renderers.best_saves`).

    `best_weights_run` is the run (its identity, as `run_key`) that holds
    early stopping's best weights when the file records them in another
    run's file (`ListedCheckpoint.best_weights`, resolved beside the file as
    Continue resolves it, `run_plan.resolve_recorded_file`): a continued
    run whose best epoch came before it continued names its parent's file.
    `None` where they are in the file's own run, in the file itself, or not
    recorded, and for a file not read. A package's export says by it that a
    run it leaves out holds them (`docs/working/packages/SPEC.md` I.2.1,
    `packages.ExportPlan.best_weights_in`); `best_weights_file` is that
    file's name in that run, set with it, so the export names the file too
    (the owner's D3 of 2026-12-06).

    `architecture`, `run` and `filename` are text as every answer shows them,
    a name that is not text with backslash escapes; `key` is the entry's
    identity, apart from those names (`checkpoint_paths.listing_key`, BACKLOG
    66): ``architecture/run/filename`` for names that are text, a form no text
    names give otherwise, so two entries shown alike never share a key and
    selecting one never picks the other. `run_key` is its run's identity the
    same way (``architecture/run`` for names that are text), by which a list
    groups its entries, so two runs shown alike are never one group. An item
    built without them is keyed by its names.
    """

    workspace: str
    architecture: str
    run: str
    filename: str
    sha256: Optional[str]
    size_bytes: Optional[int]
    checkpoint_kind: Optional[str]
    epoch: Optional[int]
    validation: Optional[Dict[str, Any]]
    dataset_fingerprint: Optional[str]
    trained_on_this_dataset: Optional[bool]
    problem: Optional[str]
    completed_epochs: Optional[int] = None
    end: Optional[str] = None
    record: Optional[str] = None
    record_problem: Optional[str] = None
    learning_stage: Optional[str] = None
    task: Optional[str] = None
    operation: Optional[str] = None
    family_id: Optional[str] = None
    parent_sha256: Optional[str] = None
    parent_run: Optional[str] = None
    parent_changes: Optional[Dict[str, Any]] = None
    encoder: Optional[str] = None
    reference: Optional[bool] = None
    differences: Optional[Tuple[str, ...]] = None
    capabilities: Optional[Dict[str, Any]] = None
    key: Optional[str] = None
    run_key: Optional[str] = None
    training_settings: Optional[Dict[str, Any]] = None
    spec: Optional[Dict[str, Any]] = None
    weight_transfer: Optional[Dict[str, Any]] = None
    loss_identity: Optional[Dict[str, Any]] = None
    selection: Optional[Dict[str, str]] = None
    in_best_k: Optional[bool] = None
    split_seed: Optional[int] = None
    best_weights_run: Optional[str] = None
    best_weights_file: Optional[str] = None

    def __post_init__(self) -> None:
        from src.utils.checkpoint_paths import listing_key

        if self.key is None:
            object.__setattr__(self, "key", listing_key(
                (self.architecture, self.run, self.filename)))
        if self.run_key is None:
            object.__setattr__(self, "run_key", listing_key((self.architecture, self.run)))


@dataclass(frozen=True)
class ReportItem:
    """One run directory of a version's report store. `state` is what the
    report-state reader says of it (kept, registered); `None`, with `problem`,
    when it was not read. `contest` describes how the condition group its
    report is under compares, for the bytes `state` read
    (`record_states.run_contest`): ``state`` (uncontested; contested, runs
    under these conditions differ; cannot_be_checked, the comparison is
    incomplete: machine values that decide nothing), ``differing``,
    ``disagreeing_runs`` (every run carrying a differing report) and
    ``problems`` (empty but on an operator's listing); `None` when the run's
    state was not read or it kept no report. `measured` is where its report
    was measured, for the same bytes, from the same scan
    (`record_states.measured_where`, `docs/working/packages/SPEC.md` I.5):
    ``where`` (``here``, ``another_server``, the mark a package import wrote
    beside it, or ``cannot_be_verified``), and for another server
    ``package``, ``imported_at`` and ``revision``; `None` exactly when
    `contest` is (no state read, or no report kept)."""

    run_id: str
    state: Optional[Dict[str, Any]]
    problem: Optional[str]
    contest: Optional[Dict[str, Any]] = None
    measured: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class CohortVersionItem:
    """One version in the registry: its label and the digest of its
    `cohort.json` (the version's identity), its role, and the aggregates its
    manifest records. Never its exclusions by case: D7 keeps
    case identifiers on the machine. A version that cannot be read is listed
    with `problem`. `kind` is its data kind as the version read says it
    (`CohortVersionRead.kind`), which a new measurement of it is judged by
    (`src.evaluation.protocols.inputs_refusal`); `None` when it was not read.
    A KG edge set (`kind` ``kg_edges``) is listed the same way: its role (the
    split's part), its counts (edges and pairs, the units in its manifest),
    graph and dataset record; no source, and never an edge. So is a generated
    split (`kind` ``generated``): its role (the split it is), its counts
    (generated patients and diseases, and its functional gene fixture's rows
    when it keeps one, which a gene-field protocol is judged by), graph and
    dataset record; no source, and never a sample. `count_units` are the
    units its manifest records for its counts (a KG edge set's and a
    generated split's; `None` for a supplied cohort, whose manifest records
    none), so every count is shown in its own unit (research comparison
    Stage 7).

    `contents` is whether the files the version keeps are still the bytes its
    `cohort.json` binds (`cohort_registry.kept_contents`): ``state``
    (verified, differs, missing or unreadable), ``checked_at`` (when those
    bytes were read) and ``files`` (each kept file's ``file``, ``state`` and
    ``reason``, naming the file, never a path), for a listing asked to check
    them (`list_cohort_versions`' `contents`, the WebUI pages'); `None` where
    it was not asked (the open route's listing hashes no file) or the version
    was not read."""

    label: str
    manifest_sha256: Optional[str]
    role: Optional[str]
    source_format: Optional[str]
    source_sha256: Optional[str]
    counts: Optional[Dict[str, Any]]
    graph: Optional[Dict[str, Any]]
    dataset_record: Optional[Dict[str, Any]]
    imported_at: Optional[str]
    problem: Optional[str]
    reports: Tuple[ReportItem, ...] = ()
    reports_problem: Optional[str] = None
    kind: Optional[str] = None
    count_units: Optional[Dict[str, Any]] = None
    contents: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class IntakeFileItem:
    """One import source in the intake directory: its file name (what a request
    names, and what the version manifest records as the source's name), its
    size and its modification time (UTC, ISO 8601; descriptive only, nothing
    compares it). One that is not offered says why (`problem`: a link that
    leaves the directory, an entry that is not a file or cannot be checked, a
    name that is not text, then shown with backslash escapes), with its size
    and time `None`."""

    name: str
    size_bytes: Optional[int]
    modified_at: Optional[str]
    problem: Optional[str]


def _echo(value: Any) -> str:
    """A value a request sent, as a refusal repeats it: its ``repr``, cut past `_ECHO_LIMIT`
    with "..." before its closing mark, so the words after it stay apart from it (a cut that
    dropped the closing quote let the dashboard's redaction read the rest of the sentence as
    part of a quoted path, LR4p3's D7)."""
    text = repr(value)
    return text if len(text) <= _ECHO_LIMIT else text[:_ECHO_LIMIT - 4] + "..." + text[-1]


def _inside(path: Path, root: Path) -> bool:
    """Whether the resolved `path` lies under `root`: the bound of the server's
    namespaces, a workspace under the workspaces root and an intake file under
    the intake directory. A checkpoint's bound is the run layout's own
    (`checkpoint_paths.checkpoint_not_read`), which listing, selection and
    resolution share."""
    return path != root and root in path.parents


def _as_dict(value: Any) -> Optional[Dict[str, Any]]:
    return dict(value) if isinstance(value, dict) else None


def _count(value: Any) -> Optional[int]:
    """A whole number of at least 0, else `None` (`True` is an `int`)."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


# ---------------------------------------------------------------------------
# Workspaces
# ---------------------------------------------------------------------------
def _workspace_root(environ: Optional[Mapping[str, str]]) -> Path:
    setting = server_settings.workspaces_root(environ)
    if not setting.available:
        raise ServerListRefused(setting.problem)
    return setting.value


def _is_workspace_entry(entry: Path) -> bool:
    """A subdirectory not named with a leading dot (a hidden directory, an
    editor's or a tool's). An entry whose kind cannot be checked (a link into a
    directory this account may not enter) is kept, so its item says why rather
    than the whole list failing or the entry vanishing."""
    if entry.name.startswith("."):
        return False
    try:
        return entry.is_dir()
    except OSError:
        return True


def _workspace_entries(root: Path) -> List[Path]:
    """The root's subdirectories, by name. **A listing the system refused** is said
    by its class with the next step, never its text, the exception logged here (N3
    fix round 3, R1, 2026-12-20: "(OSError: [Errno 24] Too many open files: …)" was
    in the list every page reads and in a start's refusal)."""
    try:
        entries = [p for p in root.iterdir() if _is_workspace_entry(p)]
    except OSError as exc:
        said, step = system_refusals.refused_words(exc, system_refusals.LIST)
        logger.warning("The workspaces root %s cannot be listed (%s).", root, said, exc_info=exc)
        raise ServerListRefused(
            f"the workspaces root {root} cannot be listed ({said}). {step}",
            refused=system_refusals.cause_class(exc)) from None
    return sorted(entries, key=lambda p: p.name)


def _not_read(problem: str) -> Dict[str, Any]:
    return {"binding": None, "origin": None, "sha256": None, "problem": problem}


def _name_not_text(entry: Path) -> Optional[Tuple[str, str]]:
    """**A workspace whose folder name is not text** (a byte that is not UTF-8,
    which the file system lists as a lone surrogate no answer can encode: one
    such folder, a Latin-1 name copied from another system, made the whole
    Datasets answer and GET /workspaces fail for every viewer; review fix
    R12S-R3-N2, 2026-12-01): its name as every answer shows it, with backslash
    escapes (`checkpoint_paths.shown_path`, BACKLOG 66's rule for a listed
    name), and why nothing in it is read, in words that do not repeat the name
    its row shows; None for a name that is text. No request can name it, so it
    is listed, never resolved."""
    from src.utils.checkpoint_paths import shown_path, text_problem

    if text_problem(entry.name) is None:
        return None
    return shown_path(entry.name), NAME_NOT_TEXT


#: Why a workspace folder whose name is not text is not read (`_name_not_text`): the state
#: and its consequence, what the shown name is, and the next step (the WebUI skill's §2).
NAME_NOT_TEXT = ("its folder name is not valid text, so nothing in it is read. The name is shown "
                 "with backslash escapes. Rename the folder to use it.")


def _unresolved(entry: Path, exc: BaseException) -> str:
    """Why a workspace entry cannot be resolved, after "cannot be resolved": a
    resolution the system refused (`Path.resolve` lets a link's ``readlink`` error
    through) by its class and the next step for the administrator, "(<class>). <step>",
    the entry and the exception logged here (N3, BACKLOG 122; K00 §7 item 8: "(OSError:
    [Errno 5] <the system's text>: '<path>')" reached every workspace list and a start's
    refusal); a link loop (`RuntimeError`) as before, "(<type>: <its words>)"."""
    if not isinstance(exc, OSError):
        return f"({type(exc).__name__}: {exc})"
    said, step = system_refusals.refused_words(exc, system_refusals.RESOLVE)
    logger.warning("The workspace entry %s cannot be resolved (%s).", entry, said, exc_info=exc)
    return f"({said}). {step}"


def _workspace_item(root: Path, entry: Path) -> WorkspaceItem:
    from src.kg.artifacts import (
        GRAPH_ARTIFACTS,
        DatasetRecordRefused,
        manifest_section,
        read_split_manifest,
        read_workspace_build,
        verify_dataset_record,
    )

    odd = _name_not_text(entry)
    if odd is not None:
        shown, problem = odd
        return WorkspaceItem(shown, None, False, problem, _not_read(problem),
                             {"state": "not_recorded", "built_at": None,
                              "code_revision": None, "reason": problem})
    name = entry.name
    try:
        resolved = entry.resolve()
    except (OSError, RuntimeError) as exc:
        problem = f"{name} cannot be resolved {_unresolved(entry, exc)}"
        return WorkspaceItem(name, None, False, problem, _not_read(problem),
                             {"state": "not_recorded", "built_at": None,
                              "code_revision": None, "reason": problem},
                             refused=(system_refusals.cause_class(exc)
                                      if isinstance(exc, OSError) else None))
    if not _inside(resolved, root):
        problem = (f"{name} resolves to {resolved}, outside the workspaces root {root}, so it "
                   "is not in the server's one workspace namespace")
        return WorkspaceItem(name, None, False, problem, _not_read(problem),
                             {"state": "not_recorded", "built_at": None,
                              "code_revision": None, "reason": problem})

    try:
        manifest = read_split_manifest(resolved)
    except (ValueError, OSError) as exc:
        problem, why, refused = str(exc), str(exc), None
        if isinstance(exc, OSError):
            # A read the system refused (N3 fix round 5, the sweep; probe 4's O1): by its class
            # and step, as Export…'s source files box says the same read, never its text.
            said, step = system_refusals.refused_words(exc, system_refusals.READ)
            path = resolved / "split_manifest.json"
            logger.warning("The workspace's manifest %s could not be read (%s).", path, said,
                           exc_info=exc)
            problem = f"{path} could not be read ({said}). {step}"
            why, refused = said, system_refusals.cause_class(exc)
        return WorkspaceItem(
            name, None, False, problem,
            _not_read(f"not read: the workspace has no readable split_manifest.json ({why})"),
            read_workspace_build(resolved, None)._asdict(), refused=refused,
        )
    fingerprint = manifest.identity.sha256

    releases: Tuple[Dict[str, Any], ...] = ()
    try:
        artifacts = manifest_section(manifest.manifest, manifest.identity.path, "artifacts")
        record = verify_dataset_record(manifest, artifacts.get("kg"))
    except DatasetRecordRefused as exc:
        dataset = {"binding": exc.binding, "origin": exc.origin, "sha256": None,
                   "problem": str(exc)}
    except ValueError as exc:
        dataset = _not_read(str(exc))
    else:
        dataset = {"binding": record.binding, "origin": record.origin,
                   "sha256": record.identity.sha256, "problem": None}
        releases = tuple({"role": source["role"], "declared_version": source["declared_version"]}
                         for source in record.record["sources"])

    missing, unchecked = [], []
    for filename in (*GRAPH_ARTIFACTS.values(), *_SAMPLE_FILES):
        try:
            if not (resolved / filename).is_file():
                missing.append(filename)
        except OSError as exc:  # `is_file` raises EACCES rather than answer
            unchecked.append(f"{filename}: {type(exc).__name__}")
    if dataset["problem"] is not None:
        not_trainable: Optional[str] = dataset["problem"]
    elif missing or unchecked:
        not_trainable = "; ".join(
            ([f"files its split_manifest.json binds are missing ({', '.join(missing)})"]
             if missing else [])
            + ([f"files its split_manifest.json binds cannot be checked "
                f"({', '.join(unchecked)})"] if unchecked else []))
    else:
        not_trainable = None

    generation = manifest.manifest.get("generation")
    generation = generation if isinstance(generation, dict) else {}
    return WorkspaceItem(
        name=name,
        dataset_fingerprint=fingerprint,
        trainable=not_trainable is None,
        not_trainable=not_trainable,
        dataset_record=dataset,
        build=read_workspace_build(resolved, fingerprint)._asdict(),
        declared_releases=releases,
        train_samples=_count(generation.get("num_train")),
        val_samples=_count(generation.get("num_val")),
        imported=_newest_import(resolved),
    )


def _newest_import(workspace: Path) -> Optional[Dict[str, Any]]:
    """The newest package import into `workspace` (`WorkspaceItem.imported`):
    its time and the package's folder name, from the import records' one
    reader (bounded, strict, each record checked; one it cannot read is
    skipped); None when none is there."""
    from src.kg.package_format import read_import_records

    records = read_import_records(workspace)
    if not records:
        return None
    newest = records[0]
    return {"imported_at": newest["imported_at"], "package": newest["package"]["name"]}


def list_workspaces(*, environ: Optional[Mapping[str, str]] = None) -> Listing:
    """Every workspace under `SHEPHERD_WORKSPACES_ROOT`, by name, with its
    dataset identity (fingerprint, build time, dataset record), its sources'
    declared releases, its sample counts and whether it is trainable.

    No root configured, or one that cannot be listed: no item, and why.
    """
    try:
        root = _workspace_root(environ)
        entries = _workspace_entries(root)
    except ServerListRefused as exc:
        return Listing((), str(exc))
    return Listing(tuple(_workspace_item(root, entry) for entry in entries))


def _find_workspace(name: Any, environ: Optional[Mapping[str, str]]) -> Tuple[str, Path]:
    """The listed name and the resolved directory of the workspace the server
    lists as `name`. The name is the list's own, which an item carries: a
    workspace that is a link inside the root (``current -> builds/...``) is
    named as listed, never by its target's directory name, so the item's name
    resolves again."""
    root = _workspace_root(environ)
    for entry in _workspace_entries(root):
        if entry.name == name:
            return entry.name, _resolved_workspace(entry, root)
    raise ServerListRefused(
        f"{_echo(name)} is not a workspace the server lists under {root}")


def _resolved_workspace(entry: Path, root: Path) -> Path:
    """A listed entry's resolved directory, or why it is not one of the
    server's workspaces: its folder name is not text (`_name_not_text`), it
    cannot be resolved (a link loop), or it resolves outside the root. The one
    judgement of an entry, for one name (`_find_workspace`) and for all
    (`resolve_workspaces`).

    Raises:
        ServerListRefused: the entry is not a workspace the server can use."""
    odd = _name_not_text(entry)
    if odd is not None:
        raise ServerListRefused(f"the workspace {odd[0]} is not read: {odd[1]}")
    try:
        resolved = entry.resolve()
    except (OSError, RuntimeError) as exc:
        raise ServerListRefused(
            f"the workspace {entry.name!r} cannot be resolved {_unresolved(entry, exc)}"
        ) from None
    if not _inside(resolved, root):
        raise ServerListRefused(
            f"the workspace {entry.name!r} resolves outside the workspaces root "
            f"{root}, so it is not in the server's one workspace namespace")
    return resolved


def resolve_workspace(name: Any, *, environ: Optional[Mapping[str, str]] = None) -> Path:
    """The resolved directory of the workspace the server lists as `name`.

    Found by listing the root again, never by joining a request's text onto a
    path, so only a listed name resolves; and the directory must resolve inside
    the root.

    Raises:
        ServerListRefused: no workspace root, or `name` is not a listed workspace.
    """
    return _find_workspace(name, environ)[1]


def names_nothing(value: Any) -> bool:
    """Whether `value`, a name or a path a command line gives as text, names
    nothing: empty or only whitespace (B2, 2026-12-15; the job runner's
    `training_manager.workspace_problem` reads a request's ``data_dir`` so).
    Anything else, a `Path` included, is judged by the rule that reads it."""
    return isinstance(value, str) and not value.strip()


def command_workspace(name: Optional[str], directory: Any = None, *, what: str = "A command",
                      path_flag: str = "--data-dir",
                      environ: Optional[Mapping[str, str]] = None) -> Any:
    """**The workspace a command line names** (DLU, 2026-12-09; one rule for
    `scripts/train_model.py`, `measure_scorer.py` and `import_cohort.py`):

    - ``--workspace NAME``: the workspace the server lists as `name` in the
      workspaces folder in effect (`resolve_workspace`: the folder
      SHEPHERD_WORKSPACES_ROOT names for this command, else the one saved in
      Settings › Data locations), resolved;
    - or `directory` (``--data-dir PATH``, the `path_flag`): a workspace
      directory by its path, returned as given, an old one under the
      repository's data/workspaces/ included; the command applies its own
      checks to it, as before.

    Naming neither, or both, is refused: no workspace is assumed. `what`
    starts the refusal of neither ("A run", "A measurement").

    **An empty name or path names nothing** (Codex's review of 4b0e5b83, B2,
    2026-12-15): `name` or `directory` given as text that is empty or only
    whitespace (`names_nothing`) is refused before anything is read, never
    taken as the current folder. So each caller passes the text as given,
    before any `Path` conversion (``Path("")`` is ``Path(".")``, and the two
    can no longer be told apart); an explicit ``.`` is a path like any other,
    and a path with spaces in it is kept as given.

    Raises:
        ServerListRefused: neither or both are named, one is empty, or `name`
            is not a workspace the server lists (no workspaces folder in
            effect included), in words that name the flags.
    """
    for flag, given in (("--workspace", name), (path_flag, directory)):
        if names_nothing(given):
            raise ServerListRefused(
                f"{what} names its workspace, and {flag} is empty"
                f"{' (spaces only)' if given else ''}: it names no folder, and the current "
                f"folder is not assumed. Give --workspace NAME or {path_flag} PATH.")
    if name is None:
        if directory is None:
            raise ServerListRefused(
                f"{what} names its workspace: --workspace NAME, one in the workspaces folder "
                "in effect (Settings › Data locations, or SHEPHERD_WORKSPACES_ROOT set for this "
                f"command), or {path_flag} PATH, a workspace directory. None is assumed.")
        return directory
    if directory is not None:
        raise ServerListRefused(
            f"--workspace {str(name)[:80]!r} and a workspace directory ({str(directory)[:120]}) "
            "name the workspace twice; give one.")
    try:
        return resolve_workspace(name, environ=environ)
    except ServerListRefused as exc:
        raise ServerListRefused(f"--workspace: {exc}.") from None


def resolve_workspaces(*, environ: Optional[Mapping[str, str]] = None,
                       refused: Optional[Dict[str, str]] = None) -> Dict[str, Path]:
    """Every listed workspace's resolved directory, by its listed name, from one
    listing of the root (M5-2): what `resolve_workspace` answers for each name,
    for a caller that needs many names at once (one listing, not one per name).
    A name that cannot be resolved, or resolves outside the root, is left out,
    as `resolve_workspace` refuses it; when the caller gives `refused`, each
    such name is put there with `resolve_workspace`'s reason (which names the
    root: a caller that shows it redacts it), so a caller that must account for
    every entry (the results service) loses none. A name that is not text is
    put there as every answer shows it (`_name_not_text`, review fix R12S-R3-N2,
    2026-12-01): the results answer carries each name it was given.

    Raises:
        ServerListRefused: no workspace root, or the root cannot be listed.
    """
    root = _workspace_root(environ)
    resolved: Dict[str, Path] = {}
    for entry in _workspace_entries(root):
        try:
            resolved[entry.name] = _resolved_workspace(entry, root)
        except ServerListRefused as exc:
            if refused is not None:
                odd = _name_not_text(entry)
                refused[entry.name if odd is None else odd[0]] = str(exc)
    return resolved


#: Why a task cannot be started on a workspace (`task_readiness`), in words
#: that name no server path: the list is open, where a refusal is not.
READINESS_WORDS = {
    "not_listed": "not a listed workspace",
    "not_trainable": "dataset not trainable",
    "absent": "no functional fixture",
    "another_build": "fixture from another build",
    "unreadable": "fixture not readable",
}


#: Why no task can be started while the workspaces root's listing is refused by the
#: system (R1; `task_readiness`): its class (``{said}``) and the class's next step
#: (``{step}``, its full stop left to the sentence it ends), with no path.
ROOT_UNLISTED = "the workspaces root cannot be listed ({said}). {step}"


def task_readiness(workspace: Any, *, environ: Optional[Mapping[str, str]] = None
                   ) -> Dict[str, Optional[str]]:
    """Whether each task can be finetuned on the listed workspace `workspace`
    now, as ``{task: None | why}`` (`READINESS_WORDS`), from small JSON files
    only (the workspace's manifest and dataset record, then the fixture
    record), so a page offers it without D8.

    Every task needs a trainable workspace (`WorkspaceItem.trainable`); the
    disease task needs nothing more. A task that trains on the gene task's
    functional fixture (`FIXTURE_TASKS`) also needs its record derived from this
    build of the workspace (`read_fixture_record` against the fingerprint the
    item read): "ready" says no more than that. The sample files are hashed
    by the training process, which may still refuse them, and a Fine-tune start
    checks the record again (`TrainingManager.start_finetune`). **The root's
    listing the system refused** (R1, between a page's listing and this one) is
    said for every task by its class and step (`ROOT_UNLISTED`), never "not a
    listed workspace" (N3 fix round 5, P4-3).
    """
    from src.kg.task_fixture import FIXTURE_TASKS, TaskFixtureError, read_fixture_record
    from src.models.bundle.spec import TASKS

    try:
        root = _workspace_root(environ)
        entry = next((e for e in _workspace_entries(root) if e.name == workspace), None)
    except ServerListRefused as exc:
        if exc.refused is not None:
            # The root's listing the system refused (R1) is no workspace not listed (N3
            # fix round 5, P4-3): its words, by class, with no path.
            return dict.fromkeys(TASKS, ROOT_UNLISTED.format(
                said=system_refusals.words(exc.refused, system_refusals.LIST),
                step=system_refusals.next_step(exc.refused).rstrip(".")))
        entry = None
    if entry is None:
        return dict.fromkeys(TASKS, READINESS_WORDS["not_listed"])
    item = _workspace_item(root, entry)
    if not item.trainable:
        return dict.fromkeys(TASKS, READINESS_WORDS["not_trainable"])
    try:
        read_fixture_record(entry.resolve(), manifest_sha256=item.dataset_fingerprint)
    except TaskFixtureError as exc:
        fixture: Optional[str] = READINESS_WORDS[exc.state]
    except (OSError, RuntimeError):  # resolved by the item a moment ago
        fixture = READINESS_WORDS["unreadable"]
    else:
        fixture = None
    return {task: fixture if task in FIXTURE_TASKS else None for task in TASKS}


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def list_checkpoints(
    workspace: Any, architecture: Optional[str] = None, *,
    task: Optional[str] = None, learning_stage: Optional[str] = None,
    run: Optional[str] = None, environ: Optional[Mapping[str, str]] = None,
    run_keys: Optional[Any] = None,
) -> Listing:
    """The checkpoints of a listed workspace's runs, in the listing's order
    (latest run first, newest file first), each from one read of its file
    (`read_run_checkpoints`): every directory under ``runs/``, whatever its
    name, or, with `architecture`, the one directory of that name (compared
    with the listed names, never joined to a path: a name that names no
    directory lists nothing).

    Opens every checkpoint inside the workspace (SPEC_4 C3). One that
    resolves outside it is listed with that reason and never opened
    (`read_run_checkpoints`' `within`); a directory under ``runs/`` that
    cannot be listed is one item with why, and only ``runs/`` itself failing
    makes the list unavailable. Each item names the workspace as the list
    does, so `resolve_checkpoint` finds it again by that name.

    `task` and `learning_stage` keep the files whose model record names them
    (`listed_record`, `record_matches`); a file without a readable record
    names neither, so either filter leaves it out. `run` lists that run
    directory's files alone (`read_run_checkpoints`' `run`): only they are
    opened. `run_keys`, run identities (`CheckpointItem.run_key`, from
    `listed_runs`), lists those runs' files alone, so a list that shows the
    latest runs opens theirs only (BACKLOG 39, M5-3 UI-2); every entry that
    cannot be listed is still listed.
    """
    from src.kg.artifacts import read_split_manifest
    from src.models.bundle.record import listed_record
    from src.utils.checkpoint_paths import read_run_checkpoints
    from src.utils.run_plan import recorded_training_settings

    try:
        name, path = _find_workspace(workspace, environ)
        _check_record_filter(task, learning_stage)
    except ValueError as exc:  # ServerListRefused
        return Listing((), str(exc))
    conv_type = architecture if architecture else None
    try:
        fingerprint: Optional[str] = read_split_manifest(path).identity.sha256
    except (ValueError, OSError):
        fingerprint = None
    try:
        entries = read_run_checkpoints(path, conv_type, within=path, run=run,
                                       run_keys=(frozenset(run_keys) if run_keys is not None
                                                 else None))
    except OSError as exc:  # a runs directory this account may not enter
        return Listing((), (f"the runs of the workspace {name!r} cannot be listed "
                            f"({type(exc).__name__}: {exc.strerror or exc})"))

    items = []
    for entry in entries:
        recorded = entry.dataset_fingerprint
        read = entry.sha256 is not None and entry.problem is None
        summary = listed_record(entry.model_record) if read else {}
        # Text as every answer shows it, and the identity apart from it
        # (BACKLOG 66): a name that is not text never reaches an answer.
        architecture, run_name, filename = entry.names
        items.append(CheckpointItem(
            workspace=name,
            architecture=architecture,
            run=run_name,
            filename=filename,
            key=entry.key,
            run_key=entry.run_key,
            sha256=entry.sha256,
            size_bytes=entry.size_bytes,
            checkpoint_kind=entry.checkpoint_kind,
            epoch=_count(entry.epoch),
            validation=({"metric": entry.validation[0], "value": entry.validation[1]}
                        if entry.validation else None),
            dataset_fingerprint=recorded,
            trained_on_this_dataset=(recorded == fingerprint
                                     if recorded is not None and fingerprint is not None
                                     else None),
            problem=entry.problem,
            completed_epochs=_count(entry.completed_epochs),
            end=entry.end,
            training_settings=(recorded_training_settings(entry.training)
                               if read and entry.training is not None else None),
            selection=({"monitor": entry.selection[0], "mode": entry.selection[1]}
                       if entry.selection is not None else None),
            in_best_k=entry.in_best_k,
            best_weights_run=_best_weights_run(entry) if read else None,
            best_weights_file=_best_weights_file(entry) if read else None,
            **summary,
        ))
    return Listing(tuple(item for item in items if record_matches(item, task, learning_stage)))


def _best_weights_run(entry: Any) -> Optional[str]:
    """The run (`run_key`) whose file holds early stopping's best weights,
    when a listed file names one in another run (`ListedCheckpoint.best_weights`,
    resolved by `checkpoint_paths.recorded_file_run`, by name as Continue
    resolves it); None for its own run, for none, or for a name that is not
    inside a run's checkpoint directory. Reads nothing."""
    from src.utils.checkpoint_paths import recorded_file_run, run_key

    if entry.best_weights is None:
        return None
    run_dir = recorded_file_run(entry.run_dir, entry.best_weights[0])
    return run_key(run_dir) if run_dir is not None else None


def _best_weights_file(entry: Any) -> Optional[str]:
    """The name of the file holding early stopping's best weights in the run
    `_best_weights_run` names (its last part, text as the record gives it,
    `checkpoint_paths.recorded_best_weights`), or None where that names
    none. Reads nothing."""
    if _best_weights_run(entry) is None:
        return None
    return PurePosixPath(entry.best_weights[0]).name or None


def listed_runs(workspace: Any, *, environ: Optional[Mapping[str, str]] = None
                ) -> Tuple[Tuple[str, int], ...]:
    """A listed workspace's runs, latest first, as ``(run identity, files)``
    (`CheckpointItem.run_key`; how many checkpoint files its listing names),
    **without opening a file** (`list_run_checkpoints`, the read-free form):
    what a list that shows the latest runs reads first, by `list_checkpoints`'
    `run_keys`. A directory that cannot be listed is no run here.

    Raises:
        ServerListRefused: the workspace is not listed, or its runs cannot be
            listed.
    """
    from src.utils.checkpoint_paths import list_run_checkpoints, run_key

    name, path = _find_workspace(workspace, environ)
    try:
        listed = list_run_checkpoints(path)
    except OSError as exc:
        raise ServerListRefused(f"the runs of the workspace {name!r} cannot be listed "
                                f"({type(exc).__name__}: {exc.strerror or exc})") from None
    runs: Dict[str, int] = {}
    for run_dir, _path in listed:
        key = run_key(run_dir)
        runs[key] = runs.get(key, 0) + 1
    return tuple(runs.items())


def _check_record_filter(task: Optional[str], learning_stage: Optional[str]) -> None:
    from src.models.bundle.spec import LEARNING_STAGES, TASKS

    if task is not None and task not in TASKS:
        raise ServerListRefused(f"{_echo(task)} is not a task; one of {list(TASKS)}")
    if learning_stage is not None and learning_stage not in LEARNING_STAGES:
        raise ServerListRefused(
            f"{_echo(learning_stage)} is not a learning stage; one of {list(LEARNING_STAGES)}")


def record_matches(item: Any, task: Optional[str] = None,
                   learning_stage: Optional[str] = None) -> bool:
    """Whether a listed checkpoint's model record names `task` and
    `learning_stage` (each None: any): **the one predicate** the server's lists
    filter by and the WebUI's lists show by, so the two never keep different
    files. `item` is a `CheckpointItem` or its JSON form (`asdict`)."""
    def field(name: str) -> Any:
        return item.get(name) if isinstance(item, Mapping) else getattr(item, name, None)

    return ((task is None or field("task") == task)
            and (learning_stage is None or field("learning_stage") == learning_stage))


#: A parent looked up outside the listed workspace (`family_rows`): given the
#: run a child records and the SHA-256 of the exact parent file, ``("found",
#: workspace)`` for another listed workspace whose run of that name holds those
#: bytes, ``("unread", workspace)`` for one whose run holds files that could not
#: be read (so whether they are the parent cannot be said), ``("changed",
#: workspace)`` for one whose run was read and does not hold them, or
#: ``("absent", None)``.
ParentLookup = Callable[[str, str], Tuple[str, Optional[str]]]

#: The generations a workspace's package imports recorded (`recorded_generations`),
#: by the SHA-256 of each of their checkpoint files: each generation as its
#: import record keeps it (`docs/working/packages/SPEC.md` I.1.7: layout, run,
#: task, stage, operation, family, dataset fingerprint, parent run and digest,
#: files, checkpoints, ``carried``), with the package's name (``package``) and
#: the import's time (``imported_at``). The newest record wins a digest.
RecordedIndex = Mapping[str, Mapping[str, Any]]

#: The groups of a family view, in order: the model families and the files
#: whose record or read was refused (with why; a file without a model spec
#: among them).
FAMILY_GROUPS = ("family", "refused")


@dataclass(frozen=True)
class FamilyRow:
    """One file of a workspace's family view (`family_rows`).

    `group` is one of `FAMILY_GROUPS`. In a family, `depth` counts the listed
    ancestors above the file. `parent_state` says where the exact parent file
    its record names is: "listed" (`parent` is that file's key,
    ``architecture/run/file``), "elsewhere" (`parent_workspace`, another listed
    workspace, holds those bytes), "recorded" (no run here holds it, and a
    package import into this workspace recorded the run it is in: `lineage`
    is that grey chain, nearest first, `docs/working/packages/SPEC.md` I.4) or
    "unavailable" (`parent_problem` says why); `None` for a file with no
    parent. `context` marks a row a filter kept only because a kept file
    descends from it (a task's base).

    `lineage` holds the recorded generations a ``recorded`` row's parent
    leads through (`RecordedIndex`'s entries, plain data), empty otherwise.
    **A grey generation is never an item**: it is not in the listing, so no
    list, select or job input can offer it; only the family view draws it."""

    item: CheckpointItem
    group: str
    family_id: Optional[str] = None
    depth: int = 0
    parent: Optional[str] = None
    parent_state: Optional[str] = None
    parent_workspace: Optional[str] = None
    parent_problem: Optional[str] = None
    context: bool = False
    lineage: Tuple[Mapping[str, Any], ...] = ()


def _row_key(item: CheckpointItem) -> str:
    """A listed file's identity in the family view: the listing's own key
    (`CheckpointItem.key`), never its shown names (BACKLOG 66)."""
    return item.key


def _not_held(run: str, sha256: str, workspace: Optional[str] = None) -> str:
    where = f" in the workspace {workspace!r}" if workspace is not None else ""
    return (f"the run {run}{where} no longer holds the parent's bytes ({sha256[:12]}): "
            "rewritten or removed")


def _parent_not_read(run: str, sha256: str, workspace: Optional[str] = None,
                     problem: Optional[str] = None) -> str:
    where = f" in the workspace {workspace!r}" if workspace is not None else ""
    why = f" ({problem})" if problem else ""
    return (f"the run {run}{where} holds files that could not be read{why}, so whether "
            f"one is the parent ({sha256[:12]}) cannot be said")


def _grey_chain(recorded: RecordedIndex, run: str, sha256: str,
                listed: Mapping[str, Any]) -> Tuple[Mapping[str, Any], ...]:
    """The recorded generations a parent leads through, nearest first (I.4
    rule 4): the generation `recorded` holds the parent's digest under the
    parent's run name, then each one's parent by its digest while the run
    name matches; it stops at a missing link, at a digest `listed` in this
    workspace (that run is lit), at `LINEAGE_MAX` steps or at a cycle."""
    from src.kg.package_format import LINEAGE_MAX

    chain: List[Mapping[str, Any]] = []
    seen: set = set()
    generation = recorded.get(sha256)
    while generation is not None and generation.get("run") == run \
            and len(chain) < LINEAGE_MAX:
        identity = (generation.get("layout"), generation.get("run"))
        if identity in seen:
            break
        seen.add(identity)
        chain.append(generation)
        run, sha256 = generation.get("parent_run"), generation.get("parent_sha256")
        if not isinstance(run, str) or not isinstance(sha256, str) or sha256 in listed:
            break
        generation = recorded.get(sha256)
    return tuple(chain)


def recorded_generations(records: Any) -> Dict[str, Dict[str, Any]]:
    """**The index of every generation a workspace's import records keep**
    (`RecordedIndex`, I.4): from `package_format.read_import_records`' answer
    (newest first; a record it cannot read is skipped there), each
    generation by the digest of each of its checkpoints, with the package's
    name and the import's time; the newest record wins a digest. Reads
    nothing."""
    index: Dict[str, Dict[str, Any]] = {}
    for record in records:
        package = record["package"]["name"]
        for generation in record.get("lineage") or ():
            entry = {**generation, "package": package, "imported_at": record["imported_at"]}
            for checkpoint in generation["checkpoints"]:
                index.setdefault(checkpoint["sha256"], entry)
    return index


def family_rows(
    items: Tuple[CheckpointItem, ...], *, lookup: Optional[ParentLookup] = None,
    task: Optional[str] = None, learning_stage: Optional[str] = None,
    recorded: Optional[RecordedIndex] = None,
) -> Tuple[FamilyRow, ...]:
    """A workspace's checkpoints as families (README §1, "Parents and the
    family tree"), from the items of one listing (`list_checkpoints`), so the
    tree applies no reading or record rule of its own.

    **Each child sits under the exact file its record names**, matched by
    SHA-256, never by run or name: a run's other files are other bytes. A
    child whose parent is not listed here is looked up by `lookup` (another
    listed workspace, `list_family`); then in `recorded`, the generations
    this workspace's package imports recorded (`recorded_generations`):
    a parent held there under its run's name is ``recorded``, with its grey
    chain (`FamilyRow.lineage`, `docs/working/packages/SPEC.md` I.4), drawn
    from the record only and never an item; otherwise it reads "parent
    unavailable" with why. A run here always wins: a parent listed here by
    its digest is ``listed``, and a run of its name here that cannot be read
    or holds other bytes stays "unavailable", whatever an import recorded.
    Families are grouped by the family id of their topmost listed file, the
    family with the newest file first; within one, each file is followed by
    its children, in listing order. Files whose record was refused or not
    read (a file without a model spec among them) are the last group.

    `task` and `learning_stage` keep the matching model files and, as context
    rows, the listed files they descend from (a task's base); the refused
    group names neither, so a filter leaves it out.
    """
    lookup = lookup or (lambda run, sha256: ("absent", None))
    recorded = recorded or {}
    models = [item for item in items if item.record == "model"]
    by_digest: Dict[str, List[CheckpointItem]] = {}
    for item in models:
        by_digest.setdefault(item.sha256, []).append(item)
    runs_listed = {item.run for item in items}
    #: Per run, the first problem of a file its listing did not read.
    unread_in: Dict[str, str] = {}
    for item in items:
        if item.sha256 is None or item.problem is not None:
            unread_in.setdefault(item.run, item.problem or "not read")

    parent_of: Dict[str, CheckpointItem] = {}
    placed: Dict[str, Tuple[Optional[str], Optional[str], Optional[str]]] = {}
    grey: Dict[str, Tuple[Mapping[str, Any], ...]] = {}
    for item in models:
        key, sha256, run = _row_key(item), item.parent_sha256, item.parent_run
        if sha256 is None:
            placed[key] = (None, None, None)
            continue
        listed = by_digest.get(sha256, [])
        listed = [p for p in listed if p.run == run] or listed
        if listed:
            parent_of[key] = listed[0]
            placed[key] = ("listed", None, None)
        elif not isinstance(run, str) or not run:
            # The record reader requires the run; nothing is looked up without it.
            placed[key] = ("unavailable", None,
                           f"the parent ({sha256[:12]}) is recorded without its run")
        elif run in unread_in:
            placed[key] = ("unavailable", None,
                           _parent_not_read(run, sha256, problem=unread_in[run]))
        elif run in runs_listed:
            placed[key] = ("unavailable", None, _not_held(run, sha256))
        else:
            state, where = lookup(run, sha256)
            chain = (_grey_chain(recorded, run, sha256, by_digest)
                     if state not in ("found", "unread") else ())
            if chain:
                grey[key] = chain
            placed[key] = (
                ("elsewhere", where, None) if state == "found" else
                ("unavailable", where, _parent_not_read(run, sha256, where))
                if state == "unread" else
                ("recorded", None, None) if chain else
                ("unavailable", where, _not_held(run, sha256, where)) if state == "changed" else
                ("unavailable", None,
                 f"the parent run {run} ({sha256[:12]}) is not in a listed workspace"))

    children: Dict[str, List[CheckpointItem]] = {}
    for item in models:
        if _row_key(item) in parent_of:
            children.setdefault(_row_key(parent_of[_row_key(item)]), []).append(item)

    def top(item: CheckpointItem) -> CheckpointItem:
        seen = {_row_key(item)}
        while _row_key(item) in parent_of and _row_key(parent_of[_row_key(item)]) not in seen:
            item = parent_of[_row_key(item)]
            seen.add(_row_key(item))
        return item

    families: Dict[str, List[FamilyRow]] = {}
    shown: set = set()

    def emit(start: CheckpointItem, family: str) -> None:
        stack = [(start, 0)]
        while stack:
            item, depth = stack.pop()
            key = _row_key(item)
            if key in shown:
                continue
            shown.add(key)
            state, where, problem = placed[key]
            if depth:  # under the listed parent
                parent, state = _row_key(parent_of[key]), "listed"
            else:  # topmost: no parent listed (a record naming its descendant shows none)
                parent, state = None, (state if state != "listed" else None)
            families[family].append(FamilyRow(
                item, "family", family, depth, parent, state, where, problem,
                lineage=grey.get(key, ()) if state == "recorded" else ()))
            stack.extend((child, depth + 1) for child in reversed(children.get(key, [])))

    def family_of(item: CheckpointItem) -> str:
        root = top(item)
        return root.family_id or root.run

    for item in models:  # the family with the newest file first
        families.setdefault(family_of(item), [])
    for item in models:  # within one, the topmost files in listing order
        if _row_key(item) not in parent_of:
            emit(item, family_of(item))
    for item in models:  # a record naming its own descendant: from its topmost file
        if _row_key(item) not in shown:
            emit(top(item), family_of(item))

    rows = [row for family in families.values() for row in family]
    if task is not None or learning_stage is not None:
        by_key = {_row_key(row.item): row for row in rows}
        keep = {key for key, row in by_key.items()
                if record_matches(row.item, task, learning_stage)}
        needed = set(keep)
        for key in keep:
            parent = by_key[key].parent
            while parent is not None and parent not in needed:
                needed.add(parent)
                parent = by_key[parent].parent
        return tuple(replace(row, context=_row_key(row.item) not in keep)
                     for row in rows if _row_key(row.item) in needed)
    return tuple(rows) + tuple(
        FamilyRow(item, "refused") for item in items if item.record != "model")


def list_family(
    workspace: Any, *, task: Optional[str] = None, learning_stage: Optional[str] = None,
    listing: Optional[Listing] = None, environ: Optional[Mapping[str, str]] = None,
) -> Listing:
    """A listed workspace's checkpoints as families (`family_rows`), from one
    listing (`list_checkpoints`). A parent outside the workspace is looked for
    in the other listed workspaces only, by the run its child records, and
    matched by its SHA-256 (provenance §9.3, "Parents in another workspace"):
    only that run of each is read, and no other root is searched. Then in the
    generations the workspace's package imports recorded
    (`package_format.read_import_records`, read once per view: bounded,
    strict, one it cannot read skipped; `recorded_generations`), so a run a
    package did not carry, or one it carried and deleted here since, is drawn
    grey (``recorded``, I.4) and is never an item.

    `listing` is that workspace's unfiltered `list_checkpoints` listing when
    the caller already holds it: the tree is drawn from it and nothing is
    listed again, so a page's list and its tree come from one read (README
    §1)."""
    try:
        _check_record_filter(task, learning_stage)
    except ValueError as exc:
        return Listing((), str(exc))
    if listing is None:
        listing = list_checkpoints(workspace, environ=environ)
    if not listing.available or not listing.items:
        return listing
    from src.kg.package_format import read_import_records

    home = listing.items[0].workspace
    try:
        records = read_import_records(_find_workspace(home, environ)[1])
    except ServerListRefused:
        records = []
    return Listing(family_rows(listing.items, lookup=parent_lookup(home, environ),
                               task=task, learning_stage=learning_stage,
                               recorded=recorded_generations(records)))


def parent_lookup(home: Optional[str], environ: Optional[Mapping[str, str]]) -> ParentLookup:
    """`ParentLookup` over the listed workspaces other than `home` (every
    listed one when None), by name: each one's run of the recorded name, read
    through the one reader within that workspace; nothing else is opened.
    The family view's (`list_family`), and the package import's preview's,
    which asks it of each generation a package's lineage names
    (`packages.preview_import`'s ``lineage_grey``)."""
    from src.utils.checkpoint_paths import read_run_checkpoints

    listed: Dict[str, Path] = {}

    def lookup(run: str, sha256: str) -> Tuple[str, Optional[str]]:
        if not listed:  # one listing of the root per view
            try:
                listed.update(resolve_workspaces(environ=environ))
            except ServerListRefused:
                return "absent", None
        unread: Optional[str] = None
        changed: Optional[str] = None
        for name, path in sorted(listed.items()):
            if name == home:
                continue
            try:
                entries = read_run_checkpoints(path, within=path, run=run)
            except OSError:
                continue
            if any(e.sha256 == sha256 and e.problem is None for e in entries):
                return "found", name
            if any(e.sha256 is None or e.problem is not None for e in entries):
                unread = unread or name
            elif entries:
                changed = changed or name
        if unread is not None:
            return "unread", unread
        return ("changed", changed) if changed is not None else ("absent", None)

    return lookup


def resolve_checkpoint(
    workspace: Any, architecture: Any, run: Any, filename: Any, *,
    environ: Optional[Mapping[str, str]] = None,
) -> Path:
    """The path of the checkpoint the server lists as `run`/`filename` of
    the directory `architecture` under the workspace's ``runs/`` (any name
    the listing shows), found in the listing again; reads no file.

    The caller's reader compares the bytes it reads with the digest it was
    shown (a measurement's `--expect-checkpoint-sha256`, a load's
    `expected_checkpoint_sha256`, a continuation's parent, the Diagnosis card's
    served digest), on that read, before the bytes are parsed
    (`read_checkpoint(expected_sha256=)`).

    Raises:
        ServerListRefused: the workspace or the checkpoint is not listed, or the
            file resolves outside the workspace.
    """
    from src.utils.checkpoint_paths import checkpoint_not_read, list_run_checkpoints

    name, path = _find_workspace(workspace, environ)
    # An empty name would list every directory; a request names one.
    if not (isinstance(architecture, str) and architecture.strip()):
        raise ServerListRefused(f"{_echo(architecture)} is not an architecture")
    # The directory under runs/ the listing names, matched by name (never
    # joined): a name no directory has lists nothing, and is refused below.
    conv_type = architecture
    try:
        listed = list_run_checkpoints(path, conv_type)
    except OSError as exc:  # a runs directory this account may not enter
        raise ServerListRefused(
            f"the runs of the workspace {name!r} cannot be listed "
            f"({type(exc).__name__}: {exc.strerror or exc})") from None
    for run_dir, checkpoint in listed:
        if run_dir.name == run and checkpoint.name == filename:
            # The run layout's one boundary, as the listing refused it.
            problem = checkpoint_not_read(run_dir, checkpoint, path)
            if problem is not None:
                raise ServerListRefused(f"in the workspace {name!r}, {problem}")
            return checkpoint
    raise ServerListRefused(
        f"no checkpoint {_echo(filename)} in run {_echo(run)} of {_echo(conv_type)} is listed in "
        f"the workspace {name!r}")


def locate_checkpoint(
    workspace: Any, typed: Any, *, environ: Optional[Mapping[str, str]] = None,
) -> Tuple[str, str, str]:
    """``(architecture, run, filename)`` of the checkpoint the server lists in
    `workspace` whose file is the one the operator `typed` (a path, relative to
    this process's directory or absolute, compared after resolving both): a
    typed path only *locates* a listed item, which `resolve_checkpoint` then
    finds again by those names (`PLAN_TEST_RESULTS.md` D8, 2026-10-19). Reads
    no file: the listing and the paths' resolution only.

    Raises:
        ServerListRefused: the workspace is not listed, or no checkpoint it
            lists is that file (an unlisted file is never opened). The reason
            does not repeat the typed path.
    """
    from src.utils.checkpoint_paths import (
        checkpoint_not_read,
        list_run_checkpoints,
        run_architecture,
    )

    name, path = _find_workspace(workspace, environ)
    text = typed.strip() if isinstance(typed, str) else ""
    if not text:
        raise ServerListRefused("no checkpoint path was typed")
    try:
        wanted = Path(text).resolve()
        listed = list_run_checkpoints(path)
    except (OSError, RuntimeError, ValueError) as exc:  # RuntimeError: a link loop before 3.13
        raise ServerListRefused(
            f"the typed path or the runs of the workspace {name!r} cannot be resolved "
            f"({type(exc).__name__})") from None
    for run_dir, checkpoint in listed:
        # Outside the run layout's one boundary, or not resolvable: not a
        # file the list offers.
        if checkpoint_not_read(run_dir, checkpoint, path) is not None:
            continue
        try:
            found = checkpoint.resolve()
        except (OSError, RuntimeError):  # changed since: a link loop before 3.13
            continue
        if found == wanted:
            return run_architecture(run_dir), run_dir.name, checkpoint.name
    raise ServerListRefused(
        f"the typed path is not a checkpoint the server lists in the workspace {name!r}: a "
        "typed path only locates one of the run bar's workspace's listed checkpoints")


# ---------------------------------------------------------------------------
# Cohort versions and their reports
# ---------------------------------------------------------------------------
def _report_items(
    version: Any, report_state: Optional[ReportStateReader], *,
    store: Optional[Any] = None, operator: bool = False,
) -> Tuple[Tuple[ReportItem, ...], Optional[str]]:
    """The version's runs, newest first. Given `report_state`, each with what
    it kept, whether its report is registered, and its group's description and
    where it was measured, for those bytes (`run_contest`, `measured_where`),
    from one scan of the store (`store`, a `record_states.read_report_store`,
    made here when not given)."""
    from src.api.services.record_states import measured_where, read_report_store, run_contest
    from src.evaluation.cohort_registry import RegistryRefused, list_report_runs

    try:
        runs = list_report_runs(version)
    except RegistryRefused as exc:
        return (), str(exc)
    if report_state is not None and store is None:
        store = read_report_store(version)
    items = []
    for run in runs:
        if run.problem is not None:
            items.append(ReportItem(run.run_id, None, run.problem))
        elif report_state is None:
            items.append(ReportItem(run.run_id, None, (
                "kept and registered are not read here: no report-state reader was given")))
        else:
            try:
                state = dict(report_state(run.directory))
            except Exception:  # noqa: BLE001 — one unreadable run must not hide the rest
                # Its text in the log only (the WebUI skill's §9b): the problem is shown.
                logger.exception("The report state of run %s could not be read", run.run_id)
                items.append(ReportItem(run.run_id, None, (
                    f"its state could not be read ({UNEXPECTED_IN_LOG})")))
                continue
            contest = run_contest(store, run.run_id, state, operator=operator)
            items.append(ReportItem(
                run.run_id, state, None, contest,
                None if contest is None
                else measured_where(store, run.run_id, state.get("report_sha256"))))
    return tuple(items), None


def kept_contents_item(version: Any) -> Dict[str, Any]:
    """A read version's kept files against its record
    (`cohort_registry.kept_contents`, remembered by each file's state) as
    plain data: ``state``, ``checked_at`` and ``files`` (each its ``file``,
    ``state`` and ``reason``, never a path)."""
    from src.evaluation.cohort_registry import kept_contents

    checked = kept_contents(version)
    return {"state": checked.state, "checked_at": checked.checked_at,
            "files": [{"file": f.reference.file, "state": f.state, "reason": f.reason}
                      for f in checked.files]}


def _version_item(listed: Any, report_state: Optional[ReportStateReader], *,
                  store: Optional[Any] = None, operator: bool = False,
                  contents: bool = False) -> CohortVersionItem:
    if listed.version is None:
        return CohortVersionItem(listed.label, None, None, None, None, None, None, None,
                                 None, listed.problem)
    manifest = listed.version.manifest
    source = _as_dict(manifest.get("source")) or {}
    imported = _as_dict(manifest.get("imported")) or {}
    role = manifest.get("role")
    reports, reports_problem = _report_items(listed.version, report_state, store=store,
                                             operator=operator)
    return CohortVersionItem(
        label=listed.label,
        manifest_sha256=listed.version.identity.sha256,
        role=role,
        source_format=source.get("format"),
        source_sha256=source.get("sha256"),
        counts=_as_dict(manifest.get("counts")),
        graph=_as_dict(manifest.get("graph")),
        dataset_record=_as_dict(manifest.get("dataset_record")),
        imported_at=imported.get("at"),
        problem=None,
        reports=reports,
        reports_problem=reports_problem,
        kind=listed.version.kind,
        count_units=_as_dict(manifest.get("count_units")),
        contents=kept_contents_item(listed.version) if contents else None,
    )


def stored_report_state(run_directory: Path) -> Dict[str, Any]:
    """Whether the report in this run directory of a report store is kept and
    whether it is registered, as the registration's one helper reads them
    (`src.evaluation.registration.report_state`): kept from the store,
    registered from the ledger beside the checkpoint the report records it
    measured, since a list knows no checkpoint file. So ``registered`` is
    ``registered`` when that ledger names this run with this report,
    ``not_registered`` only when it names this run with other bytes (the
    report was replaced after it was registered:
    ``replaced_after_registration``), and otherwise ``cannot_be_checked``: a
    registration filed beside another copy of the same weights is not looked
    for, and the reason says which ledger was. JSON-ready: ``kept`` and
    ``registered`` (one of the registration's states each), their reasons,
    the report's digest, the ledger record's sequence and, when no record names
    this run, the records merged before each run had its own record that hold
    its bytes (``historical_overlap``, a possible overlap). No field is a server
    path (a reason may name one, for the operator)."""
    from src.evaluation.cohort_registry import REPORT_FILE
    from src.evaluation.registration import report_state

    state = report_state(Path(run_directory) / REPORT_FILE)
    return {"kept": state.kept, "why_kept": state.why_kept,
            "registered": state.registered, "why_registered": state.why_registered,
            "report_sha256": state.report_sha256, "sequence": state.sequence,
            "historical_overlap": list(state.historical_overlap),
            "replaced_after_registration": state.replaced_after_registration}


def list_cohort_versions(
    *, environ: Optional[Mapping[str, str]] = None,
    report_state: Optional[ReportStateReader] = None,
    contents: bool = False,
) -> Listing:
    """Every cohort version in `SHEPHERD_REGISTRY`, by label, with its
    manifest's digest, role, aggregates, and its report store's runs.

    `contents` also checks each read version's kept files against its record
    (`CohortVersionItem.contents`, `kept_contents_item`): the WebUI pages ask
    for it, so a version whose files changed after its import is never shown
    as bound; the open route does not, and hashes no file.

    `report_state`, given a run directory, says what that run kept and whether
    its report is registered: the registration's one helper
    (`stored_report_state`, which the API route passes). With it, each run
    also carries its group's description, without the problems' words (one scan
    of each version's store). Without it, each run is listed with no state and
    says so, and no store is scanned.

    No registry configured, or one refused: no item, and why.
    """
    from src.evaluation.cohort_registry import RegistryRefused, list_versions

    setting = server_settings.cohort_registry(environ)
    if not setting.available:
        return Listing((), setting.problem)
    try:
        listed = list_versions(setting.value)
    except RegistryRefused as exc:
        return Listing((), str(exc))
    return Listing(tuple(_version_item(entry, report_state, contents=contents)
                         for entry in listed))


def _registry_root(environ: Optional[Mapping[str, str]]) -> Path:
    setting = server_settings.cohort_registry(environ)
    if not setting.available:
        raise ServerListRefused(setting.problem)
    return setting.value


def resolve_cohort_version(label: Any, *, environ: Optional[Mapping[str, str]] = None) -> Any:
    """The cohort version the registry holds as `label`, read by the registry's
    one reader (`resolve_version`: one read of its ``cohort.json``, checked,
    its directory resolved inside the registry). The label is checked by the
    registry's label rule first, so a request's text never becomes a path.

    Raises:
        ServerListRefused: no registry configured or it is refused, a label the
            rule refuses, or a version that cannot be read (an interrupted
            import, a manifest this revision does not read).
    """
    from src.evaluation.cohort_registry import (
        CohortVersionRefused,
        RegistryRefused,
        resolve_version,
        validate_label,
    )

    root = _registry_root(environ)
    try:
        return resolve_version(root, validate_label(label))
    except (RegistryRefused, CohortVersionRefused) as exc:
        raise ServerListRefused(str(exc)) from None
    except OSError as exc:
        raise ServerListRefused(
            f"the cohort version {_echo(label)} cannot be read "
            f"({type(exc).__name__}: {exc.strerror or exc})") from None


def cohort_version_item(
    label: Any, *, environ: Optional[Mapping[str, str]] = None,
    report_state: Optional[ReportStateReader] = None,
) -> CohortVersionItem:
    """One cohort version as `list_cohort_versions` lists it, with its report
    store's runs and, given `report_state`, what each kept, whether its report
    is registered and its group's description: for a page that shows one
    version's reports without reading every other version's.

    Raises:
        ServerListRefused: as `resolve_cohort_version`.
    """
    return version_item(resolve_cohort_version(label, environ=environ),
                        report_state=report_state)


def version_item(version: Any, *, report_state: Optional[ReportStateReader] = None,
                 store: Optional[Any] = None, operator: bool = False) -> CohortVersionItem:
    """A cohort version already read (`resolve_cohort_version`), listed as
    `list_cohort_versions` lists it. `store` is that version's one scan
    (`record_states.read_report_store`), for a caller that shows the scan's
    records too, so the store is scanned once; made here when not given. `operator` keeps the
    problems' words in each run's group description, for an operator's page (the Test
    page); the open route's listing leaves them out."""
    from src.evaluation.cohort_registry import ListedVersion

    return _version_item(ListedVersion(version.manifest.get("label"), version, None),
                         report_state, store=store, operator=operator)


def resolve_report(label: Any, run_id: Any, *,
                   environ: Optional[Mapping[str, str]] = None) -> Path:
    """The ``report.json`` path of the run the version's report store lists as
    `run_id`, found among its listed run directories (`list_report_runs`: each
    resolved inside ``reports/``), never by joining a request's text onto a
    path. Reads no file: whether a report is there, and what it says, is the
    reader's to find (the registration reads it once).

    Raises:
        ServerListRefused: the version is not readable, its report store cannot
            be listed, or no run of that name is listed (or it is listed with
            a problem).
    """
    from src.evaluation.cohort_registry import REPORT_FILE, RegistryRefused, list_report_runs

    version = resolve_cohort_version(label, environ=environ)
    try:
        runs = list_report_runs(version)
    except RegistryRefused as exc:
        raise ServerListRefused(str(exc)) from None
    for run in runs:
        if run.run_id == run_id:
            if run.problem is not None or run.directory is None:
                raise ServerListRefused(run.problem or f"{run.run_id} is not a run directory")
            return run.directory / REPORT_FILE
    raise ServerListRefused(
        f"no run {_echo(run_id)} is listed in the report store of the cohort version "
        f"{version.manifest.get('label')!r}")


# ---------------------------------------------------------------------------
# Import sources: the intake directory (D7)
# ---------------------------------------------------------------------------
def _intake_directory(environ: Optional[Mapping[str, str]]) -> Path:
    setting = server_settings.intake_directory(environ)
    if not setting.available:
        raise ServerListRefused(setting.problem)
    return setting.value


def _intake_suffixes(kind: Any) -> Tuple[str, ...]:
    suffixes = INTAKE_SUFFIXES.get(kind) if isinstance(kind, str) else None
    if suffixes is None:
        raise ServerListRefused(f"{_echo(kind)} is not a kind of import file "
                                f"({', '.join(INTAKE_SUFFIXES)})")
    return suffixes


def _intake_entries(directory: Path, kind: str = CASES) -> List[Path]:
    """The intake directory's entries of `kind` (`INTAKE_SUFFIXES`), by name;
    hidden ones (an editor's or a copy tool's, named with a leading dot) are
    left out."""
    suffixes = _intake_suffixes(kind)
    try:
        entries = [p for p in directory.iterdir()
                   if not p.name.startswith(".") and p.name.lower().endswith(suffixes)]
    except OSError as exc:
        raise ServerListRefused(
            f"the intake directory {directory} cannot be listed "
            f"({type(exc).__name__}: {exc.strerror or exc})") from None
    return sorted(entries, key=lambda p: p.name)


def _intake_item(directory: Path, entry: Path) -> IntakeFileItem:
    """One entry, checked: its name must be text, and it must resolve inside
    the intake directory (a link that leaves it is not offered) and be a
    regular file there. Its size and modification time come from that check's
    `stat`; nothing is read. **A name that is not text** (a byte that is not
    UTF-8, which the file system lists as a lone surrogate no answer can
    encode: one such file made the whole Sources view's answer fail, review
    fix DS-R1, 2026-12-01) is not offered, shown with backslash escapes
    (`checkpoint_paths.shown_path`, BACKLOG 66's rule), and no request can
    name it."""
    from datetime import UTC, datetime

    from src.utils.checkpoint_paths import shown_path, text_problem

    name = entry.name
    if text_problem(name) is not None:
        shown = shown_path(name)
        return IntakeFileItem(shown, None, None,
                              f"{shown} is not offered: its name is not valid text, shown here "
                              "with backslash escapes; rename it to offer it")
    try:
        resolved = entry.resolve()
    except (OSError, RuntimeError) as exc:  # a link loop: RuntimeError before 3.13
        return IntakeFileItem(name, None, None,
                              f"{name} cannot be resolved ({type(exc).__name__}), so it is "
                              "not offered")
    if not _inside(resolved, directory):
        return IntakeFileItem(name, None, None,
                              f"{name} resolves to {resolved}, outside the intake directory "
                              f"{directory}, so it is not offered")
    try:
        if not resolved.is_file():
            return IntakeFileItem(name, None, None, f"{name} is not a file, so it is not offered")
        info = resolved.stat()
    except OSError as exc:
        return IntakeFileItem(name, None, None,
                              f"{name} cannot be checked ({type(exc).__name__}: "
                              f"{exc.strerror or exc}), so it is not offered")
    modified = datetime.fromtimestamp(info.st_mtime, tz=UTC)
    return IntakeFileItem(name, info.st_size, modified.strftime("%Y-%m-%dT%H:%M:%SZ"), None)


def list_intake_files(*, environ: Optional[Mapping[str, str]] = None,
                      kind: str = CASES) -> Listing:
    """The import sources the operator placed in `SHEPHERD_INTAKE_DIR`: its
    files of `kind` (`INTAKE_SUFFIXES`; case files, ``*.json``, by default), by
    name, each with its size and modification time, or why it is not offered
    (`IntakeFileItem`). Reads no file's content.

    No intake directory configured, one that cannot be listed, or a kind that
    is not one: no item, and why.
    """
    try:
        directory = _intake_directory(environ)
        entries = _intake_entries(directory, kind)
    except ServerListRefused as exc:
        return Listing((), str(exc))
    return Listing(tuple(_intake_item(directory, entry) for entry in entries))


def resolve_intake_file(name: Any, *, environ: Optional[Mapping[str, str]] = None,
                        kind: str = CASES) -> Path:
    """The path of the import source of `kind` the server lists as `name`,
    found in the intake directory's listing of that kind again and checked
    again (inside the directory, a regular file); any other name, a path, or
    a link that leaves the directory is refused. Returns the listed entry
    (``<intake>/<name>``), so the version manifest records the name the
    operator chose. Reads nothing; the check is not atomic with the importer's
    read (one writer: the operator's machine).

    Raises:
        ServerListRefused: no intake directory, a kind that is not one, or
            `name` is not an offered source of that kind.
    """
    directory = _intake_directory(environ)
    for entry in _intake_entries(directory, kind):
        if entry.name == name:
            item = _intake_item(directory, entry)
            if item.problem is not None:
                raise ServerListRefused(item.problem)
            return entry
    raise ServerListRefused(
        f"{_echo(name)} is not an import source the server lists in the intake directory "
        f"{directory}")


# ---------------------------------------------------------------------------
# Source files: the source store under the source files folder (Datasets)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SourceItem:
    """One stored source file: its role and content digest (what a request
    names), its size and store file name, the version it declares (from its
    newest receipt; None: none declared, or no receipt), whether a build may
    use it (`buildable`), its receipts as plain data (oldest first; none: of
    unknown origin, for Check to adopt), and why it is not usable
    (`problem`). **A read the system refused** while it was read (its receipt's
    read, its digest folder's listing or check, its file's check) leaves its class
    in `refused` (`system_refusals.CLASSES`; `StoredSource.refused`), None when
    none was, so a reader tells a file it cannot read now from one not kept (N3
    fix round 3, 2026-12-20), and each distinct next step of those reads in `steps`
    (`StoredSource.steps`), which `problem` says after its facts, for a reader that
    says the steps apart (N3 fix round 7, 2026-12-21). The WebUI's readers only: no
    route sends this list."""

    role: str
    sha256: str
    size_bytes: Optional[int]
    filename: Optional[str]
    declared_version: Optional[str]
    buildable: bool
    receipts: Tuple[Dict[str, Any], ...]
    problem: Optional[str]
    refused: str | None = None
    steps: tuple[str, ...] = ()


def _sources_directory(environ: Optional[Mapping[str, str]]) -> Path:
    setting = server_settings.sources_directory(environ)
    if not setting.available:
        raise ServerListRefused(setting.problem)
    return setting.value


def list_sources(environ: Optional[Mapping[str, str]] = None) -> Listing:
    """The source files kept in the source files folder, by role and digest
    (`SourceItem`), from the store's one lister (`source_store.list_store`:
    stats and receipts, nothing hashed). No folder set, or one that cannot be
    listed: no item, and why; a listing the system refused by its class and next
    step, never its text, the exception logged here (N3, BACKLOG 122). **A role's
    folder the system refused** (the store's entry of that role with no digest) is
    no item: it is named with why in `Listing.unread`, and the other roles' files
    are listed (N3 fix round 1, F2, 2026-12-20; it had emptied the whole list)."""
    from src.kg import source_store

    try:
        root = _sources_directory(environ)
    except ServerListRefused as exc:
        return Listing((), str(exc))
    try:
        stored = source_store.list_store(root)
    except OSError as exc:
        said, step = system_refusals.refused_words(exc, system_refusals.LIST)
        logger.warning("The source files folder %s cannot be listed (%s).", root, said,
                       exc_info=exc)
        return Listing((), f"the source files folder cannot be listed ({said}); {step}")
    return Listing(tuple(
        SourceItem(role=entry.role, sha256=entry.sha256, size_bytes=entry.size_bytes,
                   filename=entry.filename, declared_version=entry.declared_version,
                   buildable=entry.buildable,
                   receipts=tuple(receipt.as_json() for receipt in entry.receipts),
                   problem=entry.problem, refused=entry.refused, steps=entry.steps)
        for entry in stored if entry.sha256),
        unread=tuple((entry.role, str(entry.problem), entry.steps)
                     for entry in stored if not entry.sha256))


def resolve_source(role: Any, sha256: Any, environ: Optional[Mapping[str, str]] = None, *,
                   root: Path | None = None) -> Path:
    """The path of the stored `role` file with digest `sha256` in the source
    files folder, for a build (`resolve_source_entry`'s file). Hashes nothing:
    the build compares the bytes it parses with `sha256`.

    Raises:
        ServerListRefused: no folder set, or no usable file of that role and
            digest (why).
    """
    return resolve_source_entry(role, sha256, root=root, environ=environ).path


def resolve_source_entry(role: Any, sha256: Any, *, root: Path | None = None,
                         environ: Mapping[str, str] | None = None) -> Any:
    """**The one resolution of a stored file** (KG K01, BACKLOG 123, 2026-12-20;
    the K01-K03 design, D1.2): the stored `role` file with digest `sha256`, as
    the store read it (`source_store.resolve_entry`: one regular file in its
    digest directory, with a receipt saying it was checked as buildable; its
    receipts with it), in `root` when given (the folder a caller resolved once:
    the service's one reading, a command's ``--sources-dir``), which reads no
    setting, else in the source files folder in effect. The Datasets build, the
    build command and the deployment probe resolve through it. Hashes nothing.

    Raises:
        ServerListRefused: no folder given or set, or no usable file of that
            role and digest (why), with the store's next steps (`steps`).
    """
    from src.kg import source_store

    folder = Path(root) if root is not None else _sources_directory(environ)
    try:
        return source_store.resolve_entry(folder, role, sha256)
    except source_store.SourceRefused as exc:
        raise ServerListRefused(str(exc), steps=exc.steps) from None


@dataclass(frozen=True)
class ReleaseNow:
    """**A stored file's release read now** (`source_release_now`; KG K01 commit 6, BACKLOG
    123, 2026-12-21; the K01-K03 design, D1.12): `release` and `basis` as
    `kg_sources.release_now` gives them (the release and ``read_now``; None and
    ``unreadable`` or ``none``), never written anywhere. **A read the system refused**:
    None and ``not_readable``, its class (`refused`, `system_refusals.CLASSES`) and what a
    page says of it, the class in our words (`said`) and its next step (`step`), never the
    exception's text."""

    release: str | None
    basis: str
    refused: str | None = None
    said: str | None = None
    step: str | None = None


def source_release_now(role: Any, sha256: Any, *,
                       environ: Mapping[str, str] | None = None) -> ReleaseNow:
    """**The release of a stored file whose receipts record none, read now** (KG K01 commit
    6, BACKLOG 123, 2026-12-21; the K01-K03 design, D1.9, D1.12): the file resolved as a
    build resolves it (`resolve_source_entry`), then `kg_sources.release_now`: HPO and MONDO
    from the newest receipt's declared version, no file read; phenotype.hpoa from **one
    bounded head read** of the stored file (its first 64 lines of its first 64 KiB,
    `hpo_annotations.head_lines_of`: its ``#hpo-version:``), the declarations as written;
    the gene file declares nothing. Only the build form's HPO trio reads it (D1.12: never
    the Sources listing, which reads no file); nothing is written. A read the system
    refuses is said by its class (`ReleaseNow`), the exception logged here once.

    Raises:
        ServerListRefused: no folder set, or no usable file of that role and digest
            (`resolve_source_entry`'s words and steps).
    """
    from src.config.kg_sources import release_now
    from src.data_sources.hpo_annotations import head_lines_of

    entry = resolve_source_entry(role, sha256, environ=environ)
    if role != "phenotype_hpoa":
        release, basis = release_now(str(role), declared_version=entry.declared_version)
        return ReleaseNow(release, basis)
    try:
        lines = head_lines_of(entry.path)
    except OSError as exc:
        said, step = system_refusals.refused_words(exc, system_refusals.READ)
        logger.warning("The %s file %s cannot be read for its release (%s).", role, entry.path,
                       said, exc_info=exc)
        return ReleaseNow(None, "not_readable", refused=system_refusals.cause_class(exc),
                          said=said, step=step)
    release, basis = release_now("phenotype_hpoa", head_lines=lines)
    return ReleaseNow(release, basis)


# ---------------------------------------------------------------------------
# Packages: the transfer folder (docs/working/packages/SPEC.md §C.1)
# ---------------------------------------------------------------------------
#: The most packages the transfer folder's list judges, by name: each is
#: judged by its record (up to 1 MB) and the stats of its files (BACKLOG 88).
MAX_PACKAGES = 50
#: How many of the folders in the transfer folder that are not packages the
#: list names (`Listing.not_packages`); the rest are counted (`skipped`).
MAX_NOT_PACKAGES = 5
#: The most entries a package folder's size is measured over
#: (`_folder_bytes`); past it, its size is not said.
_FOLDER_ENTRIES_MAX = 10_000


@dataclass(frozen=True)
class PackageItem:
    """One package in the transfer folder, judged by its record and stats
    only (`package_format.scan_package`; §C.1): its folder `name` (what a
    request names), `state` (``complete``, ``incomplete``, ``unreadable`` or
    ``newer``, `package_format.STATES`) and `problem` (A.4's words for
    ``unreadable`` and ``newer``, said after "Not readable: "). From its
    record, when it was read: what it holds (`contents`), when it was made
    (`created_at`), the bytes of its files (`size_bytes`), the record's
    digest (`manifest_sha256`, which a preview and a job bind to), the
    workspace's name and dataset fingerprint, how many runs it carries
    (`runs`; each a model with its saved files), how many checkpoint files
    those hold (`models`), how many source files (`sources`), the listed
    files not there or shorter than listed (`missing`), how many files it
    lists (`files`), how many test results it carries (`results`, its kept
    reports: the Holds column's "test results", I.6.3; 0 when none or the
    record was not read) and the code that wrote it (`revision`, the
    exporting server's commit, and `dirty`, whether it had local changes;
    None when not recorded: E.2 I4's "Exported by"; reviews Q5-RB-1 and
    Q5-RB-2). Every value from the record is a claim, for display.
    For a ``newer`` or ``unreadable`` package whose record was not read as
    one (no record values), `size_bytes` is its folder's bytes on the drive,
    measured from the stats of its files (`_folder_bytes`, no file opened:
    the record is not read again), None when they cannot be told; a link
    entry and a name that is not text are never measured."""

    name: str
    state: str
    problem: Optional[str]
    contents: Optional[str]
    created_at: Optional[str]
    size_bytes: Optional[int]
    manifest_sha256: Optional[str]
    workspace_name: Optional[str]
    fingerprint: Optional[str]
    runs: int
    models: int
    sources: int
    missing: Tuple[str, ...]
    files: Optional[int] = None
    results: int = 0
    revision: Optional[str] = None
    dirty: Optional[bool] = None


#: Why an entry is not read as a package (C.1 and A.4's words, said after "Not readable: ").
PACKAGE_IS_LINK = "it is a link"
PACKAGE_NAME_NOT_TEXT = "its folder name is not valid text"
PACKAGE_GONE = "its record is not there now"
PACKAGE_NOT_READ = "it could not be read from the drive"


def _transfer_directory(environ: Optional[Mapping[str, str]]) -> Path:
    setting = server_settings.transfer_directory(environ)
    if not setting.available:
        raise ServerListRefused(setting.problem)
    return Path(setting.value)


def _package_entries(directory: Path) -> Tuple[List[Path], List[Path], int]:
    """The transfer folder's entries a list considers (§C.1), by name: every
    visible entry that is a link (listed, never opened) or a folder holding
    a package record, at most `MAX_PACKAGES` of them; with the visible
    folders that hold no record (skipped, not packages), and how many
    packages are past the cap. Dot entries (an export's ``.incoming``) and
    files are never considered. Stats only.

    Raises:
        ServerListRefused: the folder cannot be listed.
    """
    import stat

    from src.kg.package_format import MANIFEST_NAME

    try:
        entries = sorted((Path(entry.path) for entry in os.scandir(directory)
                          if not entry.name.startswith(".")), key=lambda p: p.name)
    except OSError as exc:
        raise ServerListRefused(
            f"the transfer folder {directory} cannot be listed "
            f"({type(exc).__name__}: {exc.strerror or exc})") from None
    considered: List[Path] = []
    skipped: List[Path] = []
    more = 0
    for entry in entries:
        try:
            mode = os.lstat(entry).st_mode
        except OSError:
            continue
        if not stat.S_ISLNK(mode):
            if not stat.S_ISDIR(mode):
                continue
            if not os.path.lexists(entry / MANIFEST_NAME):
                skipped.append(entry)
                continue
        if len(considered) < MAX_PACKAGES:
            considered.append(entry)
        else:
            more += 1
    return considered, skipped, more


def _folder_bytes(folder: Path) -> Optional[int]:
    """The bytes of the regular files under `folder` on its drive, by their
    stats (`lstat`, never following a link, never opening a file), over at
    most `_FOLDER_ENTRIES_MAX` entries; None past them, or when a folder in
    it cannot be listed. For a package whose record was not read as one
    (`PackageItem.size_bytes`)."""
    import stat

    total, seen = 0, 0
    pending = [folder]
    while pending:
        try:
            with os.scandir(pending.pop()) as listing:
                for entry in listing:
                    seen += 1
                    if seen > _FOLDER_ENTRIES_MAX:
                        return None
                    info = entry.stat(follow_symlinks=False)
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(Path(entry.path))
                    elif stat.S_ISREG(info.st_mode):
                        total += info.st_size
        except OSError:
            return None
    return total


def judge_package(entry: Path) -> Tuple[PackageItem, Optional[Any]]:
    """**One entry of the transfer folder judged as a package** (§C.1), and
    its scan (`package_format.PackageScan`, None when it was not scanned): a
    link is ``unreadable``, "it is a link", and never opened; a folder name
    that is not text is ``unreadable``, shown with backslash escapes, and
    never read (no request can name it); any other is judged by
    `scan_package` alone, which hashes nothing but the record's own bytes. A
    record gone meanwhile or a drive that fails to read is ``unreadable``
    with why. The one judgement, for the list (`list_packages`) and the
    preview of one package (`src.api.services.packages.preview_import`)."""
    import stat

    from src.kg.package_format import scan_package
    from src.utils.checkpoint_paths import shown_path, text_problem

    entry = Path(entry)

    def unreadable(name: str, problem: Optional[str], state: str = "unreadable"
                   ) -> PackageItem:
        return PackageItem(name, state, problem, None, None, None, None, None, None, 0, 0, 0, ())

    if text_problem(entry.name) is not None:
        return unreadable(shown_path(entry.name), PACKAGE_NAME_NOT_TEXT), None
    try:
        if stat.S_ISLNK(os.lstat(entry).st_mode):
            return unreadable(entry.name, PACKAGE_IS_LINK), None
        scan = scan_package(entry)
    except FileNotFoundError:
        return unreadable(entry.name, PACKAGE_GONE), None
    except OSError:
        return unreadable(entry.name, PACKAGE_NOT_READ), None
    manifest = scan.manifest
    if manifest is None:
        return replace(unreadable(entry.name, scan.problem, scan.state),
                       size_bytes=_folder_bytes(entry)), scan
    return PackageItem(
        name=entry.name, state=scan.state, problem=scan.problem, contents=manifest.contents,
        created_at=manifest.created_at, size_bytes=manifest.size_bytes,
        manifest_sha256=manifest.sha256, workspace_name=manifest.workspace_name,
        fingerprint=manifest.fingerprint, runs=len(manifest.runs),
        models=sum(len(run.checkpoints) for run in manifest.runs),
        sources=len(manifest.sources),
        missing=tuple(sorted((*scan.missing, *scan.short))), files=len(manifest.members),
        results=len(manifest.results.reports) if manifest.results is not None else 0,
        revision=manifest.revision, dirty=manifest.dirty,
    ), scan


def list_packages(*, environ: Optional[Mapping[str, str]] = None) -> Listing:
    """**The packages in the transfer folder** (§C.1), by name, each judged
    by `judge_package` (its record and stats; nothing else is hashed), at
    most `MAX_PACKAGES`: a link entry is listed ``unreadable`` and never
    opened; a visible folder without a package record is not a package,
    skipped and counted (`Listing.skipped`), the first `MAX_NOT_PACKAGES` of
    them named (`Listing.not_packages`: a package may be inside one, so a
    page can say which folder to set instead); packages past the cap are
    counted (`Listing.more`), never judged; dot entries (an export's
    ``.incoming``) and files are never considered. Operator-only where a
    request is handled (D8): the UI lists packages for operators only.

    No transfer folder set, one not there now (its drive unplugged), or one
    that cannot be listed: no item, and why.
    """
    from src.utils.checkpoint_paths import shown_path

    try:
        directory = _transfer_directory(environ)
        entries, skipped, more = _package_entries(directory)
    except ServerListRefused as exc:
        return Listing((), str(exc))
    return Listing(tuple(judge_package(entry)[0] for entry in entries), skipped=len(skipped),
                   more=more, not_packages=tuple(shown_path(entry.name)
                                                 for entry in skipped[:MAX_NOT_PACKAGES]))


def resolve_package(name: Any, *, environ: Optional[Mapping[str, str]] = None) -> Path:
    """The folder of the package the server lists as `name` in the transfer
    folder, found by listing the folder again (`_package_entries`), never by
    joining a request's text onto a path: a path, ``..``, a dot name and a
    name not listed are refused, and so is a listed entry that is a link or
    whose name is not text. Returns the listed entry
    (``<transfer folder>/<name>``); its record is read by its caller, which
    binds to its digest.

    Raises:
        ServerListRefused: no usable transfer folder, or `name` is not a
            package the server lists there.
    """
    import stat

    from src.utils.checkpoint_paths import text_problem

    directory = _transfer_directory(environ)
    entries, _skipped, _more = _package_entries(directory)
    for entry in entries:
        if entry.name == name and isinstance(name, str):
            if text_problem(name) is not None:
                break
            try:
                if stat.S_ISLNK(os.lstat(entry).st_mode):
                    raise ServerListRefused(f"the package {name} is a link, so it is not read")
            except OSError:
                break
            return entry
    raise ServerListRefused(
        f"{_echo(name)} is not a package the server lists in the transfer folder")
