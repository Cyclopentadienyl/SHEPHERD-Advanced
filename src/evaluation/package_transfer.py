"""
Package export and import: the two data jobs that move a workspace and its models
==================================================================================
`docs/working/packages/SPEC.md` §B and §C (the package round, 2026-12-01). A
package is a plain folder in the transfer folder (`src.kg.package_format`);
these are the jobs that write one and read one, each the child of a data job
of the runner (``package_export``, ``package_import``;
`scripts/export_package.py`, `scripts/import_package.py`). They read no
settings: the service resolved every path once and passes it on the command
line.

**Export** (`export_package`), in four stages:

1. ``checking``: what goes out is checked by its consumers' own readers,
   and each reader's digest is kept: `verify_workspace` for the eight bound
   files, `read_gene_fixture` for the fixture, and, for each checkpoint of
   each run, `read_checkpoint(weights_only=True, within=<workspace>)`,
   `read_model_record`, its encoder kind against its layout directory and
   `verify_training_record` over the strict roles (`strict_roles`) against
   this workspace; the run's files must agree with one another
   (`_run_problem`). A source file is the one the workspace's dataset record
   names, resolved in the store (`source_store.resolve_entry`). A log and the
   build record have no reader here: their stat identity binds them.
   Everything the importer refuses is refused here, so it never travels.
2. ``copying``: each member streamed onto the drive by
   `package_format.copy_member` into ``<transfer>/.incoming/<job_id>``,
   hashed as it is written against the digest its reader returned (a
   checkpoint replaced since its read, a kept source damaged in place, is
   refused before the file is placed), with the drive bound by its device
   number before each member and its free space checked.
3. ``verifying``: the staging's directories synced (`file_modes.sync_tree`),
   then each file put on disk and dropped from the page cache
   (`file_modes.drop_cached`) and read back by digest (`_read_back`): a
   failing or counterfeit stick is caught here.
4. ``publishing``: the record written last (`encode_manifest`, which its
   reader reads back first), the staging scanned whole (`scan_package`), and
   the folder renamed into place without replacing anything
   (`file_modes.publish_directory`), SIGINT held from the last parent check
   on (`workspace_build.hold_cancel`, the build's own hold), so a cancel
   never lands between the rename and the stage ``published``.

**Import** (`import_package`), in order, each step on copies the server owns:

1. ``reading``: the drive's device, the record read and scanned
   (`scan_package`: no link, nothing that is not a file, every listed file at
   its size) and bound to the digest the preview showed; the import record
   this job may write encoded once, so a value it cannot hold refuses the
   import here (`_check_import_record`).
2. The source files a store does not keep yet, through the one acquisition
   (`src.kg.acquire`: copied with the role's limit, checked against the
   digest the record lists before any reader parses them, verified by the
   build's own reader, published with a receipt of this server's facts). A
   refused file is not kept, and the import goes on, as it does when the
   source files folder cannot be written (each file not kept, with why,
   by the acquisition's own refusal). *As built, this step
   runs once steps 3 and 4 have checked the workspace and the runs in their
   staging*, so a package refused there adds nothing at all; the publishes
   keep the spec's order (the source files, then the workspace and its
   runs).
3. ``workspace``: a new workspace is copied into
   ``<root>/.build-<job_id>`` and published whole by
   `workspace_build.write_and_publish`; every file is copied against its
   listed digest and then read by `read_split_manifest(expected_sha256)`,
   `verify_workspace` and `read_gene_fixture`. A workspace reused (the same
   dataset already here) is checked with `verify_workspace`, and a missing
   gene fixture is staged in ``<ws>/.incoming/<job_id>`` and checked there;
   one here is the package's only when its three digests are the package's
   (else it is neither written nor said to be here).
4. ``models``: each run's files are copied against their digests, every
   checkpoint read with `read_checkpoint(weights_only=True,
   expected_sha256=<the copy's digest>, within=<staging>)`, its record read
   and its training digests compared with the workspace's over the strict
   roles; logs are copied and never parsed. A run already here (the same
   names and digests) is skipped; another run of the same name refuses the
   whole import before anything is published.
5. ``publishing`` (a reused workspace): under the held SIGINT, the fixture
   and each run renamed into the workspace without replacing anything, then
   the import record, then the stage ``published``: one commit, with no
   parent check from its last one on (`_reused_workspace`); each item is
   said after it.

**Nothing in a package is trusted, nothing is re-serialised**: every member
is copied byte for byte against the digest its record lists, and only then
read by the reader that already checks it; the record's other values are
display words. No evaluation or patient-level file can be named: the
allow-list is `package_format`'s, and the import contract
``packages-carry-no-evaluation-data`` keeps this module from importing the
registry, the report stores, the ledger or registration (and, until it was
retired on 2026-12-02, the browser uploads).

**Refusals** are `TransferRefused`: its words are said after "Not
exported: " or "Not imported: " (§B.5, §C.3; the scripts print them so, and
a page's lead takes their first sentence), its `reason` one of
`REFUSAL_REASONS`, its `stage` where it stopped. A cancel (``SIGINT``) and an
orphaned job (`JobOrphaned`) are `BaseException`s that pass through after the
job's own staging is removed.

Module: src/evaluation/package_transfer.py
"""
from __future__ import annotations

import errno
import logging
import os
import posixpath
import shutil
import stat
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.config.kg_sources import SOURCE_ROLES
from src.evaluation.workspace_check import verify_workspace
from src.kg import source_store
from src.kg.acquire import NOT_RECEIVED, ROLE_WORDS, AcquireItem, acquire
from src.kg.artifacts import (
    GRAPH_ARTIFACTS,
    MANIFEST_FILENAME,
    WORKSPACE_BUILD_FILENAME,
    read_split_manifest,
    read_workspace_build,
)
from src.kg.package_format import (
    CONTENTS,
    IMPORT_RECORD_PREFIX,
    LOG_MAX_BYTES,
    MANIFEST_NAME,
    CheckpointEntry,
    Manifest,
    Member,
    PackageRefused,
    RunEntry,
    SourceEntry,
    copy_member,
    encode_import_record,
    encode_manifest,
    import_lineage,
    member_path_problem,
    package_name_problem,
    scan_package,
    workspace_paths,
)
from src.kg.source_store import MB, SourceRefused
from src.kg.task_fixture import (
    FIXTURE_DIR,
    FIXTURE_RECORD,
    TaskFixtureError,
    fixture_dir,
    read_gene_fixture,
)
from src.kg.workspace_build import MIN_FREE_BYTES, BuildRefused, hold_cancel, write_and_publish
from src.models.bundle.record import ModelRecordError, read_model_record
from src.utils.checkpoint_io import read_checkpoint
from src.utils.checkpoint_paths import (
    RUN_CHECKPOINTS_DIRNAME,
    RUN_LAYOUT_KEYS,
    RUN_LOGS_DIRNAME,
    RUNS_DIRNAME,
    normalize_run_layout_key,
    read_run_checkpoints,
    run_dir_outside,
)
from src.utils.file_modes import (
    drop_cached,
    fat_name_problem,
    publish_bytes,
    publish_directory,
    size_words,
    sync_tree,
)
from src.utils.fingerprint import (
    TrainingRecordMismatch,
    file_sha256,
    stat_identity,
    verify_training_record,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DRIVE_MARGIN", "EXPORT_STAGES", "IMPORT_STAGES", "NO_SOURCES_FOLDER", "REFUSAL_REASONS",
    "SOURCES_FOLDER_UNUSABLE", "ExportRequest", "ExportResult", "ImportRequest", "ImportResult",
    "TransferRefused", "export_package", "fixture_files", "import_package", "own_disk",
    "run_here", "strict_roles", "workspace_roles",
]

#: The free space an export keeps on a drive beyond the package (§D.3); on the
#: server's own disk it keeps `MIN_FREE_BYTES` (1 GB). The one definition: the
#: service's form reads it from here (`src.api.services.packages`).
DRIVE_MARGIN = 64 * MB
#: Why an import adds no source file, when no source files folder can take them
#: (an item's reason, and the service's preview of it, `packages.preview_import`).
NO_SOURCES_FOLDER = "no source files folder is set"
SOURCES_FOLDER_UNUSABLE = "the source files folder cannot be used"
#: An export's stages, in order, and an import's (the acquisition's own
#: ``receiving`` and ``checking`` come between ``reading`` and ``workspace``
#: when sources are added).
EXPORT_STAGES = ("checking", "copying", "verifying", "publishing")
IMPORT_STAGES = ("reading", "workspace", "models", "publishing")
#: Why a package job was refused (`TransferRefused.reason`).
REFUSAL_REASONS = (
    "usage",            # a request this job cannot act on
    "drive_gone",       # the drive was removed or replaced, or could not be read
    "not_writable",     # the transfer folder cannot be written
    "no_space",         # too little free space, or a disk that filled
    "too_large",        # a file larger than the drive holds in one file
    "read_back",        # the drive did not keep what was written
    "changed",          # a file changed while it was copied
    "kept_source",      # a kept source file is not the bytes its digest names
    "not_exportable",   # what was asked fails its consumers' checks
    "name_taken",       # a package or a workspace of that name appeared
    "unreadable",       # the package's record or files cannot be read as a package
    "newer",            # made by a newer version
    "incomplete",       # a listed file is missing or short
    "package_changed",  # the record is not the one the preview read
    "differs",          # a member's bytes are not the ones listed
    "workspace",        # the workspace fails its own checks
    "run",              # a run fails its checks
    "run_conflict",     # another run of the same name is here
)
#: The roles every model records, whatever its stage: the four graph roles and
#: the split manifest (`check_resume_parent`'s roles, train_model.py).
_GRAPH_ROLES = (*GRAPH_ARTIFACTS, "split_manifest")
#: The run's file a resume continues from by default: written after the best-k
#: files are pruned, so its best-k list names the files the run keeps
#: (`src.training.callbacks.ModelCheckpoint`).
_LAST = "last.pt"
#: Where the code that exports runs: its revision goes into the record.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_WORKSPACE = "workspace"
_SOURCES = "sources"
_SAID_MAX = 300


class TransferRefused(Exception):
    """A package export or import that will not go on: `words` for an
    operator, said after "Not exported: " or "Not imported: " (never a value
    read from a package); `reason`, one of `REFUSAL_REASONS`; `stage`, the
    stage it stopped in."""

    def __init__(self, words: str, *, reason: str, stage: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"{reason!r} is not a package refusal reason")
        super().__init__(words)
        self.words = words
        self.reason = reason
        self.stage = stage


def _said(exc: BaseException) -> str:
    """A reader's refusal as words in a sentence: its own text, on one line,
    cut at `_SAID_MAX` characters."""
    text = " ".join(str(exc).split()) or type(exc).__name__
    return text if len(text) <= _SAID_MAX else text[:_SAID_MAX - 1].rstrip() + "…"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stage(progress: Any, name: str, *, total: Optional[int] = None,
           unit: Optional[str] = None) -> None:
    if progress is not None:
        progress.stage(name, total=total, unit=unit)


# =============================================================================
# The roles a model is compared on
# =============================================================================
def strict_roles(checkpoint: Mapping[str, Any]) -> Tuple[str, ...]:
    """**The roles a checkpoint is compared on when it moves** (§C.3 step 4,
    decision 10): every role its ``training_input_digests`` records but its
    own lineage (``resume_checkpoint``), and the five every model needs (the
    four graph roles and ``split_manifest``), sorted. These are
    `check_resume_parent`'s roles, so a model imported is never one that
    Continue later refuses; a role the workspace does not hold (another
    split's, a fixture it lacks) is refused by name."""
    record = checkpoint.get("training_input_digests") if isinstance(checkpoint, Mapping) else None
    recorded = {str(role) for role in record} if isinstance(record, Mapping) else set()
    return tuple(sorted((recorded - {"resume_checkpoint"}) | set(_GRAPH_ROLES)))


def workspace_roles(bound: Mapping[str, str], digests: Mapping[str, str], fingerprint: str,
                    fixture: Optional[Any]) -> Dict[str, str]:
    """**The digests a workspace holds for each training role**, from its
    readers' results only: the four graph roles `verify_workspace` bound
    (`bound`), its split manifest (`fingerprint`), its two cohorts by the
    digests its reads returned (`digests`, by file name), and, given the gene
    fixture `read_gene_fixture` read (`fixture`), its record and two sample
    files. Nothing is hashed here."""
    current = {role: str(bound[role]) for role in GRAPH_ARTIFACTS if bound.get(role)}
    current["split_manifest"] = fingerprint
    for split in ("train", "val"):
        digest = digests.get(f"{split}_samples.json")
        if digest:
            current[f"{split}_samples"] = digest
    if fixture is not None:
        current["task_fixture"] = fixture.identity.sha256
        for split in ("train", "val"):
            current[f"task_{split}_samples"] = fixture.samples[split].identity.sha256
    return current


# =============================================================================
# One checkpoint's facts, and a run's agreement with itself
# =============================================================================
@dataclass(frozen=True)
class _Facts:
    """What a run's check needs from one checkpoint read, once its payload is
    let go: its entry (`CheckpointEntry`, the record's words) and each file
    its record names by a name relative to its own checkpoint directory, with
    the digest named and whether the run must hold it."""

    entry: CheckpointEntry
    named: Tuple[Tuple[str, Optional[str], bool], ...]


def _text(value: Any) -> Optional[str]:
    """A record's value as a package record holds it: text of at most 200
    characters, or None; anything else raises `ValueError`."""
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > 200:
        raise ValueError("its record holds a value a package record cannot hold")
    return value


def _facts(name: str, sha256: str, checkpoint: Mapping[str, Any], record: Any) -> _Facts:
    """`_Facts` of the checkpoint `name` read with digest `sha256`: its
    record's stage, task, operation, family and parent, and the files its
    callbacks name (each best-k file, and early stopping's best weights,
    `run_plan._locate_best_weights`' names). The best weights must be held
    (Continue reads them); a best-k file must be held when ``last.pt`` names
    it (written after pruning, its list is the run's kept files: an earlier
    best-k file may name one pruned since).

    Raises:
        ValueError: a value the record cannot carry.
    """
    parent = record.parent if isinstance(record.parent, Mapping) else {}
    parent_sha = parent.get("sha256")
    entry = CheckpointEntry(
        file=name, sha256=sha256, stage=_text(record.learning_stage), task=_text(record.task),
        operation=_text(record.operation), family_id=_text(record.family_id),
        parent_run=_text(parent.get("run")),
        parent_sha256=parent_sha if isinstance(parent_sha, str) and len(parent_sha) == 64
        and all(c in "0123456789abcdef" for c in parent_sha) else None)
    callbacks = checkpoint.get("callbacks")
    callbacks = callbacks if isinstance(callbacks, Mapping) else {}
    named: List[Tuple[str, Optional[str], bool]] = []
    kept = callbacks.get("model_checkpoint")
    for item in (kept.get("best_k") or []) if isinstance(kept, Mapping) else []:
        if isinstance(item, Mapping) and isinstance(item.get("file"), str):
            digest = item.get("sha256")
            named.append((item["file"], digest if isinstance(digest, str) else None, name == _LAST))
    source = callbacks.get("best_weights_source")
    if isinstance(source, Mapping) and source.get("kind") == "file" \
            and isinstance(source.get("file"), str):
        digest = source.get("sha256")
        named.append((source["file"], digest if isinstance(digest, str) else None, True))
    return _Facts(entry, tuple(named))


def _run_problem(layout: str, run: str, facts: Sequence[_Facts],
                 held: Mapping[str, str]) -> Optional[str]:
    """**Why a run's files do not agree with one another**, or None (§C.3
    step 4.4): its checkpoints share one family; a file a record names by a
    relative name inside a run the package carries is among the package's
    checkpoints with the digest named (a best-k file only when held or
    required, `_facts`); and a parent run the package carries holds the file
    each record names as its parent. `held` maps each package checkpoint's
    path to its digest; a name that leads outside the package's runs (a
    parent elsewhere, where the chain stopped) is not judged here."""
    families = {fact.entry.family_id for fact in facts}
    if len(families) > 1:
        return "its files belong to more than one family"
    base = f"{RUNS_DIRNAME}/{layout}/{run}/{RUN_CHECKPOINTS_DIRNAME}"
    carried = {tuple(path.split("/")[:3]) for path in held}
    for fact in facts:
        for named, digest, required in fact.named:
            if named.startswith("/") or "\\" in named:
                continue
            target = posixpath.normpath(posixpath.join(base, named))
            parts = target.split("/")
            if len(parts) != 5 or tuple(parts[:3]) not in carried \
                    or parts[3] != RUN_CHECKPOINTS_DIRNAME:
                continue
            here = held.get(target)
            if here is None and required:
                return f"{fact.entry.file} names {named}, which the run does not hold"
            if here is not None and digest is not None and here != digest:
                return f"{fact.entry.file} names {named} with another digest than the file's"
        parent, parent_sha = fact.entry.parent_run, fact.entry.parent_sha256
        if parent and parent_sha:
            theirs = {digest for path, digest in held.items()
                      if path.split("/")[2:3] == [parent]}
            if theirs and parent_sha not in theirs:
                return (f"{fact.entry.file} was continued from a file its parent run {parent} "
                        "does not hold")
    return None


def _read_model(path: Path, name: str, run: str, layout: str, within: Path,
                current: Mapping[str, str], compared_with: str, *,
                expected_sha256: Optional[str] = None) -> Tuple[str, _Facts]:
    """One checkpoint read once by the consumers' readers, its digest and
    `_Facts`: `read_checkpoint` with ``weights_only=True`` inside `within`
    (with `expected_sha256` compared before anything is unpickled),
    `read_model_record`, its encoder kind against its layout directory, and
    `verify_training_record` over `strict_roles` against `current`. Its
    payload is let go before this returns.

    Raises:
        ValueError: why the file cannot travel, as a clause after its run.
    """
    try:
        read = read_checkpoint(path, map_location="cpu", weights_only=True,
                               expected_sha256=expected_sha256, within=within)
    except Exception as exc:  # noqa: BLE001 - torch's refusals have no one type
        raise ValueError(f"holds {name}, which cannot be read as a checkpoint "
                         f"({_said(exc)})") from None
    checkpoint = read.checkpoint
    try:
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"holds {name}, which is not a checkpoint record")
        try:
            record = read_model_record(checkpoint)
        except ModelRecordError as exc:
            raise ValueError(f"holds {name}, whose record this version cannot read "
                             f"({_said(exc)})") from None
        try:
            kind = normalize_run_layout_key(record.model_spec.encoder.kind)
        except ValueError:
            kind = None
        if kind != layout:
            raise ValueError(f"holds {name}, whose model is not filed under its layout {layout}")
        try:
            verify_training_record(checkpoint, current, strict_roles(checkpoint),
                                   recorded_by=f"{run}/{name}", compared_with=compared_with)
        except TrainingRecordMismatch as exc:
            raise ValueError(f"holds {name}, which does not match {compared_with}: "
                             f"{_said(exc)}") from None
        try:
            facts = _facts(name, read.identity.sha256, checkpoint, record)
        except ValueError as exc:
            raise ValueError(f"holds {name}: {exc}") from None
    finally:
        del checkpoint, read
    return facts.entry.sha256, facts


# =============================================================================
# Export
# =============================================================================
@dataclass(frozen=True)
class ExportRequest:
    """What one export writes, resolved by the service once (§B.1): the
    transfer folder and its device number, the package's name and kind, the
    workspace (its folder, listed name and fingerprint), for a model package
    its runs (``(layout, run)``, the chosen model's and its ancestors') and
    the chosen file (``(layout, run, file, sha256)``), the source files
    folder and the digests of the source files to carry by role, and the
    job's id."""

    transfer_dir: Path
    device: int
    name: str
    contents: str
    workspace_dir: Path
    workspace_name: str
    fingerprint: str
    runs: Tuple[Tuple[str, str], ...]
    model: Optional[Tuple[str, str, str, str]]
    sources_dir: Optional[Path]
    sources: Mapping[str, str]
    job_id: str


@dataclass(frozen=True)
class ExportResult:
    """The package published: its folder, the bytes of its files, and whether
    the transfer folder is on the server's own disk (§D.2)."""

    path: Path
    size_bytes: int
    own_disk: bool


@dataclass(frozen=True)
class _Copy:
    """One member to write: its path in the package, the file it is read from
    inside `within`, its size, the digest its reader returned (None for a
    file no reader reads here: a log, the build record), the stat identity
    that binds such a file, and the words when it changed while copied."""

    path: str
    source: Path
    within: Path
    size: int
    sha256: Optional[str]
    identity: Optional[Tuple[int, ...]]
    changed: str


def _same_device(folder: Path, device: Optional[int]) -> bool:
    if device is None:
        return True
    try:
        return os.stat(folder).st_dev == device
    except OSError:
        return False


def own_disk(transfer: Path, workspaces_root: Optional[Path]) -> bool:
    """**Whether the transfer folder is on the server's own disk** (§D.2): on
    the device of ``/`` or of the workspaces root. The one rule: the export
    says it in its result, and the service's form, its import and Data
    locations say it from `src.api.services.packages.folder_facts`, which
    calls this. A folder that cannot be stat-ed is not said to be on it."""
    try:
        device = os.stat(transfer).st_dev
    except OSError:
        return False
    others = set()
    for path in (Path("/"), workspaces_root):
        if path is None:
            continue
        try:
            others.add(os.stat(path).st_dev)
        except OSError:
            continue
    return device in others


def _export_refused(words: str, reason: str, stage: str) -> TransferRefused:
    return TransferRefused(words, reason=reason, stage=stage)


def _check_export_request(request: ExportRequest) -> None:
    """The request's own shape, before anything is read (exit 2's refusals
    of the script are its own; these are the library's)."""
    def usage(words: str) -> TransferRefused:
        return _export_refused(words, "usage", "checking")

    if package_name_problem(request.name) is not None:
        raise usage(f"the package name is refused: {package_name_problem(request.name)}")
    if request.contents not in CONTENTS:
        raise usage(f"a package holds {' or '.join(CONTENTS)}")
    if (request.contents == "model") != (request.model is not None) or \
            (request.contents == "model") != bool(request.runs):
        raise usage("a model package names its runs and its model; a workspace package neither")
    if request.model is not None and tuple(request.model[:2]) not in set(request.runs):
        raise usage("the model is not in one of the runs named")
    if len(set(request.runs)) != len(request.runs):
        raise usage("a run is named twice")
    if request.sources and request.sources_dir is None:
        raise usage("source files are named without the source files folder")
    if not Path(request.transfer_dir).is_absolute() or not Path(request.workspace_dir).is_absolute():
        raise usage("the folders are named by their absolute paths")


def _checked_workspace(request: ExportRequest, copies: List[_Copy]
                       ) -> Tuple[Path, Dict[str, str], Optional[str], bool, Any]:
    """Stage ``checking`` for the workspace: its folder, the digests of its
    training roles, its build time, whether its fixture goes too, and its
    dataset record; each file's copy is appended to `copies`."""
    ws = Path(request.workspace_dir).resolve()
    try:
        bound, _cohorts, digests, record = verify_workspace(ws)
    except Exception as exc:  # noqa: BLE001 - the consumers' readers' refusals, whatever their type
        raise _export_refused(f"this workspace does not pass its own checks: {_said(exc)}",
                              "not_exportable", "checking") from None
    fingerprint = digests.get(MANIFEST_FILENAME)
    if fingerprint != request.fingerprint:
        raise _export_refused("this workspace is not the dataset that was chosen: its "
                              "fingerprint changed since.", "not_exportable", "checking")
    for path in workspace_paths(build_record=False, fixture=False):
        name = path.split("/", 1)[1]
        if name not in digests:
            raise _export_refused(f"this workspace does not pass its own checks: {name} was not "
                                  "read", "not_exportable", "checking")
        copies.append(_Copy(path, ws / name, ws, _size(ws / name), digests[name], None,
                            f"{name} changed while it was copied."))
    built = ws / WORKSPACE_BUILD_FILENAME
    built_at = None
    info = _lstat(built)
    if info is not None and stat.S_ISREG(info.st_mode):
        # Descriptive and unbound (artifacts.py): carried byte for byte, bound
        # by its stat identity, never re-made.
        copies.append(_Copy(f"{_WORKSPACE}/{WORKSPACE_BUILD_FILENAME}", built, ws, info.st_size,
                            None, stat_identity(info),
                            f"{WORKSPACE_BUILD_FILENAME} changed while it was copied."))
        build = read_workspace_build(ws, fingerprint)
        built_at = build.built_at if build.state == "recorded" else None
    fixture = None
    if os.path.lexists(fixture_dir(ws) / FIXTURE_RECORD):
        try:
            fixture = read_gene_fixture(ws, manifest_sha256=fingerprint)
        except (TaskFixtureError, OSError) as exc:
            # Carried only when its reader passes (A.7); a run trained on it
            # is then refused by name, below.
            logger.warning("The gene fixture is not exported: %s", _said(exc))
    if fixture is not None:
        for file_name, digest in fixture_files(fixture).items():
            source = fixture_dir(ws) / file_name
            copies.append(_Copy(f"{_WORKSPACE}/{FIXTURE_DIR.as_posix()}/{file_name}",
                                source, ws, _size(source), digest, None,
                                f"{file_name} changed while it was copied."))
    current = workspace_roles(bound, digests, fingerprint, fixture)
    return ws, current, built_at, fixture is not None, record


def fixture_files(fixture: Any) -> Dict[str, str]:
    """The digest of each of a gene fixture's three files by its name, as
    `read_gene_fixture` returned them (`fixture`): what an export carries and
    lists, and what an import, and the service's preview of it
    (`src.api.services.packages.preview_import`), compare with the package's
    listed digests."""
    return {FIXTURE_RECORD: fixture.identity.sha256,
            **{f"{split}_samples.json": fixture.samples[split].identity.sha256
               for split in ("train", "val")}}


def _lstat(path: Path) -> Optional[os.stat_result]:
    try:
        return os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None


def _size(path: Path) -> int:
    info = _lstat(path)
    return info.st_size if info is not None else 0


def _checked_run(ws: Path, layout: str, run: str, current: Mapping[str, str],
                 copies: List[_Copy]) -> List[_Facts]:
    """Stage ``checking`` for one run: every ``.pt`` of its ``checkpoints/``
    read by the consumers' readers (`_read_model`), its two kinds of log by
    their stat identity; each file's copy is appended to `copies`. Files of
    other names (``evaluations.json``, ``config.yaml``, ``graph_split.pt`` at
    the run's top) are never opened."""
    def refused(words: str) -> TransferRefused:
        return _export_refused(words, "not_exportable", "checking")

    if layout not in RUN_LAYOUT_KEYS:
        raise refused(f"the run {run} is filed under {layout}, which this version does not "
                      "export.")
    if fat_name_problem(run) is not None:
        raise refused(f"the run {run} has a name a drive cannot hold, and a run is never "
                      "renamed.")
    run_dir = ws / RUNS_DIRNAME / layout / run
    info = _lstat(run_dir)
    if info is None or stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode) \
            or run_dir_outside(run_dir, ws) is not None:
        raise refused(f"the run {run} is not a folder in this workspace.")
    base = f"{RUNS_DIRNAME}/{layout}/{run}"
    changed = f"the run {run} changed while it was copied."
    facts: List[_Facts] = []
    for directory, kind in ((RUN_CHECKPOINTS_DIRNAME, "checkpoint"), (RUN_LOGS_DIRNAME, "log")):
        folder = run_dir / directory
        try:
            names = sorted(entry.name for entry in os.scandir(folder))
        except FileNotFoundError:
            names = []
        except OSError as exc:
            raise refused(f"the run {run}'s {directory} cannot be listed "
                          f"({exc.strerror or type(exc).__name__}).") from None
        for name in names:
            path = f"{base}/{directory}/{name}"
            if kind == "log" and member_path_problem(path) is not None:
                continue  # not a log the run view reads (or not a name it writes): never opened
            if kind == "checkpoint" and not name.endswith(".pt"):
                continue  # evaluations.json, its .lock: never opened (D7)
            if member_path_problem(path) is not None:
                raise refused(f"the run {run} holds {name}, a name a drive cannot hold.")
            entry = _lstat(folder / name)
            if entry is None or not stat.S_ISREG(entry.st_mode):
                raise refused(f"the run {run} holds {name}, which is not a file.")
            if kind == "log":
                if entry.st_size > LOG_MAX_BYTES:
                    raise refused(f"the run {run} holds a log larger than "
                                  f"{size_words(LOG_MAX_BYTES)}.")
                copies.append(_Copy(path, folder / name, ws, entry.st_size, None,
                                    stat_identity(entry), changed))
                continue
            try:
                sha256, fact = _read_model(folder / name, name, run, layout, ws, current,
                                           "this workspace")
            except ValueError as exc:
                raise refused(f"the run {run} {exc}.") from None
            facts.append(fact)
            copies.append(_Copy(path, folder / name, ws, entry.st_size, sha256, None, changed))
    if not facts:
        raise refused(f"the run {run} holds no checkpoint.")
    return facts


def _checked_sources(request: ExportRequest, record: Any, copies: List[_Copy]
                     ) -> Tuple[SourceEntry, ...]:
    """Stage ``checking`` for the source files: each the one the workspace's
    dataset record names for its role, kept in the store (`resolve_entry`),
    its copy appended to `copies`."""
    if not request.sources:
        return ()
    named = {entry.get("role"): entry.get("digest")
             for entry in (record.record.get("sources") or []) if isinstance(entry, Mapping)}
    if set(request.sources) - set(SOURCE_ROLES):
        raise _export_refused("a source file is named by a role that is not one.", "usage",
                              "checking")
    root = Path(request.sources_dir).resolve()
    out = []
    for role in SOURCE_ROLES:
        sha256 = request.sources.get(role)
        if sha256 is None:
            continue
        if named.get(role) != sha256:
            raise _export_refused(f"the {ROLE_WORDS[role]} file named is not the one this "
                                  "workspace was built from.", "not_exportable", "checking")
        try:
            entry = source_store.resolve_entry(root, role, sha256)
        except SourceRefused as exc:
            raise _export_refused(f"the kept {ROLE_WORDS[role]} file cannot be used: "
                                  f"{_said(exc)}", "kept_source", "checking") from None
        receipt = entry.receipts[-1] if entry.receipts else None
        out.append(SourceEntry(
            role=role, sha256=sha256, filename=entry.path.name,
            declared_version=_text_or_none(entry.declared_version),
            acquired_method=receipt.method if receipt else None,
            acquired_at=_text_or_none(receipt.acquired_at) if receipt else None))
        copies.append(_Copy(f"{_SOURCES}/{entry.path.name}", entry.path, root,
                            int(entry.size_bytes or 0), sha256, None,
                            f"the kept {ROLE_WORDS[role]} file does not match its digest."))
    return tuple(out)


def _text_or_none(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and len(value) <= 200 else None


def _copy_refusal(exc: OSError, copy: _Copy, written: int, total: int, transfer: Path,
                  device: int) -> Optional[TransferRefused]:
    """A copy's `OSError` in §B.5's words, or None for one that is not the
    drive's (the server's own file could not be read)."""
    if not _same_device(transfer, device):
        return _export_refused("the drive was removed or replaced while it was written.",
                               "drive_gone", "copying")
    if exc.filename is not None and Path(exc.filename) == copy.source:
        if isinstance(exc, FileNotFoundError):
            return _export_refused(copy.changed, "changed", "copying")
        return None
    code = exc.errno
    if code in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
        return _export_refused(f"the drive is full: {size_words(written)} of "
                               f"{size_words(total)} were written.", "no_space", "copying")
    if code == errno.EFBIG:
        return _export_refused(f"{posixpath.basename(copy.path)} is larger than this drive "
                               "holds in one file.", "too_large", "copying")
    if code in (errno.EROFS, errno.EACCES, errno.EPERM):
        return _export_refused("the service cannot write to the transfer folder.",
                               "not_writable", "copying")
    if code in (errno.EIO, errno.ENODEV, errno.ENXIO):
        return _export_refused("the drive was removed or replaced while it was written.",
                               "drive_gone", "copying")
    return None


def _need_space(transfer: Path, need: int, margin: int, stage: str) -> None:
    try:
        free = shutil.disk_usage(transfer).free
    except OSError:
        return
    if free < need + margin:
        raise _export_refused(f"the drive has {size_words(free)} free, and the package needs "
                              f"{size_words(need + margin)}.", "no_space", stage)


def _read_back(staging: Path, written: Sequence[Tuple[str, str, int]],
               progress: Any, total: int) -> None:
    """Stage ``verifying``: the staging's directories synced, then each file
    written put on disk, dropped from the page cache and hashed again from
    the drive (`file_sha256`), which must give the digest written."""
    sync_tree(staging)
    done = 0
    for path, digest, size in written:
        target = staging / path
        drop_cached(target)
        if file_sha256(target) != digest:
            raise _export_refused(f"the drive did not keep {posixpath.basename(path)} as "
                                  "written.", "read_back", "verifying")
        done += size
        if progress is not None:
            progress.advance(done, total)


def export_package(request: ExportRequest, *, progress: Optional[Any]) -> ExportResult:
    """**Write the package `request` names into its transfer folder** (the
    module docstring's four stages; §B.2).

    Returns:
        The package published.

    Raises:
        TransferRefused: what was asked fails a check, or the drive or the
            copy failed; nothing was published, and the job's staging is
            removed (unless the drive is gone).
        OSError: a failure the table of words does not name, after the same
            cleanup.
        BaseException: a cancel (`KeyboardInterrupt`) or an orphaned job
            (`JobOrphaned`), after the same cleanup.
    """
    _check_export_request(request)
    transfer = Path(request.transfer_dir)
    _stage(progress, "checking")
    if not _same_device(transfer, request.device):
        raise _export_refused("the drive was removed or replaced.", "drive_gone", "checking")
    final = transfer / request.name
    if os.path.lexists(final):
        raise _export_refused(f"a package named {request.name} is in the folder already. "
                              "Nothing was replaced.", "name_taken", "checking")
    copies: List[_Copy] = []
    ws, current, built_at, fixture, record = _checked_workspace(request, copies)
    runs: List[RunEntry] = []
    facts_of: Dict[Tuple[str, str], List[_Facts]] = {}
    for layout, run in request.runs:
        facts_of[(layout, run)] = _checked_run(ws, layout, run, current, copies)
    held = {copy.path: str(copy.sha256) for copy in copies
            if copy.path.startswith(f"{RUNS_DIRNAME}/") and copy.path.endswith(".pt")}
    for (layout, run), facts in facts_of.items():
        problem = _run_problem(layout, run, facts, held)
        if problem is not None:
            raise _export_refused(f"the run {run} does not agree with itself: {problem}.",
                                  "not_exportable", "checking")
        role = "model" if request.model is not None and request.model[:2] == (layout, run) \
            else "ancestor"
        runs.append(RunEntry(layout=layout, name=run, role=role,
                             checkpoints=tuple(fact.entry for fact in facts)))
    if request.model is not None:
        layout, run, file, sha256 = request.model
        if held.get(f"{RUNS_DIRNAME}/{layout}/{run}/{RUN_CHECKPOINTS_DIRNAME}/{file}") != sha256:
            raise _export_refused(f"the chosen model {file} changed since it was chosen.",
                                  "changed", "checking")
    sources = _checked_sources(request, record, copies)
    for copy in copies:
        if member_path_problem(copy.path) is not None:
            raise _export_refused(f"{posixpath.basename(copy.path)} has a name a drive cannot "
                                  "hold.", "not_exportable", "checking")

    total = sum(copy.size for copy in copies)
    on_own_disk = own_disk(transfer, ws.parent)
    margin = MIN_FREE_BYTES if on_own_disk else DRIVE_MARGIN
    _stage(progress, "copying", total=total, unit="bytes")
    _need_space(transfer, total, margin, "copying")
    incoming = transfer / source_store.INCOMING
    staging = incoming / request.job_id
    try:
        incoming.mkdir(exist_ok=True)
        staging.mkdir()
    except FileExistsError:
        raise _export_refused("this job's staging is in the folder already.", "usage",
                              "copying") from None
    except OSError as exc:
        if exc.errno in (errno.EROFS, errno.EACCES, errno.EPERM):
            raise _export_refused("the service cannot write to the transfer folder.",
                                  "not_writable", "copying") from None
        raise
    release = None
    try:
        written = _copy_all(copies, staging, transfer, request.device, total, margin, progress)
        _stage(progress, "verifying", total=total, unit="bytes")
        try:
            _read_back(staging, written, progress, total)
        except OSError as exc:
            if not _same_device(transfer, request.device) or exc.errno in (
                    errno.EIO, errno.ENODEV, errno.ENXIO, errno.ENOENT):
                raise _export_refused("the drive was removed or replaced while it was written.",
                                      "drive_gone", "verifying") from None
            raise
        _stage(progress, "publishing")
        revision = _revision()
        manifest = Manifest(
            created_at=_now(), contents=request.contents, revision=revision["revision"],
            dirty=revision["dirty"], exporter_job_id=request.job_id,
            workspace_name=request.workspace_name, fingerprint=request.fingerprint,
            gene_fixture=fixture, built_at=_text_or_none(built_at), model=request.model,
            runs=tuple(runs), sources=sources,
            members=tuple(sorted((Member(path, size, digest) for path, digest, size in written),
                                 key=lambda member: member.path)),
            lineage=(), results=None)
        try:
            data = encode_manifest(manifest)
        except ValueError as exc:
            raise _export_refused(f"its package record cannot be written: {_said(exc)}",
                                  "not_exportable", "publishing") from None
        try:
            publish_bytes(staging / MANIFEST_NAME, data, replace=False)
        except OSError as exc:
            refusal = _copy_refusal(exc, _Copy(MANIFEST_NAME, staging / MANIFEST_NAME, staging,
                                               len(data), None, None, ""),
                                    total, total, transfer, request.device)
            if refusal is None:
                raise
            raise refusal from None
        sync_tree(staging)
        scan = scan_package(staging)
        if scan.state != "complete":
            raise _export_refused("the drive did not keep the package as written.",
                                  "read_back", "publishing")
        if not _same_device(transfer, request.device):
            raise _export_refused("the drive was removed or replaced while it was written.",
                                  "drive_gone", "publishing")
        release = hold_cancel(progress)
        if progress is not None:
            progress.check_parent()
        try:
            publish_directory(staging, final)
        except FileExistsError:
            raise _export_refused(f"a package named {request.name} appeared in the folder. "
                                  "Nothing was replaced.", "name_taken", "publishing") from None
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        try:
            incoming.rmdir()
        except OSError:
            pass
        if release is not None:
            release()
        raise
    try:
        incoming.rmdir()
    except OSError:
        pass
    _published(progress)
    return ExportResult(path=final, size_bytes=manifest.size_bytes + len(data),
                        own_disk=on_own_disk)


def _revision() -> Dict[str, Any]:
    """The exporter's code revision and whether its checkout is dirty
    (`run_environment.code_revision`), or nothing when it cannot be read."""
    from src.utils.run_environment import code_revision

    try:
        found = code_revision(_PROJECT_ROOT)
    except Exception:  # noqa: BLE001 - the revision is display, never a reason to refuse
        return {"revision": None, "dirty": None}
    revision = found.get("revision")
    dirty = found.get("dirty")
    return {"revision": revision if isinstance(revision, str) else None,
            "dirty": dirty if isinstance(dirty, bool) else None}


def _copy_all(copies: Sequence[_Copy], staging: Path, transfer: Path, device: int, total: int,
              margin: int, progress: Any) -> List[Tuple[str, str, int]]:
    """Stage ``copying``: each member through `copy_member` into `staging`,
    in the order the copies were checked (the workspace, the fixture, the
    runs, the sources), the drive's device and free space checked before
    each; returns each file's path, digest written and size."""
    counter = _Counter(progress, total)
    written: List[Tuple[str, str, int]] = []
    for copy in copies:
        if not _same_device(transfer, device):
            raise _export_refused("the drive was removed or replaced while it was written.",
                                  "drive_gone", "copying")
        _need_space(transfer, total - counter.done, margin, "copying")
        target = staging / copy.path
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = copy_member(copy.source, target, within=copy.within, size=copy.size,
                                 sha256=copy.sha256, advance=counter)
        except PackageRefused as exc:
            reason = "kept_source" if copy.path.startswith(f"{_SOURCES}/") else "changed"
            raise _export_refused(copy.changed, reason, "copying") from exc
        except OSError as exc:
            refusal = _copy_refusal(exc, copy, counter.done, total, transfer, device)
            if refusal is None:
                raise
            raise refusal from None
        if copy.identity is not None:
            info = _lstat(copy.source)
            if info is None or stat_identity(info) != copy.identity:
                raise _export_refused(copy.changed, "changed", "copying")
        written.append((copy.path, digest, copy.size))
    return written


def _published(progress: Any) -> None:
    """The stage `PUBLISHED`, once a commit is whole: written with no parent
    check, and none after it (`JobProgress.stage`), since an orphaned job is
    complete once it has published (C.5), so the items said after it are
    written too, as `write_and_publish`'s are."""
    if progress is None:
        return
    from src.utils.job_progress import PUBLISHED

    progress.stage(PUBLISHED)


# =============================================================================
# Import
# =============================================================================
@dataclass(frozen=True)
class ImportRequest:
    """What one import reads and where it goes, resolved by the service once
    (§C.3): the package's folder, the digest of the record its preview read,
    the transfer folder's device number (None by hand: not bound), the
    workspaces root, a new workspace's `name` or the workspace to reuse
    (`into`), the source files folder (None: no source is added), and the
    job's id."""

    package_dir: Path
    manifest_sha256: str
    device: Optional[int]
    workspaces_root: Path
    name: Optional[str]
    into: Optional[str]
    sources_dir: Optional[Path]
    job_id: str


@dataclass(frozen=True)
class ImportResult:
    """What an import came to: the workspace's name, whether it was created,
    its fixture (``added``, ``already_here`` or ``none``), each run as
    ``(layout, name, state)`` (``added``, ``already_here``, or ``not_added``
    when a run of its name appeared at the publish), and each source as
    ``(role, state, reason)`` (``added``, ``already_kept`` or ``not_kept``)."""

    workspace: str
    created: bool
    fixture: str
    runs: Tuple[Tuple[str, str, str], ...]
    sources: Tuple[Tuple[str, str, Optional[str]], ...]


def _import_refused(words: str, reason: str, stage: str) -> TransferRefused:
    return TransferRefused(words, reason=reason, stage=stage)


def _read_package(request: ImportRequest) -> Tuple[Path, Manifest]:
    """Stage ``reading``: the drive bound, the package folder not a link, its
    record read and scanned whole, and the record's digest the preview's."""
    package = Path(request.package_dir)
    if not _same_device(package.parent, request.device):
        raise _import_refused("the drive was removed or replaced.", "drive_gone", "reading")
    info = _lstat(package)
    if info is None:
        raise _import_refused("the package is not in the transfer folder now.", "drive_gone",
                              "reading")
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise _import_refused("the package is not readable: it is a link or not a folder.",
                              "unreadable", "reading")
    root = package.resolve()
    try:
        scan = scan_package(root)
    except FileNotFoundError:
        raise _import_refused("the folder holds no package record.", "unreadable",
                              "reading") from None
    except OSError as exc:
        raise _import_refused("the drive could not be read. Plug it in and import again.",
                              "drive_gone", "reading") from exc
    if scan.state == "newer":
        raise _import_refused("the package was made by a newer version of SHEPHERD.", "newer",
                              "reading")
    if scan.state == "unreadable" or scan.manifest is None:
        raise _import_refused(f"the package is not readable: {scan.problem}.", "unreadable",
                              "reading")
    if scan.manifest.sha256 != request.manifest_sha256:
        raise _import_refused("the package changed since it was read. Choose it again.",
                              "package_changed", "reading")
    if scan.state != "complete":
        count = len(scan.missing) + len(scan.short)
        raise _import_refused(f"the package is incomplete: {count} of its files "
                              f"{'is' if count == 1 else 'are'} missing or cut short.",
                              "incomplete", "reading")
    return root, scan.manifest


def _copy_in(member: Member, package: Path, target: Path, device: Optional[int],
             advance: Callable[[int], None], stage: str) -> str:
    """One listed member copied off the drive into server-owned `target`
    against its listed size and digest (`copy_member`), before any reader
    sees it."""
    if not _same_device(package.parent, device):
        raise _import_refused("the drive was removed or replaced.", "drive_gone", stage)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        return copy_member(package / member.path, target, within=package, size=member.size,
                           sha256=member.sha256, advance=advance)
    except PackageRefused as exc:
        if exc.state == "differs":
            raise _import_refused(f"{exc.words}.", "differs", stage) from None
        raise _import_refused(f"the package is not readable: {exc.words}.", "unreadable",
                              stage) from None
    except OSError as exc:
        code = exc.errno
        if code in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
            raise _import_refused("the server's disk filled while the package was copied.",
                                  "no_space", stage) from None
        if code in (errno.EIO, errno.ENOENT, errno.ENODEV, errno.ENXIO) or \
                not _same_device(package.parent, device):
            raise _import_refused("the drive could not be read. Plug it in and import again.",
                                  "drive_gone", stage) from None
        raise


class _Counter:
    """The bytes a stage has copied, reported to the job's progress."""

    def __init__(self, progress: Any, total: int) -> None:
        self.progress, self.total, self.done = progress, total, 0

    def __call__(self, size: int) -> None:
        self.done += size
        if self.progress is not None:
            self.progress.advance(self.done, self.total)


def _members(manifest: Manifest, prefix: str) -> List[Member]:
    return [member for member in manifest.members if member.path.startswith(prefix)]


def _run_prefix(run: RunEntry) -> str:
    return f"{RUNS_DIRNAME}/{run.layout}/{run.name}/"


def _import_sources(manifest: Manifest, package: Path, request: ImportRequest,
                    progress: Any) -> List[Tuple[str, str, str, Optional[str]]]:
    """Step 2: the source files the store does not keep yet, through the one
    acquisition; returns each source as ``(role, sha256, state, reason)``."""
    out: List[Tuple[str, str, str, Optional[str]]] = []
    if not manifest.sources:
        return out
    root = Path(request.sources_dir) if request.sources_dir is not None else None
    usable = root is not None and root.is_absolute() and root.is_dir()
    items = []
    for source in sorted(manifest.sources, key=lambda s: SOURCE_ROLES.index(s.role)):
        if not usable:
            why = NO_SOURCES_FOLDER if root is None else SOURCES_FOLDER_UNUSABLE
            out.append((source.role, source.sha256, "not_kept", why))
            if progress is not None:
                progress.item(source.role, NOT_RECEIVED, reason=why, sha256=source.sha256)
            continue
        try:
            source_store.resolve(root, source.role, source.sha256)
        except SourceRefused:
            items.append(AcquireItem(
                role=source.role, method="server_file",
                path=package / _SOURCES / source.filename,
                locator=source_store.package_locator(package.name, source.filename),
                expect_sha256=source.sha256, within=package, follow_links=False))
            continue
        out.append((source.role, source.sha256, "already_kept", None))
        if progress is not None:
            progress.item(source.role, "already_kept", sha256=source.sha256)
    if items:
        try:
            results = acquire(root, items, job_id=request.job_id, policy=None,
                              progress=progress)
        finally:
            try:
                # The acquisition removes its own staging; its parent goes too
                # when no other job's staging is in it.
                (root / source_store.INCOMING).rmdir()
            except OSError:
                pass
        for result in results:
            sha256 = next(item.expect_sha256 for item in items if item.role == result.role)
            out.append((result.role, str(sha256), "added" if result.kept else "not_kept",
                        None if result.kept else result.reason))
    out.sort(key=lambda entry: SOURCE_ROLES.index(entry[0]))
    return out


def _import_runs(manifest: Manifest, runs: Sequence[RunEntry], package: Path, into: Path,
                 within: Path, current: Mapping[str, str], device: Optional[int],
                 progress: Any, compared_with: str = "the package's workspace") -> None:
    """Step 4 for `runs`: each run's files copied off the drive into
    ``<into>/<layout>/<run>/`` against their digests, each checkpoint read
    by the consumers' readers against its copy's digest (`_read_model`), the
    run's files agreeing with one another (`_run_problem`); logs are copied
    and never parsed. Every run is checked before anything is published."""
    members = [member for run in runs for member in _members(manifest, _run_prefix(run))]
    counter = _Counter(progress, sum(member.size for member in members))
    _stage(progress, "models", total=counter.total, unit="bytes")
    held = {member.path: member.sha256 for member in manifest.members
            if member.path.startswith(f"{RUNS_DIRNAME}/") and member.path.endswith(".pt")}
    for run in runs:
        facts: List[_Facts] = []
        for member in _members(manifest, _run_prefix(run)):
            rest = member.path[len(_run_prefix(run)):]
            target = into / run.layout / run.name / rest
            digest = _copy_in(member, package, target, device, counter, "models")
            directory, name = rest.split("/", 1)
            if directory != RUN_CHECKPOINTS_DIRNAME:
                continue
            try:
                _sha, fact = _read_model(target, name, run.name, run.layout, within, current,
                                         compared_with, expected_sha256=digest)
            except ValueError as exc:
                raise _import_refused(f"the run {run.name} {exc}.", "run", "models") from None
            facts.append(fact)
        problem = _run_problem(run.layout, run.name, facts, held)
        if problem is not None:
            raise _import_refused(f"the run {run.name} does not agree with itself: {problem}.",
                                  "run", "models")


def run_here(workspace: Path, run: RunEntry, manifest: Manifest) -> str:
    """Whether a run of the package is here already: ``absent``,
    ``already_here`` (the workspace's run of that name holds the same
    checkpoint names and digests, by this server's own reads) or
    ``conflict``. The one judgement: the import and the service's preview of
    it (`src.api.services.packages.preview_import`) both make it."""
    run_dir = workspace / RUNS_DIRNAME / run.layout / run.name
    if not os.path.lexists(run_dir):
        return "absent"
    listed = read_run_checkpoints(workspace, run.layout, run=run.name, within=workspace)
    here = {(Path(entry.path).name, entry.sha256) for entry in listed
            if entry.path != entry.run_dir}
    if any(entry.problem is not None for entry in listed):
        return "conflict"
    ours = {(posixpath.basename(member.path), member.sha256)
            for member in _members(manifest, f"{_run_prefix(run)}{RUN_CHECKPOINTS_DIRNAME}/")}
    return "already_here" if here == ours else "conflict"


def _import_record(request: ImportRequest, package: Path, manifest: Manifest, *,
                   created: bool, fixture: str, runs: Sequence[Tuple[str, str, str]],
                   sources: Sequence[Tuple[str, str, str, Optional[str]]]) -> bytes:
    """The import record's bytes (§C.6, `encode_import_record`)."""
    return encode_import_record({
        "job_id": request.job_id, "imported_at": _now(),
        "package": {"name": package.name, "manifest_sha256": manifest.sha256,
                    "created_at": manifest.created_at, "revision": manifest.revision},
        "workspace": "new" if created else "reused", "fixture": fixture,
        "runs": [{"layout": layout, "name": name, "state": state}
                 for layout, name, state in runs if state in ("added", "already_here")],
        "sources": [{"role": role, "sha256": sha256, "state": state}
                    for role, sha256, state, _why in sources],
        "lineage": import_lineage(manifest)})


def _check_import_record(request: ImportRequest, package: Path, manifest: Manifest) -> None:
    """Stage ``reading``: the import record this job may write, encoded once
    before anything is acquired or copied, with every run and source of the
    package in the longest state each can take (the record written at the
    end holds the same values, or fewer runs, in states no longer). So a
    value the record cannot hold (a package folder's name of more than 200
    characters, which a drive allows) is a refusal in words, and nothing is
    kept: encoded only at the end, its `ValueError` came after the source
    files were kept (review P3-R4, 2026-12-01).

    Raises:
        TransferRefused: the record would not read back.
    """
    try:
        _import_record(request, package, manifest, created=False, fixture="already_here",
                       runs=[(run.layout, run.name, "already_here") for run in manifest.runs],
                       sources=[(source.role, source.sha256, "already_kept", None)
                                for source in manifest.sources])
    except ValueError as exc:
        raise _import_refused(f"the record of this import cannot be written ({_said(exc)}).",
                              "usage", "reading") from None


def _item(progress: Any, key: str, state: str, reason: Optional[str] = None) -> None:
    if progress is not None:
        progress.item(key, state, reason=reason)


def _new_workspace(request: ImportRequest, package: Path, manifest: Manifest,
                   progress: Any) -> ImportResult:
    """A new workspace: everything copied and checked in
    ``<root>/.build-<job_id>`` (steps 3 and 4), the source files added (step
    2, once nothing of the package is refused), and the workspace published
    whole by `write_and_publish`."""
    root = Path(request.workspaces_root)
    name = str(request.name)
    workspace_members = _members(manifest, f"{_WORKSPACE}/")
    run_members = _members(manifest, f"{RUNS_DIRNAME}/")
    fixture_state = "added" if manifest.gene_fixture else "none"
    states = tuple((run.layout, run.name, "added") for run in manifest.runs)
    sources: List[Tuple[str, str, str, Optional[str]]] = []

    def write(staging: Path) -> None:
        staging = staging.resolve()
        counter = _Counter(progress, sum(member.size for member in workspace_members))
        _stage(progress, "workspace", total=counter.total, unit="bytes")
        for member in workspace_members:
            _copy_in(member, package, staging / member.path[len(_WORKSPACE) + 1:],
                     request.device, counter, "workspace")
        try:
            read_split_manifest(staging, expected_sha256=manifest.fingerprint)
            bound, _cohorts, digests, _record = verify_workspace(staging)
            fixture = (read_gene_fixture(staging, manifest_sha256=manifest.fingerprint)
                       if manifest.gene_fixture else None)
        except Exception as exc:  # noqa: BLE001 - the readers' refusals, whatever their type
            raise _import_refused(f"the package's workspace does not pass its own checks: "
                                  f"{_said(exc)}", "workspace", "workspace") from None
        built = read_workspace_build(staging, manifest.fingerprint)
        logger.info("The package's build record is %s.", built.state)
        current = workspace_roles(bound, digests, manifest.fingerprint, fixture)
        _import_runs(manifest, manifest.runs, package, staging / RUNS_DIRNAME, staging, current,
                     request.device, progress)
        sources.extend(_import_sources(manifest, package, request, progress))
        publish_bytes(staging / f"{IMPORT_RECORD_PREFIX}{request.job_id}.json",
                      _import_record(request, package, manifest, created=True,
                                     fixture=fixture_state, runs=states, sources=sources),
                      replace=False)

    try:
        write_and_publish(root / name, write, staging_name=f".build-{request.job_id}",
                          progress=progress,
                          need_bytes=sum(m.size for m in workspace_members + run_members))
    except BuildRefused as exc:
        if exc.reason == "name_taken":
            raise _import_refused(f"a workspace named {name} appeared meanwhile. Nothing was "
                                  "replaced.", "name_taken", "workspace") from None
        if exc.reason == "no_space":
            raise _import_refused(_said(exc), "no_space", "workspace") from None
        raise
    _item(progress, "workspace", "added")
    if manifest.gene_fixture:
        _item(progress, "fixture", "added")
    for layout, run, state in states:
        _item(progress, f"run:{layout}/{run}", state)
    return ImportResult(workspace=name, created=True, fixture=fixture_state, runs=states,
                        sources=tuple((role, state, why) for role, _s, state, why in sources))


def _reused_workspace(request: ImportRequest, package: Path, manifest: Manifest,
                      progress: Any) -> ImportResult:
    """A workspace already here with the same dataset: checked as it is, a
    missing fixture and the new runs staged and checked in
    ``<ws>/.incoming/<job_id>`` (steps 3 and 4), the source files added (step
    2, once nothing of the package is refused), then the rest published into
    it under the held SIGINT: the fixture, each run, the import record.

    **The commit is one unit**, as `write_and_publish`'s one rename is: from
    the last parent check before the first publish to the stage `PUBLISHED`
    nothing checks the parent (no progress item is said in between) and a
    SIGINT stays held, so a service that dies or a cancel that lands
    meanwhile never splits the publishes from one another, from the import
    record or from `PUBLISHED`; each item is said after it (review P3-R1,
    2026-12-01: an item said after each run's publish checked the parent).

    **A fixture here is the package's only by its three digests** (C.2): one
    that differs, or that cannot be read here, is neither written nor said to
    be here (``none``); a gene or patients-like-me run is then refused by its
    fixture roles, by name (review P3-R3)."""
    root = Path(request.workspaces_root)
    into = str(request.into)
    workspace = root / into
    _stage(progress, "workspace")
    info = _lstat(workspace)
    if info is None or stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode) \
            or workspace.resolve().parent != root.resolve():
        raise _import_refused(f"the workspace {into} is not a folder in the workspaces folder.",
                              "workspace", "workspace")
    workspace = workspace.resolve()
    try:
        bound, _cohorts, digests, _record = verify_workspace(workspace)
    except Exception as exc:  # noqa: BLE001 - the readers' refusals, whatever their type
        raise _import_refused(f"the workspace {into} here does not pass its own checks: "
                              f"{_said(exc)}", "workspace", "workspace") from None
    if digests.get(MANIFEST_FILENAME) != manifest.fingerprint:
        raise _import_refused(f"the workspace {into} here holds another dataset.", "workspace",
                              "workspace")
    states: Dict[Tuple[str, str], str] = {}
    for run in manifest.runs:
        here = run_here(workspace, run, manifest)
        if here == "conflict":
            raise _import_refused(f"another run of this name is here: {run.name}. Nothing is "
                                  "replaced.", "run_conflict", "workspace")
        states[(run.layout, run.name)] = "already_here" if here == "already_here" else "added"
    adding = [run for run in manifest.runs if states[(run.layout, run.name)] == "added"]
    fixture_members = _members(manifest, f"{_WORKSPACE}/{FIXTURE_DIR.parent.as_posix()}/")
    has_fixture = os.path.lexists(fixture_dir(workspace))
    add_fixture = manifest.gene_fixture and not has_fixture
    fixture_state = "added" if add_fixture else "none"
    need = sum(member.size for run in adding for member in _members(manifest, _run_prefix(run)))
    need += sum(member.size for member in fixture_members) if add_fixture else 0
    try:
        free: Optional[int] = shutil.disk_usage(workspace).free
    except OSError:
        free = None
    if free is not None and free < need + MIN_FREE_BYTES:
        raise _import_refused(f"the disk holding the workspaces folder has {size_words(free)} "
                              f"free, and the import needs {size_words(need + MIN_FREE_BYTES)} "
                              "there.", "no_space", "workspace")
    incoming = workspace / source_store.INCOMING
    staging = incoming / request.job_id
    incoming.mkdir(exist_ok=True)
    staging.mkdir()
    release: Optional[Callable[[], None]] = None
    committed = False
    why_not: Dict[Tuple[str, str], Optional[str]] = {}
    try:
        fixture = None
        if add_fixture:
            counter = _Counter(progress, sum(member.size for member in fixture_members))
            for member in fixture_members:
                _copy_in(member, package,
                         staging / "fixture" / member.path[len(_WORKSPACE) + 1:],
                         request.device, counter, "workspace")
            try:
                fixture = read_gene_fixture(staging / "fixture",
                                            manifest_sha256=manifest.fingerprint)
            except (TaskFixtureError, OSError) as exc:
                raise _import_refused(f"the package's gene fixture does not pass its own "
                                      f"checks: {_said(exc)}", "workspace",
                                      "workspace") from None
        elif has_fixture:
            try:
                fixture = read_gene_fixture(workspace, manifest_sha256=manifest.fingerprint)
            except (TaskFixtureError, OSError) as exc:
                # A gene or patients-like-me run is then refused by its
                # fixture roles, by name; no other run reads the fixture.
                logger.warning("The gene fixture of %s cannot be read: %s", into, _said(exc))
            listed = {posixpath.basename(member.path): member.sha256 for member in
                      _members(manifest, f"{_WORKSPACE}/{FIXTURE_DIR.as_posix()}/")}
            if manifest.gene_fixture and fixture is not None \
                    and fixture_files(fixture) == listed:
                fixture_state = "already_here"
        current = workspace_roles(bound, digests, manifest.fingerprint, fixture)
        _import_runs(manifest, adding, package, staging, staging, current, request.device,
                     progress, compared_with=f"the workspace {into} here")
        sources = _import_sources(manifest, package, request, progress)
        if adding or add_fixture:
            _stage(progress, "publishing")
            release = hold_cancel(progress)
            if progress is not None:
                # The last parent check: from here to `PUBLISHED` the commit
                # is one unit (docstring), and nothing below reports progress.
                progress.check_parent()
            if add_fixture:
                fixture_dir(workspace).parent.mkdir(parents=True, exist_ok=True)
                try:
                    publish_directory(staging / "fixture" / FIXTURE_DIR, fixture_dir(workspace))
                except FileExistsError:
                    raise _import_refused(f"a gene fixture appeared in {into} meanwhile. "
                                          "Nothing was replaced.", "name_taken",
                                          "publishing") from None
                committed = True
            for run in adding:
                state, why = _publish_run(workspace, staging / run.layout / run.name, run,
                                          manifest)
                committed = committed or state == "added"
                states[(run.layout, run.name)] = state
                why_not[(run.layout, run.name)] = why
            if committed:
                publish_bytes(workspace / f"{IMPORT_RECORD_PREFIX}{request.job_id}.json",
                              _import_record(request, package, manifest, created=False,
                                             fixture=fixture_state,
                                             runs=_listed(states), sources=sources),
                              replace=False)
    except BaseException:
        # Before the first publish, a SIGINT held since the last check is a
        # cancel; after it, the commit is this job's end and stays held.
        if release is not None and not committed:
            release()
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        try:
            incoming.rmdir()
        except OSError:
            pass
    _published(progress)
    _item(progress, "workspace", "already_here")
    if fixture_state != "none":
        _item(progress, "fixture", fixture_state)
    for (layout, run), state in states.items():
        _item(progress, f"run:{layout}/{run}", state, why_not.get((layout, run)))
    return ImportResult(workspace=into, created=False, fixture=fixture_state,
                        runs=_listed(states),
                        sources=tuple((role, state, why) for role, _s, state, why in sources))


def _listed(states: Mapping[Tuple[str, str], str]) -> Tuple[Tuple[str, str, str], ...]:
    return tuple((layout, run, state) for (layout, run), state in states.items())


def _publish_run(workspace: Path, staged: Path, run: RunEntry,
                 manifest: Manifest) -> Tuple[str, Optional[str]]:
    """One checked run renamed into the workspace without replacing anything
    (``added``): its layout folder made, and the run's place judged inside
    the workspace before and after (`run_dir_outside`); a run of its name that
    appeared meanwhile is compared again (``already_here`` when it is this
    one, else ``not_added``), as is a rename that failed."""
    target = workspace / RUNS_DIRNAME / run.layout / run.name
    if run_dir_outside(target, workspace) is not None:
        return "not_added", "its place lies outside the workspace"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if run_dir_outside(target, workspace) is not None:
            return "not_added", "its place lies outside the workspace"
        publish_directory(staged, target)
    except FileExistsError:
        if run_here(workspace, run, manifest) == "already_here":
            return "already_here", None
        return "not_added", "another run of this name appeared meanwhile"
    except OSError as exc:
        return "not_added", f"it could not be placed ({exc.strerror or type(exc).__name__})"
    return "added", None


def import_package(request: ImportRequest, *, progress: Optional[Any]) -> ImportResult:
    """**Read the package `request` names into this server** (the module
    docstring's five steps; §C.3).

    Returns:
        What was added or found here already.

    Raises:
        TransferRefused: the package, its workspace or a run is refused;
            what was published before (source files) stays, and nothing of
            the workspace or its runs is.
        OSError: a failure the words do not name, after the same cleanup.
        BaseException: a cancel (`KeyboardInterrupt`) or an orphaned job
            (`JobOrphaned`): the job's staging is removed, and what was
            committed before stays.
    """
    if (request.name is None) == (request.into is None):
        raise _import_refused("an import goes into a new workspace or one already here, and "
                              "names one of them.", "usage", "reading")
    root = Path(request.workspaces_root)
    if not root.is_absolute() or not root.is_dir():
        raise _import_refused("the workspaces folder is not a folder here.", "usage", "reading")
    if request.name is not None:
        from src.evaluation.cohort import SPLIT_NAME

        if not SPLIT_NAME.fullmatch(request.name):
            raise _import_refused("the workspace's name is not one a workspace takes.", "usage",
                                  "reading")
        if os.path.lexists(root / request.name):
            raise _import_refused(f"a workspace named {request.name} is here already. Nothing "
                                  "was replaced.", "name_taken", "reading")
    _stage(progress, "reading")
    package, manifest = _read_package(request)
    _check_import_record(request, package, manifest)
    if request.name is not None:
        return _new_workspace(request, package, manifest, progress)
    return _reused_workspace(request, package, manifest, progress)
