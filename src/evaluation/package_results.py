"""
Test results in a package: gathered on export, staged, checked and published on import
=====================================================================================
`docs/working/packages/SPEC.md` I.2.3, I.3.3 to I.3.6 and I.5 (the owner's
decision 2 of 2026-12-02): a model's export may carry the test results of
the checkpoints it carries, with the data versions they were measured on,
and an import adds them to its results registry, each marked as measured on
another server. **This is the package code's one way to evaluation data**
(I.7.2): the only module of it that imports the cohort registry, the report
store, the ledger and registration, and it reads and writes through their
own readers and writers, never a copy of them. The package jobs
(`src.evaluation.package_transfer`) and the service
(`src.api.services.packages`) import it lazily, only where a box is ticked
or a package record holds results.

**One check of a kept result** (`check_result`), which the export
(`gather`) and the import (`stage`) both make, so the importer refuses
nothing the exporter let travel:

1. the report read once by `report_store.read_report` (compared with the
   digest expected before it is decoded) and built by `sidecar.build_record`;
2. it measured the checkpoint it is listed for, and its run is named for
   that checkpoint (`RUN_ID_PATTERN`);
3. its version block is `cohort_version_block` of the version it is kept
   under, the rule registration keeps;
4. its kept output (``ranks.json`` or ``scores.bin``) is the file and digest
   it names, read by `package_format.check_member`;
5. with a binding, `verify_cohort_binding`: the version was mapped against
   the workspace's graph and dataset record (the measurement's R3).

**Export** (`gather`): every version `list_versions` reads, each run named
for a carried checkpoint (by name only: another checkpoint's run is never
opened), `check_result`, the version's own files (`kept_contents` must read
``verified``), and whether the exporting server's ledger beside the
checkpoint registered it (`sidecar.find_run`). What stays is counted by its
cause, never read further.

**Import**, inside the job's own staging in the registry (`owned_staging`,
removed on every way out): `stage` judges each version and run against what
the registry holds (I.3.4), copies every result the record carries into
staging with `copy_member` against the listed digests, and checks each there
through the registry's readers (I.3.3), whether it will be added or not (the
owner's decision 6, review Q2-R4); a check's refusal fails the import
(`ResultsRefused`), and a version or run this registry cannot keep is
▲ not added, as is every result when the registry has no room for the check. `commit`, once the model is published, marks each run
(`report_store.write_imported`), records the event in the usage history
(`record_import`), renames into place without replacing anything
(`cohort_registry.publish_staged`) and registers what it added that the
exporter had registered, through registration's own deployment-registry
check (`register_report`, `environ` left None). Each outcome is a row with
its words; none fails the import.

Every refusal's words name where (I.3.7): a member's package path, then the
reader's words, with no path of this server's staging.

Module: src/evaluation/package_results.py
"""
from __future__ import annotations

import errno
import logging
import os
import re
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Collection, Dict, Iterator, List, Mapping, Optional, Tuple

from src.evaluation.cohort_registry import (
    IN_VERSION,
    RANKS_FILE,
    REPORT_FILE,
    REPORTS_DIR,
    RUN_ID_PATTERN,
    SCORES_FILE,
    VERIFIED,
    VERSION_MANIFEST,
    VERSIONS_DIR,
    CohortBindingMismatch,
    CohortVersionChanged,
    CohortVersionRead,
    RegistryRefused,
    cohort_version_block,
    kept_contents,
    list_report_runs,
    list_versions,
    publish_staged,
    report_run_directory,
    report_store_directory,
    resolve_version,
    validate_registry,
    verify_cohort_binding,
    version_references,
)
from src.evaluation.registration import (
    NotFromTheDeploymentRegistry,
    RegistrationRefused,
    register_report,
)
from src.evaluation.report_store import (
    _NotTheExpectedBytes,
    read_report,
    record_import,
    write_imported,
)
from src.evaluation.sidecar import (
    LEDGER_FILENAME,
    build_record,
    find_run,
    read_ledger,
    record_identities,
)
from src.kg.package_format import (
    MEMBER_MAX_BYTES,
    RESULT_RECORD_MAX_BYTES,
    TOPS,
    Manifest,
    Member,
    PackageRefused,
    ResultReport,
    Results,
    ResultVersion,
    check_member,
    copy_member,
    package_name_problem,
)
from src.kg.source_store import INCOMING
from src.kg.workspace_build import MIN_FREE_BYTES
from src.utils.file_modes import plain_name_problem, size_words

logger = logging.getLogger(__name__)

__all__ = ["NO_REGISTRY", "Gathered", "ResultCopy", "ResultsPreview", "ResultsRefused", "Staged",
           "check_result", "commit", "gather", "owned_staging", "preview", "stage"]

#: The words of an import's ``results`` item when no registry was given (I.3.5):
#: an import run by hand without ``--registry``. Said by the import job
#: (`src.evaluation.package_transfer`, lane Q3).
NO_REGISTRY = "no results registry was given"

_RESULTS = TOPS[3]
_DIGEST = re.compile(r"[0-9a-f]{64}")
#: A kept output's file by the report's key for it (measure_scorer.py:1540-1548).
_OUTPUTS = {"ranks": RANKS_FILE, "scores": SCORES_FILE}
#: What a run of the import is: added to the registry, or not.
_TO_ADD, _ALREADY_HERE, _NOT_ADDED = "to_add", "already_here", "not_added"

# --- The words (I.2.5, I.3.4 to I.3.7) ----------------------------------------
_FAILED = "the package's test results do not pass their own checks"
_CHECKSUM = "its checksum (SHA-256) differs"
_BAD_LABEL = ("the data version {label} has a name a drive cannot hold, and a data version is "
              "never renamed. Leave out its test results.")
_REPORT_TOO_LARGE = "the report of run {run_id} is larger than a package takes."
_VERSION_TOO_LARGE = "the data version {label} holds a file larger than a package takes."
_OTHER_DATA = "{label}: a data version of this name here holds other data."
_NOT_VERIFIED_HERE = "{label}: the data version here does not pass its own checks."
_OTHER_RUN = "{label}/{run_id}: another run of this id is here."
_STORE_UNUSABLE = "{label}: its report store here cannot be used ({why})."
_RUN_UNREAD = "{label}/{run_id}: the run of this id here cannot be read ({why})."
_NO_SPACE = "needs {need} free in the results registry, {free} is free."
_NOT_PLACED = "{label}: it could not be placed ({why})."
_NO_MARK = "{label}/{run_id}: its mark could not be written ({why})."
_MODEL_NOT_ADDED = "{label}/{run_id}: its model was not added."
_USAGE_NOT_WRITTEN = "added, its usage history entry could not be written: {words}"
_NOT_DEPLOYMENT = "kept, not registered: not the deployment's registry"
_NOT_REGISTERED = "kept, not registered: {words}"
_REGISTERED_ELSEWHERE = "registered on the other server, not here"


class ResultsRefused(ValueError):
    """Test results refused. `words` are said as they are: from `check_result`,
    the reader's words alone; from `gather`, after "Not exported: " (I.2.5);
    from `stage`, after "Not imported: ", whole, a member's package path and
    the reader's words after "the package's test results do not pass their own
    checks: " (I.3.7, the import's reason ``results``)."""

    def __init__(self, words: str) -> None:
        super().__init__(words)
        self.words = words


# =============================================================================
# One check of a kept result (I.2.3)
# =============================================================================
def _reason(exc: BaseException) -> str:
    """Why a read or a write failed, in a few words: an `OSError`'s
    reason, else the refusal's own words."""
    if isinstance(exc, OSError):
        return exc.strerror or type(exc).__name__
    return str(exc).rstrip(".") or type(exc).__name__


def _output(report: Mapping[str, Any]) -> Tuple[str, str]:
    """The kept output the report names, ``(file, sha256)``: exactly one of
    ``ranks`` and ``scores``, naming its own file and a digest."""
    named = [key for key in _OUTPUTS if key in report]
    if len(named) != 1:
        raise ResultsRefused("it does not name exactly one kept output (ranks or scores)")
    entry = report[named[0]]
    file = _OUTPUTS[named[0]]
    sha256 = entry.get("sha256") if isinstance(entry, dict) else None
    if not (isinstance(entry, dict) and entry.get("file") == file and isinstance(sha256, str)
            and _DIGEST.fullmatch(sha256)):
        raise ResultsRefused(f"its {named[0]} entry does not name {file} and its digest")
    return file, sha256


def check_result(version: CohortVersionRead, report: Path, *, report_sha256: Optional[str],
                 checkpoint_sha256: str,
                 binding: Optional[Tuple[Mapping[str, str], str]]) -> Dict[str, Any]:
    """**The one check of a kept result** (I.2.3), which `gather` (export) and
    `stage` (import) both make, in order:

    1. `report`, not a link (the store's scan rule), read once by
       `read_report` (with `report_sha256`, compared before its bytes are
       decoded) and built by `build_record`;
    2. its checkpoint digest is `checkpoint_sha256`, and its run directory is
       named for it (`RUN_ID_PATTERN`, registration's rule);
    3. its version block is `cohort_version_block(version)`, the rule a
       registration keeps;
    4. its kept output is the file the report names, beside it, holding the
       digest it names (`check_member`, which writes nothing);
    5. with `binding` (the workspace's bound graph digests and its dataset
       record's digest), `verify_cohort_binding`: the measurement's R3.

    Returns ``{"record", "report_sha256", "report_size", "output"}``: the
    ledger record `build_record` made, the digest of the bytes read and their
    size, and ``{"file", "sha256", "size"}`` of the output.

    Raises:
        ResultsRefused: the first check that fails, in the reader's words
            (field names, never a value or a server path).
    """
    report = Path(report)
    run_dir = report.parent.resolve()
    if report.is_symlink():
        raise ResultsRefused("it is a link, so the report it reaches is not one the store keeps")
    try:
        parsed, digest = read_report(report, report_sha256)
    except _NotTheExpectedBytes:
        raise ResultsRefused(_CHECKSUM) from None
    except FileNotFoundError:
        raise ResultsRefused("it is not there") from None
    except OSError as exc:
        raise ResultsRefused(f"it could not be read ({_reason(exc)})") from None
    except ValueError as exc:
        raise ResultsRefused(str(exc)) from None
    try:
        record = build_record(parsed, digest)
    except RecursionError:
        raise ResultsRefused("it nests too deeply to be read") from None
    except ValueError as exc:
        raise ResultsRefused(str(exc)) from None
    if record["checkpoint_digest"] != checkpoint_sha256:
        raise ResultsRefused("it measured another checkpoint than the one it is listed for")
    named = RUN_ID_PATTERN.fullmatch(run_dir.name)
    if named is None or named.group(1) != checkpoint_sha256[:12]:
        raise ResultsRefused("its run is not named for the checkpoint it measured")
    try:
        block = cohort_version_block(version)
    except ValueError as exc:
        raise ResultsRefused(str(exc)) from None
    held = parsed["manifest"]["cohort_version"]
    if held != block:
        fields = sorted(field for field in set(held) | set(block)
                        if held.get(field) != block.get(field))
        raise ResultsRefused(f"it records another data version than the one it is kept under, "
                             f"differing in: {', '.join(fields)}")
    file, sha256 = _output(parsed)
    del parsed
    path = run_dir / file
    try:
        size = os.lstat(path).st_size
        check_member(path, within=run_dir, size=size, sha256=sha256, shown=file)
    except FileNotFoundError:
        raise ResultsRefused(f"its {file} is not there") from None
    except PackageRefused as exc:
        check = exc.words.split(": ", 1)[-1] if exc.state == "differs" else exc.words
        raise ResultsRefused(f"its {file} is not the file it names: {check}") from None
    except OSError as exc:
        raise ResultsRefused(f"its {file} could not be read ({_reason(exc)})") from None
    if binding is not None:
        try:
            verify_cohort_binding(version.manifest, binding[0], binding[1])
        except CohortBindingMismatch as exc:
            raise ResultsRefused(f"its data version was mapped against another graph than the "
                                 f"workspace's ({', '.join(exc.roles)} differ)") from None
    try:
        report_size = os.stat(report).st_size
    except OSError as exc:
        raise ResultsRefused(f"it could not be read ({_reason(exc)})") from None
    return {"record": record, "report_sha256": digest, "report_size": report_size,
            "output": {"file": file, "sha256": sha256, "size": size}}


# =============================================================================
# Export: what is gathered (I.2.3)
# =============================================================================
@dataclass(frozen=True)
class ResultCopy:
    """One file of the test results an export copies: its path in the
    package, its file here, the folder it must lie in when opened (the
    registry), its size and the digest its reader gave, and the carried
    checkpoint whose report it is (None for a data version's file)."""

    path: str
    source: Path
    within: Path
    size: int
    sha256: str
    checkpoint_sha256: Optional[str]


@dataclass(frozen=True)
class Gathered:
    """What `gather` found: the record's ``results`` block (None when nothing
    travels), the files to copy sorted by package path, the bytes of each
    carried checkpoint's reports and of each data version's files (so a
    form's bytes follow the ancestors box: a version goes when a carried
    checkpoint's report was measured on it), and what stays by cause:
    ``unchecked`` (a report, or a version's report, that failed its check,
    counted after it was read) and ``not_kept`` (a ledger record of a carried
    checkpoint whose report the registry does not keep, never read)."""

    results: Optional[Results]
    copies: Tuple[ResultCopy, ...]
    bytes_by_checkpoint: Mapping[str, int]
    version_bytes: Mapping[str, int]
    staying: Mapping[str, int]


def _ledger_of(checkpoint: Path, ledgers: Dict[Path, Optional[Dict[str, Any]]]
               ) -> Tuple[Path, Optional[Dict[str, Any]]]:
    """The ledger beside `checkpoint`'s resolved path (registration's place,
    registration.py:355-360), read once per path by `read_ledger`; None when
    it cannot be read, which is logged."""
    path = Path(checkpoint).resolve().parent / LEDGER_FILENAME
    if path not in ledgers:
        try:
            ledgers[path] = read_ledger(path)[0]
        except (OSError, ValueError) as exc:
            logger.warning("The ledger %s cannot be read, so no test result of its checkpoints "
                           "is said as registered: %s", path, exc)
            ledgers[path] = None
    return path, ledgers[path]


def _registered(ledger: Optional[Dict[str, Any]], run_id: str, cohort_sha256: str,
                checkpoint_sha256: str, report_sha256: str) -> bool:
    """Whether `ledger` holds this run's record with these report bytes."""
    if ledger is None:
        return False
    found = find_run(ledger, run_id, cohort_sha256, checkpoint_sha256)
    return found.record is not None and \
        found.record.get("source_artifact_digest") == report_sha256


def _version_files(version: CohortVersionRead) -> List[Tuple[str, str]]:
    """A version's own files, ``(name, sha256)``: its ``cohort.json`` at the
    digest of the read `resolve_version` parsed, and each file it keeps in the
    version at the digest it binds (`kept_contents` compares them)."""
    return [(VERSION_MANIFEST, version.identity.sha256)] + [
        (state.reference.file, state.reference.sha256)
        for state in kept_contents(version).files]


def _verified(version: CohortVersionRead) -> bool:
    """Whether a version's own files are the bytes its record binds
    (`kept_contents` reads ``verified``), none of them a link, which a copy
    would refuse (`copy_member`)."""
    return kept_contents(version).state == VERIFIED and not any(
        (version.directory / name).is_symlink() for name, _sha256 in _version_files(version))


def _version_copies(root: Path, version: CohortVersionRead, label: str) -> List[ResultCopy]:
    """A verified version's files (`_version_files`) as copies."""
    files = _version_files(version)
    copies = []
    for name, sha256 in files:
        source = version.directory / name
        size = os.stat(source).st_size
        if size > (RESULT_RECORD_MAX_BYTES if name == VERSION_MANIFEST else MEMBER_MAX_BYTES):
            raise ResultsRefused(_VERSION_TOO_LARGE.format(label=label))
        copies.append(ResultCopy(f"{_RESULTS}/{label}/{name}", source, root, size, sha256, None))
    return copies


def gather(registry: Path, checkpoints: Mapping[str, Path], *,
           binding: Optional[Tuple[Mapping[str, str], str]] = None) -> Gathered:
    """**The test results of the carried checkpoints, and what stays** (I.2.3).

    `checkpoints` maps each carried checkpoint's digest to its file here.
    For each version `list_versions` reads (its ``cohort.json``, nothing
    else), its runs by name only (`list_report_runs`, which reads no file):
    a run named for none of the carried digests is never opened. Each run
    named for one, holding a ``report.json``, is judged: its version's own
    files must read ``verified`` (`kept_contents`, once per version), then
    `check_result` with `binding`. Then whether it is registered: a record of
    that run, version and checkpoint whose report digest is the one read, in
    the ledger beside the checkpoint (`find_run`); a ledger that cannot be
    read says no, logged. A ledger record of a carried checkpoint naming a run
    the registry does not keep is ``not_kept``, never read.

    Nothing under the registry is opened but the versions' ``cohort.json``,
    the runs named for a carried checkpoint, the files of the versions they
    were measured on and the ledgers beside the carried checkpoints: never a
    usage history, notes, a mark, a lock or ``sources/`` (I.7.2 item 5).

    Called by the export's child with the workspace's binding, so its count is
    final, and by the service's plan without one (lanes Q3 and Q5).

    Raises:
        ResultsRefused: a version that would travel has a name a drive cannot
            hold, or a file larger than a package takes (I.2.5), in the words
            said after "Not exported: ".
        RegistryRefused: the registry, or its ``versions/``, is refused.
    """
    root = validate_registry(registry)
    carried = {digest: Path(path) for digest, path in checkpoints.items()}
    by_prefix: Dict[str, List[str]] = {}
    for digest in carried:
        by_prefix.setdefault(digest[:12], []).append(digest)
    versions: List[ResultVersion] = []
    reports: List[ResultReport] = []
    copies: List[ResultCopy] = []
    by_checkpoint: Dict[str, int] = dict.fromkeys(carried, 0)
    version_bytes: Dict[str, int] = {}
    staying = {"unchecked": 0, "not_kept": 0}
    seen: set = set()
    ledgers: Dict[Path, Optional[Dict[str, Any]]] = {}

    for listed in list_versions(root):
        version = listed.version
        if version is None:
            continue
        try:
            runs = list_report_runs(version)
        except RegistryRefused:
            continue
        named = []
        for run in runs:
            match = RUN_ID_PATTERN.fullmatch(run.run_id)
            if run.directory is not None and match and match.group(1) in by_prefix:
                named.append((run, by_prefix[match.group(1)]))
        verified: Optional[bool] = None
        found: List[Tuple[str, Any, Dict[str, Any]]] = []
        for run, digests in named:
            path = run.directory / REPORT_FILE
            if not os.path.lexists(path):
                continue  # an interrupted run, passed over as the store's scan does
            seen.add((version.identity.sha256, run.run_id))
            if verified is None:
                verified = _verified(version)
            checked = None
            for digest in digests if verified else ():
                try:
                    checked = (digest, check_result(version, path, report_sha256=None,
                                                    checkpoint_sha256=digest, binding=binding))
                    break
                except ResultsRefused:
                    continue
            if checked is None:
                staying["unchecked"] += 1
                continue
            found.append((run.run_id, run.directory, {"digest": checked[0], **checked[1]}))
        if not found:
            continue
        label = listed.label
        if package_name_problem(label) is not None:
            raise ResultsRefused(_BAD_LABEL.format(label=label))
        for run_id, _run_dir, checked in found:
            if checked["report_size"] > RESULT_RECORD_MAX_BYTES or \
                    checked["output"]["size"] > MEMBER_MAX_BYTES:
                raise ResultsRefused(_REPORT_TOO_LARGE.format(run_id=run_id))
        version_copies = _version_copies(root, version, label)
        copies += version_copies
        version_bytes[label] = sum(copy.size for copy in version_copies)
        versions.append(ResultVersion(label, version.kind, version.identity.sha256))
        for run_id, run_dir, checked in found:
            digest, output = checked["digest"], checked["output"]
            _, ledger = _ledger_of(carried[digest], ledgers)
            reports.append(ResultReport(label, run_id, checked["report_sha256"], digest,
                                        _registered(ledger, run_id, version.identity.sha256,
                                                    digest, checked["report_sha256"])))
            copies.append(ResultCopy(f"{_RESULTS}/{label}/{run_id}/{REPORT_FILE}",
                                     run_dir / REPORT_FILE, root, checked["report_size"],
                                     checked["report_sha256"], digest))
            copies.append(ResultCopy(f"{_RESULTS}/{label}/{run_id}/{output['file']}",
                                     run_dir / output["file"], root, output["size"],
                                     output["sha256"], digest))
            by_checkpoint[digest] += checked["report_size"] + output["size"]

    for digest, checkpoint in carried.items():
        _, ledger = _ledger_of(checkpoint, ledgers)
        if ledger is None:
            continue
        records = ledger.get("records") if isinstance(ledger.get("records"), list) else []
        for record, identity in zip(records, record_identities(ledger), strict=True):
            if (isinstance(record, dict) and record.get("checkpoint_digest") == digest
                    and identity.run_id is not None
                    and (record.get("cohort_digest"), identity.run_id) not in seen):
                staying["not_kept"] += 1

    results = None
    if reports:
        results = Results(tuple(sorted(versions, key=lambda v: v.label)),
                          tuple(sorted(reports, key=lambda r: (r.label, r.run_id))))
    return Gathered(results, tuple(sorted(copies, key=lambda copy: copy.path)), by_checkpoint,
                    version_bytes, staying)


# =============================================================================
# Import: judged against the registry (I.3.4)
# =============================================================================
@dataclass(frozen=True)
class _Judged:
    """Each version as ``add``, ``here`` or ``not_added``; each run as
    `_TO_ADD`, `_ALREADY_HERE` or `_NOT_ADDED`; the words of each version or
    run not added (by label, or ``label/run_id``); and the versions here."""

    versions: Dict[str, str]
    runs: Dict[Tuple[str, str], str]
    why: Dict[str, str]
    here: Dict[str, CohortVersionRead]


def _output_member(members: Mapping[str, Member], label: str, run_id: str) -> Optional[Member]:
    for name in _OUTPUTS.values():
        member = members.get(f"{_RESULTS}/{label}/{run_id}/{name}")
        if member is not None:
            return member
    return None


def _run_here(version: CohortVersionRead, report: ResultReport,
              members: Mapping[str, Member]) -> Tuple[str, Optional[str]]:
    """A run of the package against the version here (the same version), and
    the words of a run not added (None for the others): `_TO_ADD` when no run
    of its id is here; `_ALREADY_HERE` when one is with the same report bytes
    (read against the record's digest) and output bytes (hashed against the
    listed ones); else `_NOT_ADDED`, said by its cause (review Q2-R5): another
    run of this id (other bytes), the version's report store refused (a link
    that takes ``reports/`` out of the registry), or the run here that cannot
    be read (a link out of the store, a file that cannot be opened)."""
    label, run_id = report.label, report.run_id
    try:
        reports = report_store_directory(version, done="Nothing is read from there.")
    except RegistryRefused as exc:
        return _NOT_ADDED, _STORE_UNUSABLE.format(label=label, why=_reason(exc))
    if reports is None or not os.path.lexists(reports / run_id):
        return _TO_ADD, None
    other = _OTHER_RUN.format(label=label, run_id=run_id)
    try:
        run_dir = report_run_directory(reports, run_id)
        read_report(run_dir / REPORT_FILE, report.report_sha256)
        output = _output_member(members, label, run_id)
        if output is None:
            return _NOT_ADDED, other
        name = output.path.rsplit("/", 1)[1]
        check_member(run_dir / name, within=run_dir, size=output.size, sha256=output.sha256,
                     shown=name)
    except _NotTheExpectedBytes:
        return _NOT_ADDED, other
    except PackageRefused as exc:
        if exc.state == "differs":
            return _NOT_ADDED, other
        return _NOT_ADDED, _RUN_UNREAD.format(label=label, run_id=run_id, why=_reason(exc))
    except (RegistryRefused, OSError, ValueError) as exc:
        return _NOT_ADDED, _RUN_UNREAD.format(label=label, run_id=run_id, why=_reason(exc))
    return _ALREADY_HERE, None


def _judge(root: Path, results: Results, members: Mapping[str, Member]) -> _Judged:
    """**Each version and run of the package against the registry** (I.3.4):
    no version of the label here, ``add`` (with all its runs); the same
    version here (its ``cohort.json`` digest) whose files verify, ``here``,
    each run judged by `_run_here`; the same version here that does not
    verify, or another one, or a folder that is no version (an interrupted
    import), ``not_added`` with its runs, in words. Reads the registry's
    versions of the package's labels (each ``cohort.json`` against the
    record's digest, then its files hashed by `kept_contents`) and, of a
    version here, its runs of the package's ids (`_run_here`: the report
    read, the output hashed)."""
    versions: Dict[str, str] = {}
    why: Dict[str, str] = {}
    here: Dict[str, CohortVersionRead] = {}
    for version in results.versions:
        label = version.label
        if not os.path.lexists(root / VERSIONS_DIR / label):
            versions[label] = "add"
            continue
        try:
            held = resolve_version(root, label, expected_sha256=version.manifest_sha256)
        except (ValueError, OSError):
            versions[label] = "not_added"
            why[label] = _OTHER_DATA.format(label=label)
            continue
        if kept_contents(held).state != VERIFIED:
            versions[label] = "not_added"
            why[label] = _NOT_VERIFIED_HERE.format(label=label)
            continue
        versions[label] = "here"
        here[label] = held
    runs: Dict[Tuple[str, str], str] = {}
    for report in results.reports:
        key = (report.label, report.run_id)
        state = versions[report.label]
        if state == "here":
            runs[key], words = _run_here(here[report.label], report, members)
            if words is not None:
                why[f"{report.label}/{report.run_id}"] = words
        else:
            runs[key] = _TO_ADD if state == "add" else _NOT_ADDED
    return _Judged(versions, runs, why, here)


def _to_stage(members: Mapping[str, Member]) -> List[Member]:
    """The members an import copies into its staging, by path: **every**
    ``results/`` member the record lists, whatever the registry will keep
    (the owner's decision 6, "if there is a problem, this import fails";
    review Q2-R4, lane Q3, 2026-12-02): each version and report is checked by
    the registry's own readers whether it is added, here already or cannot
    be kept, so a result that fails its check fails the import either way.
    Their bytes are the room the check needs in the registry (`stage`,
    `preview`)."""
    return sorted((member for member in members.values()
                   if member.path.startswith(f"{_RESULTS}/")), key=lambda member: member.path)


def _staged_path(path: str) -> str:
    """Where a ``results/`` member is in the staging registry (I.3.3):
    ``versions/<label>/<file>`` or ``versions/<label>/reports/<run_id>/<file>``."""
    parts = path.split("/")
    if len(parts) == 3:
        return f"{VERSIONS_DIR}/{parts[1]}/{parts[2]}"
    return f"{VERSIONS_DIR}/{parts[1]}/{REPORTS_DIR}/{parts[2]}/{parts[3]}"


def _free_bytes(root: Path) -> Optional[int]:
    try:
        return shutil.disk_usage(root).free
    except OSError:
        return None


@dataclass(frozen=True)
class ResultsPreview:
    """What an import would do with a package's test results (I.3.8):
    each report as ``(label, run_id, state)``, `_TO_ADD`, `_ALREADY_HERE` or
    `_NOT_ADDED`; each version as ``(label, state)``, ``to_add``, ``here`` or
    ``not_added``; the words of each version or run not added (by label, or
    ``label/run_id``); the bytes the import would write under the registry
    (its staging, on the registry's disk: every test result the record
    carries, each checked there whether it is added or not, `_to_stage`);
    and the bytes free there (None when they cannot be told)."""

    states: Tuple[Tuple[str, str, str], ...]
    versions: Tuple[Tuple[str, str], ...]
    causes: Mapping[str, str]
    need_bytes: int
    free_bytes: Optional[int]


def preview(registry: Path, results: Results, members: Mapping[str, Member]) -> ResultsPreview:
    """**A package's test results against this registry, for the import's
    preview** (I.3.8), by the judgement the import makes (`_judge`), so the
    preview says what the job will do. Of the registry it reads each label's
    version here by `resolve_version` (its ``cohort.json`` against the
    record's digest) and hashes that version's own files (`kept_contents`,
    to tell ``here`` from a version that does not verify); for each of the
    package's runs whose id is in such a version, it reads that run's
    ``report.json`` against the record's digest and hashes its kept output
    against the listed one (`_run_here`, to tell ``already_here`` from
    another run of the id): more than I.3.8's `resolve_version` and
    `list_report_runs`, whose names alone cannot tell them apart. Nothing
    else under the registry is read; nothing on the drive is opened (the
    package's side is the record's words, `members` its files by path).
    Called by the service's preview (`src.api.services.packages`, lane Q5),
    only when a record holds results.

    Raises:
        RegistryRefused: the registry is refused.
    """
    root = validate_registry(registry)
    judged = _judge(root, results, members)
    shown = {"add": "to_add", "here": "here", "not_added": "not_added"}
    return ResultsPreview(
        tuple((r.label, r.run_id, judged.runs[(r.label, r.run_id)]) for r in results.reports),
        tuple((v.label, shown[judged.versions[v.label]]) for v in results.versions),
        dict(judged.why),
        sum(member.size for member in _to_stage(members)),
        _free_bytes(root))


# =============================================================================
# Import: the staging, its copies and its checks (I.3.1, I.3.3)
# =============================================================================
def _remove_if_empty(directory: Path) -> None:
    try:
        directory.rmdir()
    except OSError:
        pass


@contextmanager
def owned_staging(registry: Path, job_id: str) -> Iterator[Path]:
    """**The import's own staging in the registry**, ``<registry>/.incoming/
    <job_id>`` (I.3.1, S6): made on entry (``.incoming`` too, when absent),
    and removed on every way out with ``.incoming`` when it is empty, as the
    export's and a reused workspace's stagings are. On the registry's own
    disk, so a staged version is renamed into place in one step. A runner job
    also lists it among its owned paths; an import run by hand relies on this.
    Opened around the import's results, from staging to commit
    (`src.evaluation.package_transfer`, lane Q3).

    Raises:
        ValueError: `job_id` is not a plain name.
        RegistryRefused: the registry, or its ``.incoming``, is refused (a link,
            or something that is not a folder: a file, a link leading nowhere),
            or overlaps a folder the registry is kept apart from (the write
            rule).
        FileExistsError: the staging is there already (only then); it is not
            touched.
    """
    problem = plain_name_problem(job_id) if isinstance(job_id, str) else "it is not text"
    if problem is not None:
        raise ValueError(f"the job id is not a plain name: {problem}")
    root = validate_registry(registry)
    incoming = root / INCOMING
    # The write rule (2026-12-16; `job_progress.job_write_apart`), before the
    # staging is made: a registry that overlaps the source files or transfer
    # folder set takes no test results.
    from src.config.deployment_settings import KEY_REGISTRY
    from src.config.server_settings import DirectoryRefused
    from src.utils.job_progress import job_write_apart

    try:
        job_write_apart(KEY_REGISTRY, incoming, what="The test results' staging")
        # *Fix round 2 of the write rule, F9 (2026-12-16):* and ``versions/``, where
        # the commit renames a new version and adds a run to one here, before the
        # staging is made: a folder mounted whole there is seen before anything of
        # the import is published, not only when a run's report store is made.
        job_write_apart(KEY_REGISTRY, root / VERSIONS_DIR, what="The test results' versions")
    except DirectoryRefused as exc:
        raise RegistryRefused(f"{exc} Nothing was written.") from None
    try:
        incoming.mkdir(exist_ok=True)
    except FileExistsError:
        # Its name is held by something that is not a folder: a registry this
        # job cannot stage in, not a staging there already (review Q3-R5,
        # lane Q3, 2026-12-02).
        raise RegistryRefused(f"{incoming} is not a folder. Replace it with a folder. Nothing "
                              "was written.") from None
    if incoming.resolve() != incoming:
        raise RegistryRefused(f"{incoming} is a link: a staging through it could lie outside "
                              "the registry. Replace it with a folder. Nothing was written.")
    staging = incoming / job_id
    try:
        staging.mkdir()
    except BaseException:
        _remove_if_empty(incoming)
        raise
    try:
        yield staging
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        _remove_if_empty(incoming)


@dataclass(frozen=True)
class Staged:
    """The test results an import staged and checked (`stage`): its staging;
    each version as ``add``, ``here`` or ``not_added``; each run as
    ``to_add``, ``already_here`` or ``not_added``; and the words of each
    version or run not added, by label or ``label/run_id``."""

    staging: Path
    versions: Mapping[str, str]
    runs: Mapping[Tuple[str, str], str]
    why: Mapping[str, str]


def _sentence(text: str) -> str:
    """`text` without its one closing full stop, for a sentence that adds its own."""
    text = text.rstrip()
    return text[:-1] if text.endswith(".") and not text.endswith("...") else text


def _without(text: str, staging: Path) -> str:
    """A reader's words without this server's staging path: a file in it is
    named by its place in the registry (``versions/<label>/…``)."""
    return text.replace(f"{staging}{os.sep}", "").replace(str(staging), "the staging")


def _failed(path: str, words: str) -> ResultsRefused:
    return ResultsRefused(f"{_FAILED}: {path}: {_sentence(words)}.")


def _checked_version(staging: Path, version: ResultVersion,
                     members: Mapping[str, Member]) -> CohortVersionRead:
    """I.3.3 checks 1 to 3 of one staged version, by the registry's readers on
    the staging only: its ``cohort.json`` at the listed digest
    (`resolve_version` compares before it decodes); exactly the files its
    record binds in the version (`version_references`, ``IN_VERSION``); and
    those files' bytes (`kept_contents`)."""
    label = version.label
    manifest_path = f"{_RESULTS}/{label}/{VERSION_MANIFEST}"
    try:
        staged = resolve_version(staging, label, expected_sha256=version.manifest_sha256)
    except CohortVersionChanged:
        raise _failed(manifest_path, _CHECKSUM) from None
    except ValueError as exc:
        raise _failed(manifest_path, _without(str(exc), staging)) from None
    bound = {VERSION_MANIFEST} | {ref.file for ref in version_references(staged)
                                  if ref.kept == IN_VERSION}
    listed = {path.split("/")[2] for path in members
              if path.startswith(f"{_RESULTS}/{label}/") and path.count("/") == 2}
    unbound, unlisted = sorted(listed - bound), sorted(bound - listed)
    if unbound:
        raise _failed(f"{_RESULTS}/{label}/{unbound[0]}",
                      "its data version's record does not bind it")
    if unlisted:
        raise _failed(f"{_RESULTS}/{label}/{unlisted[0]}",
                      "its data version's record binds it, and the package does not list it")
    kept = kept_contents(staged)
    if kept.state != VERIFIED:
        bad = next(state for state in kept.files if state.state != VERIFIED)
        raise _failed(f"{_RESULTS}/{label}/{bad.reference.file}", bad.reason)
    return staged


def stage(manifest: Manifest, package: Path, staging: Path, registry: Path, *,
          bound: Mapping[str, str], dataset_record_sha256: str, checkpoints: Collection[str],
          device_ok: Callable[[], bool], advance: Callable[[int], None]) -> Staged:
    """**Stage and check a package's test results** (I.3.1 step 4, I.3.3,
    I.3.4), before anything is published.

    1. Each version and run judged against `registry` (`_judge`): what the
       registry cannot keep is ``not_added``, with its words (▲, decision 4).
    2. The bytes of every test result the record carries (`_to_stage`) plus
       `MIN_FREE_BYTES` must be free on the registry's disk; short, every
       result to add is ``not_added`` ("needs … free in the results
       registry"), and nothing is copied or checked (I.3.5): the one case
       in which a carried result is not checked.
    3. **Every** result is copied from `package` (its resolved folder) into
       `staging` (`owned_staging`) with `copy_member` against its listed size
       and digest, whether it will be added or not (the owner's decision 6;
       review Q2-R4, lane Q3, 2026-12-02); `device_ok` is asked before each
       member and `advance` told each piece.
    4. The checks, by the registry's readers on the staging only, of every
       version and report the record carries, one already here or one this
       registry cannot keep too: each version (`_checked_version`, checks 1
       to 3), then each of its reports, `check_result` with the binding of
       the workspace this import goes into (`bound`,
       `dataset_record_sha256`; check 4), and its checkpoint one this import
       adds or finds here (`checkpoints`; check 5). A failure of any fails
       the import. `commit` then publishes only what is to be added.

    Called by the import job (`src.evaluation.package_transfer`, lane Q3) when
    it was given a registry, inside `owned_staging`.

    Raises:
        ResultsRefused: a check fails (the import fails, nothing is added), in
            the words said after "Not imported: " (I.3.7).
        PackageRefused: a member's bytes are not the ones listed, or it is a
            link or not a file (`copy_member`).
        OSError: a copy failed; ``ENODEV`` when `device_ok` said the drive is
            gone. The caller words both, as it words its other copies.
    """
    results = manifest.results
    staging = Path(staging)
    if results is None:
        return Staged(staging, {}, {}, {})
    root = validate_registry(registry)
    package = Path(package).resolve()
    members = {member.path: member for member in manifest.members
               if member.path.startswith(f"{_RESULTS}/")}
    judged = _judge(root, results, members)
    versions, runs, why = dict(judged.versions), dict(judged.runs), dict(judged.why)
    to_stage = _to_stage(members)
    need = sum(member.size for member in to_stage)
    free = _free_bytes(root)
    if to_stage and free is not None and free < need + MIN_FREE_BYTES:
        words = _NO_SPACE.format(need=size_words(need + MIN_FREE_BYTES), free=size_words(free))
        for key, state in runs.items():
            if state == _TO_ADD:
                runs[key] = _NOT_ADDED
                why.setdefault(key[0], words)
        for label, state in versions.items():
            if state == "add":
                versions[label] = "not_added"
        return Staged(staging, versions, runs, why)

    for member in to_stage:
        if not device_ok():
            raise OSError(errno.ENODEV, "the drive was removed or replaced")
        target = staging / _staged_path(member.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        copy_member(package / member.path, target, within=package, size=member.size,
                    sha256=member.sha256, advance=advance, shown=member.path)

    for version in results.versions:
        staged = _checked_version(staging, version, members)
        for report in results.reports:
            if report.label != version.label:
                continue
            shown = f"{_RESULTS}/{report.label}/{report.run_id}/{REPORT_FILE}"
            path = staging / _staged_path(shown)
            try:
                check_result(staged, path, report_sha256=report.report_sha256,
                             checkpoint_sha256=report.checkpoint_sha256,
                             binding=(bound, dataset_record_sha256))
            except ResultsRefused as exc:
                raise _failed(shown, _without(exc.words, staging)) from None
            if report.checkpoint_sha256 not in checkpoints:
                raise _failed(shown, "it measured a checkpoint this import neither adds nor "
                                     "finds here")
    return Staged(staging, versions, runs, why)


# =============================================================================
# Import: publishing, in order (I.3.6)
# =============================================================================
def _joined(*words: Optional[str]) -> Optional[str]:
    said = [text for text in words if text]
    return "; ".join(said) if said else None


def _usage(version: CohortVersionRead, report: ResultReport, *, package: str,
           manifest: Manifest, at: datetime) -> Optional[str]:
    """The ``imported`` entry of one report in `version`'s usage history, or
    the words of why it could not be written (a failed write, its lock busy):
    the run stays published with its mark."""
    try:
        record_import(version, run_id=report.run_id, report_sha256=report.report_sha256,
                      checkpoint_sha256=report.checkpoint_sha256, package=package,
                      manifest_sha256=manifest.sha256, revision=manifest.revision, at=at)
    except (OSError, ValueError) as exc:
        return _USAGE_NOT_WRITTEN.format(words=_sentence(str(exc)))
    return None


def _registration(root: Path, report: ResultReport, checkpoint: Path) -> Optional[str]:
    """Register one report this import added (I.3.6 step 5) beside this
    server's file of its checkpoint by `register_report`, unchanged,
    ``environ`` left None, so its own check compares the report's registry
    with the deployment's; or the words of why it is kept and not
    registered."""
    path = root / VERSIONS_DIR / report.label / REPORTS_DIR / report.run_id / REPORT_FILE
    try:
        register_report(path, checkpoint=checkpoint)
    except NotFromTheDeploymentRegistry:
        return _NOT_DEPLOYMENT
    except RegistrationRefused as exc:
        return _NOT_REGISTERED.format(words=_sentence(str(exc)))
    return None


def _held_here(report: ResultReport, cohort_sha256: str, checkpoint: Optional[Path]) -> bool:
    """Whether the ledger beside this server's file of the report's checkpoint
    holds the run with these bytes; True when no file is named (nothing is
    said of a ledger not read)."""
    if checkpoint is None:
        return True
    _, ledger = _ledger_of(checkpoint, {})
    return ledger is None or _registered(ledger, report.run_id, cohort_sha256,
                                         report.checkpoint_sha256, report.report_sha256)


def commit(staged: Staged, registry: Path, manifest: Manifest, *, package: str,
           files: Mapping[str, Path], at: Optional[datetime] = None
           ) -> Tuple[Tuple[str, str, str, Optional[str]], ...]:
    """**Publish the staged test results** (I.3.6), after the model's own
    publish, in order:

    1. each staged run gains its mark (`write_imported`: the package's name
       `package`, its record's digest, the exporting server's revision) before
       any rename, so every published imported run arrives with it; a run
       whose checkpoint has no file here (`files`: its model was not added,
       a run of its name having appeared at the model's publish) is not
       added, its staged copy removed first, so no result is added without
       its model (I.3.3 check 5; review Q3-R6, lane Q3, 2026-12-02: it was
       added, "kept, not registered");
    2. each version to add: its staged usage history gains one ``imported``
       entry per report (`record_import`), then `publish_staged` renames it
       into place without replacing anything;
    3. each run to add to a version here: `publish_staged`, then its
       ``imported`` entry in that version's usage history; one that cannot be
       written leaves the run published with its mark, said;
    4. each report it added that the exporter registered: `register_report`
       beside this server's file of its checkpoint (`files`, by digest).
       A result already here keeps its registration state; when the exporter
       had registered it and the ledger here does not hold it, it says so.

    A rename that meets something (``EEXIST``) is judged again: the same
    bytes are ``already_here``, anything else ``not_added``. Returns one row
    per report of the record, ``(label, run_id, state, why)``, state
    ``added``, ``already_here`` or ``not_added``, `why` the words (None when
    there are none). Nothing here fails the import (exit 0). Called by the
    import job after ``PUBLISHED`` (`src.evaluation.package_transfer`, lane
    Q3); `at` is the time recorded (now when omitted).
    """
    results = manifest.results
    if results is None:
        return ()
    root = validate_registry(registry)
    staging = Path(staged.staging)
    when = at if at is not None else datetime.now(timezone.utc)
    reports = {(r.label, r.run_id): r for r in results.reports}
    sha_of = {v.label: v.manifest_sha256 for v in results.versions}
    outcome: Dict[Tuple[str, str], Tuple[str, Optional[str]]] = {}
    for key, state in staged.runs.items():
        if state != _TO_ADD:
            outcome[key] = (state, staged.why.get(f"{key[0]}/{key[1]}") or
                            staged.why.get(key[0]))

    marked: List[Tuple[str, str]] = []
    for key, state in staged.runs.items():
        if state != _TO_ADD:
            continue
        report = reports[key]
        run_dir = staging / VERSIONS_DIR / key[0] / REPORTS_DIR / key[1]
        if report.checkpoint_sha256 not in files:
            shutil.rmtree(run_dir, ignore_errors=True)
            outcome[key] = (_NOT_ADDED, _MODEL_NOT_ADDED.format(label=key[0], run_id=key[1]))
            continue
        try:
            write_imported(run_dir, package=package, manifest_sha256=manifest.sha256,
                           report_sha256=report.report_sha256,
                           checkpoint_sha256=report.checkpoint_sha256,
                           revision=manifest.revision, at=when)
        except (OSError, ValueError) as exc:
            shutil.rmtree(run_dir, ignore_errors=True)
            outcome[key] = (_NOT_ADDED, _NO_MARK.format(label=key[0], run_id=key[1],
                                                        why=_reason(exc)))
            continue
        marked.append(key)

    into_here: List[Tuple[str, str]] = []
    for label, state in staged.versions.items():
        keys = [key for key in marked if key[0] == label]
        if not keys:
            continue
        if state != "add":
            into_here += keys
            continue
        problem = None
        try:
            staged_version = resolve_version(staging, label)
            for key in keys:
                problem = _joined(problem, _usage(staged_version, reports[key], package=package,
                                                  manifest=manifest, at=when))
            publish_staged(staging, root, label)
        except FileExistsError:
            into_here += keys  # a version of this label appeared: judged again below
            continue
        except (OSError, ValueError) as exc:
            for key in keys:
                outcome[key] = (_NOT_ADDED, _NOT_PLACED.format(label=label, why=_reason(exc)))
            continue
        for key in keys:
            outcome[key] = ("added", problem)

    for label in sorted({key[0] for key in into_here}):
        keys = [key for key in into_here if key[0] == label]
        try:
            here = resolve_version(root, label, expected_sha256=sha_of[label])
        except (OSError, ValueError):
            for key in keys:
                outcome[key] = (_NOT_ADDED, _OTHER_DATA.format(label=label))
            continue
        if kept_contents(here).state != VERIFIED:
            for key in keys:
                outcome[key] = (_NOT_ADDED, _NOT_VERIFIED_HERE.format(label=label))
            continue
        for key in keys:
            try:
                publish_staged(staging, root, label, key[1])
            except FileExistsError:
                state, words = _run_here(here, reports[key], {
                    member.path: member for member in manifest.members})
                outcome[key] = ((_ALREADY_HERE, None) if state == _ALREADY_HERE else
                                (_NOT_ADDED, words or _OTHER_RUN.format(label=label,
                                                                        run_id=key[1])))
                continue
            except (OSError, ValueError) as exc:
                outcome[key] = (_NOT_ADDED, _NOT_PLACED.format(label=label, why=_reason(exc)))
                continue
            outcome[key] = ("added", _usage(here, reports[key], package=package,
                                            manifest=manifest, at=when))

    for key, (state, why) in list(outcome.items()):
        report = reports[key]
        if not report.registered:
            continue
        checkpoint = files.get(report.checkpoint_sha256)
        if state == "added":  # only a run whose checkpoint has a file here is added
            outcome[key] = (state, _joined(why, _registration(
                root, report, files[report.checkpoint_sha256])))
        elif state == _ALREADY_HERE and not _held_here(report, sha_of[key[0]], checkpoint):
            outcome[key] = (state, _joined(why, _REGISTERED_ELSEWHERE))
    return tuple((r.label, r.run_id, *outcome[(r.label, r.run_id)]) for r in results.reports)
