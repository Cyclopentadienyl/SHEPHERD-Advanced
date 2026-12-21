"""
The package format: a plain folder that carries a workspace and its models
=========================================================================
`docs/working/packages/SPEC.md` §A (the judge's synthesis, 2026-12-01; the owner
approved the feature the same day). A **package** is a plain folder a data job
writes into the transfer folder (usually a USB drive's) and another server's
data job reads from there. No package byte passes through the browser, and
nothing in a package is trusted: every file is copied into staging the server
owns, against the digest its record lists, and only then read by the reader
that already checks it (the workspace's, the checkpoint's, a source's).

::

    <package name>/
      shepherd-package.json                  the record, written last
      workspace/<the 8 files the split manifest binds>, workspace_build.json (when the
                workspace has one), derived/gene_fixture/<record and 2 splits> (when it has one)
      runs/<layout>/<run>/checkpoints/<file>.pt, runs/<layout>/<run>/logs/<progress and train logs>
      sources/<canonical name>               the four files kg.provenance.json names
      results/<label>/<version file>, results/<label>/<run_id>/<report and its output>
                                             (a model package's test results, only when ticked)

**One allow-list, from the code that names each file** (A.2, A.7, I.1.3). The
workspace's names are the split manifest's (`GRAPH_ARTIFACTS`,
`MANIFEST_FILENAME`, the dataset record `PROVENANCE_FILENAME` and the
``<split>_samples.json`` of the fixture's splits, which are the workspace's,
`task_fixture.FIXTURE_SPLITS`), the build record's, the fixture's
(`FIXTURE_DIR`, `FIXTURE_RECORD`), the run layout's
(`checkpoint_paths.RUN_LAYOUT_KEYS` and its directory names) and the source
store's (`CANONICAL_NAMES`). The results registry's names
(`VERSION_FILES`, `REPORT_FILE`, `OUTPUT_FILES`, `RUN_ID_PATTERN`; I.1.6) are
restated here, since this layer may not import the registry, and
`tests/unit/test_package_format.py` pins each equal to its source. Nothing
else can be listed: no run's ``config.yaml`` or ``graph_split.pt``, no
ledger, usage history, notes, mark or lock file, no supplied version's case
source (owner rule 5, D7, and decision 2 of 2026-12-02; the import contract
keeps this module from importing the registry, the report stores, the
ledger or registration; the browser uploads it also named were retired on
2026-12-02). And a record lists a ``results/`` member
only for a version or report its ``results`` block names (I.1.5, check 8),
so a record whose ``results`` is null carries no test result at all. Only
the run logs' two names are written here, because the training callbacks
that write them (`src.training.callbacks`) sit above this layer.

**The record** (A.3, A.4, I.1) is UTF-8 JSON in one canonical form
(`encode_manifest`), read by `read_manifest`: bounded to 1 MB before any
parse, its SHA-256 taken over the bytes read (the record's identity, which a
preview and a job bind to), parsed strictly (`plain_data.strict_json`), and
then held to exact key sets, the allow-list, size caps by kind and the
cross-checks of the record against itself (A.4 step 9 and I.1.5: the
lineage's links and its junction with the runs, the test results against
the checkpoints and files). Every value in it is a claim. Its ``lineage``
(`Generation`) records the runs a model was trained from that the package
does not carry; `parse_lineage` and `encode_lineage` read and write one
alone, by the record's rules, for the export's command line.

**The listing state** (A.6, `scan_package`) reads stats and the record's own
bytes and hashes nothing else: a link anywhere, or something that is not a
file where a file is listed, makes a package unreadable; a missing or
short file makes it incomplete. Files the record does not list (``._*`` and
``.DS_Store`` from a copy made through macOS) are never opened.

**One member, read** (`check_member`, I.3.2) or **copied** (`copy_member`):
both open it with `fingerprint.open_regular` (no link, no FIFO, within its
folder) and stream it through one piece generator that compares its size
and digest; a copy goes through `file_modes.publish_chunks` (no replacing),
and is placed only once both agree, so a member that is not the one listed
leaves nothing.

**The import record** (C.6, I.1.7) is ``package-import-<job_id>.json`` in a
workspace, written once and never consulted to skip a check
(`encode_import_record`, `read_import_records`). Its ``lineage`` keeps
every generation of the model's chain, carried or not (`import_lineage`).

**Refusals** are `PackageRefused`, whose words are the spec's, said after
"Not readable: " for a record (A.4). Each names where (I.3.7): a member's
package path (allow-listed and checked for every drive before anything is
opened, the one value from the package that is said), or a record's place in
brackets, key names and list indexes only, never a value, which no one here
wrote. The place is also the refusal's ``__cause__``.

Used by the package jobs (export and import).

Module: src/kg/package_format.py
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from src.config.plain_data import DuplicateKey, NotPlainData, plain_data_problem, strict_json
from src.kg.artifacts import GRAPH_ARTIFACTS, MANIFEST_FILENAME, WORKSPACE_BUILD_FILENAME
from src.kg.provenance import PROVENANCE_FILENAME, SOURCE_ROLES
from src.kg.source_store import CANONICAL_NAMES, MB, SIZE_LIMITS
from src.kg.task_fixture import FIXTURE_DIR, FIXTURE_RECORD, FIXTURE_SPLITS
from src.utils.checkpoint_paths import (
    RUN_CHECKPOINTS_DIRNAME,
    RUN_LAYOUT_KEYS,
    RUN_LOGS_DIRNAME,
    RUNS_DIRNAME,
)
from src.utils.file_modes import fat_name_problem, publish_chunks
from src.utils.fingerprint import NotRegularFile, ReadOutside, open_regular

__all__ = [
    "CONTENTS", "FORMAT", "FORMAT_PREFIX", "IMPORT_RECORD_FORMAT", "IMPORT_RECORD_PREFIX",
    "LINEAGE_FILES_MAX", "LINEAGE_MAX", "LOG_MAX_BYTES", "MANIFEST_MAX_BYTES", "MANIFEST_NAME",
    "MAX_MEMBERS", "MEMBER_MAX_BYTES", "OUTPUT_FILES", "PATH_MAX_CHARS", "REPORT_FILE",
    "RESULT_KINDS", "RESULT_RECORD_MAX_BYTES", "RUN_ID_PATTERN", "STATES", "TOPS",
    "VERSION_FILES", "VERSION_MANIFEST_FILE", "CheckpointEntry", "Generation", "Manifest",
    "Member", "PackageRefused", "PackageScan", "ResultReport", "ResultVersion", "Results",
    "RunEntry", "SourceEntry", "check_member", "copy_member", "encode_import_record",
    "encode_lineage", "encode_manifest", "import_lineage", "member_path_problem",
    "package_name_problem", "parse_lineage", "parse_manifest", "read_import_records",
    "read_manifest", "scan_package", "workspace_paths",
]

#: Unchanged by the decisions of 2026-12-02: `lineage` and `results` are required keys
#: of it (I.1.1), since no reader of the format without them was ever deployed.
FORMAT = "shepherd-package/1"
FORMAT_PREFIX = "shepherd-package/"
MANIFEST_NAME = "shepherd-package.json"
MANIFEST_MAX_BYTES = 1_000_000
MAX_MEMBERS = 2_000
#: FAT32's largest file, 4 GiB less one byte: a folder meets the limit per member.
MEMBER_MAX_BYTES = (1 << 32) - 1
LOG_MAX_BYTES = 64 * MB
#: A data version's ``cohort.json`` and a report's ``report.json``: each is read whole
#: by its reader (`report_store.read_once`), so each is capped (I.1.4).
RESULT_RECORD_MAX_BYTES = 16 * MB
PATH_MAX_CHARS = 240
TOPS = ("workspace", RUNS_DIRNAME, "sources", "results")
CONTENTS = ("workspace", "model")
STATES = ("complete", "incomplete", "unreadable", "newer")
#: Unchanged by the decisions of 2026-12-02: `lineage` is a required key of it (I.1.7).
IMPORT_RECORD_FORMAT = "shepherd-package-import/1"
IMPORT_RECORD_PREFIX = "package-import-"
#: The generations a lineage keeps, the nearest; and the checkpoint entries each keeps
#: (I.1.2, I.1.4), so the export's ``--lineage`` stays one command-line argument.
LINEAGE_MAX = 32
LINEAGE_FILES_MAX = 16

# --- The results registry's names (I.1.6) --------------------------------------
# `src.evaluation.cohort_registry`'s, which this layer may not import (the layers
# contract); `tests/unit/test_package_format.py` pins each equal to its source.
#: `cohort_registry.VERSION_MANIFEST`: a data version's manifest.
VERSION_MANIFEST_FILE = "cohort.json"
#: A data version's files, by the registry's names (`VERSION_MANIFEST`,
#: `VERSION_SAMPLES`, `VERSION_PAIRS`, `VERSION_SPLIT_MANIFEST`, `VERSION_TASK_FIXTURE`,
#: `VERSION_TASK_FIXTURE_SAMPLES`): which of them a version holds is its manifest's.
VERSION_FILES = (VERSION_MANIFEST_FILE, "samples.json", "pairs.bin", "split_manifest.json",
                 "task_fixture.json", "task_fixture_samples.json")
#: `cohort_registry.REPORT_FILE`: a run's report.
REPORT_FILE = "report.json"
#: `cohort_registry.RANKS_FILE` and `SCORES_FILE`: a run's kept output, exactly one.
OUTPUT_FILES = ("ranks.json", "scores.bin")
#: `cohort_registry.VERSION_KINDS`.
RESULT_KINDS = ("supplied", "kg_edges", "generated")
#: `cohort_registry.RUN_ID_PATTERN`: ``<UTC time>-<checkpoint digest, 12 hex>-<8 hex>``.
RUN_ID_PATTERN = re.compile(r"[0-9]{8}T[0-9]{6}Z-([0-9a-f]{12})-[0-9a-f]{8}")

# --- The words (A.4, A.5, G.2, I.3.7), said after "Not readable: " --------------
_NEWER = "made by a newer version of SHEPHERD"
_TOO_LARGE = "its record is larger than 1 MB"
_NOT_PLAIN = "its record is not plain data"
_KEY_TWICE = "its record states a key twice"
_CONTRADICTS = "its record contradicts itself"
_BAD_NAME = "it lists a name a drive cannot hold"
_NOT_TAKEN = "it lists a file this version does not take"
#: The first offending path (I.3.7): the deepest listed prefix the scan found to be
#: one, the record's own name, or the member a read or a copy opened.
_LINK = "{path} is a link"
_NOT_A_FILE = "{path} is not a file"
#: A record of this format whose keys or values are not the format's: an unknown,
#: missing or wrongly typed key, a digest that is not one, too many files. A.4 gives
#: no words for it (steps 5 and 6); these are said the same way, and the spec records
#: them under "Deviations (as built)".
_SHAPE = "its record does not follow its format"
#: A member whose bytes are not the ones listed (G.2, I.3.7), said by `check_member`
#: and `copy_member` with its package path, then the check after a colon.
_DIFFERS = "{path} does not match the package"
_CHECKSUM = "its checksum (SHA-256) differs"
_LARGER = "it is larger than listed"
_SMALLER = "it is smaller than listed"

_NAME_RULE = ("Use 1 to 64 lowercase letters, digits, “-”, “_” or "
              "“.”, starting with a letter or digit.")
_NAME_DOT = "It ends in a dot."
_NAME_DEVICE = "{stem} is a name a drive keeps for a device."
#: `src.evaluation.cohort.SPLIT_NAME`'s pattern (cohort.py:91), which this layer
#: may not import; `tests/unit/test_package_format.py` pins the two equal.
_PACKAGE_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")

# --- The record's shape (A.3) -------------------------------------------------
_RECORD_NAME = "the package record"
_RECORD_DEPTH = 8
_RECORD_VALUES = 200_000
_TEXT_MAX_CHARS = 200
_PATH_MAX_PARTS = 5
_RUN_ROLES = ("model", "ancestor")
_KEYS = ("contents", "created_at", "exporter", "files", "format", "lineage", "model", "results",
         "runs", "sources", "workspace")
_EXPORTER_KEYS = ("dirty", "job_id", "revision")
_WORKSPACE_KEYS = ("built_at", "fingerprint", "gene_fixture", "name")
_MODEL_KEYS = ("layout", "run", "file", "sha256")
_RUN_KEYS = ("checkpoints", "layout", "name", "role")
_CHECKPOINT_KEYS = ("family_id", "file", "operation", "parent_run", "parent_sha256", "sha256",
                    "stage", "task")
_SOURCE_KEYS = ("acquired_at", "acquired_method", "declared_version", "filename", "role",
                "sha256")
_MEMBER_KEYS = ("path", "sha256", "size")
#: A lineage's generation (I.1.2); the import record's adds ``carried`` (I.1.7).
_GENERATION_KEYS = ("checkpoints", "dataset_fingerprint", "family_id", "files", "layout",
                    "operation", "parent_run", "parent_sha256", "run", "stage", "task")
_IMPORT_GENERATION_KEYS = (*_GENERATION_KEYS, "carried")
_GENERATION_FILE_KEYS = ("file", "sha256")
_RESULTS_KEYS = ("reports", "versions")
_VERSION_KEYS = ("kind", "label", "manifest_sha256")
_REPORT_KEYS = ("checkpoint_sha256", "label", "registered", "report_sha256", "run_id")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_REVISION = re.compile(r"[0-9a-f]{1,64}")
_UTC_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_NEWER_FORMAT = re.compile(re.escape(FORMAT_PREFIX) + r"([1-9][0-9]{0,8})")

# --- The allow-list (A.2, A.4 step 7, I.1.3) ----------------------------------
_WORKSPACE = TOPS[0]
_SOURCES = TOPS[2]
_RESULTS = TOPS[3]
#: The files a report's run directory carries: the report and its one output.
_REPORT_FILES = (REPORT_FILE, *OUTPUT_FILES)


def _samples_name(split: str) -> str:
    """A split's samples file: `read_samples`' name and the fixture record's
    (`task_fixture.parse_fixture_record`)."""
    return f"{split}_samples.json"


#: The eight files `split_manifest.json` binds, by the names their writers use.
_BOUND = tuple(sorted((MANIFEST_FILENAME, *GRAPH_ARTIFACTS.values(), PROVENANCE_FILENAME,
                       *(_samples_name(split) for split in FIXTURE_SPLITS))))
#: The fixture's three files, below the workspace.
_FIXTURE_FILES = tuple(f"{FIXTURE_DIR.as_posix()}/{name}" for name in
                       (FIXTURE_RECORD, *(_samples_name(split) for split in FIXTURE_SPLITS)))
#: The run logs the run view reads: the training callbacks' (`src.training.callbacks`,
#: which this layer may not import) progress file and ``train_<stamp>.json``.
_PROGRESS_LOG = "progress.json"
_TRAIN_LOG = re.compile(r"train_.+\.json")
#: Each canonical source name, and the role it is.
_SOURCE_ROLE_OF = {name: role for role, names in CANONICAL_NAMES.items()
                   for name in names.values()}
#: An import record holds at most what its package's record held, its lineage
#: included (I.1.7): the same bound.
_IMPORT_RECORD_MAX_BYTES = MANIFEST_MAX_BYTES


class PackageRefused(ValueError):
    """A package, or one of its files, refused: `state` is one of `STATES`
    (``unreadable`` or ``newer`` for a record, A.4) or ``differs`` (a member
    whose bytes are not the ones listed, `check_member`, `copy_member`), and
    `words` the spec's words, said after "Not readable: ". Each names where
    (I.3.7): a member's package path, which the allow-list and every drive's
    name rules took before anything was opened, or a record's place in
    brackets (key names and list indexes). Never another value from the
    package. The place is also its ``__cause__``."""

    def __init__(self, state: str, words: str) -> None:
        super().__init__(words)
        self.state = state
        self.words = words


@dataclass(frozen=True)
class Member:
    """One file the package holds: its path in the package, size and SHA-256."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class CheckpointEntry:
    """A checkpoint of a run as the exporter read it. The import reads the
    checkpoint itself again, and the lineage hangs on these words (I.3.2)."""

    file: str
    sha256: str
    stage: Optional[str]
    task: Optional[str]
    operation: Optional[str]
    family_id: Optional[str]
    parent_run: Optional[str]
    parent_sha256: Optional[str]


@dataclass(frozen=True)
class RunEntry:
    """A run the package carries: the chosen model's (``model``) or one of its
    ancestors in the same workspace (``ancestor``)."""

    layout: str
    name: str
    role: str
    checkpoints: Tuple[CheckpointEntry, ...]


@dataclass(frozen=True)
class SourceEntry:
    """A source file the package carries: its role, digest and canonical name,
    and how its origin acquired it (display only)."""

    role: str
    sha256: str
    filename: str
    declared_version: Optional[str]
    acquired_method: Optional[str]
    acquired_at: Optional[str]


@dataclass(frozen=True)
class Generation:
    """One run a model was trained from, as a record states it (I.1.2): its
    layout and run directory name, its topmost file's stage, task,
    operation, family and dataset, that file's parent (`parent_run`,
    `parent_sha256`), how many ``.pt`` files the run held (`files`), and at
    most `LINEAGE_FILES_MAX` of them as ``(file, sha256)``: first the files
    the generation under it names as its parent, then ``last.pt``, then the
    rest by name. `carried` is the import record's only (I.1.7): True for a
    run the package carried, False for one its lineage stated; None in a
    package record."""

    layout: str
    run: str
    task: Optional[str]
    stage: Optional[str]
    operation: Optional[str]
    family_id: Optional[str]
    dataset_fingerprint: Optional[str]
    parent_run: Optional[str]
    parent_sha256: Optional[str]
    files: int
    checkpoints: Tuple[Tuple[str, str], ...]
    carried: Optional[bool] = None


@dataclass(frozen=True)
class ResultVersion:
    """A data version a carried report was measured on (I.1.2): its label,
    kind (one of `RESULT_KINDS`) and the digest of its ``cohort.json``."""

    label: str
    kind: str
    manifest_sha256: str


@dataclass(frozen=True)
class ResultReport:
    """A kept report of a carried checkpoint (I.1.2): its version's label,
    its run id (named for the checkpoint, `RUN_ID_PATTERN`), the digests of
    its ``report.json`` and of the checkpoint, and whether the exporting
    server's ledger had registered it."""

    label: str
    run_id: str
    report_sha256: str
    checkpoint_sha256: str
    registered: bool


@dataclass(frozen=True)
class Results:
    """The test results a package carries (I.1.2): their versions and
    reports. A record's ``results`` is null when none travel."""

    versions: Tuple[ResultVersion, ...]
    reports: Tuple[ResultReport, ...]


@dataclass(frozen=True)
class Manifest:
    """A package record as read (A.3, I.1.2). `model` is ``(layout, run,
    file, sha256)``; `members` are sorted by path; `lineage` holds the runs
    the model was trained from that the package does not carry, base first
    (empty for a workspace package); `results` the test results it carries,
    or None; `sha256` is the digest of the bytes read (`read_manifest`), ""
    before writing."""

    created_at: str
    contents: str
    revision: Optional[str]
    dirty: Optional[bool]
    exporter_job_id: str
    workspace_name: str
    fingerprint: str
    gene_fixture: bool
    built_at: Optional[str]
    model: Optional[Tuple[str, str, str, str]]
    runs: Tuple[RunEntry, ...]
    sources: Tuple[SourceEntry, ...]
    members: Tuple[Member, ...]
    lineage: Tuple[Generation, ...]
    results: Optional[Results]
    sha256: str = ""

    @property
    def size_bytes(self) -> int:
        """The bytes of every file the package lists."""
        return sum(member.size for member in self.members)


@dataclass(frozen=True)
class PackageScan:
    """A package judged from stats and its record (A.6): `state` one of
    `STATES`; `problem` the words of ``unreadable`` or ``newer``, naming the
    first offending path or the record's place (I.3.7); `manifest` the
    record when it was read; `missing` and `short` the listed paths not
    there, and there at another size."""

    state: str
    problem: Optional[str]
    manifest: Optional[Manifest]
    missing: Tuple[str, ...]
    short: Tuple[str, ...]


# =============================================================================
# Names
# =============================================================================
def workspace_paths(*, build_record: bool, fixture: bool) -> Tuple[str, ...]:
    """The workspace's paths in a package, sorted: the eight files the split
    manifest binds, its build record with `build_record`, and the fixture's
    three files with `fixture`."""
    names = list(_BOUND)
    if build_record:
        names.append(WORKSPACE_BUILD_FILENAME)
    if fixture:
        names.extend(_FIXTURE_FILES)
    return tuple(sorted(f"{_WORKSPACE}/{name}" for name in names))


def _name_problem(path: Any) -> bool:
    """Whether `path` is not a name every drive keeps as itself: longer than
    `PATH_MAX_CHARS`, or a part failing `fat_name_problem` (an empty part, so
    an absolute path, ``..``, a leading dot, a backslash, a character FAT
    refuses, a trailing dot or space, a device name)."""
    if not isinstance(path, str) or len(path) > PATH_MAX_CHARS:
        return True
    return any(fat_name_problem(part) is not None for part in path.split("/"))


def _member_kind(path: str) -> Optional[Tuple[str, ...]]:
    """What the allow-list takes `path` for, or None: ``("workspace", name)``,
    ``("build",)``, ``("fixture", name)``, ``("checkpoint", layout, run,
    file)``, ``("log", layout, run, file)``, ``("source", role, file)``,
    ``("version", label, file)`` or ``("report", label, run_id, file)``.

    The registry's layout is flattened (I.1.3), so a path stays within 5
    parts: ``results/<label>/<version file>`` and
    ``results/<label>/<run_id>/<report or output>``, the label a name a
    package may have (A.5), the run id the registry's whole name for a run.
    Nothing else of the registry is taken."""
    parts = path.split("/")
    if len(parts) > _PATH_MAX_PARTS:
        return None
    rest = "/".join(parts[1:])
    if parts[0] == _WORKSPACE:
        if rest in _BOUND:
            return ("workspace", rest)
        if rest == WORKSPACE_BUILD_FILENAME:
            return ("build",)
        if rest in _FIXTURE_FILES:
            return ("fixture", rest)
        return None
    if parts[0] == RUNS_DIRNAME and len(parts) == 5 and parts[1] in RUN_LAYOUT_KEYS:
        _, layout, run, where, name = parts
        if where == RUN_CHECKPOINTS_DIRNAME and name.endswith(".pt") and len(name) > 3:
            return ("checkpoint", layout, run, name)
        if where == RUN_LOGS_DIRNAME and (name == _PROGRESS_LOG or _TRAIN_LOG.fullmatch(name)):
            return ("log", layout, run, name)
        return None
    if parts[0] == _SOURCES and len(parts) == 2 and rest in _SOURCE_ROLE_OF:
        return ("source", _SOURCE_ROLE_OF[rest], rest)
    if parts[0] == _RESULTS and len(parts) in (3, 4) and package_name_problem(parts[1]) is None:
        if len(parts) == 3 and parts[2] in VERSION_FILES:
            return ("version", parts[1], parts[2])
        if len(parts) == 4 and RUN_ID_PATTERN.fullmatch(parts[2]) and parts[3] in _REPORT_FILES:
            return ("report", parts[1], parts[2], parts[3])
    return None


def member_path_problem(path: str) -> Optional[str]:
    """**Why a package may not list `path`**, as A.4's words, or None:
    "it lists a name a drive cannot hold" (`_name_problem`), or "it lists a
    file this version does not take" (none of the allow-list's paths, A.4
    step 7). The exporter checks every path it would write; `parse_manifest`
    checks every path a record lists, and also that no two fold together."""
    if _name_problem(path):
        return _BAD_NAME
    if _member_kind(path) is None:
        return _NOT_TAKEN
    return None


def package_name_problem(name: str) -> Optional[str]:
    """**Why `name` cannot name a package**, as the words an operator reads
    under the field (A.5), or None. `SPLIT_NAME`'s rule (lowercase, so two
    packages never fold together) and then `fat_name_problem`, whose only
    failures such a name can have are a trailing dot and a device name."""
    if not isinstance(name, str) or not _PACKAGE_NAME.fullmatch(name):
        return _NAME_RULE
    if fat_name_problem(name) is None:
        return None
    if name.endswith("."):
        return _NAME_DOT
    return _NAME_DEVICE.format(stem=name.split(".", 1)[0])


# =============================================================================
# The record
# =============================================================================
def _refusal(words: str, why: str, state: str = "unreadable",
             place: Optional[str] = None) -> PackageRefused:
    """A refusal with `words`, whose cause says why (`why`), never a value;
    a record's `place` (key names and list indexes) is appended to the words
    in brackets (I.3.7)."""
    refusal = PackageRefused(state, words if place is None else f"{words} ({place})")
    refusal.__cause__ = ValueError(why)
    return refusal


def _at(words: str, place: str) -> PackageRefused:
    """A record refused at `place`, which its words name and its cause is."""
    return _refusal(words, place, place=place)


def _object(value: Any, where: str, keys: Sequence[str]) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise _at(_SHAPE, f"{where} is not an object")
    for key in keys:
        if key not in value:
            raise _at(_SHAPE, f"{where} has no {key}")
    if set(value) - set(keys):
        raise _at(_SHAPE, f"{where} has a key this format does not define")
    return value


def _list(value: Any, where: str) -> list:
    if not isinstance(value, list):
        raise _at(_SHAPE, f"{where} is not a list")
    return value


def _text(value: Any, where: str, *, optional: bool = False) -> Optional[str]:
    if value is None and optional:
        return None
    if not isinstance(value, str):
        raise _at(_SHAPE, f"{where} is not text")
    if len(value) > _TEXT_MAX_CHARS:
        raise _at(_SHAPE, f"{where} is longer than {_TEXT_MAX_CHARS} characters")
    return value


def _digest(value: Any, where: str, *, optional: bool = False) -> Optional[str]:
    if value is None and optional:
        return None
    if not (isinstance(value, str) and _DIGEST.fullmatch(value)):
        raise _at(_SHAPE, f"{where} is not a SHA-256 digest (64 lowercase hex digits)")
    return value


def _boolean(value: Any, where: str, *, optional: bool = False) -> Optional[bool]:
    if value is None and optional:
        return None
    if not isinstance(value, bool):
        raise _at(_SHAPE, f"{where} is not true or false")
    return value


def _utc_time(value: Any, where: str) -> str:
    if isinstance(value, str) and _UTC_TIME.fullmatch(value):
        try:
            datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
            return value
        except ValueError:
            pass
    raise _at(_SHAPE, f"{where} is not a UTC time like 2026-12-01T09:30:00Z")


def _one_of(value: Any, where: str, allowed: Sequence[str]) -> str:
    if not (isinstance(value, str) and value in allowed):
        raise _at(_SHAPE, f"{where} is not one of {', '.join(allowed)}")
    return value


def _size(value: Any, where: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) \
            or not 0 <= value <= MEMBER_MAX_BYTES:
        raise _at(_SHAPE, f"{where} is not a whole number of bytes from 0 to {MEMBER_MAX_BYTES}")
    return value


def _run_name(value: Any, where: str) -> str:
    """A run directory's name: text every drive keeps as itself (A.5)."""
    name = _text(value, where)
    if fat_name_problem(name) is not None:
        raise _at(_SHAPE, f"{where} is not a name every drive keeps")
    return name


def _checkpoint_file(value: Any, where: str) -> str:
    """A checkpoint's file name, by the allow-list's rule for one (``<name>.pt``,
    a name every drive keeps)."""
    name = _text(value, where)
    if fat_name_problem(name) is not None or not name.endswith(".pt") or len(name) <= 3:
        raise _at(_SHAPE, f"{where} is not a checkpoint's file name")
    return name


def _read_checkpoint(value: Any, where: str) -> CheckpointEntry:
    entry = _object(value, where, _CHECKPOINT_KEYS)
    return CheckpointEntry(
        file=_text(entry["file"], f"{where}.file"),
        sha256=_digest(entry["sha256"], f"{where}.sha256"),
        stage=_text(entry["stage"], f"{where}.stage", optional=True),
        task=_text(entry["task"], f"{where}.task", optional=True),
        operation=_text(entry["operation"], f"{where}.operation", optional=True),
        family_id=_text(entry["family_id"], f"{where}.family_id", optional=True),
        parent_run=_text(entry["parent_run"], f"{where}.parent_run", optional=True),
        parent_sha256=_digest(entry["parent_sha256"], f"{where}.parent_sha256", optional=True))


def _read_run(value: Any, where: str) -> RunEntry:
    entry = _object(value, where, _RUN_KEYS)
    checkpoints = _list(entry["checkpoints"], f"{where}.checkpoints")
    return RunEntry(
        layout=_text(entry["layout"], f"{where}.layout"),
        name=_text(entry["name"], f"{where}.name"),
        role=_one_of(entry["role"], f"{where}.role", _RUN_ROLES),
        checkpoints=tuple(_read_checkpoint(item, f"{where}.checkpoints[{index}]")
                          for index, item in enumerate(checkpoints)))


def _read_source(value: Any, where: str) -> SourceEntry:
    entry = _object(value, where, _SOURCE_KEYS)
    return SourceEntry(
        role=_one_of(entry["role"], f"{where}.role", SOURCE_ROLES),
        sha256=_digest(entry["sha256"], f"{where}.sha256"),
        filename=_text(entry["filename"], f"{where}.filename"),
        declared_version=_text(entry["declared_version"], f"{where}.declared_version",
                               optional=True),
        acquired_method=_text(entry["acquired_method"], f"{where}.acquired_method",
                              optional=True),
        acquired_at=_text(entry["acquired_at"], f"{where}.acquired_at", optional=True))


def _read_member(value: Any, where: str) -> Member:
    entry = _object(value, where, _MEMBER_KEYS)
    path = entry["path"]
    if not isinstance(path, str):
        raise _at(_SHAPE, f"{where}.path is not text")
    return Member(path=path, size=_size(entry["size"], f"{where}.size"),
                  sha256=_digest(entry["sha256"], f"{where}.sha256"))


def _read_generation(value: Any, where: str, *, carried: bool) -> Generation:
    """One generation by I.1.2's value rules; with `carried`, the import
    record's, whose ``carried`` is required (I.1.7)."""
    entry = _object(value, where, _IMPORT_GENERATION_KEYS if carried else _GENERATION_KEYS)
    listed = _list(entry["checkpoints"], f"{where}.checkpoints")
    if not 1 <= len(listed) <= LINEAGE_FILES_MAX:
        raise _at(_SHAPE, f"{where}.checkpoints does not hold 1 to {LINEAGE_FILES_MAX} entries")
    checkpoints = []
    for index, item in enumerate(listed):
        at = f"{where}.checkpoints[{index}]"
        file = _object(item, at, _GENERATION_FILE_KEYS)
        checkpoints.append((_checkpoint_file(file["file"], f"{at}.file"),
                            _digest(file["sha256"], f"{at}.sha256")))
    files = entry["files"]
    if not isinstance(files, int) or isinstance(files, bool) or files < len(checkpoints):
        raise _at(_SHAPE, f"{where}.files is not a whole number of at least its checkpoints")
    return Generation(
        layout=_one_of(entry["layout"], f"{where}.layout", RUN_LAYOUT_KEYS),
        run=_run_name(entry["run"], f"{where}.run"),
        task=_text(entry["task"], f"{where}.task", optional=True),
        stage=_text(entry["stage"], f"{where}.stage", optional=True),
        operation=_text(entry["operation"], f"{where}.operation", optional=True),
        family_id=_text(entry["family_id"], f"{where}.family_id", optional=True),
        dataset_fingerprint=_digest(entry["dataset_fingerprint"],
                                    f"{where}.dataset_fingerprint", optional=True),
        parent_run=_text(entry["parent_run"], f"{where}.parent_run", optional=True),
        parent_sha256=_digest(entry["parent_sha256"], f"{where}.parent_sha256", optional=True),
        files=files, checkpoints=tuple(checkpoints),
        carried=_boolean(entry["carried"], f"{where}.carried") if carried else None)


def _read_lineage(value: Any, where: str, *, carried: bool = False) -> Tuple[Generation, ...]:
    """A lineage: at most `LINEAGE_MAX` generations, each by its rules."""
    listed = _list(value, where)
    if len(listed) > LINEAGE_MAX:
        raise _at(_SHAPE, f"{where} holds more than {LINEAGE_MAX} generations")
    return tuple(_read_generation(item, f"{where}[{index}]", carried=carried)
                 for index, item in enumerate(listed))


def _check_lineage(lineage: Sequence[Generation], where: str) -> None:
    """A lineage against itself (I.1.5, checks 2 and 3): no two generations
    of one run, no file listed twice in one, and each generation after the
    first the child of the one before: its `parent_run` that one's run, its
    `parent_sha256` one of that one's digests."""
    runs: Dict[Tuple[str, str], int] = {}
    for index, generation in enumerate(lineage):
        twin = runs.setdefault((generation.layout, generation.run), index)
        if twin != index:
            raise _at(_CONTRADICTS, f"{where}[{index}] repeats {where}[{twin}]")
        files: Set[str] = set()
        for at, (file, _sha256) in enumerate(generation.checkpoints):
            if file in files:
                raise _at(_CONTRADICTS, f"{where}[{index}].checkpoints[{at}] is listed twice")
            files.add(file)
        if index and (generation.parent_run != lineage[index - 1].run
                      or generation.parent_sha256 not in {
                          sha256 for _file, sha256 in lineage[index - 1].checkpoints}):
            raise _at(_CONTRADICTS, f"{where}[{index}] does not follow {where}[{index - 1}]")


def _read_label(value: Any, where: str) -> str:
    """A data version's label: a name a package may have (A.5), so its
    folder under ``results/`` is one every drive keeps as itself."""
    if not isinstance(value, str) or package_name_problem(value) is not None:
        raise _at(_SHAPE, f"{where} is not a data version's name every drive keeps")
    return value


def _read_results(value: Any) -> Optional[Results]:
    """The record's ``results``: null, or its versions and reports by I.1.2's
    value rules."""
    if value is None:
        return None
    block = _object(value, "results", _RESULTS_KEYS)
    versions = []
    for index, item in enumerate(_list(block["versions"], "results.versions")):
        where = f"results.versions[{index}]"
        entry = _object(item, where, _VERSION_KEYS)
        versions.append(ResultVersion(
            label=_read_label(entry["label"], f"{where}.label"),
            kind=_one_of(entry["kind"], f"{where}.kind", RESULT_KINDS),
            manifest_sha256=_digest(entry["manifest_sha256"], f"{where}.manifest_sha256")))
    reports = []
    for index, item in enumerate(_list(block["reports"], "results.reports")):
        where = f"results.reports[{index}]"
        entry = _object(item, where, _REPORT_KEYS)
        run_id = entry["run_id"]
        if not (isinstance(run_id, str) and RUN_ID_PATTERN.fullmatch(run_id)):
            raise _at(_SHAPE, f"{where}.run_id is not a run id")
        reports.append(ResultReport(
            label=_read_label(entry["label"], f"{where}.label"), run_id=run_id,
            report_sha256=_digest(entry["report_sha256"], f"{where}.report_sha256"),
            checkpoint_sha256=_digest(entry["checkpoint_sha256"], f"{where}.checkpoint_sha256"),
            registered=_boolean(entry["registered"], f"{where}.registered")))
    return Results(tuple(versions), tuple(reports))


def _read_shape(record: Any) -> Manifest:
    """A.4 steps 5 and 6: the format, compared exactly, and every field's
    shape, with exact key sets (I.1.2: ``lineage`` and ``results`` among
    them, required)."""
    if not isinstance(record, dict):
        raise _at(_SHAPE, "the record is not an object")
    found = record.get("format")
    if found != FORMAT:
        newer = _NEWER_FORMAT.fullmatch(found) if isinstance(found, str) else None
        if newer is not None and int(newer.group(1)) > 1:
            raise _refusal(_NEWER, "format names a later version", state="newer")
        raise _at(_SHAPE, f"format is not {FORMAT}")
    _object(record, "the record", _KEYS)
    exporter = _object(record["exporter"], "exporter", _EXPORTER_KEYS)
    revision = exporter["revision"]
    if revision is not None and not (isinstance(revision, str) and _REVISION.fullmatch(revision)):
        raise _at(_SHAPE, "exporter.revision is not a commit id or null")
    workspace = _object(record["workspace"], "workspace", _WORKSPACE_KEYS)
    model = record["model"]
    if model is not None:
        entry = _object(model, "model", _MODEL_KEYS)
        model = (_text(entry["layout"], "model.layout"), _text(entry["run"], "model.run"),
                 _text(entry["file"], "model.file"), _digest(entry["sha256"], "model.sha256"))
    files = _list(record["files"], "files")
    if len(files) > MAX_MEMBERS:
        raise _at(_SHAPE, f"files lists more than {MAX_MEMBERS} files")
    members = tuple(_read_member(item, f"files[{index}]") for index, item in enumerate(files))
    for index in range(1, len(members)):
        if not members[index - 1].path < members[index].path:
            raise _at(_SHAPE, f"files[{index}] is not after files[{index - 1}] by path")
    return Manifest(
        created_at=_utc_time(record["created_at"], "created_at"),
        contents=_one_of(record["contents"], "contents", CONTENTS),
        revision=revision,
        dirty=_boolean(exporter["dirty"], "exporter.dirty", optional=True),
        exporter_job_id=_text(exporter["job_id"], "exporter.job_id"),
        workspace_name=_text(workspace["name"], "workspace.name"),
        fingerprint=_digest(workspace["fingerprint"], "workspace.fingerprint"),
        gene_fixture=_boolean(workspace["gene_fixture"], "workspace.gene_fixture"),
        built_at=_text(workspace["built_at"], "workspace.built_at", optional=True),
        model=model,
        runs=tuple(_read_run(item, f"runs[{index}]")
                   for index, item in enumerate(_list(record["runs"], "runs"))),
        sources=tuple(_read_source(item, f"sources[{index}]")
                      for index, item in enumerate(_list(record["sources"], "sources"))),
        members=members,
        lineage=_read_lineage(record["lineage"], "lineage"),
        results=_read_results(record["results"]))


def _check_paths(members: Sequence[Member]) -> List[Tuple[str, ...]]:
    """A.4 steps 7 and 8: every path a name every drive keeps, no two folding
    together, each on the allow-list and within its kind's size (I.1.4: a
    data version's manifest and a report at `RESULT_RECORD_MAX_BYTES`);
    returns each member's kind."""
    for index, member in enumerate(members):
        if _name_problem(member.path):
            raise _at(_BAD_NAME, f"files[{index}].path is not a name every drive keeps")
    folded: Dict[str, int] = {}
    for index, member in enumerate(members):
        twin = folded.setdefault(member.path.casefold(), index)
        if twin != index:
            raise _at(_BAD_NAME, f"files[{twin}] and files[{index}] are one name on a drive "
                                 "that ignores case")
    kinds = []
    for index, member in enumerate(members):
        kind = _member_kind(member.path)
        if kind is None:
            raise _at(_NOT_TAKEN, f"files[{index}].path is not on the allow-list")
        if kind[0] == "source":
            limit = SIZE_LIMITS[kind[1]]
        elif kind[0] == "log":
            limit = LOG_MAX_BYTES
        elif kind[0] in ("version", "report") and kind[-1] in (VERSION_MANIFEST_FILE,
                                                                  REPORT_FILE):
            limit = RESULT_RECORD_MAX_BYTES  # a version's manifest, a report: read whole
        else:
            limit = MEMBER_MAX_BYTES
        if member.size > limit:
            raise _at(_NOT_TAKEN, f"files[{index}] is larger than its kind's {limit} bytes")
        kinds.append(kind)
    return kinds


def _check_itself(manifest: Manifest, kinds: Sequence[Tuple[str, ...]]) -> None:
    """A.4 step 9 and I.1.5: the record against itself."""
    def contradicts(place: str) -> PackageRefused:
        return _at(_CONTRADICTS, place)

    digests = {member.path: member.sha256 for member in manifest.members}
    workspace = {path for path in digests if path.startswith(f"{_WORKSPACE}/")}
    bound = set(workspace_paths(build_record=False, fixture=False))
    if not bound <= workspace:
        raise contradicts("the workspace lacks a file its split manifest binds")
    fixture = set(workspace_paths(build_record=False, fixture=True)) - bound
    if (fixture <= workspace) != manifest.gene_fixture or (
            not manifest.gene_fixture and fixture & workspace):
        raise contradicts("workspace.gene_fixture and the fixture's files disagree")
    if digests[f"{_WORKSPACE}/{MANIFEST_FILENAME}"] != manifest.fingerprint:
        raise contradicts("workspace.fingerprint is not the listed digest of the split manifest")

    listed: Dict[Tuple[str, str, str], str] = {}
    runs: Set[Tuple[str, str]] = set()
    for index, run in enumerate(manifest.runs):
        if (run.layout, run.name) in runs:
            raise contradicts(f"runs[{index}] is listed twice")
        runs.add((run.layout, run.name))
        if not run.checkpoints:
            raise contradicts(f"runs[{index}] lists no checkpoint")
        for at, checkpoint in enumerate(run.checkpoints):
            key = (run.layout, run.name, checkpoint.file)
            if key in listed:
                raise contradicts(f"runs[{index}].checkpoints[{at}] is listed twice")
            listed[key] = checkpoint.sha256
    held: Dict[Tuple[str, str, str], str] = {}
    sourced: Dict[str, str] = {}
    for index, (member, kind) in enumerate(zip(manifest.members, kinds, strict=True)):
        if kind[0] == "checkpoint":
            held[kind[1:]] = member.sha256
        elif kind[0] == "log" and kind[1:3] not in runs:
            raise contradicts(f"files[{index}] is a log of a run the record does not list")
        elif kind[0] == "source":
            sourced[kind[2]] = member.sha256
    if held != listed:
        raise contradicts("the runs' checkpoints and the listed .pt files disagree")

    roles: Set[str] = set()
    for index, source in enumerate(manifest.sources):
        if source.role in roles:
            raise contradicts(f"sources[{index}] states its role twice")
        roles.add(source.role)
        if source.filename not in CANONICAL_NAMES[source.role].values():
            raise contradicts(f"sources[{index}].filename is not its role's name")
        if sourced.get(source.filename) != source.sha256:
            raise contradicts(f"sources[{index}] has no listed file with its digest")
    if len(sourced) != len(manifest.sources):
        raise contradicts("a listed source file has no source entry")

    if manifest.contents == "workspace":  # I.1.5, check 1
        if manifest.runs or manifest.model is not None:
            raise contradicts("a workspace package lists runs or a model")
        if manifest.lineage:
            raise contradicts("lineage is not empty in a workspace package")
        if manifest.results is not None:
            raise contradicts("results is not null in a workspace package")
    else:
        chosen = [run for run in manifest.runs if run.role == "model"]
        if len(chosen) != 1 or manifest.model is None:
            raise contradicts("a model package needs exactly one run of role model, and its "
                              "model")
        layout, run_name, file, sha256 = manifest.model
        if (chosen[0].layout, chosen[0].name) != (layout, run_name) \
                or listed.get((layout, run_name, file)) != sha256:
            raise contradicts("model is not a checkpoint of the run of role model")
        _check_junction(manifest)
    _check_results(manifest, kinds)


def _check_junction(manifest: Manifest) -> None:
    """I.1.5, checks 2 to 4: the lineage against itself (`_check_lineage`)
    and against the runs the package carries. No generation is a carried
    run; and with a lineage, exactly one carried run has checkpoints naming
    a parent the package does not carry (a parent is carried when a carried
    run of its name lists its digest), and each of that run's checkpoints
    that names a parent names ``lineage[-1]``'s run and one of its digests."""
    _check_lineage(manifest.lineage, "lineage")
    carried = {(run.layout, run.name) for run in manifest.runs}
    for index, generation in enumerate(manifest.lineage):
        if (generation.layout, generation.run) in carried:
            raise _at(_CONTRADICTS, f"lineage[{index}] is a run the package carries")
    if not manifest.lineage:
        return
    files = {(run.name, checkpoint.sha256) for run in manifest.runs
             for checkpoint in run.checkpoints}
    junction = [index for index, run in enumerate(manifest.runs)
                if any(checkpoint.parent_run is not None
                       and (checkpoint.parent_run, checkpoint.parent_sha256) not in files
                       for checkpoint in run.checkpoints)]
    last = len(manifest.lineage) - 1
    if not junction:
        raise _at(_CONTRADICTS, f"no run in runs names lineage[{last}] as its parent")
    if len(junction) > 1:
        raise _at(_CONTRADICTS, f"runs[{junction[0]}] and runs[{junction[1]}] both name a "
                                "parent the package does not carry")
    parent = manifest.lineage[-1]
    digests = {sha256 for _file, sha256 in parent.checkpoints}
    for at, checkpoint in enumerate(manifest.runs[junction[0]].checkpoints):
        if checkpoint.parent_run is not None and (
                checkpoint.parent_run != parent.run or checkpoint.parent_sha256 not in digests):
            raise _at(_CONTRADICTS, f"runs[{junction[0]}].checkpoints[{at}] does not name a "
                                    f"checkpoint of lineage[{last}]")


def _check_results(manifest: Manifest, kinds: Sequence[Tuple[str, ...]]) -> None:
    """I.1.5, checks 5 to 8: the test results against the checkpoints the
    package carries and the files it lists. Every ``results/`` member
    belongs to a listed version or report, so a record whose ``results`` is
    null lists no ``results/`` member at all (check 8, the reader's half of
    "unticked keeps evaluation data out", I.7.2)."""
    def contradicts(place: str) -> PackageRefused:
        return _at(_CONTRADICTS, place)

    results = manifest.results
    versions: Dict[str, int] = {}
    reports: Dict[Tuple[str, str], int] = {}
    if results is not None:
        for index, version in enumerate(results.versions):
            twin = versions.setdefault(version.label, index)
            if twin != index:
                raise contradicts(f"results.versions[{index}] repeats results.versions[{twin}]")
        if not results.reports:
            raise contradicts("results.reports is empty")
        carried = {checkpoint.sha256 for run in manifest.runs for checkpoint in run.checkpoints}
        for index, report in enumerate(results.reports):
            where = f"results.reports[{index}]"
            if report.label not in versions:
                raise contradicts(f"{where}.label is not a listed version")
            twin = reports.setdefault((report.label, report.run_id), index)
            if twin != index:
                raise contradicts(f"{where} repeats results.reports[{twin}]")
            if RUN_ID_PATTERN.fullmatch(report.run_id).group(1) != report.checkpoint_sha256[:12]:
                raise contradicts(f"{where}.run_id is not named for its checkpoint")
            if report.checkpoint_sha256 not in carried:
                raise contradicts(f"{where}.checkpoint_sha256 is not a checkpoint the package "
                                  "carries")
        measured = {report.label for report in results.reports}
        for index, version in enumerate(results.versions):
            if version.label not in measured:
                raise contradicts(f"results.versions[{index}] has no report")
    outputs: Dict[Tuple[str, str], List[str]] = {}
    held: Dict[Tuple[str, ...], str] = {}
    for index, (member, kind) in enumerate(zip(manifest.members, kinds, strict=True)):
        if kind[0] == "version" and kind[1] in versions:
            held[kind[1:]] = member.sha256
        elif kind[0] == "report" and kind[1:3] in reports:
            held[kind[1:]] = member.sha256
            if kind[3] in OUTPUT_FILES:
                outputs.setdefault(kind[1:3], []).append(kind[3])
        elif kind[0] in ("version", "report"):
            raise contradicts(f"files[{index}] belongs to no listed version or report"
                              if results is not None else
                              f"files[{index}] is a test result, and results is null")
    if results is None:
        return
    for index, version in enumerate(results.versions):
        if held.get((version.label, VERSION_MANIFEST_FILE)) != version.manifest_sha256:
            raise contradicts(f"results.versions[{index}] has no {VERSION_MANIFEST_FILE} listed "
                              "with its digest")
    for index, report in enumerate(results.reports):
        key = (report.label, report.run_id)
        if held.get((*key, REPORT_FILE)) != report.report_sha256:
            raise contradicts(f"results.reports[{index}] has no {REPORT_FILE} listed with its "
                              "digest")
        if len(outputs.get(key, ())) != 1:
            raise contradicts(f"results.reports[{index}] has not exactly one of "
                              f"{' and '.join(OUTPUT_FILES)} beside it")


def parse_manifest(data: bytes) -> Manifest:
    """**A package record from its bytes** (A.4 steps 4 to 9), or
    `PackageRefused`: parsed strictly (`strict_json`: "its record is not
    plain data", "its record states a key twice"); its format compared exactly
    ("newer" for ``shepherd-package/<n>``, n > 1); every field's shape (exact
    key sets, digests, sizes, text of at most 200 characters, at most
    `MAX_MEMBERS` files sorted by path); every path on the allow-list ("it
    lists a name a drive cannot hold", "it lists a file this version does not
    take") within its kind's size; and the record against itself ("its record
    contradicts itself", A.4 step 9 and I.1.5). Every refusal of a field, a
    path or a cross-check names its place in brackets after its words, key
    names and list indexes only; a parse's refusal (not plain data, a key
    twice) names none, since its cause can quote a key from the package. The
    returned manifest's `sha256` is "": the bytes' identity is
    `read_manifest`'s."""
    try:
        record = strict_json(data, _RECORD_NAME, depth=_RECORD_DEPTH, values=_RECORD_VALUES)
    except DuplicateKey as exc:
        raise PackageRefused("unreadable", _KEY_TWICE) from exc
    except NotPlainData as exc:
        raise PackageRefused("unreadable", _NOT_PLAIN) from exc
    manifest = _read_shape(record)
    kinds = _check_paths(manifest.members)
    _check_itself(manifest, kinds)
    return manifest


def _canonical(record: Mapping[str, Any]) -> bytes:
    """A record's one form (A.3): sorted keys, two-space indent, ASCII, no NaN."""
    return (json.dumps(record, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
            + "\n").encode("ascii")


def encode_manifest(manifest: Manifest) -> bytes:
    """**The bytes of a package record**, in its one canonical form, refused
    before anything is written unless `parse_manifest` reads them back as
    `manifest` (its `sha256` aside), as `encode_workspace_build` refuses a
    build record its reader would not read. Members are written in the order
    given, which must be by path.

    Raises:
        PackageRefused: the reader refuses the bytes (their words), or they are
            larger than `MANIFEST_MAX_BYTES`.
        ValueError: they read back as another manifest.
    """
    record = {
        "format": FORMAT,
        "created_at": manifest.created_at,
        "contents": manifest.contents,
        "exporter": {"revision": manifest.revision, "dirty": manifest.dirty,
                     "job_id": manifest.exporter_job_id},
        "workspace": {"name": manifest.workspace_name, "fingerprint": manifest.fingerprint,
                      "gene_fixture": manifest.gene_fixture, "built_at": manifest.built_at},
        "model": None if manifest.model is None else dict(zip(_MODEL_KEYS, manifest.model, strict=True)),
        "runs": [{"layout": run.layout, "name": run.name, "role": run.role,
                  "checkpoints": [{key: getattr(checkpoint, key) for key in _CHECKPOINT_KEYS}
                                  for checkpoint in run.checkpoints]}
                 for run in manifest.runs],
        "sources": [{key: getattr(source, key) for key in _SOURCE_KEYS}
                    for source in manifest.sources],
        "files": [{"path": member.path, "size": member.size, "sha256": member.sha256}
                  for member in manifest.members],
        "lineage": [_generation_record(generation) for generation in manifest.lineage],
        "results": None if manifest.results is None else {
            "versions": [{key: getattr(version, key) for key in _VERSION_KEYS}
                         for version in manifest.results.versions],
            "reports": [{key: getattr(report, key) for key in _REPORT_KEYS}
                        for report in manifest.results.reports]},
    }
    data = _canonical(record)
    if len(data) > MANIFEST_MAX_BYTES:
        raise _refusal(_TOO_LARGE, f"the record would be {len(data)} bytes")
    if parse_manifest(data) != replace(manifest, sha256=""):
        raise ValueError("the package record would not read back as this manifest")
    return data


def _generation_record(generation: Generation) -> Dict[str, Any]:
    """A generation as a record states it (I.1.2), with ``carried`` when it
    has one (the import record's, I.1.7)."""
    record = {key: getattr(generation, key) for key in _GENERATION_KEYS if key != "checkpoints"}
    record["checkpoints"] = [{"file": file, "sha256": sha256}
                             for file, sha256 in generation.checkpoints]
    if generation.carried is not None:
        record["carried"] = generation.carried
    return record


def parse_lineage(data: bytes) -> Tuple[Generation, ...]:
    """**A lineage alone, from its bytes** (I.2.4): the export's
    ``--lineage``, read by the record's own rules, so the child refuses what
    the record it writes could not hold: parsed strictly, then each
    generation's shape (I.1.2), at most `LINEAGE_MAX`, and the lineage
    against itself (I.1.5, checks 2 and 3). Its junction with the runs is
    the record's check (`parse_manifest`), once the runs are known. Called by
    the export's child (`scripts/export_package.py`, lane Q3).

    Raises:
        PackageRefused: as `parse_manifest`, its place named after
            ``lineage``.
    """
    try:
        value = strict_json(data, "the lineage", depth=_RECORD_DEPTH, values=_RECORD_VALUES)
    except DuplicateKey as exc:
        raise PackageRefused("unreadable", _KEY_TWICE) from exc
    except NotPlainData as exc:
        raise PackageRefused("unreadable", _NOT_PLAIN) from exc
    lineage = _read_lineage(value, "lineage")
    _check_lineage(lineage, "lineage")
    return lineage


def encode_lineage(generations: Sequence[Generation]) -> str:
    """**A lineage as one compact JSON text** (I.2.4), for the export's
    ``--lineage``: sorted keys, no spaces, ASCII. Refused (`ValueError`)
    before it is passed unless `parse_lineage` reads it back as
    `generations` (a generation with ``carried`` set is the import record's,
    never a package's). Called by the service's export start
    (`src.api.services.packages`, lane Q5).

    Raises:
        PackageRefused: `parse_lineage` refuses it (its words).
        ValueError: it reads back as another lineage.
    """
    text = json.dumps([_generation_record(generation) for generation in generations],
                      sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)
    if parse_lineage(text.encode("ascii")) != tuple(generations):
        raise ValueError("the lineage would not read back as given")
    return text


def _opened_refusal(exc: BaseException, shown: str) -> Optional[PackageRefused]:
    """`open_regular`'s refusal of the package's file `shown` (its path in
    the package) as A.4's words, naming it (I.3.7), or None for an error that
    is not one (a missing file, a failing drive). A link in a middle part
    that leads outside the package is said of the file opened through it;
    one that stays inside is followed (`open_regular`), and no refusal comes
    here."""
    if isinstance(exc, NotRegularFile):
        return _refusal(_NOT_A_FILE.format(path=shown), "a listed name is not a regular file")
    if isinstance(exc, ReadOutside):
        return _refusal(_LINK.format(path=shown), "a listed name leads outside the package")
    if isinstance(exc, OSError) and exc.errno == errno.ELOOP:
        return _refusal(_LINK.format(path=shown), "a listed name is a link")
    return None


def read_manifest(directory: Path) -> Manifest:
    """**The record of the package `directory`** (A.4 steps 1 to 9), with
    `sha256` the digest of the bytes read.

    1. Opened with `open_regular` (no link, no FIFO, inside the package).
    2. Read bounded: more than `MANIFEST_MAX_BYTES` is refused before any
       parse ("its record is larger than 1 MB").
    3. Its SHA-256 over the bytes read: the record's identity, which a
       preview and a job bind to.
    4. to 9. `parse_manifest`.

    The folder is taken where it resolves; a link entry in the transfer folder
    is the listing's to refuse (C.1).

    Raises:
        PackageRefused: as `parse_manifest`, or the record is a link
            ("shepherd-package.json is a link"), not a regular file
            ("shepherd-package.json is not a file") or too large.
        FileNotFoundError: the folder holds no record (not a package).
        OSError: the record could not be read otherwise.
    """
    root = Path(directory).resolve()
    with _open_member(root / MANIFEST_NAME, root, MANIFEST_NAME) as handle:
        data = handle.read(MANIFEST_MAX_BYTES + 1)
    if len(data) > MANIFEST_MAX_BYTES:
        raise _refusal(_TOO_LARGE, f"the record is more than {MANIFEST_MAX_BYTES} bytes")
    sha256 = hashlib.sha256(data).hexdigest()
    return replace(parse_manifest(data), sha256=sha256)


def scan_package(directory: Path) -> PackageScan:
    """**How whole the package `directory` is, from stats alone** (A.6): its
    record is read (`read_manifest`; a refusal gives ``unreadable`` or
    ``newer`` with its words), then each part of each listed path below the
    package is ``lstat``-ed, never opened:

    - a link anywhere is ``unreadable``, "<path> is a link", the path the
      deepest listed prefix found to be one (the first offending path,
      I.3.7: a linked ``workspace`` folder is said as ``workspace``);
    - a FIFO, socket, device or directory where a file is listed is
      ``unreadable``, "<path> is not a file";
    - a listed file that is not there (or a part above it that is not a
      folder) is `missing`, and one at another size than listed is `short`:
      ``incomplete``;
    - otherwise ``complete``.

    Files the record does not list are never opened, listed or judged. Nothing
    is hashed but the record's own bytes.

    Raises:
        FileNotFoundError: the folder holds no record (not a package).
        OSError: the record or a listed path could not be judged.
    """
    root = Path(directory).resolve()
    try:
        manifest = read_manifest(root)
    except PackageRefused as exc:
        return PackageScan(exc.state, exc.words, None, (), ())
    seen: Dict[Tuple[str, ...], Optional[os.stat_result]] = {}
    missing: List[str] = []
    short: List[str] = []
    for member in manifest.members:
        parts = tuple(member.path.split("/"))
        for depth in range(1, len(parts) + 1):
            key = parts[:depth]
            if key not in seen:
                try:
                    seen[key] = os.lstat(root.joinpath(*key))
                except (FileNotFoundError, NotADirectoryError):
                    seen[key] = None
            info = seen[key]
            if info is None:
                missing.append(member.path)
                break
            if stat.S_ISLNK(info.st_mode):
                return PackageScan("unreadable", _LINK.format(path="/".join(key)), manifest,
                                   (), ())
            if depth < len(parts):
                if not stat.S_ISDIR(info.st_mode):
                    missing.append(member.path)
                    break
                continue
            if not stat.S_ISREG(info.st_mode):
                return PackageScan("unreadable", _NOT_A_FILE.format(path=member.path), manifest,
                                   (), ())
            if info.st_size != member.size:
                short.append(member.path)
    state = "incomplete" if missing or short else "complete"
    return PackageScan(state, None, manifest, tuple(missing), tuple(short))


# =============================================================================
# One member, read or copied
# =============================================================================
def _open_member(source: Path, within: Path, shown: str) -> Any:
    """The one opener of a package's file: `open_regular` inside `within`
    (already resolved), no link as its last part, none leading outside, no
    FIFO, socket or device, a FIFO without blocking; a refusal names `shown`
    (`_opened_refusal`). A link in a middle part that stays inside `within`
    is followed: only `scan_package`, run first, refuses every link."""
    try:
        return open_regular(source, within=within)
    except (OSError, ReadOutside) as exc:
        refusal = _opened_refusal(exc, shown)
        if refusal is None:
            raise
        raise refusal from None


def _differs(shown: str, check: str, why: str) -> PackageRefused:
    """A member whose bytes are not the ones listed (I.3.7): its path, and
    the check after a colon."""
    return _refusal(f"{_DIFFERS.format(path=shown)}: {check}", why, state="differs")


def _member_pieces(handle: Any, *, size: int, sha256: Optional[str], shown: str,
                   advance: Optional[Callable[[int], None]], chunk: int) -> Iterator[bytes]:
    """**The one piece generator** of `check_member` and `copy_member`: the
    member read in `chunk`-byte pieces, each hashed as it passes and yielded,
    then `advance` told its size (it may raise to cancel). A member growing
    past `size` is refused once it does, never read to its end; once read,
    its size must be `size` and, with `sha256`, its digest that one."""
    digest = hashlib.sha256()
    read = 0
    while True:
        piece = handle.read(min(chunk, size + 1 - read))
        if not piece:
            break
        read += len(piece)
        if read > size:
            raise _differs(shown, _LARGER, f"it holds more than the {size} bytes listed")
        digest.update(piece)
        yield piece
        if advance is not None:
            advance(len(piece))
    if read != size:
        raise _differs(shown, _SMALLER, f"it holds {read} bytes, and {size} are listed")
    if sha256 is not None and digest.hexdigest() != sha256:
        raise _differs(shown, _CHECKSUM, "its digest is not the one listed")


def _shown(source: Path, within: Path) -> str:
    """The path a refusal of `source` names: its path within `within`, which
    for a package's member is its package path, else its name."""
    try:
        return source.relative_to(within).as_posix()
    except ValueError:
        return source.name


def check_member(source: Path, *, within: Path, size: int, sha256: str, shown: str,
                 advance: Optional[Callable[[int], None]] = None, chunk: int = 1 << 20) -> None:
    """**Read one member and hash it against its listed size and SHA-256,
    writing nothing** (I.3.2): `copy_member`'s twin, through the same opener
    and the same piece generator, so a FIFO, a socket, a device, a member
    growing past its size or a digest not the one listed is refused the same
    way, by its package path `shown`. So is a link as its last part, or one
    leading outside the package; a link inside it, as a middle part, is
    followed, and the bytes read through it must still be the listed ones.
    The scan, run first (`scan_package`), refuses every link. The import's
    integrity pass reads every listed member through it before anything is
    copied, acquired or published (`package_transfer._check_members`, lane
    Q3).

    Raises:
        PackageRefused: ``unreadable`` with "<shown> is a link" or "<shown> is
            not a file", or ``differs`` with "<shown> does not match the
            package: " and the check ("its checksum (SHA-256) differs", "it is
            larger than listed", "it is smaller than listed").
        OSError: the read failed otherwise (a missing file, a failing drive).
    """
    with _open_member(Path(source), within, shown) as handle:
        for _piece in _member_pieces(handle, size=size, sha256=sha256, shown=shown,
                                     advance=advance, chunk=chunk):
            pass


def _naming(exc: OSError, source: Path) -> OSError:
    """`exc`, an `OSError` of `source`'s open or read, naming `source` when it names no
    file (a read's names none), so a caller tells it from the write beside it, which
    names its target or nothing (N3 fix round 5, P5-2, 2026-12-20: an export said a read
    of the server's own file the system refused as a drive removed)."""
    if exc.filename is None:
        exc.filename = str(source)
    return exc


def _source_pieces(pieces: Iterator[bytes], source: Path) -> Iterator[bytes]:
    """`pieces` read from `source`, an `OSError` of the read naming it (`_naming`)."""
    try:
        yield from pieces
    except OSError as exc:
        _naming(exc, source)
        raise


def copy_member(source: Path, target: Path, *, within: Path, size: int, sha256: Optional[str],
                advance: Optional[Callable[[int], None]] = None, chunk: int = 1 << 20,
                shown: Optional[str] = None) -> str:
    """**Copy one member to `target`**, which must not exist, and return the
    SHA-256 of the bytes written (B.2 step 2.3, C.3).

    The source is opened with `open_regular` inside `within` (already
    resolved): a link as its last part, a link leading outside `within`, a
    FIFO, a socket or a device is refused, a FIFO without blocking. A link
    inside `within`, as a middle part, is followed, and what is read through
    it is held to `size` and `sha256` like any other read; the scan, run
    first (`scan_package`), refuses every link. It is
    streamed through the piece generator `check_member` shares
    (`_member_pieces`) into `file_modes.publish_chunks` (``replace=False``:
    staged beside `target`, fsynced, placed without replacing anything,
    removed on any failure). `advance` is told each piece's size once it is
    written; it may raise to cancel. **Before the file is placed**, its size
    must be `size` (a file growing past it is refused once it does) and,
    with `sha256`, its digest that one; otherwise nothing is left at
    `target`. Creates no directories: where a member goes is the caller's.
    It keeps these checks after `check_member`'s pass, so a drive that
    changes its bytes after it is still caught.

    Every refusal names `shown`, by default the source's path within
    `within`: a package member's package path, for every import's copy
    (I.3.7).

    **The copy keeps its source's times** (review UX-14): a run's files are
    listed newest first by their times (`checkpoint_paths`), so a copy dated
    by its copying listed one run's saves in another order on the other
    server. The export's copy keeps the run's times on the drive and the
    import's keeps the drive's (a FAT or exFAT drive rounds them); a time
    that cannot be set leaves the copy as it is, its bytes already checked.

    Raises:
        PackageRefused: ``unreadable`` or ``differs``, as `check_member`.
        OSError: the copy failed otherwise (the source's open or read, the
            drive full, read-only or gone), `target` as it was; one of the
            source's open or read names the source (`_naming`).
    """
    source, target = Path(source), Path(target)
    shown = _shown(source, within) if shown is None else shown
    try:
        opened = _open_member(source, within, shown)
    except OSError as exc:
        _naming(exc, source)
        raise
    with opened as handle:
        try:
            times: Any = os.fstat(handle.fileno())
        except (AttributeError, OSError, ValueError):
            times = None
        written, _ = publish_chunks(target, _source_pieces(_member_pieces(
            handle, size=size, sha256=sha256, shown=shown, advance=advance, chunk=chunk),
            source), replace=False)
    if times is not None:
        try:
            os.utime(target, ns=(times.st_atime_ns, times.st_mtime_ns))
        except OSError:
            pass
    return written


# =============================================================================
# The import record (C.6, I.1.7)
# =============================================================================
_IMPORT_KEYS = ("fixture", "format", "imported_at", "job_id", "lineage", "package", "runs",
                "sources", "workspace")
#: The file a run's training writes last (`checkpoint_paths`' ``last.pt``), second in a
#: generation's checkpoints (I.1.2).
_LAST_FILE = "last.pt"
_IMPORT_PACKAGE_KEYS = ("created_at", "manifest_sha256", "name", "revision")
_IMPORT_RUN_KEYS = ("layout", "name", "state")
_IMPORT_SOURCE_KEYS = ("role", "sha256", "state")


def _import_record_problem(record: Any) -> Optional[str]:
    """Why `record` is not an import record this version reads, or None."""
    problem = plain_data_problem(record, "the import record")
    if problem is not None:
        return str(problem)
    try:
        _object(record, "the import record", _IMPORT_KEYS)
        if record["format"] != IMPORT_RECORD_FORMAT:
            return f"format is not {IMPORT_RECORD_FORMAT}"
        job_id = _text(record["job_id"], "job_id")
        if fat_name_problem(f"{IMPORT_RECORD_PREFIX}{job_id}.json") is not None:
            return "job_id cannot name its file"
        _utc_time(record["imported_at"], "imported_at")
        package = _object(record["package"], "package", _IMPORT_PACKAGE_KEYS)
        _text(package["name"], "package.name")
        _digest(package["manifest_sha256"], "package.manifest_sha256")
        _utc_time(package["created_at"], "package.created_at")
        revision = package["revision"]
        if revision is not None and not (isinstance(revision, str)
                                         and _REVISION.fullmatch(revision)):
            return "package.revision is not a commit id or null"
        _one_of(record["workspace"], "workspace", ("new", "reused"))
        _one_of(record["fixture"], "fixture", ("added", "already_here", "none"))
        for index, run in enumerate(_list(record["runs"], "runs")):
            entry = _object(run, f"runs[{index}]", _IMPORT_RUN_KEYS)
            _text(entry["layout"], f"runs[{index}].layout")
            _text(entry["name"], f"runs[{index}].name")
            _one_of(entry["state"], f"runs[{index}].state", ("added", "already_here"))
        for index, source in enumerate(_list(record["sources"], "sources")):
            entry = _object(source, f"sources[{index}]", _IMPORT_SOURCE_KEYS)
            _one_of(entry["role"], f"sources[{index}].role", SOURCE_ROLES)
            _digest(entry["sha256"], f"sources[{index}].sha256")
            _one_of(entry["state"], f"sources[{index}].state",
                    ("added", "already_kept", "not_kept"))
        _check_lineage(_read_lineage(record["lineage"], "lineage", carried=True), "lineage")
    except PackageRefused as exc:
        return str(exc.__cause__)
    return None


def _ordered(files: Sequence[Tuple[str, str]], first: Sequence[str]) -> List[Dict[str, str]]:
    """A generation's checkpoints (I.1.2): the files named in `first`, in its
    order, then ``last.pt``, then the rest by name, the first
    `LINEAGE_FILES_MAX` kept."""
    rank = {name: index for index, name in enumerate(first)}
    after = len(first)
    kept = sorted(files, key=lambda item: (
        rank.get(item[0], after if item[0] == _LAST_FILE else after + 1), item[0]))
    return [{"file": file, "sha256": sha256} for file, sha256 in kept[:LINEAGE_FILES_MAX]]


def import_lineage(manifest: Manifest) -> List[Dict[str, Any]]:
    """**The import record's ``lineage``** (I.1.7): every generation of the
    model's chain, from its base to the model's own run, carried or not,
    base first, the nearest `LINEAGE_MAX` kept; ``[]`` for a workspace
    package. Each is I.1.2's shape plus ``carried``.

    - **Carried** (``true``): from the model's file down, each file's parent
      while a run the package carries lists it (its name and digest), never
      a run twice. Each such run is a generation written from the record's
      own words for that file (stage, task, operation, family, parent), with
      the package's fingerprint as its dataset and its listed ``.pt`` files
      as `files`. The import reads every carried checkpoint and requires its
      bytes to say the same (I.3.2), so these are confirmed by bytes read
      here. Its checkpoints start with the file on the chain (the model's
      file, or the one the run under it names) and the other files the run
      under it names, so each link survives the cap of `LINEAGE_FILES_MAX`.
    - **Not carried** (``false``): the package's ``lineage`` as its record
      lists it (the exporter's claim), kept only when the lowest carried run
      on the chain names ``lineage[-1]``'s run and one of its digests (the
      junction, I.1.5 check 4), so the whole reads as one chain.

    Encoded at the import's ``reading`` from the record alone (review
    P3-R4), so a record it cannot hold refuses before anything is kept.
    Called by `package_transfer._import_record`."""
    if manifest.model is None:
        return []
    layout, name, file, _sha256 = manifest.model
    by_file = {(run.name, checkpoint.sha256): (run, checkpoint)
               for run in manifest.runs for checkpoint in run.checkpoints}
    run = next(run for run in manifest.runs if (run.layout, run.name) == (layout, name))
    chain = [(run, next(entry for entry in run.checkpoints if entry.file == file))]
    while chain[-1][1].parent_run is not None:
        found = by_file.get((chain[-1][1].parent_run, chain[-1][1].parent_sha256))
        if found is None or any(found[0] is run for run, _entry in chain):
            break
        chain.append(found)
    carried = []
    for index, (run, entry) in enumerate(chain):
        if index == 0:
            first = [entry.file]
        else:
            named = {(child.parent_run, child.parent_sha256)
                     for child in chain[index - 1][0].checkpoints}
            first = [entry.file, *sorted(checkpoint.file for checkpoint in run.checkpoints
                                         if checkpoint.file != entry.file
                                         and (run.name, checkpoint.sha256) in named)]
        carried.append({
            "layout": run.layout, "run": run.name, "task": entry.task, "stage": entry.stage,
            "operation": entry.operation, "family_id": entry.family_id,
            "dataset_fingerprint": manifest.fingerprint, "parent_run": entry.parent_run,
            "parent_sha256": entry.parent_sha256, "files": len(run.checkpoints),
            "checkpoints": _ordered([(checkpoint.file, checkpoint.sha256)
                                     for checkpoint in run.checkpoints], first),
            "carried": True})
    carried.reverse()
    lowest = chain[-1][1]
    recorded: List[Dict[str, Any]] = []
    if manifest.lineage and lowest.parent_run == manifest.lineage[-1].run and \
            lowest.parent_sha256 in {sha256 for _f, sha256 in manifest.lineage[-1].checkpoints}:
        recorded = [{**_generation_record(generation), "carried": False}
                    for generation in manifest.lineage]
    return (recorded + carried)[-LINEAGE_MAX:]


def encode_import_record(record: Mapping[str, Any]) -> bytes:
    """**The bytes of an import record** (C.6), ``format`` added when absent,
    in the package record's canonical form, refused (`ValueError`) before
    anything is written when `read_import_records` would not read them back
    (its ``lineage`` by the package record's rules for one, each generation
    with ``carried``: `import_lineage`).
    Its file is ``package-import-<job_id>.json`` in the workspace, written once
    (`publish_bytes(..., replace=False)`); it records an import and is never
    consulted to skip a check, and never exported."""
    full = {"format": IMPORT_RECORD_FORMAT, **record}
    problem = _import_record_problem(full)
    if problem is not None:
        raise ValueError(f"the import record would not read back: {problem}")
    data = _canonical(full)
    if len(data) > _IMPORT_RECORD_MAX_BYTES:
        raise ValueError(f"the import record would be more than {_IMPORT_RECORD_MAX_BYTES} "
                         "bytes")
    return data


def read_import_records(workspace: Path) -> List[Dict[str, Any]]:
    """**The import records of `workspace`, newest first** (C.6): each
    ``package-import-<job_id>.json`` opened with `open_regular` inside the
    workspace, read bounded to 1 MB (it holds at most what its package's
    record held, I.1.7) and parsed with `strict_json`, by its exact keys. A record
    that cannot be read, or is not one this version reads (or names another
    job than its file), is skipped, never an error: it records an import,
    and nothing depends on it. Newest by ``imported_at``, then job id."""
    root = Path(workspace).resolve()
    try:
        names = sorted(entry.name for entry in os.scandir(root)
                       if entry.name.startswith(IMPORT_RECORD_PREFIX)
                       and entry.name.endswith(".json"))
    except OSError:
        return []
    records = []
    for name in names:
        try:
            with open_regular(root / name, within=root) as handle:
                data = handle.read(_IMPORT_RECORD_MAX_BYTES + 1)
        except (OSError, ReadOutside):
            continue
        if len(data) > _IMPORT_RECORD_MAX_BYTES:
            continue
        try:
            record = strict_json(data, name)
        except ValueError:
            continue
        if _import_record_problem(record) is not None \
                or name != f"{IMPORT_RECORD_PREFIX}{record['job_id']}.json":
            continue
        records.append(record)
    records.sort(key=lambda record: (record["imported_at"], record["job_id"]), reverse=True)
    return records
