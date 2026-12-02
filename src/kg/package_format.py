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

**One allow-list, from the code that names each file** (A.2, A.7). The
workspace's names are the split manifest's (`GRAPH_ARTIFACTS`,
`MANIFEST_FILENAME`, the dataset record `PROVENANCE_FILENAME` and the
``<split>_samples.json`` of the fixture's splits, which are the workspace's,
`task_fixture.FIXTURE_SPLITS`), the build record's, the fixture's
(`FIXTURE_DIR`, `FIXTURE_RECORD`), the run layout's
(`checkpoint_paths.RUN_LAYOUT_KEYS` and its directory names) and the source
store's (`CANONICAL_NAMES`). Nothing else can be listed: no evaluation or
patient-level file, no run's ``config.yaml`` or ``graph_split.pt``, no registry
file (owner rule 5, D7; the import contract
``packages-carry-no-evaluation-data`` keeps this module from importing the
registry, the report stores, the ledger or registration, and, until it was
retired on 2026-12-02, the browser uploads). Only the
run logs' two names are written here, because the training callbacks that
write them (`src.training.callbacks`) sit above this layer.

**The record** (A.3, A.4) is UTF-8 JSON in one canonical form
(`encode_manifest`), read by `read_manifest`: bounded to 1 MB before any
parse, its SHA-256 taken over the bytes read (the record's identity, which a
preview and a job bind to), parsed strictly (`plain_data.strict_json`), and
then held to exact key sets, the allow-list, size caps by kind and nine
cross-checks of the record against itself. Every value in it is a claim.

**The listing state** (A.6, `scan_package`) reads stats and the record's own
bytes and hashes nothing else: a link anywhere, or something that is not a
file where a file is listed, makes a package unreadable; a missing or
short file makes it incomplete. Files the record does not list (``._*`` and
``.DS_Store`` from a copy made through macOS) are never opened.

**One copy of one member** (`copy_member`) opens it with
`fingerprint.open_regular` (no link, no FIFO, within its folder), streams it
through `file_modes.publish_chunks` (no replacing) and compares its size and
digest before the file is placed, so a member that is not the one listed
leaves nothing.

**The import record** (C.6) is ``package-import-<job_id>.json`` in a
workspace, written once and never consulted to skip a check
(`encode_import_record`, `read_import_records`).

**Refusals** are `PackageRefused`, whose words are the spec's, said after
"Not readable: " for a record (A.4): never a value from the record, which no
one here wrote. The place a refusal found is its ``__cause__``.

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
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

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
    "LOG_MAX_BYTES", "MANIFEST_MAX_BYTES", "MANIFEST_NAME", "MAX_MEMBERS", "MEMBER_MAX_BYTES",
    "PATH_MAX_CHARS", "STATES", "TOPS", "CheckpointEntry", "Manifest", "Member", "PackageRefused",
    "PackageScan", "RunEntry", "SourceEntry", "copy_member", "encode_import_record",
    "encode_manifest", "member_path_problem", "package_name_problem", "parse_manifest",
    "read_import_records", "read_manifest", "scan_package", "workspace_paths",
]

FORMAT = "shepherd-package/1"
FORMAT_PREFIX = "shepherd-package/"
MANIFEST_NAME = "shepherd-package.json"
MANIFEST_MAX_BYTES = 1_000_000
MAX_MEMBERS = 2_000
#: FAT32's largest file, 4 GiB less one byte: a folder meets the limit per member.
MEMBER_MAX_BYTES = (1 << 32) - 1
LOG_MAX_BYTES = 64 * MB
PATH_MAX_CHARS = 240
TOPS = ("workspace", RUNS_DIRNAME, "sources")
CONTENTS = ("workspace", "model")
STATES = ("complete", "incomplete", "unreadable", "newer")
IMPORT_RECORD_FORMAT = "shepherd-package-import/1"
IMPORT_RECORD_PREFIX = "package-import-"

# --- The words (A.4, A.5, G.2), said after "Not readable: " --------------------
_NEWER = "made by a newer version of SHEPHERD"
_TOO_LARGE = "its record is larger than 1 MB"
_NOT_PLAIN = "its record is not plain data"
_KEY_TWICE = "its record states a key twice"
_CONTRADICTS = "its record contradicts itself"
_BAD_NAME = "it lists a name a drive cannot hold"
_NOT_TAKEN = "it lists a file this version does not take"
_LINK = "it holds a link"
_NOT_A_FILE = "it holds something that is not a file"
#: A record of this format whose keys or values are not the format's: an unknown,
#: missing or wrongly typed key, a digest that is not one, too many files. A.4 gives
#: no words for it (steps 5 and 6); these are said the same way, and the spec records
#: them under "Deviations (as built)".
_SHAPE = "its record does not follow its format"
#: A member whose bytes are not the ones listed (G.2), said by `copy_member`.
_DIFFERS = "{name} is not the file the package lists"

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
_KEYS = ("contents", "created_at", "exporter", "files", "format", "model", "runs", "sources",
         "workspace")
_EXPORTER_KEYS = ("dirty", "job_id", "revision")
_WORKSPACE_KEYS = ("built_at", "fingerprint", "gene_fixture", "name")
_MODEL_KEYS = ("layout", "run", "file", "sha256")
_RUN_KEYS = ("checkpoints", "layout", "name", "role")
_CHECKPOINT_KEYS = ("family_id", "file", "operation", "parent_run", "parent_sha256", "sha256",
                    "stage", "task")
_SOURCE_KEYS = ("acquired_at", "acquired_method", "declared_version", "filename", "role",
                "sha256")
_MEMBER_KEYS = ("path", "sha256", "size")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_REVISION = re.compile(r"[0-9a-f]{1,64}")
_UTC_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_NEWER_FORMAT = re.compile(re.escape(FORMAT_PREFIX) + r"([1-9][0-9]{0,8})")

# --- The allow-list (A.2, A.4 step 7) -----------------------------------------
_WORKSPACE = TOPS[0]
_SOURCES = TOPS[2]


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
#: Read once per import record, which is a few hundred bytes.
_IMPORT_RECORD_MAX_BYTES = 64_000


class PackageRefused(ValueError):
    """A package, or one of its files, refused: `state` is one of `STATES`
    (``unreadable`` or ``newer`` for a record, A.4) or ``differs`` (a member
    whose bytes are not the ones listed, `copy_member`), and `words` the
    spec's words, said after "Not readable: ". Never a value from the package.
    Where a record was refused is its ``__cause__``."""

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
    """A checkpoint of a run as the exporter read it: preview words only; the
    import reads the checkpoint itself again."""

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
class Manifest:
    """A package record as read (A.3). `model` is ``(layout, run, file,
    sha256)``; `members` are sorted by path; `sha256` is the digest of the
    bytes read (`read_manifest`), "" before writing."""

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
    sha256: str = ""

    @property
    def size_bytes(self) -> int:
        """The bytes of every file the package lists."""
        return sum(member.size for member in self.members)


@dataclass(frozen=True)
class PackageScan:
    """A package judged from stats and its record (A.6): `state` one of
    `STATES`; `problem` the words of ``unreadable`` or ``newer``; `manifest`
    the record when it was read; `missing` and `short` the listed paths not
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
    file)``, ``("log", layout, run, file)`` or ``("source", role, file)``."""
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
def _refusal(words: str, why: str, state: str = "unreadable") -> PackageRefused:
    """A refusal with `words`, whose cause says where (`why`), never a value."""
    refusal = PackageRefused(state, words)
    refusal.__cause__ = ValueError(why)
    return refusal


def _object(value: Any, where: str, keys: Sequence[str]) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise _refusal(_SHAPE, f"{where} is not an object")
    for key in keys:
        if key not in value:
            raise _refusal(_SHAPE, f"{where} has no {key}")
    unknown = len(set(value) - set(keys))
    if unknown:
        raise _refusal(_SHAPE, f"{where} has {unknown} key(s) this format does not define")
    return value


def _list(value: Any, where: str) -> list:
    if not isinstance(value, list):
        raise _refusal(_SHAPE, f"{where} is not a list")
    return value


def _text(value: Any, where: str, *, optional: bool = False) -> Optional[str]:
    if value is None and optional:
        return None
    if not isinstance(value, str):
        raise _refusal(_SHAPE, f"{where} is not text")
    if len(value) > _TEXT_MAX_CHARS:
        raise _refusal(_SHAPE, f"{where} is longer than {_TEXT_MAX_CHARS} characters")
    return value


def _digest(value: Any, where: str, *, optional: bool = False) -> Optional[str]:
    if value is None and optional:
        return None
    if not (isinstance(value, str) and _DIGEST.fullmatch(value)):
        raise _refusal(_SHAPE, f"{where} is not a SHA-256 digest (64 lowercase hex digits)")
    return value


def _boolean(value: Any, where: str, *, optional: bool = False) -> Optional[bool]:
    if value is None and optional:
        return None
    if not isinstance(value, bool):
        raise _refusal(_SHAPE, f"{where} is not true or false")
    return value


def _utc_time(value: Any, where: str) -> str:
    if isinstance(value, str) and _UTC_TIME.fullmatch(value):
        try:
            datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
            return value
        except ValueError:
            pass
    raise _refusal(_SHAPE, f"{where} is not a UTC time like 2026-12-01T09:30:00Z")


def _one_of(value: Any, where: str, allowed: Sequence[str]) -> str:
    if not (isinstance(value, str) and value in allowed):
        raise _refusal(_SHAPE, f"{where} is not one of {', '.join(allowed)}")
    return value


def _size(value: Any, where: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) \
            or not 0 <= value <= MEMBER_MAX_BYTES:
        raise _refusal(_SHAPE, f"{where} is not a whole number of bytes from 0 to "
                               f"{MEMBER_MAX_BYTES}")
    return value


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
        raise _refusal(_SHAPE, f"{where}.path is not text")
    return Member(path=path, size=_size(entry["size"], f"{where}.size"),
                  sha256=_digest(entry["sha256"], f"{where}.sha256"))


def _read_shape(record: Any) -> Manifest:
    """A.4 steps 5 and 6: the format, compared exactly, and every field's
    shape, with exact key sets."""
    if not isinstance(record, dict):
        raise _refusal(_SHAPE, "the record is not an object")
    found = record.get("format")
    if found != FORMAT:
        newer = _NEWER_FORMAT.fullmatch(found) if isinstance(found, str) else None
        if newer is not None and int(newer.group(1)) > 1:
            raise _refusal(_NEWER, "format names a later version", state="newer")
        raise _refusal(_SHAPE, f"format is not {FORMAT}")
    _object(record, "the record", _KEYS)
    exporter = _object(record["exporter"], "exporter", _EXPORTER_KEYS)
    revision = exporter["revision"]
    if revision is not None and not (isinstance(revision, str) and _REVISION.fullmatch(revision)):
        raise _refusal(_SHAPE, "exporter.revision is not a commit id or null")
    workspace = _object(record["workspace"], "workspace", _WORKSPACE_KEYS)
    model = record["model"]
    if model is not None:
        entry = _object(model, "model", _MODEL_KEYS)
        model = (_text(entry["layout"], "model.layout"), _text(entry["run"], "model.run"),
                 _text(entry["file"], "model.file"), _digest(entry["sha256"], "model.sha256"))
    files = _list(record["files"], "files")
    if len(files) > MAX_MEMBERS:
        raise _refusal(_SHAPE, f"files lists more than {MAX_MEMBERS} files")
    members = tuple(_read_member(item, f"files[{index}]") for index, item in enumerate(files))
    for index in range(1, len(members)):
        if not members[index - 1].path < members[index].path:
            raise _refusal(_SHAPE, f"files[{index}] is not after files[{index - 1}] by path")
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
        members=members)


def _check_paths(members: Sequence[Member]) -> List[Tuple[str, ...]]:
    """A.4 steps 7 and 8: every path a name every drive keeps, no two folding
    together, each on the allow-list and within its kind's size; returns each
    member's kind."""
    for index, member in enumerate(members):
        if _name_problem(member.path):
            raise _refusal(_BAD_NAME, f"files[{index}].path is not a name every drive keeps")
    folded: Dict[str, int] = {}
    for index, member in enumerate(members):
        twin = folded.setdefault(member.path.casefold(), index)
        if twin != index:
            raise _refusal(_BAD_NAME, f"files[{twin}] and files[{index}] are one name on a drive "
                                      "that ignores case")
    kinds = []
    for index, member in enumerate(members):
        kind = _member_kind(member.path)
        if kind is None:
            raise _refusal(_NOT_TAKEN, f"files[{index}].path is not on the allow-list")
        limit = (SIZE_LIMITS[kind[1]] if kind[0] == "source" else
                 LOG_MAX_BYTES if kind[0] == "log" else MEMBER_MAX_BYTES)
        if member.size > limit:
            raise _refusal(_NOT_TAKEN, f"files[{index}] is larger than its kind's {limit} bytes")
        kinds.append(kind)
    return kinds


def _check_itself(manifest: Manifest, kinds: Sequence[Tuple[str, ...]]) -> None:
    """A.4 step 9: the record against itself."""
    def contradicts(why: str) -> PackageRefused:
        return _refusal(_CONTRADICTS, why)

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
    for member, kind in zip(manifest.members, kinds, strict=True):
        if kind[0] == "checkpoint":
            held[kind[1:]] = member.sha256
        elif kind[0] == "log" and kind[1:3] not in runs:
            raise contradicts(f"{RUN_LOGS_DIRNAME} of a run the record does not list")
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

    if manifest.contents == "workspace":
        if manifest.runs or manifest.model is not None:
            raise contradicts("a workspace package lists runs or a model")
        return
    chosen = [run for run in manifest.runs if run.role == "model"]
    if len(chosen) != 1 or manifest.model is None:
        raise contradicts("a model package needs exactly one run of role model, and its model")
    layout, run_name, file, sha256 = manifest.model
    if (chosen[0].layout, chosen[0].name) != (layout, run_name) \
            or listed.get((layout, run_name, file)) != sha256:
        raise contradicts("model is not a checkpoint of the run of role model")


def parse_manifest(data: bytes) -> Manifest:
    """**A package record from its bytes** (A.4 steps 4 to 9), or
    `PackageRefused`: parsed strictly (`strict_json`: "its record is not
    plain data", "its record states a key twice"); its format compared exactly
    ("newer" for ``shepherd-package/<n>``, n > 1); every field's shape (exact
    key sets, digests, sizes, text of at most 200 characters, at most
    `MAX_MEMBERS` files sorted by path); every path on the allow-list ("it
    lists a name a drive cannot hold", "it lists a file this version does not
    take") within its kind's size; and the record against itself ("its record
    contradicts itself"). The returned manifest's `sha256` is "": the bytes'
    identity is `read_manifest`'s."""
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
    }
    data = _canonical(record)
    if len(data) > MANIFEST_MAX_BYTES:
        raise _refusal(_TOO_LARGE, f"the record would be {len(data)} bytes")
    if parse_manifest(data) != replace(manifest, sha256=""):
        raise ValueError("the package record would not read back as this manifest")
    return data


def _opened_refusal(exc: BaseException) -> Optional[PackageRefused]:
    """`open_regular`'s refusal of a package's file as A.4's words, or None for
    an error that is not one (a missing file, a failing drive)."""
    if isinstance(exc, NotRegularFile):
        return _refusal(_NOT_A_FILE, "a listed name is not a regular file")
    if isinstance(exc, ReadOutside):
        return _refusal(_LINK, "a listed name leads outside the package")
    if isinstance(exc, OSError) and exc.errno == errno.ELOOP:
        return _refusal(_LINK, "a listed name is a link")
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
        PackageRefused: as `parse_manifest`, or the record is a link ("it holds
            a link"), not a regular file ("it holds something that is not a
            file") or too large.
        FileNotFoundError: the folder holds no record (not a package).
        OSError: the record could not be read otherwise.
    """
    root = Path(directory).resolve()
    try:
        handle = open_regular(root / MANIFEST_NAME, within=root)
    except (OSError, ReadOutside) as exc:
        refusal = _opened_refusal(exc)
        if refusal is None:
            raise
        raise refusal from None
    with handle:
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

    - a link anywhere is ``unreadable``, "it holds a link";
    - a FIFO, socket, device or directory where a file is listed is
      ``unreadable``, "it holds something that is not a file";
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
                return PackageScan("unreadable", _LINK, manifest, (), ())
            if depth < len(parts):
                if not stat.S_ISDIR(info.st_mode):
                    missing.append(member.path)
                    break
                continue
            if not stat.S_ISREG(info.st_mode):
                return PackageScan("unreadable", _NOT_A_FILE, manifest, (), ())
            if info.st_size != member.size:
                short.append(member.path)
    state = "incomplete" if missing or short else "complete"
    return PackageScan(state, None, manifest, tuple(missing), tuple(short))


# =============================================================================
# One member's copy
# =============================================================================
def copy_member(source: Path, target: Path, *, within: Path, size: int, sha256: Optional[str],
                advance: Optional[Callable[[int], None]] = None, chunk: int = 1 << 20) -> str:
    """**Copy one member to `target`**, which must not exist, and return the
    SHA-256 of the bytes written (B.2 step 2.3, C.3).

    The source is opened with `open_regular` inside `within` (already
    resolved): a link as its last part, a link leading outside `within`, a
    FIFO, a socket or a device is refused, a FIFO without blocking. It is
    streamed in `chunk`-byte pieces through `file_modes.publish_chunks`
    (``replace=False``: staged beside `target`, fsynced, placed without
    replacing anything, removed on any failure), and each piece is hashed as
    it passes. `advance` is told each piece's size once it is written; it may
    raise to cancel. **Before the file is placed**, its size must be `size`
    (a file growing past it is refused once it does) and, with `sha256`, its
    digest that one; otherwise nothing is left at `target`. Creates no
    directories: where a member goes is the caller's.

    Raises:
        PackageRefused: ``unreadable`` with "it holds a link" or "it holds
            something that is not a file", or ``differs`` with
            "<name> is not the file the package lists".
        OSError: the copy failed otherwise (the source's open or read, the
            drive full, read-only or gone), `target` as it was.
    """
    source, target = Path(source), Path(target)
    try:
        handle = open_regular(source, within=within)
    except (OSError, ReadOutside) as exc:
        refusal = _opened_refusal(exc)
        if refusal is None:
            raise
        raise refusal from None
    digest = hashlib.sha256()

    def differs(why: str) -> PackageRefused:
        return _refusal(_DIFFERS.format(name=source.name), why, state="differs")

    def pieces():
        copied = 0
        while True:
            piece = handle.read(min(chunk, size + 1 - copied))
            if not piece:
                break
            copied += len(piece)
            if copied > size:
                raise differs(f"it holds more than the {size} bytes listed")
            digest.update(piece)
            yield piece
            if advance is not None:
                advance(len(piece))
        if copied != size:
            raise differs(f"it holds {copied} bytes, and {size} are listed")
        if sha256 is not None and digest.hexdigest() != sha256:
            raise differs("its digest is not the one listed")

    with handle:
        written, _ = publish_chunks(target, pieces(), replace=False)
    return written


# =============================================================================
# The import record (C.6)
# =============================================================================
_IMPORT_KEYS = ("fixture", "format", "imported_at", "job_id", "package", "runs", "sources",
                "workspace")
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
    except PackageRefused as exc:
        return str(exc.__cause__)
    return None


def encode_import_record(record: Mapping[str, Any]) -> bytes:
    """**The bytes of an import record** (C.6), ``format`` added when absent,
    in the package record's canonical form, refused (`ValueError`) before
    anything is written when `read_import_records` would not read them back.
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
    workspace, read bounded to 64 kB and parsed with `strict_json`. A record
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
