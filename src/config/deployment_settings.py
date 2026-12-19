"""
The saved deployment settings file: where it is, and what it holds
==================================================================
UI-06 (the owner's decision of 2026-11-16): the data locations a deployment
uses -- the workspaces folder, the results registry, the import folder, the
source files folder, the transfer folder (since the package round,
2026-12-01) and the training evidence folders -- can be chosen in
Settings › Data locations and are kept in one small file outside the
repository, read again at the next start. Since the Datasets round
(2026-11-29) the file also holds the source URLs chosen in Datasets › Sources
(``source_urls``: no Data locations row; `src.ontology.settings` reads them).
This module is that file's location, its format and its reading; the settings
themselves are resolved, checked and worded by `src/config/server_settings.py`
(the one reader every caller goes through), and every write is
`src/utils/settings_store.py`'s, under the file's lock.

**Where it is** (`settings_location`): `SHEPHERD_SETTINGS_FILE` when it is set
(an explicit file: an A/B slot, a test, the deployment probe), else the
account's user configuration directory, as platformdirs names it (not
installed here, so these few lines are ours):

| Platform | File |
|---|---|
| Linux and others | ``${XDG_CONFIG_HOME:-~/.config}/shepherd-advanced/deployment.json`` |
| macOS | ``~/Library/Application Support/shepherd-advanced/deployment.json`` |
| Windows | ``%LOCALAPPDATA%\\shepherd-advanced\\deployment.json`` |

Outside the repository, so a checkout can be replaced without losing the
choice. **A mapping given as `environ` is the only thing read**: its
`SHEPHERD_SETTINGS_FILE`, `XDG_CONFIG_HOME`, `HOME` and `LOCALAPPDATA`. A
mapping that names none of them has no saved file, so a caller that passes
``{"SHEPHERD_REGISTRY": ...}`` reads exactly that, as before; `None` is the
process's environment.

**What it holds**::

    {"format": "shepherd-deployment-settings/1",
     "applied": {"workspaces_root": "/…", "registry": "/…", "intake_dir": "/…",
                 "sources_dir": "/…", "transfer_dir": "/…",
                 "training_evidence_dirs": ["/…", "/…"],
                 "source_urls": {"hpo": ["https://…"]}},
     "saved":   {…the same keys…},
     "applied_at": "2026-11-16T09:00:00Z", "saved_at": "2026-11-16T09:00:00Z"}

The format stays ``shepherd-deployment-settings/1`` with the two keys the
Datasets round added (``sources_dir``, ``source_urls``) and the one the package
round added (``transfer_dir``, 2026-12-01): it is compared exactly, and the
other A/B slot, which shares this per-account file, would read a new one as
unreadable; it ignores and keeps keys it does not know (`_merged`). A role
absent from ``source_urls`` has no value saved here; an empty list is never
stored.

`applied` is what every process uses: the service, a command run by hand and a
job the service starts. `saved` is the latest choice made in Settings. They
differ only while a change waits to be applied (`settings_store.apply_saved`:
each key waits for what could be using its old value, `APPLY_GATES` -- a GPU
job or lock, a data job --, and a location the applying service's own
start-up setting sets to another value is not applied there), so saving
never splits the GPU lock between processes. Every key is optional; a missing one is not
set. Unknown keys, at the top and inside either object, are kept when the file
is rewritten (`compose`). The deployment mode is not stored here: it is an
explicit environment value or the local start's default
(`server_settings.deployment_mode`).

**Reading** (`read_saved`): an absent file is nothing saved. A file that
cannot be read -- a read the system refuses, a directory in its place, text
that is not JSON, JSON that is not an object of this shape, another format, or
a value that is not plain data (`src.config.plain_data`: a string holding a
lone surrogate, which JSON's escapes allow and no answer can encode; review fix
R12S-2, 2026-12-01) -- is a problem that names the file and why, for every
setting that would come from it; it is never read as empty and no other file
is read instead. What was read is cached by the file's identity (device, inode,
size, modification and change times), so a reader that asks at each use costs
one ``stat``; content that cannot be parsed stays a problem for that identity,
repairable in Settings (`SavedFile.repairable`).

**A read the system refuses** (BACKLOG 120, 2026-12-19; Codex's review of that
day, CHECKS §1, and the probe of `db264a3a`, N4 and O1) is said by its class
(`src.config.system_refusals`: too many open files, permission denied, any
other cause; `SavedFile.refused_by_system`) in our words, with the next step
for the administrator its readers say (`SavedFile.next_step`), never in
Settings; the exception, with the file and its errno, goes to the service log
once, where the read is caught. **It is never cached**: the next read tries
again, so a request after the cause is gone reads the file, with no rewrite and
no restart. *Until then the problem quoted the system's text ("(OSError: Too
many open files)") and was cached by the file's identity, so one EMFILE or EIO
refused every later reader, a GPU start included, until the file changed or the
service restarted, while each reader sent the operator to Settings to "fix
it".*

**One reading for one job's start** (`one_reading`; INTERFACE_SPEC §2.1's
snapshot rule; the review of `88bbccd`, DS-R2, 2026-12-01): a job's start reads
its folders, URLs and paths through several readers, each of which reads this
file again. While a start holds one reading, every `read_saved` of that file in
its thread is that reading, so all of them come from one generation of the
file; the job runner's start then compares it with the file under the lock
every Apply writes under (`HeldReading.in_effect`,
`src.api.services.training_manager.start_from_one_reading`). Nothing else
changes: a reader outside a start reads the file as it is.

Gradio-free and torch-free, standard library only (and `src.config.kg_sources`,
which checks a source URL with it too, `src.config.plain_data` and
`src.config.system_refusals`): the launcher reads it before anything starts.

Module: src/config/deployment_settings.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, NamedTuple, Optional, Tuple

from src.config import kg_sources
from src.config.plain_data import plain_data_problem
from src.config.system_refusals import OPEN_FILES, OTHER_CAUSE, PERMISSION, cause_class

logger = logging.getLogger(__name__)

#: The variable naming the file explicitly.
ENV_SETTINGS_FILE = "SHEPHERD_SETTINGS_FILE"
#: The file's format, compared exactly.
FORMAT = "shepherd-deployment-settings/1"
#: The directory under the user configuration directory, and the file in it.
APP_DIRECTORY = "shepherd-advanced"
FILE_NAME = "deployment.json"
#: The lock beside the file every write takes (`settings_store`).
LOCK_SUFFIX = ".lock"
#: What an unreadable file is renamed to before it is replaced
#: (`settings_store.replace_unreadable`), followed by a UTC stamp.
UNREADABLE_SUFFIX = ".unreadable-"

#: **A read the system refused, by its class** (`system_refusals.cause_class`;
#: BACKLOG 120): why the file cannot be read, in the problem's parentheses, never
#: the exception's text.
REFUSED_READ_WORDS: dict[str, str] = {
    OPEN_FILES: "the server has too many open files",
    PERMISSION: "permission to read it is denied",
    OTHER_CAUSE: "the system could not read it",
}
#: Each class's next step, which a reader says after its own words
#: (`SavedFile.next_step`): for the administrator, never Settings, which cannot
#: correct it.
REFUSED_READ_NEXT_STEP: dict[str, str] = {
    OPEN_FILES: "Ask the administrator to check the open-file limit, then try again.",
    PERMISSION: "Ask the administrator to check the file's permissions, then try again.",
    OTHER_CAUSE: "Ask the administrator to check the service log for the cause, then try again.",
}

#: The data locations the file holds, one key each.
KEY_WORKSPACES_ROOT = "workspaces_root"
KEY_REGISTRY = "registry"
KEY_INTAKE_DIR = "intake_dir"
KEY_SOURCES_DIR = "sources_dir"
#: The transfer folder (the package round, 2026-12-01): where Datasets writes a
#: package for another server and reads one brought from one. Optional, with no
#: suggested folder: it is usually where a USB drive is mounted.
KEY_TRANSFER_DIR = "transfer_dir"
KEY_TRAINING_EVIDENCE_DIRS = "training_evidence_dirs"
#: The keys holding one path (a string), and the one holding a list of paths.
PATH_KEYS: Tuple[str, ...] = (KEY_WORKSPACES_ROOT, KEY_REGISTRY, KEY_INTAKE_DIR, KEY_SOURCES_DIR,
                              KEY_TRANSFER_DIR)
LIST_KEYS: Tuple[str, ...] = (KEY_TRAINING_EVIDENCE_DIRS,)
#: The data locations: a row each in Settings › Data locations.
KEYS: Tuple[str, ...] = PATH_KEYS + LIST_KEYS
#: The source URLs chosen in Datasets › Sources (``{role: [url, ...]}``,
#: `kg_sources.normalise_source_urls`): no Data locations row.
KEY_SOURCE_URLS = "source_urls"
SOURCE_KEYS: Tuple[str, ...] = (KEY_SOURCE_URLS,)
#: Every key the file holds in `applied` and `saved`: what parsing, composing,
#: pending, saving and applying cover.
SETTING_KEYS: Tuple[str, ...] = KEYS + SOURCE_KEYS

#: **The suggested folder of each required data location** (T08: one source):
#: ``~/SHEPHERD-data/<name>`` under the account's home (`suggested_folder`),
#: the folder Settings › Data locations' Create suggested folder offers and
#: alone creates (on its click), and the one the words that say the folder is
#: not set name (`suggested_words`: `server_settings.WORKSPACES_ROOT_NOT_SET`,
#: which setup_demo.py's refusal quotes). The optional evidence folders have
#: none. *History: until T08 the not-set words suggested the repository's
#: data/workspaces while Settings offered ~/SHEPHERD-data/workspaces.*
SUGGESTED_ROOT = "SHEPHERD-data"
SUGGESTED: Dict[str, str] = {KEY_WORKSPACES_ROOT: "workspaces", KEY_REGISTRY: "registry",
                             KEY_INTAKE_DIR: "import", KEY_SOURCES_DIR: "sources"}

__all__ = [
    "APP_DIRECTORY",
    "ENV_SETTINGS_FILE",
    "FILE_NAME",
    "FORMAT",
    "HeldReading",
    "KEYS",
    "KEY_INTAKE_DIR",
    "KEY_REGISTRY",
    "KEY_SOURCES_DIR",
    "KEY_SOURCE_URLS",
    "KEY_TRAINING_EVIDENCE_DIRS",
    "KEY_TRANSFER_DIR",
    "KEY_WORKSPACES_ROOT",
    "LIST_KEYS",
    "LOCK_SUFFIX",
    "Location",
    "PATH_KEYS",
    "REFUSED_READ_NEXT_STEP",
    "REFUSED_READ_WORDS",
    "SETTING_KEYS",
    "SOURCE_KEYS",
    "SUGGESTED",
    "SUGGESTED_ROOT",
    "SavedFile",
    "UNREADABLE_SUFFIX",
    "compose",
    "held_reading",
    "lock_path",
    "normalise_value",
    "one_reading",
    "parse",
    "read_file",
    "read_saved",
    "settings_location",
    "suggested_folder",
    "suggested_words",
    "utc_stamp",
]


def suggested_folder(key: str, home: Optional[Path] = None) -> Optional[Path]:
    """The suggested folder of `key` (``~/SHEPHERD-data/<name>``, `SUGGESTED`)
    under `home` (the account's, ``Path.home()``, when None), or None: the
    optional evidence folders have none, and neither has an account with no
    absolute home directory. A path only: nothing here creates it."""
    if key not in SUGGESTED:
        return None
    try:
        home = Path.home() if home is None else home
    except (RuntimeError, KeyError):
        return None
    if not home.is_absolute():
        return None
    return home / SUGGESTED_ROOT / SUGGESTED[key]


def suggested_words(key: str) -> str:
    """`key`'s suggested folder as a sentence names it ("SHEPHERD-data/workspaces
    in the service account's home folder"), the same for every account, so a
    text a read-only page may show names no home directory. Not written
    ``~/SHEPHERD-data/…``: the one path redaction (`src.utils.path_redaction`)
    reads the part after ``~`` as an absolute server path and replaces it, so
    Datasets would show "~a path outside the workspaces root". `key` is one of
    `SUGGESTED`."""
    return f"{SUGGESTED_ROOT}/{SUGGESTED[key]} in the service account's home folder"


class Location(NamedTuple):
    """Where the saved settings file is for one environment. `path` is None
    when there is none: nothing names a place (`problem` None: nothing is
    saved, and nothing can be), or `SHEPHERD_SETTINGS_FILE` names one that is
    refused (`problem` says why). `explicit`: named by that variable."""

    path: Optional[Path]
    problem: Optional[str] = None
    explicit: bool = False


def _absolute(value: Optional[str]) -> Optional[Path]:
    """`value` as a path when it is a non-empty absolute one, else None."""
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else None


def settings_location(environ: Optional[Mapping[str, str]] = None, *,
                      platform: Optional[str] = None) -> Location:
    """The saved settings file for `environ` (the process's when None), by the
    table in the module docstring; `platform` is `sys.platform` unless given.

    A relative `SHEPHERD_SETTINGS_FILE` is refused rather than read against the
    working directory; a relative `XDG_CONFIG_HOME` is ignored, as the XDG
    specification asks."""
    env = os.environ if environ is None else environ
    named = env.get(ENV_SETTINGS_FILE)
    if named:
        path = Path(named)
        if not path.is_absolute():
            return Location(None, (
                f"{ENV_SETTINGS_FILE} {named!r} is not an absolute path, so which settings file "
                "is meant cannot be told; give its absolute path"), explicit=True)
        return Location(path, explicit=True)
    platform = sys.platform if platform is None else platform
    if platform.startswith("win"):
        base = _absolute(env.get("LOCALAPPDATA"))
    elif platform == "darwin":
        home = _absolute(env.get("HOME"))
        base = home / "Library" / "Application Support" if home else None
    else:
        home = _absolute(env.get("HOME"))
        base = _absolute(env.get("XDG_CONFIG_HOME")) or (home / ".config" if home else None)
    if base is None:
        return Location(None)
    return Location(base / APP_DIRECTORY / FILE_NAME)


def lock_path(settings_file: Path) -> Path:
    """The lock file beside `settings_file` that every write takes."""
    return settings_file.with_name(settings_file.name + LOCK_SUFFIX)


def utc_stamp(moment: Optional[datetime] = None) -> str:
    """A UTC time as the file records it (``2026-11-16T09:00:00Z``)."""
    moment = moment or datetime.now(timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SavedFile(NamedTuple):
    """The saved settings file as read now.

    `path`: the file (None when there is no place for one). `exists`: it is
    there. `problem`: why it cannot be read, naming the file (None when it was
    read or is absent); `repairable` says the problem is its content (not
    JSON, the wrong shape, another format), which
    `settings_store.replace_unreadable` may rename away, not a read the
    system refused or a directory, which is fixed where it is. `applied` and
    `saved`: the known keys each holds, normalised (`normalise_value`; a key
    not set is absent; ``source_urls`` a mapping of a role to a tuple of
    URLs). `document`: the whole object as read, for a rewrite that keeps
    unknown keys. `refused_by_system`: the class of a read the system refused
    (`system_refusals`: `OPEN_FILES`, `PERMISSION`, `OTHER_CAUSE`), None
    otherwise; a caller tells the class by it, never by the words (BACKLOG
    120)."""

    path: Optional[Path]
    exists: bool = False
    problem: Optional[str] = None
    repairable: bool = False
    applied: Mapping[str, Any] = {}
    saved: Mapping[str, Any] = {}
    applied_at: Optional[str] = None
    saved_at: Optional[str] = None
    document: Mapping[str, Any] = {}
    refused_by_system: str | None = None

    @property
    def next_step(self) -> str | None:
        """What a reader says to do after this file's problem, when the system
        refused its read: the class's step for the administrator
        (`REFUSED_READ_NEXT_STEP`); None otherwise, the reader saying its own."""
        return REFUSED_READ_NEXT_STEP.get(self.refused_by_system or "")

    @property
    def pending(self) -> Tuple[str, ...]:
        """The keys whose saved value is not the applied one, in
        `SETTING_KEYS` order (the data locations, then ``source_urls``)."""
        return tuple(key for key in SETTING_KEYS
                     if self.saved.get(key) != self.applied.get(key))


def normalise_value(key: str, value: Any) -> Any:
    """A value of `key` as the file holds it, or None when it is not set: a
    path key's non-empty string; the list key's tuple of non-empty strings
    (None when empty); ``source_urls``' mapping of a role to its URLs, each
    checked (`kg_sources.normalise_source_urls`; None when no role has one).

    Raises:
        ValueError: `key` is not a key of the file, or `value` is not of its
            shape (a source URL refused included)."""
    if key in PATH_KEYS:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError(f"{key} must be a path (a string), not {type(value).__name__}")
        return value or None
    if key in LIST_KEYS:
        if value is None:
            return None
        if isinstance(value, str) or not isinstance(value, (list, tuple)):
            raise ValueError(f"{key} must be a list of paths, not {type(value).__name__}")
        if not all(isinstance(entry, str) for entry in value):
            raise ValueError(f"{key} must be a list of paths (strings)")
        entries = tuple(entry for entry in value if entry)
        return entries or None
    if key == KEY_SOURCE_URLS:
        return kg_sources.normalise_source_urls(value) or None
    raise ValueError(f"{key!r} is not a data location the settings file holds")


def _values(document: Mapping[str, Any], part: str) -> Dict[str, Any]:
    """The known keys of `document[part]`, normalised; ValueError for a part
    or a value of the wrong shape."""
    held = document.get(part, {})
    if held is None:
        held = {}
    if not isinstance(held, dict):
        raise ValueError(f"its {part!r} part is not a JSON object")
    values: Dict[str, Any] = {}
    for key in SETTING_KEYS:
        try:
            value = normalise_value(key, held.get(key))
        except ValueError as exc:
            raise ValueError(f"its {part!r} part is of the wrong shape: {exc}") from None
        if value is not None:
            values[key] = value
    return values


def _unreadable(path: Path, reason: str, *, repairable: bool) -> SavedFile:
    return SavedFile(path, exists=True, repairable=repairable,
                     problem=f"The saved settings file {path} cannot be read ({reason})")


def parse(path: Path, data: bytes) -> SavedFile:
    """`data`, the bytes of the file at `path`, as a `SavedFile`."""
    try:
        document = json.loads(data.decode("utf-8"))
    except UnicodeDecodeError:
        return _unreadable(path, "it is not UTF-8 text", repairable=True)
    except json.JSONDecodeError as exc:
        return _unreadable(path, f"it is not valid JSON: {exc.msg} at line {exc.lineno}",
                           repairable=True)
    if not isinstance(document, dict):
        return _unreadable(path, "it does not hold a JSON object", repairable=True)
    if "format" not in document:
        return _unreadable(path, f"it names no format; this version reads {FORMAT}",
                           repairable=True)
    if document.get("format") != FORMAT:
        return _unreadable(path, f"its format is not {FORMAT}, the one this version reads",
                           repairable=True)
    # **Plain data, the whole document, once** (review fix R12S-2, 2026-12-01):
    # every setting this file holds reaches an answer (a path, a source URL, a
    # stamp), and a part it does not know is written back as read (`compose`).
    # A string that is not text (a lone surrogate: JSON's escapes allow one, a
    # hand edit leaves one) made the Sources view's whole answer fail, for every
    # role; named by its place, never its value, as any other unreadable file.
    problem = plain_data_problem(document)
    if problem is not None:
        return _unreadable(path, f"it holds a value that is not plain data: {problem}",
                           repairable=True)
    try:
        applied = _values(document, "applied")
        saved = _values(document, "saved")
    except ValueError as exc:
        return _unreadable(path, str(exc), repairable=True)
    stamps = {name: document.get(name) if isinstance(document.get(name), str) else None
              for name in ("applied_at", "saved_at")}
    return SavedFile(path, exists=True, applied=applied, saved=saved,
                     applied_at=stamps["applied_at"], saved_at=stamps["saved_at"],
                     document=document)


def read_file(path: Path) -> SavedFile:
    """The file at `path` read now, never from the cache (a writer reads it so,
    under the lock). Absent: nothing saved."""
    data = _read_bytes(Path(path))
    return data if isinstance(data, SavedFile) else parse(Path(path), data)


def _read_bytes(path: Path) -> bytes | SavedFile:
    """The bytes of the file at `path`, or what it is when it gives none:
    absent (nothing saved), a directory, or a read the system refused, said by
    its class (the module docstring's "A read the system refuses"), whose
    exception is written to the service log here, once, with the file and its
    errno.

    **The logged line says the class; the exception is the traceback under
    it** (BACKLOG 120, fix round 2, G1), as a job script logs one it goes on
    after (`scripts/train_model.py`'s torch.compile warning; the review of lane
    G, LR2G-TAIL-2): a job's process reads this file too (its write rule, its
    GPU lock), and its log is its output, whose tail the job's status, error
    message and banner show to every viewer (`training_manager.OutputTail`),
    which says a logged traceback in one line by its type; the service log
    keeps the whole output. The line held the exception's text until then, so
    the system's text reached the job's status for both access levels."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return SavedFile(path)
    except IsADirectoryError:
        return _unreadable(path, "it is a directory", repairable=False)
    except OSError as exc:
        refused = cause_class(exc)
        logger.warning("The saved settings file %s cannot be read (%s).", path,
                       REFUSED_READ_WORDS[refused], exc_info=exc)
        return _unreadable(path, REFUSED_READ_WORDS[refused],
                           repairable=False)._replace(refused_by_system=refused)


_cache_lock = threading.Lock()
_cache: Dict[str, Tuple[Tuple[int, ...], SavedFile]] = {}


def read_saved(environ: Optional[Mapping[str, str]] = None) -> SavedFile:
    """The saved settings file for `environ` (`settings_location`), as read now;
    while a job's start holds one reading of that file (`one_reading`), that
    reading.

    No place for one: an empty `SavedFile` (`path` None), with the location's
    problem when `SHEPHERD_SETTINGS_FILE` is refused. Cached by the file's
    identity, so a read at each use costs one ``stat``; a rewrite (a new
    inode, by `os.replace`) is read again, and so is a file whose read the
    system refused, at every request (`_read_path`)."""
    location = settings_location(environ)
    if location.path is None:
        return SavedFile(None, problem=location.problem)
    held = _held.get()
    if held is not None and held.saved.path == location.path:
        return held.saved
    return _read_path(location.path)


def _read_path(path: Path) -> SavedFile:
    """The file at `path` as read now, whatever reading a start holds: what was
    read (its parse, a problem of its content included) cached by the file's
    identity (`read_saved`); a read that gave no bytes (absent, a directory, a
    read the system refused) never, so the next read tries again (BACKLOG 120:
    one EMFILE or EIO was cached and refused every later request)."""
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return SavedFile(path)
    except OSError:
        return read_file(path)  # says why it cannot be read
    identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    key = str(path)
    with _cache_lock:
        cached = _cache.get(key)
    if cached is not None and cached[0] == identity:
        return cached[1]
    data = _read_bytes(path)
    if isinstance(data, SavedFile):
        return data
    result = parse(path, data)
    with _cache_lock:
        _cache[key] = (identity, result)
    return result


class HeldReading:
    """**One reading of the saved file, held for one job's start**
    (`one_reading`): `saved`, the file as read when the start began, which
    every `read_saved` of it in the start's thread returns; `superseded`, set
    once the file was found applying something else (`in_effect`), so the
    start is resolved again from a new reading."""

    __slots__ = ("saved", "superseded")

    def __init__(self, saved: SavedFile) -> None:
        self.saved = saved
        self.superseded = False

    def in_effect(self) -> bool:
        """Whether the file, read now (never this reading), still applies what
        this reading applies, or has the same problem. The job runner asks it
        under its lock, which every Apply writes under, so the answer holds
        until the job has its slot (`src.api.services.training_manager.
        start_from_one_reading`). False marks the reading `superseded`: a
        reading the system refused, with the file readable now, is resolved
        again from a new one (BACKLOG 120)."""
        if self.saved.path is None:
            return True
        now = _read_path(self.saved.path)
        same = (now.problem == self.saved.problem
                and dict(now.applied) == dict(self.saved.applied))
        if not same:
            self.superseded = True
        return same


#: The reading a job's start holds in this thread, if any (`one_reading`).
_held: "ContextVar[Optional[HeldReading]]" = ContextVar("shepherd_settings_reading",
                                                         default=None)


@contextmanager
def one_reading(environ: Optional[Mapping[str, str]] = None) -> Iterator[HeldReading]:
    """**Every read of the saved file in this block is one reading** (the
    module docstring's "One reading for one job's start"): the file for
    `environ`, read once, is what every `read_saved` of that file in this
    thread (its context) returns until the block ends, whichever reader asks:
    the data locations (`server_settings`), the source URLs
    (`src.ontology.settings`), the GPU lock's place. A block inside another
    for the same file keeps the outer reading. Writes are never affected:
    `settings_store` reads the file itself, under its lock."""
    location = settings_location(environ)
    outer = _held.get()
    if outer is not None and outer.saved.path == location.path:
        yield outer
        return
    held = HeldReading(read_saved(environ))
    token = _held.set(held)
    try:
        yield held
    finally:
        _held.reset(token)


def held_reading() -> Optional[HeldReading]:
    """The reading a job's start holds in this thread (`one_reading`), or None."""
    return _held.get()


def _stored(key: str, value: Any) -> Any:
    """A normalised value of `key` as JSON stores it: lists for tuples."""
    if key in LIST_KEYS:
        return list(value)
    if key == KEY_SOURCE_URLS:
        return {role: list(urls) for role, urls in value.items()}
    return value


def _merged(previous: Any, values: Mapping[str, Any]) -> Dict[str, Any]:
    """`previous` (an object of the file, or anything else read as empty) with
    each known key replaced by `values` (removed when absent there); unknown
    keys of `previous` are kept."""
    out = {key: value for key, value in (previous.items() if isinstance(previous, dict) else ())
           if key not in SETTING_KEYS}
    for key in SETTING_KEYS:
        value = values.get(key)
        if value is not None:
            out[key] = _stored(key, value)
    return out


def compose(document: Mapping[str, Any], *, saved: Optional[Mapping[str, Any]] = None,
            applied: Optional[Mapping[str, Any]] = None,
            moment: Optional[datetime] = None) -> Dict[str, Any]:
    """The file's next content: `document` (as read; unknown keys kept) with
    `saved` and/or `applied` replacing the known keys of that part (all of
    them: a key absent from the mapping is no longer set), each part's stamp
    renewed. A part not given is kept as it was."""
    out: Dict[str, Any] = dict(document) if isinstance(document, Mapping) else {}
    out["format"] = FORMAT
    stamp = utc_stamp(moment)
    for part, values in (("applied", applied), ("saved", saved)):
        if values is None:
            out.setdefault(part, {})
            continue
        out[part] = _merged(out.get(part), values)
        out[f"{part}_at"] = stamp
    return out
